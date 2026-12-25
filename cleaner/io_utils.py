"""Input/Output adapters supporting JSON, JSONL, ShareGPT, and raw WeChat exports."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable


@dataclass
class SessionRecord:
    """Normalized internal representation of a chat session."""

    session_id: int
    contact_remark: str
    messages: list[dict[str, str]]
    source_file: str = ""
    meta: dict[str, Any] = field(default_factory=dict)


_ROLE_MAP = {
    "user": "user",
    "human": "user",
    "other": "user",
    "friend": "user",
    "assistant": "assistant",
    "gpt": "assistant",
    "model": "assistant",
    "self": "assistant",
    "me": "assistant",
    "system": "system",
}


def _normalize_role(raw_role: Any) -> str | None:
    if not isinstance(raw_role, str):
        return None
    return _ROLE_MAP.get(raw_role.strip().lower())


def _is_raw_wechat_export(obj: Any) -> bool:
    """Detect raw WeChat WebUI export JSON: {'contact': {...}, 'messages': [{'timestamp':..., 'is_self':...}]}."""
    if not isinstance(obj, dict):
        return False
    if "contact" in obj and isinstance(obj.get("messages"), list):
        msgs = obj["messages"]
        if not msgs:
            return True
        first = msgs[0]
        return isinstance(first, dict) and ("is_self" in first or "timestamp" in first)
    return False


def _convert_raw_wechat_payload(
    payload: dict[str, Any],
    merge_gap_sec: int,
    session_gap_sec: int,
    source_file: str,
    start_id: int,
) -> list[SessionRecord]:
    contact = payload.get("contact") or {}
    if contact.get("is_group"):
        return []
    remark = str(contact.get("remark") or contact.get("display_name") or contact.get("nickname") or "朋友")
    raw_msgs = [
        m for m in payload.get("messages", [])
        if (m.get("type") in (None, "text", 1)) and isinstance(m.get("content"), str) and m["content"].strip()
    ]
    if not raw_msgs:
        return []

    raw_msgs.sort(key=lambda x: x.get("timestamp", 0))
    grouped: list[list[dict[str, Any]]] = [[raw_msgs[0]]]
    for m in raw_msgs[1:]:
        prev_ts = grouped[-1][-1].get("timestamp", 0)
        cur_ts = m.get("timestamp", 0)
        if cur_ts - prev_ts > session_gap_sec:
            grouped.append([m])
        else:
            grouped[-1].append(m)

    records: list[SessionRecord] = []
    sid = start_id
    for sess in grouped:
        turns: list[dict[str, Any]] = []
        for m in sess:
            role = "assistant" if m.get("is_self") else "user"
            text = m["content"].strip()
            ts = m.get("timestamp", 0)
            if turns and turns[-1]["role"] == role and (ts - turns[-1]["_ts"] <= merge_gap_sec):
                turns[-1]["content"] += "\n" + text
                turns[-1]["_ts"] = ts
            else:
                turns.append({"role": role, "content": text, "_ts": ts})
        msgs = [{"role": t["role"], "content": t["content"]} for t in turns]
        if msgs:
            records.append(
                SessionRecord(
                    session_id=sid,
                    contact_remark=remark,
                    messages=msgs,
                    source_file=source_file,
                )
            )
            sid += 1
    return records


def _parse_session_obj(obj: dict[str, Any], sid: int, source_file: str) -> SessionRecord | None:
    remark = str(
        obj.get("contact_remark")
        or obj.get("contact")
        or obj.get("remark")
        or obj.get("partner")
        or ""
    )

    raw_msgs = obj.get("messages")
    if isinstance(raw_msgs, list):
        msgs: list[dict[str, str]] = []
        for m in raw_msgs:
            if not isinstance(m, dict):
                continue
            role = _normalize_role(m.get("role"))
            content = m.get("content")
            if role and isinstance(content, str):
                msgs.append({"role": role, "content": content})
        if msgs:
            return SessionRecord(
                session_id=sid,
                contact_remark=remark,
                messages=msgs,
                source_file=source_file,
            )
        return None

    # ShareGPT style: {"conversations": [{"from": "human", "value": "..."}]}
    raw_convs = obj.get("conversations")
    if isinstance(raw_convs, list):
        msgs = []
        for m in raw_convs:
            if not isinstance(m, dict):
                continue
            role = _normalize_role(m.get("from") or m.get("role"))
            content = m.get("value") if "value" in m else m.get("content")
            if role and isinstance(content, str):
                msgs.append({"role": role, "content": content})
        if msgs:
            return SessionRecord(
                session_id=sid,
                contact_remark=remark,
                messages=msgs,
                source_file=source_file,
            )
    return None


def _extract_from_json_data(
    data: Any,
    source_file: str,
    start_id: int,
    merge_gap_sec: int,
    session_gap_sec: int,
) -> list[SessionRecord]:
    records: list[SessionRecord] = []
    sid = start_id

    if isinstance(data, dict):
        if _is_raw_wechat_export(data):
            return _convert_raw_wechat_payload(
                data, merge_gap_sec, session_gap_sec, source_file, start_id
            )
        for wrapper_key in ("sessions", "data", "records", "items"):
            if isinstance(data.get(wrapper_key), list):
                return _extract_from_json_data(
                    data[wrapper_key], source_file, start_id, merge_gap_sec, session_gap_sec
                )
        rec = _parse_session_obj(data, sid, source_file)
        if rec:
            records.append(rec)
        return records

    if isinstance(data, list):
        for item in data:
            if not isinstance(item, dict):
                continue
            if _is_raw_wechat_export(item):
                converted = _convert_raw_wechat_payload(
                    item, merge_gap_sec, session_gap_sec, source_file, sid
                )
                records.extend(converted)
                sid += len(converted)
            else:
                rec = _parse_session_obj(item, sid, source_file)
                if rec:
                    records.append(rec)
                    sid += 1
        return records

    raise ValueError(f"Unsupported JSON root type ({type(data).__name__}) in {source_file}")


def load_sessions(
    input_paths: Iterable[str | Path],
    merge_gap_sec: int = 180,
    session_gap_sec: int = 1800,
) -> list[SessionRecord]:
    """Load chat sessions from one or more JSON/JSONL files or directories."""
    files: list[Path] = []
    for p_raw in input_paths:
        p = Path(p_raw)
        if p.is_dir():
            for child in sorted(p.iterdir()):
                if child.is_file() and child.suffix.lower() in {".json", ".jsonl"}:
                    files.append(child)
        elif p.is_file():
            files.append(p)
        else:
            raise FileNotFoundError(f"Input path not found: {p}")

    if not files:
        raise ValueError("No .json or .jsonl files found in input paths.")

    all_records: list[SessionRecord] = []
    next_id = 0

    for fp in files:
        raw_text = fp.read_text(encoding="utf-8").strip()
        if not raw_text:
            continue
        # Try parsing as a single JSON document first (covers .json and single-obj .jsonl)
        parsed_whole = False
        if fp.suffix.lower() == ".json" or raw_text.startswith("["):
            try:
                data = json.loads(raw_text)
                recs = _extract_from_json_data(
                    data, str(fp), next_id, merge_gap_sec, session_gap_sec
                )
                all_records.extend(recs)
                next_id += len(recs)
                parsed_whole = True
            except json.JSONDecodeError:
                if fp.suffix.lower() == ".json":
                    # Fall through to JSONL parsing in case user named a JSONL file .json
                    pass

        if not parsed_whole:
            for lineno, line in enumerate(raw_text.splitlines(), start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON at {fp}:{lineno}: {exc}") from exc
                recs = _extract_from_json_data(
                    obj, str(fp), next_id, merge_gap_sec, session_gap_sec
                )
                all_records.extend(recs)
                next_id += len(recs)

    return all_records


def format_output_record(
    rec: SessionRecord,
    output_format: str = "openai",
    keep_metadata: bool = False,
) -> dict[str, Any]:
    """Serialize a SessionRecord into OpenAI messages or ShareGPT conversations format."""
    out: dict[str, Any] = {}
    if keep_metadata:
        if rec.contact_remark:
            out["contact_remark"] = rec.contact_remark
        if rec.meta:
            out["meta"] = rec.meta

    if output_format == "sharegpt":
        role_map = {"system": "system", "user": "human", "assistant": "gpt"}
        out["conversations"] = [
            {"from": role_map.get(m["role"], m["role"]), "value": m["content"]}
            for m in rec.messages
        ]
    else:
        out["messages"] = [{"role": m["role"], "content": m["content"]} for m in rec.messages]

    return out


def write_records(
    records: list[SessionRecord],
    output_path: str | Path,
    output_format: str = "openai",
    keep_metadata: bool = False,
) -> None:
    """Write records to .jsonl (default) or .json (pretty array) based on file extension."""
    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    serialized = [
        format_output_record(r, output_format=output_format, keep_metadata=keep_metadata)
        for r in records
    ]

    if out_p.suffix.lower() == ".json":
        out_p.write_text(
            json.dumps(serialized, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    else:
        with out_p.open("w", encoding="utf-8") as f:
            for item in serialized:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
