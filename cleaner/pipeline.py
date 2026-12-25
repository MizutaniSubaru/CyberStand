"""End-to-end corpus cleaning pipeline: filter, normalize, downsample, window, split."""

from __future__ import annotations

import hashlib
import random
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from .config import CleanerConfig, load_sensitive_words
from .io_utils import SessionRecord
from .rules import RuleEngine


@dataclass
class AuditSample:
    stage: str
    reason: str
    contact_remark: str
    before: Any
    after: Any = None


@dataclass
class CleanStats:
    input_sessions: int = 0
    input_messages: int = 0
    input_user_messages: int = 0
    input_assistant_messages: int = 0

    output_sessions: int = 0
    output_messages: int = 0
    output_rounds: int = 0
    train_sessions: int = 0
    valid_sessions: int = 0

    contact_filtered_sessions: int = 0
    dropped_messages_by_reason: Counter[str] = field(default_factory=Counter)
    modifications_by_type: Counter[str] = field(default_factory=Counter)
    sessions_split_on_dirty: int = 0
    consecutive_merges: int = 0

    dropped_low_info_sessions: int = 0
    downsampled_filler_sessions: int = 0
    kept_filler_sessions: int = 0
    dropped_too_short_sessions: int = 0

    long_sessions_windowed: int = 0
    windows_generated_from_long: int = 0
    deduplicated_sessions: int = 0

    # Distribution metrics (before vs after)
    input_asst_filler_msgs: int = 0
    output_asst_filler_msgs: int = 0
    input_asst_chars_total: int = 0
    output_asst_chars_total: int = 0
    output_rounds_hist: Counter[int] = field(default_factory=Counter)
    output_top_short_asst: Counter[str] = field(default_factory=Counter)
    output_contacts: Counter[str] = field(default_factory=Counter)


@dataclass
class CleanResult:
    cleaned_sessions: list[SessionRecord]
    rag_sessions: list[SessionRecord]
    train_sessions: list[SessionRecord]
    valid_sessions: list[SessionRecord]
    stats: CleanStats
    audit_samples: list[AuditSample]


def _pair_into_rounds(messages: list[dict[str, str]]) -> list[tuple[dict[str, str], dict[str, str]]]:
    """Group strictly alternating user/assistant messages into (user, assistant) rounds."""
    rounds: list[tuple[dict[str, str], dict[str, str]]] = []
    i = 0
    while i + 1 < len(messages):
        if messages[i]["role"] == "user" and messages[i + 1]["role"] == "assistant":
            rounds.append((messages[i], messages[i + 1]))
            i += 2
        else:
            i += 1
    return rounds


def _rounds_to_messages(rounds: list[tuple[dict[str, str], dict[str, str]]]) -> list[dict[str, str]]:
    msgs: list[dict[str, str]] = []
    for u, a in rounds:
        msgs.append(u)
        msgs.append(a)
    return msgs


def _rounds_char_len(rounds: list[tuple[dict[str, str], dict[str, str]]]) -> int:
    return sum(len(u["content"]) + len(a["content"]) for u, a in rounds)


class CleaningPipeline:
    """Multi-stage cleaner for WeChat cyber-twin SFT and RAG corpora."""

    def __init__(
        self,
        config: CleanerConfig,
        sensitive_literals: dict[str, str] | None = None,
        sensitive_regexes: list[tuple[str, str]] | None = None,
    ) -> None:
        self.cfg = config
        if sensitive_literals is None and sensitive_regexes is None:
            sensitive_literals, sensitive_regexes = load_sensitive_words(config.sensitive_words_path)
        self.rules = RuleEngine(config, sensitive_literals, sensitive_regexes)
        self._rng = random.Random(config.seed)

    def _add_audit(
        self,
        samples: list[AuditSample],
        stage: str,
        reason: str,
        contact: str,
        before: Any,
        after: Any = None,
    ) -> None:
        if len(samples) < self.cfg.audit_sample_limit:
            samples.append(AuditSample(stage, reason, contact, before, after))

    def _normalize_turns(
        self,
        turns: list[dict[str, str]],
        stats: CleanStats,
    ) -> list[list[dict[str, str]]]:
        """Merge consecutive same-role turns (splitting if merge would exceed max length) & trim ends."""
        if not turns:
            return []

        segments: list[list[dict[str, str]]] = []
        cur: list[dict[str, str]] = []

        for m in turns:
            role = m["role"]
            content = m["content"]
            if self.cfg.merge_consecutive_same_role and cur and cur[-1]["role"] == role:
                merged = cur[-1]["content"] + "\n" + content
                max_len = self.cfg.max_assistant_chars if role == "assistant" else self.cfg.max_user_chars
                if len(merged) <= max_len and merged.count("\n") + 1 <= self.cfg.max_lines_per_message:
                    cur[-1] = {"role": role, "content": merged}
                    stats.consecutive_merges += 1
                else:
                    # Would exceed limit if merged -> start a fresh segment
                    segments.append(cur)
                    cur = [{"role": role, "content": content}]
            else:
                cur.append({"role": role, "content": content})

        if cur:
            segments.append(cur)

        normalized: list[list[dict[str, str]]] = []
        for seg in segments:
            while seg and self.cfg.require_user_start and seg[0]["role"] != "user":
                seg.pop(0)
            while seg and self.cfg.require_assistant_end and seg[-1]["role"] != "assistant":
                seg.pop()
            if len(seg) >= 2:
                normalized.append(seg)
        return normalized

    def _slice_sliding_windows(
        self,
        rounds: list[tuple[dict[str, str], dict[str, str]]],
    ) -> list[list[tuple[dict[str, str], dict[str, str]]]]:
        """Split long round sequences into compact overlapping windows (e.g. 4~12 rounds)."""
        n = len(rounds)
        max_r = self.cfg.max_window_rounds
        min_r = self.cfg.min_window_rounds
        overlap = self.cfg.window_overlap_rounds
        max_chars = self.cfg.max_session_chars

        # Helper to enforce max_session_chars inside a window
        def _split_by_chars(
            chunk: list[tuple[dict[str, str], dict[str, str]]]
        ) -> list[list[tuple[dict[str, str], dict[str, str]]]]:
            if _rounds_char_len(chunk) <= max_chars or len(chunk) <= 1:
                return [chunk]
            out: list[list[tuple[dict[str, str], dict[str, str]]]] = []
            cur_c: list[tuple[dict[str, str], dict[str, str]]] = []
            cur_len = 0
            for rd in chunk:
                r_len = len(rd[0]["content"]) + len(rd[1]["content"])
                if cur_c and cur_len + r_len > max_chars:
                    out.append(cur_c)
                    # Keep 1-round overlap if it fits
                    if overlap >= 1 and len(cur_c[-1][0]["content"]) + len(cur_c[-1][1]["content"]) + r_len <= max_chars:
                        cur_c = [cur_c[-1], rd]
                        cur_len = _rounds_char_len(cur_c)
                    else:
                        cur_c = [rd]
                        cur_len = r_len
                else:
                    cur_c.append(rd)
                    cur_len += r_len
            if cur_c:
                out.append(cur_c)
            return out

        if not self.cfg.enable_sliding_window or (n <= max_r and _rounds_char_len(rounds) <= max_chars):
            return [rounds]

        if n <= max_r:
            return _split_by_chars(rounds)

        stride = max(1, max_r - overlap)
        windows: list[list[tuple[dict[str, str], dict[str, str]]]] = []
        start = 0

        while start < n:
            end = min(start + max_r, n)
            # If this is the final chunk and it's smaller than min_r, shift start backward
            if end == n and (end - start) < min_r and n >= min_r:
                adjusted_start = max(0, n - max(min_r, min(max_r, end - start + overlap)))
                if windows and adjusted_start <= (start - stride):
                    # Already fully covered by previous window
                    break
                windows.append(rounds[adjusted_start:n])
                break
            windows.append(rounds[start:end])
            if end == n:
                break
            start += stride

        final_windows: list[list[tuple[dict[str, str], dict[str, str]]]] = []
        for w in windows:
            final_windows.extend(_split_by_chars(w))
        return final_windows

    def _apply_system_prompt(self, messages: list[dict[str, str]], contact: str) -> list[dict[str, str]]:
        if not self.cfg.system_prompt:
            return messages
        sys_text = self.cfg.system_prompt.replace("{contact}", contact or "朋友")
        return [{"role": "system", "content": sys_text}] + messages

    def run(self, sessions: list[SessionRecord]) -> CleanResult:
        """Execute full cleaning pipeline and return cleaned SFT, RAG, splits, stats, and audit."""
        self._rng = random.Random(self.cfg.seed)
        stats = CleanStats()
        audit_samples: list[AuditSample] = []

        include_set = set(self.cfg.include_contacts)
        exclude_set = set(self.cfg.exclude_contacts)

        rag_sessions: list[SessionRecord] = []
        sft_candidates: list[SessionRecord] = []

        stats.input_sessions = len(sessions)

        for sess in sessions:
            raw_contact = sess.contact_remark
            if include_set and raw_contact not in include_set:
                stats.contact_filtered_sessions += 1
                continue
            if exclude_set and raw_contact in exclude_set:
                stats.contact_filtered_sessions += 1
                continue

            # Redact contact remark if configured
            contact = raw_contact
            if self.cfg.redact_contact_remark and contact:
                contact, c_mods = self.rules.redact_text(contact)
                for m in c_mods:
                    stats.modifications_by_type[m] += 1

            # Drop any pre-existing system messages (we re-inject configured system_prompt at the end)
            chat_msgs = [m for m in sess.messages if m["role"] in ("user", "assistant")]
            stats.input_messages += len(chat_msgs)
            for m in chat_msgs:
                if m["role"] == "user":
                    stats.input_user_messages += 1
                else:
                    stats.input_assistant_messages += 1
                    stats.input_asst_chars_total += len(m["content"])
                    if self.rules.is_filler(m["content"]):
                        stats.input_asst_filler_msgs += 1

            # --- Stage 1 & 2: Redact + Dirty-content clean + split at dropped turns ---
            sub_turn_lists: list[list[dict[str, str]]] = []
            cur_turns: list[dict[str, str]] = []
            had_split = False

            for m in chat_msgs:
                res = self.rules.clean_message(m["role"], m["content"])
                for mod in res.modifications:
                    stats.modifications_by_type[mod] += 1

                if res.dropped:
                    stats.dropped_messages_by_reason[res.drop_reason] += 1
                    self._add_audit(
                        audit_samples,
                        stage="dirty_filter",
                        reason=res.drop_reason,
                        contact=contact,
                        before={"role": m["role"], "content": m["content"][:300]},
                    )
                    if self.cfg.split_session_on_dropped_turn:
                        if cur_turns:
                            sub_turn_lists.append(cur_turns)
                            cur_turns = []
                            had_split = True
                else:
                    if res.modifications:
                        self._add_audit(
                            audit_samples,
                            stage="message_modified",
                            reason=",".join(sorted(set(res.modifications))),
                            contact=contact,
                            before={"role": m["role"], "content": m["content"][:220]},
                            after={"role": m["role"], "content": res.text[:220]},
                        )
                    cur_turns.append({"role": m["role"], "content": res.text})

            if cur_turns:
                sub_turn_lists.append(cur_turns)
            if had_split and len(sub_turn_lists) > 1:
                stats.sessions_split_on_dirty += 1

            # --- Stage 3: Role alternation normalization ---
            normalized_segments: list[list[dict[str, str]]] = []
            for sub in sub_turn_lists:
                normalized_segments.extend(self._normalize_turns(sub, stats))

            # Save cleaned & privacy-safe full segments for RAG (before filler downsampling / short slicing)
            for seg_idx, seg in enumerate(normalized_segments):
                rag_sessions.append(
                    SessionRecord(
                        session_id=sess.session_id,
                        contact_remark=contact,
                        messages=seg,
                        source_file=sess.source_file,
                        meta={"source_session_id": sess.session_id, "segment_index": seg_idx},
                    )
                )

            # --- Stage 4 & 5: Sliding window + Filler downsampling ---
            for seg_idx, seg in enumerate(normalized_segments):
                rounds = _pair_into_rounds(seg)
                if len(rounds) < self.cfg.min_rounds_to_keep:
                    stats.dropped_too_short_sessions += 1
                    continue

                # Sliding window first on long conversations, so we evaluate filler density per compact window!
                was_long = self.cfg.enable_sliding_window and (
                    len(rounds) > self.cfg.max_window_rounds
                    or _rounds_char_len(rounds) > self.cfg.max_session_chars
                )
                windows = self._slice_sliding_windows(rounds)
                if was_long and len(windows) > 1:
                    stats.long_sessions_windowed += 1
                    stats.windows_generated_from_long += len(windows)

                for win_idx, win_rounds in enumerate(windows):
                    if len(win_rounds) < self.cfg.min_rounds_to_keep:
                        stats.dropped_too_short_sessions += 1
                        continue

                    if self.cfg.enable_filler_downsampling:
                        n_rounds = len(win_rounds)
                        asst_filler_flags = [self.rules.is_filler(a["content"]) for _, a in win_rounds]
                        filler_ratio = sum(asst_filler_flags) / n_rounds
                        avg_user_len = sum(len(u["content"]) for u, _ in win_rounds) / n_rounds
                        avg_asst_len = sum(len(a["content"]) for _, a in win_rounds) / n_rounds

                        # Rule A: Pure low-info short back-and-forth (e.g. user: 到了 -> assistant: 好的)
                        is_low_info_short = (
                            self.cfg.drop_low_info_short_sessions
                            and n_rounds <= self.cfg.low_info_max_rounds
                            and all(asst_filler_flags)
                            and avg_user_len <= self.cfg.low_info_max_user_avg_chars
                            and avg_asst_len <= self.cfg.low_info_max_asst_avg_chars
                        )
                        if is_low_info_short:
                            stats.dropped_low_info_sessions += 1
                            self._add_audit(
                                audit_samples,
                                stage="filler_filter",
                                reason="low_info_short_session",
                                contact=contact,
                                before=_rounds_to_messages(win_rounds),
                            )
                            continue

                        # Rule B: Filler-heavy window -> deterministic probabilistic downsampling
                        is_protected_rich = (
                            filler_ratio < 0.75
                            and avg_asst_len > self.cfg.filler_rich_asst_avg_protect
                        )
                        if filler_ratio >= self.cfg.filler_session_ratio_threshold and not is_protected_rich:
                            if self._rng.random() >= self.cfg.filler_keep_rate:
                                stats.downsampled_filler_sessions += 1
                                self._add_audit(
                                    audit_samples,
                                    stage="filler_downsample",
                                    reason=f"filler_ratio_{filler_ratio:.2f}",
                                    contact=contact,
                                    before=_rounds_to_messages(win_rounds)[:4],
                                )
                                continue
                            else:
                                stats.kept_filler_sessions += 1

                    win_msgs = self._apply_system_prompt(_rounds_to_messages(win_rounds), contact)
                    sft_candidates.append(
                        SessionRecord(
                            session_id=sess.session_id,
                            contact_remark=contact,
                            messages=win_msgs,
                            source_file=sess.source_file,
                            meta={
                                "source_session_id": sess.session_id,
                                "segment_index": seg_idx,
                                "window_index": win_idx,
                                "rounds": len(win_rounds),
                            },
                        )
                    )

        # --- Stage 6: Exact deduplication ---
        cleaned_sessions: list[SessionRecord] = []
        seen_hashes: set[str] = set()
        for rec in sft_candidates:
            if self.cfg.deduplicate:
                key = "\x1e".join(f"{m['role']}\x1f{m['content']}" for m in rec.messages)
                h = hashlib.sha256(key.encode("utf-8")).hexdigest()
                if h in seen_hashes:
                    stats.deduplicated_sessions += 1
                    continue
                seen_hashes.add(h)
            cleaned_sessions.append(rec)

        # --- Output statistics ---
        stats.output_sessions = len(cleaned_sessions)
        for rec in cleaned_sessions:
            chat_only = [m for m in rec.messages if m["role"] in ("user", "assistant")]
            stats.output_messages += len(chat_only)
            rounds_cnt = len(chat_only) // 2
            stats.output_rounds += rounds_cnt
            stats.output_rounds_hist[rounds_cnt] += 1
            if rec.contact_remark:
                stats.output_contacts[rec.contact_remark] += 1
            for m in chat_only:
                if m["role"] == "assistant":
                    c = m["content"]
                    stats.output_asst_chars_total += len(c)
                    if self.rules.is_filler(c):
                        stats.output_asst_filler_msgs += 1
                    if len(c.strip()) <= 6:
                        stats.output_top_short_asst[c.strip()] += 1

        # --- Leakage-free group split (group by source_session_id so overlapping windows stay together!) ---
        train_sessions, valid_sessions = self._split_train_valid(cleaned_sessions)
        stats.train_sessions = len(train_sessions)
        stats.valid_sessions = len(valid_sessions)

        return CleanResult(
            cleaned_sessions=cleaned_sessions,
            rag_sessions=rag_sessions,
            train_sessions=train_sessions,
            valid_sessions=valid_sessions,
            stats=stats,
            audit_samples=audit_samples,
        )

    def _split_train_valid(
        self, sessions: list[SessionRecord]
    ) -> tuple[list[SessionRecord], list[SessionRecord]]:
        if not sessions or self.cfg.valid_ratio <= 0.0:
            return list(sessions), []

        groups: dict[int, list[SessionRecord]] = {}
        for rec in sessions:
            gid = int(rec.meta.get("source_session_id", rec.session_id))
            groups.setdefault(gid, []).append(rec)

        group_ids = list(groups.keys())
        split_rng = random.Random(self.cfg.seed + 1009)
        split_rng.shuffle(group_ids)

        target_valid = max(1, int(round(len(sessions) * self.cfg.valid_ratio)))
        train: list[SessionRecord] = []
        valid: list[SessionRecord] = []

        for gid in group_ids:
            items = groups[gid]
            if len(valid) < target_valid and (len(train) > 0 or len(group_ids) > 1):
                valid.extend(items)
            else:
                train.extend(items)

        # Ensure train is never empty
        if not train and valid:
            train, valid = valid, []

        return train, valid
