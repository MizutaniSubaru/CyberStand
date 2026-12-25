"""Reporting, terminal dashboard, and audit sample export utilities."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .pipeline import AuditSample, CleanStats


def stats_to_dict(stats: CleanStats) -> dict[str, Any]:
    """Convert CleanStats into a JSON-serializable summary dictionary."""
    in_asst = max(1, stats.input_assistant_messages)
    out_asst = max(1, stats.output_rounds)

    return {
        "overview": {
            "input_sessions": stats.input_sessions,
            "input_messages": stats.input_messages,
            "input_user_messages": stats.input_user_messages,
            "input_assistant_messages": stats.input_assistant_messages,
            "output_sessions": stats.output_sessions,
            "output_messages": stats.output_messages,
            "output_rounds": stats.output_rounds,
            "session_retention_rate": round(stats.output_sessions / max(1, stats.input_sessions), 4),
            "message_retention_rate": round(stats.output_messages / max(1, stats.input_messages), 4),
            "train_sessions": stats.train_sessions,
            "valid_sessions": stats.valid_sessions,
        },
        "quality_shift": {
            "input_asst_avg_chars": round(stats.input_asst_chars_total / in_asst, 2),
            "output_asst_avg_chars": round(stats.output_asst_chars_total / out_asst, 2),
            "input_asst_filler_ratio": round(stats.input_asst_filler_msgs / in_asst, 4),
            "output_asst_filler_ratio": round(stats.output_asst_filler_msgs / out_asst, 4),
        },
        "filtering_details": {
            "contact_filtered_sessions": stats.contact_filtered_sessions,
            "dropped_messages_by_reason": dict(stats.dropped_messages_by_reason.most_common()),
            "modifications_by_type": dict(stats.modifications_by_type.most_common()),
            "sessions_split_on_dirty": stats.sessions_split_on_dirty,
            "consecutive_role_merges": stats.consecutive_merges,
            "dropped_low_info_sessions": stats.dropped_low_info_sessions,
            "downsampled_filler_sessions": stats.downsampled_filler_sessions,
            "kept_filler_sessions": stats.kept_filler_sessions,
            "dropped_too_short_sessions": stats.dropped_too_short_sessions,
            "long_sessions_windowed": stats.long_sessions_windowed,
            "windows_generated_from_long": stats.windows_generated_from_long,
            "deduplicated_sessions": stats.deduplicated_sessions,
        },
        "distributions": {
            "output_rounds_histogram": {str(k): v for k, v in sorted(stats.output_rounds_hist.items())},
            "output_top_short_asst": dict(stats.output_top_short_asst.most_common(20)),
            "output_contacts": dict(stats.output_contacts.most_common(30)),
        },
    }


def format_terminal_report(stats: CleanStats, inspect_only: bool = False) -> str:
    """Render a concise human-readable report for CLI output."""
    d = stats_to_dict(stats)
    ov = d["overview"]
    qs = d["quality_shift"]
    fd = d["filtering_details"]

    mode_tag = "【仅体检预览 / 未写入语料】" if inspect_only else "【清洗完成】"
    lines = [
        f"\n==================== CyberStand 语料清洗报告 {mode_tag} ====================",
        f"会话数量 : {ov['input_sessions']} → {ov['output_sessions']} (保留率 {ov['session_retention_rate']*100:.1f}%)",
        f"消息条数 : {ov['input_messages']} → {ov['output_messages']} (总有效轮次 {ov['output_rounds']} 轮)",
        f"训练切分 : train={ov['train_sessions']} 条 / valid={ov['valid_sessions']} 条 (按原会话分组防泄露)",
        "--------------------------------------------------------------------------------",
        f"本人平均回复长度 : {qs['input_asst_avg_chars']:.1f} 字 → {qs['output_asst_avg_chars']:.1f} 字",
        f"本人敷衍回复占比 : {qs['input_asst_filler_ratio']*100:.1f}% → {qs['output_asst_filler_ratio']*100:.1f}%",
        "--------------------------------------------------------------------------------",
        "规则触发统计:",
        f"  • 连续同角色合并        : {fd['consecutive_role_merges']} 次",
        f"  • 脏轮次触发会话切分    : {fd['sessions_split_on_dirty']} 次",
        f"  • 整段低信息量短聊丢弃  : {fd['dropped_low_info_sessions']} 段",
        f"  • 敷衍型会话降采样丢弃  : {fd['downsampled_filler_sessions']} 段 (抽样保留 {fd['kept_filler_sessions']} 段)",
        f"  • 过长对话滑动窗口切分  : {fd['long_sessions_windowed']} 段 → 生成 {fd['windows_generated_from_long']} 个紧凑窗口",
        f"  • 完全重复片段去重      : {fd['deduplicated_sessions']} 段",
    ]

    if fd["dropped_messages_by_reason"]:
        lines.append("  • 整条脏消息丢弃明细:")
        for k, v in fd["dropped_messages_by_reason"].items():
            lines.append(f"      - {k}: {v}")

    if fd["modifications_by_type"]:
        lines.append("  • 行级剥离 / 脱敏 / 压缩明细:")
        for k, v in fd["modifications_by_type"].items():
            lines.append(f"      - {k}: {v}")

    top_short = d["distributions"]["output_top_short_asst"]
    if top_short:
        preview = ", ".join(f"{k}({v})" for k, v in list(top_short.items())[:12])
        lines.append(f"  • 清洗后高频短回复 Top12: {preview}")

    lines.append("================================================================================\n")
    return "\n".join(lines)


def write_report(stats: CleanStats, report_path: str | Path) -> None:
    p = Path(report_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(
        json.dumps(stats_to_dict(stats), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def write_audit_samples(samples: list[AuditSample], audit_path: str | Path) -> None:
    p = Path(audit_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        for s in samples:
            f.write(json.dumps(asdict(s), ensure_ascii=False) + "\n")
