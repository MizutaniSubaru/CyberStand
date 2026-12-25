#!/usr/bin/env python3
"""
CyberStand 赛博分身语料深度清洗工具 (纯本地离线、零第三方依赖)

支持输入：
  - OpenAI messages 格式 JSONL / JSON（如 WebUI 导出的 cyber_twin_corpus.jsonl）
  - ShareGPT conversations 格式 JSONL / JSON
  - 原始微信 WebUI 导出 JSON（含 contact + timestamp/is_self 消息数组）
  - 多个文件或整个目录

输出：
  - 清洗后的 JSONL / JSON（按输出文件后缀自动选择）
  - 可选 train.jsonl + valid.jsonl（按原会话分组切分，防止滑动窗口重叠导致数据泄露，直接适配 mlx-lm / LLaMA-Factory）
  - 可选 RAG 记忆语料（保留完整脱敏对话，不做短窗切分与激进降采样）
  - 可选 JSON 体检报告 + 被丢弃/修改样例审计文件（方便肉眼抽查有无误杀）
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from cleaner.config import CleanerConfig, load_config, load_sensitive_words
from cleaner.io_utils import load_sessions, write_records
from cleaner.pipeline import CleaningPipeline
from cleaner.report import format_terminal_report, write_audit_samples, write_report

ROOT_DIR = Path(__file__).resolve().parent


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="clean_corpus.py",
        description="CyberStand 赛博分身微信语料深度清洗工具（接收 JSON/JSONL，输出清洗后训练语料）",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "-i", "--input",
        nargs="+",
        required=True,
        help="输入 JSON/JSONL 文件或目录（支持传入多个）",
    )
    p.add_argument(
        "-o", "--output",
        default="",
        help="主清洗输出路径（.jsonl 或 .json）；未指定且非 --inspect-only 时默认写入 output/cleaned_corpus.jsonl",
    )
    p.add_argument(
        "-c", "--config",
        default=str(ROOT_DIR / "config" / "cleaner_config.json"),
        help="清洗规则 JSON 配置文件路径",
    )
    p.add_argument(
        "-s", "--sensitive-words",
        default="",
        help="自定义敏感词替换表 JSON 路径（覆盖配置文件中的 sensitive_words_path）",
    )
    p.add_argument(
        "--split-dir",
        default="",
        help="输出 train.jsonl + valid.jsonl 的目录（适配 mlx-lm / LLaMA-Factory）",
    )
    p.add_argument(
        "--valid-ratio",
        type=float,
        default=None,
        help="验证集比例（默认读取配置 0.1）",
    )
    p.add_argument(
        "--rag-output",
        default="",
        help="可选：输出脱敏后的完整对话语料路径，用于 RAG 事实记忆检索",
    )
    p.add_argument(
        "--report",
        default="",
        help="可选：输出 JSON 格式清洗统计报告路径",
    )
    p.add_argument(
        "--audit-dropped",
        default="",
        help="可选：导出被丢弃/修改的抽样样例（JSONL）供人工复核",
    )
    p.add_argument(
        "--inspect-only",
        action="store_true",
        help="仅跑数据体检与清洗效果预览，不写出清洗后的语料文件",
    )

    # 常用快捷覆盖参数
    p.add_argument(
        "--format",
        choices=["openai", "sharegpt"],
        default=None,
        help="输出对话格式（openai=messages，sharegpt=conversations）",
    )
    p.add_argument(
        "--keep-metadata",
        action="store_true",
        default=None,
        help="主输出保留 contact_remark 与窗口元信息（train/valid 切分始终保持纯净训练格式）",
    )
    p.add_argument(
        "--filler-keep-rate",
        type=float,
        default=None,
        help="高频敷衍型会话保留比例，如 0.08 表示保留 8%%",
    )
    p.add_argument(
        "--min-window-rounds",
        type=int,
        default=None,
        help="滑动窗口最小轮数",
    )
    p.add_argument(
        "--max-window-rounds",
        type=int,
        default=None,
        help="滑动窗口最大轮数（1轮 = 1 user + 1 assistant）",
    )
    p.add_argument(
        "--window-overlap",
        type=int,
        default=None,
        help="相邻滑动窗口重叠轮数",
    )
    p.add_argument(
        "--min-rounds",
        type=int,
        default=None,
        help="最终保留会话的最少轮数（设为 2 可过滤单轮碎聊）",
    )
    p.add_argument(
        "--max-asst-chars",
        type=int,
        default=None,
        help="本人单条回复最大字数上限",
    )
    p.add_argument(
        "--max-user-chars",
        type=int,
        default=None,
        help="对方单条消息最大字数上限",
    )
    p.add_argument(
        "--system-prompt",
        default=None,
        help="可选注入 system prompt（支持 {contact} 占位符）",
    )
    p.add_argument(
        "--seed",
        type=int,
        default=None,
        help="随机种子（保证降采样与训练切分可复现）",
    )
    return p


def resolve_path(raw: str, base: Path) -> Path:
    p = Path(raw)
    return p if p.is_absolute() else (base / p)


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    cfg_path = Path(args.config) if args.config else None
    if cfg_path and not cfg_path.is_file():
        print(f"[WARN] 未找到配置文件 {cfg_path}，将使用内置默认规则。", file=sys.stderr)
        cfg = CleanerConfig()
    else:
        cfg = load_config(cfg_path)

    # Apply CLI overrides
    if args.sensitive_words:
        cfg.sensitive_words_path = args.sensitive_words
    if args.valid_ratio is not None:
        cfg.valid_ratio = args.valid_ratio
    if args.format is not None:
        cfg.output_format = args.format
    if args.keep_metadata is not None:
        cfg.keep_metadata = args.keep_metadata
    if args.filler_keep_rate is not None:
        cfg.filler_keep_rate = args.filler_keep_rate
    if args.min_window_rounds is not None:
        cfg.min_window_rounds = args.min_window_rounds
    if args.max_window_rounds is not None:
        cfg.max_window_rounds = args.max_window_rounds
    if args.window_overlap is not None:
        cfg.window_overlap_rounds = args.window_overlap
    if args.min_rounds is not None:
        cfg.min_rounds_to_keep = args.min_rounds
    if args.max_asst_chars is not None:
        cfg.max_assistant_chars = args.max_asst_chars
    if args.max_user_chars is not None:
        cfg.max_user_chars = args.max_user_chars
    if args.system_prompt is not None:
        cfg.system_prompt = args.system_prompt
    if args.seed is not None:
        cfg.seed = args.seed
    cfg.validate()

    # Load custom sensitive words
    sw_path = resolve_path(cfg.sensitive_words_path, ROOT_DIR) if cfg.sensitive_words_path else None
    sensitive_literals, sensitive_regexes = load_sensitive_words(sw_path)
    if sw_path and sw_path.is_file():
        print(
            f"[INFO] 已加载自定义脱敏词表: {sw_path} "
            f"(词条 {len(sensitive_literals)} 个, 正则 {len(sensitive_regexes)} 条)"
        )
    elif cfg.sensitive_words_path:
        print(f"[INFO] 未找到自定义脱敏词表 ({sw_path})，跳过词表替换，仅执行内置正则脱敏。")

    # Load input sessions
    sessions = load_sessions(
        args.input,
        merge_gap_sec=cfg.raw_merge_gap_sec,
        session_gap_sec=cfg.raw_session_gap_sec,
    )
    print(f"[INFO] 已读取输入会话: {len(sessions)} 条 (来自 {len(args.input)} 个输入路径)")

    # Run pipeline
    pipeline = CleaningPipeline(
        cfg,
        sensitive_literals=sensitive_literals,
        sensitive_regexes=sensitive_regexes,
    )
    result = pipeline.run(sessions)

    # Print summary dashboard
    print(format_terminal_report(result.stats, inspect_only=args.inspect_only))

    # Write optional report / audit even in inspect-only mode
    if args.report:
        write_report(result.stats, args.report)
        print(f"[OK] 体检统计报告已写入: {args.report}")
    if args.audit_dropped:
        write_audit_samples(result.audit_samples, args.audit_dropped)
        print(f"[OK] 清洗审计样例已写入: {args.audit_dropped} ({len(result.audit_samples)} 条)")

    if args.inspect_only:
        return 0

    # Write cleaned outputs
    output_path = args.output or str(ROOT_DIR / "output" / "cleaned_corpus.jsonl")
    write_records(
        result.cleaned_sessions,
        output_path,
        output_format=cfg.output_format,
        keep_metadata=cfg.keep_metadata,
    )
    print(f"[OK] 清洗后主语料已写入: {output_path} ({len(result.cleaned_sessions)} 条)")

    if args.split_dir:
        split_dir = Path(args.split_dir)
        train_path = split_dir / "train.jsonl"
        valid_path = split_dir / "valid.jsonl"
        write_records(
            result.train_sessions,
            train_path,
            output_format=cfg.output_format,
            keep_metadata=False,
        )
        write_records(
            result.valid_sessions,
            valid_path,
            output_format=cfg.output_format,
            keep_metadata=False,
        )
        print(
            f"[OK] SFT 训练/验证集已写入: {train_path} ({len(result.train_sessions)} 条), "
            f"{valid_path} ({len(result.valid_sessions)} 条)"
        )

    if args.rag_output:
        write_records(
            result.rag_sessions,
            args.rag_output,
            output_format="openai",
            keep_metadata=True,
        )
        print(f"[OK] RAG 脱敏记忆语料已写入: {args.rag_output} ({len(result.rag_sessions)} 条)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
