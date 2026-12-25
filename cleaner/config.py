"""Configuration dataclasses and loader for CyberStand corpus cleaner."""

from __future__ import annotations

import json
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any


DEFAULT_FILLER_WORDS: list[str] = [
    # 极高频通用敷衍 / 应答词
    "嗯", "嗯嗯", "嗯呐", "嗯呢", "嗯哼",
    "好", "好的", "好滴", "好哒", "好呀", "好嘞", "好哦", "好吧", "行", "行的", "行吧", "可以",
    "收到", "了解", "明白", "知道", "知道了", "懂了", "懂",
    "ok", "okay", "okok", "okokok", "kk", "k", "o", "yes", "no", "yep", "nope", "nice", "good",
    "1", "11", "111", "6", "66", "666", "6666", "66666", "666666", "88", "886",
    "对", "对的", "对啊", "对呀", "对滴", "是的", "是啊", "是吧", "确实", "没错", "还真是",
    "哦", "哦哦", "噢", "噢噢", "哦这样", "这样", "这样啊", "啊", "啊啊", "啊这", "啊？", "呃", "额",
    "哈哈", "哈哈哈", "哈哈哈哈", "呵呵", "嘿嘿", "嘻嘻", "xswl", "hhh", "hhhh", "xd", "lol", "lmao",
    "不是", "没", "没有", "没事", "没关系", "算了", "随便", "都行", "看你",
    "早", "早安", "晚安", "拜拜", "拜", "走了", "到了", "来了", "来", "去吧", "在", "在的",
    "？", "?", "？？", "??", "！", "!", "...", "……", "。", "（", "(",
    "草", "卧槽", "我草", "我去", "牛", "牛逼", "nb", "wow", "呜呜", "呜呜呜", "泪目",
]


@dataclass
class CleanerConfig:
    """All configurable cleaning rules for cyber-twin chat corpora."""

    # --- 1. 联系人与会话级基础过滤 ---
    include_contacts: list[str] = field(default_factory=list)
    exclude_contacts: list[str] = field(default_factory=list)
    # 仅在输入为原始微信导出 JSON（带 timestamp）时生效
    raw_merge_gap_sec: int = 180
    raw_session_gap_sec: int = 1800

    # --- 2. 隐私与敏感信息脱敏 ---
    enable_secret_redaction: bool = True
    enable_pii_regex: bool = True
    sensitive_words_path: str = "config/sensitive_words.json"
    redact_contact_remark: bool = True

    # --- 3. 刷屏/复读压缩（在超长判定前执行） ---
    enable_repetition_compression: bool = True
    max_char_repeat: int = 6          # 例如 哈哈哈哈哈哈哈哈 -> 哈哈哈哈哈哈
    max_emoji_repeat: int = 3         # 例如 [流泪]x30 -> [流泪][流泪][流泪] 或 😋x20 -> 😋😋😋
    max_phrase_repeat: int = 3        # 例如 失败了x50 -> 失败了失败了失败了

    # --- 4. “非本人表达”脏内容剔除 ---
    filter_share_codes: bool = True           # 淘宝/抖音/小红书/B站/京东/拼多多分享口令
    filter_urls: bool = True                  # 纯 URL 行直接剔除，行内 URL 按 inline_url_action 处理
    inline_url_action: str = "strip"          # "strip" (移除URL保留人话) | "drop_line" | "drop_msg" | "keep"
    filter_courier_numbers: bool = True       # 快递单号（顺丰/圆通/中通/京东等）
    filter_system_artifacts: bool = True      # 微信系统提示、残留占位符行（[图片]/[语音]等）
    filter_markdown_ai_paste: bool = True     # 复制粘贴的 AI 回复/Markdown 表格与标题文档
    filter_code_and_logs: bool = True         # 复制粘贴的代码块、Traceback、报错日志
    max_assistant_chars: int = 300            # 本人单条回复最大字数（超出判定为复制粘贴文案）
    max_user_chars: int = 450                 # 对方单条消息最大字数
    max_lines_per_message: int = 35           # 单条合并消息最大行数
    split_session_on_dropped_turn: bool = True  # 丢弃脏轮次时切分会话，避免上下文错位

    # --- 5. 角色规范化 ---
    merge_consecutive_same_role: bool = True  # 合并连续同角色消息，确保严格 user/assistant 交替
    require_user_start: bool = True
    require_assistant_end: bool = True

    # --- 6. 高频敷衍词降采样 & 低信息量会话剔除 ---
    enable_filler_downsampling: bool = True
    filler_words: list[str] = field(default_factory=lambda: list(DEFAULT_FILLER_WORDS))
    filler_short_char_threshold: int = 2      # 归一化后 <= 该字数且非特殊白名单视为极短敷衍
    treat_pure_emoji_as_filler: bool = True   # 纯 [表情] 或纯 Unicode Emoji 回复视为敷衍
    drop_low_info_short_sessions: bool = True # 直接丢弃整段低信息量短互回（如 user:到了 -> assistant:好的）
    low_info_max_rounds: int = 2              # 低信息量短会话最大轮数（1轮 = user+assistant）
    low_info_max_user_avg_chars: int = 10     # 低信息量短会话中对方平均字数上限
    low_info_max_asst_avg_chars: int = 4      # 低信息量短会话中本人平均字数上限
    filler_session_ratio_threshold: float = 0.6  # 会话内本人敷衍回复占比 >= 此值触发降采样
    filler_rich_asst_avg_protect: int = 15       # 若敷衍占比 < 0.75 且本人平均回复字数超过此值，豁免降采样（防误杀优质双轮聊）
    filler_keep_rate: float = 0.08            # 敷衍型会话保留比例（默认 8%，推荐 5%~10%）

    # --- 7. 滑动窗口切分过长对话 ---
    enable_sliding_window: bool = True
    min_window_rounds: int = 4                # 切分后每个窗口最少轮数（仅针对被切分的长对话）
    max_window_rounds: int = 12               # 单个片段最大轮数（1轮 = 1 user + 1 assistant）
    window_overlap_rounds: int = 2            # 相邻窗口重叠轮数（建议 1~2 轮）
    max_session_chars: int = 3200             # 单个片段总字符数上限（防超长撑爆显存）
    min_rounds_to_keep: int = 1               # 最终保留的最少轮数（设为 2 可过滤所有单轮碎聊）

    # --- 8. 去重、输出与数据集切分 ---
    deduplicate: bool = True
    seed: int = 42
    system_prompt: str = ""                   # 可选注入 system prompt，支持 {contact} 占位符
    output_format: str = "openai"             # "openai" (messages) | "sharegpt" (conversations)
    keep_metadata: bool = False               # 主输出是否保留 contact_remark 等元信息
    valid_ratio: float = 0.1                  # train/valid 切分时的验证集比例
    audit_sample_limit: int = 300             # 审计文件最多保存多少条被丢弃/修改样例

    def validate(self) -> None:
        if self.inline_url_action not in {"strip", "drop_line", "drop_msg", "keep"}:
            raise ValueError(f"Invalid inline_url_action: {self.inline_url_action}")
        if self.output_format not in {"openai", "sharegpt"}:
            raise ValueError(f"Invalid output_format: {self.output_format}")
        if not (0.0 <= self.filler_keep_rate <= 1.0):
            raise ValueError("filler_keep_rate must be between 0.0 and 1.0")
        if not (0.0 <= self.valid_ratio < 1.0):
            raise ValueError("valid_ratio must be in [0.0, 1.0)")
        if self.enable_sliding_window:
            if self.max_window_rounds < 2:
                raise ValueError("max_window_rounds must be >= 2")
            if self.window_overlap_rounds >= self.max_window_rounds:
                raise ValueError("window_overlap_rounds must be < max_window_rounds")
            if self.min_window_rounds > self.max_window_rounds:
                raise ValueError("min_window_rounds must be <= max_window_rounds")


def load_config(config_path: str | Path | None = None) -> CleanerConfig:
    """Load CleanerConfig from JSON file (ignoring comment keys starting with '_')."""
    cfg = CleanerConfig()
    if config_path is None:
        cfg.validate()
        return cfg

    path = Path(config_path)
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Config file must contain a JSON object: {path}")

    valid_fields = {f.name for f in fields(CleanerConfig)}
    for key, value in raw.items():
        if key.startswith("_"):
            continue
        if key not in valid_fields:
            raise ValueError(f"Unknown config option '{key}' in {path}")
        setattr(cfg, key, value)

    cfg.validate()
    return cfg


def load_sensitive_words(path: str | Path | None) -> tuple[dict[str, str], list[tuple[str, str]]]:
    """
    Load sensitive word mapping from JSON.

    Supported formats:
      1) Flat dict: {"真实姓名": "小王", "某小区": "某小区A"}
      2) Optional "_regex" dict for custom regex rules:
         {"_regex": {"学号\\d{8}": "学号[已脱敏]"}}
    Keys starting with "_" (other than "_regex") are ignored as comments.
    """
    if not path:
        return {}, []
    p = Path(path)
    if not p.is_file():
        return {}, []

    raw = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Sensitive words file must be a JSON object: {p}")

    literal_map: dict[str, str] = {}
    regex_rules: list[tuple[str, str]] = []

    for k, v in raw.items():
        if k == "_regex":
            if isinstance(v, dict):
                for pat, repl in v.items():
                    if pat and isinstance(repl, str):
                        regex_rules.append((pat, repl))
            continue
        if k.startswith("_"):
            continue
        if not k or not isinstance(v, str):
            continue
        literal_map[k] = v

    return literal_map, regex_rules
