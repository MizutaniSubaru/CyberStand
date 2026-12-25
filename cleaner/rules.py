"""Text cleaning, redaction, dirty-content detection, and filler classification rules."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from typing import Pattern

from .config import CleanerConfig


# --- Invisible / Control Characters ---
_ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\u2060\ufeff\u00ad]")

# --- Privacy & Secret Patterns ---
_SECRET_RULES: list[tuple[str, Pattern[str], str]] = [
    # Proxy node URIs (vless/vmess/trojan/ss/ssr/hysteria2/tuic)
    (
        "proxy_uri",
        re.compile(
            r"(?:vless|vmess|trojan|ss|ssr|hysteria2?|tuic)://[^\s\"'<>]+",
            re.IGNORECASE,
        ),
        "[代理节点已脱敏]",
    ),
    # Bearer / JWT tokens
    (
        "jwt_token",
        re.compile(
            r"(?:Bearer\s+)?eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}(?:\.[A-Za-z0-9_-]+)?",
        ),
        "[令牌已脱敏]",
    ),
    # Well-known API / Cloud keys (OpenAI/Anthropic/Supabase/GitHub/Google/AWS/Slack)
    (
        "api_key",
        re.compile(
            r"\b(?:sk-(?:proj-|ant-)?[A-Za-z0-9_-]{16,}|sb_(?:publishable|secret)_[A-Za-z0-9_-]{16,}|gh[pousr]_[A-Za-z0-9]{20,}|AIza[0-9A-Za-z_-]{30,}|AKIA[0-9A-Z]{16}|xox[baprs]-[A-Za-z0-9-]{16,})\b"
        ),
        "[密钥已脱敏]",
    ),
    # Sensitive URL query/fragment params
    (
        "url_secret_param",
        re.compile(
            r"([?&#/](?:access_token|token|api_key|apikey|secret|password|passwd|auth|key)=)[^\s&\"'<>]{8,}",
            re.IGNORECASE,
        ),
        r"\1[已脱敏]",
    ),
]

_PII_RULES: list[tuple[str, Pattern[str], str]] = [
    # Chinese mobile numbers
    ("phone", re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)"), "[手机号]"),
    # Chinese 18-digit resident ID
    ("id_card", re.compile(r"(?<!\d)[1-9]\d{5}(?:19|20)\d{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])\d{3}[\dXx](?!\d)"), "[身份证号]"),
    # Bank card (16-19 digits, NOT preceded by '/' or '_' to avoid Twitter/URL status IDs)
    ("bank_card", re.compile(r"(?<![/\w])(?:\d{4}[\s-]?){3,4}\d{3,4}(?![/\w])"), "[卡号]"),
    # Email address
    ("email", re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"), "[邮箱]"),
    # Verification codes & passwords
    ("verify_code", re.compile(r"(验证码|校验码|动态码|取件码)([^\d\n]{0,6})\d{4,8}"), r"\1\2[已脱敏]"),
    ("password", re.compile(r"(密码|pwd|password)([:：\s是=]{0,4})[A-Za-z0-9!@#$%^&*_.+\-]{4,32}", re.IGNORECASE), r"\1\2[已脱敏]"),
]

# Context-aware standalone random credential token (only when message mentions 密码/账号/token/key/[邮箱])
_CREDENTIAL_CTX_RE = re.compile(r"(?:密码|账号|管理员|token|secret|key|\[邮箱\])", re.IGNORECASE)
_HIGH_ENTROPY_TOKEN_RE = re.compile(r"^[A-Za-z0-9_!@#$%^&*\-]{14,48}$")


def _looks_like_random_password_line(line: str) -> bool:
    if not _HIGH_ENTROPY_TOKEN_RE.match(line):
        return False
    has_upper = any(c.isupper() for c in line)
    has_lower = any(c.islower() for c in line)
    has_digit = any(c.isdigit() for c in line)
    if not (has_upper and has_lower and has_digit):
        return False
    # Count case/digit class transitions (random strings transition frequently; normal CamelCase words rarely do)
    def _cls(c: str) -> int:
        if c.isupper():
            return 1
        if c.islower():
            return 2
        if c.isdigit():
            return 3
        return 4

    transitions = sum(1 for a, b in zip(line, line[1:]) if _cls(a) != _cls(b))
    return transitions >= 6

# --- E-commerce / Social Share Codes & Links ---
_SHARE_LINE_PATTERNS: list[Pattern[str]] = [
    re.compile(r"【(?:淘宝|京东|拼多多|小红书|抖音|快手|美团|饿了么|闲鱼|天猫|得物|微博|知乎)】"),
    re.compile(r"【[^】]{2,60}[-—](?:哔哩哔哩|抖音|小红书|知乎|微博)】"),
    re.compile(r"(?:复制打开(?:抖音|淘宝|小红书|快手|拼多多)|长按复制.{0,8}(?:打开|口令|链接)|复制(?:这条|此条|整段|本段|以上|下方)(?:信息|内容|文字|口令))"),
    re.compile(r"(?:点击链接直接打开|淘宝搜索直接打开|打开淘宝(?:App|APP)?(?:搜索|查看)?|打开抖音(?:App|APP)?|打开小红书(?:App|APP)?)"),
    re.compile(r"[¥￥₴\$€¢][A-Za-z0-9]{6,16}[¥￥₴\$€¢]"),
    re.compile(
        r"https?://(?:e\.tb\.cn|s\.tb\.cn|m\.tb\.cn|v\.douyin\.com|xhslink\.com|b23\.tv|u\.jd\.com|item\.m\.jd\.com|mobile\.yangkeduo\.com|dpurl\.cn|s\.click\.taobao\.com)/[^\s]*",
        re.IGNORECASE,
    ),
    re.compile(r"\d\.\d{2}\s+[A-Za-z@]{2,}:/\s*"),  # 抖音分享常见前缀 "9.71 gOx:/ ..."
]

# --- URLs (including URLs that contain redaction placeholders like [已脱敏]/[卡号]) ---
_URL_PART = r"(?:\[(?:已脱敏|卡号|手机号|邮箱|密钥已脱敏|令牌已脱敏|代理节点已脱敏)\]|[^\s\u4e00-\u9fff\"'<>（）【】])"
_URL_RE = re.compile(
    rf"(?:https?://{_URL_PART}+|www\.[A-Za-z0-9.-]+\.[A-Za-z]{{2,}}(?:/{_URL_PART}*)?)",
    re.IGNORECASE,
)

# --- Courier / Tracking Numbers ---
_COURIER_RE = re.compile(
    r"(?<![A-Za-z0-9])(?:"
    r"SF\d{12,15}|"          # 顺丰
    r"YT\d{13}|"             # 圆通
    r"ZT\d{12,14}|"          # 中通
    r"JD[A-Z0-9]{10,15}|"    # 京东
    r"JT\d{13}|"             # 极兔
    r"DPK\d{12}|"            # 德邦
    r"EMS\d{10,13}|"         # EMS
    r"7[3578]\d{12}|"        # 中通/圆通纯数字
    r"4[36]\d{11,13}|"       # 韵达
    r"77\d{13}"              # 申通
    r")(?![A-Za-z0-9])",
    re.IGNORECASE,
)

# --- WeChat System Artifacts & Residual Placeholders ---
_SYSTEM_ARTIFACT_LINE_RE = re.compile(
    r"^(?:"
    r"\[(?:图片|语音|视频|动画表情|表情|链接|聊天记录|位置|转账|红包|文件|名片|小程序|音乐|通话|视频通话|语音通话|引用|合并转发的聊天记录)\]|"
    r"\[(?:手机号|身份证号|卡号|邮箱|已脱敏|密钥已脱敏|令牌已脱敏|代理节点已脱敏)\]|"
    r".{0,16}(?:撤回了一条消息|拍了拍|修改群名为|邀请.+加入了群聊)|"
    r"以上是打招呼的内容|"
    r"你已添加了.+，现在可以开始聊天了|"
    r"你们已经是好友了.*|"
    r"收到一个红包，请在手机上查看|"
    r"当前版本不支持查看此消息.*"
    r")$"
)

# --- Code / Error Logs / Stack Traces ---
_CODE_LOG_SIGNALS: list[Pattern[str]] = [
    re.compile(r"Traceback \(most recent call last\):"),
    re.compile(r"^\s*File \".+\", line \d+, in ", re.M),
    re.compile(r"```[\s\S]*?```"),
    re.compile(r"^\s*(?:def |class |async def |function |const |let |var |import |from .+ import |#include |package |public class )", re.M),
    re.compile(r"\b(?:NullPointerException|Segmentation fault|EXC_BAD_ACCESS|SyntaxError|TypeError|ValueError|KeyError|RuntimeError|ModuleNotFoundError)\b"),
    re.compile(r"^\s*at\s+[A-Za-z0-9_.$<>]+\s+\([^)]+:\d+:\d+\)", re.M),
    re.compile(r"\b(?:SELECT\s+.+\s+FROM\s+|INSERT\s+INTO\s+|CREATE\s+TABLE\s+)", re.IGNORECASE),
    re.compile(r"(?:The \w+ deploy errored|Diagnosis\n-\s*Relevant error lines|Solutions \(pick the one)", re.IGNORECASE),
]

# --- Repetition Compression ---
_WECHAT_EMOJI_TOKEN_RE = re.compile(r"\[[^\]]{1,10}\]")
_REPEAT_WECHAT_EMOJI_RE = re.compile(r"(\[[^\]]{1,10}\])\1{3,}")
_REPEAT_PHRASE_RE = re.compile(r"([^\n]{2,12}?)\1{3,}")
_REPEAT_CHAR_RE = re.compile(r"(.)\1{3,}")

# --- Filler Detection Helpers ---
_PURE_WECHAT_EMOJI_RE = re.compile(r"^(?:\s*\[[^\]]{1,10}\]\s*)+$")
_PURE_LAUGH_RE = re.compile(r"^[哈呵嘿嘻hxw]+$", re.IGNORECASE)
_PURE_XK_RE = re.compile(r"^(?:xk|hh|ha|he|awsl|xswl|66|233)+$", re.IGNORECASE)
_PURE_DIGITS_PUNCT_RE = re.compile(r"^[\d\s\W_]+$", re.UNICODE)
_TRIM_PUNCT_RE = re.compile(
    r"^[\s\.,!?;:~～…·—\-_（）()【】\[\]\"'“”‘’？?！!。，、；：]+|"
    r"[\s\.,!?;:~～…·—\-_（）()【】\[\]\"'“”‘’？?！!。，、；：]+$"
)


def _is_emoji_char(ch: str) -> bool:
    cp = ord(ch)
    if (
        0x1F300 <= cp <= 0x1FAFF
        or 0x2600 <= cp <= 0x27BF
        or 0xFE00 <= cp <= 0xFE0F
        or cp in (0x200D, 0x20E3)
    ):
        return True
    return unicodedata.category(ch) == "So"


def is_pure_unicode_emoji(text: str) -> bool:
    stripped = "".join(ch for ch in text if not ch.isspace())
    if not stripped:
        return False
    return all(_is_emoji_char(ch) for ch in stripped)


def _is_markdown_ai_paste(text: str) -> bool:
    """Detect copy-pasted LLM / Markdown formatted reports or meeting notes."""
    if len(text) < 120:
        return False
    score = 0
    if re.search(r"^#{1,4}\s+\S+", text, re.M):
        score += 2
    if text.count("**") >= 4:
        score += 2
    if re.search(r"^\|.+\|.+\|$", text, re.M):
        score += 2
    if len(re.findall(r"^\s*(?:[-*]|\d+\.)\s+\S+", text, re.M)) >= 3:
        score += 1
    if text.count("`") >= 4:
        score += 1
    return score >= 3


def _is_code_or_log(text: str) -> bool:
    """Detect copy-pasted source code, stack traces, or deployment error logs."""
    hits = 0
    for pat in _CODE_LOG_SIGNALS:
        if pat.search(text):
            hits += 1
    if hits >= 2:
        return True
    # Single strong signal if message is fairly long or multi-line
    if hits == 1 and (len(text) >= 120 or text.count("\n") >= 4):
        return True
    # Dense JSON/code punctuation heuristic for long dumps (ignore WeChat [表情] brackets)
    no_emoji = _WECHAT_EMOJI_TOKEN_RE.sub("", text)
    if len(no_emoji) >= 200:
        sym_count = sum(no_emoji.count(c) for c in "{}[];=<>")
        if sym_count / len(no_emoji) > 0.12:
            return True
    return False


@dataclass
class MessageCleanResult:
    text: str
    dropped: bool = False
    drop_reason: str = ""
    modifications: list[str] = field(default_factory=list)


class RuleEngine:
    """Applies configured privacy, dirty-content, repetition, and filler rules."""

    def __init__(
        self,
        config: CleanerConfig,
        sensitive_literals: dict[str, str] | None = None,
        sensitive_regexes: list[tuple[str, str]] | None = None,
    ) -> None:
        self.cfg = config
        self.filler_set = {w.strip().lower() for w in config.filler_words if w.strip()}

        # Build longest-match-first single regex for custom sensitive words
        self._sensitive_map: dict[str, str] = dict(sensitive_literals or {})
        self._sensitive_literal_re: Pattern[str] | None = None
        if self._sensitive_map:
            sorted_keys = sorted(self._sensitive_map.keys(), key=len, reverse=True)
            self._sensitive_literal_re = re.compile(
                "|".join(re.escape(k) for k in sorted_keys)
            )

        self._sensitive_regexes: list[tuple[Pattern[str], str]] = []
        for pat_str, repl in (sensitive_regexes or []):
            self._sensitive_regexes.append((re.compile(pat_str), repl))

    def redact_text(self, text: str) -> tuple[str, list[str]]:
        """Apply secrets, PII regexes, and custom sensitive word dictionary."""
        mods: list[str] = []
        out = _ZERO_WIDTH_RE.sub("", text).replace("\r\n", "\n").replace("\r", "\n")

        if self.cfg.enable_secret_redaction:
            for name, pat, repl in _SECRET_RULES:
                new_out, n = pat.subn(repl, out)
                if n > 0:
                    out = new_out
                    mods.append(f"redact_{name}")
            if _CREDENTIAL_CTX_RE.search(out):
                lines = out.split("\n")
                replaced_pwd = False
                for idx, ln in enumerate(lines):
                    if _looks_like_random_password_line(ln.strip()):
                        lines[idx] = "[密钥已脱敏]"
                        replaced_pwd = True
                if replaced_pwd:
                    out = "\n".join(lines)
                    mods.append("redact_random_password")

        if self.cfg.enable_pii_regex:
            for name, pat, repl in _PII_RULES:
                new_out, n = pat.subn(repl, out)
                if n > 0:
                    out = new_out
                    mods.append(f"redact_{name}")

        if self._sensitive_literal_re is not None:
            def _sub_literal(m: re.Match[str]) -> str:
                return self._sensitive_map[m.group(0)]

            new_out, n = self._sensitive_literal_re.subn(_sub_literal, out)
            if n > 0:
                out = new_out
                mods.append("redact_custom_word")

        for pat, repl in self._sensitive_regexes:
            new_out, n = pat.subn(repl, out)
            if n > 0:
                out = new_out
                mods.append("redact_custom_regex")

        return out, mods

    def compress_repetitions(self, text: str) -> tuple[str, bool]:
        """Collapse pathological spam repetitions while keeping natural chat tone."""
        if not self.cfg.enable_repetition_compression:
            return text, False

        orig = text
        # 1. WeChat bracket emojis: [流泪][流泪]... -> max_emoji_repeat
        max_e = self.cfg.max_emoji_repeat
        text = _REPEAT_WECHAT_EMOJI_RE.sub(lambda m: m.group(1) * max_e, text)

        # 2. Repeated short phrases: 失败了x50 -> 失败了x3 (skip if pure single char handled below)
        max_p = self.cfg.max_phrase_repeat
        def _cap_phrase(m: re.Match[str]) -> str:
            unit = m.group(1)
            # Don't crush short ASCII words that are just spaces or single repeated char
            if len(set(unit)) == 1:
                return m.group(0)
            full_len = len(m.group(0))
            repeats = full_len // len(unit)
            if repeats > max_p:
                return unit * max_p
            return m.group(0)

        text = _REPEAT_PHRASE_RE.sub(_cap_phrase, text)

        # 3. Single repeated characters (Unicode emoji vs normal char)
        max_c = self.cfg.max_char_repeat
        def _cap_char(m: re.Match[str]) -> str:
            ch = m.group(1)
            run_len = len(m.group(0))
            limit = max_e if _is_emoji_char(ch) else max_c
            if run_len > limit:
                return ch * limit
            return m.group(0)

        text = _REPEAT_CHAR_RE.sub(_cap_char, text)
        return text, (text != orig)

    def _is_share_line(self, line: str) -> bool:
        return any(p.search(line) for p in _SHARE_LINE_PATTERNS)

    def clean_message(self, role: str, content: str) -> MessageCleanResult:
        """Run full redaction + line-level stripping + message-level dirty check."""
        mods: list[str] = []

        # Step 1: Privacy & secret redaction first (never leak raw secrets even in logs)
        text, redact_mods = self.redact_text(content)
        mods.extend(redact_mods)

        # Step 2: Check message-level code / error logs / AI Markdown BEFORE line stripping
        if self.cfg.filter_code_and_logs and _is_code_or_log(text):
            return MessageCleanResult("", dropped=True, drop_reason="code_or_error_log", modifications=mods)

        if self.cfg.filter_markdown_ai_paste and _is_markdown_ai_paste(text):
            return MessageCleanResult("", dropped=True, drop_reason="markdown_ai_paste", modifications=mods)

        # Step 3: Line-by-line cleaning (preserves human lines inside merged bubbles!)
        kept_lines: list[str] = []
        drop_whole_msg_reason = ""

        for raw_line in text.split("\n"):
            line = raw_line.strip()
            if not line:
                continue

            # System artifacts / pure redaction placeholders
            if self.cfg.filter_system_artifacts and _SYSTEM_ARTIFACT_LINE_RE.match(line):
                mods.append("strip_system_or_placeholder_line")
                continue

            # E-commerce / social share codes
            if self.cfg.filter_share_codes and self._is_share_line(line):
                mods.append("strip_share_code_line")
                continue

            # Courier tracking numbers
            if self.cfg.filter_courier_numbers and _COURIER_RE.search(line):
                without_courier = _COURIER_RE.sub("", line).strip(" ,，。:：;；")
                mods.append("strip_courier_number")
                if not without_courier:
                    continue
                line = without_courier

            # URLs
            if self.cfg.filter_urls and _URL_RE.search(line):
                without_url = _URL_RE.sub("", line).strip(" ,，。:：;；()（）[]【】")
                if not without_url:
                    mods.append("strip_pure_url_line")
                    continue
                action = self.cfg.inline_url_action
                if action == "drop_msg":
                    drop_whole_msg_reason = "contains_url"
                    break
                elif action == "drop_line":
                    mods.append("strip_url_line")
                    continue
                elif action == "strip":
                    mods.append("strip_inline_url")
                    line = re.sub(r"\s{2,}", " ", without_url).strip()

            # Re-check if line became purely a redaction token after stripping
            if self.cfg.filter_system_artifacts and _SYSTEM_ARTIFACT_LINE_RE.match(line):
                mods.append("strip_system_or_placeholder_line")
                continue

            if line:
                kept_lines.append(line)

        if drop_whole_msg_reason:
            return MessageCleanResult("", dropped=True, drop_reason=drop_whole_msg_reason, modifications=mods)

        if not kept_lines:
            # Determine most specific drop reason
            if "strip_share_code_line" in mods:
                reason = "pure_share_code"
            elif "strip_pure_url_line" in mods or "strip_url_line" in mods:
                reason = "pure_url"
            elif "strip_courier_number" in mods:
                reason = "pure_courier_number"
            elif any(m.startswith("redact_") for m in mods):
                reason = "pure_secret_or_pii"
            elif "strip_system_or_placeholder_line" in mods:
                reason = "system_artifact"
            else:
                reason = "empty_after_clean"
            return MessageCleanResult("", dropped=True, drop_reason=reason, modifications=mods)

        cleaned = "\n".join(kept_lines)

        # Step 4: Compress excessive spam repetitions BEFORE max-length check
        cleaned, compressed = self.compress_repetitions(cleaned)
        if compressed:
            mods.append("compress_repetition")

        # Step 5: Message length & line-count limits (copy-paste essays/forwards)
        max_chars = self.cfg.max_assistant_chars if role == "assistant" else self.cfg.max_user_chars
        if len(cleaned) > max_chars:
            return MessageCleanResult(
                "",
                dropped=True,
                drop_reason=f"overlong_{role}",
                modifications=mods,
            )

        if len(kept_lines) > self.cfg.max_lines_per_message:
            return MessageCleanResult(
                "",
                dropped=True,
                drop_reason=f"too_many_lines_{role}",
                modifications=mods,
            )

        return MessageCleanResult(cleaned, dropped=False, modifications=mods)

    def is_filler(self, text: str) -> bool:
        """Return True if a reply is a short/low-information filler."""
        s = text.strip()
        if not s:
            return True

        # Pure WeChat bracket emojis: [难过], [捂脸][捂脸]
        if self.cfg.treat_pure_emoji_as_filler and _PURE_WECHAT_EMOJI_RE.match(s):
            return True

        # Pure Unicode emojis: 😂, 🤔🤔
        if self.cfg.treat_pure_emoji_as_filler and is_pure_unicode_emoji(s):
            return True

        # Pure digits / punctuation: ？, ???, 666, 1
        if _PURE_DIGITS_PUNCT_RE.match(s):
            return True

        # Normalize for lexicon match (collapse newlines & trim punctuation)
        flat = re.sub(r"\s+", "", s).lower()
        if flat in self.filler_set:
            return True

        core = _TRIM_PUNCT_RE.sub("", flat)
        if not core:
            return True
        if core in self.filler_set:
            return True

        # Pure laughter / repetitive internet filler (哈哈哈哈哈, xkxkxk, hhhhh)
        if _PURE_LAUGH_RE.match(core) or _PURE_XK_RE.match(core):
            return True

        # Multi-line where EVERY line is itself a filler (e.g. "嗯\n好的\n[强]")
        lines = [ln.strip() for ln in s.split("\n") if ln.strip()]
        if len(lines) > 1 and all(self.is_filler(ln) for ln in lines):
            return True

        # Ultra-short reply (<= threshold chars after removing punctuation)
        if len(core) <= self.cfg.filler_short_char_threshold:
            return True

        return False
