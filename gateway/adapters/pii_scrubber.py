"""
PII Scrubber — Personally Identifiable Information redaction
PII 脱敏模块——个人身份信息自动清洗

Why do we need this? / 为什么需要这个？
  The visual verifiers (Vv, Vt) use OCR to read text from images. If an image
  contains personal information (ID cards, receipts, medical documents), that
  text could end up in the verifier's feedback string, and from there it might
  be stored in Redis or passed to downstream models — both are unacceptable.

  视觉验证器（Vv、Vt）会对图片进行 OCR 识别，如果图片包含个人信息
  （如身份证、收据、医疗文件），识别出的文本可能出现在验证器的
  feedback 字段里，进而被存入 Redis 或传给下游模型——这两种情况都不允许。

Integration point / 接入位置（设计文档要求）：
  AFTER the verifier returns text  →  BEFORE writing to Redis cache
  在验证器返回文本之后               写入 Redis 缓存之前

Approach / 实现方式：
  Regex-based matching — no heavy NLP dependencies required.
  Works for both Chinese and English PII patterns.
  基于正则表达式匹配，不需要重型 NLP 依赖，同时支持中英文 PII 格式。

PII types handled / 处理的 PII 类型：
  - Phone numbers (China mobile + international) / 手机号（中国 + 国际）
  - Email addresses / 邮箱地址
  - Chinese national ID numbers / 中国居民身份证号
  - Credit / debit card numbers / 银行卡号
  - IPv4 addresses / IPv4 地址
  - Passport numbers / 护照号
"""
import re
import logging
from typing import Optional

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# PII Pattern Registry / PII 模式注册表
#
# Each entry: (compiled_regex, replacement_label)
# 每条：(编译好的正则表达式, 替换占位符)
# ─────────────────────────────────────────────────────────────────────────────

_PII_PATTERNS: list[tuple[re.Pattern, str]] = [

    # Chinese mobile phone: 1[3-9] followed by 9 digits
    # 中国手机号：1[3-9] 开头，后跟 9 位数字
    (
        re.compile(r"\b1[3-9]\d{9}\b"),
        "[PHONE]",
    ),

    # International phone: +country_code with 7-15 digits
    # 国际电话：+国家代码 后跟 7-15 位数字（含可选分隔符）
    (
        re.compile(r"\+\d{1,3}[\s\-]?\(?\d{1,4}\)?[\s\-]?\d{3,4}[\s\-]?\d{4,10}"),
        "[PHONE]",
    ),

    # Email address (RFC-5321 simplified)
    # 邮箱地址（简化版 RFC-5321 规则）
    (
        re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b"),
        "[EMAIL]",
    ),

    # Chinese national ID: 18 chars, last may be X
    # 中国居民身份证：18 位，最后一位可能是 X
    (
        re.compile(r"\b\d{17}[\dXx]\b"),
        "[ID_NUMBER]",
    ),

    # Credit/debit card: 13-19 digit sequences (with optional spaces or dashes)
    # 银行卡号：13-19 位数字（可含空格或短横线分隔）
    (
        re.compile(r"\b(?:\d[ \-]?){13,18}\d\b"),
        "[CARD_NUMBER]",
    ),

    # IPv4 address
    # IPv4 地址
    (
        re.compile(
            r"\b(?:(?:25[0-5]|2[0-4]\d|[01]?\d\d?)\.){3}"
            r"(?:25[0-5]|2[0-4]\d|[01]?\d\d?)\b"
        ),
        "[IP_ADDRESS]",
    ),

    # Chinese passport: G/E + 8 digits, or international format
    # 中国护照：G/E + 8 位数字，或国际通用格式
    (
        re.compile(r"\b[GEge]\d{8}\b"),
        "[PASSPORT]",
    ),
]


def scrub(text: Optional[str]) -> Optional[str]:
    """
    Replace all detected PII patterns in a text string with safe placeholders.
    把文本中所有检测到的 PII 替换成安全的占位符。

    This function is designed to be fast and safe:
    该函数设计为快速且安全：
    - Returns None immediately if input is None / 输入为 None 时立即返回 None
    - Never raises exceptions (logs warnings on unexpected errors)
      永不抛出异常（遇到意外错误只记录警告）
    - Original text is not modified if no PII is found
      没有发现 PII 时返回原文，不做任何修改

    :param text: Raw text from a verifier's feedback field, possibly containing PII.
                 来自验证器 feedback 字段的原始文本，可能含有 PII。
    :return:     Scrubbed text with PII replaced by labels like [PHONE], [EMAIL].
                 PII 被替换为 [PHONE]、[EMAIL] 等标签后的文本。
    """
    if text is None:
        return None

    try:
        scrubbed = text
        redactions: list[str] = []

        for pattern, label in _PII_PATTERNS:
            # Find all matches before replacing — used only for logging
            # 替换前先找出所有匹配项，仅用于日志记录
            matches = pattern.findall(scrubbed)
            if matches:
                redactions.append(f"{label}×{len(matches)}")
                scrubbed = pattern.sub(label, scrubbed)

        if redactions:
            # Log that PII was found and scrubbed, but do NOT log the actual values
            # 记录发现并清洗了 PII，但绝对不记录实际内容
            logger.warning(
                "PII detected and redacted before caching / "
                "发现 PII 已在写入缓存前清洗: %s",
                ", ".join(redactions),
            )

        return scrubbed

    except Exception as exc:
        # Never let scrubbing failure crash the main flow
        # 脱敏失败绝不能让主推理流程崩溃
        logger.error(
            "PII scrubbing error (returning original text) / "
            "PII 脱敏出错（返回原始文本）: %s", exc,
        )
        return text


def scrub_dict(data: dict, fields: list[str]) -> dict:
    """
    Apply scrub() to specific string fields in a dict, returning a new dict.
    对 dict 中指定的字符串字段执行脱敏，返回新的 dict（不修改原始数据）。

    :param data:   Dict to scrub / 待脱敏的字典
    :param fields: List of field names to scrub / 需要脱敏的字段名列表
    :return:       New dict with the specified fields scrubbed.
                   指定字段已脱敏的新字典。

    Example / 示例：
        scrub_dict({"is_valid": True, "feedback": "Call 13812345678"}, ["feedback"])
        → {"is_valid": True, "feedback": "Call [PHONE]"}
    """
    return {
        k: (scrub(v) if k in fields and isinstance(v, str) else v)
        for k, v in data.items()
    }
