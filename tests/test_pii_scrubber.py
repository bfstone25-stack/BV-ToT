"""
Unit tests for gateway/adapters/pii_scrubber.py
PII 脱敏模块的单元测试

These tests verify that all PII patterns are correctly detected and replaced,
and that edge cases (None input, no PII, partial matches) are handled safely.
验证所有 PII 模式能被正确检测和替换，以及边界情况的安全处理。
"""
import pytest
from gateway.adapters.pii_scrubber import scrub, scrub_dict


class TestScrubBasicTypes:
    """Verify each PII type is correctly redacted. / 验证每种 PII 类型都能被正确脱敏。"""

    def test_chinese_phone_number(self):
        """Chinese mobile numbers (1[3-9]XXXXXXXXX) must be redacted.
        中国手机号（1[3-9]XXXXXXXXX 格式）必须被脱敏。"""
        assert scrub("Contact 13812345678 for details") == "Contact [PHONE] for details"
        assert scrub("Tel: 19987654321") == "Tel: [PHONE]"

    def test_email_address(self):
        """Email addresses must be redacted. / 邮箱地址必须被脱敏。"""
        assert scrub("Send to alice@example.com please") == "Send to [EMAIL] please"
        assert scrub("user.name+tag@sub.domain.org") == "[EMAIL]"

    def test_chinese_id_number(self):
        """Chinese 18-digit ID numbers must be redacted.
        中国 18 位居民身份证号必须被脱敏。"""
        assert "[ID_NUMBER]" in scrub("ID: 110101199001011234")
        assert "[ID_NUMBER]" in scrub("证件号: 11010119900101123X")

    def test_credit_card_number(self):
        """Credit card numbers must be redacted. / 银行卡号必须被脱敏。"""
        result = scrub("Card: 6222021234567890123")
        assert "[CARD_NUMBER]" in result

    def test_ipv4_address(self):
        """IPv4 addresses must be redacted. / IPv4 地址必须被脱敏。"""
        assert scrub("Server at 192.168.1.100") == "Server at [IP_ADDRESS]"

    def test_passport_number(self):
        """Chinese passport numbers must be redacted. / 中国护照号必须被脱敏。"""
        assert scrub("Passport: G12345678") == "Passport: [PASSPORT]"


class TestScrubEdgeCases:
    """Test boundary conditions. / 测试边界情况。"""

    def test_none_input_returns_none(self):
        """scrub(None) must return None without raising.
        scrub(None) 必须返回 None，不能抛异常。"""
        assert scrub(None) is None

    def test_empty_string_unchanged(self):
        """Empty string should be returned unchanged. / 空字符串应原样返回。"""
        assert scrub("") == ""

    def test_no_pii_unchanged(self):
        """Text without PII should be returned unchanged.
        不含 PII 的文本应原样返回。"""
        text = "The dog is sitting on the mat near the window."
        assert scrub(text) == text

    def test_multiple_pii_in_one_string(self):
        """Multiple PII types in one string should all be redacted.
        同一段文本中多种 PII 都应该被脱敏。"""
        text = "Call 13812345678 or email alice@test.com"
        result = scrub(text)
        assert "[PHONE]" in result
        assert "[EMAIL]" in result
        assert "13812345678" not in result
        assert "alice@test.com" not in result


class TestScrubDict:
    """Test the scrub_dict helper. / 测试 scrub_dict 辅助函数。"""

    def test_only_specified_fields_are_scrubbed(self):
        """Only fields listed in `fields` should be scrubbed.
        只有 fields 列表中指定的字段才会被脱敏，其他字段保持不变。"""
        data = {
            "is_valid": True,
            "confidence": 0.9,
            "feedback": "User called 13812345678",
        }
        result = scrub_dict(data, fields=["feedback"])
        assert result["is_valid"] is True           # Unchanged / 未变
        assert result["confidence"] == 0.9          # Unchanged / 未变
        assert "[PHONE]" in result["feedback"]       # Scrubbed / 已脱敏
        assert "13812345678" not in result["feedback"]

    def test_non_string_fields_are_untouched(self):
        """Non-string field values should never be modified.
        非字符串类型的字段值不应被修改。"""
        data = {"count": 42, "flag": True, "text": "hello 13812345678"}
        result = scrub_dict(data, fields=["text", "count"])
        assert result["count"] == 42     # int stays int / 整数保持不变
        assert result["flag"] is True    # bool stays bool / 布尔值保持不变
