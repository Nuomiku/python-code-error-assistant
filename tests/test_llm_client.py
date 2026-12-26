"""提示词构造、Ollama 传输层与严格三段解析的单元测试（不访问真实网络）。"""

from __future__ import annotations

import io
import json
import socket
import unittest
import urllib.error
from unittest.mock import patch

from config import Settings
from llm_client import (
    LLMResponseFormatError,
    LLMServiceError,
    AnalysisSections,
    build_messages,
    build_payload,
    parse_sections,
    request_model,
    summarize_sections,
)


CANONICAL = """【问题位置】
第 3 行 if 语句末尾缺少冒号。
【原因】
if 的条件后面必须以冒号结束，才能开始缩进的语句块。
【修改建议】
把第 3 行改为 `if score >= 60:`，再运行检查。
"""


class FakeResponse:
    def __init__(self, body: bytes) -> None:
        self.body = body

    def __enter__(self) -> "FakeResponse":
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def read(self) -> bytes:
        return self.body


class PromptAndPayloadTests(unittest.TestCase):
    def setUp(self) -> None:
        self.settings = Settings(
            base_url="http://127.0.0.1:11434/",
            model="test-model:3b",
            timeout_seconds=5.0,
            temperature=0.2,
            top_p=0.75,
            num_predict=321,
            num_ctx=2048,
        )
        self.code = 'if score >= 60\n    print("及格")\n'
        self.check_result = {
            "conclusion": "程序先给出结论：if 语句缺少冒号。",
            "issues": [{"check": "colon", "line": 1, "message": "缺少 ':'"}],
        }

    def test_system_prompt_requires_exact_three_sections_and_forbids_rewrite(self) -> None:
        messages = build_messages(self.code, self.check_result)
        system = messages[0]["content"]
        for label in ("【问题位置】", "【原因】", "【修改建议】"):
            self.assertIn(label, system)
        self.assertIn("不要重写整段代码", system)
        self.assertIn("480 个字符", system)
        self.assertIn("不能只写一个行号", system)
        self.assertIn("纯风格或格式偏好一律不算错误", system)
        self.assertIn("不要为了显得有用而虚构错误", system)
        self.assertIn("未发现确定的问题", system)

    def test_user_prompt_contains_code_chinese_checks_and_line_numbers(self) -> None:
        messages = build_messages(self.code, self.check_result)
        self.assertEqual([m["role"] for m in messages], ["system", "user"])
        user = messages[1]["content"]
        self.assertIn("程序先给出结论：if 语句缺少冒号。", user)
        self.assertIn("print(\"及格\")", user)
        self.assertIn("2 |     print", user)  # second physical line gets line number 2
        self.assertIn("不要重写整段代码", user)
        self.assertNotIn("\\u7f3a", user)  # 中文没有被转成 ASCII 转义

    def test_payload_uses_configured_model_options_and_non_stream(self) -> None:
        payload = build_payload(self.code, self.check_result, self.settings)
        self.assertEqual(payload["model"], "test-model:3b")
        self.assertFalse(payload["stream"])
        self.assertEqual(payload["options"]["temperature"], 0.2)
        self.assertEqual(payload["options"]["top_p"], 0.75)
        self.assertEqual(payload["options"]["num_predict"], 321)
        self.assertEqual(payload["options"]["num_ctx"], 2048)
        self.assertEqual(len(payload["messages"]), 2)


class RequestModelTests(unittest.TestCase):
    def setUp(self) -> None:
        self.settings = Settings(
            base_url="http://127.0.0.1:11434",
            model="test-model:3b",
            timeout_seconds=7.5,
        )
        self.code = "print('你好')\n"
        self.checks = {"conclusion": "机械检查通过"}

    def test_success_sends_post_and_returns_raw_content(self) -> None:
        body = json.dumps(
            {"message": {"role": "assistant", "content": CANONICAL}}, ensure_ascii=False
        ).encode("utf-8")
        with patch(
            "llm_client.urllib.request.urlopen", return_value=FakeResponse(body)
        ) as mocked:
            raw = request_model(self.code, self.checks, self.settings)
        self.assertEqual(raw, CANONICAL)
        request = mocked.call_args.args[0]
        self.assertEqual(request.full_url, "http://127.0.0.1:11434/api/chat")
        self.assertEqual(request.method, "POST")
        self.assertEqual(mocked.call_args.kwargs["timeout"], 7.5)
        sent = json.loads(request.data.decode("utf-8"))
        self.assertEqual(sent["model"], "test-model:3b")
        self.assertIn("print('你好')", request.data.decode("utf-8"))

    def test_legacy_response_field_is_accepted(self) -> None:
        body = json.dumps({"response": "兼容文本"}, ensure_ascii=False).encode("utf-8")
        with patch("llm_client.urllib.request.urlopen", return_value=FakeResponse(body)):
            self.assertEqual(
                request_model(self.code, self.checks, self.settings), "兼容文本"
            )

    def test_connection_refused_has_actionable_hint(self) -> None:
        with patch(
            "llm_client.urllib.request.urlopen",
            side_effect=urllib.error.URLError(ConnectionRefusedError("refused")),
        ):
            with self.assertRaises(LLMServiceError) as caught:
                request_model(self.code, self.checks, self.settings)
        self.assertIn("无法连接模型服务", str(caught.exception))
        self.assertIn("ollama serve", str(caught.exception))

    def test_timeout_has_readable_message(self) -> None:
        with patch(
            "llm_client.urllib.request.urlopen",
            side_effect=TimeoutError("timed out"),
        ):
            with self.assertRaises(LLMServiceError) as caught:
                request_model(self.code, self.checks, self.settings)
        self.assertIn("响应超时", str(caught.exception))
        self.assertIn("7.5", str(caught.exception))

    def test_socket_timeout_inside_url_error(self) -> None:
        with patch(
            "llm_client.urllib.request.urlopen",
            side_effect=urllib.error.URLError(socket.timeout("timed out")),
        ):
            with self.assertRaises(LLMServiceError) as caught:
                request_model(self.code, self.checks, self.settings)
        self.assertIn("响应超时", str(caught.exception))

    def test_http_404_suggests_ollama_pull(self) -> None:
        error = urllib.error.HTTPError(
            "http://127.0.0.1:11434/api/chat",
            404,
            "Not Found",
            hdrs={},
            fp=io.BytesIO(b'{"error":"model test-model:3b not found"}'),
        )
        with patch("llm_client.urllib.request.urlopen", side_effect=error):
            with self.assertRaises(LLMServiceError) as caught:
                request_model(self.code, self.checks, self.settings)
        message = str(caught.exception)
        self.assertIn("HTTP 404", message)
        self.assertIn("model test-model:3b not found", message)
        self.assertIn("ollama pull test-model:3b", message)

    def test_http_500_without_json_is_still_readable(self) -> None:
        error = urllib.error.HTTPError(
            "http://127.0.0.1:11434/api/chat",
            500,
            "Internal Server Error",
            hdrs={},
            fp=io.BytesIO(b"server exploded"),
        )
        with patch("llm_client.urllib.request.urlopen", side_effect=error):
            with self.assertRaises(LLMServiceError) as caught:
                request_model(self.code, self.checks, self.settings)
        self.assertIn("HTTP 500", str(caught.exception))

    def test_invalid_json_envelope(self) -> None:
        with patch(
            "llm_client.urllib.request.urlopen",
            return_value=FakeResponse(b"<html>not json</html>"),
        ):
            with self.assertRaises(LLMServiceError) as caught:
                request_model(self.code, self.checks, self.settings)
        self.assertIn("不是有效 JSON", str(caught.exception))

    def test_missing_content_is_service_error(self) -> None:
        with patch(
            "llm_client.urllib.request.urlopen",
            return_value=FakeResponse(b'{"message": {}}'),
        ):
            with self.assertRaises(LLMServiceError):
                request_model(self.code, self.checks, self.settings)

    def test_error_field_is_service_error(self) -> None:
        body = '{"error":"boom"}'.encode("utf-8")
        with patch("llm_client.urllib.request.urlopen", return_value=FakeResponse(body)):
            with self.assertRaises(LLMServiceError) as caught:
                request_model(self.code, self.checks, self.settings)
        self.assertIn("boom", str(caught.exception))

    def test_empty_content_is_format_error_and_keeps_raw(self) -> None:
        body = b'{"message":{"content":"   "}}'
        with patch("llm_client.urllib.request.urlopen", return_value=FakeResponse(body)):
            with self.assertRaises(LLMResponseFormatError) as caught:
                request_model(self.code, self.checks, self.settings)
        self.assertEqual(caught.exception.raw_answer, "   ")
        self.assertIn("空回答", str(caught.exception))


class ParseSectionsTests(unittest.TestCase):
    def test_canonical_three_sections(self) -> None:
        result = parse_sections(CANONICAL)
        self.assertIsInstance(result, AnalysisSections)
        self.assertIn("第 3 行", result.problem_location)
        self.assertIn("冒号", result.cause)
        self.assertIn("if score >= 60:", result.suggestions)
        self.assertEqual(
            set(result.to_dict()), {"problem_location", "cause", "suggestions"}
        )

    def test_inline_labels_are_supported(self) -> None:
        raw = "问题位置：第2行缺少冒号\n原因：语句块头部需要冒号\n修改建议：在行末补上 :\n"
        result = parse_sections(raw)
        self.assertEqual(result.problem_location, "第2行缺少冒号")
        self.assertEqual(result.suggestions, "在行末补上 :")

    def test_markdown_heading_and_bold_decorations_are_tolerated(self) -> None:
        raw = (
            "### **【问题位置】**\n第1行括号不配对\n"
            "### **原因：**\n右侧缺少一个圆括号\n"
            "**修改建议：**\n在末尾补 `)`\n"
        )
        result = parse_sections(raw)
        self.assertIn("括号", result.problem_location)
        self.assertIn("末尾补", result.suggestions)

    def test_missing_third_section_is_rejected(self) -> None:
        raw = "【问题位置】\n第2行\n【原因】\n缺少冒号\n"
        with self.assertRaises(LLMResponseFormatError) as caught:
            parse_sections(raw)
        self.assertIn("缺少 “修改建议”", str(caught.exception))
        self.assertEqual(caught.exception.raw_answer, raw)

    def test_out_of_order_sections_are_rejected(self) -> None:
        raw = "【原因】\n缺少括号\n【问题位置】\n第2行\n【修改建议】\n补括号\n"
        with self.assertRaises(LLMResponseFormatError) as caught:
            parse_sections(raw)
        self.assertIn("顺序", str(caught.exception))

    def test_duplicate_heading_is_rejected(self) -> None:
        raw = "【问题位置】\n第1行\n【原因】\n原因一\n【原因】\n原因二\n【修改建议】\n补上\n"
        with self.assertRaises(LLMResponseFormatError) as caught:
            parse_sections(raw)
        self.assertIn("重复", str(caught.exception))

    def test_preamble_is_rejected(self) -> None:
        with self.assertRaises(LLMResponseFormatError) as caught:
            parse_sections("好的，下面是分析：\n" + CANONICAL)
        self.assertIn("之前出现了非空内容", str(caught.exception))

    def test_code_fence_before_heading_is_rejected(self) -> None:
        with self.assertRaises(LLMResponseFormatError):
            parse_sections("```\n" + CANONICAL + "\n```\n")

    def test_empty_section_body_is_rejected(self) -> None:
        raw = "【问题位置】\n\n【原因】\n原因\n【修改建议】\n改法\n"
        with self.assertRaises(LLMResponseFormatError) as caught:
            parse_sections(raw)
        self.assertIn("只有标题，没有内容", str(caught.exception))

    def test_extra_markdown_heading_is_rejected(self) -> None:
        raw = CANONICAL.replace("【修改建议】", "### 额外内容\n【修改建议】")
        with self.assertRaises(LLMResponseFormatError) as caught:
            parse_sections(raw)
        self.assertIn("额外", str(caught.exception))

    def test_extra_bracketed_heading_is_rejected(self) -> None:
        raw = CANONICAL + "\n【总结】\n很好\n"
        with self.assertRaises(LLMResponseFormatError) as caught:
            parse_sections(raw)
        self.assertIn("额外标题", str(caught.exception))

    def test_blank_raw_answer_is_rejected(self) -> None:
        for raw in ("", "   \n"):
            with self.assertRaises(LLMResponseFormatError):
                parse_sections(raw)

    def test_too_long_answer_is_rejected(self) -> None:
        raw = "【问题位置】\n一二三四五\n【原因】\n一二三四五\n【修改建议】\n一二三四五\n"
        with self.assertRaises(LLMResponseFormatError) as caught:
            parse_sections(raw, max_chars=10)
        self.assertIn("超过允许的 10", str(caught.exception))

    def test_answer_at_limit_passes(self) -> None:
        raw = "【问题位置】\n一二三\n【原因】\n四五\n【修改建议】\n六七\n"
        result = parse_sections(raw, max_chars=7)
        self.assertEqual(result.character_count(), 7)

    def test_multiline_section_content_is_preserved(self) -> None:
        raw = "【问题位置】\n第1行：缺少右括号\n第2行：相关表达式\n【原因】\n原因说明\n【修改建议】\n补 `)`\n然后重跑\n"
        result = parse_sections(raw)
        self.assertEqual(result.problem_location.count("\n"), 1)
        self.assertIn("然后重跑", result.suggestions)

    def test_crlf_is_supported(self) -> None:
        self.assertIn("第 3 行", parse_sections(CANONICAL.replace("\n", "\r\n")).problem_location)


class SummaryTests(unittest.TestCase):
    def test_summary_uses_first_nonempty_problem_line(self) -> None:
        sections = AnalysisSections("\n1. 第 3 行 if 语句缺少冒号\n补充说明", "原因", "改法")
        self.assertEqual(summarize_sections(sections), "第 3 行 if 语句缺少冒号")

    def test_long_summary_is_truncated_with_ellipsis(self) -> None:
        sections = AnalysisSections("这是一个很长的问题摘要" * 10, "原因", "改法")
        summary = summarize_sections(sections, limit=12)
        self.assertEqual(len(summary), 12)
        self.assertTrue(summary.endswith("…"))


if __name__ == "__main__":
    unittest.main()
