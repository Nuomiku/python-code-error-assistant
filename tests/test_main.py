"""入口与端到端流程测试：使用假模型响应，不依赖真实 Ollama。"""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import main
from config import Settings
from llm_client import LLMResponseFormatError, LLMServiceError


CANONICAL = """【问题位置】
第 3 行语句缺少闭合的右括号。
【原因】
最外层 print( 只有左括号，没有对应的右括号。
【修改建议】
在第三行末尾补一个 `)`，再重新运行。
"""


class MainFlowTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.data_dir = self.root / "data"
        self.settings = Settings(
            data_dir=self.data_dir,
            base_url="http://127.0.0.1:1",
            model="fake-model:3b",
            timeout_seconds=1.0,
        )

    def invoke(self, args: list[str], stdin_text: str = "", settings: Settings | None = None):
        out = io.StringIO()
        err = io.StringIO()
        code = main.run(
            args,
            stdin=io.StringIO(stdin_text),
            stdout=out,
            stderr=err,
            settings=settings or self.settings,
        )
        return code, out.getvalue(), err.getvalue()

    def test_no_arguments_prints_help_without_calling_model(self) -> None:
        with patch("main.llm_client.request_model") as mocked:
            code, out, err = self.invoke([])
        self.assertEqual(code, 0)
        self.assertIn("usage: python main.py", out)
        self.assertIn("--paste", out)
        self.assertIn("--file", out)
        self.assertIn("--history", out)
        mocked.assert_not_called()

    def test_console_empty_input_stops_before_model(self) -> None:
        with patch("main.llm_client.request_model") as mocked:
            code, out, err = self.invoke(["--paste"], "END\n")
        self.assertEqual(code, main.EXIT_INPUT_ERROR)
        self.assertIn("[问题] 输入为空", out)
        self.assertIn("没有调用模型", out)
        mocked.assert_not_called()

    def test_console_whitespace_only_is_empty(self) -> None:
        with patch("main.llm_client.request_model") as mocked:
            code, out, _ = self.invoke(["--paste"], "\n   \n\t\nEND\n")
        self.assertEqual(code, main.EXIT_INPUT_ERROR)
        self.assertIn("输入为空", out)
        mocked.assert_not_called()

    def test_read_pasted_code_preserves_indentation_blank_lines_and_eof(self) -> None:
        stdin = io.StringIO("def f():\n\n    return 1\n")
        out = io.StringIO()
        code = main.read_pasted_code(stdin, out)
        self.assertEqual(code, "def f():\n\n    return 1\n")
        self.assertIn("Ctrl+Z", out.getvalue())

    def test_read_pasted_code_end_line_ends_input(self) -> None:
        stdin = io.StringIO('END = 1\nprint("END")\nEND\nprint("after")\n')
        code = main.read_pasted_code(stdin, io.StringIO())
        self.assertEqual(code, 'END = 1\nprint("END")\n')

    def test_wrong_path_is_reported_without_traceback(self) -> None:
        with patch("main.llm_client.request_model") as mocked:
            code, out, err = self.invoke(["--file", str(self.root / "missing.py")])
        self.assertEqual(code, main.EXIT_INPUT_ERROR)
        self.assertIn("[输入错误] 找不到文件", out)
        self.assertNotIn("Traceback", out + err)
        mocked.assert_not_called()

    def test_directory_presented_as_py_file_is_rejected(self) -> None:
        directory = self.root / "folder.py"
        directory.mkdir()
        with patch("main.llm_client.request_model") as mocked:
            code, out, _ = self.invoke(["--file", str(directory)])
        self.assertEqual(code, main.EXIT_INPUT_ERROR)
        self.assertIn("路径不是普通文件", out)
        mocked.assert_not_called()

    def test_non_py_suffix_is_rejected_before_model(self) -> None:
        text_file = self.root / "code.txt"
        text_file.write_text('print("未调用模型")\n', encoding="utf-8")
        with patch("main.llm_client.request_model") as mocked:
            code, out, _ = self.invoke(["--file", str(text_file)])
        self.assertEqual(code, main.EXIT_INPUT_ERROR)
        self.assertIn("仅支持 .py 文件", out)
        self.assertIn(".txt", out)
        self.assertIn("--paste", out)
        mocked.assert_not_called()

    def test_missing_path_with_txt_suffix_still_reports_suffix(self) -> None:
        code, out, _ = self.invoke(["--file", str(self.root / "missing.txt")])
        self.assertEqual(code, main.EXIT_INPUT_ERROR)
        self.assertIn("仅支持 .py 文件", out)

    def test_empty_file_is_checked_and_does_not_call_model(self) -> None:
        empty = self.root / "empty.py"
        empty.write_text("\n   \n", encoding="utf-8")
        with patch("main.llm_client.request_model") as mocked:
            code, out, _ = self.invoke(["--file", str(empty)])
        self.assertEqual(code, main.EXIT_INPUT_ERROR)
        self.assertIn("[问题] 输入为空", out)
        self.assertIn("没有调用模型", out)
        mocked.assert_not_called()

    def test_invalid_utf8_file_is_reported(self) -> None:
        bad = self.root / "gbk.py"
        bad.write_bytes("print('中文')".encode("gbk"))
        code, out, err = self.invoke(["--file", str(bad)])
        self.assertEqual(code, main.EXIT_INPUT_ERROR)
        self.assertIn("不是有效的 UTF-8 编码", out)
        self.assertNotIn("Traceback", out + err)

    def test_overlong_file_is_rejected(self) -> None:
        long_file = self.root / "long.py"
        long_file.write_text("print('x')\n" * 20, encoding="utf-8")
        settings = replace(self.settings, max_code_chars=30)
        with patch("main.llm_client.request_model") as mocked:
            code, out, _ = self.invoke(["--file", str(long_file)], settings=settings)
        self.assertEqual(code, main.EXIT_INPUT_ERROR)
        self.assertIn("代码过长", out)
        self.assertIn("超过上限 30", out)
        mocked.assert_not_called()

    def test_successful_console_flow_static_output_comes_before_model(self) -> None:
        pasted = 'print("a # )")\nEND\n'
        with patch("main.llm_client.request_model", return_value=CANONICAL) as mocked:
            code, out, err = self.invoke(["--paste"], pasted)
        self.assertEqual(code, main.EXIT_OK, msg=out + err)
        self.assertLess(out.index("程序结论"), out.index("[2/3] 模型语义分析"))
        for marker in ("1. 问题位置", "2. 原因", "3. 修改建议"):
            self.assertIn(marker, out)
        self.assertIn("分析完成，JSON 记录已保存", out)
        self.assertIn("记录编号：", out)
        mocked.assert_called_once()
        sent_code, sent_checks, sent_settings = mocked.call_args.args
        self.assertEqual(sent_code, 'print("a # )")\n')
        self.assertTrue(sent_checks["brackets"]["ok"])
        self.assertEqual(sent_settings.model, "fake-model:3b")
        records = json.loads((self.data_dir / "records.json").read_text("utf-8"))
        self.assertEqual(len(records), 1)
        record = records[0]
        self.assertEqual(record["status"], "success")
        self.assertEqual(record["source_type"], "console")
        self.assertEqual(record["code"], 'print("a # )")\n')
        self.assertEqual(record["model_answer"]["cause"], "最外层 print( 只有左括号，没有对应的右括号。")
        self.assertTrue(record["static_check"]["conclusion"].startswith("机械检查通过"))
        self.assertEqual(record["model"], "fake-model:3b")
        self.assertIsNotNone(record["time"])
        self.assertGreaterEqual(record["elapsed_seconds"], 0)
        self.assertEqual(record["raw_model_answer"], CANONICAL)
        self.assertEqual(json.loads((self.data_dir / "last_result.json").read_text("utf-8")), record)

    def test_successful_file_flow_sends_program_findings_first(self) -> None:
        broken = self.root / "brackets.py"
        broken.write_text('print("hello"\n', encoding="utf-8")
        with patch("main.llm_client.request_model", return_value=CANONICAL) as mocked:
            code, out, err = self.invoke(["--file", str(broken)])
        self.assertEqual(code, main.EXIT_OK, msg=out + err)
        self.assertIn("[问题] 括号配对（第 1 行第 6 列）", out)
        self.assertIn("程序先给出结论", out)
        self.assertLess(out.index("[问题] 括号配对"), out.index("[2/3] 模型语义分析"))
        sent_code, sent_checks, _ = mocked.call_args.args
        self.assertFalse(sent_checks["brackets"]["ok"])
        self.assertIn("程序先给出结论", sent_checks["conclusion"])
        records = json.loads((self.data_dir / "records.json").read_text("utf-8"))
        self.assertEqual(records[0]["source_type"], "file")
        self.assertTrue(records[0]["source_label"].endswith("brackets.py"))
        self.assertEqual(records[0]["code"], 'print("hello"\n')
        self.assertEqual(len(records[0]["static_check"]["issues"]), 1)

    def test_successful_missing_colon_file_reports_colon(self) -> None:
        broken = self.root / "colon.py"
        broken.write_text("if True\n    print('x')\n", encoding="utf-8")
        with patch("main.llm_client.request_model", return_value=CANONICAL):
            code, out, _ = self.invoke(["--file", str(broken)])
        self.assertEqual(code, main.EXIT_OK)
        self.assertIn("[问题] 语句块冒号", out)
        self.assertIn("if 语句缺少冒号", out)

    def test_service_error_is_readable_saves_failure_record_and_returns_3(self) -> None:
        broken = self.root / "colon_for_service_test.py"
        broken.write_text("if True\n    pass\n", encoding="utf-8")
        with patch(
            "main.llm_client.request_model",
            side_effect=LLMServiceError("无法连接模型服务 http://127.0.0.1:11434；请先运行 ollama serve。"),
        ):
            code, out, err = self.invoke(["--file", str(broken)])
        self.assertEqual(code, main.EXIT_ANALYSIS_ERROR)
        self.assertIn("[分析失败]", out)
        self.assertIn("无法连接模型服务", out)
        self.assertIn("上方程序侧机械检查结论仍然有效", out)
        self.assertIn("[3/3] 本次失败已写入历史", out)
        records = json.loads((self.data_dir / "records.json").read_text("utf-8"))
        record = records[0]
        self.assertEqual(record["status"], "service_error")
        self.assertIsNone(record["model_answer"])
        self.assertIsNone(record["raw_model_answer"])
        self.assertIn("无法连接模型服务", record["error"])
        self.assertIn("服务不可用", record["summary"])
        self.assertEqual(record["static_check"]["colons"]["ok"], False)
        self.assertNotIn("Traceback", out + err)

    def test_format_error_saves_raw_answer_and_shows_parse_failure_not_blank(self) -> None:
        malformed = "好的，我来分析。\n【问题位置】\n第 2 行\n【原因】\n缺少冒号\n"
        with patch("main.llm_client.request_model", return_value=malformed):
            code, out, _ = self.invoke(["--paste"], "if True\n    pass\nEND\n")
        self.assertEqual(code, main.EXIT_ANALYSIS_ERROR)
        self.assertIn("[解析失败]", out)
        self.assertIn("不符合约定的三段格式", out)
        self.assertIn("第 2 行", out)  # 原始回答片段可见，而不是空白
        self.assertIn("完整文本保留在本次 JSON 记录中", out)
        self.assertIn("本次失败已写入历史", out)
        record = json.loads((self.data_dir / "records.json").read_text("utf-8"))[0]
        self.assertEqual(record["status"], "format_error")
        self.assertEqual(record["raw_model_answer"], malformed)
        self.assertIsNone(record["model_answer"])
        self.assertIn("格式", record["error"])
        self.assertIn("解析失败", record["summary"])

    def test_empty_model_content_gets_visible_parse_failure(self) -> None:
        with patch(
            "main.llm_client.request_model",
            side_effect=LLMResponseFormatError("模型返回了空回答，无法按三段格式展示。", "   "),
        ):
            code, out, _ = self.invoke(["--paste"], "print(1)\nEND\n")
        self.assertEqual(code, main.EXIT_ANALYSIS_ERROR)
        self.assertIn("[解析失败]", out)
        self.assertIn("（模型只返回了空白字符）", out)
        record = json.loads((self.data_dir / "records.json").read_text("utf-8"))[0]
        self.assertEqual(record["status"], "format_error")
        self.assertEqual(record["raw_model_answer"], "   ")

    def test_storage_failure_after_success_returns_4_but_keeps_analysis_output(self) -> None:
        blocker = self.root / "not_a_directory"
        blocker.write_text("file blocks mkdir", encoding="utf-8")
        settings = replace(self.settings, data_dir=blocker)
        with patch("main.llm_client.request_model", return_value=CANONICAL):
            code, out, err = self.invoke(["--paste"], "print(1)\nEND\n", settings=settings)
        self.assertEqual(code, main.EXIT_STORAGE_ERROR)
        self.assertIn("1. 问题位置", out)
        self.assertIn("[存储失败]", out)
        self.assertIn("模型分析已完成，但记录没有写入", out)
        self.assertNotIn("Traceback", out + err)

    def test_history_after_success_lists_time_source_and_summary(self) -> None:
        with patch("main.llm_client.request_model", return_value=CANONICAL):
            first_code, _, _ = self.invoke(["--paste"], "print(1)\nEND\n")
        self.assertEqual(first_code, main.EXIT_OK)
        code, out, _ = self.invoke(["--history"])
        self.assertEqual(code, main.EXIT_OK)
        self.assertIn("最近分析历史", out)
        self.assertIn("[已完成]", out)
        self.assertIn("控制台逐行粘贴", out)
        self.assertIn("第 3 行语句缺少闭合的右括号。", out)
        self.assertIn("共 1 条记录", out)

    def test_history_limit_and_empty_store(self) -> None:
        code, out, _ = self.invoke(["--history"])
        self.assertEqual(code, main.EXIT_OK)
        self.assertIn("暂无历史记录", out)
        code, out, _ = self.invoke(["--history", "10"])
        self.assertEqual(code, main.EXIT_OK)
        self.assertIn("请求显示最近 10 条", out)

    def test_history_recovers_corrupted_index_with_notice(self) -> None:
        with patch("main.llm_client.request_model", return_value=CANONICAL):
            self.invoke(["--paste"], "print(1)\nEND\n")
        (self.data_dir / "index.json").write_text("{broken", encoding="utf-8")
        code, out, err = self.invoke(["--history"])
        self.assertEqual(code, main.EXIT_OK, msg=out + err)
        self.assertIn("[数据恢复]", out)
        self.assertIn("index.json 损坏", out)
        self.assertIn("已备份", out)
        self.assertIn("[已完成]", out)
        self.assertTrue(list((self.data_dir / "backups").glob("index.corrupt-*.json")))

    def test_history_recovers_corrupted_records_without_crash(self) -> None:
        self.data_dir.mkdir()
        (self.data_dir / "records.json").write_text("{broken", encoding="utf-8")
        code, out, err = self.invoke(["--history"])
        self.assertEqual(code, main.EXIT_OK, msg=out + err)
        self.assertIn("[数据恢复]", out)
        self.assertIn("records.json 损坏", out)
        self.assertIn("空记录库", out)
        self.assertIn("暂无历史记录", out)
        self.assertNotIn("Traceback", out + err)

    def test_history_storage_failure_returns_4(self) -> None:
        blocker = self.root / "history_blocked"
        blocker.write_text("x", encoding="utf-8")
        settings = replace(self.settings, data_dir=blocker)
        code, out, _ = self.invoke(["--history"], settings=settings)
        self.assertEqual(code, main.EXIT_STORAGE_ERROR)
        self.assertIn("[历史读取失败]", out)

    def test_mutually_exclusive_options_are_rejected(self) -> None:
        err = io.StringIO()
        with redirect_stderr(err), redirect_stdout(io.StringIO()):
            code, _, _ = self.invoke(["--paste", "--history"])
        self.assertEqual(code, main.EXIT_INPUT_ERROR)
        self.assertIn("not allowed with argument", err.getvalue())

    def test_config_error_is_readable_when_no_settings_injected(self) -> None:
        out = io.StringIO()
        err = io.StringIO()
        with patch.dict("os.environ", {"OLLAMA_BASE_URL": "ftp://bad"}, clear=False):
            code = main.run(
                [],
                stdin=io.StringIO(),
                stdout=out,
                stderr=err,
                settings=None,
            )
        self.assertEqual(code, main.EXIT_INPUT_ERROR)
        self.assertIn("[配置错误]", err.getvalue())
        self.assertIn("OLLAMA_BASE_URL", err.getvalue())


if __name__ == "__main__":
    unittest.main()
