"""静态检查器的单元测试，重点覆盖栈、字符串预处理和冒号边界。"""

from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from static_checker import CheckReport, static_check


class StaticCheckerTests(unittest.TestCase):
    def assert_passes(self, code: str) -> CheckReport:
        report = static_check(code)
        self.assertTrue(report.passed, msg=[issue.message for issue in report.issues])
        return report

    def test_valid_nested_brackets_and_three_pairs(self) -> None:
        report = self.assert_passes("def f(a, b):\n    return [(a + b) * 2, {a: [b]}]\n")
        self.assertTrue(report.brackets_ok)
        self.assertTrue(report.colons_ok)

    def test_missing_closing_parenthesis_reports_opening_location(self) -> None:
        report = static_check("print((1 + 2)\n")
        self.assertFalse(report.passed)
        self.assertFalse(report.brackets_ok)
        issue = report.issues[0]
        self.assertEqual((issue.check, issue.line, issue.column), ("brackets", 1, 6))
        self.assertIn("没有匹配的右括号", issue.message)

    def test_extra_closing_bracket(self) -> None:
        report = static_check("print(1 + 2))\n")
        self.assertEqual(report.issues[0].check, "brackets")
        self.assertIn("多余的右括号", report.issues[0].message)

    def test_mismatched_bracket_types(self) -> None:
        report = static_check("items = [1, 2, 3}\n")
        issue = report.issues[0]
        self.assertEqual(issue.check, "brackets")
        self.assertIn("类型不匹配", issue.message)
        self.assertIn("栈顶的 '['", issue.message)
        self.assertIn("先遇到 ']'", issue.message)

    def test_crossed_brackets_are_rejected(self) -> None:
        report = static_check("x = ([)]\n")
        self.assertFalse(report.brackets_ok)
        self.assertIn("')' 遇到了栈顶的 '['", report.issues[0].message)

    def test_brackets_inside_plain_strings_and_comments_are_ignored(self) -> None:
        self.assert_passes("print(')')  # 这里有个未配对的 (\n")

    def test_hash_inside_string_is_not_a_comment(self) -> None:
        # 回归：初版先按 # 切行，会把这里的右括号当成注释内容而误报。
        report = self.assert_passes('print("a # )")\n')
        self.assertTrue(report.brackets_ok)

    def test_hash_and_colon_inside_string_do_not_hide_real_colon(self) -> None:
        self.assert_passes('if "#" in text:\n    print("ok: #")\n')

    def test_escaped_quotes_inside_string(self) -> None:
        self.assert_passes('print("say \\"hi\\" )")\n')
        self.assert_passes("print('it\\'s (fine)')\n")

    def test_triple_quoted_multiline_string_is_ignored(self) -> None:
        self.assert_passes('text = """第一行 ) ] }\n第二行 still string"""\nprint(text)\n')

    def test_fstring_content_is_treated_as_string(self) -> None:
        # 简化假设：把整个 f-string 视为字符串，不分析花括号内的表达式。
        self.assert_passes('name = "小明"\nprint(f"你好，{name}（同学）")\n')

    def test_crlf_newlines_are_supported(self) -> None:
        self.assert_passes('if True:\r\n    print("ok )")\r\n')

    def test_missing_colon_on_if(self) -> None:
        report = static_check("score = 60\nif score >= 60\n    print('通过')\n")
        issue = next(i for i in report.issues if i.check == "colon")
        self.assertEqual((issue.line, issue.column), (2, 1))
        self.assertIn("if 语句缺少冒号", issue.message)

    def test_missing_colon_reports_indented_keyword_position(self) -> None:
        report = static_check("x = 1\nif x > 0\n    for i in range(2)\n        print(i)\n")
        colon_issues = [i for i in report.issues if i.check == "colon"]
        self.assertEqual(len(colon_issues), 1)
        self.assertIn("if 语句缺少冒号", colon_issues[0].message)
        self.assertEqual((colon_issues[0].line, colon_issues[0].column), (2, 1))

    def test_else_missing_colon(self) -> None:
        report = static_check("if False:\n    pass\nelse\n    pass\n")
        colon_issues = [i for i in report.issues if i.check == "colon"]
        self.assertEqual(len(colon_issues), 1)
        self.assertIn("else 分支缺少冒号", colon_issues[0].message)
        self.assertEqual(colon_issues[0].line, 3)

    def test_def_missing_colon_even_with_annotation_colons(self) -> None:
        code = "def add(a: int, b: int) -> int\n    return a + b\n"
        report = static_check(code)
        issue = next(i for i in report.issues if i.check == "colon")
        self.assertIn("def 语句缺少冒号", issue.message)

    def test_multiline_parenthesized_header(self) -> None:
        valid = "if (\n    True\n    and True\n):\n    pass\n"
        self.assert_passes(valid)
        invalid = "if (\n    True\n    and True\n)\n    pass\n"
        report = static_check(invalid)
        issue = next(i for i in report.issues if i.check == "colon")
        self.assertEqual(issue.line, 1)
        self.assertIn("if 语句缺少冒号", issue.message)

    def test_backslash_continuation(self) -> None:
        self.assert_passes("if True and \\\n        True:\n    pass\n")
        report = static_check("if True and \\\n        True\n    pass\n")
        issue = next(i for i in report.issues if i.check == "colon")
        self.assertEqual(issue.line, 1)

    def test_slice_and_dict_colons_are_not_block_colons(self) -> None:
        code = 'if data[1:3]:\n    mapping = {"a": 1, "b": 2}\n'
        self.assert_passes(code)
        self.assertFalse(static_check('if data[1:3]\n    pass\n').colons_ok)

    def test_comment_colon_does_not_count(self) -> None:
        report = static_check("if True  # TODO: add colon\n    pass\n")
        issue = next(i for i in report.issues if i.check == "colon")
        self.assertEqual(issue.line, 1)

    def test_string_colon_does_not_count(self) -> None:
        report = static_check('if "a:b" in text\n    pass\n')
        issue = next(i for i in report.issues if i.check == "colon")
        self.assertIn("if 语句缺少冒号", issue.message)

    def test_all_supported_keyword_headers_pass(self) -> None:
        code = (
            "if True:\n    pass\n"
            "elif False:\n    pass\n"
            "else:\n    pass\n"
            "for i in range(3):\n    pass\n"
            "while False:\n    pass\n"
            "def f(x: int) -> int:\n    return x\n"
            "class A(object):\n    pass\n"
            "try:\n    pass\n"
            "except ValueError as exc:\n    pass\n"
            "finally:\n    pass\n"
            "with open('x', 'r', encoding='utf-8') as fh:\n    pass\n"
            "async def g():\n    pass\n"
        )
        self.assert_passes(code)

    def test_each_supported_keyword_without_colon_is_reported(self) -> None:
        snippets = {
            "if": "if True\n    pass\n",
            "elif": "if False:\n    pass\nelif True\n    pass\n",
            "else": "if False:\n    pass\nelse\n    pass\n",
            "for": "for i in range(3)\n    pass\n",
            "while": "while False\n    pass\n",
            "def": "def f()\n    pass\n",
            "class": "class A\n    pass\n",
            "try": "try\n    pass\n",
            "except": "try:\n    pass\nexcept ValueError\n    pass\n",
            "finally": "try:\n    pass\nfinally\n    pass\n",
            "with": "with open('x') as fh\n    pass\n",
        }
        for keyword, code in snippets.items():
            with self.subTest(keyword=keyword):
                report = static_check(code)
                self.assertFalse(report.colons_ok)
                issue = next(i for i in report.issues if i.check == "colon")
                self.assertIn(f"{keyword} ", issue.message)

    def test_else_inside_parenthesized_conditional_expression_is_not_header(self) -> None:
        code = "value = (\n    1\n    if flag\n    else 0\n)\n"
        self.assert_passes(code)

    def test_one_line_suite_is_allowed(self) -> None:
        self.assert_passes("if True: print('ok')\n")

    def test_soft_keywords_are_outside_documented_scope(self) -> None:
        # match/case 是软关键字，可能被当作普通变量；本检查器明确不处理。
        report = static_check("match = 1\ncase = 2\n")
        self.assertTrue(report.passed)

    def test_empty_and_whitespace_inputs(self) -> None:
        for code in ("", " ", "\t\r\n   "):
            with self.subTest(code=repr(code)):
                report = static_check(code)
                self.assertTrue(report.is_empty)
                self.assertFalse(report.passed)
                self.assertIsNone(report.brackets_ok)
                self.assertIsNone(report.colons_ok)
                self.assertEqual(report.issues[0].check, "empty")
                self.assertIn("输入为空", report.conclusion())

    def test_report_serialization_contains_locations_and_limitations(self) -> None:
        report = static_check("if True\n    print('x')\n")
        data = report.to_dict()
        self.assertEqual(data["checked"], ["empty_input", "bracket_pairing", "block_colon"])
        self.assertTrue(data["brackets"]["ok"])
        self.assertFalse(data["colons"]["ok"])
        self.assertEqual(data["issues"][0]["line"], 1)
        self.assertTrue(any("不代表" in item or "不能" in item for item in data["assumptions"]))

    def test_bracket_warning_marks_colon_result_as_auxiliary(self) -> None:
        report = static_check("if (True:\n    pass\n")
        self.assertFalse(report.brackets_ok)
        self.assertIsNotNone(report.note)
        self.assertIn("辅助提示", report.note or "")

    def test_static_check_does_not_execute_code(self) -> None:
        # 即使写入危险调用，本函数也只做字符串扫描，不会产生文件副作用。
        with TemporaryDirectory() as directory:
            target = Path(directory) / "should_not_exist.txt"
            code = f"open({str(target)!r}, 'w').write('x')\n"
            report = static_check(code)
            self.assertTrue(report.passed)
            self.assertFalse(target.exists())


if __name__ == "__main__":
    unittest.main()
