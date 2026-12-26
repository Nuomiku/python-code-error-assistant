"""确定性的静态检查：空输入、括号栈配对、语句块冒号启发式检查。

这里刻意不调用 eval/exec，也不使用 ast，而是练习“字符串预处理 + 栈”：
先把字符串和注释遮盖成空格，再在剩余字符上检查括号；冒号检查同样只看
未被遮盖的代码。检查结论只是初筛，不能替代语义理解和真实运行。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

OPEN_TO_CLOSE = {"(": ")", "[": "]", "{": "}"}
CLOSE_TO_OPEN = {value: key for key, value in OPEN_TO_CLOSE.items()}

# 只看行首的普通复合语句关键字；match/case 是软关键字，容易把变量赋值误判，
# 因而不在这个入门级启发式检查的范围内。
_HEADER_RE = re.compile(
    r"^(?:(?:async)[ \t]+)?(if|elif|else|for|while|def|class|try|except|finally|with)\b"
)

LIMITATIONS = (
    "只做计数、配对和行首关键字启发式检查，不是完整语法分析，也不执行代码。",
    "字符串与注释遮盖采用简化状态机：支持单/双引号、三引号、反斜杠转义与 # 注释；不解析 f-string 内部表达式和原始字符串的极端边界。",
    "冒号检查只覆盖行首 if/elif/else/for/while/def/class/try/except/finally/with（含 async 变体）；不检查 match/case，也不验证缩进和冒号后的语句。",
    "机械检查通过只表示没有触发上述规则，不代表代码能运行或逻辑正确。",
)


@dataclass(frozen=True)
class CheckIssue:
    """一条可由程序定位的机械检查结论。"""

    check: str
    line: int
    column: int
    message: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "check": self.check,
            "line": self.line,
            "column": self.column,
            "message": self.message,
        }


@dataclass
class CheckReport:
    """一次静态检查的完整结果，可直接序列化后交给模型或写入 JSON。"""

    is_empty: bool
    brackets_ok: bool | None
    colons_ok: bool | None
    issues: list[CheckIssue] = field(default_factory=list)
    note: str | None = None

    @property
    def passed(self) -> bool:
        return (
            not self.is_empty
            and self.brackets_ok is True
            and self.colons_ok is True
            and not self.issues
        )

    def conclusion(self) -> str:
        if self.is_empty:
            return "输入为空，没有可检查的代码。"
        if self.passed:
            return (
                "机械检查通过：未发现括号不配对或语句块缺冒号；"
                "这不代表代码能运行或逻辑正确。"
            )
        bracket_count = sum(issue.check == "brackets" for issue in self.issues)
        colon_count = sum(issue.check == "colon" for issue in self.issues)
        return (
            f"程序先给出结论：发现 {len(self.issues)} 个可机械定位的问题"
            f"（括号 {bracket_count} 个，冒号 {colon_count} 个）。"
            "请先核对下列位置，再参考模型对原因与改法的解释。"
        )

    def to_dict(self) -> dict[str, Any]:
        bracket_issues = [i.to_dict() for i in self.issues if i.check == "brackets"]
        colon_issues = [i.to_dict() for i in self.issues if i.check == "colon"]
        return {
            "is_empty": self.is_empty,
            "checked": ["empty_input", "bracket_pairing", "block_colon"],
            "brackets": {"ok": self.brackets_ok, "issues": bracket_issues},
            "colons": {"ok": self.colons_ok, "issues": colon_issues},
            "issues": [issue.to_dict() for issue in self.issues],
            "conclusion": self.conclusion(),
            "note": self.note,
            "assumptions": list(LIMITATIONS),
        }


def _mask_noncode(code: str) -> str:
    """把字符串与注释替换为空格，同时保持字符下标和换行不变。

    用一个很小的状态机区分“普通代码 / 字符串 / 注释”：只有普通代码中的
    引号和 # 才切换状态，所以字符串里的 # 不会再被误当成注释。支持单/双
    引号、三引号跨行和反斜杠转义；不解析 f-string 内部表达式。
    """

    masked = list(code)
    quote = ""
    triple = False
    index = 0
    length = len(code)
    while index < length:
        char = code[index]
        if not quote:
            if char == "#":
                while index < length and code[index] not in "\r\n":
                    masked[index] = " "
                    index += 1
                continue
            if char in "'\"":
                quote = char
                triple = code.startswith(char * 3, index)
                width = 3 if triple else 1
                for offset in range(width):
                    masked[index + offset] = " "
                index += width
                continue
            index += 1
            continue

        if char == "\\":
            masked[index] = " "
            if index + 1 < length and code[index + 1] not in "\r\n":
                masked[index + 1] = " "
                index += 2
            else:
                index += 1
            continue
        if triple and code.startswith(quote * 3, index):
            for offset in range(3):
                masked[index + offset] = " "
            index += 3
            quote = ""
            triple = False
            continue
        if not triple and char == quote:
            masked[index] = " "
            index += 1
            quote = ""
            continue
        if not triple and char in "\r\n":
            # 普通单行字符串不能在未转义的换行处继续；交还给普通状态，
            # 这样后续行仍能被检查（引号是否闭合不在本检查器的承诺范围内）。
            quote = ""
            triple = False
            continue
        if char not in "\r\n":
            masked[index] = " "
        index += 1
    return "".join(masked)


def _position(text: str, index: int) -> tuple[int, int]:
    """把从 0 开始的下标换算成从 1 开始的行号和列号。"""

    line = text.count("\n", 0, index) + 1
    previous_newline = text.rfind("\n", 0, index)
    return line, index - previous_newline


def _check_brackets(masked: str) -> CheckIssue | None:
    """用列表模拟栈扫描括号，返回遇到的第一处确定问题；没有则返回 None。"""

    stack: list[tuple[str, int]] = []
    for index, char in enumerate(masked):
        if char in OPEN_TO_CLOSE:
            stack.append((char, index))
            continue
        if char not in CLOSE_TO_OPEN:
            continue
        line, column = _position(masked, index)
        if not stack:
            return CheckIssue(
                "brackets",
                line,
                column,
                f"多余的右括号 {char!r}：栈为空，没有可与它匹配的左括号。",
            )
        opening, opening_index = stack[-1]
        if CLOSE_TO_OPEN[char] != opening:
            opening_line, opening_column = _position(masked, opening_index)
            expected = OPEN_TO_CLOSE[opening]
            return CheckIssue(
                "brackets",
                line,
                column,
                f"括号类型不匹配：此处的 {char!r} 遇到了栈顶的 {opening!r}"
                f"（第 {opening_line} 行第 {opening_column} 列）。"
                f"应先闭合 {opening!r}，也就是先遇到 {expected!r}。",
            )
        stack.pop()
    if stack:
        opening, opening_index = stack[-1]
        line, column = _position(masked, opening_index)
        expected = OPEN_TO_CLOSE[opening]
        return CheckIssue(
            "brackets",
            line,
            column,
            f"左括号 {opening!r} 没有匹配的右括号（期望 {expected!r}）。",
        )
    return None


def _line_continued_at(masked: str, newline_index: int) -> bool:
    """判断 newline_index 前的这一行是否以反斜杠续行（忽略行尾空格）。"""

    line_start = masked.rfind("\n", 0, newline_index) + 1
    before = masked[line_start:newline_index].rstrip(" \t\r")
    return before.endswith("\\")


def _has_top_level_colon(masked: str, start: int) -> bool:
    """从候选语句块的开头向后找顶层冒号，兼容括号跨行和反斜杠续行。"""

    depth = 0
    index = start
    while index < len(masked):
        char = masked[index]
        if char in OPEN_TO_CLOSE:
            depth += 1
        elif char in CLOSE_TO_OPEN:
            depth = max(0, depth - 1)
        elif char == ":" and depth == 0:
            return True
        elif char == "\n" and depth == 0 and not _line_continued_at(
            masked, index
        ):
            return False
        index += 1
    return False


def _check_colons(masked: str) -> CheckIssue | None:
    """检查行首复合语句是否在逻辑行顶层缺少冒号，只报告第一处缺失。"""

    depth = 0
    continued = False
    offset = 0
    line_number = 0
    for raw_line in masked.splitlines(keepends=True):
        line_number += 1
        body = raw_line.rstrip("\r\n")
        start_depth = depth
        if start_depth == 0 and not continued:
            stripped = body.lstrip(" \t")
            match = _HEADER_RE.match(stripped)
            if match and not _has_top_level_colon(masked, offset):
                indent = len(body) - len(stripped)
                keyword = match.group(1)
                if keyword == "else":
                    message = "else 分支缺少冒号：'else' 后应有 ':'。"
                else:
                    message = f"{keyword} 语句缺少冒号：语句块头部末尾应有 ':'。"
                return CheckIssue(
                    "colon",
                    line_number,
                    indent + 1,
                    message,
                )
        for char in body:
            if char in OPEN_TO_CLOSE:
                depth += 1
            elif char in CLOSE_TO_OPEN:
                depth = max(0, depth - 1)
        continued = bool(
            raw_line.endswith(("\n", "\r"))
            and body.rstrip(" \t\r").endswith("\\")
        )
        offset += len(raw_line)
    return None


def static_check(code: str) -> CheckReport:
    """检查空输入、三类括号的配对以及语句块冒号，返回可序列化的报告。

    参数 ``code`` 是原始代码文本；函数只读它，不会执行或修改它。
    """

    if not isinstance(code, str):
        raise TypeError("code 必须是字符串。")
    if not code.strip():
        issue = CheckIssue("empty", 0, 0, "输入为空：没有收到可分析的代码。")
        return CheckReport(
            is_empty=True, brackets_ok=None, colons_ok=None, issues=[issue]
        )

    masked = _mask_noncode(code)
    issues: list[CheckIssue] = []
    bracket_issue = _check_brackets(masked)
    if bracket_issue is not None:
        issues.append(bracket_issue)
    colon_issue = _check_colons(masked)
    if colon_issue is not None:
        issues.append(colon_issue)
    note = (
        "括号未配对，说明代码已存在确定问题；冒号检查只能作为辅助提示。"
        if bracket_issue is not None
        else None
    )
    return CheckReport(
        is_empty=False,
        brackets_ok=bracket_issue is None,
        colons_ok=colon_issue is None,
        issues=issues,
        note=note,
    )
