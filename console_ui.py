"""控制台展示：机械检查、三段语义分析、失败提示与历史列表。

界面只使用标准输出与普通分隔线，便于截图、复制到报告和重定向到日志。
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import TextIO

from config import APP_TITLE
from llm_client import AnalysisSections
from static_checker import CheckReport
from storage import HistoryResult

STATUS_TEXT = {
    "success": "已完成",
    "format_error": "解析失败",
    "service_error": "服务失败",
}


def print_header(out: TextIO, subtitle: str = "机械检查 + 本地大模型语义分析") -> None:
    out.write("=" * 72 + "\n")
    out.write(f" {APP_TITLE}\n")
    out.write(f" {subtitle}\n")
    out.write("=" * 72 + "\n")


def print_static_report(report: CheckReport, out: TextIO) -> None:
    """先独立展示程序自己的结论，让用户看到哪些是确定性判断。"""

    out.write("[1/3] 程序机械检查（先由程序给出确定结论）\n")
    out.write("-" * 72 + "\n")
    if report.is_empty:
        out.write("[问题] 输入为空：没有可检查的代码。\n")
        out.write("程序结论：输入为空，未调用模型。\n")
        return
    out.write("[通过] 输入非空\n")
    bracket_issues = [issue for issue in report.issues if issue.check == "brackets"]
    colon_issues = [issue for issue in report.issues if issue.check == "colon"]
    if report.brackets_ok:
        out.write("[通过] 括号配对：未发现 ()、[]、{} 不配对\n")
    for issue in bracket_issues:
        out.write(f"[问题] 括号配对（第 {issue.line} 行第 {issue.column} 列）\n")
        out.write(f"       {issue.message}\n")
    label = "语句块冒号" if report.brackets_ok else "语句块冒号（括号未配对，仅作辅助提示）"
    if report.colons_ok:
        out.write(f"[通过] {label}：未发现关键字句头缺冒号\n")
    for issue in colon_issues:
        out.write(f"[问题] {label}（第 {issue.line} 行第 {issue.column} 列）\n")
        out.write(f"       {issue.message}\n")
    if report.note:
        out.write(f"[注意] {report.note}\n")
    out.write(f"程序结论：{report.conclusion()}\n")
    out.write(
        "检查边界：只做空输入、括号栈配对和冒号启发式检查，不执行代码；"
        "字符串/注释内字符按简化规则忽略，不等于完整语法分析。\n"
    )


def print_model_start(model: str, timeout_seconds: float, out: TextIO) -> None:
    out.write("[2/3] 模型语义分析\n")
    out.write("-" * 72 + "\n")
    out.write(
        f"模型：{model}；正在请求本地 Ollama（超时上限 {timeout_seconds:g} 秒）...\n"
    )
    out.flush()


def print_sections(
    sections: AnalysisSections, model: str, elapsed_seconds: float, out: TextIO
) -> None:
    out.write(
        f"[2/3] 模型语义分析（{model}；耗时 {elapsed_seconds:.2f} 秒；"
        f"正文 {sections.character_count()} 字）\n"
    )
    out.write("-" * 72 + "\n")
    for index, (label, text) in enumerate(
        (
            ("问题位置", sections.problem_location),
            ("原因", sections.cause),
            ("修改建议", sections.suggestions),
        ),
        start=1,
    ):
        out.write(f"-------------------- {index}. {label} --------------------\n")
        out.write(text.rstrip() + "\n")
        if index != 3:
            out.write("\n")


def print_format_error(reason: str, raw_answer: str, out: TextIO) -> None:
    out.write("[解析失败] 模型回答不符合约定的三段格式。\n")
    out.write(f"原因：{reason}\n")
    out.write("程序不会把缺失的段落当成空白成功结果。\n")
    out.write("原始回答（最多显示 300 字；完整文本保留在本次 JSON 记录中）：\n")
    snippet = raw_answer[:300]
    out.write((snippet if snippet.strip() else "（模型只返回了空白字符）") + "\n")
    if len(raw_answer) > 300:
        out.write(f"……（原始回答共 {len(raw_answer)} 字，此处截断显示）\n")


def print_service_error(message: str, out: TextIO) -> None:
    out.write("[分析失败] 本次没有得到可用的模型回答。\n")
    out.write(f"详情：{message}\n")
    out.write("上方程序侧机械检查结论仍然有效；请修复服务后重新分析。\n")


def print_save_metadata(
    *,
    record_id: str,
    time_text: str,
    records_path: Path,
    index_path: Path,
    last_result_path: Path,
    out: TextIO,
    success: bool,
    notices: list[str] | None = None,
) -> None:
    for notice in notices or []:
        out.write(notice + "\n")
    if success:
        out.write("[3/3] 分析完成，JSON 记录已保存\n")
    else:
        out.write("[3/3] 本次失败已写入历史，便于排查\n")
    out.write("-" * 72 + "\n")
    out.write(f"记录编号：{record_id}\n")
    out.write(f"分析时间：{time_text}\n")
    out.write(f"完整记录：{records_path}\n")
    out.write(f"历史索引：{index_path}\n")
    out.write(f"最近结果：{last_result_path}\n")


def _display_time(value: str) -> str:
    try:
        return datetime.fromisoformat(value).strftime("%Y-%m-%d %H:%M:%S")
    except (TypeError, ValueError):
        return str(value)


def print_history(result: HistoryResult, limit: int, out: TextIO) -> None:
    out.write(f"最近分析历史（请求显示最近 {limit} 条）\n")
    out.write("-" * 72 + "\n")
    for notice in result.notices:
        out.write(notice.message + "\n")
    if not result.entries:
        out.write("暂无历史记录。完成一次分析后，这里会显示时间和问题摘要。\n")
        out.write(f"\n共 {result.total} 条记录。\n")
        return
    for position, entry in enumerate(result.entries, start=1):
        status = STATUS_TEXT.get(entry["status"], entry["status"])
        out.write(
            f"{position:>2}. {_display_time(entry['time'])}  [{status}]\n"
            f"    来源：{entry['source_label']}\n"
            f"    摘要：{entry['summary']}\n"
        )
    out.write("-" * 72 + "\n")
    out.write(
        f"共 {result.total} 条记录，这里显示最近 {len(result.entries)} 条。"
        "使用 --history N 可调整显示条数。\n"
    )
