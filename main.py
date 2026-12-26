"""程序入口：命令行交互、输入校验、流程调度与退出码。"""

from __future__ import annotations

import argparse
import secrets
import sys
import time
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import Sequence, TextIO

import console_ui as ui
import llm_client
from config import ConfigError, Settings, load_settings
from llm_client import (
    AnalysisSections,
    LLMResponseFormatError,
    LLMServiceError,
    summarize_sections,
)
from static_checker import CheckReport, static_check
from storage import RecordStore, SaveResult, StorageError

EXIT_OK = 0
EXIT_INTERNAL_ERROR = 1
EXIT_INPUT_ERROR = 2
EXIT_ANALYSIS_ERROR = 3
EXIT_STORAGE_ERROR = 4
EXIT_CANCELLED = 130


class InputError(Exception):
    """输入内容或路径不满足要求；消息会直接显示给用户。"""


def positive_int(text: str) -> int:
    try:
        value = int(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("必须是正整数") from exc
    if value <= 0:
        raise argparse.ArgumentTypeError("必须是正整数（例如 5）")
    return value


def build_parser(settings: Settings) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python main.py",
        description="Python 代码错题智能分析助手：先做机械检查，再用 Ollama 模型做三段式语义分析。",
        epilog=(
            "示例：\n"
            "  python main.py --paste\n"
            "  python main.py --file examples/bracket_mismatch.py\n"
            "  python main.py --history\n"
            "  python main.py --history 10\n"
            "  python main.py --file examples/correct_greeting.py --data-dir data\n"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--paste",
        action="store_true",
        help="从控制台逐行读取代码，单独一行输入 END 结束",
    )
    group.add_argument(
        "--file",
        metavar="PATH",
        help="分析指定 .py 文件（相对于当前目录或绝对路径）",
    )
    group.add_argument(
        "--history",
        nargs="?",
        type=positive_int,
        const=settings.default_history_limit,
        metavar="N",
        help=f"查看最近 N 次分析的时间与问题摘要（省略 N 时默认 {settings.default_history_limit}）",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        metavar="DIR",
        help=f"JSON 数据目录（默认：{settings.data_dir}）",
    )
    return parser


def read_py_file(path: Path, max_chars: int) -> str:
    """按“.py 后缀 → 存在性 → 文件类型 → UTF-8 → 长度”的顺序校验并读取。"""

    display = path.as_posix()
    if path.suffix.lower() != ".py":
        suffix = path.suffix or "（无后缀）"
        raise InputError(
            f"仅支持 .py 文件，收到后缀 {suffix!r}：{display}。"
            "请改用 --paste 粘贴片段，或把文件另存为 .py 后重试。"
        )
    if not path.exists():
        raise InputError(
            f"找不到文件：{display}。请检查路径与当前目录，或使用 --paste 粘贴代码。"
        )
    if not path.is_file():
        raise InputError(f"路径不是普通文件：{display}。请指定一个 .py 文件。")
    try:
        text = path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError as exc:
        raise InputError(
            f"文件不是有效的 UTF-8 编码：{display}（{exc.reason}）。"
            "请另存为 UTF-8 编码后重试。"
        ) from exc
    except OSError as exc:
        raise InputError(f"无法读取文件 {display}：{exc}。请检查权限或文件是否被占用。") from exc
    if len(text) > max_chars:
        raise InputError(
            f"代码过长：共 {len(text)} 个字符，超过上限 {max_chars}。"
            "请缩小到出错片段后重试。"
        )
    return text


def read_pasted_code(stdin: TextIO, out: TextIO) -> str:
    """逐行读取，单独一行 ``END``（两端空白可忽略）或 EOF 结束。"""

    interactive = bool(getattr(stdin, "isatty", lambda: False)())
    out.write("请逐行粘贴代码；单独一行输入 END 结束（Ctrl+Z 再回车也可结束输入）。\n")
    out.write("提示：END 必须单独成行；代码中的空行和缩进会保留。\n")
    out.flush()
    lines: list[str] = []
    while True:
        if interactive:
            out.write("> ")
            out.flush()
        raw_line = stdin.readline()
        if raw_line == "":
            break
        line = raw_line.rstrip("\r\n")
        if line.strip() == "END":
            break
        lines.append(line)
    if not lines:
        return ""
    return "\n".join(lines) + "\n"


def _format_time(value: str) -> str:
    try:
        return datetime.fromisoformat(value).strftime("%Y-%m-%d %H:%M:%S")
    except (TypeError, ValueError):
        return str(value)


def build_record(
    *,
    code: str,
    report: CheckReport,
    source_type: str,
    source_label: str,
    settings: Settings,
    status: str,
    sections: AnalysisSections | None,
    raw_answer: str | None,
    error: str | None,
    elapsed_seconds: float,
    now: datetime | None = None,
) -> dict:
    """组装完整 JSON 记录：代码、检查结果、模型回答、时间与错误信息。"""

    current = now or datetime.now().astimezone()
    if sections is not None:
        summary = summarize_sections(sections)
    elif status == "format_error":
        summary = "解析失败：模型回答不符合三段格式"
    elif status == "service_error":
        summary = "分析失败：模型服务不可用或超时"
    else:
        summary = "未完成"
    return {
        "id": current.strftime("%Y%m%d-%H%M%S") + "-" + secrets.token_hex(3),
        "time": current.isoformat(timespec="seconds"),
        "source_type": source_type,
        "source_label": source_label,
        "code": code,
        "static_check": report.to_dict(),
        "model": settings.model,
        "model_answer": sections.to_dict() if sections is not None else None,
        "raw_model_answer": raw_answer,
        "status": status,
        "summary": summary,
        "error": error,
        "elapsed_seconds": round(float(elapsed_seconds), 3),
    }


def _pretty_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        return str(path)


def _finish_with_record(
    record: dict,
    *,
    store: RecordStore,
    out: TextIO,
    success: bool,
) -> int:
    try:
        saved: SaveResult = store.save(record)
    except StorageError as exc:
        out.write(f"[存储失败] {exc}\n")
        if success:
            out.write("模型分析已完成，但记录没有写入；请检查数据目录权限或磁盘空间。\n")
        else:
            out.write("本次失败记录也没有写入；请检查数据目录权限或磁盘空间。\n")
        return EXIT_STORAGE_ERROR
    ui.print_save_metadata(
        record_id=record["id"],
        time_text=_format_time(record["time"]),
        records_path=Path(_pretty_path(saved.path)),
        index_path=Path(_pretty_path(store.index_path)),
        last_result_path=Path(_pretty_path(store.last_result_path)),
        out=out,
        success=success,
        notices=[notice.message for notice in saved.notices],
    )
    out.flush()
    return EXIT_OK if success else EXIT_ANALYSIS_ERROR


def analyze_and_save(
    *,
    code: str,
    report: CheckReport,
    source_type: str,
    source_label: str,
    settings: Settings,
    store: RecordStore,
    out: TextIO,
) -> int:
    """完成“先展示机械结论 → 请求模型 → 解析 → 保存”的主流程。"""

    ui.print_static_report(report, out)
    out.flush()
    ui.print_model_start(settings.model, settings.timeout_seconds, out)
    started = time.perf_counter()
    raw_answer: str | None = None
    try:
        raw_answer = llm_client.request_model(code, report.to_dict(), settings)
        sections = llm_client.parse_sections(raw_answer, settings.max_answer_chars)
    except LLMResponseFormatError as exc:
        elapsed = time.perf_counter() - started
        raw_answer = exc.raw_answer if exc.raw_answer else (raw_answer or "")
        ui.print_format_error(str(exc), raw_answer, out)
        record = build_record(
            code=code,
            report=report,
            source_type=source_type,
            source_label=source_label,
            settings=settings,
            status="format_error",
            sections=None,
            raw_answer=raw_answer,
            error=str(exc),
            elapsed_seconds=elapsed,
        )
        return _finish_with_record(record, store=store, out=out, success=False)
    except LLMServiceError as exc:
        elapsed = time.perf_counter() - started
        ui.print_service_error(str(exc), out)
        record = build_record(
            code=code,
            report=report,
            source_type=source_type,
            source_label=source_label,
            settings=settings,
            status="service_error",
            sections=None,
            raw_answer=raw_answer,
            error=str(exc),
            elapsed_seconds=elapsed,
        )
        return _finish_with_record(record, store=store, out=out, success=False)

    elapsed = time.perf_counter() - started
    ui.print_sections(sections, settings.model, elapsed, out)
    out.flush()
    record = build_record(
        code=code,
        report=report,
        source_type=source_type,
        source_label=source_label,
        settings=settings,
        status="success",
        sections=sections,
        raw_answer=raw_answer,
        error=None,
        elapsed_seconds=elapsed,
    )
    return _finish_with_record(record, store=store, out=out, success=True)


def _dispatch(
    argv: Sequence[str],
    *,
    stdin: TextIO,
    out: TextIO,
    settings: Settings,
) -> int:
    parser = build_parser(settings)
    if not argv:
        ui.print_header(out)
        parser.print_help(file=out)
        out.write("\n没有执行分析。请在 --paste、--file、--history 中指定一个。\n")
        return EXIT_OK
    try:
        args = parser.parse_args(list(argv))
    except SystemExit as exc:
        return int(exc.code) if isinstance(exc.code, int) else EXIT_INPUT_ERROR
    if args.data_dir is not None:
        settings = replace(settings, data_dir=args.data_dir.expanduser())
    store = RecordStore(settings.data_dir)

    if args.history is not None:
        ui.print_header(out, subtitle="最近分析历史")
        try:
            result = store.history(args.history)
        except StorageError as exc:
            out.write(f"[历史读取失败] {exc}\n")
            return EXIT_STORAGE_ERROR
        ui.print_history(result, args.history, out)
        out.flush()
        return EXIT_OK

    ui.print_header(out)
    if args.file is not None:
        input_path = Path(args.file)
        source_type = "file"
        source_label = input_path.as_posix()
        try:
            code = read_py_file(input_path, settings.max_code_chars)
        except InputError as exc:
            out.write(f"[输入错误] {exc}\n")
            return EXIT_INPUT_ERROR
    else:
        source_type = "console"
        source_label = "控制台逐行粘贴"
        code = read_pasted_code(stdin, out)
        if len(code) > settings.max_code_chars:
            out.write(
                f"[输入错误] 代码过长：共 {len(code)} 个字符，"
                f"超过上限 {settings.max_code_chars}。请缩小到出错片段后重试。\n"
            )
            return EXIT_INPUT_ERROR

    report = static_check(code)
    if report.is_empty:
        ui.print_static_report(report, out)
        out.write("[输入为空] 没有调用模型。请粘贴非空代码，或选择内容非空的 .py 文件。\n")
        return EXIT_INPUT_ERROR
    return analyze_and_save(
        code=code,
        report=report,
        source_type=source_type,
        source_label=source_label,
        settings=settings,
        store=store,
        out=out,
    )


def run(
    argv: Sequence[str] | None = None,
    *,
    stdin: TextIO | None = None,
    stdout: TextIO | None = None,
    stderr: TextIO | None = None,
    settings: Settings | None = None,
) -> int:
    """可测试的入口：返回退出码，不直接调用 ``sys.exit``（--help 除外）。"""

    arguments = list(sys.argv[1:] if argv is None else argv)
    in_stream = sys.stdin if stdin is None else stdin
    out = sys.stdout if stdout is None else stdout
    err = sys.stderr if stderr is None else stderr
    try:
        active_settings = settings if settings is not None else load_settings()
    except ConfigError as exc:
        err.write(f"[配置错误] {exc}\n")
        return EXIT_INPUT_ERROR
    try:
        return _dispatch(arguments, stdin=in_stream, out=out, settings=active_settings)
    except KeyboardInterrupt:
        out.write("\n[已取消] 已中断本次操作，未完成的内容不会保存。\n")
        return EXIT_CANCELLED
    except Exception as exc:  # 最后一道护栏：不给初学者抛出冗长堆栈
        err.write(f"[内部错误] {type(exc).__name__}: {exc}\n")
        return EXIT_INTERNAL_ERROR


def _configure_streams() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except (ValueError, OSError):
                pass


if __name__ == "__main__":
    _configure_streams()
    raise SystemExit(run())

