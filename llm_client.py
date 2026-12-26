"""构造 Ollama 请求、发送代码与检查结果，并把回答解析成严格的三段结构。"""

from __future__ import annotations

import json
import re
import socket
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any

from config import Settings

SECTION_LABELS = ("问题位置", "原因", "修改建议")
SECTION_KEYS = ("problem_location", "cause", "suggestions")

SYSTEM_PROMPT = """你是一名严谨、克制的 Python 入门课助教。你只分析用户给出的代码和程序机械检查结果，不执行代码。
必须遵守下面的输出协议：
1. 回答必须且只能包含以下三个标题，顺序固定，标题各占一行，标题文字完全一致：
【问题位置】
【原因】
【修改建议】
2. 不得输出开场白、总结、额外标题，也不得把整段回答包进 Markdown 代码块。
3. 三段都必须有实质内容，每段写一到三句完整的话，不要只写一个数字、一个词或一句空话。优先指出 1 个最确定的问题（最多 2 个）；全文正文（不含三个标题和空白）控制在 180 至 480 个字符之间，每段约 40 至 160 个字符。
4. “问题位置”要写明第几行、涉及的语句或对象以及看到的现象，不能只写一个行号；“原因”要解释代码规则或执行后果，不能只复述错误提示；“修改建议”要给出具体可执行的局部改动，不能只说“请修正”。修改建议只针对局部，不要重写整段代码，也不要输出完整程序；确需举例时最多给出 3 行最小修正片段。
5. 机械检查结果是程序已经确认的事实，必须纳入判断；如果程序报告括号不配对，不要声称括号配对。机械检查通过不等于逻辑正确，仍要独立检查语义。
6. 只报告有充分证据的问题。如果代码完全正确或证据不足，在“问题位置”明确写“未发现确定的问题”，并说明静态检查通过但无法证明所有输入下都正确；在“原因”中解释为什么不应当虚构问题以及当前检查的局限；在“修改建议”中给出 1 至 2 个具体测试输入或需要保留的注意事项。不要为了显得有用而虚构错误，也不要把纯风格偏好说成错误。
7. 区分确定与推测：不确定时明确写“可能需要验证”。不要编造没有提供的运行结果、报错信息或题目需求。
8. 空行、空格、命名风格、是否写注释、代码是否够短等纯风格或格式偏好一律不算错误，不要把它们写成“问题位置”。如果机械检查通过且没有会导致报错或结果错误的逻辑问题，就直接给出“未发现确定的问题”，不要用风格建议填充三段。"""


class LLMError(Exception):
    """模型调用的公共异常基类。"""


class LLMServiceError(LLMError):
    """无法连接服务、超时、HTTP 错误或服务响应外壳异常。"""


class LLMResponseFormatError(LLMError):
    """模型有返回文本，但不符合三段格式或篇幅要求。"""

    def __init__(self, message: str, raw_answer: str = "") -> None:
        super().__init__(message)
        self.raw_answer = raw_answer


@dataclass(frozen=True)
class AnalysisSections:
    """解析成功后的三段回答，字段顺序与提示词一致。"""

    problem_location: str
    cause: str
    suggestions: str

    def to_dict(self) -> dict[str, str]:
        return {
            "problem_location": self.problem_location,
            "cause": self.cause,
            "suggestions": self.suggestions,
        }

    def character_count(self) -> int:
        """统计正文中非空白字符数，不含标题。"""

        return sum(
            len("".join(text.split()))
            for text in (self.problem_location, self.cause, self.suggestions)
        )


def _numbered_code(code: str) -> str:
    """给代码加行号，帮助小模型定位；行号只用于展示，不属于源码。"""

    return "\n".join(
        f"{line_number:>4} | {line}"
        for line_number, line in enumerate(code.splitlines(), start=1)
    )


def build_messages(
    code: str, check_result: dict[str, Any]
) -> list[dict[str, str]]:
    """构造 chat messages：系统提示词约束结构，用户消息同时给出代码与检查结果。"""

    checks = json.dumps(check_result, ensure_ascii=False, indent=2)
    user_prompt = (
        "请分析下面的 Python 代码。\n\n"
        "一、程序机械检查结果（JSON，其中 conclusion 与 issues 是程序已确定的结论）：\n"
        f"{checks}\n\n"
        "二、待分析代码（左侧行号只用于定位，不属于源码）：\n"
        "```python\n"
        f"{_numbered_code(code)}\n"
        "```\n\n"
        "请只按系统规定输出三个标题及其内容；不要重写整段代码。"
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]


def build_payload(
    code: str, check_result: dict[str, Any], settings: Settings
) -> dict[str, Any]:
    """构造 Ollama /api/chat 的非流式请求体。"""

    return {
        "model": settings.model,
        "messages": build_messages(code, check_result),
        "stream": False,
        "options": {
            "temperature": settings.temperature,
            "top_p": settings.top_p,
            "num_predict": settings.num_predict,
            "num_ctx": settings.num_ctx,
        },
    }


def _http_error_detail(exc: urllib.error.HTTPError) -> str:
    try:
        body = exc.read().decode("utf-8", errors="replace")
        payload = json.loads(body)
        detail = payload.get("error") if isinstance(payload, dict) else None
        if isinstance(detail, str) and detail.strip():
            return detail.strip()[:300]
    except Exception:
        pass
    finally:
        try:
            exc.close()
        except Exception:
            pass
    return str(exc.reason or "未提供错误详情")


def _connection_error(settings: Settings, reason: object) -> LLMServiceError:
    reason_text = str(reason).rstrip("。.")
    return LLMServiceError(
        f"无法连接模型服务 {settings.base_url}：{reason_text}。"
        "请确认已启动 Ollama（命令：ollama serve），并检查 OLLAMA_BASE_URL。"
    )


def request_model(
    code: str, check_result: dict[str, Any], settings: Settings
) -> str:
    """把代码和机械检查结果发送给 Ollama，返回模型原始文本。

    本函数只负责传输层；三段格式由 ``parse_sections`` 单独校验。
    """

    endpoint = settings.base_url.rstrip("/") + "/api/chat"
    payload = build_payload(code, check_result, settings)
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(
        endpoint,
        data=data,
        headers={"Content-Type": "application/json; charset=utf-8"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=settings.timeout_seconds) as response:
            body = response.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        detail = _http_error_detail(exc)
        hint = ""
        if exc.code == 404 or "not found" in detail.lower():
            hint = f" 请确认模型名称，并运行：ollama pull {settings.model}"
        raise LLMServiceError(
            f"模型服务返回 HTTP {exc.code}：{detail}。{hint}".strip()
        ) from exc
    except (TimeoutError, socket.timeout) as exc:
        raise LLMServiceError(
            f"模型服务响应超时（超过 {settings.timeout_seconds:g} 秒）。"
            "可以先关闭占用显存的其他程序，或调大 LLM_TIMEOUT_SECONDS 后重试。"
        ) from exc
    except urllib.error.URLError as exc:
        reason = exc.reason
        if isinstance(reason, (TimeoutError, socket.timeout)):
            raise LLMServiceError(
                f"模型服务响应超时（超过 {settings.timeout_seconds:g} 秒）。"
                "可以先关闭占用显存的其他程序，或调大 LLM_TIMEOUT_SECONDS 后重试。"
            ) from exc
        raise _connection_error(settings, reason) from exc
    except (ConnectionError, OSError) as exc:
        raise _connection_error(settings, exc) from exc

    try:
        response_payload = json.loads(body)
    except json.JSONDecodeError as exc:
        raise LLMServiceError(
            "模型服务返回的不是有效 JSON，无法读取 message.content；"
            "请确认 OLLAMA_BASE_URL 指向 Ollama 的 /api/chat 接口。"
        ) from exc
    if not isinstance(response_payload, dict):
        raise LLMServiceError("模型服务响应顶层的 JSON 不是对象，响应格式异常。")
    if response_payload.get("error"):
        raise LLMServiceError(f"模型服务返回错误：{response_payload['error']}")
    message = response_payload.get("message")
    content = message.get("content") if isinstance(message, dict) else None
    if content is None and isinstance(response_payload.get("response"), str):
        # 兼容旧版 /api/generate 风格的响应；正常 /api/chat 走 message.content。
        content = response_payload["response"]
    if not isinstance(content, str):
        raise LLMServiceError(
            "模型服务响应缺少字符串类型的 message.content，可能不是 Ollama /api/chat 响应。"
        )
    if not content.strip():
        raise LLMResponseFormatError("模型返回了空回答，无法按三段格式展示。", content)
    return content


def _match_heading(line: str) -> tuple[str, str] | None:
    """识别一行是否为三个约定标题之一，允许常见但克制的 Markdown 装饰。"""

    stripped = line.strip()
    if not stripped:
        return None
    had_hash = bool(re.match(r"^#{1,6}[ \t]+\S", stripped))
    stripped = re.sub(r"^#{1,6}[ \t]+", "", stripped)
    had_bold = "**" in stripped or "__" in stripped
    compact = stripped.replace("**", "").replace("__", "")
    for label in SECTION_LABELS:
        bracket = re.match(
            rf"^【\s*{re.escape(label)}\s*】\s*[：:]?\s*(.*)$", compact
        )
        if bracket:
            return label, bracket.group(1).strip()
        with_colon = re.match(
            rf"^{re.escape(label)}\s*[：:]\s*(.*)$", compact
        )
        if with_colon:
            return label, with_colon.group(1).strip()
        # 单独的“原因”可能是正文里的一个词；只有加粗或 Markdown 标题
        # 这种明确的排版才当作无冒号、无方括号的标题。
        if compact == label and (had_hash or had_bold):
            return label, ""
    return None


def parse_sections(raw_text: str, max_chars: int = 1000) -> AnalysisSections:
    """解析并严格校验 “问题位置 / 原因 / 修改建议” 三段回答。

    任何缺段、乱序、重复、额外标题、开场白、正文为空或超长都会抛出
    ``LLMResponseFormatError``，而不是返回空字段或猜测内容。
    """

    if not isinstance(raw_text, str) or not raw_text.strip():
        raise LLMResponseFormatError("模型返回为空，无法解析三段内容。", raw_text or "")
    normalized = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    bodies: dict[str, list[str]] = {label: [] for label in SECTION_LABELS}
    found: list[str] = []
    current: str | None = None
    for line in normalized.split("\n"):
        heading = _match_heading(line)
        if heading is not None:
            label, inline_text = heading
            if label in found:
                raise LLMResponseFormatError(
                    f"三段格式错误：标题“{label}”重复出现。", raw_text
                )
            expected = SECTION_LABELS[len(found)]
            if label != expected:
                raise LLMResponseFormatError(
                    f"三段格式错误：此时期望标题“{expected}”，却出现“{label}”。"
                    "必须按“问题位置 → 原因 → 修改建议”的顺序各出现一次。",
                    raw_text,
                )
            found.append(label)
            current = label
            if inline_text:
                bodies[label].append(inline_text)
            continue
        if current is None:
            if line.strip():
                raise LLMResponseFormatError(
                    "三段格式错误：第一个标题“【问题位置】”之前出现了非空内容"
                    "（开场白、额外标题或代码围栏）。",
                    raw_text,
                )
            continue
        stripped = line.strip()
        if stripped.startswith("#") and re.match(r"^#{1,6}[ \t]+\S", stripped):
            raise LLMResponseFormatError(
                f"三段格式错误：在“{current}”部分出现了额外的 Markdown 标题。",
                raw_text,
            )
        if re.match(r"^【[^】]{1,20}】$", stripped):
            raise LLMResponseFormatError(
                f"三段格式错误：出现了未约定的额外标题 {stripped}。", raw_text
            )
        bodies[current].append(line)

    missing = [label for label in SECTION_LABELS if label not in found]
    if missing:
        raise LLMResponseFormatError(
            "三段格式错误：缺少 "
            + "、".join(f"“{label}”" for label in missing)
            + " 部分。",
            raw_text,
        )
    cleaned: dict[str, str] = {}
    for label in SECTION_LABELS:
        text = "\n".join(bodies[label]).strip()
        if not text:
            raise LLMResponseFormatError(
                f"三段格式错误：“{label}”部分只有标题，没有内容。", raw_text
            )
        cleaned[label] = text
    sections = AnalysisSections(
        problem_location=cleaned["问题位置"],
        cause=cleaned["原因"],
        suggestions=cleaned["修改建议"],
    )
    total = sections.character_count()
    if total > max_chars:
        raise LLMResponseFormatError(
            f"模型回答的正文共 {total} 个非空白字符，超过允许的 {max_chars} 个字符上限。",
            raw_text,
        )
    return sections


def summarize_sections(sections: AnalysisSections, limit: int = 46) -> str:
    """用“问题位置”首行生成历史列表里的短摘要，超长时用省略号收尾。"""

    first_line = next(
        (line.strip() for line in sections.problem_location.splitlines() if line.strip()),
        "未提供",
    )
    summary = re.sub(r"\s+", " ", first_line)
    summary = re.sub(r"^(?:[-*•]|\d+[.、)])\s*", "", summary)
    if len(summary) > limit:
        return summary[: limit - 1].rstrip() + "…"
    return summary
