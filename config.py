"""项目配置：模型名称、服务地址、超时时间及运行参数。

所有配置都有安全的默认值，也可以用环境变量临时覆盖：
    OLLAMA_BASE_URL   Ollama 服务地址
    OLLAMA_MODEL      模型名称
    LLM_TIMEOUT_SECONDS  单次请求超时（秒）
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

APP_TITLE = "Python 代码错题智能分析助手"
PROJECT_ROOT = Path(__file__).resolve().parent

DEFAULT_BASE_URL = "http://127.0.0.1:11434"
DEFAULT_MODEL = "qwen2.5-coder:7b"
DEFAULT_TIMEOUT_SECONDS = 180.0
DEFAULT_HISTORY_LIMIT = 5


class ConfigError(ValueError):
    """配置值不合法，主程序会把它转成可读提示而不是抛出堆栈。"""


@dataclass(frozen=True)
class Settings:
    """一次运行需要的全部配置；冻结后可安全传给各模块。"""

    data_dir: Path = PROJECT_ROOT / "data"
    base_url: str = DEFAULT_BASE_URL
    model: str = DEFAULT_MODEL
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS
    temperature: float = 0.1
    top_p: float = 0.8
    num_predict: int = 900
    num_ctx: int = 4096
    max_code_chars: int = 20000
    max_answer_chars: int = 1000
    default_history_limit: int = DEFAULT_HISTORY_LIMIT


def _read_positive_float(
    env: Mapping[str, str], name: str, default: float
) -> float:
    raw = env.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = float(raw)
    except ValueError as exc:
        raise ConfigError(f"环境变量 {name} 必须是数字，当前值为 {raw!r}。") from exc
    if value <= 0:
        raise ConfigError(f"环境变量 {name} 必须大于 0，当前值为 {raw!r}。")
    return value


def load_settings(env: Mapping[str, str] | None = None) -> Settings:
    """读取环境变量并校验关键配置。

    地址可以写成 ``127.0.0.1:11434``，会自动补上 ``http://``。其余运行参数
    使用 dataclass 默认值，测试时可显式传入自己的 ``Settings``。
    """

    values = os.environ if env is None else env
    base_url = (values.get("OLLAMA_BASE_URL") or DEFAULT_BASE_URL).strip().rstrip("/")
    if not base_url:
        raise ConfigError("Ollama 服务地址不能为空，请检查 OLLAMA_BASE_URL。")
    if "://" not in base_url:
        base_url = "http://" + base_url
    if not base_url.startswith(("http://", "https://")):
        raise ConfigError(
            "OLLAMA_BASE_URL 必须以 http:// 或 https:// 开头，"
            f"当前值为 {base_url!r}。"
        )
    model = (values.get("OLLAMA_MODEL") or DEFAULT_MODEL).strip()
    if not model:
        raise ConfigError("模型名称不能为空，请检查 OLLAMA_MODEL。")
    timeout = _read_positive_float(
        values, "LLM_TIMEOUT_SECONDS", DEFAULT_TIMEOUT_SECONDS
    )
    return Settings(base_url=base_url, model=model, timeout_seconds=timeout)
