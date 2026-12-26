"""数据持久化：完整 JSON 记录、历史索引、最近一次结果与损坏恢复。"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

RECORDS_FILENAME = "records.json"
INDEX_FILENAME = "index.json"
LAST_RESULT_FILENAME = "last_result.json"
BACKUP_DIRNAME = "backups"

_RECORD_FIELDS = {
    "id",
    "time",
    "source_type",
    "source_label",
    "code",
    "static_check",
    "model_answer",
    "raw_model_answer",
    "status",
    "summary",
}
_INDEX_FIELDS = {"id", "time", "source_label", "summary", "status"}
_STATUSES = {"success", "format_error", "service_error"}


class StorageError(Exception):
    """数据目录不可写、磁盘 IO 失败等无法自动恢复的存储问题。"""


class _CorruptJSON(Exception):
    """内部异常：文件存在，但其内容不是合法 JSON 或结构不符合约定。"""


@dataclass(frozen=True)
class RecoveryNotice:
    """自动恢复的结果，供控制台明确告诉用户原文件备份到了哪里。"""

    code: str
    message: str
    backup_path: Path | None = None


@dataclass
class HistoryResult:
    entries: list[dict[str, Any]] = field(default_factory=list)
    total: int = 0
    notices: list[RecoveryNotice] = field(default_factory=list)


@dataclass
class SaveResult:
    path: Path
    notices: list[RecoveryNotice] = field(default_factory=list)


def _is_valid_index_entry(entry: Any) -> bool:
    return (
        isinstance(entry, dict)
        and all(field in entry for field in _INDEX_FIELDS)
        and all(isinstance(entry[field], str) for field in _INDEX_FIELDS)
    )


def _is_valid_record(record: Any) -> bool:
    if not isinstance(record, dict) or not _RECORD_FIELDS.issubset(record):
        return False
    for name in ("id", "time", "source_type", "source_label", "code", "status", "summary"):
        if not isinstance(record[name], str):
            return False
    if not record["id"].strip() or record["source_type"] not in {"file", "console"}:
        return False
    if record["status"] not in _STATUSES:
        return False
    if not isinstance(record["static_check"], dict):
        return False
    if record["model_answer"] is not None:
        answer = record["model_answer"]
        if not isinstance(answer, dict):
            return False
        if not all(
            isinstance(answer.get(key), str)
            for key in ("problem_location", "cause", "suggestions")
        ):
            return False
    if record["raw_model_answer"] is not None and not isinstance(
        record["raw_model_answer"], str
    ):
        return False
    if record["status"] == "success" and not isinstance(record["model_answer"], dict):
        return False
    return True


def _index_entry(record: dict[str, Any]) -> dict[str, str]:
    return {
        "id": record["id"],
        "time": record["time"],
        "source_label": record["source_label"],
        "summary": record["summary"],
        "status": record["status"],
    }


class RecordStore:
    """管理 ``data/`` 下的三个 JSON 文件。

    * ``records.json``：所有完整记录，是唯一事实来源；
    * ``index.json``：历史列表用的轻量索引，可由完整记录重建；
    * ``last_result.json``：最近一次完整分析，便于外部程序读取。

    每次写入都先写同目录临时文件，再用 ``os.replace`` 原子替换。若已有的
    ``records.json`` 或 ``index.json`` 损坏，会先把原文件复制到 backups/
    再恢复为空/重建索引，绝不静默覆盖损坏的原件。
    """

    def __init__(self, data_dir: Path) -> None:
        self.data_dir = Path(data_dir)
        self.records_path = self.data_dir / RECORDS_FILENAME
        self.index_path = self.data_dir / INDEX_FILENAME
        self.last_result_path = self.data_dir / LAST_RESULT_FILENAME
        self.backup_dir = self.data_dir / BACKUP_DIRNAME

    def _ensure_data_dir(self) -> None:
        try:
            self.data_dir.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise StorageError(
                f"无法创建数据目录 {self.data_dir}：{exc}。请检查路径与写入权限。"
            ) from exc
        if not self.data_dir.is_dir():
            raise StorageError(f"数据路径 {self.data_dir} 不是目录，无法保存 JSON 记录。")

    @staticmethod
    def _read_json(path: Path, label: str) -> Any:
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError as exc:
            raise _CorruptJSON(f"{label}不是有效的 UTF-8 文本：{exc}") from exc
        except OSError as exc:
            raise StorageError(f"无法读取{label} {path}：{exc}。请检查文件权限。") from exc
        try:
            return json.loads(text)
        except json.JSONDecodeError as exc:
            raise _CorruptJSON(
                f"{label}的 JSON 语法错误（第 {exc.lineno} 行第 {exc.colno} 列：{exc.msg}）"
            ) from exc

    def _write_json(self, path: Path, data: Any) -> None:
        self._ensure_data_dir()
        temporary: Path | None = None
        try:
            descriptor, temporary_name = tempfile.mkstemp(
                prefix=f".{path.name}.", suffix=".tmp", dir=self.data_dir
            )
            temporary = Path(temporary_name)
            with os.fdopen(
                descriptor, "w", encoding="utf-8", newline="\n"
            ) as handle:
                json.dump(data, handle, ensure_ascii=False, indent=2)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, path)
            temporary = None
        except (OSError, TypeError, ValueError) as exc:
            raise StorageError(f"写入 JSON 文件 {path} 失败：{exc}。") from exc
        finally:
            if temporary is not None:
                try:
                    temporary.unlink(missing_ok=True)
                except OSError:
                    pass

    def _backup(self, path: Path, tag: str = "corrupt") -> Path:
        try:
            self.backup_dir.mkdir(parents=True, exist_ok=True)
            timestamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
            backup = self.backup_dir / f"{path.stem}.{tag}-{timestamp}{path.suffix}"
            shutil.copy2(path, backup)
            return backup
        except OSError as exc:
            raise StorageError(
                f"检测到 {path.name} 损坏，但备份原文件失败：{exc}。为避免丢失数据，未覆盖原文件。"
            ) from exc

    def _load_records(
        self, notices: list[RecoveryNotice]
    ) -> tuple[list[dict[str, Any]], bool]:
        if not self.records_path.exists():
            return [], False
        try:
            data = self._read_json(self.records_path, "记录文件")
            if not isinstance(data, list):
                raise _CorruptJSON("记录文件的顶层必须是 JSON 数组")
            for index, record in enumerate(data, start=1):
                if not _is_valid_record(record):
                    raise _CorruptJSON(
                        f"记录文件第 {index} 条记录缺少必要字段或字段类型不符合约定"
                    )
            return data, False
        except _CorruptJSON as exc:
            backup = self._backup(self.records_path)
            self._write_json(self.records_path, [])
            notices.append(
                RecoveryNotice(
                    "records_corrupt",
                    f"[数据恢复] 检测到 records.json 损坏：{exc}。"
                    f"原文件已备份为 {backup}，并已建立空记录库继续运行。",
                    backup,
                )
            )
            return [], True

    def _read_index_or_corrupt(self) -> list[dict[str, str]] | None:
        if not self.index_path.exists():
            return None
        data = self._read_json(self.index_path, "历史索引")
        if not isinstance(data, list):
            raise _CorruptJSON("历史索引的顶层必须是 JSON 数组")
        for index, entry in enumerate(data, start=1):
            if not _is_valid_index_entry(entry):
                raise _CorruptJSON(f"历史索引第 {index} 条缺少必要字段或字段类型不符")
        return data

    def save(self, record: dict[str, Any]) -> SaveResult:
        """追加一条完整记录，重写索引和最近结果；返回写入路径与恢复提示。"""

        if not _is_valid_record(record):
            raise StorageError("待保存的记录缺少必要字段或字段类型不符合约定。")
        self._ensure_data_dir()
        notices: list[RecoveryNotice] = []
        records, _ = self._load_records(notices)
        if any(item["id"] == record["id"] for item in records):
            raise StorageError(f"记录编号 {record['id']} 已存在，未覆盖旧记录。")

        # index.json 是派生文件：即使它损坏也不应阻止保存新分析。
        # 但在覆盖前要备份损坏的索引并告诉用户。
        try:
            self._read_index_or_corrupt()
        except _CorruptJSON as exc:
            backup = self._backup(self.index_path)
            notices.append(
                RecoveryNotice(
                    "index_corrupt",
                    f"[数据恢复] 检测到 index.json 损坏：{exc}。"
                    f"原索引已备份为 {backup}，将依据完整记录自动重建。",
                    backup,
                )
            )

        updated = [*records, record]
        index_entries = [_index_entry(item) for item in updated]
        self._write_json(self.records_path, updated)
        self._write_json(self.index_path, index_entries)
        self._write_json(self.last_result_path, record)
        return SaveResult(path=self.records_path, notices=notices)

    def history(self, limit: int = 5) -> HistoryResult:
        """返回最近 ``limit`` 条索引（按时间倒序），并按需修复缺失/损坏的索引。"""

        if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
            raise ValueError("历史条数 limit 必须是正整数。")
        self._ensure_data_dir()
        notices: list[RecoveryNotice] = []
        records, records_recovered = self._load_records(notices)
        expected = [_index_entry(record) for record in records]
        index: list[dict[str, str]] | None = None
        index_existed = self.index_path.exists()
        try:
            index = self._read_index_or_corrupt()
        except _CorruptJSON as exc:
            backup = self._backup(self.index_path)
            notices.append(
                RecoveryNotice(
                    "index_corrupt",
                    f"[数据恢复] 检测到 index.json 损坏：{exc}。"
                    f"原索引已备份为 {backup}，并正依据 records.json 重建。",
                    backup,
                )
            )
            index = None
        if index is None:
            index = expected
            self._write_json(self.index_path, index)
        elif index != expected:
            # 索引是派生数据，校验不通过时按完整记录重建；若记录刚恢复为空，
            # 不再为旧索引重复告警。
            if not records_recovered:
                backup = self._backup(self.index_path, tag="stale")
                notices.append(
                    RecoveryNotice(
                        "index_out_of_sync",
                        f"[数据修复] index.json 与 records.json 不一致，已备份旧索引为 {backup} "
                        "并依据完整记录重建。",
                        backup,
                    )
                )
            index = expected
            self._write_json(self.index_path, index)
        ordered = sorted(index, key=lambda entry: entry["time"], reverse=True)
        return HistoryResult(
            entries=ordered[:limit], total=len(index), notices=notices
        )

