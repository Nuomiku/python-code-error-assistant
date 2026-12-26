"""JSON 记录、历史索引、原子写入与损坏恢复测试（全部在临时目录中运行）。"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from storage import RecordStore, StorageError


def make_record(
    index: int,
    *,
    time: str | None = None,
    status: str = "success",
    summary: str | None = None,
) -> dict:
    if status == "success":
        answer = {
            "problem_location": f"第 {index} 行：中文问题定位",
            "cause": "这里解释原因，保留中文。",
            "suggestions": "补上右括号 `)`，然后重新运行。",
        }
        raw = (
            f"【问题位置】\n{answer['problem_location']}\n"
            f"【原因】\n{answer['cause']}\n"
            f"【修改建议】\n{answer['suggestions']}\n"
        )
    else:
        answer = None
        raw = "模型原始回答未按三段输出" if status == "format_error" else None
    return {
        "id": f"20261226-10000{index}-abc{index}",
        "time": time or f"2026-12-26T10:00:0{index}+08:00",
        "source_type": "file" if index % 2 else "console",
        "source_label": f"examples/demo{index}.py" if index % 2 else "控制台逐行粘贴",
        "code": f'print("中文 {index}")  # 代码\n',
        "static_check": {
            "is_empty": False,
            "brackets": {"ok": True, "issues": []},
            "colons": {"ok": True, "issues": []},
            "conclusion": "机械检查通过",
        },
        "model_answer": answer,
        "raw_model_answer": raw,
        "status": status,
        "summary": summary or f"第 {index} 行：中文问题摘要",
        "error": None if status == "success" else "解析失败或服务不可用",
    }


class StorageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.data_dir = Path(self.temporary.name) / "data"
        self.store = RecordStore(self.data_dir)

    def test_save_writes_three_files_with_unescaped_chinese(self) -> None:
        result = self.store.save(make_record(1))
        self.assertEqual(result.path, self.store.records_path)
        self.assertEqual(result.notices, [])
        for path in (
            self.store.records_path,
            self.store.index_path,
            self.store.last_result_path,
        ):
            self.assertTrue(path.is_file(), path)
        raw_text = self.store.records_path.read_text(encoding="utf-8")
        self.assertIn("中文问题定位", raw_text)
        self.assertIn("补上右括号", raw_text)
        self.assertNotIn("\\u4e2d", raw_text)
        records = json.loads(raw_text)
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["code"], 'print("中文 1")  # 代码\n')
        index = json.loads(self.store.index_path.read_text(encoding="utf-8"))
        self.assertEqual(
            index,
            [
                {
                    "id": records[0]["id"],
                    "time": records[0]["time"],
                    "source_label": records[0]["source_label"],
                    "summary": records[0]["summary"],
                    "status": "success",
                }
            ],
        )
        self.assertEqual(
            json.loads(self.store.last_result_path.read_text(encoding="utf-8")),
            records[0],
        )
        self.assertEqual(list(self.data_dir.glob("*.tmp")), [])
        self.assertEqual(list(self.data_dir.glob(".*.tmp")), [])

    def test_history_is_newest_first_and_honours_limit(self) -> None:
        self.store.save(make_record(1, time="2026-12-26T10:00:01+08:00"))
        self.store.save(make_record(2, time="2026-12-26T10:00:03+08:00"))
        self.store.save(make_record(3, time="2026-12-26T10:00:02+08:00"))
        result = self.store.history(limit=2)
        self.assertEqual([entry["id"] for entry in result.entries], [
            make_record(2)["id"],
            make_record(3)["id"],
        ])
        self.assertEqual(result.total, 3)
        self.assertEqual(result.notices, [])
        all_entries = self.store.history(limit=99)
        self.assertEqual([e["id"] for e in all_entries.entries], [
            make_record(2)["id"],
            make_record(3)["id"],
            make_record(1)["id"],
        ])

    def test_history_contains_failure_records_and_summary(self) -> None:
        self.store.save(make_record(1, status="format_error", summary="解析失败：回答不符合三段格式"))
        entry = self.store.history(1).entries[0]
        self.assertEqual(entry["status"], "format_error")
        self.assertIn("解析失败", entry["summary"])

    def test_history_on_new_store_is_empty_and_creates_index(self) -> None:
        result = self.store.history(5)
        self.assertEqual(result.entries, [])
        self.assertEqual(result.total, 0)
        self.assertEqual(result.notices, [])
        self.assertTrue(self.store.index_path.is_file())
        self.assertEqual(json.loads(self.store.index_path.read_text("utf-8")), [])

    def test_invalid_history_limit(self) -> None:
        for value in (0, -1, True, "5"):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    self.store.history(value)  # type: ignore[arg-type]

    def test_invalid_record_is_rejected_without_writing(self) -> None:
        bad = make_record(1)
        del bad["code"]
        with self.assertRaises(StorageError):
            self.store.save(bad)
        self.assertFalse(self.store.records_path.exists())

    def test_duplicate_record_id_is_rejected(self) -> None:
        self.store.save(make_record(1))
        original = self.store.records_path.read_text(encoding="utf-8")
        with self.assertRaises(StorageError):
            self.store.save(make_record(1))
        self.assertEqual(self.store.records_path.read_text(encoding="utf-8"), original)

    def test_corrupted_index_is_backed_up_and_rebuilt(self) -> None:
        self.store.save(make_record(1))
        self.store.save(make_record(2))
        broken = '{"id": "oops", '  # 故意截断
        self.store.index_path.write_text(broken, encoding="utf-8")
        result = self.store.history(5)
        self.assertEqual(result.total, 2)
        self.assertEqual(len(result.entries), 2)
        self.assertEqual([n.code for n in result.notices], ["index_corrupt"])
        notice = result.notices[0]
        self.assertIsNotNone(notice.backup_path)
        self.assertTrue(notice.backup_path.is_file())
        self.assertEqual(notice.backup_path.read_text(encoding="utf-8"), broken)
        self.assertIn("index.json", notice.message)
        self.assertEqual(len(json.loads(self.store.index_path.read_text("utf-8"))), 2)

    def test_structurally_invalid_index_is_treated_as_corrupt(self) -> None:
        self.store.save(make_record(1))
        self.store.index_path.write_text('[{"id": "only-id"}]', encoding="utf-8")
        result = self.store.history(5)
        self.assertEqual([n.code for n in result.notices], ["index_corrupt"])
        self.assertEqual(result.total, 1)

    def test_save_with_corrupted_index_backs_it_up_and_preserves_records(self) -> None:
        self.store.save(make_record(1))
        self.store.index_path.write_text("not-json", encoding="utf-8")
        result = self.store.save(make_record(2))
        self.assertEqual([n.code for n in result.notices], ["index_corrupt"])
        self.assertTrue(result.notices[0].backup_path.is_file())
        history = self.store.history(10)
        self.assertEqual(history.total, 2)
        self.assertEqual(history.notices, [])
        self.assertEqual(json.loads(self.store.index_path.read_text("utf-8"))[-1]["id"],
                         make_record(2)["id"])

    def test_corrupted_records_are_backed_up_and_reset(self) -> None:
        self.store.save(make_record(1))
        self.store.save(make_record(2))
        broken = '[{"id": "cut off"'
        self.store.records_path.write_text(broken, encoding="utf-8")
        result = self.store.history(5)
        self.assertEqual(result.entries, [])
        self.assertEqual(result.total, 0)
        self.assertEqual([n.code for n in result.notices], ["records_corrupt"])
        notice = result.notices[0]
        self.assertIsNotNone(notice.backup_path)
        self.assertTrue(notice.backup_path.is_file())
        self.assertEqual(notice.backup_path.read_text(encoding="utf-8"), broken)
        self.assertIn("records.json", notice.message)
        self.assertIn("空记录库", notice.message)
        self.assertEqual(json.loads(self.store.records_path.read_text("utf-8")), [])
        self.assertEqual(json.loads(self.store.index_path.read_text("utf-8")), [])

    def test_records_with_invalid_structure_are_treated_as_corrupt(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        for bad in ('{"not": "a list"}', '[{"id": "missing-fields"}]'):
            with self.subTest(bad=bad):
                self.store.records_path.write_text(bad, encoding="utf-8")
                self.store.index_path.unlink(missing_ok=True)
                result = self.store.history(5)
                self.assertEqual([n.code for n in result.notices], ["records_corrupt"])
                self.assertEqual(result.total, 0)
                self.assertTrue(result.notices[0].backup_path.is_file())

    def test_invalid_utf8_records_are_backed_up(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        raw = b"\xff\xfe{bad"
        self.store.records_path.write_bytes(raw)
        result = self.store.history(5)
        self.assertEqual([n.code for n in result.notices], ["records_corrupt"])
        self.assertEqual(result.notices[0].backup_path.read_bytes(), raw)
        self.assertEqual(result.total, 0)

    def test_save_after_records_recovery_keeps_new_record_and_notice(self) -> None:
        self.store.save(make_record(1))
        self.store.records_path.write_text("broken", encoding="utf-8")
        saved = self.store.save(make_record(2))
        self.assertEqual([n.code for n in saved.notices], ["records_corrupt"])
        records = json.loads(self.store.records_path.read_text("utf-8"))
        self.assertEqual([r["id"] for r in records], [make_record(2)["id"]])
        self.assertEqual(self.store.history(10).total, 1)

    def test_valid_but_out_of_sync_index_is_backed_up_and_rebuilt(self) -> None:
        self.store.save(make_record(1))
        self.store.save(make_record(2))
        index = json.loads(self.store.index_path.read_text("utf-8"))
        index.pop()
        self.store.index_path.write_text(
            json.dumps(index, ensure_ascii=False), encoding="utf-8"
        )
        result = self.store.history(10)
        self.assertEqual(result.total, 2)
        self.assertEqual([n.code for n in result.notices], ["index_out_of_sync"])
        self.assertIn(".stale-", result.notices[0].backup_path.name)
        self.assertTrue(result.notices[0].backup_path.is_file())

    def test_data_path_is_a_file_raises_storage_error(self) -> None:
        self.data_dir.write_text("I am a file", encoding="utf-8")
        with self.assertRaises(StorageError):
            self.store.save(make_record(1))
        with self.assertRaises(StorageError):
            self.store.history(1)

    def test_failed_and_success_records_can_coexist(self) -> None:
        self.store.save(make_record(1))
        self.store.save(make_record(2, status="service_error", summary="分析失败：模型服务不可用"))
        self.store.save(make_record(3, status="format_error", summary="解析失败：格式不符"))
        history = self.store.history(5)
        self.assertEqual([e["status"] for e in history.entries],
                         ["format_error", "service_error", "success"])
        self.assertEqual(history.total, 3)


if __name__ == "__main__":
    unittest.main()
