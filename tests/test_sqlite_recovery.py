"""Exercise snapshot recovery against the real SQLite schema and query API."""

import json
import shutil
import sqlite3
from contextlib import closing
from pathlib import Path

from storage.db import open_db

SCHEMA = Path(__file__).resolve().parents[1] / "storage" / "schema.sql"
STAMP = "2026-12-01T12:00:00+00:00"
URL = "https://example.invalid/recovery-marker"
WINDOW = {
    "published_start_utc": "2026-12-01T00:00:00+00:00",
    "published_end_utc": "2026-12-01T23:59:59+00:00",
    "source_id": "fixture-feed",
    "region": "fixture-region",
}


def snapshot(source, destination):
    with (
        closing(
            sqlite3.connect(source.resolve().as_uri() + "?mode=ro", uri=True)
        ) as src,
        closing(sqlite3.connect(destination)) as dst,
    ):
        src.backup(dst)


def test_sqlite_backup_restores_committed_wal_rows(tmp_path):
    live_path = tmp_path / "live.sqlite3"
    backup_path = tmp_path / "backup.sqlite3"
    restored_path = tmp_path / "restored.sqlite3"
    live = open_db(str(live_path))
    restored = open_db(str(restored_path))

    try:
        live.init_db(str(SCHEMA))
        writer = live.connect()
        assert writer.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
        writer.execute("PRAGMA wal_autocheckpoint=0")
        assert tuple(writer.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()) == (
            0,
            0,
            0,
        )

        run_id = live.run_start("daily")
        live.upsert_source("fixture-feed", label="Fixture", region="fixture-region")
        raw_id = live.insert_raw_item(
            run_id=run_id,
            ingested_at_utc=STAMP,
            source_id="fixture-feed",
            feed_url=None,
            title="Recovery marker",
            url=URL,
            published_raw=STAMP,
            raw_json_obj={"marker": True},
        )
        live.upsert_document(
            doc_id="wal-marker",
            run_id=run_id,
            normalized_at_utc=STAMP,
            ingested_at_utc=STAMP,
            published_at_utc=STAMP,
            source_id="fixture-feed",
            source_label="Fixture",
            region="fixture-region",
            category=None,
            feed_url=None,
            url=URL,
            title="Recovery marker",
            body_text="Committed after the checkpoint.",
        )
        result_id = live.upsert_analysis_result(
            run_id=run_id,
            module="frequency_drift",
            window_start_utc="2026-12-01",
            window_end_utc="2026-12-01",
            baseline_start_utc=None,
            baseline_end_utc=None,
            group_by="region",
            params={},
            result={"documents": 1},
        )
        live.run_finish(run_id)
        assert live_path.with_name("live.sqlite3-wal").stat().st_size > 0

        # A main-file copy can look healthy while dropping committed WAL rows.
        main_only = tmp_path / "main-only.sqlite3"
        shutil.copyfile(live_path, main_only)
        with closing(sqlite3.connect(main_only)) as incomplete:
            assert incomplete.execute("PRAGMA integrity_check").fetchall() == [("ok",)]
            assert incomplete.execute("SELECT count(*) FROM documents").fetchone() == (
                0,
            )

        snapshot(live_path, backup_path)
        with live.transaction() as conn:
            conn.execute("DELETE FROM documents WHERE doc_id = ?", ("wal-marker",))
        assert live.query_documents_window(**WINDOW) == []

        snapshot(backup_path, restored_path)
        recovered = restored.connect()
        assert [tuple(row) for row in recovered.execute("PRAGMA integrity_check")] == [
            ("ok",)
        ]
        assert recovered.execute("PRAGMA foreign_key_check").fetchall() == []
        counts = recovered.execute("""
            SELECT (SELECT count(*) FROM runs), (SELECT count(*) FROM sources),
                   (SELECT count(*) FROM raw_items), (SELECT count(*) FROM documents),
                   (SELECT count(*) FROM analysis_results)
            """).fetchone()
        assert tuple(counts) == (1, 1, 1, 1, 1)
        docs = restored.query_documents_window(**WINDOW)
        assert [
            (row["doc_id"], row["url"], row["published_at_utc"]) for row in docs
        ] == [("wal-marker", URL, STAMP)]
        raw = recovered.execute(
            "SELECT run_id, source_id, raw_json FROM raw_items WHERE raw_id = ?",
            (raw_id,),
        ).fetchone()
        assert tuple(raw[:2]) == (run_id, "fixture-feed")
        assert json.loads(raw["raw_json"]) == {"marker": True}
        result = recovered.execute(
            "SELECT run_id, result_json FROM analysis_results WHERE result_id = ?",
            (result_id,),
        ).fetchone()
        assert result["run_id"] == run_id
        assert json.loads(result["result_json"]) == {"documents": 1}
    finally:
        restored.close()
        live.close()
