import json
import os
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path


DECISION_STATUSES = ("Shortlist", "Hold", "Pass")
DEFAULT_DATABASE_PATH = Path(__file__).resolve().with_name("hireproai.sqlite3")


def get_database_path() -> Path:
    return Path(os.environ.get("HIREPROAI_DB_PATH", DEFAULT_DATABASE_PATH))


def _connect(db_path=None):
    path = Path(db_path) if db_path is not None else get_database_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path, timeout=30)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


def initialize_database(db_path=None) -> None:
    with closing(_connect(db_path)) as connection:
        with connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS saved_runs (
                    run_id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    jd_text TEXT NOT NULL,
                    jd_data_json TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS saved_candidates (
                    run_id TEXT NOT NULL,
                    candidate_id TEXT NOT NULL,
                    position INTEGER NOT NULL,
                    source_file TEXT NOT NULL,
                    resume_text TEXT NOT NULL,
                    resume_data_json TEXT NOT NULL,
                    match_result_json TEXT NOT NULL,
                    final_score REAL NOT NULL,
                    decision_status TEXT NOT NULL DEFAULT '',
                    decision_note TEXT NOT NULL DEFAULT '',
                    PRIMARY KEY (run_id, candidate_id),
                    FOREIGN KEY (run_id) REFERENCES saved_runs(run_id)
                        ON DELETE CASCADE
                );
                """
            )


def save_run(run_id, jd_text, jd_data, candidates, db_path=None) -> None:
    created_at = datetime.now(timezone.utc).isoformat()
    candidate_rows = []
    for position, candidate in enumerate(candidates):
        candidate_rows.append((
            run_id,
            candidate["candidate_id"],
            position,
            candidate.get("source_file", ""),
            candidate.get("resume_text", ""),
            json.dumps(candidate["resume_data"], ensure_ascii=False, allow_nan=False),
            json.dumps(candidate["match_result"], ensure_ascii=False, allow_nan=False),
            candidate["final_score"],
            candidate.get("decision_status", ""),
            candidate.get("decision_note", ""),
        ))

    with closing(_connect(db_path)) as connection:
        with connection:
            connection.execute(
                """
                INSERT INTO saved_runs (run_id, created_at, jd_text, jd_data_json)
                VALUES (?, ?, ?, ?)
                """,
                (
                    run_id,
                    created_at,
                    jd_text,
                    json.dumps(jd_data, ensure_ascii=False, allow_nan=False),
                ),
            )
            connection.executemany(
                """
                INSERT INTO saved_candidates (
                    run_id, candidate_id, position, source_file, resume_text,
                    resume_data_json, match_result_json, final_score,
                    decision_status, decision_note
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                candidate_rows,
            )


def list_saved_runs(db_path=None):
    with closing(_connect(db_path)) as connection:
        rows = connection.execute(
            """
            SELECT
                runs.run_id,
                runs.created_at,
                runs.jd_data_json,
                COUNT(candidates.candidate_id) AS candidate_count
            FROM saved_runs AS runs
            LEFT JOIN saved_candidates AS candidates
                ON candidates.run_id = runs.run_id
            GROUP BY runs.run_id
            ORDER BY runs.created_at DESC, runs.run_id DESC
            """
        ).fetchall()

    return [
        {
            "run_id": row["run_id"],
            "created_at": row["created_at"],
            "role": json.loads(row["jd_data_json"]).get("role", ""),
            "candidate_count": row["candidate_count"],
        }
        for row in rows
    ]


def load_saved_run(run_id, db_path=None):
    with closing(_connect(db_path)) as connection:
        run = connection.execute(
            """
            SELECT run_id, created_at, jd_text, jd_data_json
            FROM saved_runs
            WHERE run_id = ?
            """,
            (run_id,),
        ).fetchone()
        if run is None:
            raise KeyError(f"Saved run not found: {run_id}")

        rows = connection.execute(
            """
            SELECT
                candidate_id, source_file, resume_text, resume_data_json,
                match_result_json, final_score, decision_status, decision_note
            FROM saved_candidates
            WHERE run_id = ?
            ORDER BY position
            """,
            (run_id,),
        ).fetchall()

    jd_data = json.loads(run["jd_data_json"])
    candidates = [
        {
            "candidate_id": row["candidate_id"],
            "source_file": row["source_file"],
            "resume_text": row["resume_text"],
            "resume_data": json.loads(row["resume_data_json"]),
            "jd_data": jd_data,
            "match_result": json.loads(row["match_result_json"]),
            "final_score": row["final_score"],
            "decision_status": row["decision_status"],
            "decision_note": row["decision_note"],
        }
        for row in rows
    ]
    return {
        "run_id": run["run_id"],
        "created_at": run["created_at"],
        "jd_text": run["jd_text"],
        "jd_data": jd_data,
        "candidates": candidates,
    }


def load_latest_run(db_path=None):
    runs = list_saved_runs(db_path)
    if not runs:
        return None
    return load_saved_run(runs[0]["run_id"], db_path)


def save_decision(run_id, candidate_id, status, note, db_path=None) -> None:
    if status not in DECISION_STATUSES:
        raise ValueError("Decision status must be Shortlist, Hold, or Pass.")
    if not note.strip():
        raise ValueError("A decision note is required.")

    with closing(_connect(db_path)) as connection:
        with connection:
            cursor = connection.execute(
                """
                UPDATE saved_candidates
                SET decision_status = ?, decision_note = ?
                WHERE run_id = ? AND candidate_id = ?
                """,
                (status, note.strip(), run_id, candidate_id),
            )
            if cursor.rowcount == 0:
                raise KeyError(
                    f"Candidate {candidate_id} was not found in saved run {run_id}."
                )
