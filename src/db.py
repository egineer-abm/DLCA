import sqlite3
from contextlib import contextmanager
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Iterator, Optional


class TaskDatabase:
    def __init__(self, db_path: str = "tasks.db") -> None:
        self.db_path = Path(db_path)
        self._init_db()

    @contextmanager
    def _get_connection(self) -> Iterator[sqlite3.Connection]:
        # SQLite serializes writes; let competing local writers wait for the lock.
        conn = sqlite3.connect(self.db_path, timeout=30.0)
        # Return rows that act like dictionaries (access by column name).
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._get_connection() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS tasks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    title TEXT NOT NULL,
                    due_date TEXT,
                    status TEXT NOT NULL DEFAULT 'pending',
                    created_at TEXT NOT NULL
                )
                """
            )

    def insert_task(self, title: str, due_date: Optional[str] = None) -> dict:
        created_at = datetime.now(timezone.utc).isoformat()
        with self._get_connection() as conn:
            # Bind values separately so user text is never interpreted as SQL.
            cursor = conn.execute(
                """
                INSERT INTO tasks (title, due_date, status, created_at)
                VALUES (?, ?, 'pending', ?)
                """,
                (title, due_date, created_at),
            )
            task_id = cursor.lastrowid
            row = conn.execute(
                "SELECT id, title, due_date, status, created_at FROM tasks WHERE id = ?",
                (task_id,),
            ).fetchone()
            return dict(row)

    def fetch_tasks(
        self,
        status: str = "pending",
        overdue_only: bool = False,
    ) -> list[dict]:
        conditions: list[str] = []
        params: list[str] = []

        if overdue_only:
            today_iso = date.today().isoformat()
            conditions.append("status = 'pending'")
            conditions.append("due_date IS NOT NULL")
            conditions.append("due_date < ?")
            params.append(today_iso)
        elif status != "all":
            conditions.append("status = ?")
            params.append(status)

        query = "SELECT id, title, due_date, status, created_at FROM tasks"
        if conditions:
            query += " WHERE " + " AND ".join(conditions)
        query += " ORDER BY id ASC"

        with self._get_connection() as conn:
            rows = conn.execute(query, params).fetchall()
            return [dict(row) for row in rows]


if __name__ == "__main__":
    # Quick local check with a temporary database file.
    test_db_file = Path("chunk2_check.db")
    try:
        db = TaskDatabase(str(test_db_file))
        t1 = db.insert_task("Grocery shopping")
        t2 = db.insert_task("Pay electricity bill", due_date="2020-01-01")

        print("Inserted 1:", t1)
        print("Inserted 2:", t2)
        print("All pending:", db.fetch_tasks(status="pending"))
        print("Overdue only:", db.fetch_tasks(overdue_only=True))
    finally:
        test_db_file.unlink(missing_ok=True)


# Mini-exercises:
# 1. Add a status update query and test that completed tasks are not overdue.
# 2. Plan a schema migration before adding a new persisted column.
