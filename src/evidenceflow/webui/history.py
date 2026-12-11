"""持久化历史栏的逐轮问答，模型上下文压缩不修改这些记录。"""

import json
import sqlite3
from collections.abc import Callable, Iterator
from contextlib import closing, contextmanager
from pathlib import Path
from threading import Lock
from time import time_ns
from typing import Any

LegacyTurn = tuple[str, str, str, str | None, str, int]


class ConversationHistory:
    """在原会话 SQLite 文件中存储用于界面回放的独立记录。"""

    def __init__(self, path: Path, recover: Callable[[], list[LegacyTurn]]) -> None:
        self.path = path
        self._recover = recover
        self._lock = Lock()
        self._ready = False

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        with closing(sqlite3.connect(self.path)) as conn, conn:
            conn.row_factory = sqlite3.Row
            yield conn

    @staticmethod
    def _has_history(conn: sqlite3.Connection) -> bool:
        return conn.execute("SELECT 1 FROM sqlite_master WHERE name = 'webui_turns'").fetchone() is not None

    def prepare(self) -> None:
        """首次升级原库时补录可读的旧问答，事务提交后才标记升级完成。"""
        with self._lock:
            if self._ready:
                return
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self._connect() as conn:
                if not self._has_history(conn):
                    legacy = self._recover()
                    conn.execute("BEGIN IMMEDIATE")
                    if not self._has_history(conn):
                        conn.execute("""CREATE TABLE webui_turns (
                            thread_id TEXT NOT NULL, turn_id TEXT NOT NULL, query TEXT NOT NULL,
                            document_id TEXT, result TEXT NOT NULL, updated_ms INTEGER NOT NULL,
                            PRIMARY KEY (thread_id, turn_id)
                        )""")
                        conn.execute("CREATE TABLE webui_titles (thread_id TEXT PRIMARY KEY, title TEXT NOT NULL)")
                        conn.executemany("INSERT INTO webui_turns VALUES (?, ?, ?, ?, ?, ?)", legacy)
            self._ready = True

    def save(self, thread_id: str, turn_id: str, query: str, document_id: str | None,
             result: dict[str, Any]) -> None:
        """相同回合 ID 重试时更新原位置，避免重复出现在历史栏。"""
        self.prepare()
        with self._connect() as conn:
            conn.execute("""INSERT INTO webui_turns VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT (thread_id, turn_id) DO UPDATE SET query = excluded.query,
                    document_id = excluded.document_id, result = excluded.result, updated_ms = excluded.updated_ms
            """, (thread_id, turn_id, query, document_id, json.dumps(result, ensure_ascii=False), time_ns() // 1_000_000))

    def list_threads(self) -> list[dict[str, Any]]:
        """列表只读标题和问题用于显示及搜索，选中会话后才下载答文和引文。"""
        self.prepare()
        threads: dict[str, dict[str, Any]] = {}
        with self._connect() as conn:
            rows = conn.execute("""SELECT t.thread_id, t.query, t.updated_ms, n.title
                FROM webui_turns t LEFT JOIN webui_titles n USING (thread_id) ORDER BY t.rowid
            """)
            for row in rows:
                thread_id = row["thread_id"]
                item = threads.setdefault(thread_id, {
                    "id": thread_id, "title": row["title"] or "", "updated": row["updated_ms"], "queries": [],
                })
                item["queries"].append(row["query"])
                item["updated"] = max(item["updated"], row["updated_ms"])
        return sorted(threads.values(), key=lambda item: item["updated"], reverse=True)

    def turns(self, thread_id: str) -> list[dict[str, Any]]:
        """按原会话顺序返回与 SSE 结果一致的回放数据。"""
        self.prepare()
        with self._connect() as conn:
            return [{"id": row["turn_id"], "query": row["query"], "documentId": row["document_id"],
                     "result": json.loads(row["result"])} for row in conn.execute(
                "SELECT turn_id, query, document_id, result FROM webui_turns WHERE thread_id = ? ORDER BY rowid",
                (thread_id,),
            )]

    def pending_clarification(self, thread_id: str, asked_turn_id: str, reply_turn_id: str) -> tuple[str, dict] | None:
        """仅允许回答该会话的最新澄清；重试本轮时忽略当前回复的旧记录。"""
        self.prepare()
        with self._connect() as conn:
            row = conn.execute("""SELECT turn_id, query, result FROM webui_turns
                WHERE thread_id = ? AND turn_id != ? ORDER BY rowid DESC LIMIT 1""",
                               (thread_id, reply_turn_id)).fetchone()
        if row is not None and row["turn_id"] == asked_turn_id:
            result = json.loads(row["result"])
            if result.get("clarification_required"):
                return row["query"], result
        return None

    def rename(self, thread_id: str, title: str) -> None:
        """保存会话标题供各端口共用。"""
        self.prepare()
        with self._connect() as conn:
            conn.execute("""INSERT INTO webui_titles VALUES (?, ?)
                ON CONFLICT (thread_id) DO UPDATE SET title = excluded.title""", (thread_id, title))

    def delete(self, thread_id: str) -> None:
        """原子删除回放、标题及 LangGraph 追问检查点，避免出现还可续问的半删除状态。"""
        self.prepare()
        with self._connect() as conn:
            # 这两张表由同一文件里的 LangGraph SqliteSaver 管理。
            conn.execute("PRAGMA secure_delete = ON")
            conn.execute("DELETE FROM writes WHERE thread_id = ?", (thread_id,))
            conn.execute("DELETE FROM checkpoints WHERE thread_id = ?", (thread_id,))
            conn.execute("DELETE FROM webui_turns WHERE thread_id = ?", (thread_id,))
            conn.execute("DELETE FROM webui_titles WHERE thread_id = ?", (thread_id,))
