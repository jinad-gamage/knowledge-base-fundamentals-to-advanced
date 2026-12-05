import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from config import DATABASE_PATH


class KnowledgeStore:
    def __init__(self, database_path: Path = DATABASE_PATH):
        database_path = Path(database_path)
        database_path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(database_path)
        self.connection.row_factory = sqlite3.Row
        with self.connection:
            self.connection.execute("""
                CREATE TABLE IF NOT EXISTS documents (
                    document_id TEXT PRIMARY KEY,
                    source_path TEXT NOT NULL UNIQUE,
                    content_hash TEXT NOT NULL,
                    processing_signature TEXT NOT NULL,
                    content TEXT NOT NULL,
                    knowledge_json TEXT NOT NULL,
                    version INTEGER NOT NULL,
                    updated_at TEXT NOT NULL
                )
            """)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.connection.close()

    def is_unchanged(self, document_id, content_hash, processing_signature) -> bool:
        row = self.connection.execute(
            "SELECT content_hash, processing_signature FROM documents WHERE document_id = ?",
            (document_id,),
        ).fetchone()
        return bool(row and row["content_hash"] == content_hash and row["processing_signature"] == processing_signature)

    def save_document(self, document_id, source_path, content_hash, processing_signature, content, knowledge) -> int:
        serialized = json.dumps(knowledge, ensure_ascii=False)
        with self.connection:
            self.connection.execute("""
                INSERT INTO documents VALUES (?, ?, ?, ?, ?, ?, 1, ?)
                ON CONFLICT(document_id) DO UPDATE SET
                    source_path=excluded.source_path, content_hash=excluded.content_hash,
                    processing_signature=excluded.processing_signature, content=excluded.content,
                    knowledge_json=excluded.knowledge_json, version=documents.version + 1,
                    updated_at=excluded.updated_at
            """, (document_id, source_path, content_hash, processing_signature, content,
                  serialized, datetime.now(timezone.utc).isoformat()))
            version = self.connection.execute("SELECT version FROM documents WHERE document_id = ?", (document_id,)).fetchone()[0]
        return version

    def get_documents(self) -> list[dict]:
        documents = []
        for row in self.connection.execute("SELECT * FROM documents ORDER BY source_path"):
            document = dict(row)
            document["knowledge"] = json.loads(document.pop("knowledge_json"))
            documents.append(document)
        return documents
