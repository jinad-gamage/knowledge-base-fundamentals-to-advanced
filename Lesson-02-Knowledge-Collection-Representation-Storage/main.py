"""Lesson 2: extract, normalize, persist, and retrieve organizational knowledge.

Run `python main.py` for the menu or `python main.py --ingest-only` to
ingest sources and export published articles without interactive input.
"""

import argparse
import hashlib
import json
import re
import sqlite3
from contextlib import closing
from datetime import date, datetime, timezone
from pathlib import Path

import pymupdf


BASE_DIR = Path(__file__).resolve().parent
REPO_DIR = BASE_DIR.parent
DATA_DIR = BASE_DIR / "data"
LEGACY_DATA_DIR = REPO_DIR / "Lesson-01-Introduction-to-Knowledge-Bases" / "data"
DATABASE_FILE = BASE_DIR / "database" / "knowledge_base.db"
OUTPUT_FILE = BASE_DIR / "output" / "knowledge_base.json"
TEXT_FIELDS = (
    "id", "title", "category", "content", "source", "owner",
    "version", "status", "last_updated",
)
METADATA_FIELDS = (
    "title", "category", "source", "owner", "version", "status",
    "last_updated", "tags", "file_path", "source_type",
)
STORED_FIELDS = TEXT_FIELDS + (
    "file_path", "source_type", "content_hash", "metadata_hash",
)


def clean_text(value: str) -> str:
    """Normalize horizontal whitespace while retaining paragraph boundaries."""
    lines = [" ".join(line.split()) for line in value.splitlines()]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def normalize_category(value: str) -> str:
    value = " ".join(value.split())
    aliases = {
        "hr": "Human Resources", "human resources": "Human Resources",
        "engineering": "Engineering", "devops": "DevOps",
        "dev ops": "DevOps", "security": "Security",
    }
    return aliases.get(value.casefold(), value.title())


def calculate_hash(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def process_article(article: dict) -> dict:
    """Validate source data and produce a fresh, normalized article."""
    if not isinstance(article, dict):
        raise ValueError("Article must be a JSON object.")
    missing = set(TEXT_FIELDS + ("tags",)) - article.keys()
    if missing:
        raise ValueError(f"Missing fields: {sorted(missing)}")
    for field in TEXT_FIELDS:
        if not isinstance(article[field], str) or not article[field].strip():
            raise ValueError(f"Invalid or empty field: {field}")
    if not isinstance(article["tags"], list) or not all(
        isinstance(tag, str) and tag.strip() for tag in article["tags"]
    ):
        raise ValueError("Tags must be a list of non-empty strings.")

    result = {field: article[field].strip() for field in TEXT_FIELDS}
    result["id"] = result["id"].upper()
    result["status"] = result["status"].lower()
    result["category"] = normalize_category(result["category"])
    result["content"] = clean_text(result["content"])
    result["tags"] = sorted({" ".join(tag.split()).casefold() for tag in article["tags"]})
    if not result["content"]:
        raise ValueError("Content is empty after normalization.")
    if result["status"] not in {"draft", "published", "archived"}:
        raise ValueError(f"Invalid status: {result['status']}")
    try:
        parsed_date = date.fromisoformat(result["last_updated"])
        if parsed_date.isoformat() != result["last_updated"]:
            raise ValueError
    except ValueError as error:
        raise ValueError("last_updated must be a valid YYYY-MM-DD date.") from error

    for field in ("file_path", "source_type"):
        value = article.get(field, "unknown")
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"Invalid or empty field: {field}")
        result[field] = value.strip()
    result["content_hash"] = calculate_hash(result["content"])
    metadata = {field: result[field] for field in METADATA_FIELDS}
    result["metadata_hash"] = calculate_hash(
        json.dumps(metadata, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    )
    return result


def extract_pdf(file_path: Path) -> str:
    pages = []
    with pymupdf.open(str(file_path)) as document:
        for page in document:
            text = page.get_text("text", sort=True).strip()
            if text:
                pages.append(text)
    if not pages:
        raise ValueError("No extractable PDF text found. Scanned PDFs require OCR.")
    return "\n\n".join(pages)


def extract_text(file_path: Path) -> str:
    return file_path.read_text(encoding="utf-8")


def load_article(file_path: Path) -> dict:
    source_type = file_path.suffix.lower().lstrip(".")
    metadata_path = file_path if source_type == "json" else Path(str(file_path) + ".meta.json")
    with metadata_path.open(encoding="utf-8") as file:
        article = json.load(file)
    if not isinstance(article, dict):
        raise ValueError("Article metadata must be a JSON object.")
    if source_type == "pdf":
        article["content"] = extract_pdf(file_path)
    elif source_type == "txt":
        article["content"] = extract_text(file_path)
    elif source_type != "json":
        raise ValueError(f"Unsupported source type: {source_type}")
    try:
        article["file_path"] = file_path.resolve().relative_to(REPO_DIR).as_posix()
    except ValueError:
        article["file_path"] = file_path.resolve().as_posix()
    article["source_type"] = source_type
    return process_article(article)


def load_knowledge_articles(source_dirs=None) -> list[dict]:
    """Discover both lessons' sources; report invalid files and duplicate IDs."""
    if source_dirs is None:
        source_dirs = (LEGACY_DATA_DIR, DATA_DIR)
    articles = []
    seen_ids = set()
    for directory in source_dirs:
        if not directory.is_dir():
            print(f"[SKIPPED] Missing source directory: {directory}")
            continue
        for file_path in sorted(directory.rglob("*")):
            if (not file_path.is_file() or file_path.suffix.lower() not in {".json", ".pdf", ".txt"}
                    or file_path.name.lower().endswith(".meta.json")):
                continue
            try:
                article = load_article(file_path)
                if article["id"] in seen_ids:
                    raise ValueError(f"Duplicate article ID: {article['id']}")
                seen_ids.add(article["id"])
                articles.append(article)
            except (OSError, ValueError, RuntimeError) as error:
                print(f"[SKIPPED] {file_path}: {error}")
    return articles


def initialize_database(database_file: Path = DATABASE_FILE) -> sqlite3.Connection:
    database_file.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(database_file)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    connection.executescript("""
        CREATE TABLE IF NOT EXISTS articles (
            id TEXT PRIMARY KEY,
            title TEXT NOT NULL,
            category TEXT NOT NULL,
            content TEXT NOT NULL,
            source TEXT NOT NULL,
            owner TEXT NOT NULL,
            version TEXT NOT NULL,
            status TEXT NOT NULL CHECK (status IN ('draft', 'published', 'archived')),
            last_updated TEXT NOT NULL,
            file_path TEXT NOT NULL,
            source_type TEXT NOT NULL,
            content_hash TEXT NOT NULL,
            metadata_hash TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS article_tags (
            article_id TEXT NOT NULL,
            tag TEXT NOT NULL,
            PRIMARY KEY (article_id, tag),
            FOREIGN KEY (article_id) REFERENCES articles(id) ON DELETE CASCADE
        );
        CREATE INDEX IF NOT EXISTS idx_articles_status_category
            ON articles(status, category);
    """)
    return connection


def save_article(connection: sqlite3.Connection, article: dict) -> str:
    """Persist the article and its tags atomically, skipping identical records."""
    article = process_article(article)
    with connection:
        existing = connection.execute(
            "SELECT content_hash, metadata_hash FROM articles WHERE id = ?",
            (article["id"],),
        ).fetchone()
        if existing and all(existing[field] == article[field] for field in ("content_hash", "metadata_hash")):
            return "UNCHANGED"
        # Only constant column names enter SQL; all article values are parameters.
        columns = ", ".join(STORED_FIELDS)
        placeholders = ", ".join("?" for _ in STORED_FIELDS)
        updates = ", ".join(f"{field} = excluded.{field}" for field in STORED_FIELDS if field != "id")
        connection.execute(
            f"INSERT INTO articles ({columns}) VALUES ({placeholders}) "
            f"ON CONFLICT(id) DO UPDATE SET {updates}",
            tuple(article[field] for field in STORED_FIELDS),
        )
        connection.execute("DELETE FROM article_tags WHERE article_id = ?", (article["id"],))
        connection.executemany(
            "INSERT INTO article_tags (article_id, tag) VALUES (?, ?)",
            [(article["id"], tag) for tag in article["tags"]],
        )
    return "UPDATED" if existing else "INSERTED"


def article_from_row(connection: sqlite3.Connection, row: sqlite3.Row) -> dict:
    article = dict(row)
    article["tags"] = [item["tag"] for item in connection.execute(
        "SELECT tag FROM article_tags WHERE article_id = ? ORDER BY tag", (article["id"],)
    )]
    return article


def get_published_articles(connection: sqlite3.Connection, category: str | None = None) -> list[dict]:
    query = "SELECT * FROM articles WHERE status = 'published'"
    parameters = ()
    if category is not None:
        query += " AND category = ?"
        parameters = (normalize_category(category),)
    rows = connection.execute(query + " ORDER BY id", parameters).fetchall()
    return [article_from_row(connection, row) for row in rows]


def get_article_by_id(connection: sqlite3.Connection, article_id: str) -> dict | None:
    row = connection.execute(
        "SELECT * FROM articles WHERE id = ? AND status = 'published'",
        (article_id.strip().upper(),),
    ).fetchone()
    return article_from_row(connection, row) if row else None


def export_knowledge_base(connection: sqlite3.Connection, output_file: Path = OUTPUT_FILE) -> dict:
    articles = get_published_articles(connection)
    categories = {}
    for article in articles:
        categories.setdefault(article["category"], []).append(article["id"])
    knowledge_base = {
        "name": "Company Knowledge Base",
        "description": "Centralized organizational knowledge",
        "schema_version": "2.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "statistics": {
            "total_articles": connection.execute("SELECT COUNT(*) FROM articles").fetchone()[0],
            "published_articles": len(articles),
            "total_categories": len(categories),
        },
        "categories": categories,
        "articles": articles,
    }
    output_file.parent.mkdir(parents=True, exist_ok=True)
    output_file.write_text(json.dumps(knowledge_base, indent=4, ensure_ascii=False) + "\n", encoding="utf-8")
    return knowledge_base


def browse_knowledge(connection: sqlite3.Connection) -> None:
    while True:
        print("\n1. View Categories\n2. View All Articles\n3. Browse by Category\n4. View Article by ID\n5. Exit")
        try:
            choice = input("Select an option: ").strip()
            if choice == "5":
                return
            if choice == "1":
                for row in connection.execute(
                    "SELECT category, COUNT(*) AS count FROM articles "
                    "WHERE status = 'published' GROUP BY category ORDER BY category"
                ):
                    print(f"{row['category']}: {row['count']} article(s)")
            elif choice in {"2", "3"}:
                category = input("Enter category: ").strip() if choice == "3" else None
                articles = get_published_articles(connection, category)
                for article in articles:
                    print(f"{article['id']} | {article['title']} | {article['category']}")
                if not articles:
                    print("No matching articles found.")
            elif choice == "4":
                article = get_article_by_id(connection, input("Enter article ID: "))
                print(json.dumps(article, indent=4, ensure_ascii=False) if article else "Article not found.")
            else:
                print("Invalid option. Try again.")
        except (EOFError, KeyboardInterrupt):
            print("\nExiting Knowledge Base.")
            return


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ingest-only", action="store_true", help="Ingest and export without the menu")
    args = parser.parse_args()
    with closing(initialize_database()) as connection:
        for article in load_knowledge_articles():
            result = save_article(connection, article)
            print(f"[{result}] {article['id']}: {article['title']}")
        knowledge_base = export_knowledge_base(connection)
        print(f"\nStatistics: {knowledge_base['statistics']}")
        print(f"Database: {DATABASE_FILE}\nExport: {OUTPUT_FILE}")
        if not args.ingest_only:
            browse_knowledge(connection)


if __name__ == "__main__":
    main()
