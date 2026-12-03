import sqlite3

from contextlib import closing

from .config import KNOWLEDGE_DB_PATH

def connect_knowledge_database():
    """Connect to the Lesson 02 database in read-only mode."""

    if not KNOWLEDGE_DB_PATH.exists():

        raise FileNotFoundError(
            "Lesson 02 Knowledge Base database not found.\n"
            "Run Lesson 02 before starting Lesson 03."
        )

    database_uri = (
        KNOWLEDGE_DB_PATH.resolve().as_uri()
        + "?mode=ro"
    )

    connection = sqlite3.connect(
        database_uri,
        uri=True,
    )

    connection.row_factory = sqlite3.Row

    return connection

def get_published_articles() -> list[dict]:
    """Retrieve authoritative published knowledge."""

    with closing(
        connect_knowledge_database()
    ) as connection:

        rows = connection.execute(
            """
            SELECT
                id,
                title,
                category,
                content,
                source,
                owner,
                version,
                status,
                last_updated,
                content_hash,
                metadata_hash
            FROM articles
            WHERE status = 'published'
            ORDER BY id
            """
        ).fetchall()

        articles = []

        for row in rows:

            article = dict(row)

            tag_rows = connection.execute(
                """
                SELECT tag
                FROM article_tags
                WHERE article_id = ?
                ORDER BY tag
                """,
                (article["id"],),
            ).fetchall()

            article["tags"] = [
                tag["tag"]
                for tag in tag_rows
            ]

            articles.append(article)

    return articles

def get_article_map() -> dict:
    """Create an article lookup using article IDs."""

    return {
        article["id"]: article
        for article in get_published_articles()
    }

def get_categories() -> list[str]:
    """Retrieve available published categories."""

    articles = get_published_articles()

    return sorted({
        article["category"]
        for article in articles
    })

def normalize_category(
    category: str | None,
) -> str | None:
    """Resolve a category using case-insensitive matching."""

    if not category:
        return None

    category = category.strip()

    if category.casefold() == "hr":
        category = "Human Resources"

    for existing in get_categories():

        if existing.casefold() == category.casefold():

            return existing

    raise ValueError(
        f"Unknown category: {category}"
    )
