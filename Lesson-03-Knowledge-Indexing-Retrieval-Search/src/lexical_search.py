import re
import sqlite3

from contextlib import closing

from .config import (
    DATABASE_DIR,
    LEXICAL_DB_PATH,
)

def connect_search_database():
    """Connect to the derived lexical index."""

    DATABASE_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    connection = sqlite3.connect(
        LEXICAL_DB_PATH
    )

    connection.row_factory = sqlite3.Row

    return connection

def initialize_lexical_index(connection):
    """Create an FTS5 virtual table."""

    connection.execute(
        """
        CREATE VIRTUAL TABLE IF NOT EXISTS
        knowledge_fts USING fts5(
            article_id UNINDEXED,
            title,
            content,
            tags,
            category UNINDEXED,
            tokenize = 'unicode61'
        )
        """
    )

def build_lexical_index(
    articles: list[dict],
) -> int:
    """Rebuild the lexical index from published articles."""

    with closing(
        connect_search_database()
    ) as connection:

        initialize_lexical_index(connection)

        with connection:

            # Remove outdated index entries.
            connection.execute(
                "DELETE FROM knowledge_fts"
            )

            records = [
                (
                    article["id"],
                    article["title"],
                    article["content"],
                    " ".join(article["tags"]),
                    article["category"],
                )
                for article in articles
            ]

            connection.executemany(
                """
                INSERT INTO knowledge_fts (
                    article_id,
                    title,
                    content,
                    tags,
                    category
                )
                VALUES (?, ?, ?, ?, ?)
                """,
                records,
            )

    return len(articles)

def prepare_fts_query(query: str) -> str:
    """Convert user input into a safe token-based query."""

    tokens = re.findall(
        r"[^\W_]+",
        query.casefold(),
        flags=re.UNICODE,
    )

    # Remove repeated query terms.
    tokens = list(dict.fromkeys(tokens))

    # Match any query token.
    return " OR ".join(
        f'"{token}"'
        for token in tokens
    )

def lexical_search(
    query: str,
    top_k: int = 3,
    category: str | None = None,
) -> list[dict]:
    """Retrieve articles using FTS5 BM25 ranking."""

    if top_k <= 0:
        return []

    fts_query = prepare_fts_query(query)

    if not fts_query:
        return []

    sql = """
        SELECT
            article_id,
            title,
            category,

            bm25(
                knowledge_fts,
                0.0,
                3.0,
                1.0,
                2.0,
                0.0
            ) AS bm25_score,

            snippet(
                knowledge_fts,
                2,
                '[',
                ']',
                ' ... ',
                24
            ) AS matched_text

        FROM knowledge_fts

        WHERE knowledge_fts MATCH ?
    """

    parameters = [fts_query]

    if category:

        sql += " AND category = ?"

        parameters.append(category)

    sql += """
        ORDER BY bm25_score ASC, article_id ASC
        LIMIT ?
    """

    parameters.append(top_k)

    with closing(
        connect_search_database()
    ) as connection:

        rows = connection.execute(
            sql,
            parameters,
        ).fetchall()

    return [
        {
            "article_id": row["article_id"],
            "title": row["title"],
            "category": row["category"],
            "bm25_score": float(
                row["bm25_score"]
            ),
            "matched_text": row["matched_text"],
            "retrieval_method": "lexical",
        }
        for row in rows
    ]
