
import json
from pathlib import Path
from datetime import date, datetime, timezone


# --------------------------------------------------
# Configuration
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "output"

OUTPUT_FILE = OUTPUT_DIR / "knowledge_base.json"

REQUIRED_FIELDS = {
    "id",
    "title",
    "category",
    "content",
    "tags",
    "source",
    "owner",
    "version",
    "status",
    "last_updated",
}

VALID_STATUSES = {
    "draft",
    "published",
    "archived",
}


# --------------------------------------------------
# Knowledge Validation
# --------------------------------------------------

def validate_article(article: dict) -> None:
    """Validate the structure of a knowledge article."""

    if not isinstance(article, dict):
        raise ValueError(
            "Article must be a JSON object."
        )

    # Check required fields.
    missing_fields = REQUIRED_FIELDS - article.keys()

    if missing_fields:
        raise ValueError(
            f"Missing fields: {sorted(missing_fields)}"
        )

    # Validate required text fields.
    for field in REQUIRED_FIELDS - {"tags"}:

        value = article[field]

        if not isinstance(value, str) or not value.strip():
            raise ValueError(
                f"Invalid or empty field: {field}"
            )

    # Validate tags.
    if not isinstance(article["tags"], list):
        raise ValueError(
            "Tags must be a list."
        )

    if not all(
        isinstance(tag, str) and tag.strip()
        for tag in article["tags"]
    ):
        raise ValueError(
            "Every tag must be a non-empty string."
        )

    # Validate publication status.
    if article["status"] not in VALID_STATUSES:
        raise ValueError(
            f"Invalid status: {article['status']}"
        )

    # Validate the last updated date.
    try:
        date.fromisoformat(
            article["last_updated"]
        )
    except ValueError:
        raise ValueError(
            "last_updated must be a valid ISO date."
        )


# --------------------------------------------------
# Knowledge Loading
# --------------------------------------------------

def load_knowledge_articles() -> list[dict]:
    """Load and validate all JSON knowledge articles."""

    if not DATA_DIR.exists():
        raise FileNotFoundError(
            f"Knowledge directory not found: {DATA_DIR}"
        )

    articles = []
    article_ids = set()

    # Discover JSON files recursively.
    json_files = sorted(
        DATA_DIR.rglob("*.json")
    )

    for file_path in json_files:

        try:
            with file_path.open(
                "r",
                encoding="utf-8",
            ) as file:

                article = json.load(file)

            # Validate article structure.
            validate_article(article)

            article_id = article["id"]

            # Prevent duplicate article IDs.
            if article_id in article_ids:
                raise ValueError(
                    f"Duplicate article ID: {article_id}"
                )

            # Preserve original file location.
            article["file_path"] = (
                file_path.relative_to(BASE_DIR).as_posix()
            )

            articles.append(article)
            article_ids.add(article_id)

            print(
                f"[LOADED] {article_id}: "
                f"{article['title']}"
            )

        except (
            OSError,
            ValueError,
            json.JSONDecodeError,
        ) as error:

            print(
                f"[SKIPPED] {file_path.name}: {error}"
            )

    return articles


# --------------------------------------------------
# Knowledge Organization
# --------------------------------------------------

def organize_by_category(
    articles: list[dict],
) -> dict[str, list[dict]]:
    """Group published knowledge by category."""

    categories = {}

    for article in articles:

        # Only expose published knowledge.
        if article["status"] != "published":
            continue

        category = article["category"]

        if category not in categories:
            categories[category] = []

        categories[category].append(article)

    return categories


def build_knowledge_base(
    articles: list[dict],
) -> dict:
    """Create a consolidated Knowledge Base."""

    categories = organize_by_category(articles)

    published_articles = [
        article
        for article in articles
        if article["status"] == "published"
    ]

    return {
        "name": "Company Knowledge Base",
        "description": (
            "Centralized organizational knowledge"
        ),
        "schema_version": "1.0",
        "generated_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "statistics": {
            "total_articles": len(articles),
            "published_articles": len(
                published_articles
            ),
            "total_categories": len(categories),
        },
        "categories": {
            category: [
                article["id"]
                for article in category_articles
            ]
            for category, category_articles
            in categories.items()
        },
        "articles": published_articles,
    }


# --------------------------------------------------
# Knowledge Storage
# --------------------------------------------------

def save_knowledge_base(
    knowledge_base: dict,
) -> None:
    """Export the consolidated Knowledge Base."""

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    with OUTPUT_FILE.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            knowledge_base,
            file,
            indent=4,
            ensure_ascii=False,
        )

    print(
        f"\nKnowledge Base saved to: {OUTPUT_FILE}"
    )


# --------------------------------------------------
# Knowledge Access
# --------------------------------------------------

def display_categories(
    knowledge_base: dict,
) -> None:
    """Display available knowledge categories."""

    print("\n--- Knowledge Categories ---")

    for category, article_ids in (
        knowledge_base["categories"].items()
    ):

        print(
            f"- {category}: "
            f"{len(article_ids)} article(s)"
        )


def display_articles(
    knowledge_base: dict,
    category: str | None = None,
) -> None:
    """List published articles."""

    print("\n--- Knowledge Articles ---")

    found = False

    for article in knowledge_base["articles"]:

        if category and (
            article["category"].casefold()
            != category.casefold()
        ):
            continue

        print(
            f"{article['id']} | "
            f"{article['title']} | "
            f"{article['category']}"
        )

        found = True

    if not found:
        print("No matching articles found.")


def get_article_by_id(
    knowledge_base: dict,
    article_id: str,
) -> dict | None:
    """Retrieve a published article by its ID."""

    for article in knowledge_base["articles"]:

        if (
            article["id"].casefold()
            == article_id.casefold()
        ):
            return article

    return None


def display_article(article: dict) -> None:
    """Display knowledge content and metadata."""

    print("\n" + "=" * 50)

    print(f"ID: {article['id']}")
    print(f"Title: {article['title']}")
    print(f"Category: {article['category']}")

    print("\nContent:")
    print(article["content"])

    print("\nMetadata:")
    print(f"Tags: {', '.join(article['tags'])}")
    print(f"Source: {article['source']}")
    print(f"Owner: {article['owner']}")
    print(f"Version: {article['version']}")
    print(f"Status: {article['status']}")
    print(f"Last Updated: {article['last_updated']}")

    print("=" * 50)


# --------------------------------------------------
# Main Application
# --------------------------------------------------

def main() -> None:

    print("Initializing Company Knowledge Base...\n")

    # Load and validate knowledge sources.
    articles = load_knowledge_articles()

    if not articles:
        print("No valid knowledge articles found.")
        return

    # Build the consolidated Knowledge Base.
    knowledge_base = build_knowledge_base(
        articles
    )

    # Persist the Knowledge Base.
    save_knowledge_base(knowledge_base)

    statistics = knowledge_base["statistics"]

    print("\n--- Knowledge Base Statistics ---")

    print(
        f"Total Articles: "
        f"{statistics['total_articles']}"
    )

    print(
        f"Published Articles: "
        f"{statistics['published_articles']}"
    )

    print(
        f"Total Categories: "
        f"{statistics['total_categories']}"
    )

    # Interactive Knowledge Base menu.
    while True:

        print("\n--- Knowledge Base Menu ---")

        print("1. View Categories")
        print("2. View All Articles")
        print("3. Browse Articles by Category")
        print("4. View Article by ID")
        print("5. Exit")

        choice = input(
            "\nSelect an option: "
        ).strip()

        if choice == "1":

            display_categories(
                knowledge_base
            )

        elif choice == "2":

            display_articles(
                knowledge_base
            )

        elif choice == "3":

            category = input(
                "Enter category name: "
            ).strip()

            if not category:
                print("Please enter a category.")
                continue

            display_articles(
                knowledge_base,
                category,
            )

        elif choice == "4":

            article_id = input(
                "Enter article ID: "
            ).strip()

            article = get_article_by_id(
                knowledge_base,
                article_id,
            )

            if article:
                display_article(article)
            else:
                print("Article not found.")

        elif choice == "5":

            print("Exiting Knowledge Base.")
            break

        else:

            print("Invalid option. Try again.")


if __name__ == "__main__":
    main()
