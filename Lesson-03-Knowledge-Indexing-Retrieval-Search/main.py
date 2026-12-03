import argparse
import json

from datetime import datetime, timezone

from src.config import (
    TOP_K,
    OUTPUT_DIR,
    OUTPUT_PATH,
)

from src.repository import (
    get_published_articles,
    get_categories,
)

from src.lexical_search import (
    build_lexical_index,
)

from src.semantic_search import (
    synchronize_vector_index,
)

from src.hybrid_search import (
    search_knowledge,
)

from src.evaluation import (
    compare_retrieval_methods,
)

def synchronize_indexes():
    """Build and synchronize all search indexes."""

    print(
        "\nLoading published knowledge..."
    )

    articles = get_published_articles()

    print(
        f"Published articles: {len(articles)}"
    )

    lexical_count = build_lexical_index(
        articles
    )

    print(
        f"Lexical index: "
        f"{lexical_count} articles"
    )

    print(
        "\nSynchronizing vector index..."
    )

    statistics = synchronize_vector_index(
        articles
    )

    for key, value in statistics.items():

        print(
            f"{key}: {value}"
        )

    print(
        "\nSearch indexes are ready."
    )

def display_results(
    results: list[dict],
):

    if not results:

        print(
            "\nNo matching knowledge found."
        )

        return

    for rank, result in enumerate(
        results,
        start=1,
    ):

        print("\n" + "=" * 65)

        print(
            f"Rank {rank}: "
            f"{result['title']}"
        )

        print(
            f"Article ID: "
            f"{result['article_id']}"
        )

        print(
            f"Category: "
            f"{result['category']}"
        )

        print(
            f"Method: "
            f"{result['retrieval_method']}"
        )

        if "bm25_score" in result:

            print(
                f"BM25 score: "
                f"{result['bm25_score']:.6f}"
            )

        if "cosine_similarity" in result:

            print(
                f"Cosine similarity: "
                f"{result['cosine_similarity']:.4f}"
            )

        if "rrf_score" in result:

            print(
                f"RRF score: "
                f"{result['rrf_score']:.6f}"
            )

            for method, details in result[
                "retrieval_details"
            ].items():

                print(
                    f"{method.capitalize()} "
                    f"rank: {details['rank']}"
                )

        print(
            f"Source: {result['source']}"
        )

        print(
            f"Version: {result['version']}"
        )

        print("\nKnowledge Content:")

        print(
            result["content"]
        )

        print("=" * 65)

def export_results(
    query: str,
    method: str,
    category: str | None,
    results: list[dict],
):

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    payload = {
        "query": query,
        "method": method,
        "category_filter": category,
        "generated_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "result_count": len(results),
        "results": results,
    }

    with OUTPUT_PATH.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            payload,
            file,
            indent=4,
            ensure_ascii=False,
        )

    print(
        f"\nResults exported to: "
        f"{OUTPUT_PATH}"
    )

def perform_search(method: str):

    query = input(
        "\nEnter search query: "
    ).strip()

    if not query:

        print(
            "Search query cannot be empty."
        )

        return

    print("\nAvailable categories:")

    for category in get_categories():

        print(f"- {category}")

    category = input(
        "\nCategory filter "
        "(press Enter for all): "
    ).strip() or None

    results = search_knowledge(
        query=query,
        method=method,
        top_k=TOP_K,
        category=category,
    )

    display_results(results)

    export_results(
        query,
        method,
        category,
        results,
    )

def run_evaluation():

    results = compare_retrieval_methods(
        k=TOP_K
    )

    print(
        "\n--- Retrieval Evaluation ---"
    )

    for result in results:

        print(
            f"\nMethod: "
            f"{result['method'].upper()}"
        )

        print(
            f"Precision@{TOP_K}: "
            f"{result['precision_at_k']:.4f}"
        )

        print(
            f"Recall@{TOP_K}: "
            f"{result['recall_at_k']:.4f}"
        )

        print(
            f"MRR@{TOP_K}: "
            f"{result['mrr_at_k']:.4f}"
        )

        for item in result[
            "query_results"
        ]:

            print(
                f"\nQuery: {item['query']}"
            )

            print(
                f"Expected: {item['expected']}"
            )

            print(
                f"Retrieved: {item['retrieved']}"
            )

def run_menu():

    while True:

        print(
            "\n--- Knowledge Search Menu ---"
        )

        print("1. Lexical Search")
        print("2. Semantic Search")
        print("3. Hybrid Search")
        print("4. Synchronize Search Indexes")
        print("5. Evaluate Retrieval Methods")
        print("6. Exit")

        choice = input(
            "\nSelect an option: "
        ).strip()

        try:

            if choice == "1":

                perform_search("lexical")

            elif choice == "2":

                perform_search("semantic")

            elif choice == "3":

                perform_search("hybrid")

            elif choice == "4":

                synchronize_indexes()

            elif choice == "5":

                run_evaluation()

            elif choice == "6":

                print(
                    "Exiting Knowledge Base."
                )

                break

            else:

                print("Invalid option.")

        except Exception as error:

            print(
                f"\nOperation failed: {error}"
            )

def main():

    parser = argparse.ArgumentParser(description="Search the Lesson 02 Knowledge Base.")
    parser.add_argument("--sync-only", action="store_true", help="Synchronize indexes and exit")
    parser.add_argument("--query", help="Search and export results without the menu")
    parser.add_argument("--method", choices=["lexical", "semantic", "hybrid"], default="hybrid")
    parser.add_argument("--category", help="Optional category filter")
    parser.add_argument("--top-k", type=int, default=TOP_K)
    parser.add_argument("--evaluate", action="store_true", help="Compare retrieval methods and exit")
    args = parser.parse_args()
    if args.top_k <= 0:
        parser.error("--top-k must be positive")

    print(
        "Initializing Intelligent "
        "Knowledge Retrieval System..."
    )

    try:

        synchronize_indexes()

    except Exception as error:

        print(
            f"\nInitialization failed: {error}"
        )

        return 1

    if args.sync_only:
        return 0
    if args.evaluate:
        results = compare_retrieval_methods(k=args.top_k)
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        (OUTPUT_DIR / "evaluation_results.json").write_text(
            json.dumps(results, indent=4, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        for result in results:
            print(f"{result['method']}: Precision={result['precision_at_k']:.4f}, "
                  f"Recall={result['recall_at_k']:.4f}, MRR={result['mrr_at_k']:.4f}")
        return 0
    if args.query is not None:
        results = search_knowledge(args.query, args.method, args.top_k, args.category)
        display_results(results)
        export_results(args.query, args.method, args.category, results)
        return 0
    try:
        run_menu()
    except (EOFError, KeyboardInterrupt):
        print("\nExiting Knowledge Base.")
    return 0

if __name__ == "__main__":

    raise SystemExit(main())
