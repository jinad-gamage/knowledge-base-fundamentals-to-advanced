from .config import (
    TOP_K,
    CANDIDATE_K,
    RRF_K,
)

from .repository import (
    get_article_map,
    normalize_category,
)

from .lexical_search import lexical_search

from .semantic_search import semantic_search

def reciprocal_rank_fusion(
    ranked_lists: list[list[dict]],
    k: int = RRF_K,
) -> list[dict]:
    """Combine ranked retrieval lists using RRF."""

    if k <= 0:

        raise ValueError(
            "RRF constant must be positive."
        )

    combined = {}

    for ranked_results in ranked_lists:

        seen_ids = set()

        for rank, result in enumerate(
            ranked_results,
            start=1,
        ):

            article_id = result["article_id"]

            if article_id in seen_ids:
                continue

            seen_ids.add(article_id)

            if article_id not in combined:

                combined[article_id] = {
                    "article_id": article_id,
                    "title": result["title"],
                    "category": result["category"],
                    "rrf_score": 0.0,
                    "retrieval_method": "hybrid",
                    "retrieval_details": {},
                }

            contribution = 1.0 / (
                k + rank
            )

            combined[article_id][                "rrf_score"            ] += contribution

            method = result[                "retrieval_method"            ]

            combined[article_id][                "retrieval_details"            ][method] = {
                "rank": rank,
                **result,
            }

    return sorted(
        combined.values(),
        key=lambda item: (
            -item["rrf_score"],
            item["article_id"],
        ),
    )

def attach_authoritative_knowledge(
    results: list[dict],
    article_map: dict,
    category: str | None,
) -> list[dict]:
    """Attach current published knowledge to search results."""

    enriched_results = []

    for result in results:

        article = article_map.get(
            result["article_id"]
        )

        # Exclude unpublished or missing articles.
        if article is None:
            continue

        if (
            category
            and article["category"] != category
        ):

            continue

        enriched_results.append({
            **result,
            "title": article["title"],
            "category": article["category"],
            "content": article["content"],
            "source": article["source"],
            "owner": article["owner"],
            "version": article["version"],
            "status": article["status"],
            "tags": article["tags"],
            "last_updated": article[
                "last_updated"
            ],
        })

    return enriched_results

def search_knowledge(
    query: str,
    method: str = "hybrid",
    top_k: int = TOP_K,
    category: str | None = None,
) -> list[dict]:
    """Search published knowledge using the selected method."""

    query = query.strip()

    if not query or top_k <= 0:
        return []

    if method not in {
        "lexical",
        "semantic",
        "hybrid",
    }:

        raise ValueError(
            f"Unsupported search method: {method}"
        )

    category = normalize_category(
        category
    )

    article_map = get_article_map()

    # Direct lookup for exact article identifiers.
    exact_article = article_map.get(
        query.upper()
    )

    if exact_article is not None:

        if (
            category
            and exact_article["category"]
            != category
        ):

            return []

        return [{
            **exact_article,
            "article_id": exact_article["id"],
            "retrieval_method": "exact",
        }]

    candidate_k = max(
        CANDIDATE_K,
        top_k,
    )

    if method == "lexical":

        results = lexical_search(
            query,
            top_k=candidate_k,
            category=category,
        )

    elif method == "semantic":

        results = semantic_search(
            query,
            top_k=candidate_k,
            category=category,
        )

    else:

        lexical_results = lexical_search(
            query,
            top_k=candidate_k,
            category=category,
        )

        semantic_results = semantic_search(
            query,
            top_k=candidate_k,
            category=category,
        )

        results = reciprocal_rank_fusion(
            [
                lexical_results,
                semantic_results,
            ]
        )

    results = attach_authoritative_knowledge(
        results,
        article_map,
        category,
    )

    return results[:top_k]
