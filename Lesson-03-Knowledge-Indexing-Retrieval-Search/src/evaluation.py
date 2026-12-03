from statistics import mean

from .hybrid_search import search_knowledge

EVALUATION_DATASET = [
    {
        "query": (
            "How many vacation days "
            "do permanent employees receive?"
        ),
        "relevant_ids": ["HR-001"],
    },
    {
        "query": (
            "Does the company provide "
            "medical insurance?"
        ),
        "relevant_ids": ["HR-002"],
    },
    {
        "query": (
            "How should developers review "
            "code before merging?"
        ),
        "relevant_ids": ["ENG-001"],
    },
    {
        "query": (
            "What is the procedure for "
            "releasing software to production?"
        ),
        "relevant_ids": ["DEVOPS-001"],
    },
    {
        "query": (
            "What are the rules for protecting "
            "account passwords?"
        ),
        "relevant_ids": ["SEC-001"],
    },
]

def precision_at_k(
    retrieved_ids: list[str],
    relevant_ids: set[str],
    k: int,
) -> float:

    if k <= 0:
        return 0.0

    retrieved = set(
        retrieved_ids[:k]
    )

    relevant_count = len(
        retrieved & relevant_ids
    )

    return relevant_count / k

def recall_at_k(
    retrieved_ids: list[str],
    relevant_ids: set[str],
    k: int,
) -> float:

    if k <= 0 or not relevant_ids:
        return 0.0

    retrieved = set(
        retrieved_ids[:k]
    )

    relevant_count = len(
        retrieved & relevant_ids
    )

    return (
        relevant_count
        / len(relevant_ids)
    )

def reciprocal_rank(
    retrieved_ids: list[str],
    relevant_ids: set[str],
) -> float:

    for rank, article_id in enumerate(
        retrieved_ids,
        start=1,
    ):

        if article_id in relevant_ids:

            return 1.0 / rank

    return 0.0

def evaluate_search(
    method: str,
    k: int = 3,
) -> dict:

    if k <= 0:
        raise ValueError("Evaluation k must be positive.")

    precision_scores = []

    recall_scores = []

    reciprocal_ranks = []

    query_results = []

    for item in EVALUATION_DATASET:

        results = search_knowledge(
            query=item["query"],
            method=method,
            top_k=k,
        )

        retrieved_ids = [
            result["article_id"]
            for result in results
        ]

        relevant_ids = set(
            item["relevant_ids"]
        )

        precision = precision_at_k(
            retrieved_ids,
            relevant_ids,
            k,
        )

        recall = recall_at_k(
            retrieved_ids,
            relevant_ids,
            k,
        )

        rr = reciprocal_rank(
            retrieved_ids,
            relevant_ids,
        )

        precision_scores.append(
            precision
        )

        recall_scores.append(
            recall
        )

        reciprocal_ranks.append(rr)

        query_results.append({
            "query": item["query"],
            "expected": sorted(relevant_ids),
            "retrieved": retrieved_ids,
            "precision": precision,
            "recall": recall,
            "reciprocal_rank": rr,
        })

    return {
        "method": method,
        "precision_at_k": mean(
            precision_scores
        ),
        "recall_at_k": mean(
            recall_scores
        ),
        "mrr_at_k": mean(
            reciprocal_ranks
        ),
        "query_results": query_results,
    }

def compare_retrieval_methods(
    k: int = 3,
) -> list[dict]:

    return [
        evaluate_search(method, k)
        for method in [
            "lexical",
            "semantic",
            "hybrid",
        ]
    ]
