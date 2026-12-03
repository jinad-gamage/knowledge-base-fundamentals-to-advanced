import hashlib
import json

from functools import lru_cache

import chromadb

from langchain_text_splitters import (
    RecursiveCharacterTextSplitter,
)

from .config import (
    VECTOR_DB_PATH,
    COLLECTION_NAME,
    EMBEDDING_MODEL,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    EMBEDDING_BATCH_SIZE,
)

@lru_cache(maxsize=1)
def load_embedding_model():
    """Load the embedding model once per process."""

    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(
        EMBEDDING_MODEL
    )

@lru_cache(maxsize=1)
def get_collection():
    """Create or retrieve the persistent vector collection."""

    VECTOR_DB_PATH.mkdir(
        parents=True,
        exist_ok=True,
    )

    client = chromadb.PersistentClient(
        path=str(VECTOR_DB_PATH)
    )

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=None,
        configuration={
            "hnsw": {
                "space": "cosine"
            }
        },
        metadata={
            "embedding_model": EMBEDDING_MODEL,
        },
    )

    if (collection.metadata or {}).get("embedding_model") != EMBEDDING_MODEL:
        raise ValueError("Embedding model mismatch. Use a new collection name.")
    if collection.configuration.get("hnsw", {}).get("space") != "cosine":
        raise ValueError("Vector collection must use cosine distance. Use a new collection name.")
    return collection

def calculate_index_hash(
    article: dict,
) -> str:
    """Identify changes affecting the vector representation."""

    payload = {
        "article_id": article["id"],
        "title": article["title"],
        "content_hash": article["content_hash"],
        "metadata_hash": article["metadata_hash"],
        "embedding_model": EMBEDDING_MODEL,
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP,
        "representation_version": "1",
    }

    serialized = json.dumps(
        payload,
        sort_keys=True,
        ensure_ascii=False,
    )

    return hashlib.sha256(
        serialized.encode("utf-8")
    ).hexdigest()

def create_article_chunks(
    article: dict,
) -> list[dict]:
    """Divide an article into searchable knowledge chunks."""

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=[
            "\n\n",
            "\n",
            ". ",
            " ",
            "",
        ],
    )

    texts = splitter.split_text(
        article["content"]
    )

    index_hash = calculate_index_hash(
        article
    )

    chunks = []

    for index, text in enumerate(
        texts,
        start=1,
    ):

        chunk_id = (
            f"{article['id']}_chunk_{index}"
        )

        # Include the title to preserve topic context.
        embedding_text = (
            f"{article['title']}\n\n{text}"
        )

        chunks.append({
            "chunk_id": chunk_id,

            "document": embedding_text,

            "metadata": {
                "article_id": article["id"],
                "title": article["title"],
                "category": article["category"],
                "source": article["source"],
                "version": article["version"],
                "chunk_number": index,
                "index_hash": index_hash,
            },
        })

    return chunks

def generate_embeddings(
    texts: list[str],
) -> list[list[float]]:
    """Generate normalized sentence embeddings."""

    if not texts:
        return []

    model = load_embedding_model()

    embeddings = model.encode(
        texts,
        batch_size=EMBEDDING_BATCH_SIZE,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )

    return embeddings.tolist()

def synchronize_vector_index(
    articles: list[dict],
) -> dict:
    """Synchronize vector chunks with published knowledge."""

    collection = get_collection()

    if (
        collection.metadata.get("embedding_model")
        != EMBEDDING_MODEL
    ):

        raise ValueError(
            "Embedding model mismatch. "
            "Create a new collection or rebuild the index."
        )

    existing = collection.get(
        include=["metadatas"]
    )

    existing_chunks = {
        chunk_id: metadata
        for chunk_id, metadata in zip(
            existing["ids"],
            existing["metadatas"],
        )
    }

    expected_chunks = {}

    for article in articles:

        for chunk in create_article_chunks(
            article
        ):

            expected_chunks[
                chunk["chunk_id"]
            ] = chunk

    changed_chunks = []

    unchanged = 0

    for chunk_id, chunk in expected_chunks.items():

        previous = existing_chunks.get(
            chunk_id
        )

        if (
            previous is not None
            and previous.get("index_hash")
            == chunk["metadata"]["index_hash"]
        ):

            unchanged += 1

        else:

            changed_chunks.append(chunk)

    # Generate and store new or updated vectors.
    for start in range(
        0,
        len(changed_chunks),
        EMBEDDING_BATCH_SIZE,
    ):

        batch = changed_chunks[
            start:start + EMBEDDING_BATCH_SIZE
        ]

        documents = [
            chunk["document"]
            for chunk in batch
        ]

        embeddings = generate_embeddings(
            documents
        )

        collection.upsert(
            ids=[
                chunk["chunk_id"]
                for chunk in batch
            ],
            documents=documents,
            embeddings=embeddings,
            metadatas=[
                chunk["metadata"]
                for chunk in batch
            ],
        )

    # Remove chunks no longer present in published knowledge.
    stale_ids = sorted(
        set(existing_chunks)
        - set(expected_chunks)
    )

    for start in range(
        0,
        len(stale_ids),
        EMBEDDING_BATCH_SIZE,
    ):

        collection.delete(
            ids=stale_ids[
                start:start + EMBEDDING_BATCH_SIZE
            ]
        )

    return {
        "upserted_chunks": len(changed_chunks),
        "unchanged_chunks": unchanged,
        "deleted_chunks": len(stale_ids),
        "total_chunks": collection.count(),
    }

def semantic_search(
    query: str,
    top_k: int = 3,
    category: str | None = None,
) -> list[dict]:
    """Retrieve articles using vector similarity."""

    if not query.strip() or top_k <= 0:
        return []

    collection = get_collection()

    total_chunks = collection.count()

    if total_chunks == 0:
        return []

    query_embedding = generate_embeddings(
        [query]
    )[0]

    filters = (
        {"category": category}
        if category
        else None
    )

    # Over-fetch chunks because several chunks
    # may belong to the same article.
    candidate_count = min(
        total_chunks,
        max(top_k * 3, 10),
    )

    while True:

        parameters = {
            "query_embeddings": [
                query_embedding
            ],
            "n_results": candidate_count,
            "include": [
                "documents",
                "metadatas",
                "distances",
            ],
        }

        if filters:

            parameters["where"] = filters

        results = collection.query(
            **parameters
        )

        best_articles = {}

        for index, chunk_id in enumerate(
            results["ids"][0]
        ):

            metadata = results[
                "metadatas"
            ][0][index]

            article_id = metadata[
                "article_id"
            ]

            distance = float(
                results["distances"][0][index]
            )

            similarity = 1.0 - distance

            candidate = {
                "article_id": article_id,
                "chunk_id": chunk_id,
                "title": metadata["title"],
                "category": metadata["category"],
                "cosine_similarity": similarity,
                "matched_text": results[
                    "documents"
                ][0][index],
                "retrieval_method": "semantic",
            }

            previous = best_articles.get(
                article_id
            )

            if (
                previous is None
                or similarity
                > previous["cosine_similarity"]
            ):

                best_articles[
                    article_id
                ] = candidate

        ranked_articles = sorted(
            best_articles.values(),
            key=lambda item: (
                -item["cosine_similarity"],
                item["article_id"],
            ),
        )

        if (
            len(ranked_articles) >= top_k
            or candidate_count >= total_chunks
            or len(results["ids"][0])
            < candidate_count
        ):

            return ranked_articles[:top_k]

        candidate_count = min(
            total_chunks,
            candidate_count * 2,
        )
