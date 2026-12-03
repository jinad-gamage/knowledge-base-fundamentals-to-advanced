"""Isolated retrieval tests: real SQLite/Chroma, deterministic test embeddings."""
from contextlib import closing
import sqlite3
import tempfile
import unittest
import uuid
from pathlib import Path
from unittest.mock import patch

import chromadb

from src import evaluation, hybrid_search as hybrid, lexical_search as lexical
from src import repository, semantic_search as semantic


def article(identifier="HR-001", **changes):
    return {
        "id": identifier, "title": "Annual Leave Policy", "category": "Human Resources",
        "content": "Employees receive 20 annual leave days.", "tags": ["leave"],
        "source": "Handbook", "owner": "HR", "version": "1.0", "status": "published",
        "last_updated": "2026-12-01", "content_hash": "content-v1", "metadata_hash": "metadata-v1",
        **changes,
    }


class SearchTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        for name, value in (("DATABASE_DIR", self.root), ("LEXICAL_DB_PATH", self.root / "search.db")):
            patcher = patch.object(lexical, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_lexical_ranking_filter_and_safe_input(self):
        lexical.build_lexical_index([
            article(), article("SEC-001", title="Password Security", category="Security",
                               content="Protect your password.", tags=["password"]),
        ])
        self.assertEqual(lexical.lexical_search("password security")[0]["article_id"], "SEC-001")
        self.assertEqual(lexical.lexical_search("password", category="Human Resources"), [])
        self.assertEqual(lexical.lexical_search('" : * ()'), [])
        lexical.lexical_search("' OR 1=1 --")
        lexical.build_lexical_index([article()])
        self.assertEqual(lexical.lexical_search("password"), [])
        lexical.build_lexical_index([])
        self.assertEqual(lexical.lexical_search("leave"), [])

    def test_repository_is_read_only_and_filters_archived(self):
        path = self.root / "knowledge.db"
        with closing(sqlite3.connect(path)) as connection, connection:
            fields = [key for key in article() if key != "tags"]
            connection.execute("CREATE TABLE articles (" + ", ".join(f"{key} TEXT" for key in fields) + ")")
            connection.execute("CREATE TABLE article_tags (article_id TEXT, tag TEXT)")
            for item in (article(), article("HR-002", status="archived")):
                connection.execute("INSERT INTO articles VALUES (" + ",".join("?" for _ in fields) + ")",
                                   [item[key] for key in fields])
        with patch.object(repository, "KNOWLEDGE_DB_PATH", path):
            self.assertEqual([a["id"] for a in repository.get_published_articles()], ["HR-001"])
            connection = repository.connect_knowledge_database()
            try:
                with self.assertRaises(sqlite3.OperationalError):
                    connection.execute("DELETE FROM articles")
            finally:
                connection.close()
            self.assertEqual(repository.normalize_category("hr"), "Human Resources")

    def test_exact_lookup_skips_retrievers_and_enforces_category(self):
        with patch.object(hybrid, "get_article_map", return_value={"HR-001": article()}), \
             patch.object(hybrid, "normalize_category", side_effect=lambda value: value), \
             patch.object(hybrid, "lexical_search") as lex, patch.object(hybrid, "semantic_search") as sem:
            self.assertEqual(hybrid.search_knowledge("hr-001")[0]["retrieval_method"], "exact")
            self.assertEqual(hybrid.search_knowledge("HR-001", category="Security"), [])
            lex.assert_not_called()
            sem.assert_not_called()

    def test_authoritative_results_remove_archived_candidates(self):
        candidates = [{"article_id": "HR-001"}, {"article_id": "ARCHIVED"}]
        result = hybrid.attach_authoritative_knowledge(candidates, {"HR-001": article()}, None)
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["content"], article()["content"])

    def test_rrf_and_metrics(self):
        result = {"article_id": "HR-001", "title": "Leave", "category": "HR"}
        fused = hybrid.reciprocal_rank_fusion([
            [{**result, "retrieval_method": "lexical"}],
            [{**result, "retrieval_method": "semantic"}],
        ])
        self.assertAlmostEqual(fused[0]["rrf_score"], 2 / 61)
        self.assertAlmostEqual(evaluation.precision_at_k(["HR-001"], {"HR-001"}, 3), 1 / 3)
        self.assertEqual(evaluation.recall_at_k(["HR-001"], {"HR-001"}, 3), 1)
        self.assertEqual(evaluation.recall_at_k(["HR-001"], {"HR-001"}, -1), 0)
        self.assertEqual(evaluation.reciprocal_rank(["OTHER", "HR-001"], {"HR-001"}), 0.5)

    def test_vector_sync_update_archive_chunking_and_aggregation(self):
        client = chromadb.EphemeralClient()
        name = "test-" + uuid.uuid4().hex
        collection = client.create_collection(name, embedding_function=None,
            configuration={"hnsw": {"space": "cosine"}},
            metadata={"embedding_model": semantic.EMBEDDING_MODEL})
        self.addCleanup(client.delete_collection, name)
        def embeddings(texts):
            return [[1.0, 0.0, 0.0] for _ in texts]
        with patch.object(semantic, "get_collection", return_value=collection), \
             patch.object(semantic, "generate_embeddings", side_effect=embeddings) as encode:
            articles = [article(), article("HR-002")]
            self.assertEqual(semantic.synchronize_vector_index(articles)["upserted_chunks"], 2)
            encode.reset_mock()
            self.assertEqual(semantic.synchronize_vector_index(articles)["unchanged_chunks"], 2)
            encode.assert_not_called()
            articles[0] = article(content="Employees receive 25 leave days.", content_hash="content-v2")
            self.assertEqual(semantic.synchronize_vector_index(articles)["upserted_chunks"], 1)
            articles[0]["metadata_hash"] = "metadata-v2"
            self.assertEqual(semantic.synchronize_vector_index(articles)["upserted_chunks"], 1)
            with patch.object(semantic, "CHUNK_SIZE", 25), patch.object(semantic, "CHUNK_OVERLAP", 5):
                stats = semantic.synchronize_vector_index(articles)
                self.assertGreater(stats["total_chunks"], 2)
                results = semantic.semantic_search("leave", top_k=2, category="Human Resources")
                self.assertEqual(len({r["article_id"] for r in results}), 2)
                self.assertEqual(semantic.semantic_search("leave", category="Security"), [])
            self.assertGreater(semantic.synchronize_vector_index(articles[:1])["deleted_chunks"], 0)
            self.assertEqual(collection.count(), 1)
            self.assertEqual(semantic.synchronize_vector_index([])["total_chunks"], 0)
            self.assertEqual(semantic.semantic_search("leave"), [])


if __name__ == "__main__":
    unittest.main()
