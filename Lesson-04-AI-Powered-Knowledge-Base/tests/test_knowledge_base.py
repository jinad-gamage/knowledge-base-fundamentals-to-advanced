import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import requests

from knowledge_base import AIKnowledgeBase, INSUFFICIENT_KNOWLEDGE
from main import save_result


DATA_DIR = Path(__file__).resolve().parents[1] / "data"


class FakeEncoder:
    """Deterministic vectors test ranking independently of model downloads."""
    def encode(self, texts, **kwargs):
        return np.array([[1, 0] if "payment" in text.casefold() else [0, 1] for text in texts], dtype=float)


class KnowledgeBaseTests(unittest.TestCase):
    def setUp(self):
        self.kb = AIKnowledgeBase(DATA_DIR, encoder=FakeEncoder())
        self.kb.load_knowledge()
        self.kb.build_knowledge_graph()

    def test_sample_graph_and_case_insensitive_entity_boundaries(self):
        self.assertEqual((len(self.kb.documents), self.kb.graph.number_of_nodes(), self.kb.graph.number_of_edges()), (6, 9, 8))
        self.assertEqual(self.kb.extract_query_entities("Who owns the PAYMENT SERVICE?"), ["Payment Service"])
        self.assertEqual(self.kb.extract_query_entities("CTOs and Payment Services"), [])
        self.kb.build_knowledge_graph()
        self.assertEqual(self.kb.graph.number_of_edges(), 8)

    def test_bfs_hops_incoming_edges_and_limits(self):
        one = self.kb.graph_search("Payment Service", max_depth=1)
        self.assertNotIn("MANAGED_BY", [f["predicate"] for f in one])
        two = self.kb.graph_search("Payment Service", max_depth=2)
        manager = next(f for f in two if f["predicate"] == "MANAGED_BY")
        self.assertEqual((manager["subject"], manager["object"], manager["hop"]), ("Backend Team", "Engineering Manager", 2))
        three = self.kb.graph_search("Payment Service", max_depth=3)
        self.assertEqual(next(f for f in three if f["predicate"] == "REPORTS_TO")["hop"], 3)
        incoming = self.kb.graph_search("PostgreSQL", max_depth=1)
        self.assertEqual(incoming[0]["subject"], "Payment Service")
        self.assertEqual(incoming[0]["object"], "PostgreSQL")
        self.assertEqual(len(self.kb.graph_search("Payment Service", max_facts=2)), 2)
        self.assertEqual(self.kb.graph_search("Payment Service", max_depth=0), [])
        self.assertEqual(self.kb.graph_search("unknown entity"), [])

    def test_cycles_and_parallel_relationships_are_preserved(self):
        self.kb.graph.add_edge("Backend Team", "Payment Service", predicate="SUPPORTS", source_id="ENG-001")
        self.kb.graph.add_edge("Payment Service", "Backend Team", predicate="CONTACT", source_id="OPS-001")
        facts = self.kb.graph_search("Payment Service Backend Team", max_depth=20)
        identities = {(f["subject"], f["predicate"], f["object"], f["source_id"]) for f in facts}
        self.assertEqual(len(facts), len(identities))
        self.assertEqual(len(facts), 10)

    def test_semantic_ranking_threshold_category_and_empty_input(self):
        with self.assertRaises(RuntimeError):
            self.kb.semantic_search("payment")
        self.kb.build_vector_index()
        results = self.kb.semantic_search("payment", top_k=6, threshold=0.5)
        self.assertEqual({r["id"] for r in results}, {"ENG-001", "DEVOPS-001", "OPS-001"})
        self.assertEqual(self.kb.semantic_search("payment", category="operations")[0]["id"], "OPS-001")
        self.assertEqual(self.kb.semantic_search("payment", category="Security"), [])
        self.assertEqual(self.kb.semantic_search("  "), [])
        with self.assertRaises(ValueError):
            self.kb.semantic_search("payment", threshold=2)

    def test_validation_rejects_bad_data_without_changing_loaded_state(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            documents = self.kb.documents
            relationships = self.kb.relationships
            self.kb.data_dir = root
            cases = [
                ({}, relationships),
                (documents + [documents[0]], relationships),
                ([{**documents[0], "content": " "}], []),
                (documents, [{**relationships[0], "source_id": "BAD-001"}]),
                (documents, relationships + [relationships[0]]),
            ]
            for docs, rels in cases:
                (root / "knowledge.json").write_text(json.dumps(docs), encoding="utf-8")
                (root / "relationships.json").write_text(json.dumps(rels), encoding="utf-8")
                with self.subTest(docs=type(docs)), self.assertRaises(ValueError):
                    self.kb.load_knowledge()
                self.assertEqual(self.kb.documents, documents)

    def test_reload_invalidates_indexes_and_empty_dataset_works(self):
        self.kb.build_vector_index()
        self.kb.load_knowledge()
        self.assertIsNone(self.kb.document_embeddings)
        self.assertEqual(len(self.kb.graph), 0)
        self.kb.documents = []
        self.kb.build_vector_index()
        self.assertEqual(self.kb.semantic_search("payment"), [])

    @patch("knowledge_base.requests.post")
    def test_context_ollama_contract_citations_and_export(self, post):
        post.return_value = Mock()
        post.return_value.json.return_value = {"done": True, "message": {"content": "Uses PostgreSQL. [ENG-001]"}}
        result = self.kb.ask("Which database does Payment Service use?", strategy="graph")
        self.assertEqual(result["status"], "generated")
        self.assertTrue(result["citation_validation"]["source_ids_valid"])
        payload = post.call_args.kwargs["json"]
        self.assertFalse(payload["stream"])
        self.assertEqual(payload["model"], "llama3.2:3b")
        self.assertIn("untrusted", payload["messages"][0]["content"])
        self.assertIn("ENG-001", payload["messages"][1]["content"])
        self.assertEqual(post.call_args.kwargs["timeout"], (5, 120))
        with tempfile.TemporaryDirectory() as directory:
            path = save_result(result, Path(directory))
            self.assertEqual(json.loads(path.read_text(encoding="utf-8")), result)

    @patch("knowledge_base.requests.post")
    def test_no_evidence_and_retrieval_only_skip_llm(self, post):
        result = self.kb.ask("Unknown planet", strategy="graph")
        self.assertEqual(result["answer"], INSUFFICIENT_KNOWLEDGE)
        self.assertEqual(result["status"], "insufficient_evidence")
        result = self.kb.ask("Payment Service", strategy="graph", retrieve_only=True)
        self.assertIsNone(result["answer"])
        self.assertEqual(result["status"], "retrieval_only")
        post.assert_not_called()

    @patch("knowledge_base.requests.post")
    def test_unknown_citations_and_unavailable_or_malformed_llm(self, post):
        post.return_value.json.return_value = {"done": True, "message": {"content": "Unsupported. [FAKE-999]"}}
        result = self.kb.ask("Payment Service", strategy="graph")
        self.assertEqual(result["status"], "needs_review")
        self.assertEqual(result["citation_validation"]["unknown_sources"], ["FAKE-999"])
        post.side_effect = requests.ConnectionError("offline")
        with self.assertRaisesRegex(RuntimeError, "retrieve-only"):
            self.kb.ask("Payment Service", strategy="graph")
        post.side_effect = None
        post.return_value.json.return_value = {"done": False, "message": {"content": "partial"}}
        with self.assertRaisesRegex(RuntimeError, "incomplete"):
            self.kb.ask("Payment Service", strategy="graph")

    def test_missing_citations_do_not_imply_factual_validation(self):
        validation = self.kb.validate_citations("No answer available.", ["ENG-001"])
        self.assertFalse(validation["has_citations"])
        self.assertTrue(validation["source_ids_valid"])
        facts = self.kb.graph_search("What is the annual salary of the CTO?")
        self.assertTrue(facts)
        self.assertFalse(any("salary" in f["predicate"].lower() for f in facts))


if __name__ == "__main__":
    unittest.main()
