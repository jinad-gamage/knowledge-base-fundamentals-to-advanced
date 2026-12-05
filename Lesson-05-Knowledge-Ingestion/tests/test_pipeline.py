import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import pymupdf
import requests
from pydantic import ValidationError

from document_loader import chunk_document, clean_text, discover_documents, generate_hash, load_document
from knowledge_extractor import KnowledgeExtractor
from knowledge_processor import merge_knowledge, process_knowledge
from knowledge_store import KnowledgeStore
from main import processing_signature, run_pipeline
from models import ExtractedKnowledge


TEXT = "Payment Service uses PostgreSQL."


def extracted(evidence=TEXT):
    return ExtractedKnowledge.model_validate({
        "summary": "Payment database.", "category": "Engineering", "keywords": [" Database ", "database"],
        "entities": [{"name": "Payment Service", "type": "Microservice"}, {"name": "postgres", "type": "Database"}],
        "relationships": [{"subject": "payment service", "predicate": "USES", "object": "PostgreSQL",
                           "evidence": evidence}],
    })


class PipelineTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.raw = self.root / "raw"
        self.raw.mkdir()
        self.db = self.root / "knowledge.db"
        self.out = self.root / "outputs"
        self.extractor = Mock(model="test-model")
        self.extractor.extract.return_value = extracted()

    def run_pipeline(self, **kwargs):
        with contextlib.redirect_stdout(io.StringIO()):
            return run_pipeline(self.raw, self.db, self.out, self.extractor, **kwargs)

    def test_loading_normalization_pdf_and_chunk_coverage(self):
        text = "  Cafe\u0301  \ttext\r\n\r\n\r\nnext "
        self.assertEqual(clean_text(text), "Café text\n\nnext")
        self.assertEqual(generate_hash(clean_text(text)), generate_hash("Café text\n\nnext"))
        (self.raw / "a.TXT").write_text(TEXT, encoding="utf-8")
        (self.raw / "b.md").write_text(TEXT, encoding="utf-8")
        (self.raw / "ignored.json").write_text("{}")
        with pymupdf.open() as doc:
            doc.new_page().insert_text((50, 50), TEXT)
            doc.save(self.raw / "c.pdf")
        self.assertEqual(len(discover_documents(self.raw)), 3)
        self.assertIn(TEXT, load_document(self.raw / "c.pdf"))
        chunks = chunk_document("abcdefghijklmnop", 6, 2)
        self.assertEqual(chunks, ["abcdef", "efghij", "ijklmn", "mnop"])
        with self.assertRaises(ValueError):
            chunk_document("abc", 3, 3)
        self.assertEqual(chunk_document(""), [])

    def test_empty_pdf_is_rejected(self):
        path = self.raw / "blank.pdf"
        with pymupdf.open() as doc:
            doc.new_page()
            doc.save(path)
        with self.assertRaisesRegex(ValueError, "OCR"):
            load_document(path)

    def test_schema_aliases_evidence_and_overlap_deduplication(self):
        result = process_knowledge(extracted(), TEXT)
        self.assertEqual(result["keywords"], ["database"])
        self.assertEqual(result["relationships"][0]["object"], "PostgreSQL")
        merged = merge_knowledge([result, process_knowledge(extracted(), TEXT, 2)])
        self.assertEqual(len(merged["relationships"]), 1)
        self.assertEqual(len(merged["relationships"][0]["evidence"]), 2)
        self.assertEqual(merged["relationships"][0]["status"], "candidate")
        rejected = process_knowledge(extracted("Invented quotation"), TEXT)
        self.assertEqual(len(rejected["rejected_relationships"]), 1)
        self.assertEqual(rejected["relationships"], [])
        missing = extracted().model_copy(update={"entities": extracted().entities[:1]})
        self.assertEqual(process_knowledge(missing, TEXT)["relationships"], [])
        invalid = extracted().model_dump()
        invalid["entities"][0]["type"] = "UnknownType"
        with self.assertRaises(ValidationError):
            ExtractedKnowledge.model_validate(invalid)

    def test_incremental_updates_configuration_and_graph_provenance(self):
        (self.raw / "a.txt").write_text(TEXT)
        (self.raw / "b.txt").write_text(TEXT)
        first = self.run_pipeline()
        self.assertEqual((first["processed"], first["graph_edges"]), (2, 2))
        self.extractor.extract.reset_mock()
        self.assertEqual(self.run_pipeline()["skipped"], 2)
        self.extractor.extract.assert_not_called()
        (self.raw / "a.txt").write_text(TEXT + " New sentence.")
        changed = self.run_pipeline()
        self.assertEqual((changed["processed"], changed["skipped"]), (1, 1))
        with KnowledgeStore(self.db) as store:
            self.assertEqual([d["version"] for d in store.get_documents()], [2, 1])
        with patch("config.PIPELINE_VERSION", "new-version"):
            self.assertEqual(self.run_pipeline()["processed"], 2)
        graph = json.loads((self.out / "knowledge_graph.json").read_text())
        self.assertTrue(all(edge["source_path"] and edge["evidence"] for edge in graph["edges"]))
        self.assertEqual({e["status"] for e in graph["edges"]}, {"candidate"})

    def test_failed_chunk_preserves_snapshot_and_other_files_continue(self):
        (self.raw / "a.txt").write_text(TEXT)
        self.run_pipeline()
        with KnowledgeStore(self.db) as store:
            previous = store.get_documents()
        (self.raw / "a.txt").write_text(TEXT * 3)
        (self.raw / "b.txt").write_text(TEXT)
        self.extractor.extract.side_effect = [extracted(), RuntimeError("chunk failed"), extracted()]
        with patch("config.MAX_CHUNK_SIZE", len(TEXT)), patch("config.CHUNK_OVERLAP", 0):
            result = self.run_pipeline()
        self.assertEqual((result["failed"], result["processed"]), (1, 1))
        with KnowledgeStore(self.db) as store:
            self.assertEqual(store.get_documents()[0], previous[0])

    def test_invalid_files_and_empty_directory(self):
        self.assertEqual(self.run_pipeline()["stored_documents"], 0)
        (self.raw / "empty.txt").write_text("")
        self.assertEqual(self.run_pipeline()["failed"], 1)
        self.extractor.extract.assert_not_called()

    def test_signature_changes_and_force(self):
        initial = processing_signature("one")
        self.assertNotEqual(initial, processing_signature("two"))
        with patch("config.CHUNK_OVERLAP", 1):
            self.assertNotEqual(initial, processing_signature("one"))
        (self.raw / "a.txt").write_text(TEXT)
        self.run_pipeline()
        self.assertEqual(self.run_pipeline(force=True)["processed"], 1)

    @patch("knowledge_extractor.time.sleep")
    @patch("knowledge_extractor.requests.post")
    def test_structured_request_retries_and_success(self, post, sleep):
        bad, good = Mock(), Mock()
        bad.json.return_value = {"done": True, "message": {"content": "not json"}}
        good.json.return_value = {"done": True, "message": {"content": extracted().model_dump_json()}}
        post.side_effect = [requests.ConnectionError("offline"), bad, good]
        self.assertEqual(KnowledgeExtractor().extract(TEXT), extracted())
        self.assertEqual(post.call_count, 3)
        payload = post.call_args.kwargs["json"]
        self.assertEqual(payload["format"], ExtractedKnowledge.model_json_schema())
        self.assertFalse(payload["stream"])
        self.assertIn("untrusted", payload["messages"][0]["content"])
        self.assertEqual(sleep.call_count, 2)

    @patch("knowledge_extractor.time.sleep")
    @patch("knowledge_extractor.requests.post")
    def test_retry_exhaustion_and_permanent_http_failure(self, post, sleep):
        post.side_effect = requests.Timeout("timeout")
        with self.assertRaisesRegex(RuntimeError, "after 3 attempts"):
            KnowledgeExtractor().extract(TEXT)
        self.assertEqual(post.call_count, 3)
        post.reset_mock()
        response = Mock(status_code=404)
        post.side_effect = requests.HTTPError(response=response)
        with self.assertRaisesRegex(RuntimeError, "HTTP 404"):
            KnowledgeExtractor().extract(TEXT)
        self.assertEqual(post.call_count, 1)


if __name__ == "__main__":
    unittest.main()
