"""Run with: python -m unittest discover -s Lesson-02-Knowledge-Collection-Representation-Storage"""

import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

import main as kb


class KnowledgeBaseTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.connection = kb.initialize_database(self.root / "knowledge.db")
        self.addCleanup(self.connection.close)
        self.article = kb.load_article(kb.LEGACY_DATA_DIR / "hr" / "annual_leave.json")

    def test_insert_repeat_content_and_metadata_changes(self):
        self.assertEqual(kb.save_article(self.connection, self.article), "INSERTED")
        self.assertEqual(kb.save_article(self.connection, self.article), "UNCHANGED")
        self.article["content"] = "Employees receive 25 annual leave days."
        self.assertEqual(kb.save_article(self.connection, self.article), "UPDATED")
        self.article["status"] = "archived"
        self.assertEqual(kb.save_article(self.connection, self.article), "UPDATED")
        self.assertIsNone(kb.get_article_by_id(self.connection, "HR-001"))
        self.assertEqual(kb.get_published_articles(self.connection), [])
        exported = kb.export_knowledge_base(self.connection, self.root / "export.json")
        self.assertEqual(exported["statistics"]["total_articles"], 1)
        self.assertEqual(exported["articles"], [])

    def test_normalization_and_parameterized_retrieval(self):
        self.article.update(id=" hr-001 ", category=" HR ", status=" Published ", tags=[" Policy ", "policy"])
        kb.save_article(self.connection, self.article)
        saved = kb.get_article_by_id(self.connection, "hr-001")
        self.assertEqual(saved["tags"], ["policy"])
        self.assertEqual(len(kb.get_published_articles(self.connection, "human resources")), 1)
        self.assertIsNone(kb.get_article_by_id(self.connection, "' OR 1=1 --"))
        self.assertEqual(kb.get_published_articles(self.connection, "' OR 1=1 --"), [])

    def test_tag_failure_rolls_back_content_and_tags(self):
        kb.save_article(self.connection, self.article)
        original = kb.get_article_by_id(self.connection, self.article["id"])
        self.connection.executescript("""
            CREATE TRIGGER reject_test_tag BEFORE INSERT ON article_tags
            WHEN NEW.tag = 'reject'
            BEGIN SELECT RAISE(ABORT, 'Test tag failure'); END;
        """)
        self.article.update(content="Changed content", tags=["reject"])
        with self.assertRaises(sqlite3.IntegrityError):
            kb.save_article(self.connection, self.article)
        self.assertEqual(kb.get_article_by_id(self.connection, self.article["id"]), original)

    def test_tags_update_and_cascade(self):
        kb.save_article(self.connection, self.article)
        self.article["tags"] = ["new"]
        self.assertEqual(kb.save_article(self.connection, self.article), "UPDATED")
        self.assertEqual(kb.get_article_by_id(self.connection, self.article["id"])["tags"], ["new"])
        with self.connection:
            self.connection.execute("DELETE FROM articles WHERE id = ?", (self.article["id"],))
        self.assertEqual(self.connection.execute("SELECT COUNT(*) FROM article_tags").fetchone()[0], 0)

    def test_all_sample_sources_and_persistence(self):
        articles = kb.load_knowledge_articles()
        self.assertEqual(len(articles), 5)
        self.assertEqual({a["source_type"] for a in articles}, {"pdf", "txt", "json"})
        for article in articles:
            kb.save_article(self.connection, article)
        second = kb.initialize_database(self.root / "knowledge.db")
        try:
            self.assertEqual(len(kb.get_published_articles(second)), 5)
        finally:
            second.close()

    def test_invalid_sources_and_duplicate_ids(self):
        (self.root / "a.json").write_text(json.dumps(self.article), encoding="utf-8")
        (self.root / "b.json").write_text(json.dumps(self.article), encoding="utf-8")
        (self.root / "broken.json").write_text("{", encoding="utf-8")
        (self.root / "missing.txt").write_text("No sidecar", encoding="utf-8")
        (self.root / "ignored.txt.meta.json").write_text("{}", encoding="utf-8")
        self.assertEqual(len(kb.load_knowledge_articles([self.root])), 1)
        for changes in ({"content": "  "}, {"tags": "policy"}, {"last_updated": "2026-02-30"}, {"status": "invalid"}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                kb.process_article({**self.article, **changes})

    def test_empty_pdf_rejected(self):
        pdf = self.root / "empty.pdf"
        with kb.pymupdf.open() as document:
            document.new_page()
            document.save(pdf)
        with self.assertRaisesRegex(ValueError, "No extractable PDF text"):
            kb.extract_pdf(pdf)


if __name__ == "__main__":
    unittest.main()
