# Lesson 05 — Automated Knowledge Extraction Pipeline

Convert raw TXT, Markdown, and text-based PDF documents into structured candidate
knowledge using local Ollama extraction, Pydantic validation, alias resolution,
SQLite snapshots, and a NetworkX graph export. The three supplied documents are
the Payment Service, Authentication Service, and deployment examples from the lesson.

## Setup and run

From this lesson directory, using Python 3.11 or later:

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

On Linux/macOS activate with `source .venv/bin/activate`.
Install [Ollama](https://ollama.com/) and download the model:

```powershell
ollama pull qwen2.5:3b
ollama serve
```

Start the server only if it is not already running. Then, in another terminal:

```powershell
python main.py
```

The first successful run processes the three sample documents. A second unchanged
run skips them without LLM calls. Modify one source to reprocess only that document.
`python main.py --force` reprocesses all sources. Exit code 1 means at least one
document failed or the pipeline could not finish; inspect the report for details.

Optional environment variables (set before starting Python):

```powershell
$env:OLLAMA_URL = "http://localhost:11434/api/chat"
$env:LLM_MODEL = "qwen2.5:3b"
```

`OLLAMA_URL` is the complete chat endpoint. Initial installation and model download
need internet access; extraction runs locally without a paid API.

## Files and behavior

| File | Responsibility |
| --- | --- |
| `config.py` | Paths, model, chunk settings, pipeline version |
| `models.py` | Strict entity, relationship and enrichment contracts |
| `document_loader.py` | Recursive discovery, text/PDF loading, NFC cleaning, SHA-256, overlapping chunks |
| `knowledge_extractor.py` | Ollama JSON-schema requests, response validation, bounded retries |
| `knowledge_processor.py` | Aliases, keyword normalization, exact evidence checks, deduplication |
| `knowledge_store.py` | SQLite manifest and atomic current-document snapshots |
| `main.py` | Ingestion, reporting and graph export |

The document ID hashes its path relative to `data/raw`, so repository relocation
does not change IDs. Normalized content hashes detect text changes. The processing
signature also includes model name, schema, prompt, aliases, chunk settings and
pipeline version. Bump `PIPELINE_VERSION` after changing processing semantics, or
use `--force` after replacing a model behind the same Ollama tag.

All chunks must finish before a document is committed. Failures retain the previous
successful snapshot and do not prevent other documents from being processed.
Successful reprocessing increments the document version and replaces its entities
and relationships, removing obsolete facts from that document's current snapshot.
SQLite stores the structured snapshot as JSON alongside its manifest fields.

Accepted relationships must reference declared entities and contain an exact
quotation from the same normalized source chunk sent to the model. Rejected
relationships retain their reason in the snapshot. Accepted facts remain
`candidate`: quote presence does not establish semantic entailment or direction
correctness. Conflicting entity types within one document fail processing for review.
Overlapping chunks share deduplicated facts while retaining chunk-level evidence.

## Generated outputs

- `data/knowledge.db`: persistent current snapshots and processing manifest.
- `outputs/knowledge.json`: stored documents, content, versions and extracted knowledge.
- `outputs/knowledge_graph.json`: directed multigraph with `nodes` and `edges`.
  Edges retain source ID, source path, document version, evidence and candidate status.
  Facts from different documents remain separate edges. Entity names are matched
  case-insensitively; differing types across documents are retained as a list.
- `outputs/ingestion_report.json`: processed/skipped/failed counts, errors, rejected
  fact counts for this run, document outcomes, stored totals, graph size and duration.

Exports are written through temporary files then replaced individually. They are
not one shared transaction with SQLite; rerun ingestion to regenerate them after
an interrupted export. A failed source may still appear in exports as its previous
successful snapshot: use the report and stored version to identify stale knowledge.

## Tests

```powershell
python -m unittest discover -s tests -v
```

Tests use temporary real SQLite databases and generated PDF files, with mocked
LLM responses. They verify incremental skipping, changed content/configuration,
versioning, partial failure recovery, graph provenance, alias resolution, evidence
rejection, chunk deduplication and HTTP retries. They do not measure extraction
quality or prove that a live Ollama model follows the schema correctly.

## Scope and limitations

This lesson is separate from Lesson 04. Connecting its candidate facts to RAG is
an exercise, not an automatic import. There is no source-deletion synchronization:
removed or renamed files leave old snapshots in SQLite. Complete version history,
OCR, token-aware chunking, semantic verification, entity-mention validation,
access control, connectors and human approval are not implemented. Summary and
category enrichment are model outputs and have not been independently verified.

`MAX_RETRIES=3` means up to three total attempts per chunk. Invalid structured
responses and transient network/HTTP errors are retried with bounded backoff;
permanent client errors such as a missing model (404) fail immediately. HTTP
timeouts are five seconds for connection and 120 seconds for response reads.

The schema is supplied using Ollama's documented
[structured outputs API](https://docs.ollama.com/capabilities/structured-outputs).
