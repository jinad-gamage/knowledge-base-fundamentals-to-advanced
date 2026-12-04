# Lesson 04 — Hybrid AI-Powered Knowledge Base

This practical combines Sentence Transformers and NumPy document search, NetworkX
graph traversal, attributed context, and local answer generation through Ollama.
It uses the lesson's six software engineering documents and eight manually curated
relationships. This dataset is independent of Lessons 01–03: IDs such as ENG-001
refer to different documents, so these JSON files are not merged into Lesson 02.

## Setup

From this lesson directory (Python 3.11+):

```powershell
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
```

On Linux/macOS activate with `source .venv/bin/activate`.
Install [Ollama](https://ollama.com/) and download the lesson's model:

```powershell
ollama pull llama3.2:3b
ollama serve
```

Run `ollama serve` only if the server is not already running. Initial model
downloads need internet access and disk space. Inference then runs locally;
there is no paid API requirement. The embedding model is loaded lazily and cached
by Sentence Transformers; its document vectors are rebuilt in memory each run.

## Run

```powershell
python main.py
python main.py --query "Which database does the Payment Service use?"
python main.py --query "Who manages the team responsible for the Payment Service?"
```

Inspect retrieved evidence without running Ollama:

```powershell
python main.py --retrieve-only --query "What should I do if the Payment Service fails?"
python main.py --retrieve-only --strategy graph --max-depth 3 --query "Payment Service"
python main.py --retrieve-only --strategy semantic --threshold 0.4 --query "Database credentials"
```

Graph-only retrieval also works without loading or downloading an embedding model.
Options include `--top-k` (default 3), `--threshold` (0.25), `--max-depth` (2),
`--max-facts` (20), `--llm-model` (`llama3.2:3b`), and `--ollama-url`
(`http://localhost:11434`). Use `python main.py --help` for all options.

Each successful query replaces `outputs/query_result.json` with the question,
answer, retrieved documents, directed graph facts, available source IDs, and
citation validation. Retrieval-only results have `answer: null`; API failures
report an error and preserve the previous result. One-shot command failures
return a nonzero exit code.

## Implementation

- `load_knowledge()` validates required fields, unique IDs, duplicate facts, and
  source references before replacing state. Reloading invalidates both indexes.
- `build_vector_index()` embeds title and content. `semantic_search()` uses
  normalized-vector dot products, a configurable threshold, and deterministic
  tie ordering. Its Python API also supports a category filter.
- `build_knowledge_graph()` builds a directed multigraph. Entity matching uses
  complete names without case sensitivity. Multi-source breadth-first traversal
  follows incoming and outgoing edges, retains each original direction and source,
  prevents cycles, and limits hops and fact count.
- `retrieve_knowledge()` supports semantic, graph, and hybrid modes.
  `build_context()` separates documents and graph evidence in JSON with source IDs.
- `generate_answer()` calls Ollama's `/api/chat` with a low temperature, bounded
  request timeout, and instructions to use only evidence, cite facts, and abstain
  when the requested information is missing. Retrieved text is treated as data.
- `validate_citations()` checks bracketed IDs such as `[ENG-001]` against retrieved
  sources. Missing or unknown citations mark generated results `needs_review`.
  This is reference validation, not proof that claims are supported. An uncited
  valid abstention is also conservatively marked for review.

## Verification and exercises

```powershell
python -m unittest discover -s tests -v
```

Tests use deterministic embeddings and mocked HTTP responses, so they need neither
model downloads nor Ollama. They exercise validation, semantic ranking, graph hops,
incoming/parallel edges, cycles, source attribution, failures, and JSON export.

For live end-to-end testing, ask these questions with Ollama running:

| Question | Evidence / expected behavior |
| --- | --- |
| Which database does the Payment Service use? | PostgreSQL, ENG-001 |
| Who manages the team responsible for the Payment Service? | Backend Team → Engineering Manager, ENG-001 and ORG-001 |
| What should I do if the Payment Service fails, and who should I contact? | Troubleshooting and Backend Team escalation, OPS-001 |
| What is the annual salary of the CTO? | Abstain: no salary evidence exists |

Compare graph depths 1, 2, and 3, then compare retrieval modes and similarity
thresholds. With depth 3, Payment Service can reach the CTO through Backend Team
and Engineering Manager. Entity presence alone does not answer a salary question.

## Limits

The 0.25 threshold is illustrative, not calibrated. Graph matches may be unrelated
to a question's intent. When no evidence is retrieved, the application abstains
without calling Ollama. With related but insufficient evidence, abstention depends
on the model and must be tested; hallucination prevention is not guaranteed.

This educational implementation uses whole-document embeddings (long documents
may be truncated), in-memory indexes, exact-name entity matching, manual graph
facts, and basic citation checks. It has no authentication, permissions, automated
fact verification, persistent vector database, or bounded token-budget context
selection. The later exercises about aliases, extraction, and Neo4j are extensions.

API references: [Ollama chat](https://docs.ollama.com/api/chat),
[NetworkX MultiDiGraph](https://networkx.org/documentation/stable/reference/classes/multidigraph.html).
