import argparse
import json
import time
from pathlib import Path

import networkx as nx

import config
from document_loader import chunk_document, discover_documents, generate_hash, load_document
from knowledge_extractor import KnowledgeExtractor, SYSTEM_PROMPT
from knowledge_processor import ALIASES, merge_knowledge, process_knowledge
from knowledge_store import KnowledgeStore
from models import ExtractedKnowledge


def generate_document_id(source_path) -> str:
    """Caller supplies a path relative to the raw source directory."""
    return generate_hash(Path(source_path).as_posix())


def processing_signature(model: str) -> str:
    payload = {"pipeline_version": config.PIPELINE_VERSION, "model": model,
               "chunk_size": config.MAX_CHUNK_SIZE, "chunk_overlap": config.CHUNK_OVERLAP,
               "schema": ExtractedKnowledge.model_json_schema(), "prompt": SYSTEM_PROMPT,
               "aliases": ALIASES, "temperature": 0}
    return generate_hash(json.dumps(payload, sort_keys=True, ensure_ascii=False))


def write_json(path: Path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def export_knowledge(documents: list[dict], output_dir: Path) -> tuple[int, int]:
    graph = nx.MultiDiGraph()
    for document in documents:
        for entity in document["knowledge"]["entities"]:
            key = entity["name"].casefold()
            if key not in graph:
                graph.add_node(key, name=entity["name"], types=[], source_ids=[])
            node = graph.nodes[key]
            if entity["type"] not in node["types"]:
                node["types"].append(entity["type"])
            if document["document_id"] not in node["source_ids"]:
                node["source_ids"].append(document["document_id"])
        for fact in document["knowledge"]["relationships"]:
            graph.add_edge(fact["subject"].casefold(), fact["object"].casefold(),
                           **fact, source_id=document["document_id"], source_path=document["source_path"],
                           document_version=document["version"])
    graph_json = {"directed": True, "multigraph": True,
                  "nodes": [{"id": node, **data} for node, data in graph.nodes(data=True)],
                  "edges": [{"source": source, "target": target, "key": key, **data}
                            for source, target, key, data in graph.edges(keys=True, data=True)]}
    write_json(output_dir / "knowledge.json", documents)
    write_json(output_dir / "knowledge_graph.json", graph_json)
    return graph.number_of_nodes(), graph.number_of_edges()


def run_pipeline(raw_dir=config.RAW_DIR, database_path=config.DATABASE_PATH,
                 output_dir=config.OUTPUT_DIR, extractor=None, force=False) -> dict:
    started = time.perf_counter()
    raw_dir, output_dir = Path(raw_dir), Path(output_dir)
    files = discover_documents(raw_dir)
    extractor = extractor if extractor is not None else KnowledgeExtractor()
    signature = processing_signature(extractor.model)
    report = {"discovered": len(files), "processed": 0, "skipped": 0, "failed": 0,
              "errors": [], "documents": [], "rejected_relationships": 0}
    with KnowledgeStore(database_path) as store:
        for path in files:
            relative = path.relative_to(raw_dir).as_posix()
            document_id = generate_document_id(relative)
            print(f"\nDocument: {relative}")
            try:
                content = load_document(path)
                content_hash = generate_hash(content)
                if not force and store.is_unchanged(document_id, content_hash, signature):
                    report["skipped"] += 1
                    report["documents"].append({"source_path": relative, "status": "SKIPPED"})
                    print("Status: SKIPPED")
                    continue
                chunks = chunk_document(content, config.MAX_CHUNK_SIZE, config.CHUNK_OVERLAP)
                processed = []
                for number, chunk in enumerate(chunks, start=1):
                    print(f"Extracting chunk {number}/{len(chunks)}")
                    processed.append(process_knowledge(extractor.extract(chunk), chunk, number))
                knowledge = merge_knowledge(processed)
                version = store.save_document(document_id, relative, content_hash, signature, content, knowledge)
                rejected = len(knowledge["rejected_relationships"])
                report["rejected_relationships"] += rejected
                report["processed"] += 1
                report["documents"].append({"source_path": relative, "status": "PROCESSED",
                                            "version": version, "rejected_relationships": rejected})
                print(f"Version: {version}\nEntities: {len(knowledge['entities'])}\n"
                      f"Relationships: {len(knowledge['relationships'])}\nStatus: PROCESSED")
            except Exception as error:
                # A failed document never replaces its previous successful snapshot.
                report["failed"] += 1
                report["errors"].append({"source_path": relative, "error": str(error)})
                report["documents"].append({"source_path": relative, "status": "FAILED"})
                print(f"Status: FAILED: {error}")
        documents = store.get_documents()
        report["stored_documents"] = len(documents)
        report["graph_nodes"], report["graph_edges"] = export_knowledge(documents, output_dir)
    report["processing_seconds"] = round(time.perf_counter() - started, 3)
    write_json(output_dir / "ingestion_report.json", report)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Extract candidate knowledge from TXT, Markdown and PDF sources.")
    parser.add_argument("--force", action="store_true", help="Reprocess even unchanged documents")
    args = parser.parse_args()
    print("=" * 60 + "\nAUTOMATED KNOWLEDGE PIPELINE\n" + "=" * 60)
    try:
        config.initialize_directories()
        report = run_pipeline(force=args.force)
        print(json.dumps(report, indent=2))
        return 1 if report["failed"] else 0
    except (OSError, ValueError, RuntimeError) as error:
        print(f"Pipeline failed: {error}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
