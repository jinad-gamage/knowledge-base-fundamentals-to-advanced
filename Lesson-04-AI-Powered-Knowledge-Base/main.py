"""Run the interactive lesson or pass --query and optionally --retrieve-only."""

import argparse
import json
from pathlib import Path

from knowledge_base import AIKnowledgeBase


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs"


def save_result(result: dict, output_dir: Path = OUTPUT_DIR) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    output_file = output_dir / "query_result.json"
    # Replace only after serialization succeeds; failed queries preserve the last result.
    temporary = output_dir / "query_result.json.tmp"
    temporary.write_text(json.dumps(result, indent=4, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(output_file)
    return output_file


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--query", help="Ask one question and exit")
    parser.add_argument("--retrieve-only", action="store_true", help="Inspect evidence without Ollama")
    parser.add_argument("--strategy", choices=["semantic", "graph", "hybrid"], default="hybrid")
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--threshold", type=float, default=0.25)
    parser.add_argument("--max-depth", type=int, default=2)
    parser.add_argument("--max-facts", type=int, default=20)
    parser.add_argument("--llm-model", default="llama3.2:3b")
    parser.add_argument("--ollama-url", default="http://localhost:11434")
    args = parser.parse_args()
    if args.top_k < 1 or args.max_depth < 0 or args.max_facts < 0 or not -1 <= args.threshold <= 1:
        parser.error("top-k must be positive; depth/fact limits nonnegative; threshold between -1 and 1")
    if args.query is not None and not args.query.strip():
        parser.error("Question cannot be empty")
    print("=" * 60 + "\nAI-POWERED KNOWLEDGE BASE\n" + "=" * 60)
    try:
        kb = AIKnowledgeBase(DATA_DIR, llm_model=args.llm_model, ollama_url=args.ollama_url)
        kb.load_knowledge()
        kb.build_knowledge_graph()
        print(f"Loaded {len(kb.documents)} documents.\nLoaded {len(kb.relationships)} relationships.")
        if args.strategy != "graph":
            kb.build_vector_index()
            print("Vector index created successfully.")
        print(f"Graph nodes: {kb.graph.number_of_nodes()}\nGraph edges: {kb.graph.number_of_edges()}")
    except (OSError, ValueError, RuntimeError, ImportError) as error:
        print(f"Initialization failed: {error}")
        return 1

    while True:
        try:
            query = args.query if args.query is not None else input("\nAsk a question (or type exit): ").strip()
            if args.query is None and query.casefold() in {"exit", "quit"}:
                return 0
            result = kb.ask(query, retrieve_only=args.retrieve_only, strategy=args.strategy,
                            top_k=args.top_k, threshold=args.threshold,
                            max_depth=args.max_depth, max_facts=args.max_facts)
            if args.retrieve_only:
                print(json.dumps(result, indent=2, ensure_ascii=False))
            else:
                print("\n" + result["answer"])
                if result["status"] == "needs_review":
                    print("Citation check: missing or unknown references; review the answer against the evidence.")
            print(f"\nResult saved to: {save_result(result)}")
            if args.query is not None:
                return 0
        except (EOFError, KeyboardInterrupt):
            print("\nExiting Knowledge Base.")
            return 0
        except (OSError, ValueError, RuntimeError) as error:
            print(f"Operation failed: {error}")
            if args.query is not None:
                return 1


if __name__ == "__main__":
    raise SystemExit(main())
