from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

# Authoritative knowledge database from Lesson 02.
KNOWLEDGE_DB_PATH = (
    BASE_DIR.parent
    / "Lesson-02-Knowledge-Collection-Representation-Storage"
    / "database"
    / "knowledge_base.db"
)

# Derived search indexes.
DATABASE_DIR = BASE_DIR / "database"

LEXICAL_DB_PATH = (
    DATABASE_DIR / "search_index.db"
)

VECTOR_DB_PATH = (
    DATABASE_DIR / "chroma_db"
)

OUTPUT_DIR = BASE_DIR / "output"

OUTPUT_PATH = (
    OUTPUT_DIR / "search_results.json"
)

# Embedding configuration.
EMBEDDING_MODEL = (
    "sentence-transformers/all-MiniLM-L6-v2"
)

COLLECTION_NAME = "company_knowledge_minilm_v1"

# Chunking configuration.
CHUNK_SIZE = 500

CHUNK_OVERLAP = 100

# Retrieval configuration.
TOP_K = 3

CANDIDATE_K = 10

RRF_K = 60

EMBEDDING_BATCH_SIZE = 32
