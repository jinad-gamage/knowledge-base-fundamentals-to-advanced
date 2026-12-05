import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
OUTPUT_DIR = BASE_DIR / "outputs"
DATABASE_PATH = DATA_DIR / "knowledge.db"
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434/api/chat")
LLM_MODEL = os.getenv("LLM_MODEL", "qwen2.5:3b")
PIPELINE_VERSION = "1.0.0"
MAX_CHUNK_SIZE = 3000
CHUNK_OVERLAP = 300
MAX_RETRIES = 3
SUPPORTED_EXTENSIONS = {".txt", ".md", ".pdf"}


def initialize_directories():
    for directory in (RAW_DIR, OUTPUT_DIR, DATABASE_PATH.parent):
        directory.mkdir(parents=True, exist_ok=True)
