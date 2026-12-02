import os
from dotenv import load_dotenv

load_dotenv()

EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL",
    "sentence-transformers/all-MiniLM-L6-v2"
)

EMBEDDING_API_KEY = os.getenv("EMBEDDING_API_KEY", "")

EMBEDDING_API_BASE = os.getenv(
    "EMBEDDING_API_BASE",
    "https://api.openai.com/v1"
)

EMBEDDING_API_MODEL = os.getenv(
    "EMBEDDING_API_MODEL",
    "text-embedding-3-small"
)

API_KEY = os.getenv("API_KEY", "change-this-key")

QDRANT_PATH = os.getenv("QDRANT_PATH", "storage/qdrant")

QDRANT_COLLECTION = os.getenv(
    "QDRANT_COLLECTION",
    "week6_documents"
)
