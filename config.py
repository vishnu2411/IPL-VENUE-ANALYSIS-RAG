"""
Production configuration management.
Loads environment variables with validation and sensible defaults.
"""

import os
from dotenv import load_dotenv

# Load .env file
load_dotenv()

# ===== LLM Configuration =====
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
if not GROQ_API_KEY:
    raise ValueError(
        "GROQ_API_KEY not set. Create a free account at https://console.groq.com"
    )

LLM_MODEL = os.getenv("LLM_MODEL", "llama-3.1-8b-instant")
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.4"))
LLM_MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "2048"))

# ===== Database Configuration =====
CHROMA_DIR = os.getenv("CHROMA_DIR", "./ipl_chroma_db")
CHROMA_COLLECTION = os.getenv("CHROMA_COLLECTION", "ipl_cricket_all_venues")
IPL_CSV = os.getenv("IPL_CSV", "data/IPL.csv")

# ===== Embeddings Configuration =====
EMBED_MODEL = os.getenv("EMBED_MODEL", "BAAI/bge-small-en-v1.5")

# ===== API Configuration =====
API_PORT = int(os.getenv("API_PORT", "8000"))
API_HOST = os.getenv("API_HOST", "0.0.0.0")
API_WORKERS = int(os.getenv("API_WORKERS", "4"))
DEBUG_MODE = os.getenv("DEBUG_MODE", "false").lower() == "true"

# ===== Logging Configuration =====
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
LOG_FILE = os.getenv("LOG_FILE", "logs/app.log")

# ===== Rate Limiting & Security =====
RATE_LIMIT_PER_MINUTE = int(os.getenv("RATE_LIMIT_PER_MINUTE", "60"))

# ===== Data Configuration =====
MIN_INNINGS_BATTER = int(os.getenv("MIN_INNINGS_BATTER", "3"))
MIN_MATCHES_BOWLER = int(os.getenv("MIN_MATCHES_BOWLER", "2"))

# ===== Validation =====
if not os.path.exists(IPL_CSV):
    raise FileNotFoundError(f"IPL_CSV not found at {IPL_CSV}")

os.makedirs(os.path.dirname(LOG_FILE) or ".", exist_ok=True)
