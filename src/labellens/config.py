"""Central configuration: paths and model names."""

from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")

DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
CURATED_FILE = DATA_DIR / "curated" / "knowledge.yaml"
OFF_ADDITIVES_FILE = RAW_DIR / "additives.json"
OFF_CLASSES_FILE = RAW_DIR / "additives_classes.json"
OFF_ADDITIVES_URL = "https://static.openfoodfacts.org/data/taxonomies/additives.json"
OFF_CLASSES_URL = "https://static.openfoodfacts.org/data/taxonomies/additives_classes.json"
OFF_INGREDIENTS_FILE = RAW_DIR / "ingredients.json"
OFF_INGREDIENTS_URL = "https://static.openfoodfacts.org/data/taxonomies/ingredients.json"
OBF_INGREDIENTS_FILE = RAW_DIR / "obf" / "ingredients.json"
OBF_INGREDIENTS_URL = "https://static.openbeautyfacts.org/data/taxonomies/ingredients.json"
EMBEDDINGS_FILE = PROCESSED_DIR / "embeddings.npz"

# Models (Groq-hosted LLMs, local ONNX embeddings)
VISION_MODEL = "qwen/qwen3.8-27b"
TEXT_MODEL = "openai/gpt-oss-120b"
EMBED_MODEL = "BAAI/bge-small-en-v1.5"

# Retrieval
RRF_K = 60
# Minimum dense cosine similarity for a free-text search hit to be accepted as a match.
SEARCH_MIN_SIMILARITY = 0.72
