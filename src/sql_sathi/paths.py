from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SPIDER = ROOT / "data" / "raw" / "spider_data"
DB_DIR = SPIDER / "database"
RESULTS = ROOT / "results"
CHECKPOINTS = ROOT / "checkpoints"


def db_path(db_id: str) -> Path:
    return DB_DIR / db_id / f"{db_id}.sqlite"
