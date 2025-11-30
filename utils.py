import json
import joblib
from pathlib import Path
from typing import Any, Dict

ARTIFACTS_DIR = Path(__file__).resolve().parents[1] / "artifacts"
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

def save_artifact(obj: Any, name: str) -> str:
    path = ARTIFACTS_DIR / name
    joblib.dump(obj, path)
    return str(path)

def load_artifact(name: str) -> Any:
    path = ARTIFACTS_DIR / name
    return joblib.load(path)

def save_json(obj: Dict, name: str) -> str:
    path = ARTIFACTS_DIR / name
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
    return str(path)

def load_json(name: str) -> Dict:
    path = ARTIFACTS_DIR / name
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
