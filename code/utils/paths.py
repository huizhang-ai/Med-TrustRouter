"""Paths shared by dataset preparation and experiment runners."""

import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = ROOT / "data"
SETTINGS = json.loads((DATA_ROOT / "splits/settings.json").read_text(encoding="utf-8"))
ITEMS_DIR = Path(os.environ.get("MED_TRUSTROUTER_ITEMS", str(ROOT / "runs/items")))
DATASET_PATHS = {setting: ITEMS_DIR / f"{setting}.jsonl" for setting in SETTINGS}


def prompt_text(group, name):
    return (ROOT / "prompts" / group / f"{name}.txt").read_text(encoding="utf-8").removesuffix("\n")
