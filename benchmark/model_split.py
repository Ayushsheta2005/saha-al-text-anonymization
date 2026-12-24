"""Which rows of the frozen test split had the published models already seen?

The five seq2seq models were trained on the split made by
Seq2Seq_model/data_preparation.py, which is a different shuffle of the same
file. That script is deterministic, so membership can be rebuilt exactly.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATASET = ROOT / "benchmark" / "anonymized_dataset_final.jsonl"


def _load_data_preparation():
    """Import the training script's own splitter with its own `config` module."""
    folder = ROOT / "Seq2Seq_model"
    saved = sys.modules.pop("config", None)
    sys.path.insert(0, str(folder))
    try:
        spec = importlib.util.spec_from_file_location("seq2seq_data_preparation", folder / "data_preparation.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        sys.path.remove(str(folder))
        sys.modules.pop("config", None)
        if saved is not None:
            sys.modules["config"] = saved


def model_split_of(dataset: Path = DATASET) -> dict[str, str]:
    """benchmark id -> train | validation | test | filtered."""
    dp = _load_data_preparation()
    rows = dp.load_dataset(str(dataset))
    parts = dp.split_dataset(rows, dp.TRAIN_RATIO, dp.VAL_RATIO, dp.TEST_RATIO, dp.RANDOM_SEED)
    out = {f"sample_{r['entry_id']:05d}": name for name, part in zip(("train", "validation", "test"), parts) for r in part}
    with open(dataset, encoding="utf-8") as f:
        for idx, line in enumerate(f):
            out.setdefault(f"sample_{json.loads(line).get('entry_id', idx):05d}", "filtered")
    return out
