import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "benchmark"))

from entity_shape import entity_shape  # noqa: E402
from model_split import model_split_of  # noqa: E402
from prepare_dataset import make_disjoint, prepare_dataset  # noqa: E402
from text_metrics import contains, context_kept, partly_contains, rate_ci  # noqa: E402


def write(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def rec(i, text):
    return {"id": f"sample_{i}", "original_text": text, "anonymized_text": text, "entities": []}


def check_splits(folder):
    r = subprocess.run([sys.executable, str(ROOT / "benchmark/check_split_integrity.py"), "--data", str(folder), "--strict"],
                       capture_output=True, text=True)
    return r.returncode, r.stdout


def test_records_without_entry_id_are_not_a_collision(tmp_path):
    """The checker read `entry_id`, the files say `id`: None matched None."""
    for i, name in enumerate(("train", "validation", "test")):
        write(tmp_path / f"{name}.jsonl", [rec(i, f"text {i}")])
    code, out = check_splits(tmp_path)
    assert code == 0, out


def test_a_shared_id_or_text_is_reported(tmp_path):
    for i, name in enumerate(("train", "validation", "test")):
        write(tmp_path / f"{name}.jsonl", [rec(7, f"text {i}")])
    assert check_splits(tmp_path)[0] == 1
    for i, name in enumerate(("train", "validation", "test")):
        write(tmp_path / f"{name}.jsonl", [rec(i, "Same  TEXT" if i else "same text")])
    assert check_splits(tmp_path)[0] == 1


def test_make_disjoint_leaves_the_frozen_test_split_alone():
    test = [rec(1, "a"), rec(2, "a")]
    train, val, out = make_disjoint([rec(3, "A"), rec(4, "b"), rec(5, "c"), rec(6, "c")], [rec(7, "b"), rec(8, "a")], test)
    assert out == test
    assert [r["id"] for r in val] == ["sample_7"]
    assert [r["id"] for r in train] == ["sample_5"]


def test_prepared_splits_are_disjoint(tmp_path):
    prepare_dataset(output_dir=str(tmp_path))
    code, out = check_splits(tmp_path)
    assert code == 0, out
    assert sum(1 for _ in open(tmp_path / "test.jsonl", encoding="utf-8")) == 3600


def test_rebuilt_training_split_matches_the_logged_sizes():
    """The training log in Seq2Seq_model reports 11,699 test rows."""
    sizes = {}
    for v in model_split_of().values():
        sizes[v] = sizes.get(v, 0) + 1
    assert sizes["test"] == 11699
    assert sizes == {"train": 93592, "validation": 11699, "test": 11699, "filtered": 3343}


def test_whole_and_partial_matches():
    assert contains("Ann", "met ann.") and not contains("Ann", "Annex")
    assert not contains("", "anything")
    assert partly_contains("Port Renfrew", "in Renfrew today")
    assert not partly_contains("Port Renfrew", "in Port Renfrew")
    assert not partly_contains("Renfrew", "in Port")


def test_context_kept_separates_a_rewrite_from_gibberish():
    original, ents = "Please call Ann Lee about the invoice", ["Ann Lee"]
    assert context_kept(original, ents, "Please call Bob Ray about the invoice") == 1
    assert context_kept(original, ents, "scri scri scri") == 0
    assert context_kept("Ann Lee", ents, "Bob") is None


def test_interval_contains_the_rate_and_ignores_empty_records():
    rate, low, high = rate_ci([1, 0, 0, 1] * 50, [2, 2, 0, 4] * 50)
    assert rate == 25 and low < rate < high


def test_entity_shapes():
    for text, shape in {"Mr.": "title", "Female": "gender", "28": "small number", "a@b.co": "email", "10:17": "time",
                        "21/08/1946": "date", "4th August 1942": "date", "805 099 8045": "phone, ID or code", "Ann": "word",
                        "Ann Lee": "phrase"}.items():
        assert entity_shape(text) == shape, text


def test_a_retrain_can_use_the_benchmark_split(tmp_path):
    from model_split import _load_data_preparation
    for i, name in enumerate(("train", "validation", "test")):
        write(tmp_path / f"{name}.jsonl", [{**rec(i, f"text {i}"), "anonymized_text": "changed"}, rec(9, "unchanged")])
    _load_data_preparation().prepare_from_benchmark(str(tmp_path), str(tmp_path / "out"))
    rows = [json.loads(line) for line in open(tmp_path / "out" / "val.jsonl")]
    assert [r["original_text"] for r in rows] == ["text 1"]


def test_training_reads_the_dataset_that_is_in_the_repository():
    from model_split import _load_data_preparation
    assert Path(_load_data_preparation().DATASET_PATH).is_file()
