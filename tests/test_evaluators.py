import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "model_inversion"), str(ROOT / "adversarial_training")]

from probe_split import probe_split  # noqa: E402


def test_one_name_never_lands_on_both_sides():
    assert len({probe_split(n, f"group {i}", f"sentence {i}", eval_fraction=0.15) for i in range(50) for n in ("Ann Lee", " ann lee ")}) == 1


def test_paraphrases_without_a_name_stay_together():
    assert len({probe_split(None, "group 7", f"sentence {i}", eval_fraction=0.5) for i in range(50)}) == 1


def test_about_the_right_share_is_held_out():
    held = sum(probe_split(f"name {i}", eval_fraction=0.15) == "eval" for i in range(4000))
    assert 0.13 < held / 4000 < 0.17


def test_attack_config_loads_without_a_gemini_key(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delitem(sys.modules, "config", raising=False)
    monkeypatch.syspath_prepend(str(ROOT / "model_inversion"))
    import config
    assert len({p["name"] for p in config.PROBE_NAMES}) == 150
    monkeypatch.delitem(sys.modules, "config")


def test_missing_or_wrong_weights_stop_the_evaluation(tmp_path):
    torch = pytest.importorskip("torch")
    from checkpoints_io import load_weights
    model = torch.nn.Linear(2, 2)
    with pytest.raises(FileNotFoundError):
        load_weights(model, str(tmp_path / "none.pt"), torch)
    torch.save({"model_state_dict": {"module.weight": torch.ones(2, 2)}}, tmp_path / "half.pt")
    with pytest.raises(RuntimeError, match="bias"):
        load_weights(model, str(tmp_path / "half.pt"), torch)
    torch.save({"model_state_dict": {"module.weight": torch.ones(2, 2), "module.bias": torch.zeros(2)}}, tmp_path / "ok.pt")
    load_weights(model, str(tmp_path / "ok.pt"), torch)
    assert model.weight.sum() == 4
