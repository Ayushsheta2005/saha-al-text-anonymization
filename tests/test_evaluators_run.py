"""Run the two defence evaluators end to end on a tiny random BART. This checks
the plumbing only: the real checkpoints are not in the repository."""
import importlib
import json
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
ROOT = Path(__file__).resolve().parent.parent
ROWS = [{"original": f"Ann Lee met Bob in room {i}", "anonymized": f"Eve Ray met Tom in room {i}", "probe_entity": "Ann Lee",
         "strategy": "S1", "name_rarity": "common", "entity_type": "NAME", "entity_texts": ["Ann Lee", "Bob"],
         "masked_mlm": "[MASK] met [MASK]", "masked_s2s": "[NAME] met [NAME]"} for i in range(5)]


def load(monkeypatch, folder, name, argv=()):
    for m in ("config", "dataset", name):
        monkeypatch.delitem(sys.modules, m, raising=False)
    monkeypatch.syspath_prepend(str(ROOT / folder))
    monkeypatch.setattr(sys, "argv", [name, *argv])
    module = importlib.import_module(name)
    for m in ("config", "dataset", name):
        monkeypatch.delitem(sys.modules, m, raising=False)
    return module


@pytest.fixture
def tiny_bart(tmp_path):
    from tokenizers import Tokenizer, models, pre_tokenizers, processors
    words = ["<s>", "<pad>", "</s>", "<unk>"] + sorted({w for r in ROWS for k in ("original", "anonymized") for w in r[k].split()})
    t = Tokenizer(models.WordLevel({w: i for i, w in enumerate(words)}, unk_token="<unk>"))
    t.pre_tokenizer = pre_tokenizers.Whitespace()
    # like BART's own tokenizer, so an empty text is still two tokens
    t.post_processor = processors.TemplateProcessing(single="<s> $A </s>", special_tokens=[("<s>", 0), ("</s>", 2)])
    transformers.PreTrainedTokenizerFast(tokenizer_object=t, bos_token="<s>", pad_token="<pad>", eos_token="</s>", unk_token="<unk>").save_pretrained(tmp_path / "bart")
    model = transformers.BartForConditionalGeneration(transformers.BartConfig(
        vocab_size=len(words), d_model=16, encoder_layers=1, decoder_layers=1, encoder_attention_heads=2, decoder_attention_heads=2,
        encoder_ffn_dim=16, decoder_ffn_dim=16, max_position_embeddings=600, pad_token_id=1, bos_token_id=0, eos_token_id=2, decoder_start_token_id=2))
    model.save_pretrained(tmp_path / "bart")
    torch.save({"model_state_dict": model.state_dict()}, tmp_path / "w.pt")
    (tmp_path / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in ROWS))
    return tmp_path


def test_hardening_report_measures_before_and_after(monkeypatch, tiny_bart):
    ev = load(monkeypatch, "adversarial_training", "evaluate_adv")
    for k in ("VICTIM_MODEL_NAME", "INVERTER_MODEL_NAME"):
        monkeypatch.setattr(ev, k, str(tiny_bart / "bart"))
    for k in ("ADV_BEST_MODEL", "VICTIM_CHECKPOINT", "INVERTER_CHECKPOINT"):
        monkeypatch.setattr(ev, k, str(tiny_bart / "w.pt"))
    for k, v in {"ADV_EVAL_FILE": "rows.jsonl", "RESULTS_JSON": "r.json", "RESULTS_TXT": "r.txt"}.items():
        monkeypatch.setattr(ev, k, str(tiny_bart / v))
    monkeypatch.setattr(ev, "NUM_WORKERS", 0)
    ev.main()
    r = json.loads((tiny_bart / "r.json").read_text())
    assert r["adversarial_before"]["n_samples"] == r["adversarial_val"]["n_samples"] == len(ROWS)
    # same weights on both sides, so an honest report shows no change
    assert r["adversarial_before"]["err_exact"] == r["adversarial_val"]["err_exact"]
    monkeypatch.setattr(ev, "INVERTER_CHECKPOINT", str(tiny_bart / "missing.pt"))
    with pytest.raises(FileNotFoundError):
        ev.main()


def test_pipeline_report_rejects_a_silent_attacker(monkeypatch):
    ev = load(monkeypatch, "adversarial_training_pipeline_maskfill", "evaluate_both")
    monkeypatch.setattr(ev, "run_ner_mask", lambda texts, *a: texts)
    monkeypatch.setattr(ev, "run_filler_combo1", lambda texts, *a: ["Eve met Bob"] * len(texts))
    monkeypatch.setattr(ev, "try_bertscore", lambda *a: None)

    def run():
        return ev.evaluate_combo(1, ROWS, None, None, None, None, None, None, None, 2, 1, False, 2)
    monkeypatch.setattr(ev, "run_inverter", lambda texts, *a: ["Ann Lee met Bob"] * len(texts))
    b = run()["part_B"]
    assert (b["ERR"], b["ERR_copy"]) == (1.0, 0.5)
    monkeypatch.setattr(ev, "run_inverter", lambda texts, *a: [""] * len(texts))
    with pytest.raises(RuntimeError, match="broken attacker"):
        run()


def test_gpu_script_runs_on_a_tiny_model(monkeypatch, tiny_bart):
    monkeypatch.syspath_prepend(str(ROOT / "adaptive_attack"))
    import bart_gpu
    names = [f"n{i}" for i in range(30)]
    (tiny_bart / "p.jsonl").write_text("".join(json.dumps({"sentence": f"{n} met Bob", "probe_entity": n}) + "\n" for n in names))
    bart_gpu.main(["--probes", str(tiny_bart / "p.jsonl"), "--victim", str(tiny_bart / "w.pt"), "--base", str(tiny_bart / "bart"),
                   "--out", str(tiny_bart / "o"), "--device", "cpu", "--epochs", "1", "--batch", "8", "--beams", "1", "--max-len", "16"])
    r = json.loads((tiny_bart / "o" / "results.json").read_text())
    assert 0 < r["copy_attack"]["records"] == r["retrained_inverter"]["records"] < 30
