"""The fast paths in run_experiment.py must equal the slow, obvious versions."""
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "adaptive_attack"))
import run_experiment as R  # noqa: E402


@pytest.fixture
def setup():
    torch.manual_seed(0)
    a, b = R.Rewriter(500, d=32, heads=2).eval(), R.Rewriter(500, d=32, heads=2).eval()
    src, anon, back = (torch.randint(3, 500, (6, n)) for n in (14, 11, 13))
    src[3:, 9:] = R.PAD
    anon[2:, 8:] = R.PAD
    back[4:, 7:] = R.PAD
    anon[:, 4] = src[:, 2]      # something to copy
    back[:, 3] = anon[:, 4]
    anon[:, 0] = back[:, 0] = R.BOS
    return a, b, src, anon, back


def test_training_loss(setup):
    m, _, src, y, _ = setup
    assert torch.allclose(m.target_loss(src, src != 0, y), R.loss_of(m(src, src != 0, y[:, :-1]), y[:, 1:]))


def test_inversion_loss_and_its_gradient(setup):
    victim, inverter, src, anon, back = setup
    fast = inverter.inversion_loss(victim, src, anon, back)
    soft = victim(src, src != 0, anon[:, :-1]).exp()
    slow = R.loss_of(inverter(soft, anon[:, 1:] != 0, back[:, :-1]), back[:, 1:])
    assert torch.allclose(fast, slow, atol=1e-5)
    g1, g2 = (torch.autograd.grad(x, victim.emb.weight)[0] for x in (fast, slow))
    assert g1.abs().sum() > 0 and torch.allclose(g1, g2, atol=1e-5)


def test_cached_generation(setup):
    m, _, src, y, _ = setup
    with torch.no_grad():
        full, step = m.decode(y, m.encode(src, src != 0), src, src != 0), m.decode_steps(src, src != 0)
        cached = torch.stack([step(y[:, i]) for i in range(y.size(1))], 1)
    assert torch.allclose(full, cached, atol=1e-4)


def test_probe_names_are_not_whole_tokens():
    """The attacker's data must not shape the anonymizer's vocabulary."""
    data = {"victim_train": [{"orig": f"call Ann about item {i}", "ref": f"call Eve about item {i}"} for i in range(200)],
            "attack_train": [{"orig": "call Zornitsa today"}] * 500}
    tok = R.victim_tokenizer(data, 400)
    assert len(tok.encode("Ann").ids) == 1
    assert len(tok.encode("Zornitsa").ids) > 3


def test_no_sentence_or_held_out_name_is_shared():
    import argparse
    d = R.build_data(argparse.Namespace(seed=0, max_chars=200, victim_n=3000, attack_n=1000, test=200))
    seen, new = ({r["ents"][0] for r in d[k]} for k in ("test_seen_names", "test_new_names"))
    assert not seen & new
    trained = " ".join(r["orig"] for k in ("victim_train", "attack_train") for r in d[k])
    assert not any(n in trained for n in new)


def test_blanking_removes_every_entity():
    assert R.blank({"orig": "Ann Lee and Ann in Oslo", "ents": ["Ann Lee"], "all_ents": ["Ann", "Ann Lee", "Oslo"]}) == "[X] and [X] in [X]"


def test_lookup_attack_finds_a_fixed_mapping_and_nothing_in_a_constant_one():
    pairs = [("Ann", "Eve"), ("Bob", "Tom"), ("Cid", "Max")] * 10
    rows = [{"orig": f"{n} left", "ents": [n], "all_ents": [n]} for n, _ in pairs]
    assert R.lookup_attack(rows, [f"{s} left" for _, s in pairs], rows, [f"{s} left" for _, s in pairs]) == (100, 33.33)
    assert R.lookup_attack(rows, ["Eve left"] * 30, rows, ["Eve left"] * 30) == (33.33, 33.33)


def test_entity_bits_count_only_entity_tokens():
    import argparse
    rows = [{"orig": "call Ann now", "ents": ["Ann"]}, {"orig": "call now", "ents": ["Ann"]}]
    P = R.Pairs(R.make_tokenizer(["call Ann now"] * 50, 300), "cpu")

    class Even(torch.nn.Module):            # one bit for every token
        def target_nll(self, src, keep, y):
            return torch.full(y[:, 1:].shape, 0.6931)
    bits = R.entity_bits(argparse.Namespace(gen_bs=4), P, Even(), ["x", "x"], rows)
    assert bits[0] == pytest.approx(len(P.tok.encode("Ann").ids), abs=1e-3) and bits[1] == 0
