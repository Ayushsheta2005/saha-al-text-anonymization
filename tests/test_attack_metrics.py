import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "adaptive_attack"))

from attack_metrics import copy_attack, probe_recovery, recovery, recovery_counts  # noqa: E402


def test_a_leaked_entity_is_not_credited_to_the_inverter():
    ents = ["Ann Lee", "Oslo", "42"]
    assert recovery_counts(ents, "Bob Ray in Oslo, 17", "Ann Lee in Oslo, 17") == (3, 2, 1, 1)


def test_copying_the_input_rebuilds_nothing():
    records = [(["Ann"], "Bob went"), (["Oslo"], "to Oslo")]
    r = copy_attack(records, samples=50)
    assert r["recovered"] == r["leaked"] == 50 and r["rebuilt"] == 0


def test_an_empty_guess_recovers_nothing():
    assert recovery([(["Ann"], "Bob")], [""], samples=10)["recovered"] == 0


def test_partial_recovery_includes_exact_hits():
    """The first evaluators used `elif`, so partial (0.0021) came out below
    exact (0.0042). Any exact hit is also a partial one."""
    r = probe_recovery(["Ann Lee is here", "Ann is here", "nobody"], ["Ann Lee"] * 3)
    assert r == {"exact": 0.3333, "partial": 0.6667, "total": 3}


def test_records_without_a_probe_are_not_counted():
    assert probe_recovery(["x"], [""]) == {"exact": 0.0, "partial": 0.0, "total": 0}
