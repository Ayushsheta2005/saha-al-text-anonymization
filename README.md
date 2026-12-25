# Privacy-Preserving Text Anonymization: Seq2Seq Rewriting vs Mask-and-Fill

Two ways to replace personal information in English text with realistic substitutes, and an attack
that tries to undo them:

- **Seq2Seq rewriting**: five small models (BART-base, DistilBART, T5-small, Flan-T5-small, T5-efficient-tiny)
  fine-tuned to rewrite the whole sentence.
- **Mask-and-fill**: an NER model masks the entities, a second model fills the gaps.
- **Model inversion**: a BART inverter trained on `(anonymized, original)` pairs, and adversarial training against it.

**SAHA-AL** is the dataset and benchmark inside the project: 120,333 sentence pairs with a frozen
3,600-row test split. The full write-up is [report.pdf](report.pdf). Some of its numbers did not
survive a later audit; [docs/ANALYSIS.md](docs/ANALYSIS.md) lists which, and why. This README uses
the audited ones.

## Results

### Leakage: BART is level with the reference text

Rescored from the committed predictions with `python benchmark/rescore.py`
([full table](benchmark/results/leaderboard.md)). ELR is the share of the 9,271 gold entities still
present whole in the output.

| System | ELR, % (95% interval) | Non-PII words kept, % |
|---|---|---|
| **BART-base** | **0.93** (0.72–1.18) | 99.9 |
| Flan-T5-small | 0.99 (0.79–1.22) | 99.8 |
| DistilBART | 1.23 (1.01–1.46) | 99.9 |
| T5-small | 1.54 (1.28–1.82) | 99.9 |
| T5-efficient-tiny | 4.14 (3.71–4.55) | 99.6 |
| *Reference text* | 0.85 (0.67–1.05) | 99.7 |
| *Another row's reference* | 0.05 (0.01–0.11) | 10.2 |

- The top models cannot be separated from each other or from the reference. What still leaks is
  mostly titles, genders and small numbers, which often stay the same on purpose.
- ELR alone is easy to win: unrelated text scores 0.05%. Read it next to the words kept.
- Earlier runs of non-neural baselines reported 33.86% for Presidio, 26.70% for spaCy + Faker and 83.49% for
  regex + Faker. Their predictions were not saved, so those three are not rechecked.
- **Most test rows were not new to the models.** They were trained on a different shuffle of the same
  file, so 2,766 of the 3,600 rows were in their training set. BART scores 0.89% on those and 1.23%
  (0.54–2.01) on the 360 it never saw. Its training log gives 0.98% on its own 11,699 held-out rows.

### A loss that penalises copying PII

Plain cross-entropy treats a leaked name like any other wrong token. `PIIAwareLoss` in
[train3.py](Seq2Seq_model/train3.py) adds `-log(1 - P(original token))` on entity positions. On the
models' own 11,699 held-out rows (30,133 entities, training logs in `Seq2Seq_model/`):

| Model | Entities leaked, cross-entropy | With the PII-aware loss | ROUGE-L |
|---|---|---|---|
| **BART-base** | 1.62% | **0.98%** | 79.93 → 79.50 |
| Flan-T5-small | 1.96% | 1.10% | 79.31 → 79.06 |
| DistilBART | 2.23% | 1.29% | 56.21 → 54.48 |
| T5-small | 2.43% | 1.51% | 79.02 → 78.47 |
| T5-efficient-tiny | 2.99% | 4.29% | 78.33 → 77.60 |

One training run each. It helped four models and hurt the smallest. The penalty compares tokens at the
same position, so it can miss once a replacement has a different length.

### Attack: about 29% of probe entities recovered

A BART inverter trained on the anonymizer's own outputs recovered 29.2% of probe entities exactly
(1,918 probes; from the report, as the raw outputs are not in the repository). It attacked an earlier
BART checkpoint (1.62% ELR on held-out rows), not the one in the table. Training and test probes
shared the same 150 names, so part of this may be memorised names. New probes are split by name.

### Defence: it beats the attacker it was trained on

Adversarial training cut recovery to 0.42%, but only against the same frozen inverter it had been
trained to fool. On ordinary text the hardened model got worse
([recheck](adversarial_training/results/recheck.md)): 2.63% of entities leak against 0.77% in the
reference, and 4.9% of rows lose more than half of their non-PII words.

### Does the defence survive an attacker who retrains?

Partly. The original test kept the attacker frozen, so `adaptive_attack/` repeats the experiment and
adds a new inverter trained on the hardened model's own output. It is a small replica: 6M-parameter
models trained from scratch on a laptop, one seed ([all results](adaptive_attack/RESULTS.md)).

Bits given away per text, by set of test sentences (95% intervals):

| Test sentences | No defence | Hardened, frozen attacker | Hardened, retrained attacker | Random sampling, retrained attacker |
|---|---|---|---|---|
| Ordinary, every entity | 8.9 (8.1–9.8) | −20.2 (−21.9–−18.6) | 5.1 (4.5–5.7) | 3.6 (3.1–4.1) |
| Probe names the attacker trained on | 0.1 (−0.2–0.3) | −18.7 (−20.1–−17.4) | −0.8 (−1.0–−0.5) | 0.7 (0.5–0.9) |
| Probe names it never saw | 3.2 (2.3–4.1) | −20.2 (−21.5–−18.8) | 1.0 (0.5–1.4) | 2.0 (1.4–2.5) |

*Bits given away* is how much better the attacker predicts the true entities than one that sees them
blanked out. *Random sampling* is the undefended model choosing its substitutes at random instead of
always taking the most likely one.

- **Testing against a frozen attacker is misleading.** On all three sets it does far worse than having no
  hint at all. That collapse is gone once the attacker retrains.
- **Hardening still helps.** A retrained attacker gets less than with no defence on every set: about 57% of
  the signal is left on ordinary sentences and about a third on unseen names. On trained-on names there was no
  measurable signal to begin with.
- **It costs text.** The hardened model keeps 87–89% of the non-PII words, random sampling 96%, no defence 99%.
- **Neither defence wins on privacy.** Sampling gives away less on ordinary sentences, hardening gives away
  less on both sets of probe names. I do not know why the sets disagree.
- Exact recovery of trained-on names is close to chance even with no defence: 3.2%, then 1.8% hardened and
  2.0% sampled, with overlapping intervals. No attacker rebuilt an unseen name. A lookup table from
  substitute to name guesses 8.6% with no defence, 3.2% hardened and 1.0% sampled, where chance is 1.4%.
- The bits and the lookup table were added after seeing how weak exact recovery was. The blanked-out attacker
  sees undamaged context, so words lost by an anonymizer also lower its bits.
- The replica does not reproduce the 29%, and says nothing certain about the real BART checkpoints.

### Mask-and-fill

- On the external Text Anonymization Benchmark, without fine-tuning, DistilRoBERTa + DeBERTa reached 77.7% entity recall
  (BERTScore 93.27). Fine-tuning a RoBERTa masker
  on TAB raised recall from 77.6% to 86.5%, with 13.5% of entities still leaking. A second log for the same masker
  shows 71.1%, and the difference is not explained.
- The reported 76–77% "recovery" against this pipeline counted every word, not entities. Copying the
  anonymized text scores 76% by the same rule, so it is not evidence of an attack. The 0% after
  hardening came from an attacker that returned empty text.

## Run it

Python 3.10 or newer. The first block needs only the standard library, no GPU and no download.

```bash
python benchmark/prepare_dataset.py                       # build the splits
python benchmark/check_split_integrity.py --strict        # no shared id or text
python benchmark/rescore.py                               # leaderboard with intervals
python adversarial_training/recheck_published.py          # recheck the defence results
python benchmark/benchmark_eval.py --no-bert --pred benchmark/predictions/predictions_bart-base-pii.jsonl
```

The attacker experiment and the tests:

```bash
pip install torch transformers tokenizers -r requirements-test.txt
python -m pytest tests
python adaptive_attack/run_experiment.py --stages V0,A0,V1,A1,V0s,A0s
```

Retraining on a split that shares nothing with the benchmark test set:

```bash
cd Seq2Seq_model && python data_preparation.py --from-benchmark
```

The original attack (`model_inversion/`) and defence (`adversarial_training/`) also need the trained
checkpoints, which are not in this repository. Generating new probes needs a `GEMINI_API_KEY`.
`adaptive_attack/bart_gpu.py` repeats the retrained-attacker test on the real BART checkpoints. It
needs a GPU and has **not been run**.

## Limitations

- **No entity types.** All 305,024 entities are labelled `UNKNOWN`, so per-type leakage is only
  available by the rough form of the string. The sources come from AI4Privacy, whose types could be joined back.
- **How the references were written is not documented well enough.** One note says they were annotated by
  hand, a config says "LLM-synthesised + reviewed", and made-up names such as "Vance" recur in thousands of
  rows. The annotation tool is here but its records are not, so no agreement score is claimed.
- **BERTScore compares the output with the original text**, so changing less scores higher.
- **ELR misses partial leaks.** 3.5% of multi-word entities keep a word in BART's output (1.6% in the reference).
- **The defence evaluators were fixed but not rerun** on the real checkpoints.
- English only.

## Layout

```
benchmark/                               SAHA-AL: data, splits, predictions, scoring
Seq2Seq_model/                           the five rewriting models
pipeline_maskfill/                       NER masker + filler
model_inversion/                         the attack on BART
model_inversion_on_pipeline_maskfill/    the attack on the pipeline
adversarial_training*/                   hardening for both
adaptive_attack/                         the attacker that retrains
tab-finetuning/                          transfer to the Text Anonymization Benchmark
saha_al/                                 annotation tool and augmentation
docs/ANALYSIS.md                         audit: what was wrong and what changed
```

## References

- Pilán et al., *The Text Anonymization Benchmark (TAB)* (2022)
- Microsoft Presidio
- Carlini et al., *Extracting Training Data from Large Language Models* (2021)
- Song & Raghunathan, *Information Leakage in Embedding Models* (2020)
