# Privacy-Preserving Text Anonymization: Seq2Seq Rewriting vs Mask-and-Fill

Replace the personal details in a sentence with realistic fake ones, then try to get the real ones back.

| | |
|---|---|
| Original | `09:01:34 Jakeline: Reminding everyone to submit 96362-93741 for tax purposes.` |
| BART-base output | `10:30:00 Chloe: Reminding everyone to submit 98765-43210 for tax purposes.` |

The project has three parts: models that anonymize text, an attack that tries to undo them, and defences
against that attack. **SAHA-AL** is the dataset and benchmark they share: 120,333 sentence pairs with a frozen
3,600-row test set.

```mermaid
flowchart LR
    O[Original text] --> S[Seq2seq rewriter<br/>BART, T5]
    O --> M[Mask-and-fill<br/>NER + filler]
    S --> A[Anonymized text]
    M --> A
    A --> I[Inversion attacker]
    I --> G[Guess at the original]
    I -. adversarial training .-> S
```

## What I found

1. **The best rewriter leaks about as much as its own reference text.** BART-base leaves 0.93% of entities
   in its output, the reference 0.85%, and the intervals overlap.
2. **Penalising copied PII works.** A custom loss cut BART's leakage from 1.62% to 0.98% on 11,699 held-out rows.
3. **Removing the string does not remove the information.** An attacker trained on the model's own outputs
   recovered about 29% of probed entities.
4. **A defence tested on a fixed attacker looks far better than it is.** Adversarial training cut recovery to
   0.42%. In a small replica that near-total protection was gone once the attacker retrained, though hardening still
   gave away less than no defence.

The original write-up is [report.pdf](report.pdf). I later audited every number in it and in the first README.
Some did not hold up; [docs/ANALYSIS.md](docs/ANALYSIS.md) lists them with the reasons. This page uses the audited numbers.

## Anonymizing

### Leaderboard

ELR (entity leakage rate) is the share of the 9,271 gold entities still present whole in the output. Lower is better.
Percentages, with 95% intervals from resampling rows ([full table](benchmark/results/leaderboard.md)).

| System | ELR, all 3,600 rows | ELR, 360 rows new to the model | Non-PII words kept |
|---|---|---|---|
| **BART-base** | **0.93** (0.72–1.18) | 1.23 (0.54–2.01) | 99.9 |
| Flan-T5-small | 0.99 (0.79–1.22) | 0.62 (0.20–1.11) | 99.8 |
| DistilBART | 1.23 (1.01–1.46) | 1.03 (0.42–1.66) | 99.9 |
| T5-small | 1.54 (1.28–1.82) | 1.03 (0.40–1.70) | 99.9 |
| T5-efficient-tiny | 4.14 (3.71–4.55) | 3.29 (2.16–4.53) | 99.6 |
| *Reference text* | 0.85 (0.67–1.05) | | 99.7 |
| *Another row's reference* | 0.05 (0.01–0.11) | | 10.2 |

- **Most test rows were not new.** The models were trained on a different shuffle of the same file, so 2,766 of
  the 3,600 rows were in their training set. The middle column is the fair one, but it is small, and there
  only T5-efficient-tiny stands apart.
- **ELR alone is easy to win.** Unrelated text scores 0.05%, so read it next to the words kept.
- **What still leaks from BART** is mostly single words, small numbers, genders and titles.

### A loss that penalises copying

Plain cross-entropy treats a leaked name like any other wrong token. `PIIAwareLoss` in
[train3.py](Seq2Seq_model/train3.py) changes the loss on entity positions to

```
0.3 · label-smoothed cross-entropy  +  2.0 · −log(1 − P(original token))
```

Share of 30,133 entities leaked on each model's own 11,699 held-out rows, from the committed training logs:

| Model | Cross-entropy | PII-aware loss | ROUGE-L |
|---|---|---|---|
| **BART-base** | 1.62% | **0.98%** | 79.93 → 79.50 |
| Flan-T5-small | 1.96% | 1.10% | 79.31 → 79.06 |
| DistilBART | 2.23% | 1.29% | 56.21 → 54.48 |
| T5-small | 2.43% | 1.51% | 79.02 → 78.47 |
| T5-efficient-tiny | 2.99% | 4.29% | 78.33 → 77.60 |

It helped four models and hurt the smallest, with one training run each. The penalty compares tokens at the same
position, so it can miss once a replacement has a different length.

### Mask-and-fill

An NER model masks the entities and a second model fills the gaps. On the external Text Anonymization Benchmark (TAB):

| Setup | Entity recall |
|---|---|
| DistilRoBERTa + DeBERTa, no fine-tuning | 77.7% |
| RoBERTa masker, before fine-tuning on TAB | 77.6% |
| RoBERTa masker, after fine-tuning on TAB | 86.5% |

That still leaves 13.5% of entities in the text. A second log for the fine-tuned masker shows 71.1%, and the
difference is not explained.

## Attacking

A BART inverter trained on `(anonymized, original)` pairs recovered **29.2% of probe entities exactly** (1,918 probes).
Three things to know about that number:

- It comes from the report. The raw outputs are not in this repository.
- It attacked an earlier BART checkpoint (1.62% leakage), not the one on the leaderboard.
- Training and test probes shared the same 150 names, so part of it may be memorised names. The code now splits
  new probes by name.

The attack on mask-and-fill is not evidence either way. Its published 76–77% "recovery" counts every word, and simply
copying anonymized text scores about 76% by that rule. Its 0% after hardening came from an attacker that returned empty text.

## Defending

### Against the attacker it was trained on

Adversarial training cut recovery from BART to **0.42%**, but only against the same frozen inverter it had been trained to
fool. It cost quality on ordinary text ([recheck](adversarial_training/results/recheck.md)):

| Validation rows | Entities leaked | Rows losing over half of their non-PII words |
|---|---|---|
| Reference text | 0.77% | 0.06% |
| Hardened BART | 2.63% | 4.90% |

### Against an attacker that retrains

A real attacker would train again on the new outputs, so `adaptive_attack/` tests that. It is a **small replica**: 6M-parameter
models trained from scratch on a laptop, one seed ([all results](adaptive_attack/RESULTS.md)).

*Bits given away* is how much better the attacker predicts the true entities than one that sees them blanked out.
Lower is more private. Below zero, the text misled it.

| Bits given away per text, by test sentences | No defence | Hardened, frozen attacker | Hardened, retrained attacker | Random sampling, retrained attacker |
|---|---|---|---|---|
| Ordinary sentences, every entity | 8.9 (8.1–9.8) | −20.2 (−21.9–−18.6) | 5.1 (4.5–5.7) | **3.6** (3.1–4.1) |
| Probe names the attacker trained on | 0.1 (−0.2–0.3) | −18.7 (−20.1–−17.4) | **−0.8** (−1.0–−0.5) | 0.7 (0.5–0.9) |
| Probe names it never saw | 3.2 (2.3–4.1) | −20.2 (−21.5–−18.8) | **1.0** (0.5–1.4) | 2.0 (1.4–2.5) |
| *Non-PII words kept, across the three sets* | 99% | 87–89% | 87–89% | 96% |

*Random sampling* is the undefended model picking its substitutes at random instead of always taking the most likely one.

- **The frozen test is misleading.** On all three sets the frozen attacker does far worse than one with no hint at all. That collapse
  is gone once it retrains.
- **Hardening still helps.** The retrained attacker gets about 57% of the signal on ordinary sentences and about a third on
  unseen names. On trained-on names there was no measurable signal to begin with.
- **Neither defence wins on privacy.** Sampling gives away less on ordinary sentences, hardening on both sets of probe names.
  I do not know why they disagree. Sampling keeps more of the text.

Read this with care. Exact recovery of trained-on names was close to chance even with no defence (3.2%, against 1.8% hardened and 2.0%
sampled), no attacker rebuilt an unseen name, and I added the bits measure after seeing that. The blanked-out attacker sees
undamaged context, so words lost by an anonymizer also lower its bits. The replica does not reproduce the 29% and says nothing
certain about the real BART checkpoints.

## Run it

Python 3.10 or newer. **No GPU, no download, standard library only:**

```bash
python benchmark/prepare_dataset.py                       # build the splits
python benchmark/check_split_integrity.py --strict        # no shared id or text
python benchmark/rescore.py                               # leaderboard with intervals
python adversarial_training/recheck_published.py          # recheck the defence results
```

Score your own model from a JSONL file with `id` and `anonymized_text`:

```bash
python benchmark/benchmark_eval.py --no-bert --pred benchmark/predictions/predictions_bart-base-pii.jsonl
```

**Tests and the retrained-attacker experiment** (about an hour on an Apple M5):

```bash
pip install torch transformers tokenizers -r requirements-test.txt
python -m pytest tests
python adaptive_attack/run_experiment.py --stages V0,A0,V1,A1,V0s,A0s
```

**Retraining** the rewriters starts from a split that shares nothing with the benchmark test set:

```bash
cd Seq2Seq_model && python data_preparation.py --from-benchmark
```

### What you can reproduce from this repository

| Result | From a clone? |
|---|---|
| Leaderboard, seen and unseen rows | Yes, from the committed predictions |
| Cost of hardening on ordinary text | Yes, from the committed outputs |
| Retrained attacker, small replica | Yes, by training it |
| PII-aware loss | Logs only. Retraining needs a GPU |
| 29.2% attack, 0.42% defence | No. The checkpoints and raw outputs are not here |
| Retrained attacker on the real BART | **Not run.** [bart_gpu.py](adaptive_attack/bart_gpu.py) is ready and needs a GPU |

Generating new probes needs a `GEMINI_API_KEY`.

## Limitations

- **No entity types.** All 305,024 entities are labelled `UNKNOWN`, so leakage per type is only a guess from the form of
  the string. The sources come from AI4Privacy, whose types could be joined back.
- **It is unclear how the references were written.** One note says by hand, a config says "LLM-synthesised + reviewed", and
  made-up names such as "Vance" recur in thousands of rows. The annotation tool is here but its records are not, so
  no agreement score is claimed.
- **ELR misses partial leaks.** 3.5% of multi-word entities keep a word in BART's output (1.6% in the reference).
- **BERTScore compares the output with the original text**, so changing less scores higher.
- **Three baselines are not rechecked.** Presidio (33.86%), spaCy + Faker (26.70%) and regex + Faker (83.49%) come from
  earlier runs whose predictions were not saved.
- **The repaired defence evaluators have not been rerun** on the real checkpoints.
- English only.

## Layout

```
benchmark/                               SAHA-AL: data, predictions, scoring
saha_al/                                 annotation tool and augmentation
Seq2Seq_model/                           the five rewriting models
pipeline_maskfill/                       NER masker + filler
tab-finetuning/                          transfer to the Text Anonymization Benchmark
model_inversion/                         the attack on BART
model_inversion_on_pipeline_maskfill/    the attack on the pipeline
adversarial_training/                    hardening BART
adversarial_training_pipeline_maskfill/  hardening the pipeline
adaptive_attack/                         the attacker that retrains
tests/                                   32 tests, no download needed
docs/ANALYSIS.md                         audit: what was wrong and what changed
```

## References

- Pilán et al., *The Text Anonymization Benchmark (TAB)* (2022)
- Microsoft Presidio
- Carlini et al., *Extracting Training Data from Large Language Models* (2021)
- Song & Raghunathan, *Information Leakage in Embedding Models* (2020)
