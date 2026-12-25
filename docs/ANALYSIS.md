# Audit of the project

Every number in the first README was checked against the committed code, data and logs, and the findings
were then checked again independently. This lists what was wrong, what could have been done better, and
what changed. The report (`report.pdf`) is left as submitted.

## Old claims against what the files show

| Old claim | What the files show | Now |
|---|---|---|
| BART leaks 0.93% of entities | Reproduces. The reference text itself leaks 0.85%, and the 95% intervals overlap | "Level with the reference" |
| Frozen test split, zero contamination | 2,766 of 3,600 test rows were in the models' training set. ELR 0.89% on those, 1.23% (0.54–2.01) on the 360 unseen | Reported separately, and a clean split for retraining |
| 21 entity types | All 305,024 entities are `UNKNOWN` | Withdrawn |
| κ = 0.83, 87.4%, four annotators, 60 days | No annotation records in the repository | Withdrawn until shown |
| Gold and augmented rows, linked by `source_id` | 120,333 unique ids, empty metadata, no such field. "Gold" is the first 36,000 lines | Withdrawn |
| About 30% of PII recovered from the 0.93% model | 29.2% of probe entities, from an earlier checkpoint (1.62% ELR). Same 150 names in training and test | Stated with both facts |
| 20,000 probes | The generator is configured for 40,000 | Only the 1,918 evaluation probes are quoted |
| Hardening cuts recovery by 98.6% | Against the frozen inverter it was trained to fool. The "before" value was typed into the script as 0.30. In a small replica that collapse disappears when the attacker retrains, though hardening still gives away less than no defence | Shown as a result against that attacker only |
| Utility is preserved | Entities leaked 2.63% (reference 0.77%). 4.9% of rows lose over half of their non-PII words (reference 0.06%). The report itself mentions garbled output | Stated as a cost |
| Partial recovery 0.21%, exact 0.42% | Impossible: an exact hit is also partial. `elif` skipped exact hits | Fixed |
| "Edge cases 4× more vulnerable" | About 3 hits in 186 probes | Dropped |
| BLEU rose from 58.10 to 61.49 | Two different definitions of BLEU, and the "before" row is a different model | Dropped |
| Pipeline: 76.8% recovered | Counts every word over two letters. Copying the text scores about 76% | Not used as evidence |
| Pipeline after hardening: 0% | The attacker returned empty text in all 20 published samples. Its tokenizer files were missing from the model repository in the training log, which is the likely cause | Withdrawn. The evaluator now stops on this |
| BERTScore measures closeness to the reference | It compares with the original text | Description fixed |
| TAB: 77.7% recall for the best model | That is DistilRoBERTa + DeBERTa, not BART | Attributed correctly |

## A result the first README left out

The PII-aware loss (`Seq2Seq_model/train3.py`) cut BART's leakage from 1.62% to 0.98% of 30,133 entities on rows
the model had never seen, for 0.4 points of ROUGE-L. Four of five models improved. The smallest got worse (2.99% to
4.29%). It is one run per model, and the penalty looks at the original token in the same position, so it misses
once a replacement changes the length. Both logs are committed.

## Bugs fixed

- `Seq2Seq_model/config.py` pointed at a dataset path that is not in the repository.

- `check_split_integrity.py` read `entry_id`, the files say `id`, so it reported a collision of `None` with `None`.
- `prepare_dataset.py` shared 14 texts between splits. Now none, with the test file unchanged byte for byte.
- `evaluate_adv.py` carried on with untrained weights if the attacker's checkpoint was missing. It now stops,
  measures before and after on the same rows, and reports leakage per entity as the benchmark does.
- `evaluate_both.py` loads BART's own tokenizer, counts entities, prints the copy baseline and rejects an attacker that returns nothing.
- `model_inversion/config.py` refused to load without a Gemini key even when nothing was being generated.
- New probes are split by name, so no name is on both sides.
- `benchmark_eval.py` prints a confidence interval. `rescore.py` adds the controls.

The two defence evaluators were run end to end on a tiny random model to check the code. They were **not**
rerun on the real checkpoints.

## New experiment: does the defence survive an attacker who retrains?

Partly. The original test kept the attacker frozen, so `adaptive_attack/` repeats the experiment and
adds a new inverter trained on the hardened model's own output. It is a small replica: 6M-parameter
models trained from scratch on a laptop, one seed ([all results](../adaptive_attack/RESULTS.md)).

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

A first run of this experiment was thrown away. The tokenizer had been built from the attacker's data too, so
the probe names became whole tokens the anonymizer had never trained on, and it copied 76% of them. The fix has a test.

## What would have made the project stronger

1. **One split for everything**, fixed before any training. This is now a one-line command.
2. **Controls from day one**: the reference text, copying the input, and unrelated text. They would have shown at
   once that 0.93% is level with the reference, and that 76% recovery is about what copying scores.
3. **A retrained attacker** as the test of any defence, and random sampling as a simple defence to compare it with.
4. **Real entity types**, by joining the sources back to AI4Privacy. That gives leakage per type.
5. **A better privacy test than string matching.** ELR misses partial names and anything inferred from context.
6. **Saved predictions for every system**, including Presidio, spaCy and regex.

## Still needs a GPU or a download

- The retrained attacker on the real BART checkpoints: `adaptive_attack/bart_gpu.py`, written and tested on a tiny model, **not run**.
- Retraining the five models on the clean split.
- Rerunning Presidio and spaCy, BERTScore, and the join with AI4Privacy.
