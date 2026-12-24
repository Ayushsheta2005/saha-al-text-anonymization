# SAHA-AL: Text Anonymization, Inversion Attack and Adversarial Training

An NLP research project that trains models to replace personal information in English text with realistic fake values,
then attacks those models to see how much of the original can be recovered, then tries to harden them.

This was a group project. The write-up and its author list are in [`report.pdf`](report.pdf).

**What came out of it**

- **Anonymizer.** A fine-tuned BART-base leaves 0.98% of the original entities in its output on 11,699 held-out records
  (296 of 30,133).
- **Attack.** Low leakage is not the same as privacy. A second model trained only on the anonymizer's input/output pairs
  recovers 29.2% of the entities it is tested on.
- **Defense.** Adversarial training cuts that recovery to 0.42%, but mostly by breaking the anonymizer: on the attack
  prompts it starts to produce garbled text. This is a negative result, explained [below](#3-the-defense-and-why-it-is-a-negative-result).

## How the experiments fit together

```mermaid
flowchart TD
    A["AI4Privacy sentences<br/>with marked PII spans"] --> B["120,333 pairs:<br/>original, rewritten"]
    B --> S1["Approach 1<br/>seq2seq rewriter<br/>5 T5 and BART models"]
    A --> S2["Approach 2<br/>NER masker,<br/>then filler model"]
    S1 --> O["Anonymized text"]
    S2 --> O
    O --> Q["Quality<br/>ELR, BERTScore, CRR-3"]
    O --> T["Transfer to TAB<br/>real court decisions"]
    O --> I["Inverter (BART-base)<br/>anonymized to original"]
    I --> R["ERR<br/>entities recovered"]
    I -->|"adversarial loss"| H["Hardened<br/>anonymizer"]
    H --> R2["Quality and ERR<br/>measured again"]
```

Approach 1 rewrites the whole sentence in one pass. Approach 2 first tags PII spans with a token classifier, masks them,
and lets a second model fill in the blanks. Most of this README is about approach 1; the report covers both.

## 1. The anonymizer

| Metric | Definition in the code | Better |
|---|---|---|
| **ELR** | Entity Leakage Rate: share of gold entity strings still present in the output, matched on word boundaries | lower |
| **BERTScore F1** | Similarity between the output and the *original* text (`distilbert-base-uncased`) | higher |
| **CRR-3** | Share of 3-word sequences containing a capitalised word that survive from the original | lower |

The three pull against each other. Deleting every name wins on ELR and hurts BERTScore; copying the input does the reverse.

Benchmark test split, 3,600 records and 9,271 entities:

| System | ELR | BERTScore F1 | CRR-3 |
|---|---|---|---|
| Regex + Faker | 83.39% | 98.15 | 92.53 |
| Presidio, default settings | 33.77% | 90.04 | 50.33 |
| spaCy + Faker | 26.44% | 91.86 | 40.62 |
| T5-efficient-tiny | 4.14% | 92.57 | 37.06 |
| T5-small | 1.54% | 92.59 | 35.27 |
| DistilBART | 1.23% | 86.34 | 34.69 |
| Flan-T5-small | 0.99% | 92.47 | 34.94 |
| **BART-base** | **0.93%** | **92.74** | 34.62 |

ELR and CRR-3 for the five fine-tuned models can be recomputed from [`benchmark/predictions/`](benchmark/predictions).
Baseline ELR and BERTScore are from Table 3 of the report, baseline CRR-3 from [`benchmark/README.md`](benchmark/README.md).

**Read this table with two cautions.**

- **The fine-tuned models saw most of this test split in training.** The training code makes its own random 80/10/10 split
  of the same file, so 2,766 of the 3,600 benchmark test records (77%) are in its training set. On the 715 records it
  held out, BART-base scores 1.09% (21 of 1,922 entities). The training code's own test split of 11,699 records is
  properly held out and gives 0.98%
  ([`evaluation_results_readable2.txt`](Seq2Seq_model/evaluation_results_readable2.txt)). The conclusion holds, but use
  0.98% as the number.
- **The baselines are not tuned for this data.** The seq2seq models were trained on the same source as the test set.
  Presidio and spaCy were run as they come, and the gold entities include titles (`Mr`), genders and ages that Presidio
  does not look for by default. This is a comparison with an off-the-shelf tool, not a general ranking.

**Transfer to real text.** On 500 segments of the Text Anonymization Benchmark (European Court of Human Rights decisions),
without further training:

| System | Entity recall | BERTScore F1 | Source |
|---|---|---|---|
| BART-base rewriter | 0.830 | 91.08 | [`testing_approach1/results`](testing_approach1/results) |
| DistilRoBERTa masker + DeBERTa filler | 0.777 | 93.27 | [`testing_approach2/results`](testing_approach2/results) |
| RoBERTa masker + DeBERTa filler, fine-tuned on TAB | 0.865 | 96.07 | [`tab_finetuned_roberta.txt`](tab-finetuning/tab_finetuned_roberta.txt) |

Leakage on this legal text is far higher than on the benchmark: 16.97% ELR for the BART-base rewriter.

## 2. The attack

**Threat model.** Black box. The attacker can send text to the anonymizer and read what comes back, but never sees its
weights. That is enough to collect pairs and train a model that maps anonymized text back to the original.

`model_inversion/` generates probe sentences with Gemini in six groups, each aimed at one possible leak:

| Strategy | Question |
|---|---|
| S1 entity consistency | Does the same name always map to the same replacement? |
| S2 combinatorial PII | Do PII types interact, such as name plus phone? |
| S3 paraphrase consistency | Does the mapping survive a change of sentence structure? |
| S4 rarity spectrum | Are rare names handled worse than common ones? |
| S5 cross-entity correlation | Does an email prefix give away the name? |
| S6 edge cases | Dense, implicit, multi-person and single-token PII |

Results against the BART-base rewriter, from Table 9 of the report. **ERR** (Entity Recovery Rate) is the share of probed
entities that appear exactly in the attacker's output.

| Attack | ERR |
|---|---|
| Lookup table of observed replacements, no training | 11.1% |
| BART-base inverter | 29.2% |

The attacked model is the BART-base trained with plain cross-entropy, which leaks 1.62% of entities on its held-out split,
not the one in the table above, which adds a penalty for copying PII. The report describes the pairs behind Table 9 as
40,000 AI4Privacy sentences and says the generated probes gave comparable results. Neither set of pairs nor the attack's
raw output is in this repo, so these two numbers cannot be recomputed from it.

## 3. The defense, and why it is a negative result

The anonymizer is trained further with the inverter frozen: `loss = L_anonymize - 0.5 * L_invert`. The first term rewards a
good anonymization and the second rewards making the inverter fail.

| | Before | After | Source |
|---|---|---|---|
| ERR, attack eval set (after: n = 1,918) | about 30% | 0.42% | [`eval_report.txt`](adversarial_training/results/eval_report.txt) |
| Records leaking at least one entity, normal text | 3.99% | 6.95% | [before](Seq2Seq_model/evaluation_results_readable.txt), [after](adversarial_training/results/eval_report.txt) |
| ROUGE-L, normal text | 79.93 | 75.66 | same files |

Taken alone, the first row is a 98.6% reduction. The outputs tell a different story. All five sample outputs on attack
prompts in the evaluation report look like this:

```
original   : Dear Amyna Tharathip, please update your account details with Global Finance Gro...
anonymized : indoorsimming trunk Str Str emb emb emb Hale. steps your your Georgia please...
```

The inverter fails because there is little left to invert. Subtracting the inverter's loss puts no floor under quality, so
gibberish is a cheap way to win. On ordinary text the hardened model mostly still works, but it leaks *more* than before,
and some outputs there are garbled too
([`val_predictions_final.jsonl`](adversarial_training/results/val_predictions_final.jsonl)). Section 9.1 of the report
reaches the same conclusion. An objective that limits how much quality may be lost is the obvious next step.

Two details of the comparison: the "before" ERR is a constant written into the evaluation script, not a measurement from
the same run, and the normal-text rows compare two different held-out splits of 11,699 records each.

## Quickstart

The dataset and the predictions of the five fine-tuned models are in the repo, so leakage can be checked without a GPU.
These three commands need only the Python standard library.

```bash
cd benchmark
python prepare_dataset.py                      # writes data/train.jsonl, validation.jsonl, test.jsonl
python check_split_integrity.py --data data    # overlap, duplicates and entity-type coverage
python benchmark_eval.py --gold data/test.jsonl \
    --pred predictions/predictions_bart-base-pii.jsonl
```

`benchmark_eval.py` skips BERTScore unless `bert_score` is installed (`pip install bert_score`; it downloads DistilBERT).

To run the baselines, still in `benchmark/`:

```bash
pip install faker spacy presidio-analyzer presidio-anonymizer
python -m spacy download en_core_web_lg
python regex_faker_baseline.py --gold data/test.jsonl --mode presidio    # or regex, spacy
python benchmark_eval.py --gold data/test.jsonl --pred predictions/presidio_predictions.jsonl
```

### Training and attack

These need a GPU, and checkpoints are not in the repo. The Python packages are listed per folder
(`Seq2Seq_model/requirements.txt`, `pipeline_maskfill/requirements.txt`, `saha_al/requirements.txt`).

```bash
# from the repo root: the training code reads the dataset from data_creation/output/
mkdir -p data_creation/output
cp benchmark/anonymized_dataset_final.jsonl data_creation/output/

cd Seq2Seq_model
python data_preparation.py       # random 80/10/10 split
python train2.py bart-base       # plain cross-entropy: the model that gets attacked
mkdir -p checkpoints && mv checkpoints2/bart-base checkpoints/    # where the attack looks for it
python train3.py bart-base       # PII-aware loss: the model in the table
python evaluate.py

cd ../model_inversion            # needs GEMINI_API_KEY and: pip install google-genai
python generate_dataset.py       # each stage saves its progress and can resume
python query_bart.py
python train_inverter.py
python evaluate_attack.py

cd ../adversarial_training
python train_adv.py
python evaluate_adv.py
```

There is no unit test suite. `check_split_integrity.py --strict` exits non-zero on any overlap and can be used in CI.

## The dataset

`benchmark/anonymized_dataset_final.jsonl` holds 120,333 records: an original sentence, a rewritten version, and the list
of PII strings in the original. The originals are English rows of
[`ai4privacy/open-pii-masking-500k-ai4privacy`](https://huggingface.co/datasets/ai4privacy/open-pii-masking-500k-ai4privacy),
a synthetic dataset, so the names, numbers and addresses do not come from real people's records. The PII spans come from
that dataset too. Check its licence before reusing this file.

`prepare_dataset.py` splits it into 113,133 train, 3,600 validation and 3,600 test records. Validation and test are drawn
from the first 36,000 rows.

## Known limitations

- **Test overlap for the fine-tuned models**, described under the leaderboard. The five models should be retrained on
  `benchmark/data/train.jsonl` before the 3,600-record split is used as a leaderboard.
- **Entity types are missing from the released data.** The annotation schema defines 21 types, but all 305,024 entities in
  the file are labelled `UNKNOWN`, so leakage cannot be broken down by type.
- **The splits are not fully disjoint.** 7 texts are shared between train and test, 5 between train and validation, and 2
  between test and validation. There are also duplicates inside splits: 990 in train, 36 in test, 24 in validation.
- **The origin of each rewrite is not recorded.** The file has no field saying whether a row was written by a person,
  generated, or augmented.
- **ERR in the mask-and-fill experiments is a different metric.** `adversarial_training_pipeline_maskfill/` and
  `model_inversion_on_pipeline_maskfill/` count every word longer than two letters, not only PII, so ordinary words
  that were never hidden count as recovered. Those percentages are not comparable with the 29.2% above. In the saved
  samples for the hardened DeBERTa filler, the inverter's output is empty in all 20 cases.
- **One victim.** The attack was scored with entity-level ERR only against BART-base.
- **English only**, and mostly short sentences.

## Layout

```
benchmark/                               dataset, split script, evaluation, baselines, saved predictions
Seq2Seq_model/                           approach 1: training and evaluation of the rewriters
pipeline_maskfill/                       approach 2: NER masker plus filler
model_inversion/                         the attack on approach 1
model_inversion_on_pipeline_maskfill/    the attack on approach 2
adversarial_training/                    hardening approach 1, with its evaluation report
adversarial_training_pipeline_maskfill/  hardening approach 2
testing_approach1/, testing_approach2/   zero-shot transfer to TAB
tab-finetuning/                          fine-tuning approach 2 on TAB
saha_al/                                 annotation app and augmentation code
report.pdf                               the full write-up
```

## References

- Pilán et al., *The Text Anonymization Benchmark (TAB)* (2022)
- Microsoft Presidio, used as a PII detection baseline
- AI4Privacy, *PII-Masking 500k*, the source of the original sentences
- Carlini et al., *Extracting Training Data from Large Language Models* (2021)
- Song & Raghunathan, *Information Leakage in Embedding Models* (2020)
