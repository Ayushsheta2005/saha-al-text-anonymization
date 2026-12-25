# Adaptive attack: results

Made by `python adaptive_attack/run_experiment.py`. 6M-parameter models trained from scratch; 30,000 anonymizer rows, 16,000 attacker queries, seed 0.
Percent of entities, with 95% intervals from resampling texts. *Rebuilt* means recovered although it was not readable in the anonymized text.

## Ordinary sentences, every entity

| Attacker | Against | Recovered | Rebuilt | Copying the text gets |
|---|---|---|---|---|
| A0 | V0 | 4.2 (3.4–5.1) | 0.7 (0.3–1.0) | 4.5 (3.7–5.4) |
| A0 (frozen) | V1 | 2.9 (2.2–3.6) | 0.3 (0.1–0.5) | 2.9 (2.3–3.6) |
| A1 | V1 | 3.2 (2.5–3.9) | 0.6 (0.3–0.9) | 2.9 (2.3–3.6) |
| A2 | V0_sampled | 1.3 (0.9–1.8) | 0.0 (0.0–0.1) | 1.6 (1.1–2.0) |

## Probe names the attacker trained on

| Attacker | Against | Recovered | Rebuilt | Copying the text gets |
|---|---|---|---|---|
| A0 | V0 | 3.2 (1.8–4.8) | 2.4 (1.2–3.8) | 1.0 (0.2–2.0) |
| A0 (frozen) | V1 | 0.4 (0.0–1.0) | 0.2 (0.0–0.6) | 0.2 (0.0–0.6) |
| A1 | V1 | 1.8 (0.8–3.2) | 1.6 (0.6–2.8) | 0.2 (0.0–0.6) |
| A2 | V0_sampled | 2.0 (1.0–3.4) | 2.0 (1.0–3.4) | 0.0 (0.0–0.0) |

## Probe names it never saw

| Attacker | Against | Recovered | Rebuilt | Copying the text gets |
|---|---|---|---|---|
| A0 | V0 | 0.2 (0.0–0.6) | 0.0 (0.0–0.0) | 0.4 (0.0–1.0) |
| A0 (frozen) | V1 | 0.0 (0.0–0.0) | 0.0 (0.0–0.0) | 0.0 (0.0–0.0) |
| A1 | V1 | 0.0 (0.0–0.0) | 0.0 (0.0–0.0) | 0.0 (0.0–0.0) |
| A2 | V0_sampled | 0.0 (0.0–0.0) | 0.0 (0.0–0.0) | 0.0 (0.0–0.0) |

## How much the anonymized text gives away

Bits per text about the true entities, compared with the same attacker trained on text whose entities were blanked out. Zero or less means the substitutes were no help to this attacker.

| Attacker | Against | Ordinary sentences, every entity | Probe names the attacker trained on | Probe names it never saw |
|---|---|---|---|---|
| A0 | V0 | 8.9 (8.1–9.8) | 0.1 (-0.2–0.3) | 3.2 (2.3–4.1) |
| A0 (frozen) | V1 | -20.2 (-21.9–-18.6) | -18.7 (-20.1–-17.4) | -20.2 (-21.5–-18.8) |
| A1 | V1 | 5.1 (4.5–5.7) | -0.8 (-1.0–-0.5) | 1.0 (0.5–1.4) |
| A2 | V0_sampled | 3.6 (3.1–4.1) | 0.7 (0.5–0.9) | 2.0 (1.4–2.5) |

## Guessing names without a model

| Anonymizer | Lookup by substitute, % | Always the most common name, % |
|---|---|---|
| V0 | 8.6 | 1.4 |
| V1 | 3.2 | 1.4 |
| V0_sampled | 1.0 | 1.4 |

## How usable the anonymized text is

| Anonymizer | Non-PII words kept, % | Rows keeping under half, % |
|---|---|---|
| V0 | 99.1 | 0.0 |
| V1 | 88.5 | 6.5 |
| V0_sampled | 96.2 | 0.3 |
