# Published defence results, rechecked

Made by `python adversarial_training/recheck_published.py`.

## End-to-end BART: what hardening cost

| Output | Rows | Entities leaked, % | Rows with a leak, % | Rows keeping under half of the non-PII words, % |
|---|---|---|---|---|
| Reference text, validation | 3,600 | 0.77 (0.60–0.97) | 2.01 | 0.06 |
| **Hardened BART, validation** | 3,600 | 2.63 (2.32–3.01) | 6.27 | 4.90 |
| Reference text, test | 3,600 | 0.85 (0.67–1.05) | 2.15 | 0.06 |
| BART before hardening, test | 3,600 | 0.93 (0.72–1.18) | 2.15 | 0.00 |

The hardened model was only saved on validation rows and the original only on test rows, so compare each with its own reference.

## Mask-and-fill pipeline: the recovery score

The published score counts every word longer than two letters. An attacker that returns the anonymized text unchanged gets:

| Text copied | Score, % |
|---|---|
| Reference anonymization, 3,600 test rows | 76.2 |
| BART output, 3,600 test rows | 76.3 |
| The 20 published Combo 1 samples after hardening | 78.0 |

The published attack scores are 75.8% and 76.8%, about what copying scores on similar text. The pipeline's own outputs are not in the repository, so its exact copying score cannot be checked. For Combo 1 after hardening the published score is 0.0%, and the attacker's output is empty in 20 of the 20 published samples: the attacker had stopped working.
