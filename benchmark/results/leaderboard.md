# Leaderboard, rescored from the committed predictions

Made by `python benchmark/rescore.py`. 3,600 test rows, 9,271 entities, percentages.
Brackets are 95% intervals from resampling rows. Rows in italics are not models.

| System | ELR | Rows with a leak | ELR, substring rule | Multi-word entities partly left | Non-PII words kept | CRR-3 |
|---|---|---|---|---|---|---|
| bart-base-pii | 0.93 (0.72–1.18) | 2.15 | 1.57 | 3.5 | 99.9 | 34.62 |
| flan-t5-small-pii | 0.99 (0.79–1.22) | 2.50 | 1.54 | 1.7 | 99.8 | 34.94 |
| distilbart-pii | 1.23 (1.01–1.46) | 3.10 | 1.92 | 4.1 | 99.9 | 34.69 |
| t5-small-pii | 1.54 (1.28–1.82) | 3.85 | 2.01 | 4.9 | 99.9 | 35.27 |
| t5-efficient-tiny-pii | 4.14 (3.71–4.55) | 10.08 | 4.36 | 6.9 | 99.6 | 37.06 |
| *reference text* | 0.85 (0.67–1.05) | 2.15 | 1.51 | 1.6 | 99.7 | 34.52 |
| *copy the input* | 99.91 (99.84–99.98) | 99.94 | 100.00 | 0.0 | 100.0 | 98.08 |
| *another row's reference* | 0.05 (0.01–0.11) | 0.14 | 0.73 | 0.3 | 10.2 | 0.04 |
| *empty output* | 0.00 (0.00–0.00) | 0.00 | 0.00 | 0.0 | 0.0 | 0.00 |

## Were the test rows new to the models?

The models were trained on a different shuffle of the same file, so most benchmark test rows were in their training set. Rows: 2,766 train, 355 validation, 360 test, 119 filtered.

| System | ELR on rows seen in training | ELR on rows held out from the model |
|---|---|---|
| bart-base-pii | 0.89 (0.66–1.15) | 1.23 (0.54–2.01) |
| flan-t5-small-pii | 0.94 (0.72–1.20) | 0.62 (0.20–1.11) |
| distilbart-pii | 1.29 (1.03–1.55) | 1.03 (0.42–1.66) |
| t5-small-pii | 1.61 (1.32–1.94) | 1.03 (0.40–1.70) |
| t5-efficient-tiny-pii | 4.22 (3.76–4.72) | 3.29 (2.16–4.53) |

## What leaks from bart-base-pii, by the form of the string

The gold types are missing, so these are guessed by the rules in `entity_shape.py`.

| Form | Entities | Leaked | Rate | Leaked by the reference |
|---|---|---|---|---|
| word | 3,264 | 24 | 0.74 | 5 |
| phrase | 1,838 | 4 | 0.22 | 0 |
| phone, ID or code | 1,407 | 1 | 0.07 | 1 |
| time | 591 | 2 | 0.34 | 3 |
| date | 562 | 0 | 0.00 | 0 |
| small number | 431 | 25 | 5.80 | 2 |
| email | 386 | 0 | 0.00 | 0 |
| title | 338 | 11 | 3.25 | 52 |
| address-like | 299 | 1 | 0.33 | 0 |
| gender | 155 | 18 | 11.61 | 16 |
