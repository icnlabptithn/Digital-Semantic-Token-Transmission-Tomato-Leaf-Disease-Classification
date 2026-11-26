# E2 — conventional digital image baseline

Seeds: 20 | source: `runs/e2/_sweep_degaug`

Resource matching is on channel symbols per image.
`scan` charges only the entropy-coded JPEG data and assumes the receiver holds
the tables; `full` charges the complete self-contained file. The two bracket
what conventional delivery costs, so neither an optimistic nor a pessimistic
reading of the header overhead can be mistaken for the result.

## Accounting: scan

| N_sym budget | config | source bits | SNR 5 dB | SNR 10 dB | SNR 20 dB | decode-fail @10 dB |
|---|---|---|---|---|---|---|
| 96 | 16x16 q1 rho=1 | 73.7 | 0.2498 ± 0.0109 | 0.2876 ± 0.0206 | 0.3101 ± 0.0144 | 58.8% |
| 192 | 16x16 q10 rho=1 | 177.3 | 0.2809 ± 0.0181 | 0.2842 ± 0.0155 | 0.3615 ± 0.0151 | 56.9% |
| 384 | 16x16 q25 rho=1 | 312.3 | 0.3158 ± 0.0137 | 0.3102 ± 0.0139 | 0.3890 ± 0.0134 | 39.7% |
| 768 | 32x32 q25 rho=1 | 1052.3 | 0.3425 ± 0.0130 | 0.3914 ± 0.0137 | 0.4411 ± 0.0151 | 15.2% |
| 1536 | 32x32 q50 rho=1 | 1592.4 | 0.3825 ± 0.0212 | 0.4068 ± 0.0173 | 0.4523 ± 0.0160 | 17.0% |
| 3072 | 16x16 q50 rho=8 | 463.3 | 0.3589 ± 0.0168 | 0.4343 ± 0.0201 | 0.4820 ± 0.0131 | 15.8% |
| 6144 | 16x16 q75 rho=8 | 680.8 | 0.3931 ± 0.0150 | 0.4977 ± 0.0185 | 0.5114 ± 0.0154 | 15.4% |

## Accounting: full

| N_sym budget | config | source bits | SNR 5 dB | SNR 10 dB | SNR 20 dB | decode-fail @10 dB |
|---|---|---|---|---|---|---|
| 3072 | 16x16 q75 rho=1 | 5664.8 | 0.2770 ± 0.0000 | 0.2766 ± 0.0023 | 0.4200 ± 0.0181 | 99.1% |
| 6144 | 16x16 q95 rho=1 | 6562.4 | 0.2770 ± 0.0000 | 0.2795 ± 0.0037 | 0.4308 ± 0.0171 | 97.4% |

## Semantic reference on the same axis

**semantic tokens (E1 A2, 24/49 tokens)** at **96 channel symbols**:

| SNR | accuracy |
|---|---|
| -5 dB | 0.2849 |
| 0 dB | 0.5219 |
| 5 dB | 0.7370 |
| 10 dB | 0.7788 |
| 15 dB | 0.7808 |
| 20 dB | 0.7808 |

Read the crossover off the tables above: the budget at which the conventional
pipeline first matches this accuracy is the point where sending a compressed
image becomes as good as sending semantic tokens.
