# E2 — conventional digital image baseline

Seeds: 20 | source: `runs/e2/_sweep`

Resource matching is on channel symbols per image.
`scan` charges only the entropy-coded JPEG data and assumes the receiver holds
the tables; `full` charges the complete self-contained file. The two bracket
what conventional delivery costs, so neither an optimistic nor a pessimistic
reading of the header overhead can be mistaken for the result.

## Accounting: scan

| N_sym budget | config | source bits | SNR 5 dB | SNR 10 dB | SNR 20 dB | decode-fail @10 dB |
|---|---|---|---|---|---|---|
| 96 | 16x16 q1 rho=1 | 73.7 | 0.2603 ± 0.0103 | 0.2289 ± 0.0167 | 0.2252 ± 0.0227 | 58.8% |
| 192 | 16x16 q10 rho=1 | 177.3 | 0.2545 ± 0.0121 | 0.2613 ± 0.0142 | 0.2786 ± 0.0111 | 56.9% |
| 384 | 16x16 q25 rho=1 | 312.3 | 0.2620 ± 0.0087 | 0.2617 ± 0.0128 | 0.2908 ± 0.0136 | 53.6% |
| 768 | 32x32 q25 rho=1 | 1052.3 | 0.2548 ± 0.0144 | 0.2669 ± 0.0094 | 0.3446 ± 0.0147 | 65.6% |
| 1536 | 64x64 q10 rho=1 | 1861.7 | 0.2611 ± 0.0104 | 0.2885 ± 0.0110 | 0.3477 ± 0.0159 | 39.9% |
| 3072 | 64x64 q25 rho=1 | 3439.3 | 0.2857 ± 0.0134 | 0.3075 ± 0.0186 | 0.4099 ± 0.0180 | 14.9% |
| 6144 | 64x64 q50 rho=1 | 5242.9 | 0.2852 ± 0.0137 | 0.3737 ± 0.0262 | 0.4335 ± 0.0179 | 15.9% |

## Accounting: full

| N_sym budget | config | source bits | SNR 5 dB | SNR 10 dB | SNR 20 dB | decode-fail @10 dB |
|---|---|---|---|---|---|---|
| 3072 | 16x16 q75 rho=1 | 5664.8 | 0.2770 ± 0.0000 | 0.2757 ± 0.0032 | 0.3027 ± 0.0139 | 99.1% |
| 6144 | 64x64 q25 rho=1 | 8423.3 | 0.2770 ± 0.0000 | 0.2744 ± 0.0042 | 0.4042 ± 0.0166 | 97.4% |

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
