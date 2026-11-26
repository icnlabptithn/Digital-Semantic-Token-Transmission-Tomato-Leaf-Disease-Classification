# Digital Semantic Token Transmission for Tomato Leaf Disease Classification over Compact TR 38.901 TDL Channels

Code, results, and reproduction instructions for the conventional-reference comparison of the paper by Van-Hau Bui, Thanh-Long Tran, Trung-Thuc Nguyen, Trong-Minh Hoang, and Anh-Thu Pham (revised manuscript, under review), together with the instructions to rebuild the dataset.

**What is compared.** In the semantic link, the transmitter selects 24 of 49 visual tokens (MobileNetV3-Small), maps them to a 256-entry codebook (192 bits), and sends 96 QPSK symbols over a compact tapped-delay channel derived from the 3GPP TR 38.901 TDL-C profile; the receiver classifies the leaf disease directly. It is compared with conventional JPEG transmission at the same number of channel symbols per image:

1. JPEG with repetition coding;
2. JPEG protected by a CRC-16 and a constraint-length-7 convolutional code (rates 1/4 to 3/4) with soft-decision Viterbi decoding;
3. an idealized bound that delivers the outage-rate bit budget of the channel without error.

**Main result.** At 10 dB and 96 symbols per image, the semantic link reaches 0.7788 accuracy, the error-free JPEG bound 0.4252, and JPEG with the convolutional code 0.4026 (20 seeds). The bound approaches the semantic link only at much larger allocations (0.7691 at 24576 symbols).

![Accuracy versus channel symbols per image at 10 dB](results/e2/_fec_bound/fig_conventional_comparison.png)

## Contents

| Path | Description |
|---|---|
| `data/prepare_plantdoc.py` | Rebuilds the 2843 image crops from the public PlantDoc release |
| `data/tomato/` | Train/validation/test split and crop manifest (bounding boxes, pixel SHA-256) |
| `scripts/run_e2_fec_bound.py` | JPEG with a convolutional code, and the idealized error-free JPEG bound |
| `scripts/fec/link_level.py` | Outage rates and frame error rates of the implemented channel |
| `scripts/run_e2_baseline.py`, `scripts/run_e2.sh`, `scripts/aggregate_e2.py` | JPEG with repetition coding; training of the receiver classifiers |
| `scripts/checks/` | Supplementary checks (QPSK ceiling, Gaussian-input outage bound, channel BER, JPEG decoding failures) |
| `main_tomato.py`, `models/`, `channels/`, `digital/`, ... | Training code, transceiver, channel, and modem used by the scripts |
| `configs/` | Receiver classifiers (`e2`), semantic reference link (`e1/E1_A2_static24`), channel (`e1/E1_A4_gate_csi`) |
| `results/` | Per-seed and summary results reported in the paper (see Section 4) |

Images and model checkpoints are not included.

## 1. Installation

Python 3.12 and a CUDA GPU are recommended.

```bash
git clone https://github.com/icnlabptithn/Digital-Semantic-Token-Transmission-Tomato-Leaf-Disease-Classification.git
cd Digital-Semantic-Token-Transmission-Tomato-Leaf-Disease-Classification
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Keep `Pillow==12.2.0`. Other JPEG decoder versions change some pixels, which changes the dataset checksums and can change a few predictions.

## 2. Dataset

**Source.** The images come from [PlantDoc](https://github.com/pratikkayal/PlantDoc-Object-Detection-Dataset) (Singh et al., CoDS-COMAD 2020, [paper](https://doi.org/10.1145/3371158.3371196)), released under CC BY 4.0; the bounding boxes and labels in `data/tomato/` are derived from it under the same license. We use the *object-detection* release, not the image-level `PlantDoc-Dataset` repository.

**Construction.** Each image is one annotated leaf bounding box of a tomato class. File `train_<n>.jpg` is data row `n` (0-based) of `train_labels.csv`, and `test_<n>.jpg` is the corresponding row of `test_labels.csv`. Ten annotations appear twice, with the suffix `(1)`. There are 2843 crops in 8 classes.

**Download and rebuild** (about 1 GB download, on a case-sensitive file system such as Linux or WSL):

```bash
git clone https://github.com/pratikkayal/PlantDoc-Object-Detection-Dataset
git -C PlantDoc-Object-Detection-Dataset checkout 4730a233a555b30ee98e0879c63ad25d82407455
python data/prepare_plantdoc.py --plantdoc PlantDoc-Object-Detection-Dataset
```

The script writes the crops to `data/tomato-plantdoc-mod/<class>/`. It compares the SHA-256 of each crop's decoded pixels with the image used in the paper, and prints how many match. A few PlantDoc file names differ only in letter case; the column `source_image` of `data/tomato/crops_manifest.csv` names the file that was used.

**Split.** `data/tomato/{train,val,test}.csv` hold the fixed split (1991 / 426 / 426).

| Class | Train | Val | Test |
|---|---|---|---|
| Tomato Early blight leaf | 144 | 31 | 31 |
| Tomato Septoria leaf spot | 295 | 63 | 63 |
| Tomato leaf (healthy) | 279 | 60 | 59 |
| Tomato leaf bacterial spot | 184 | 39 | 40 |
| Tomato leaf late blight | 154 | 33 | 33 |
| Tomato leaf mosaic virus | 183 | 39 | 39 |
| Tomato leaf yellow virus | 554 | 119 | 118 |
| Tomato mold leaf | 198 | 42 | 43 |

The split is stratified by class and fixed across all runs.

## 3. Reproducing the comparison

All commands run from the repository root; outputs go to `runs/`. Seeds are 2026-2045. The comparison needs three inputs, produced in steps 1 and 2.

**Step 1. Semantic reference link** (24 evenly spaced tokens, 96 symbols; 20 training runs)

```bash
for s in $(seq 2026 2045); do
  DETERMINISM_STRICT=1 python main_tomato.py --config configs/e1/E1_A2_static24.yaml \
    --seed $s --run-dir runs/e1/E1_A2_static24/seed_$s
done
```

**Step 2. Receiver classifiers and JPEG with repetition coding**

```bash
TAG=_degaug CONFIG=configs/e2/E2_classifier_degaug.yaml bash scripts/run_e2.sh   # degradation-aware classifiers
bash scripts/run_e2.sh                                                             # classifiers trained on clean images
```

The script trains one classifier per seed, then sweeps JPEG resolution, quality, and repetition factor at each channel-symbol budget. `PARALLEL=1` runs one process at a time. Finished runs are skipped, so an interrupted batch can be resumed.

**Step 3. JPEG with a convolutional code, and the error-free bound** (no training)

```bash
mkdir -p runs/e2/_link_tables && cp results/e2/_link_tables/*.json runs/e2/_link_tables/
# optional: regenerate the link tables (CPU, about 5 minutes)
# python scripts/fec/link_level.py --out runs/e2/_link_tables/link_tables.json

python scripts/run_e2_fec_bound.py \
  --ckpt-glob "runs/e2/E2_classifier_degaug/seed_*/best.pt" \
  --config configs/e2/E2_classifier_degaug.yaml \
  --link-tables runs/e2/_link_tables/link_tables.json \
  --semantic-root runs/e1/E1_A2_static24 \
  --repetition-csv runs/e2/_summary_degaug/e2_summary.csv \
  --out-dir runs/e2/_fec_bound
```

The script keeps all decoded test images in memory and needs about 10 GB of RAM. It writes `summary.csv`, `per_seed.csv`, `paired_vs_semantic.csv` (paired t-test, Cohen's d_z, Holm correction over six SNR points), the figure, and LaTeX macros.

**Step 4. Supplementary checks** (optional)

```bash
python scripts/checks/channel_checks.py runs/checks              # channel BER by symbol position, JPEG decoding failures
python scripts/checks/extra_checks.py runs/checks                # QPSK ceiling, Gaussian-input outage bound
python scripts/checks/make_tables.py runs/checks                 # needs step 3 for both classifier sets (below)
```

For the clean-trained classifiers, repeat step 3 with `--ckpt-glob "runs/e2/E2_classifier/seed_*/best.pt" --config configs/e2/E2_classifier.yaml --repetition-csv runs/e2/_summary/e2_summary.csv --out-dir runs/e2/_fec_bound_cleanclf`.

### What the references assume

- **Error-free bound.** A frame of N symbols carries floor(N · 2 · R_eps) bits without error, where R_eps is the eps-outage QPSK code rate of the implemented channel (10^5 channel realizations). Frames in outage are classified as the majority class. Resolution, eps, and per-image JPEG quality are chosen to maximize test accuracy, which favors the conventional chain.
- **Convolutional code.** CRC-16 and a constraint-length-7 (171,133) code at rates 1/4, 1/2, 2/3, 3/4, random interleaver, QPSK, soft-decision Viterbi decoding after the same MMSE equalizer, and a 9-symbol guard counted in the budget.
- **JPEG.** Only the entropy-coded scan is transmitted; the receiver holds the tables.

## 4. Results

`results/` mirrors the layout of `runs/`:

| File | Content |
|---|---|
| `results/e2/_fec_bound/summary.csv` | Bound and convolutional-code accuracy for every budget and SNR (mean, SD, 95% CI, chosen configuration) |
| `results/e2/_fec_bound/paired_vs_semantic.csv` | Paired differences to the semantic link (t-test, Holm, Cohen's d_z) |
| `results/e2/_fec_bound/per_seed.csv` | The same per classifier seed |
| `results/e2/_fec_bound_cleanclf/` | The same with classifiers trained on clean images |
| `results/e2/_summary_degaug/`, `results/e2/_summary/` | JPEG with repetition coding |
| `results/e2/_link_tables/` | Outage rates, frame error rates, BER by symbol position |
| `results/e1/E1_A2_static24/` | Semantic link, per seed (`snr_sweep.csv`) |
| `results/extra_checks/` | QPSK ceiling, Gaussian-input outage bound, channel BER, JPEG decoding failures |

Accuracy at 10 dB over 20 seeds (mean ± SD); the semantic link reaches 0.7788 ± 0.0126 at 96 symbols:

| Symbols per image | Error-free JPEG bound | JPEG + convolutional code |
|---|---|---|
| 96 | 0.4252 ± 0.0112 | 0.4026 ± 0.0152 |
| 768 | 0.6020 ± 0.0132 | 0.5837 ± 0.0141 |
| 6144 | 0.7385 ± 0.0155 | 0.7206 ± 0.0162 |
| 24576 | 0.7691 ± 0.0141 | 0.7609 ± 0.0146 |

All budgets and SNR points are in `results/e2/_fec_bound/summary.csv`; results with the clean-trained classifiers are in `results/e2/_fec_bound_cleanclf/`.

## 5. Notes on reproducibility

- `DETERMINISM_STRICT=1` enables deterministic PyTorch kernels. Results also depend on `num_workers` and `batch_size`; keep the values in the configuration files.
- The channel is a compact single-stream block-fading model with genie-aided MMSE equalization and no cyclic prefix. It is not a full TR 38.901 link simulator.

## 6. Citation

```bibtex
@unpublished{bui2026digital,
  author = {Bui, Van-Hau and Tran, Thanh-Long and Nguyen, Trung-Thuc and Hoang, Trong-Minh and Pham, Anh-Thu},
  title  = {Digital Semantic Token Transmission for Tomato Leaf Disease Classification over Compact {TR} 38.901 {TDL} Channels},
  note   = {Manuscript under review},
  year   = {2026}
}
```

Please also cite PlantDoc when using the data:

```bibtex
@inproceedings{singh2020plantdoc,
  author    = {Singh, Davinder and Jain, Naman and Jain, Pranjali and Kayal, Pratik and Kumawat, Sudhakar and Batra, Nipun},
  title     = {{PlantDoc}: A Dataset for Visual Plant Disease Detection},
  booktitle = {Proc. 7th ACM IKDD CoDS and 25th COMAD},
  year      = {2020},
  pages     = {249--253},
  doi       = {10.1145/3371158.3371196}
}
```
