#!/usr/bin/env python3
"""Supplementary link-budget checks.

Reuses the functions of scripts/run_e2_fec_bound.py unchanged; only the link budget changes.
  ceiling  : R=1, eps=0  -> 2 bits/symbol error-free (no QPSK code can exceed this)
  gaussian : eps-outage of mean log2(1+gamma|H|^2) (any modulation/code, no CSIT), same eps grid
  paper_b  : the paper's bound, kept here so the per-seed selection can be replaced by one
             operating point per (budget, SNR) selected on the 20-seed mean
"""
import csv, glob, json, sys
from collections import Counter
from pathlib import Path
import numpy as np, torch, yaml
from PIL import Image
from scipy import stats
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts"), str(ROOT / "scripts" / "fec")]
import run_e2_fec_bound as B
import link_level as LL

out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
CLF = sys.argv[2] if len(sys.argv) > 2 else "E2_classifier_degaug"
cfg = yaml.safe_load(open(ROOT / f"configs/e2/{CLF}.yaml", encoding="utf-8"))
lt = json.load(open(ROOT / "runs/e2/_link_tables/link_tables.json"))
rates = {float(k): v for k, v in lt["rates"].items()}
EPS = ["0.001", "0.01", "0.05", "0.1"]

# Gaussian-input outage, same draw/seed as link_level.main
rng = np.random.default_rng(2026); pv = LL.tap_power_vec(100.0)
gauss = {}
for snr in B.SNRS:
    h = LL.draw_taps(100000, pv, rng); H2 = np.abs(np.fft.fft(h, 256)) ** 2
    I = np.log2(1 + 10 ** (snr / 10) * H2).mean(1)
    gauss[snr] = {e: float(np.quantile(I, float(e))) for e in EPS}      # bits/symbol
json.dump(gauss, open(out / "gaussian_outage_bits_per_symbol.json", "w"), indent=1)

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
images, names = B.load_test_set(cfg, None)
bits = np.zeros((len(B.RESOLUTIONS), len(B.QUALITIES), len(images)), np.int64); dec = {}
for ri, r in enumerate(B.RESOLUTIONS):
    for qi, q in enumerate(B.QUALITIES):
        e = [B.jpeg_scan(im, r, q) for im in images]
        bits[ri, qi] = [b for b, _ in e]; dec[(ri, qi)] = [d for _, d in e]
R16 = B.RESOLUTIONS.index(16)
json.dump({f"16x16_q{q}": float(bits[R16, B.QUALITIES.index(q)].mean()) for q in (1, 10, 25)}
          | {f"min_scan_{r}px_q1_mean": float(bits[ri, 0].mean()) for ri, r in enumerate(B.RESOLUTIONS)},
          open(out / "scan_sizes.json", "w"), indent=1)

sem = {}
for p in glob.glob(str(ROOT / "runs/e1/E1_A2_static24/seed_*/snr_sweep.csv")):
    for r in csv.DictReader(open(p)):
        sem[(Path(p).parent.name[5:], float(r["snr_db"]))] = float(r["accuracy"])

rows, curves = [], {}
for ck in sorted(glob.glob(str(ROOT / f"runs/e2/{CLF}/seed_*/best.pt"))):
    seed = Path(ck).parent.name[5:]
    st = torch.load(ck, map_location="cpu"); l2i = st.get("label_to_idx") or json.loads((Path(ck).parent / "label_map.json").read_text())
    y = np.array([l2i[n] for n in names]); fb_cls = Counter(y.tolist()).most_common(1)[0][0]
    fb = (y == fb_cls).astype(float)
    m = B.build_model(cfg, num_classes=len(l2i), channel=None).to(dev); m.load_state_dict(st["model"]); m.eval()
    cor = np.zeros(bits.shape)
    for (ri, qi), ims in dec.items():
        cor[ri, qi] = B.predict(m, ims, dev, 128) == y
    for n in B.BUDGETS:
        for snr in B.SNRS:
            fams = {"paper_bound": [(int(n * 2 * rates[snr][e]), float(e)) for e in EPS],
                    "qpsk_ceiling": [(2 * n, 0.0)],
                    "gaussian_outage": [(int(n * gauss[snr][e]), float(e)) for e in EPS]}
            for fam, opts in fams.items():
                b = max((B.eval_bound(cor, bits, fb, bb, ee) for bb, ee in opts), key=lambda t: t[0])
                rows.append(dict(seed=seed, scheme=fam, budget=n, snr=snr, accuracy=b[0], detail=json.dumps(b[1])))
            # keep the full accuracy surface of the paper bound
            for bb, ee in fams["paper_bound"]:
                for ri, r in enumerate(B.RESOLUTIONS):
                    for sc in B.SCALES:
                        qi = B.rate_control(bits[ri], int(bb * sc))
                        c = np.where(qi >= 0, cor[ri, np.maximum(qi, 0), np.arange(len(fb))], fb)
                        curves.setdefault((n, snr), {}).setdefault((ee, r, sc), {})[seed] = (1 - ee) * c.mean() + ee * fb.mean()
    print("seed", seed, "done", flush=True)
for (n, snr), cs in curves.items():
    k = max(cs, key=lambda k: np.mean(list(cs[k].values())))
    for s, v in cs[k].items():
        rows.append(dict(seed=s, scheme="paper_bound_common_op", budget=n, snr=snr, accuracy=v, detail=json.dumps(dict(eps=k[0], resolution=k[1], scale=k[2]))))
with open(out / "extra_per_seed.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
summ = []
for sch in ["paper_bound", "paper_bound_common_op", "qpsk_ceiling", "gaussian_outage"]:
    for n in B.BUDGETS:
        blk = []
        for snr in B.SNRS:
            rr = [r for r in rows if (r["scheme"], r["budget"], r["snr"]) == (sch, n, snr)]
            a = np.array([r["accuracy"] for r in rr]); d = np.array([sem[(r["seed"], snr)] - r["accuracy"] for r in rr])
            det = json.loads(Counter(r["detail"] for r in rr).most_common(1)[0][0])
            m_, s_, lo, hi = B.t_ci(d)
            blk.append(dict(scheme=sch, budget=n, snr=snr, n=len(a), acc_mean=round(a.mean(), 4), acc_sd=round(a.std(ddof=1), 4),
                            sem_minus=round(m_, 4), ci_lo=round(lo, 4), ci_hi=round(hi, 4), dz=round(m_ / s_, 3),
                            p=float(stats.ttest_1samp(d, 0).pvalue), modal=json.dumps(det)))
        for b, ph in zip(blk, B.holm([b["p"] for b in blk])): b["p_holm"] = ph
        summ += blk
with open(out / "extra_summary.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(summ[0])); w.writeheader(); w.writerows(summ)
for b in summ:
    if b["snr"] == 10.0: print(b["scheme"], b["budget"], b["acc_mean"], b["sem_minus"], f'{b["p_holm"]:.2g}', b["modal"])
