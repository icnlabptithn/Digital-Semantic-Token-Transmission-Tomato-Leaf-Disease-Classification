#!/usr/bin/env python3
"""E2b -- conventional reference with standard FEC and an idealized error-free bound
at matched channel-symbol budgets.

No training is required. The script reuses the 20 degradation-aware receiver
classifiers of E2 (runs/e2/E2_classifier_degaug/seed_*/best.pt) and the link
tables produced by scripts/fec/link_level.py.

For every classifier seed:
  1. Every test image is JPEG-encoded at each (resolution, quality) of the grid;
     the entropy-coded scan size is recorded (receiver holds the tables, i.e. the
     lower-overhead 'scan' accounting of E2) and the decoded image is classified.
     This gives correct[r, q, i] and bits[r, q, i] for error-free delivery.
  2. Option (b), idealized bound. For N_sym channel symbols at SNR gamma, a frame
     carries B = floor(N_sym * log2(Q) * R_eps) bits error-free, R_eps being the
     eps-outage QPSK code rate of the compact TDL-C-derived channel; a frame in
     outage (probability eps) falls back to the majority class. Per-image JPEG
     rate control: each image uses the largest quality whose scan fits in B at
     the chosen resolution. Resolution and eps are chosen per (N_sym, gamma) to
     maximize accuracy on the test set itself, which favours the conventional chain.
  3. Option (a), K=7 convolutional code (rates 1/4, 1/2, 2/3, 3/4) + CRC-16 +
     9-symbol guard. The payload capacity k_max(N_sym, rate) is exact; the frame
     error probability of each image is interpolated from the simulated FER at its
     own payload size; a failed CRC falls back to the majority class. Expected
     accuracy is reported. Resolution and code rate are chosen per (N_sym, gamma)
     on the test set (again favouring the conventional chain).

Outputs (in --out-dir):
  per_seed.csv           seed x scheme x budget x SNR (accuracy, chosen config)
  summary.csv            mean, SD, 95% CI over seeds
  paired_vs_semantic.csv paired differences vs the semantic A2 policy (if given)
  fig_conventional_comparison.pdf  Fig. 5 replacement (10 dB)

Usage (from the project root):
  python scripts/fec/link_level.py --out runs/e2/_link_tables/link_tables.json
  python scripts/run_e2_fec_bound.py \
      --ckpt-glob "runs/e2/E2_classifier_degaug/seed_*/best.pt" \
      --link-tables runs/e2/_link_tables/link_tables.json \
      --semantic-root runs/e1/E1_A2_static24 \
      --repetition-csv runs/e2/_summary_degaug/e2_summary.csv \
      --out-dir runs/e2/_fec_bound
"""

from __future__ import annotations

import argparse
import csv
import glob
import io
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from models.vision_semcom import build_model          # noqa: E402
from run_e2_baseline import load_test_set, split_jpeg, IMAGENET_MEAN, IMAGENET_STD  # noqa: E402

BUDGETS = [96, 192, 384, 768, 1536, 3072, 6144, 12288, 24576]
SNRS = [-5.0, 0.0, 5.0, 10.0, 15.0, 20.0]
RESOLUTIONS = [8, 16, 24, 32, 48, 64, 96, 112, 160, 224]
QUALITIES = [1, 3, 5, 8, 10, 15, 20, 25, 35, 50, 65, 75, 85, 95]
CRC, GUARD = 16, 9
PUNCT = {"1/2": [[1], [1]], "2/3": [[1, 1], [1, 0]], "3/4": [[1, 1, 0], [1, 0, 1]]}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt-glob", default="runs/e2/E2_classifier_degaug/seed_*/best.pt")
    p.add_argument("--config", default="configs/e2/E2_classifier_degaug.yaml")
    p.add_argument("--link-tables", default="runs/e2/_link_tables/link_tables.json")
    p.add_argument("--budgets", type=int, nargs="+", default=BUDGETS)
    p.add_argument("--snr-points", type=float, nargs="+", default=SNRS)
    p.add_argument("--semantic-root", default=None,
                   help="<root>/seed_*/snr_sweep.csv of the semantic A2 policy (96 symbols)")
    p.add_argument("--semantic-nsym", type=int, default=96)
    p.add_argument("--repetition-csv", default=None,
                   help="existing E2 degradation-aware repetition summary (scan accounting)")
    p.add_argument("--out-dir", default="runs/e2/_fec_bound")
    p.add_argument("--batch-size", type=int, default=128)
    return p.parse_args()


# ── link quantities ───────────────────────────────────────────────────────────

def n_coded(k, rate):
    T = k + 6
    P = np.array(PUNCT[rate])
    mask = np.tile(P.T, (int(np.ceil(T / P.shape[1])), 1))[:T]
    return int(mask.sum())


def frame_symbols(k, rate):
    nc = 2 * n_coded(k + CRC, "1/2") if rate == "1/4" else n_coded(k + CRC, rate)
    return int(math.ceil(nc / 2)) + GUARD


def k_max(n_sym, rate):
    lo, hi = 0, 4 * n_sym
    while lo < hi:                                   # largest k with frame_symbols(k) <= n_sym
        mid = (lo + hi + 1) // 2
        if frame_symbols(mid, rate) <= n_sym:
            lo = mid
        else:
            hi = mid - 1
    return lo


class FER:
    def __init__(self, rows):
        self.tab = {}
        for r in rows:
            self.tab.setdefault((float(r["snr"]), r["rate"]), []).append((r["k"], r["fer"]))
        for key in self.tab:
            self.tab[key].sort()

    def __call__(self, snr, rate, k):
        ks, fs = map(np.array, zip(*self.tab[(float(snr), rate)]))
        # monotone envelope (Monte Carlo noise) then log-k interpolation
        fs = np.maximum.accumulate(fs)
        return np.interp(np.log(np.maximum(k, ks[0])), np.log(ks), fs)


# ── JPEG + classifier ─────────────────────────────────────────────────────────

def jpeg_scan(img, r, q):
    buf = io.BytesIO()
    img.resize((r, r), Image.BILINEAR).save(buf, format="JPEG", quality=q, optimize=False)
    data = buf.getvalue()
    _, scan = split_jpeg(data)
    dec = Image.open(io.BytesIO(data)).convert("RGB").resize((224, 224), Image.BILINEAR)
    return len(scan) * 8, dec


@torch.no_grad()
def predict(model, imgs, device, bs):
    out = []
    for s in range(0, len(imgs), bs):
        x = torch.stack([torch.from_numpy(np.asarray(im, np.float32) / 255.).permute(2, 0, 1)
                         for im in imgs[s:s + bs]]).to(device)
        x = (x - IMAGENET_MEAN.to(device)) / IMAGENET_STD.to(device)
        out.append(model(x)["logits"].argmax(1).cpu().numpy())
    return np.concatenate(out)


# ── operating-point selection ─────────────────────────────────────────────────

def rate_control(bits_rq, budget):
    """bits_rq [Q, I] for one resolution -> chosen quality index per image (-1: none fits)."""
    fits = bits_rq <= budget
    idx = np.where(fits.any(0), fits.shape[0] - 1 - np.argmax(fits[::-1], 0), -1)
    return idx


SCALES = [2 ** (-j / 2) for j in range(9)]       # the transmitter may send fewer bits than allowed


def eval_bound(correct, bits, fb, budget_bits, eps):
    best = (-1, None)
    for (ri, r), sc in [((ri, r), sc) for ri, r in enumerate(RESOLUTIONS) for sc in SCALES]:
        qi = rate_control(bits[ri], int(budget_bits * sc))
        c = np.where(qi >= 0, correct[ri, np.maximum(qi, 0), np.arange(len(fb))], fb)
        acc = (1 - eps) * c.mean() + eps * fb.mean()
        if acc > best[0]:
            best = (acc, dict(resolution=r, eps=eps, budget_bits=int(budget_bits), used_bits=int(budget_bits * sc),
                              mean_quality=float(np.mean([QUALITIES[j] for j in qi if j >= 0] or [0])),
                              not_fitting=float((qi < 0).mean())))
    return best


def eval_fec(correct, bits, fb, n_sym, snr, fer):
    best = (-1, None)
    for rate in ["1/4", "1/2", "2/3", "3/4"]:
        kmax = k_max(n_sym, rate)
        if kmax <= 0:
            continue
        for (ri, r), sc in [((ri, r), sc) for ri, r in enumerate(RESOLUTIONS) for sc in SCALES]:
            qi = rate_control(bits[ri], int(kmax * sc))
            ok = qi >= 0
            kb = np.where(ok, bits[ri, np.maximum(qi, 0), np.arange(len(fb))], 0)
            pf = np.where(ok, fer(snr, rate, kb), 1.0)
            c = np.where(ok, correct[ri, np.maximum(qi, 0), np.arange(len(fb))], fb)
            acc = float(((1 - pf) * c + pf * fb).mean())
            if acc > best[0]:
                best = (acc, dict(resolution=r, code_rate=rate, k_max=kmax, used_bits=int(kmax * sc),
                                  mean_fer=float(pf.mean()), not_fitting=float((~ok).mean())))
    return best


# ── statistics ────────────────────────────────────────────────────────────────

def t_ci(x):
    from scipy import stats
    x = np.asarray(x, float)
    m, s = x.mean(), x.std(ddof=1) if len(x) > 1 else 0.0
    h = stats.t.ppf(0.975, len(x) - 1) * s / math.sqrt(len(x)) if len(x) > 1 else 0.0
    return m, s, m - h, m + h


def holm(p):
    p = np.asarray(p); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for i, j in enumerate(o):
        run = max(run, min(1.0, (m - i) * p[j])); adj[j] = run
    return adj


def main():
    a = parse_args()
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load(open(a.config, encoding="utf-8"))
    lt = json.load(open(a.link_tables))
    rates = {float(k): v for k, v in lt["rates"].items()}
    fer = FER(lt["fer"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    images, names = load_test_set(cfg, None)
    ckpts = sorted(glob.glob(a.ckpt_glob))
    assert ckpts, f"no checkpoints match {a.ckpt_glob}"

    # JPEG grid: bits[r, q, i] and decoded images (shared by all seeds)
    print(f"{len(images)} test images, {len(ckpts)} classifiers, device {device}")
    bits = np.zeros((len(RESOLUTIONS), len(QUALITIES), len(images)), np.int64)
    decoded = {}
    for ri, r in enumerate(RESOLUTIONS):
        for qi, q in enumerate(QUALITIES):
            enc = [jpeg_scan(im, r, q) for im in images]
            bits[ri, qi] = [b for b, _ in enc]
            decoded[(ri, qi)] = [d for _, d in enc]
    clean = [im.resize((224, 224), Image.BILINEAR) for im in images]

    rows = []
    for ck in ckpts:
        seed = Path(ck).parent.name.replace("seed_", "")
        state = torch.load(ck, map_location="cpu")
        l2i = state.get("label_to_idx") or json.loads((Path(ck).parent / "label_map.json").read_text())
        y = np.array([l2i[n] for n in names])
        fb_cls = Counter(y.tolist()).most_common(1)[0][0]           # as in run_e2_baseline.py
        fb = (y == fb_cls).astype(float)
        model = build_model(cfg, num_classes=len(l2i), channel=None).to(device)
        model.load_state_dict(state["model"]); model.eval()
        correct = np.zeros(bits.shape, float)
        for (ri, qi), ims in decoded.items():
            correct[ri, qi] = predict(model, ims, device, a.batch_size) == y
        clean_acc = float((predict(model, clean, device, a.batch_size) == y).mean())
        rows.append(dict(seed=seed, scheme="clean_uncompressed", budget=0, snr=float("nan"),
                         accuracy=clean_acc, detail=""))
        for n in a.budgets:
            for snr in a.snr_points:
                bb = max((eval_bound(correct, bits, fb, int(n * 2 * rates[snr][e]), float(e))
                          for e in ["0.001", "0.01", "0.05", "0.1"]), key=lambda t: t[0])
                rows.append(dict(seed=seed, scheme="ideal_bound", budget=n, snr=snr,
                                 accuracy=bb[0], detail=json.dumps(bb[1])))
                fa = eval_fec(correct, bits, fb, n, snr, fer)
                rows.append(dict(seed=seed, scheme="conv_fec", budget=n, snr=snr,
                                 accuracy=fa[0], detail=json.dumps(fa[1])))
        print(f"seed {seed}: clean {clean_acc:.4f} | 10 dB bound@96 "
              f"{[r['accuracy'] for r in rows if r['seed']==seed and r['scheme']=='ideal_bound' and r['budget']==96 and r['snr']==10.0][0]:.4f}")

    with open(out / "per_seed.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

    # summary
    summ = []
    keys = sorted({(r["scheme"], r["budget"], r["snr"]) for r in rows}, key=str)
    for sc, n, snr in keys:
        acc = [r["accuracy"] for r in rows if r["scheme"] == sc and r["budget"] == n
               and (r["snr"] == snr or (np.isnan(snr) and np.isnan(r["snr"])))]
        m, s, lo, hi = t_ci(acc)
        det = Counter(r["detail"] for r in rows if r["scheme"] == sc and r["budget"] == n
                      and r["snr"] == snr).most_common(1)
        summ.append(dict(scheme=sc, budget=n, snr=snr, n_seeds=len(acc), accuracy_mean=round(m, 4),
                         accuracy_sd=round(s, 4), ci_lo=round(lo, 4), ci_hi=round(hi, 4),
                         modal_config=det[0][0] if det else ""))
    with open(out / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summ[0])); w.writeheader(); w.writerows(summ)

    # paired comparison with the semantic A2 policy (seed-matched)
    sem = {}
    if a.semantic_root:
        for p in glob.glob(str(Path(a.semantic_root) / "seed_*" / "snr_sweep.csv")):
            sd = Path(p).parent.name.replace("seed_", "")
            for r in csv.DictReader(open(p)):
                sem[(sd, float(r["snr_db"]))] = float(r["accuracy"])
        from scipy import stats
        prow = []
        for sc in ["ideal_bound", "conv_fec"]:
            for n in a.budgets:
                block = []
                for snr in a.snr_points:
                    d = [sem[(r["seed"], snr)] - r["accuracy"] for r in rows
                         if r["scheme"] == sc and r["budget"] == n and r["snr"] == snr and (r["seed"], snr) in sem]
                    if len(d) < 2:
                        continue
                    m, s, lo, hi = t_ci(d)
                    p = stats.ttest_1samp(d, 0.0).pvalue
                    block.append(dict(scheme=sc, budget=n, snr=snr, n=len(d), diff_semantic_minus_conv=round(m, 4),
                                      sd=round(s, 4), ci_lo=round(lo, 4), ci_hi=round(hi, 4), p=p,
                                      dz=round(m / s, 3) if s > 0 else float("inf")))
                if block:
                    for b, ph in zip(block, holm([b["p"] for b in block])):
                        b["p_holm"] = ph
                    prow += block
        if prow:
            with open(out / "paired_vs_semantic.csv", "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(prow[0])); w.writeheader(); w.writerows(prow)

    make_figure(summ, sem, a, out)
    write_macros(summ, sem, rows, a, out)
    print(f"wrote {out}")


def write_macros(summ, sem, rows, a, out, snr=10.0):
    """LaTeX macros consumed by main.tex (\\input{fec_bound_macros.tex})."""
    def get(sc, n):
        r = [x for x in summ if x["scheme"] == sc and x["budget"] == n and x["snr"] == snr]
        return r[0] if r else None
    sem10 = float(np.mean([v for (s, g), v in sem.items() if g == snr])) if sem else 0.7788
    clean = [x for x in summ if x["scheme"] == "clean_uncompressed"][0]
    paired = {}
    pfile = out / "paired_vs_semantic.csv"
    if pfile.exists():
        for r in csv.DictReader(open(pfile)):
            paired[(r["scheme"], int(r["budget"]), float(r["snr"]))] = r
    m = {"CleanAcc": f"{clean['accuracy_mean']:.4f}\\pm{clean['accuracy_sd']:.4f}"}
    tag = {96: "A", 768: "B", 6144: "C", 24576: "D"}
    for n, t in tag.items():
        for sc, nm in [("ideal_bound", "Bound"), ("conv_fec", "Fec")]:
            g = get(sc, n)
            if g is None:
                continue
            m[f"{nm}Acc{t}"] = f"{g['accuracy_mean']:.4f}\\pm{g['accuracy_sd']:.4f}"
            m[f"{nm}Gap{t}"] = f"{100 * (sem10 - g['accuracy_mean']):.1f}"
            d = json.loads(g["modal_config"]) if g["modal_config"] else {}
            m[f"{nm}Res{t}"] = f"{d.get('resolution', '?')}"
            m[f"{nm}Bits{t}"] = f"{d.get('used_bits', '?')}"
            if nm == "Fec":
                m[f"FecRate{t}"] = d.get("code_rate", "?")
            pr = paired.get((sc, n, snr))
            if pr:
                m[f"{nm}PHolm{t}"] = f"{float(pr['p_holm']):.2g}"
                m[f"{nm}Dz{t}"] = f"{float(pr['dz']):.2f}"
    # smallest allocation at which the bound comes within 1 pp of / reaches the semantic accuracy
    pts = sorted((x["budget"], x["accuracy_mean"]) for x in summ if x["scheme"] == "ideal_bound" and x["snr"] == snr)
    within = [n for n, v in pts if v >= sem10 - 0.01]
    reach = [n for n, v in pts if v >= sem10]
    m["BoundWithinOnePP"] = str(within[0]) if within else f"none up to {pts[-1][0]}"
    m["BoundReaches"] = str(reach[0]) if reach else f"none up to {pts[-1][0]}"
    m["BoundWithinPhrase"] = (f"at ${within[0]}$ channel symbols" if within else
                              f"at none of the tested allocations up to ${pts[-1][0]}$ channel symbols")
    with open(out / "fec_bound_macros.tex", "w") as f:
        f.write("% generated by scripts/run_e2_fec_bound.py -- do not edit by hand\n")
        for k, v in m.items():
            f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
    verdict = ("bound stays below the semantic point up to " + str(pts[-1][0]) + " symbols"
               if not reach else f"bound reaches the semantic accuracy at {reach[0]} symbols")
    print("VERDICT (10 dB):", verdict, "| within 1 pp at:", m["BoundWithinOnePP"])


def make_figure(summ, sem, a, out, snr=10.0):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "serif", "font.size": 8})
    fig, ax = plt.subplots(figsize=(3.45, 2.9))
    for sc, lab, mk, ls in [("ideal_bound", "JPEG, error-free bound (b)", "^", "-"),
                            ("conv_fec", "JPEG + conv. code (a)", "o", "--")]:
        pts = sorted((r["budget"], r["accuracy_mean"], r["ci_lo"], r["ci_hi"]) for r in summ
                     if r["scheme"] == sc and r["snr"] == snr)
        x, m, lo, hi = map(np.array, zip(*pts))
        ax.errorbar(x, m, yerr=[m - lo, hi - m], marker=mk, ms=3.5, ls=ls, lw=1, capsize=2, label=lab)
    if a.repetition_csv:
        rr = sorted((int(r["symbol_budget"]), float(r["accuracy_mean"])) for r in csv.DictReader(open(a.repetition_csv))
                    if r["accounting"] == "scan" and float(r["snr_db"]) == snr)
        if rr:
            ax.plot(*zip(*rr), marker="s", ms=3, ls=":", lw=1, label="JPEG + repetition (no guard)")
    clean = [r for r in summ if r["scheme"] == "clean_uncompressed"]
    if clean:
        ax.axhline(clean[0]["accuracy_mean"], color="0.4", lw=0.8, ls="-.", label="Clean-image reference")
    if sem:
        v = [val for (sd, s), val in sem.items() if s == snr]
        ax.plot([a.semantic_nsym], [np.mean(v)], marker="*", ms=8, ls="none", color="k", label="Semantic, 96 sym")
    ax.set_xscale("log", base=2)
    ticks = sorted({r["budget"] for r in summ if r["budget"] > 0} | {a.semantic_nsym})
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{t}" if t < 1000 else f"{t/1024:g}k" for t in ticks], rotation=0)
    ax.minorticks_off()
    ax.set_xlabel("Channel symbols per image")
    ax.set_ylabel("Top-1 accuracy")
    ax.grid(alpha=0.3, lw=0.5)
    ax.legend(fontsize=6, loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=2, frameon=False)
    fig.tight_layout()
    fig.savefig(out / "fig_conventional_comparison.pdf")
    fig.savefig(out / "fig_conventional_comparison.png", dpi=200)


if __name__ == "__main__":
    main()
