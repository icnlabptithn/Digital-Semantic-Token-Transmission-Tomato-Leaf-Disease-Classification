#!/usr/bin/env python3
"""Reproduction check + comparison tables (degaug vs clean-trained receiver classifier). Writes to <out>."""
import glob, json, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
sys.path[:0] = ["scripts"]
from run_e2_fec_bound import holm
out = Path(sys.argv[1]); SN = [-5., 0., 5., 10., 15., 20.]
sem = {(Path(p).parent.name[5:], float(r.snr_db)): r.accuracy for p in glob.glob("runs/e1/E1_A2_static24/seed_*/snr_sweep.csv")
       for r in pd.read_csv(p).itertuples()}
D = {"degaug": pd.read_csv("runs/e2/_fec_bound/per_seed.csv"), "clean": pd.read_csv("runs/e2/_fec_bound_cleanclf/per_seed.csv")}
cp1 = []
for k, d in D.items():
    run = "E2_classifier_degaug" if k == "degaug" else "E2_classifier"
    for r in d[d.scheme == "clean_uncompressed"].itertuples():
        rec = json.load(open(f"runs/e2/{run}/seed_{r.seed}/test_metrics.json"))["accuracy"]
        cp1.append(dict(classifier=k, seed=r.seed, rerun=r.accuracy, recorded=rec, diff_images=round((r.accuracy - rec) * 426)))
cp1 = pd.DataFrame(cp1); cp1.to_csv(out / "clean_accuracy_check.csv", index=False)
for k, g in cp1.groupby("classifier"):
    print("check", k, "mean", round(g.rerun.mean(), 4), "recorded", round(g.recorded.mean(), 4), "seeds off:", dict(g[g.diff_images != 0].set_index("seed").diff_images), "max|images|", g.diff_images.abs().max())
rows = []
for sc in ["ideal_bound", "conv_fec"]:
    for n in sorted(D["degaug"].budget.unique()):
        if n == 0: continue
        for clf in ["degaug", "clean"]:
            blk = []
            for s in SN:
                x = D[clf]; x = x[(x.scheme == sc) & (x.budget == n) & (x.snr == s)]
                a = x.accuracy.to_numpy(); d = np.array([sem[(str(t.seed), s)] - t.accuracy for t in x.itertuples()])
                h = stats.t.ppf(.975, len(d) - 1) * d.std(ddof=1) / len(d) ** .5
                blk.append(dict(scheme=sc, budget=n, classifier=clf, snr=s, n=len(a), acc=a.mean(), sd=a.std(ddof=1), sem_minus=d.mean(), ci_lo=d.mean() - h, ci_hi=d.mean() + h,
                                dz=d.mean() / d.std(ddof=1), p=stats.ttest_1samp(d, 0).pvalue, sem_acc=np.mean([sem[(str(t.seed), s)] for t in x.itertuples()])))
            for b, p in zip(blk, holm([b["p"] for b in blk])): b["p_holm"] = p
            rows += blk
t = pd.DataFrame(rows); t.to_csv(out / "classifier_comparison.csv", index=False)
b = t.loc[t.groupby(["scheme", "budget", "snr"]).acc.idxmax()]; b.to_csv(out / "classifier_best_of_two.csv", index=False)
pd.set_option("display.width", 200)
for sc in ["ideal_bound", "conv_fec"]:
    print("\n", sc, "@10 dB"); x = t[(t.scheme == sc) & (t.snr == 10)]
    print(x.pivot(index="budget", columns="classifier", values=["acc", "sd", "sem_minus", "p_holm"]).to_string(float_format=lambda v: f"{v:.4g}"))
    print("best-of-two sem_minus (pp), all SNR"); print((b[b.scheme == sc].pivot(index="budget", columns="snr", values="sem_minus") * 100).round(1).to_string())
    for s in SN:
        y = b[(b.scheme == sc) & (b.snr == s)].sort_values("budget"); m = y.sem_acc.iloc[0]
        w = y[y.acc >= m - .01].budget.tolist(); r = y[y.acc >= m].budget.tolist()
        print(sc, f"{s:+.0f} dB: within 1 pp from", w[0] if w else None, "| reaches from", r[0] if r else None, "| sem", round(m, 4))
