#!/usr/bin/env python3
"""Checks: torch channel BER vs edge.json, and JPEG decode failures (JPEG decode failures, full test set, released torch channel)."""
import csv, json, sys
from pathlib import Path
import numpy as np, torch, yaml
ROOT = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import run_e2_baseline as E
from channels import build_channel
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); torch.manual_seed(2026); np.random.seed(2026)
ch = build_channel(yaml.safe_load(open(ROOT / "configs/e1/E1_A4_gate_csi.yaml", encoding="utf-8"))).to(dev)
print("channel", type(ch).__name__, "DS", ch.delay_spread_ns, "equalize", ch.equalize, "L", len(ch.tap_power_vec))
edge = json.load(open(ROOT / "runs/e2/_link_tables/edge.json")); rows = []
for N in (96, 196):
    for snr in (5.0, 10.0, 20.0):
        err = torch.zeros(N, device=dev); tot = 0
        for _ in range(20):
            b = torch.randint(0, 2, (5000, 2 * N), device=dev).float()
            r, _x = ch(E.modulate(b, "qpsk"), snr); bh = E.demodulate(r, "qpsk")[:, :2 * N]
            err += (bh.round() != b).float().view(5000, N, 2).mean(2).sum(0); tot += 5000
        pos = (err / tot).cpu().numpy(); ref = edge[f"as_impl_N{N}_snr{int(snr)}"]
        rows.append(dict(N=N, snr=snr, ber_torch=float(pos.mean()), ber_numpy=ref["ber"], last9_torch=float(pos[-9:].mean()),
                         last9_numpy=ref["ber_last9"], rest_torch=float(pos[:-9].mean()), rest_numpy=ref["ber_first_N_minus9"]))
        print(rows[-1], flush=True)
csv.DictWriter(f := open(out / "channel_ber.csv", "w", newline=""), fieldnames=list(rows[0])).writeheader()
csv.DictWriter(f, fieldnames=list(rows[0])).writerows(rows); f.close()
# JPEG decode failures
cfg = yaml.safe_load(open(ROOT / "configs/e2/E2_classifier_degaug.yaml", encoding="utf-8"))
images, _n = E.load_test_set(cfg, None); rows = []
pay = [E.split_jpeg(E.jpeg_encode(im, 16, 75)) for im in images]
for guard in (0, 9):
    for snr in (10.0, 20.0):
        fails = []
        for rep in range(10):
            fails.append(np.mean([E.decode_image(E.transmit(s, ch, snr, "qpsk", 8, dev, guard=guard)[0], h, 224) is None for h, s in pay]))
        rows.append(dict(guard=guard, snr=snr, n_images=len(images), reps=10, fail_mean=float(np.mean(fails)), fail_sd=float(np.std(fails, ddof=1))))
        print(rows[-1], flush=True)
with open(out / "jpeg_decode_fail.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
