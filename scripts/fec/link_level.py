"""Link-level tables for the conventional-reference analysis.

    python scripts/fec/link_level.py --out runs/e2/_link_tables/link_tables.json

Contents
  * NumPy port of TR38901Rel19TDLChannel(equalize=True) in channels/digital_channels.py
    (mode="as_impl"), plus cyclic-prefix ("cp") and zero-padding ("zp") variants.
  * Per-frame QPSK-constrained mutual information and eps-outage code rates (option b).
  * K=7 (171,133)_8 convolutional code, 802.11 puncturing, soft Viterbi (option a).
  * Coded-frame simulation over the released channel with a 9-symbol zero guard.
"""
from __future__ import annotations
import numpy as np

TDLC_DELAYS = np.array([0.0000, 0.2099, 0.2219, 0.2329, 0.2176, 0.6366, 0.6448, 0.6560,
                        0.6584, 0.7935, 0.8213, 0.9336, 1.2285, 1.3083, 2.1704])
TDLC_PDB = np.array([-4.4, -1.2, -3.5, -5.2, -2.5, 0.0, -2.2, -3.9, -7.4, -7.1,
                     -10.7, -11.1, -5.1, -6.8, -8.7])


def tap_power_vec(ds_ns=100.0, ts_ns=25.0):
    s = np.round(TDLC_DELAYS * ds_ns / ts_ns).astype(int)
    p = 10 ** (TDLC_PDB / 10); p /= p.sum()
    v = np.zeros(s.max() + 1)
    for si, pi in zip(s, p):
        v[si] += pi
    return v


def draw_taps(B, pv, rng):
    std = np.sqrt(pv / 2)
    h = (rng.standard_normal((B, len(pv))) + 1j * rng.standard_normal((B, len(pv)))) * std
    h /= np.sqrt((np.abs(h) ** 2).sum(1, keepdims=True))
    return h


def channel(s, snr_db, rng, ds_ns=100.0, mode="as_impl", h=None, return_h=False):
    B, N = s.shape
    pv = tap_power_vec(ds_ns)
    L = len(pv)
    if h is None:
        h = draw_taps(B, pv, rng)
    snr = 10 ** (snr_db / 10)
    sig = np.sqrt(1 / (2 * snr))
    if mode == "as_impl":
        F = N + L - 1
        y = np.fft.ifft(np.fft.fft(s, F) * np.fft.fft(h, F))[:, :N]
        y = y + sig * (rng.standard_normal(y.shape) + 1j * rng.standard_normal(y.shape))
        H = np.fft.fft(h, F); Y = np.fft.fft(y, F)
        r = np.fft.ifft(np.conj(H) / (np.abs(H) ** 2 + 1 / snr) * Y)[:, :N]
    elif mode == "cp":
        H = np.fft.fft(h, N)
        y = np.fft.ifft(np.fft.fft(s, N) * H)
        y = y + sig * (rng.standard_normal(y.shape) + 1j * rng.standard_normal(y.shape))
        r = np.fft.ifft(np.conj(H) / (np.abs(H) ** 2 + 1 / snr) * np.fft.fft(y, N))
    elif mode == "zp":
        F = N + L - 1
        H = np.fft.fft(h, F)
        y = np.fft.ifft(np.fft.fft(s, F) * H)
        y = y + sig * (rng.standard_normal(y.shape) + 1j * rng.standard_normal(y.shape))
        r = np.fft.ifft(np.conj(H) / (np.abs(H) ** 2 + 1 / snr) * np.fft.fft(y, F))[:, :N]
    else:
        raise ValueError(mode)
    return (r, h) if return_h else r


def qpsk_mod(bits):
    b = bits.reshape(bits.shape[0], -1, 2).astype(float)
    return ((1 - 2 * b[..., 0]) + 1j * (1 - 2 * b[..., 1])) / np.sqrt(2)


def qpsk_hard(r):
    return np.stack([(r.real < 0), (r.imag < 0)], -1).reshape(r.shape[0], -1).astype(np.uint8)

# ---------------- QPSK mutual information ----------------
gh_x, gh_w = np.polynomial.hermite.hermgauss(80)
def c_bpsk(g):                       # BPSK capacity, real SNR g (bits per real dim)
    g = np.atleast_1d(g)[..., None]
    n = np.sqrt(2) * gh_x
    v = np.log2(1 + np.exp(np.clip(-2 * g - 2 * np.sqrt(g) * n, -700, 700)))
    return 1 - (v * gh_w).sum(-1) / np.sqrt(np.pi)
GRID = np.linspace(-30, 50, 4001)
CTAB = c_bpsk(10 ** (GRID / 10))
def c_qpsk(snr_lin):                 # Gray QPSK BICM = 2 * BPSK(snr)
    return 2 * np.interp(10 * np.log10(np.maximum(snr_lin, 1e-30)), GRID, CTAB)


# ---------------- convolutional code ----------------
G = (0o171, 0o133)
K = 7; NS = 64
PUNCT = {"1/2": np.array([[1], [1]]), "2/3": np.array([[1, 1], [1, 0]]), "3/4": np.array([[1, 1, 0], [1, 0, 1]])}
RATE = {"1/2": 0.5, "2/3": 2 / 3, "3/4": 0.75}
parity = np.array([bin(i).count("1") & 1 for i in range(128)], np.uint8)
# trellis: for next state ns and predecessor index x in {0,1}
ns_ = np.arange(NS)
b_ns = ns_ >> 5
prev = np.stack([((ns_ & 31) << 1) | 0, ((ns_ & 31) << 1) | 1], 1)          # [64, 2]
sr = (b_ns[:, None] << 6) | prev
out0 = parity[sr & G[0]].astype(np.float32); out1 = parity[sr & G[1]].astype(np.float32)
sgn0 = 1 - 2 * out0; sgn1 = 1 - 2 * out1                                     # [64, 2]

def encode(bits):                       # bits [B, k] (with 6 zero tail bits appended inside)
    B, k = bits.shape
    u = np.concatenate([bits, np.zeros((B, K - 1), np.uint8)], 1)
    st = np.zeros(B, np.int64); c = np.zeros((B, u.shape[1], 2), np.uint8)
    for t in range(u.shape[1]):
        s = (u[:, t].astype(np.int64) << 6) | st
        c[:, t, 0] = parity[s & G[0]]; c[:, t, 1] = parity[s & G[1]]
        st = s >> 1
    return c                              # [B, k+6, 2]

def puncture(c, rate):
    P = PUNCT[rate]; T = c.shape[1]
    mask = np.tile(P.T, (int(np.ceil(T / P.shape[1])), 1))[:T].astype(bool)   # [T, 2]
    return c[:, mask], mask

def n_coded(k, rate):
    T = k + K - 1; P = PUNCT[rate]
    mask = np.tile(P.T, (int(np.ceil(T / P.shape[1])), 1))[:T]
    return int(mask.sum())

def viterbi(llr, mask, k):
    """llr: [B, n_punct] (positive -> bit 0); returns decoded [B, k]."""
    B = llr.shape[0]; T = mask.shape[0]
    L = np.zeros((B, T, 2), np.float32); L[:, mask] = llr
    pm = np.full((B, NS), -1e9, np.float32); pm[:, 0] = 0
    dec = np.zeros((T, B, 8), np.uint8)
    for t in range(T):
        bm = L[:, t, 0, None, None] * sgn0 + L[:, t, 1, None, None] * sgn1     # [B,64,2]
        cand = pm[:, prev] + bm                                                 # [B,64,2]
        d = cand[..., 1] > cand[..., 0]
        pm = np.where(d, cand[..., 1], cand[..., 0])
        dec[t] = np.packbits(d, axis=1)
    st = np.zeros(B, np.int64)                       # terminated trellis -> state 0
    out = np.zeros((B, T), np.uint8); ar = np.arange(B)
    for t in range(T - 1, -1, -1):
        d = np.unpackbits(dec[t], axis=1)[ar, st]
        out[:, t] = st >> 5
        st = ((st & 31) << 1) | d
    return out[:, :k]

def crc16(bits):                          # CRC-16-CCITT over bit rows -> [B,16]
    B, k = bits.shape; reg = np.full(B, 0xFFFF, np.int64)
    for t in range(k):
        fb = ((reg >> 15) & 1) ^ bits[:, t]
        reg = ((reg << 1) & 0xFFFF) ^ (fb * 0x1021)
    return ((reg[:, None] >> np.arange(15, -1, -1)) & 1).astype(np.uint8)


# ---------------- coded frame over the released channel ----------------
GUARD = 9            # L-1 zero symbols appended (zero-padding guard), counted in N_sym
CRC = 16

def frame_symbols(k, rate):
    if rate == "1/4":
        nc = 2 * n_coded(k + CRC, "1/2")
    else:
        nc = n_coded(k + CRC, rate)
    return int(np.ceil(nc / 2)) + GUARD

def sim(k, rate, snr, F, rng, guard=True):
    kk = k + CRC
    b = rng.integers(0, 2, (F, kk)).astype(np.uint8)
    base = "1/2" if rate == "1/4" else rate
    c, m = puncture(encode(b), base)
    if rate == "1/4":
        c = np.concatenate([c, c], 1)
    n = c.shape[1]; perm = np.random.default_rng(123 + n).permutation(n)
    ci = c[:, perm]
    if n % 2: ci = np.concatenate([ci, np.zeros((F, 1), np.uint8)], 1)
    s = qpsk_mod(ci)
    if guard: s = np.concatenate([s, np.zeros((F, GUARD), complex)], 1)
    r = channel(s, snr, rng, mode="as_impl")
    if guard: r = r[:, :-GUARD]
    llr = np.stack([r.real, r.imag], -1).reshape(F, -1)[:, :n].astype(np.float32)
    l = np.empty_like(llr); l[:, perm] = llr
    if rate == "1/4":
        h = l.shape[1] // 2; l = l[:, :h] + l[:, h:]
    d = viterbi(l, m, kk)
    return float((d != b).any(1).mean())


# ---------------- table generation ----------------
import json, time, argparse
SNRS = [-5, 0, 5, 10, 15, 20]
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="runs/e2/_link_tables/link_tables.json"); a = ap.parse_args()
    rng = np.random.default_rng(2026)
    pv = tap_power_vec(100.0)
    rates = {}
    for snr in SNRS:
        g = 10 ** (snr / 10); h = draw_taps(100000, pv, rng)
        H2 = np.abs(np.fft.fft(h, 256)) ** 2
        I = np.maximum(c_qpsk(g * H2).mean(1), c_qpsk(1 / (1 / (1 + g * H2)).mean(1) - 1))
        rates[snr] = {str(e): float(np.quantile(I, e) / 2) for e in [0.001, 0.01, 0.05, 0.1]}
        rates[snr]["mean_bits_per_symbol"] = float(I.mean())
        print("rate", snr, rates[snr], flush=True)
    ks = sorted(set(int(round(32 * 2 ** (i / 2))) for i in range(0, 21)))   # 32 .. 32768
    fer = []
    t0 = time.time()
    for snr in SNRS:
        for rate in ["1/4", "1/2", "2/3", "3/4"]:
            dead = False
            for k in ks:
                if dead:
                    fer.append(dict(snr=snr, rate=rate, k=k, F=0, fer=1.0, n_sym=frame_symbols(k, rate))); continue
                F = 400 if k <= 4096 else 160
                f = sim(k, rate, snr, F, rng)
                fer.append(dict(snr=snr, rate=rate, k=k, F=F, fer=f, n_sym=frame_symbols(k, rate)))
                print(f"{time.time()-t0:5.0f}s {snr} {rate} k={k} N={frame_symbols(k, rate)} FER={f:.4f}", flush=True)
                dead = f >= 0.999 and k >= 256
    json.dump({"rates": rates, "fer": fer,
               "notes": "compact TDL-C-derived, DS=100ns, Ts=25ns, unit-energy taps, genie FD-MMSE; "
                        "fer: K=7 conv code + CRC16 + 9-symbol guard over released channel"},
              open(a.out, "w"), indent=0)

if __name__ == "__main__":
    main()
