"""Toy illustration on synthetic data. How much should a fixed weight trust a
per-state, group-derived local advantage?

Inspired by Wang et al., AdaStep: Adaptive Step Credit Weighting for Agentic
Reinforcement Learning (arXiv:2610.03223). This script does not reproduce
that paper or any of its numbers. Every setting here (state types, success
probabilities, lengths, group size, weight grid) is a choice made for this
toy only.

Toy setup
---------
At an anchor state, an agent picks one of two actions (good or bad) with
equal probability. After the action, the episode succeeds with probability
p_good or p_bad. On success the return is GAMMA ** L, where the remaining
length L is random. On failure the return is 0. A group of GROUP_SIZE rollouts
visits the same anchor state.

  local advantage  = rollout return minus the group mean return
  latent advantage = Q(s, a) - V(s), computed exactly from the toy model

We scale the local advantage by a fixed weight w and measure the mean squared
error (MSE) against the latent advantage. We repeat this for four state types
that differ in how much of the return variation the action explains.

Dependencies: none beyond the Python 3 standard library. The simulation uses
the stdlib `random` module with a fixed seed, so results.json is identical
across runs and machines. If matplotlib is installed it is used for the
figure; otherwise a built-in stdlib PNG renderer draws the same two panels.

Run:  python3 src/run_demo.py
Outputs go to results/ at the repo root (the parent of src/).
"""
import json
import math
import os
import random
import struct
import zlib

try:  # optional; only used for a nicer figure
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAVE_MPL = True
except Exception:  # pragma: no cover - fallback path
    HAVE_MPL = False

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(ROOT, "results")

GAMMA = 0.95          # discount per remaining step (toy choice)
L0 = 5                # minimum remaining length after the anchor state
GROUP_SIZE = 6        # rollouts sharing one anchor state (toy choice)
N_GROUPS = 20000      # simulated groups per state type
SEED = 0
W_GRID = [1.5 * i / 60 for i in range(61)]   # 0.0 .. 1.5 in steps of 0.025

# name: (p_good, p_bad, extra length spread). Toy choices only.
STATE_TYPES = {
    "decisive": (0.95, 0.05, 0),
    "moderate": (0.70, 0.40, 6),
    "weak": (0.60, 0.50, 12),
    "irrel": (0.50, 0.50, 12),
}
LABELS = {"decisive": "decisive", "moderate": "moderate",
          "weak": "weak", "irrel": "irrelevant"}


# ---------------------------------------------------------------------------
# Simulation and statistics (pure standard library)
# ---------------------------------------------------------------------------

def simulate(p_good, p_bad, spread, rng):
    """Simulate N_GROUPS groups at one anchor state type.

    Instead of storing every rollout, accumulate the sufficient statistics
    needed for all diagnostics (MSE is quadratic in w, so sums of a*a, a*t
    and t*t give the whole curve exactly). Toy illustration, synthetic data.
    """
    disc_table = [GAMMA ** (L0 + k) for k in range(spread + 1)]
    disc = sum(disc_table) / len(disc_table)     # E[GAMMA ** L]
    q_good, q_bad = p_good * disc, p_bad * disc
    v = 0.5 * (q_good + q_bad)
    t_good, t_bad = q_good - v, q_bad - v        # exact latent advantages
    m = spread + 1
    rand = rng.random

    n = n_good = n_nz = n_flip = 0
    s_aa = s_at = s_tt = sum_a = sum_good = sum_bad = 0.0
    goods = [False] * GROUP_SIZE
    rets = [0.0] * GROUP_SIZE
    for _ in range(N_GROUPS):
        for j in range(GROUP_SIZE):
            g = rand() < 0.5
            s = rand() < (p_good if g else p_bad)
            k = int(rand() * m)                  # always drawn: fixed RNG use
            goods[j] = g
            rets[j] = disc_table[k] if s else 0.0
        mean = sum(rets) / GROUP_SIZE
        for j in range(GROUP_SIZE):
            a = rets[j] - mean                   # group-relative local adv.
            if goods[j]:
                t = t_good
                n_good += 1
                sum_good += a
            else:
                t = t_bad
                sum_bad += a
            n += 1
            sum_a += a
            s_aa += a * a
            s_at += a * t
            s_tt += t * t
            if t != 0.0:
                n_nz += 1
                if a * t < 0.0:
                    n_flip += 1
    return {"n": n, "n_good": n_good, "n_nz": n_nz, "n_flip": n_flip,
            "s_aa": s_aa, "s_at": s_at, "s_tt": s_tt, "sum_a": sum_a,
            "sum_good": sum_good, "sum_bad": sum_bad}


def mse(acc, w):
    """MSE of w * a_local against a_true, from the accumulated sums."""
    val = (w * w * acc["s_aa"] - 2.0 * w * acc["s_at"] + acc["s_tt"]) / acc["n"]
    return max(val, 0.0)


def action_share(acc):
    """Fraction of Var(a_local) explained by the action taken.

    Between-action variance of a_local divided by its total (population)
    variance, i.e. an R^2 for a_local regressed on the action. In [0, 1].
    """
    n = acc["n"]
    mean_all = acc["sum_a"] / n
    total = acc["s_aa"] / n - mean_all ** 2
    if total <= 0.0:
        return 0.0
    between = 0.0
    n_bad = n - acc["n_good"]
    for cnt, s in ((acc["n_good"], acc["sum_good"]), (n_bad, acc["sum_bad"])):
        if cnt:
            between += (cnt / n) * (s / cnt - mean_all) ** 2
    return between / total


def summarize(acc):
    """Per-state-type diagnostics for the toy.

    w_best: least-squares weight, the minimizer of MSE over w.
    share:  fraction of local-advantage variance explained by the action.
    flip:   fraction of rollouts whose local advantage has the opposite
            sign to the latent advantage (only where latent is nonzero).
    curve:  MSE at each weight in W_GRID.
    """
    w_best = acc["s_at"] / acc["s_aa"]
    flip = acc["n_flip"] / acc["n_nz"] if acc["n_nz"] else float("nan")
    curve = [mse(acc, w) for w in W_GRID]
    return {"w_best": w_best, "share": action_share(acc), "flip": flip,
            "curve": curve}


# ---------------------------------------------------------------------------
# Figure, matplotlib version
# ---------------------------------------------------------------------------

def make_figure_mpl(stats, w_pool, path):
    """Two panels. (a) MSE versus fixed weight. (b) best weight vs action share."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.5, 4.5))
    styles = ["-", "--", "-.", ":"]
    markers = ["o", "s", "^", "x"]
    for (name, st), ls, mk in zip(stats.items(), styles, markers):
        ax1.plot(W_GRID, st["curve"], color="black", linestyle=ls,
                 marker=mk, markevery=10, markersize=4, label=LABELS[name])
    ax1.axvline(1.0, color="0.5", linestyle=":", linewidth=1)
    ax1.axvline(w_pool, color="0.5", linestyle="--", linewidth=1)
    top = ax1.get_ylim()[1]
    ax1.text(1.02, 0.92 * top, "w = 1", fontsize=7, color="0.3")
    ax1.text(w_pool + 0.02, 0.80 * top, "pooled w", fontsize=7, color="0.3")
    ax1.set_xlabel("fixed weight w on local advantage")
    ax1.set_ylabel("MSE vs latent step advantage")
    ax1.set_title("(a) error of w * local advantage", fontsize=9)
    ax1.legend(fontsize=7, title="state type", title_fontsize=7)

    names = list(stats.keys())
    x = list(range(len(names)))
    wb = [stats[n]["w_best"] for n in names]
    sh = [stats[n]["share"] for n in names]
    ax2.bar([i - 0.18 for i in x], wb, 0.36, color="white",
            edgecolor="black", hatch="//", label="MSE-best fixed w")
    ax2.bar([i + 0.18 for i in x], sh, 0.36, color="0.65", edgecolor="black",
            label="action share of variance")
    ax2.axhline(w_pool, color="black", linestyle="--", linewidth=1,
                label="pooled w (one weight for all)")
    ax2.set_xticks(x)
    ax2.set_xticklabels([LABELS[n] for n in names], fontsize=8)
    ax2.set_ylabel("value")
    ax2.set_ylim(0, 1.05)
    ax2.set_title("(b) best weight vs action share", fontsize=9)
    ax2.legend(fontsize=7)

    fig.suptitle("Synthetic data, toy illustration: weighting a local "
                 "step advantage", fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(path, dpi=120)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure, stdlib fallback (tiny raster canvas + PNG writer)
# ---------------------------------------------------------------------------

# 3x5 bitmap font, rows top to bottom, '1' = pixel on.
FONT = {
    "A": "010101111101101", "B": "110101110101110", "C": "011100100100011",
    "D": "110101101101110", "E": "111100110100111", "F": "111100110100100",
    "G": "011100101101011", "H": "101101111101101", "I": "111010010010111",
    "J": "001001001101010", "K": "101101110101101", "L": "100100100100111",
    "M": "101111111101101", "N": "110101101101101", "O": "010101101101010",
    "P": "110101110100100", "Q": "010101101110011", "R": "110101110101101",
    "S": "011100010001110", "T": "111010010010010", "U": "101101101101111",
    "V": "101101101101010", "W": "101101111111101", "X": "101101010101101",
    "Y": "101101010010010", "Z": "111001010100111",
    "0": "111101101101111", "1": "010110010010111", "2": "110001010100111",
    "3": "110001010001110", "4": "101101111001001", "5": "111100110001110",
    "6": "011100111101111", "7": "111001010010010", "8": "111101111101111",
    "9": "111101111001110",
    ".": "000000000000010", ",": "000000000010100", "-": "000000111000000",
    "=": "000111000111000", "(": "001010010010001", ")": "100010010010100",
    "/": "001001010100100", "*": "000101010101000", ":": "000010000010000",
    " ": "000000000000000",
}


class Canvas:
    """Minimal RGB raster with lines, boxes, text and PNG output."""

    def __init__(self, w, h):
        self.w, self.h = w, h
        self.px = bytearray(b"\xff" * (w * h * 3))

    def fill(self, x0, y0, x1, y1, c):
        xa, xb = sorted((int(round(x0)), int(round(x1))))
        ya, yb = sorted((int(round(y0)), int(round(y1))))
        xa, xb = max(xa, 0), min(xb, self.w - 1)
        ya, yb = max(ya, 0), min(yb, self.h - 1)
        if xa > xb or ya > yb:
            return
        row = bytes(c) * (xb - xa + 1)
        for y in range(ya, yb + 1):
            i = (y * self.w + xa) * 3
            self.px[i:i + len(row)] = row

    def box(self, x0, y0, x1, y1, c, width=1):
        self.line(x0, y0, x1, y0, c, width)
        self.line(x1, y0, x1, y1, c, width)
        self.line(x1, y1, x0, y1, c, width)
        self.line(x0, y1, x0, y0, c, width)

    def line(self, x0, y0, x1, y1, c, width=1, dash=None):
        x0, y0 = int(round(x0)), int(round(y0))
        x1, y1 = int(round(x1)), int(round(y1))
        dx, dy = abs(x1 - x0), -abs(y1 - y0)
        sx = 1 if x0 < x1 else -1
        sy = 1 if y0 < y1 else -1
        err, step, h = dx + dy, 0, width // 2
        while True:
            if dash is None or step % (dash[0] + dash[1]) < dash[0]:
                self.fill(x0 - h, y0 - h, x0 - h + width - 1,
                          y0 - h + width - 1, c)
            if x0 == x1 and y0 == y1:
                break
            e2 = 2 * err
            if e2 >= dy:
                err += dy
                x0 += sx
            if e2 <= dx:
                err += dx
                y0 += sy
            step += 1

    @staticmethod
    def text_width(s, scale=2):
        return len(s) * 4 * scale - scale

    def text(self, x, y, s, c=(0, 0, 0), scale=2):
        x, y = int(round(x)), int(round(y))
        for ch in s.upper():
            g = FONT.get(ch, FONT[" "])
            for r in range(5):
                for col in range(3):
                    if g[r * 3 + col] == "1":
                        self.fill(x + col * scale, y + r * scale,
                                  x + col * scale + scale - 1,
                                  y + r * scale + scale - 1, c)
            x += 4 * scale

    def save(self, path):
        stride = self.w * 3
        raw = bytearray()
        for y in range(self.h):
            raw.append(0)
            raw += self.px[y * stride:(y + 1) * stride]

        def chunk(tag, data):
            return (struct.pack(">I", len(data)) + tag + data +
                    struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))

        png = (b"\x89PNG\r\n\x1a\n" +
               chunk(b"IHDR", struct.pack(">IIBBBBB", self.w, self.h,
                                          8, 2, 0, 0, 0)) +
               chunk(b"IDAT", zlib.compress(bytes(raw), 9)) +
               chunk(b"IEND", b""))
        with open(path, "wb") as f:
            f.write(png)


BLACK, GRAY, LIGHT = (0, 0, 0), (128, 128, 128), (200, 200, 200)
COLORS = [(0, 0, 0), (31, 119, 180), (255, 127, 14), (44, 160, 44)]


def make_figure_stdlib(stats, w_pool, path):
    """Same two panels as the matplotlib version, drawn with the stdlib."""
    cv = Canvas(960, 560)
    cv.text(20, 12, "SYNTHETIC DATA, TOY ILLUSTRATION: WEIGHTING A LOCAL "
                    "STEP ADVANTAGE")
    names = list(stats.keys())

    # Panel (a): MSE versus fixed weight.
    L, T, R, B = 90, 70, 440, 400
    ymax = max(max(st["curve"]) for st in stats.values()) * 1.05
    w_lo, w_hi = W_GRID[0], W_GRID[-1]

    def pxa(w):
        return L + (w - w_lo) / (w_hi - w_lo) * (R - L)

    def pya(v):
        return B - v / ymax * (B - T)

    cv.text(L, 44, "(A) MSE OF W * LOCAL ADV VS LATENT")
    for w in (0.0, 0.5, 1.0, 1.5):
        x = pxa(w)
        cv.line(x, B, x, B + 5, BLACK)
        lab = "%.1f" % w
        cv.text(x - cv.text_width(lab) / 2, B + 10, lab)
    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        v = frac * ymax
        y = pya(v)
        cv.line(L - 5, y, L, y, BLACK)
        lab = "%.3f" % v
        cv.text(L - 10 - cv.text_width(lab), y - 5, lab)
    for (name, st), col in zip(stats.items(), COLORS):
        pts = [(pxa(w), pya(m)) for w, m in zip(W_GRID, st["curve"])]
        for (xa, ya), (xb, yb) in zip(pts, pts[1:]):
            cv.line(xa, ya, xb, yb, col, width=2)
    cv.line(pxa(1.0), T, pxa(1.0), B, GRAY, dash=(2, 4))
    cv.line(pxa(w_pool), T, pxa(w_pool), B, GRAY, dash=(8, 5))
    cv.text(pxa(1.0) + 4, T + 6, "W=1", GRAY)
    cv.text(pxa(w_pool) + 4, T + 22, "POOLED W", GRAY)
    cv.box(L, T, R, B, BLACK)
    cv.text(L, B + 30, "FIXED WEIGHT W ON LOCAL ADVANTAGE")
    for i, (name, col) in enumerate(zip(names, COLORS)):
        y = B + 56 + i * 18
        cv.fill(L, y + 1, L + 20, y + 8, col)
        cv.text(L + 28, y, LABELS[name])

    # Panel (b): best weight vs action share.
    L, T, R, B = 560, 70, 920, 400
    top = 1.05

    def pyb(v):
        return B - min(max(v, 0.0), top) / top * (B - T)

    cv.text(L, 44, "(B) BEST WEIGHT VS ACTION SHARE")
    for v in (0.0, 0.25, 0.5, 0.75, 1.0):
        y = pyb(v)
        cv.line(L - 5, y, L, y, BLACK)
        lab = "%.2f" % v
        cv.text(L - 10 - cv.text_width(lab), y - 5, lab)
    slot = (R - L) / len(names)
    bw = slot * 0.36
    c_wb, c_sh = (120, 160, 210), (165, 165, 165)
    for i, name in enumerate(names):
        cx = L + (i + 0.5) * slot
        for off, val, col in ((-0.5, stats[name]["w_best"], c_wb),
                              (0.5, stats[name]["share"], c_sh)):
            x0 = cx + off * bw - bw / 2
            x1 = x0 + bw
            y = pyb(val)
            if y < B:
                cv.fill(x0, y, x1, B, col)
                cv.box(x0, y, x1, B, BLACK)
        lab = LABELS[name]
        cv.text(cx - cv.text_width(lab) / 2, B + 10, lab)
    cv.line(L, pyb(w_pool), R, pyb(w_pool), BLACK, dash=(8, 5))
    cv.box(L, T, R, B, BLACK)
    legend = [("MSE-BEST FIXED W", c_wb), ("ACTION SHARE OF VARIANCE", c_sh),
              ("POOLED W (ONE WEIGHT FOR ALL)", None)]
    for i, (lab, col) in enumerate(legend):
        y = B + 56 + i * 18
        if col is None:
            cv.line(L, y + 4, L + 20, y + 4, BLACK, dash=(6, 3))
        else:
            cv.fill(L, y, L + 20, y + 9, col)
            cv.box(L, y, L + 20, y + 9, BLACK)
        cv.text(L + 28, y, lab)
    cv.save(path)


def make_figure(stats, w_pool, path):
    if HAVE_MPL:
        make_figure_mpl(stats, w_pool, path)
    else:
        make_figure_stdlib(stats, w_pool, path)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    """Run the toy sweep, print a summary, write results.json and figure.png."""
    rng = random.Random(SEED)
    accs, stats = {}, {}
    for name, (pg, pb, spread) in STATE_TYPES.items():
        accs[name] = simulate(pg, pb, spread, rng)
        stats[name] = summarize(accs[name])

    # One weight shared by all state types (equal sample counts per type).
    w_pool = (sum(a["s_at"] for a in accs.values()) /
              sum(a["s_aa"] for a in accs.values()))

    ratio = {}
    print("Toy illustration on synthetic data (seed %d)" % SEED)
    print("%-11s %7s %7s %7s %9s %9s %9s" % (
        "state", "w_best", "share", "flip", "mse(best)", "mse(pool)",
        "mse(w=1)"))
    for name, acc in accs.items():
        st = stats[name]
        own = mse(acc, st["w_best"])
        pooled = mse(acc, w_pool)
        unit = mse(acc, 1.0)
        ratio[name] = pooled / own if own > 0 else float("inf")
        flip_str = "   n/a" if math.isnan(st["flip"]) else "%7.3f" % st["flip"]
        print("%-11s %7.3f %7.3f %7s %9.5f %9.5f %9.5f" % (
            LABELS[name], st["w_best"], st["share"], flip_str, own,
            pooled, unit))
    print("pooled weight shared by all types: %.3f" % w_pool)
    print("MSE ratio pooled / own best: decisive %.2f, weak %.2f" % (
        ratio["decisive"], ratio["weak"]))

    os.makedirs(RESULTS_DIR, exist_ok=True)
    results = {
        "w_best_decisive": round(stats["decisive"]["w_best"], 4),
        "w_best_moderate": round(stats["moderate"]["w_best"], 4),
        "w_best_weak": round(stats["weak"]["w_best"], 4),
        "w_best_irrel": round(stats["irrel"]["w_best"], 4),
        "w_pooled": round(w_pool, 4),
        "share_decisive": round(stats["decisive"]["share"], 4),
        "share_moderate": round(stats["moderate"]["share"], 4),
        "share_weak": round(stats["weak"]["share"], 4),
        "flip_moderate": round(stats["moderate"]["flip"], 4),
        "flip_weak": round(stats["weak"]["flip"], 4),
        "mse_ratio_pool_decisive": round(ratio["decisive"], 4),
        "mse_ratio_pool_weak": round(ratio["weak"], 4),
    }
    with open(os.path.join(RESULTS_DIR, "results.json"), "w") as f:
        json.dump(results, f, indent=2)
    make_figure(stats, w_pool, os.path.join(RESULTS_DIR, "figure.png"))
    print("figure backend: %s" % ("matplotlib" if HAVE_MPL else "stdlib"))
    print("wrote %s and %s" % (os.path.join("results", "results.json"),
                               os.path.join("results", "figure.png")))


if __name__ == "__main__":
    main()
