"""Figure 1. Study framework, drawn in code as an editable vector schematic (no generated imagery).
The example wear week is a real masked week from the mask examples table."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402
from figstyle import C, RES, save  # noqa: E402

ex = pd.read_csv(RES / "04b_mask_examples/mask_examples.tsv", sep="\t")
week = ex[ex["mask"] == "h1_M5"].pivot(index="day", columns="bin15", values="observed").values

W, H = 7.2, 3.75
fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.axis("off")
TXT = dict(ha="center", va="center", color=C["dark"])


def box(x, y, w, h, fc, ec, title, lw=0.8):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.08", fc=fc, ec=ec, lw=lw))
    ax.text(x + w / 2, y + h - 0.16, title, fontsize=7.6, weight="bold", **TXT)


def arrow(x0, y0, x1, y1, c=C["dark"]):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=9, lw=0.9, color=c,
                                 shrinkA=0, shrinkB=0))


def heat(x, y, w, h, g):
    ax.imshow(g, extent=(x, x + w, y, y + h), cmap="Greys_r", vmin=0, vmax=1, aspect="auto", interpolation="nearest",
              zorder=3)
    ax.add_patch(Rectangle((x, y), w, h, fill=False, lw=0.5, ec="black", zorder=4))


# ------------------------------------------------------------------ top row: the problem and the method
Y0, HT = 1.55, 2.05
cols = [(0.08, 1.62, "#F2F2F2", "#7F7F7F", "One week of wear"),
        (1.90, 1.62, "#EAF0F8", C["rule"], "Wear-time rule"),
        (3.72, 1.62, "#FBECEC", C["wr"], "WearRecover"),
        (5.54, 1.58, "#EEF6EF", C["ok"], "Calibrated decision")]
for x, w, fc, ec, t in cols:
    box(x, Y0, w, HT, fc, ec, t)
for (x, w, *_), (x2, *_) in zip(cols[:-1], cols[1:]):
    arrow(x + w + 0.02, Y0 + HT / 2, x2 - 0.02, Y0 + HT / 2)

# panel 1: real week with unobserved minutes
x, w = cols[0][0], cols[0][1]
heat(x + 0.18, Y0 + 0.78, w - 0.36, 0.86, week)
for k, lab in [(0, "0 h"), (0.5, "12 h"), (1, "24 h")]:
    ax.text(x + 0.18 + k * (w - 0.36), Y0 + 0.68, lab, fontsize=5.6, **TXT)
ax.text(x + 0.11, Y0 + 1.21, "Day", fontsize=5.6, rotation=90, **TXT)
ax.text(x + w / 2, Y0 + 0.36, "Minute steps, NHANES 2011–14\nblack = device not observed", fontsize=6, **TXT)

# panel 2: wear-time threshold
x, w = cols[1][0], cols[1][1]
hrs = np.array([23.1, 14.0, 22.5, 9.0, 24.0, 16.5, 11.0])
bx, by, bw, bh = x + 0.25, Y0 + 0.80, w - 0.42, 0.86
for i, v in enumerate(hrs):
    ax.add_patch(Rectangle((bx + i * bw / 7 + 0.02, by), bw / 7 - 0.05, bh * v / 24,
                           fc=C["rule"] if v >= 10 else C["light"], ec="none"))
ax.plot([bx - 0.03, bx + bw], [by + bh * 10 / 24] * 2, color=C["dark"], lw=0.6, ls="--")
ax.text(bx - 0.08, by + bh * 10 / 24, "10 h", fontsize=5.6, ha="right", va="center", color=C["dark"])
ax.text(x + w / 2, Y0 + 0.36, "Keep if ≥10 h on ≥4 days\nsame hours, different error", fontsize=6, **TXT)

# panel 3: model
x, w = cols[2][0], cols[2][1]
px, py = x + 0.2, Y0 + 1.36
for i in range(7):
    ax.add_patch(Rectangle((px + i * 0.175, py), 0.15, 0.26, fc=C["wr"], ec="none", alpha=0.35 + 0.08 * i))
ax.text(x + w / 2, py - 0.12, "15-min patches → within-day and\nacross-day attention", fontsize=5.9, va="top",
        ha="center", color=C["dark"])
qx = np.linspace(-3, 3, 100)
qy = np.exp(-qx ** 2 / 2)
gx, gy, gw, gh = x + 0.32, Y0 + 0.62, w - 0.64, 0.28
ax.fill_between(gx + (qx + 3) / 6 * gw, gy, gy + gh * qy, color=C["wr"], alpha=0.25, lw=0)
ax.plot(gx + (qx + 3) / 6 * gw, gy + gh * qy, color=C["wr"], lw=0.8)
ax.text(x + w / 2, Y0 + 0.36, "Quantiles of mean daily steps\nand peak 30-min cadence", fontsize=6, **TXT)

# panel 4: calibration and decision
x, w = cols[3][0], cols[3][1]
cx, cy, cw, ch = x + 0.32, Y0 + 0.86, w - 0.72, 0.74
ax.plot([cx, cx + cw], [cy, cy], color=C["dark"], lw=0.6)
ax.plot([cx, cx], [cy, cy + ch], color=C["dark"], lw=0.6)
xs = np.linspace(0, 1, 50)
ax.plot(cx + xs * cw, cy + ch * (0.02 + 0.30 * xs ** 3), color=C["ok"], lw=1.1)
ax.plot([cx, cx + cw], [cy + ch * 0.1] * 2, color=C["grey"], lw=0.6, ls=":")
ax.text(cx + cw + 0.03, cy + ch * 0.1, "10%", fontsize=5.6, ha="left", va="center", color=C["dark"])
ax.text(cx - 0.08, cy + ch / 2, "Error >500", fontsize=5.4, rotation=90, **TXT)
ax.text(cx + cw / 2, cy - 0.08, "participants retained", fontsize=5.4, va="top", ha="center", color=C["dark"])
ax.text(x + w / 2, Y0 + 0.36, "Calibrated on held-out weeks;\ncertify error ≤500 steps/day", fontsize=6, **TXT)

# ------------------------------------------------------------------ bottom row: what is tested
YB, HB = 0.08, 1.32
box(0.08, YB, 7.04, HB, "white", C["grey"], "What the study tests", lw=0.6)
items = [("Missingness structure", "Seven patterns at equal wear time,\nincluding real NHANES patterns", C["rule"]),
         ("Who is retained", "Develop on 2011–12, test on 2013–14\n(and the reverse); same error rate", C["wr"]),
         ("National estimates", "Mean steps and income gap under\nfour wear scenarios; survey design", C["ukb"]),
         ("Transfer", "Hip devices, waking-hours protocol,\nNHANES 2005–06", C["gbm"])]
iw, gap = 1.62, 0.1
x0 = 0.08 + (7.04 - 4 * iw - 3 * gap) / 2
for i, (t, d, c) in enumerate(items):
    xx = x0 + i * (iw + gap)
    ax.add_patch(FancyBboxPatch((xx, YB + 0.12), iw, 0.86, boxstyle="round,pad=0,rounding_size=0.06", fc="white",
                                ec=c, lw=0.9))
    ax.add_patch(Rectangle((xx + 0.02, YB + 0.72), iw - 0.04, 0.24, fc=c, ec="none", alpha=0.18))
    ax.text(xx + iw / 2, YB + 0.84, t, fontsize=6.9, weight="bold", **TXT)
    ax.text(xx + iw / 2, YB + 0.42, d, fontsize=6.0, **TXT)
save(fig, "Fig1_framework", {"example_week": pd.DataFrame(week)})
