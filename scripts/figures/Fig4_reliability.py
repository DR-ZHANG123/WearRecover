"""Figure 4. A calibrated reliability criterion keeps more participants at the same error rate."""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from figstyle import C, RES, panel, save  # noqa: E402

R = RES / "09_reliability"
rc = pd.read_csv(R / "dev7/risk_coverage.tsv", sep="\t")
cb = pd.read_csv(R / "dev7/calibration_bins.tsv", sep="\t")
sg = pd.read_csv(R / "dev7/subgroup.tsv", sep="\t")
ts = {k: pd.read_csv(R / f"{k}/test_summary.tsv", sep="\t") for k in ["dev7", "dev8", "dev7_M7"]}


def label(m):
    if m == "WR":
        return "WearRecover"
    if m == "GBM":
        return "Gradient-boosted quantiles"
    m = re.sub(r" \(.*\)$", "", m) if m.startswith("Best") else m
    return {"R1 (10 h x 4 d)": "10 h on 4 days", "R2 (UK Biobank, imputed)": "UK Biobank rule",
            "R3 (22.8 h x 3 d)": "22.8 h on 3 days"}.get(m, m)


STYLE = {"WearRecover": (C["wr"], "o"), "Gradient-boosted quantiles": (C["gbm"], "o"),
         "Best wear-time rule": (C["rule2"], "s"), "Best valid-day rule": (C["rule"], "s"),
         "Best imputation rule": (C["rule2"], "s"), "10 h on 4 days": (C["grey"], "^"),
         "UK Biobank rule": (C["ukb"], "^"), "22.8 h on 3 days": (C["light"], "^")}

fig = plt.figure(figsize=(7.2, 7.0))
gs = fig.add_gridspec(2, 3, wspace=0.55, hspace=0.85, top=0.95, bottom=0.08)
src = {}

# a: risk-coverage
ax = fig.add_subplot(gs[0, 0])
lab = {"WR reliability": ("WearRecover", C["wr"], "-"), "GBM reliability": ("Gradient-boosted", C["gbm"], "-"),
       "Wear time (E2)": ("Wear time, imputed", C["rule2"], "--"), "Wear time (VD600)": ("Wear time, valid-day", C["rule"], "--")}
d = rc[rc.outcome == "steps"]
for k, (l, c, ls) in lab.items():
    q = d[d.ranking == k]
    ax.plot(100 * q.coverage, 100 * q.risk, color=c, ls=ls, label=l)
ax.axhline(10, color=C["grey"], lw=0.6, ls=":")
ax.set_xlabel("Participants retained, %")
ax.set_ylabel("Error > 500 steps/day, %")
ax.set_xlim(5, 100)
ax.set_ylim(0, 27)
ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, fontsize=5.9, handlelength=1.5, columnspacing=0.7, borderaxespad=0.2)
src["risk_coverage"] = d
panel(ax, "a")


def plane(ax, t, title, key):
    q = t[t.setting == "steps_d500_a0.1"].copy()
    q["label"] = q.method.map(label)
    q = q[q.label != "Best imputation rule"]  # the overall best rule is shown instead
    ax.axvspan(0, 10, color=C["ok"], alpha=0.08, lw=0)
    ax.axvline(10, color=C["grey"], lw=0.6, ls=":")
    for _, r in q.iterrows():
        c, mk = STYLE[r.label]
        ax.errorbar(100 * r.exceed, 100 * r.retention, xerr=[[100 * (r.exceed - r.exceed_lo)], [100 * (r.exceed_hi - r.exceed)]],
                    fmt=mk, color=c, ms=4.5, mec="black" if c == C["light"] else c, mew=0.4, elinewidth=0.6, capsize=0,
                    label=r.label)
    ax.set_xlabel("Error > 500 steps/day, %")
    ax.set_ylabel("Participants retained, %")
    ax.set_title(title, fontsize=7.2, pad=3)
    src[key] = q
    return q


ax = fig.add_subplot(gs[0, 1])
plane(ax, ts["dev7"], "Real wear patterns", "retention_real")
ax.set_xlim(0, 32)
ax.set_ylim(45, 100)
panel(ax, "b")
ax = fig.add_subplot(gs[0, 2])
plane(ax, ts["dev7_M7"], "Consumer-grade wear", "retention_consumer")
ax.set_xlim(0, 62)
ax.set_ylim(-3, 100)
h, l_ = ax.get_legend_handles_labels()
seen = dict(zip(l_, h))
fig.legend([seen[k] for k in STYLE if k in seen], [k for k in STYLE if k in seen],
           loc="upper center", bbox_to_anchor=(0.5, 0.545), ncol=4, fontsize=6.3, handletextpad=0.3, columnspacing=1.0)
panel(ax, "c")

# d: paired retention differences across tolerances
ax = fig.add_subplot(gs[1, 0])
rows = []
for k, lab_k in [("dev7", "2013–14 test"), ("dev8", "2011–12 test"), ("dev7_M7", "Consumer-grade")]:
    t = ts[k]
    for s in ["steps_d500_a0.1", "steps_d1000_a0.1", "steps_d1500_a0.1", "steps_d500_a0.05", "cadence_d5_a0.1"]:
        q = t[(t.setting == s) & (t.method == "WR")]
        if len(q):
            rows.append({"set": lab_k, "setting": s, "diff": 100 * q.minus_best_rule.iloc[0],
                         "lo": 100 * q.minus_best_rule_lo.iloc[0], "hi": 100 * q.minus_best_rule_hi.iloc[0]})
fd = pd.DataFrame(rows)
SLAB = {"steps_d500_a0.1": "500 steps, 10%", "steps_d1000_a0.1": "1,000 steps, 10%", "steps_d1500_a0.1": "1,500 steps, 10%",
        "steps_d500_a0.05": "500 steps, 5%", "cadence_d5_a0.1": "Cadence 5/min, 10%"}
SCOL = {"2013–14 test": C["wr"], "2011–12 test": C["gbm"], "Consumer-grade": C["ukb"]}
y0 = 0
ticks = []
for s in SLAB:
    for j, (st_, c) in enumerate(SCOL.items()):
        q = fd[(fd.setting == s) & (fd.set == st_)]
        if len(q):
            r = q.iloc[0]
            ax.errorbar(r["diff"], y0 - 0.27 * j, xerr=[[r["diff"] - r.lo], [r.hi - r["diff"]]], fmt="o", ms=3, color=c,
                        elinewidth=0.7, label=st_ if s == "steps_d500_a0.1" else None)
    ticks.append(y0 - 0.27)
    y0 -= 1.2
ax.axvline(0, color=C["grey"], lw=0.6)
ax.set_yticks(ticks, list(SLAB.values()), fontsize=6.3)
ax.set_xlabel("Retention gain over best\nwear-time rule, percentage points")
ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, fontsize=5.9, handletextpad=0.2, columnspacing=0.6,
          borderaxespad=0.2)
ax.set_xlim(-3, 50)
src["paired_difference"] = fd
panel(ax, "d")

# e: calibration of reliability
ax = fig.add_subplot(gs[1, 1])
q = cb[(cb.outcome == "steps")]
for m, c, l in [("WR", C["wr"], "WearRecover"), ("GBM", C["gbm"], "Gradient-boosted")]:
    z = q[q.model == m]
    ax.plot(100 * z.pred, 100 * z.obs, marker="o", ms=3, color=c, label=l)
ax.plot([0, 100], [0, 100], color=C["grey"], lw=0.6, ls=":")
ax.set_xlabel("Predicted probability within\n500 steps/day, %")
ax.set_ylabel("Observed within 500 steps/day, %")
ax.set_xlim(0, 100)
ax.set_ylim(0, 100)
ax.legend(loc="upper left", fontsize=6.2)
src["calibration"] = q
panel(ax, "e")

# f: subgroup exceedance
ax = fig.add_subplot(gs[1, 2])
LV = [("age_group", "20-39", "Age 20–39"), ("age_group", "40-59", "Age 40–59"), ("age_group", "60+", "Age ≥60"),
      ("female", "0", "Men"), ("female", "1", "Women"), ("pir_group", "<=1.3", "Income ratio ≤1.3"),
      ("pir_group", "1.3-3.5", "Income ratio 1.3–3.5"), ("pir_group", ">=3.5", "Income ratio ≥3.5"),
      ("race", "NH White", "Non-Hispanic White"), ("race", "NH Black", "Non-Hispanic Black"),
      ("race", "Mexican American", "Mexican American"), ("education", "<HS", "Below high school"),
      ("education", "College+", "College graduate")]
sg["level"] = sg.level.astype(str)
z = sg[(sg.outcome == "steps") & (sg.model == "WR")]
yy = []
for i, (v, lv, l) in enumerate(LV):
    r = z[(z.variable == v) & (z.level == lv)].iloc[0]
    ax.errorbar(100 * r.exceed, -i, xerr=[[100 * (r.exceed - r.exceed_lo)], [100 * (r.exceed_hi - r.exceed)]], fmt="o",
                ms=3, color=C["wr"], elinewidth=0.7)
    yy.append(-i)
ax.axvline(10, color=C["grey"], lw=0.6, ls=":")
ax.set_yticks(yy, [l for *_, l in LV], fontsize=6.2)
ax.set_xlabel("Error > 500 steps/day among\nretained participants, %")
ax.set_xlim(0, 15)
src["subgroup"] = z
panel(ax, "f")

save(fig, "Fig4_reliability", src)
