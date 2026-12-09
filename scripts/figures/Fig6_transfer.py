"""Figure 6. Calibration must be renewed on a different device and protocol; robustness to step and wear definitions."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from figstyle import C, RES, panel, save  # noqa: E402

sw = pd.read_csv(RES / "13_external_eval/external_delta_sweep.tsv", sep="\t")
er = pd.read_csv(RES / "13_external_eval/external_results.tsv", sep="\t").set_index("method")
sv = pd.read_csv(RES / "14_sensitivity/sensitivity_variants.tsv", sep="\t")

fig = plt.figure(figsize=(7.2, 5.6))
gs = fig.add_gridspec(2, 2, wspace=0.42, hspace=0.62, left=0.1, right=0.97, top=0.9, bottom=0.1)
D = [500, 1000, 1500, 2000, 3000]
xs = np.arange(len(D))

# a: error among retained, carried over versus local
ax = fig.add_subplot(gs[0, 0])
for m, c, lab in [("WR", C["wr"], "WearRecover"), ("GBM", C["gbm"], "Gradient-boosted")]:
    for how, ls, mk in [("carried over", "--", "o"), ("recalibrated", "-", "s")]:
        q = sw[(sw.method == m) & (sw.calibration == how) & (sw.retention > 0)].set_index("delta")
        x = [xs[D.index(d)] for d in q.index]
        ax.plot(x, 100 * q.exceed, ls=ls, marker=mk, ms=3.5, color=c,
                label=f"{lab}, {'carried over' if how == 'carried over' else 'local'}")
ax.axhline(10, color=C["grey"], lw=0.6, ls=":")
ax.set_xticks(xs, [f"{d:,}" for d in D])
ax.set_xlabel("Tolerance, steps/day")
ax.set_ylabel("Retained with error above\ntolerance, %")
ax.set_ylim(0, 100)
ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, fontsize=5.9, handlelength=1.8, columnspacing=0.8,
          borderaxespad=0.2)
panel(ax, "a")

# b: retention after local calibration
ax = fig.add_subplot(gs[0, 1])
rows = []
w = 0.26
for j, (m, c, lab) in enumerate([("WR", C["wr"], "WearRecover"), ("GBM", C["gbm"], "Gradient-boosted"),
                                 ("Best", C["rule2"], "Best wear-time rule")]):
    for d in D:
        if m == "Best":
            q = sw[sw.method.str.startswith("Best") & (sw.delta == d)]
        else:
            q = sw[(sw.method == m) & (sw.calibration == "recalibrated") & (sw.delta == d)]
        r = 100 * q.retention.iloc[0] if len(q) else 0.0
        rows.append({"method": lab, "delta": d, "retention": r})
    vals = [r["retention"] for r in rows if r["method"] == lab]
    ax.bar(xs + (j - 1) * w, vals, w, color=c, label=lab)
    for xx, vv in zip(xs + (j - 1) * w, vals):
        if vv == 0:
            ax.text(xx, 1.5, "0", ha="center", va="bottom", fontsize=5.6, color=c)
ax.set_xticks(xs, [f"{d:,}" for d in D])
ax.set_xlabel("Tolerance, steps/day")
ax.set_ylabel("Retained after local\ncalibration, %")
ax.set_ylim(0, 105)
ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, fontsize=5.9, handlelength=1.2, columnspacing=0.8,
          borderaxespad=0.2)
src_b = pd.DataFrame(rows)
panel(ax, "b")

# c: bias of estimators on hip devices
ax = fig.add_subplot(gs[1, 0])
B = [("bias:WR", "WearRecover", C["wr"]), ("bias:GBM", "Gradient-boosted", C["gbm"]),
     ("bias:E2", "Same-time-of-day\nimputation", C["rule2"]), ("bias:E4", "Shrinkage", C["ukb"]),
     ("bias:VD600", "Valid-day mean, 10 h", C["rule"])]
vals = [er.loc[k, "mae"] for k, *_ in B]
ax.barh(range(len(B)), vals, color=[c for *_, c in B], height=0.6)
ax.axvline(0, color=C["dark"], lw=0.6)
ax.set_yticks(range(len(B)), [l for _, l, _ in B], fontsize=6.4)
ax.invert_yaxis()
ax.set_xlabel("Mean error, steps/day")
ax.set_xlim(-2200, 2200)
ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:,.0f}".replace("-", "−")))
src_c = pd.DataFrame({"estimator": [l.replace("\n", " ") for _, l, _ in B], "mean_error": vals})
panel(ax, "c")

# d: sensitivity variants
ax = fig.add_subplot(gs[1, 1])
VAR = [("Main analysis", "Main analysis"), ("Verisense revised step algorithm", "Verisense steps"),
       ("Troiano wear algorithm", "Troiano wear"), ("Unknown wear counted as non-wear", "Undetermined wear\nunobserved")]
for i, (v, lab) in enumerate(VAR):
    q = sv[sv.variant == v]
    wr = q[q.method == "WearRecover"].iloc[0]
    br = q[q.method.str.startswith("Best")].iloc[0]
    ax.plot([100 * br.retention, 100 * wr.retention], [i, i], color=C["light"], lw=2, zorder=1)
    ax.scatter(100 * br.retention, i, color=C["rule2"], marker="s", s=18, zorder=2,
               label="Best wear-time rule" if i == 0 else None)
    ax.scatter(100 * wr.retention, i, color=C["wr"], s=18, zorder=3, label="WearRecover" if i == 0 else None)
ax.set_yticks(range(len(VAR)), [l for _, l in VAR], fontsize=6.4)
ax.invert_yaxis()
ax.set_xlabel("Participants retained, %")
ax.set_xlim(0, 100)
ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, fontsize=5.9, handletextpad=0.2, borderaxespad=0.2)
panel(ax, "d")

save(fig, "Fig6_transfer", {"external_tolerance": sw, "external_retention": src_b, "external_bias": src_c,
                            "sensitivity": sv})
