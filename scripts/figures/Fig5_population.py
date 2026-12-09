"""Figure 5. National estimates: calibrated multiple imputation of every participant versus wear-time rules and
analysis of certified participants only (semi-synthetic population and real NHANES data)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from figstyle import C, RES, panel, save  # noqa: E402

SCEN = [("empirical", "Real wear patterns", C["grey"]), ("income", "Less wear, lower income", C["ukb"]),
        ("activity", "Less wear, less active", C["ok"]), ("consumer", "Consumer-grade wear", C["gbm"]),
        ("unseen", "Beyond training range", C["dark"])]
APP = [("P1", "22.8-h rule"), ("P2", "10-h rule"), ("P3", "10-h rule, weighted"), ("P4", "UK Biobank rule"),
       ("P5", "Hot-deck imputation"), ("P6", "WearRecover imputation"), ("P7", "WearRecover-retained only")]
s = pd.concat(pd.read_csv(RES / f"11_semisynthetic/summary_{k}.tsv", sep="\t") for k, *_ in SCEN)
ne = pd.read_csv(RES / "10_real_population/national_estimates.tsv", sep="\t")
sh = pd.read_csv(RES / "10_real_population/analysed_share.tsv", sep="\t")

fig = plt.figure(figsize=(7.2, 6.2))
gs = fig.add_gridspec(2, 3, wspace=0.22, hspace=0.55, left=0.17, right=0.98, top=0.88, bottom=0.08)
ys = np.arange(len(APP))
off = np.linspace(-0.27, 0.27, len(SCEN))


def dots(ax, est, col, xlab, ref=None):
    for j, (k, lab, c) in enumerate(SCEN):
        q = s[(s.scenario == k) & (s.estimand == est)].set_index("method")
        ax.scatter([col(q.loc[m]) for m, _ in APP], ys + off[j], s=12, color=c, label=lab, zorder=3)
    if ref is not None:
        ax.axvline(ref, color=C["dark"], lw=0.6, zorder=1)
    ax.set_yticks(ys, [l for _, l in APP])
    ax.invert_yaxis()
    ax.set_xlabel(xlab)
    for y in ys[1:]:
        ax.axhline(y - 0.5, color=C["light"], lw=0.4, zorder=0)


ax = fig.add_subplot(gs[0, 0])
dots(ax, "gap_income", lambda r: r.bias, "Bias of income gap,\nsteps/day", 0)
ax.margins(x=0.06)
ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=3, fontsize=6.0, handletextpad=0.1, columnspacing=0.9,
          borderaxespad=0.3)
panel(ax, "a")
ax = fig.add_subplot(gs[0, 1])
dots(ax, "gap_income", lambda r: 100 * r.coverage, "Coverage of 95% CI for\nincome gap, %", 95)
ax.set_xlim(-3, 103)
ax.tick_params(labelleft=False)
panel(ax, "b")
ax = fig.add_subplot(gs[0, 2])
dots(ax, "mean", lambda r: r.bias, "Bias of mean daily\nsteps, steps/day", 0)
ax.margins(x=0.08)
ax.tick_params(labelleft=False)
panel(ax, "c")

# d: real data, income gap
ax = fig.add_subplot(gs[1, 0])
q = ne[ne.estimand == "gap_income"].set_index("method")
for i, (m, _) in enumerate(APP):
    r = q.loc[m]
    c = C["wr"] if m in ("P6", "P7") else C["rule"]
    ax.errorbar(r.est, i, xerr=[[r.est - r.lo], [r.hi - r.est]], fmt="o", ms=3.5, color=c, elinewidth=0.8)
ax.set_yticks(ys, [l for _, l in APP])
ax.invert_yaxis()
ax.set_xlabel("Income gap, steps/day\n(NHANES 2011–2014)")
panel(ax, "d")

# e: real data, mean
ax = fig.add_subplot(gs[1, 1])
q = ne[ne.estimand == "mean"].set_index("method")
for i, (m, _) in enumerate(APP):
    r = q.loc[m]
    c = C["wr"] if m in ("P6", "P7") else C["rule"]
    ax.errorbar(r.est, i, xerr=[[r.est - r.lo], [r.hi - r.est]], fmt="o", ms=3.5, color=c, elinewidth=0.8)
ax.set_yticks(ys, [])
ax.invert_yaxis()
ax.set_xlabel("Mean daily steps\n(NHANES 2011–2014)")
ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:,.0f}"))
panel(ax, "e")

# f: share analysed by income
ax = fig.add_subplot(gs[1, 2])
z = sh.pivot(index="approach", columns="pir_group", values="pct_analysed")
alias = {"P3": "P2", "P5": "P6"}  # same participants analysed
for i, (m, _) in enumerate(APP):
    r = z.loc[alias.get(m, m)]
    ax.plot([r["<=1.3"], r[">=3.5"]], [i, i], color=C["light"], lw=2, zorder=1)
    ax.scatter(r["<=1.3"], i, color=C["wr"], s=14, zorder=2, label="PIR ≤1.3" if i == 0 else None)
    ax.scatter(r[">=3.5"], i, color=C["rule"], s=14, zorder=2, label="PIR ≥3.5" if i == 0 else None)
ax.set_yticks(ys, [])
ax.invert_yaxis()
ax.set_xlabel("Adults analysed, %")
ax.set_xlim(80, 101)
ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, fontsize=6.0, handletextpad=0.1, borderaxespad=0.3)
panel(ax, "f")

save(fig, "Fig5_population", {"semisynthetic": s, "national": ne, "analysed_share": sh})
