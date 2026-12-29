"""Makalenin 1. şekli. Çalıştırma (repo kökünden): python -X utf8 docs/makale/figure1.py
Girdi: benchmark/microlens_results/test14_result.json ve bu klasördeki figure1_data.csv (test14, gerçek gürültü, gezegenler ve 2.0 puanları)."""
import json, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from scipy.stats import beta

HERE = Path(__file__).resolve().parent
RES = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parents[1] / "benchmark/microlens_results/test14_result.json"
R, d = json.loads(RES.read_text(encoding="utf-8"))["tablo"], pd.read_csv(HERE / "figure1_data.csv")
plt.rcParams.update({"font.size": 8.5, "axes.labelsize": 8.5, "legend.fontsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False, "savefig.dpi": 400, "savefig.bbox": "tight", "pdf.fonttype": 42})
rows = [("Wide planet, all", "geniş gezegen"), ("Wide planet, faint signal", "geniş, Δχ² 160-500"), ("Close planet", "yakın gezegen"), ("Free-floating planet", "serbest"), None,
        ("Single lens (RGES-PIT)", "single_rges"), ("Single lens (BinML)", "single"), ("Binary star", "bstar"), ("Binary source", "bsource"), ("Stellar flare", "flare"), ("Constant star", "flat")]
methods = [("Single classifier", "2.0 aday", "#0072B2", "o", -.24), ("Staged classifier", "1.3 aday", "#8A8A8A", "s", 0), ("pyAethra ‘ffp’ label", "pyAethra ffp", "#D55E00", "^", .24)]
fig, (a, b) = plt.subplots(1, 2, figsize=(7.05, 3.7), gridspec_kw=dict(width_ratios=[1.3, 1], wspace=.3))
fig.subplots_adjust(left=.25, right=.99, top=.88, bottom=.14)
ticks = []
for i, r in enumerate(rows):
    if r is None:
        continue
    ticks.append((i, f"{r[0]} ({R[r[1] + ' K']['2.0 aday'][1]})"))
    for m, k, c, mk, o in methods:
        _, _, p, lo, hi = R[r[1] + " K"][k]
        a.errorbar(p, i + o, xerr=[[p - lo], [hi - p]], fmt=mk, color=c, ms=3.8, lw=1, label=m if i == 0 else None, zorder=3)
a.set_yticks([y for y, _ in ticks], [t for _, t in ticks])
a.set(ylim=(10.6, -.6), xlim=(-.03, 1), xlabel="Fraction flagged as candidate")
a.grid(axis="x", color="#E3E3E3", lw=.6, zorder=0)
a.axhline(4, color="#BBBBBB", lw=.6)
a.tick_params(axis="y", length=0)
fig.legend(*a.get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(.2, 1), ncols=3, handletextpad=.3, columnspacing=1.2)


def point(x, k, n, **kw):
    lo, hi = (0 if k == 0 else beta.ppf(.025, k, n - k + 1)), (1 if k == n else beta.ppf(.975, k + 1, n - k))
    b.errorbar(x, k / n, yerr=[[k / n - lo], [hi - k / n]], color="#0072B2", lw=1, zorder=3, **kw)
    b.text(x, hi + .03 if k / n < .9 else lo - .07, str(n), ha="center", fontsize=7.5, color="#6B6B6B")


q, g = d[(d.kind == "planet") & (d.s >= 2.5) & d.cand], d[(d.kind == "free") & d.cand]
point(-1.6, int(g.bound.sum()), len(g), fmt="D", mfc="white", ms=4.5)
edges = [-1, 1, 10, 40, 160, 640, 2560, 1e12]
for j, (u, v) in enumerate(zip(edges[:-1], edges[1:])):
    w = q[(q.host > u) & (q.host <= v)]
    point(j, int(w.bound.sum()), len(w), fmt="o", ms=4)
b.axvline(3.5, color="#6B6B6B", lw=.9, ls="--", zorder=1)
b.axvline(-.8, color="#BBBBBB", lw=.6)
b.set_xticks([-1.6, .5, 1.5, 2.5, 3.5, 4.5, 5.5], ["Free-\nfloating", "1", "10", "40", "160", "640", "2560"], fontsize=6.3)
b.set(xlim=(-2.4, 6.6), ylim=(-.04, 1.06), xlabel=r"Host-star signal $\Delta\chi^2$, wide planets", ylabel="Candidates labelled host-visible")
b.grid(axis="y", color="#E3E3E3", lw=.6, zorder=0)
for ax, s, dx in ((a, "a", -.62), (b, "b", -.18)):
    ax.text(dx, 1.02, s, transform=ax.transAxes, fontsize=9.5, fontweight="bold")
fig.savefig(HERE / "figure1.png")
fig.savefig(HERE / "figure1.pdf")
