"""Step 5：用 results/ 與樣本畫所有圖。"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import PercentFormatter

from config import COVS_ALL, COVS_ON, COVS_T, FIG_DIR, RESULTS_DIR
from src.data import load_df, load_final, online_only
from src.estimators import fit_ps_t
from src.plots import plot_ci, plot_lift, plot_love, plot_overlap, plot_pretrend


def read(name):
    return pd.read_csv(RESULTS_DIR / name, index_col=0)


# 1) overlap：全部 / 純線上 / 最終樣本
df = load_df()
on = online_only(df)
d = load_final()
for data, covs, title, name in [
    (df, COVS_ALL, "Overlap check (all customers)", "fig_overlap_all.png"),
    (on, COVS_ON, "Overlap check (online-only)", "fig_overlap_online.png"),
    (d, COVS_T, "Overlap check (final sample)", "fig_overlap_final.png"),
]:
    plot_overlap(fit_ps_t(data, covs)[1], data.Z.to_numpy(), title, FIG_DIR / name)

# 2) 主結果、購買機率、ATC 四法
ci, ci_buy, ci_atc = read("ci_main.csv"), read("ci_buy.csv"), read("ci_atc_methods.csv")
plot_ci(ci, title="Purchase amount", fname=FIG_DIR / "fig_estimates_ci.png")
plot_ci(ci_buy, title="Purchase probability", fname=FIG_DIR / "fig_estimates_buy.png")
method_colors = {"Regression(linear)": "#0DA80A", "Regression(GBM)": "#0DA80A",
                 "AIPW(linear)": "#A7900E", "AIPW(GBM)": "#A7900E"}
plot_ci(ci_atc, title="ATC method", ref=ci_atc.loc["IPW", "point"],
        row_colors=method_colors, fname=FIG_DIR / "fig_atc_methods.png")

# 3) 相對提升
lift = read("ci_lift.csv")
plot_lift(lift, FIG_DIR / "fig_lift.png")

# 4) 子群（絕對、相對）
palette = {"age": "#0072B2", "pre_spend": "#D7B83E", "ps_all": "#009E73"}
for csv, title, xlabel, ref, name, pct in [
    ("ci_cate.csv", "ATC by subgroup (post-period spending)", "ATC (95% bootstrap CI)",
     ci.loc["ATC", "point"], "fig_cate.png", False),
    ("ci_cate_lift.csv", "Relative lift by subgroup (spending)", "Relative lift vs non-members' baseline",
     lift.loc["Spending", "point"], "fig_cate_lift.png", True),
]:
    t = read(csv)
    colors = {n: palette[n.split(":")[0]] for n in t.index}
    fig, ax = plot_ci(t, title=title, xlabel=xlabel, ref=ref, figsize=(7, 4.5),
                      row_colors=colors, hlines=(2.5, 5.5))
    if pct:
        ax.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    fig.savefig(FIG_DIR / name, dpi=200)

# 5) pre-trend、Love plot
plot_pretrend(pd.read_csv(RESULTS_DIR / "pretrend.csv"), FIG_DIR / "fig_pretrend.png")
plot_love(read("smd_atc.csv"), FIG_DIR / "fig_love_plot.png")

plt.close("all")
print("figures ->", FIG_DIR)
