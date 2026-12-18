"""作圖。每個函式回傳 (fig, ax)，給 fname 就存檔。"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter


def plot_ci(tbl, title=None, xlabel="Effect (95% bootstrap CI)", ref=None, zero=True,
            labels=None, fname=None, figsize=(7, 3.8), row_colors=None, hlines=None):
    """tbl：index = 名稱，欄位 point/lo/hi。row_colors={名稱: 顏色}；hlines=分組分隔線位置。"""
    fig, ax = plt.subplots(figsize=figsize)
    y = np.arange(len(tbl))
    default = {"naive": "gray", "ATC": "orange"}
    for i, name in enumerate(tbl.index):
        c = (row_colors or {}).get(name) or default.get(name, "#1C70CF")
        r = tbl.loc[name]
        # clip：B 很小時點估計可能落在 percentile CI 外，避免負的誤差長度
        ax.errorbar(r["point"], i,
                    xerr=[[max(r["point"] - r["lo"], 0)], [max(r["hi"] - r["point"], 0)]],
                    fmt="o", capsize=3, color=c)
    for k in (hlines or []):
        ax.axhline(k, color="lightgray", lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels(labels or tbl.index, fontsize=12)
    ax.invert_yaxis()
    if zero:
        ax.axvline(0, color="purple", lw=0.8)
    if ref is not None:
        ax.axvline(ref, color="red", ls="--", lw=1.0)
    ax.grid(axis="x", alpha=0.3)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=12)
    ax.set_xlabel(xlabel, fontsize=12)
    if title:
        ax.set_title(title, fontsize=13)
    fig.tight_layout()
    if fname:
        fig.savefig(fname, dpi=200)
    return fig, ax


def plot_overlap(ps, Z, title, fname=None):
    fig, ax = plt.subplots()
    ax.hist(ps[Z == 1], bins=50, alpha=.5, density=True, label="ACTIVE")
    ax.hist(ps[Z == 0], bins=50, alpha=.5, density=True, label="PRE-CREATE")
    ax.set_xlabel("Propensity score")
    ax.legend()
    ax.set_title(title)
    if fname:
        fig.savefig(fname, dpi=200)
    return fig, ax


def plot_lift(tbl, fname=None):
    """相對提升圖：x 軸百分比，點旁標數字。"""
    fig, ax = plot_ci(tbl, title="Relative lift for non-members (ATC)",
                      xlabel="Relative lift vs non-members' baseline", figsize=(7, 3))
    for i, (_, r) in enumerate(tbl.iterrows()):
        ax.text(r["hi"] + 0.04, i, f"{r['point']:+.1%}", va="center", fontsize=12)
    ax.set_ylim(1.6, -0.6)
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    if fname:
        fig.savefig(fname, bbox_inches="tight", dpi=200)
    return fig, ax


def plot_pretrend(pt, fname=None):
    fig, axs = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, kind, title in zip(axs, ("raw", "wtd"), ("Unweighted", "ATC-weighted")):
        ax.plot(pt["period"], pt[f"{kind}_z0"], marker="o", color="purple", label="Non-member (Z=0)")
        ax.plot(pt["period"], pt[f"{kind}_z1"], marker="x", color="orange", label="Member (Z=1)")
        ax.set_title(title, fontsize=12)
        ax.set_xlabel("30-day periods before T0", fontsize=12)
        ax.grid(axis="x", alpha=0.3)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    axs[0].set_ylabel("Mean spend per customer", fontsize=12)
    axs[0].legend()
    fig.tight_layout()
    if fname:
        fig.savefig(fname, dpi=200)
    return fig, axs


def plot_love(smd, fname=None):
    t = smd.abs()
    y = np.arange(len(t))
    fig, ax = plt.subplots(figsize=(7, 3.8))
    for i in y:
        ax.plot([t["after"].iloc[i], t["before"].iloc[i]], [i, i], color="lightgray", zorder=0)
    ax.scatter(t["before"], y, color="gray", s=45, label="Before weighting")
    ax.scatter(t["after"], y, color="#D55E00", s=45, label="After ATC weighting")
    ax.axvline(0.1, color="purple", ls="--", lw=1.0)
    ax.text(0.103, 0.5, "|SMD| = 0.1", fontsize=10, va="center")
    ax.set_yticks(y)
    ax.set_yticklabels(t.index, fontsize=12)
    ax.set_title("Covariate balance before and after ATC weighting", fontsize=13)
    ax.invert_yaxis()
    ax.set_xlabel("|Standardized mean difference|", fontsize=12)
    ax.grid(axis="x", alpha=0.3)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=True, fontsize=10, loc="lower right", framealpha=0.5,
              bbox_to_anchor=(0.98, 0.05))
    fig.tight_layout()
    if fname:
        fig.savefig(fname, dpi=200)
    return fig, ax
