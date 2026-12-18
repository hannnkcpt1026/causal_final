"""診斷：平衡（SMD、ESS）、trimming 敏感度、pre-trend。"""
import numpy as np
import pandas as pd

from config import T0
from .estimators import estimate_t, fit_ps_t


def smd_table(d, covs, w):
    """加權前後 SMD；分母用未加權 pooled SD。"""
    Z = d["Z"].to_numpy()
    rows = []
    for c in covs:
        x = d[c].to_numpy(float)
        sd = np.sqrt((x[Z == 1].var(ddof=1) + x[Z == 0].var(ddof=1)) / 2)
        before = (x[Z == 1].mean() - x[Z == 0].mean()) / sd
        after = (np.average(x[Z == 1], weights=w[Z == 1])
                 - np.average(x[Z == 0], weights=w[Z == 0])) / sd
        rows.append({"cov": c, "before": before, "after": after})
    return pd.DataFrame(rows).set_index("cov")


def balance_schemes(d, covs, W):
    """各權重方案的加權後 SMD（W 為 weights() 的輸出）。"""
    bal = pd.concat({k: smd_table(d, covs, w)["after"] for k, w in W.items()}, axis=1)
    bal.insert(0, "before", smd_table(d, covs, next(iter(W.values())))["before"])
    return bal


def ess(w):
    """Kish 有效樣本數。"""
    return w.sum() ** 2 / (w ** 2).sum()


def ess_table(Z, W):
    rows = {k: {"n_z1": int((Z == 1).sum()), "ESS_z1": ess(w[Z == 1]),
                "n_z0": int((Z == 0).sum()), "ESS_z0": ess(w[Z == 0])}
            for k, w in W.items()}
    return pd.DataFrame(rows).T


def trimming_table(on, caps=(0.95, 0.90)):
    """換不同 ps 上限，看 ATC / ATO 是否穩定。"""
    base = on[on.age_missing == 0].copy()
    p = fit_ps_t(base)[1]
    hi = p[base.Z.values == 0].max()
    rows = {}
    for name, cap in [("no trim", 1.0), ("original", hi)] + [(str(c), c) for c in caps]:
        sub = base[p <= cap].copy()
        r = estimate_t(sub)
        rows[name] = {"n0": (sub.Z == 0).sum(), "n1": (sub.Z == 1).sum(),
                      "ATC": r["ATC"], "ATO": r["ATO"]}
    return pd.DataFrame(rows).T


def pretrend(tx, d, t0=T0, nbins=12):
    """T0 前每 30 天的平均消費：未加權 vs ATC 加權，兩組各一條。"""
    e = fit_ps_t(d)[1]
    Z = d["Z"].to_numpy()
    w = np.where(Z == 1, (1 - e) / e, 1.0)

    pre = tx[(tx.t_dat < t0) & tx.customer_id.isin(d.index)].copy()
    pre["k"] = (t0 - pre.t_dat).dt.days // 30
    pre = pre[pre.k < nbins]
    g = (pre.groupby(["customer_id", "k"])["price"].sum().unstack(fill_value=0)
            .reindex(index=d.index, columns=range(nbins), fill_value=0))

    out = pd.DataFrame({"period": -(np.arange(nbins) + 1)})
    for z in (0, 1):
        out[f"raw_z{z}"] = g[Z == z].mean().to_numpy()
        out[f"wtd_z{z}"] = np.average(g[Z == z].to_numpy(), axis=0, weights=w[Z == z])
    return out
