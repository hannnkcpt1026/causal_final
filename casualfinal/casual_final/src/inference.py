"""Bootstrap 與信賴區間（每次重抽都重估 ps）。"""
import numpy as np
import pandas as pd

from .estimators import atc_methods, estimate_t


def bootstrap(d, B=200, seed=42, **kw):
    """對 estimate_t 重抽 B 次；kw 傳給 estimate_t（例如 y='buy'）。"""
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(B):
        idx = rng.integers(0, len(d), len(d))
        rows.append(estimate_t(d.iloc[idx].reset_index(drop=True), **kw))
    return pd.DataFrame(rows)


def bootstrap_atc(d, B=200, seed=42):
    """ATC 六種估法（IPW / Matching / Regression / AIPW × linear, GBM）。"""
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(B):
        s = d.iloc[rng.integers(0, len(d), len(d))].reset_index(drop=True)
        lin, gbm = atc_methods(s, "linear"), atc_methods(s, "gbm")
        rows.append({
            "IPW": lin["ATC_IPW"],
            "Matching": lin["ATC_match"],
            "Regression(linear)": lin["ATC_reg"],
            "Regression(GBM)": gbm["ATC_reg"],
            "AIPW(linear)": lin["ATC_AIPW"],
            "AIPW(GBM)": gbm["ATC_AIPW"],
        })
    return pd.DataFrame(rows)


def bootstrap_lift(d, y, B=200, seed=42):
    """相對提升 = ATC / 非會員平均；分母每次重抽也重算。"""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(B):
        s = d.iloc[rng.integers(0, len(d), len(d))].reset_index(drop=True)
        out.append(estimate_t(s, y=y)["ATC"] / s.loc[s.Z == 0, y].mean())
    return np.array(out)


def ci_table(boot, point):
    """bootstrap 結果 → 表（point, se, lo, hi），index = 方法名。percentile CI。"""
    return pd.DataFrame({
        "point": pd.Series(point).reindex(boot.columns),
        "se": boot.std(),
        "lo": boot.quantile(0.025),
        "hi": boot.quantile(0.975),
    })


def lift_table(d, outcomes, B=200):
    """outcomes: {欄位: 顯示名稱}。回傳各結果的相對提升與 CI。"""
    rows = []
    for y, name in outcomes.items():
        lift = bootstrap_lift(d, y, B=B)
        point = estimate_t(d, y=y)["ATC"] / d.loc[d.Z == 0, y].mean()
        lo, hi = np.quantile(lift, [0.025, 0.975])
        rows.append({"name": name, "point": point, "lo": lo, "hi": hi})
    return pd.DataFrame(rows).set_index("name")
