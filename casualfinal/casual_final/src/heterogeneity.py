"""子群分析：依三等分切組，各組各自重估 ATC。"""
import numpy as np
import pandas as pd

from .estimators import estimate_t
from .inference import bootstrap, bootstrap_lift

GROUPS = ["low", "mid", "high"]


def tertile_groups(d, var):
    return pd.qcut(d[var], 3, labels=GROUPS)


def cate_table(d, variables, B=200):
    """各組絕對 ATC。index = 'var:group'；n0 = 該組非會員數。"""
    rows = []
    for var in variables:
        grp = tertile_groups(d, var)
        for g in GROUPS:
            sub = d[grp == g].copy()
            lo, hi = bootstrap(sub, B=B)["ATC"].quantile([0.025, 0.975])
            rows.append({"name": f"{var}:{g}", "point": estimate_t(sub)["ATC"],
                         "lo": lo, "hi": hi, "n0": (sub.Z == 0).sum()})
    return pd.DataFrame(rows).set_index("name")


def cate_lift_table(d, variables, y="post_spend", B=200):
    """各組相對提升（ATC / 該組非會員平均）。"""
    rows = []
    for var in variables:
        grp = tertile_groups(d, var)
        for g in GROUPS:
            sub = d[grp == g].copy()
            lift = bootstrap_lift(sub, y, B=B)
            point = estimate_t(sub, y=y)["ATC"] / sub.loc[sub.Z == 0, y].mean()
            lo, hi = np.quantile(lift, [0.025, 0.975])
            rows.append({"name": f"{var}:{g}", "point": point, "lo": lo, "hi": hi})
    return pd.DataFrame(rows).set_index("name")


def diff_ci(d, var, B=500, seed=42, hi="high", lo="low"):
    """高組 − 低組的 ATC 差。兩組不重疊，各自獨立重抽。"""
    grp = tertile_groups(d, var)
    a = bootstrap(d[grp == hi].copy(), B=B, seed=seed)["ATC"].to_numpy()
    b = bootstrap(d[grp == lo].copy(), B=B, seed=seed + 1)["ATC"].to_numpy()
    diff = a - b
    l, u = np.quantile(diff, [0.025, 0.975])
    return {"var": var, "diff": diff.mean(), "lo": l, "hi": u}
