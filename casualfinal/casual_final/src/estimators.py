"""估計：propensity score、各種 estimand、ATC 四種估法、E-value。"""
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from config import COVS_T, LOG_COLS, PS_CLIP


def make_X(d, covs=COVS_T):
    """取共變數；右偏的欄位 log1p。"""
    X = d[list(covs)].copy()
    for c in LOG_COLS:
        if c in X.columns:
            X[c] = np.log1p(X[c])
    return X


def fit_ps_t(d, covs=COVS_T, tcol="Z"):
    """logistic ps。回傳 (X, ps)，ps 已 clip。"""
    X = make_X(d, covs)
    m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(X, d[tcol])
    return X, np.clip(m.predict_proba(X)[:, 1], *PS_CLIP)


def wdiff(Y, Z, w):
    """Hajek 加權差。"""
    return np.sum(w * Z * Y) / np.sum(w * Z) - np.sum(w * (1 - Z) * Y) / np.sum(w * (1 - Z))


def weights(Z, e):
    """各 estimand 的權重（每人一個）。"""
    return {
        "ATE": Z / e + (1 - Z) / (1 - e),
        "ATT": np.where(Z == 1, 1.0, e / (1 - e)),
        "ATC": np.where(Z == 1, (1 - e) / e, 1.0),
        "ATO": np.where(Z == 1, 1 - e, e),
    }


def estimate_t(d, y="post_spend", covs=COVS_T):
    """naive / ATE / ATT / ATC / ATO（加權差）＋ ATE 的 AIPW。"""
    Z = d["Z"].values
    Y = d[y].values
    X, e = fit_ps_t(d, covs)

    out = {"naive": Y[Z == 1].mean() - Y[Z == 0].mean()}
    out.update({k: wdiff(Y, Z, w) for k, w in weights(Z, e).items()})

    m1 = LinearRegression().fit(X[Z == 1], Y[Z == 1]).predict(X)
    m0 = LinearRegression().fit(X[Z == 0], Y[Z == 0]).predict(X)
    out["ATE_AIPW"] = np.mean(m1 - m0 + Z * (Y - m1) / e - (1 - Z) * (Y - m0) / (1 - e))
    return out


def atc_methods(d, outcome="linear", covs=COVS_T):
    """ATC 的四種估法：IPW / regression / AIPW / 5-NN matching。
    outcome：m1(x) 用 'linear' 或 'gbm'（只影響 regression 與 AIPW）。"""
    Z = d["Z"].values
    Y = d["post_spend"].values
    X, e = fit_ps_t(d, covs)
    Xv = X.values

    reg = LinearRegression() if outcome == "linear" else GradientBoostingRegressor(random_state=0)
    m1 = reg.fit(Xv[Z == 1], Y[Z == 1]).predict(Xv)

    out = {}
    out["ATC_IPW"] = wdiff(Y, Z, np.where(Z == 1, (1 - e) / e, 1))
    out["ATC_reg"] = np.mean(m1[Z == 0] - Y[Z == 0])
    n0 = (Z == 0).sum()
    out["ATC_AIPW"] = np.sum((1 - Z) * (m1 - Y) + Z * (1 - e) / e * (Y - m1)) / n0

    lg = np.log(e / (1 - e)).reshape(-1, 1)           # 在 logit(ps) 上配對，可重複使用
    nn = NearestNeighbors(n_neighbors=5).fit(lg[Z == 1])
    _, idx = nn.kneighbors(lg[Z == 0])
    out["ATC_match"] = np.mean(Y[Z == 1][idx].mean(axis=1) - Y[Z == 0])
    return out


def pooled_sd(d, y="post_spend"):
    """兩組合併 SD，E-value 用來標準化。"""
    return np.sqrt((d.loc[d.Z == 1, y].var() + d.loc[d.Z == 0, y].var()) / 2)


def e_value(d_std):
    """連續結果 E-value：RR ≈ exp(0.91 d)（VanderWeele & Ding, 2017）。"""
    RR = np.exp(0.91 * abs(d_std))
    return RR + np.sqrt(RR * (RR - 1))


def e_value_table(ci, sd_y, keys=("ATE", "ATT", "ATC", "ATO", "ATE_AIPW")):
    """點估計與 CI 下界（離 0 較近的那端）的 E-value。"""
    rows = [{"estimator": k,
             "E_point": e_value(ci.loc[k, "point"] / sd_y),
             "E_lowCI": e_value(ci.loc[k, "lo"] / sd_y)} for k in keys]
    return pd.DataFrame(rows).set_index("estimator")
