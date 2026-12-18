"""Step 3：診斷與穩健性（平衡、ESS、trimming、pre-trend）。"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import COVS_T, RESULTS_DIR
from src.data import load_df, load_final, load_tx, online_only
from src.diagnostics import balance_schemes, ess_table, pretrend, smd_table, trimming_table
from src.estimators import fit_ps_t, weights

d = load_final()
Z = d["Z"].to_numpy()
W = weights(Z, fit_ps_t(d)[1])          # 用最終樣本重估的 ps

# 平衡：ATC 加權前後、各方案比較、有效樣本數
smd = smd_table(d, COVS_T, W["ATC"])
smd.to_csv(RESULTS_DIR / "smd_atc.csv")
print(smd.round(3))

bal = balance_schemes(d, COVS_T, W)
bal.to_csv(RESULTS_DIR / "balance_schemes.csv")
print(bal.round(3))

ess = ess_table(Z, W)
ess.to_csv(RESULTS_DIR / "ess.csv")
print(ess.round(0))

# trimming 敏感度（母體會跟著改變，不是單純的穩健性）
trim = trimming_table(online_only(load_df()))
trim.to_csv(RESULTS_DIR / "trimming.csv")
print(trim.round(4))

# pre-trend：T0 前每 30 天的平均消費
pt = pretrend(load_tx(), d)
pt.to_csv(RESULTS_DIR / "pretrend.csv", index=False)
print(pt.round(3))
