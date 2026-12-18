"""Step 2：主要估計（花費、購買機率、ATC 四法、相對提升、E-value）。"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from config import B, COVS_T, RESULTS_DIR
from src.data import load_final
from src.estimators import atc_methods, e_value_table, estimate_t, pooled_sd
from src.inference import bootstrap, bootstrap_atc, ci_table, lift_table

d = load_final()
print(d.groupby("Z")[COVS_T + ["post_spend", "buy"]].mean().round(3))

# 1) 主結果：花費
ci = ci_table(bootstrap(d, B=B["main"]), estimate_t(d))
ci.to_csv(RESULTS_DIR / "ci_main.csv")
print(ci.round(4))

# 2) E-value（連續結果 → 近似 RR）
sd_y = pooled_sd(d)
ev = e_value_table(ci, sd_y)
ev.to_csv(RESULTS_DIR / "evalue.csv")
print(f"sd_y = {sd_y:.4f}")
print(ev.round(2))

# 3) ATC 六種估法
lin, gbm = atc_methods(d, "linear"), atc_methods(d, "gbm")
point = pd.Series({
    "IPW": lin["ATC_IPW"], "Matching": lin["ATC_match"],
    "Regression(linear)": lin["ATC_reg"], "Regression(GBM)": gbm["ATC_reg"],
    "AIPW(linear)": lin["ATC_AIPW"], "AIPW(GBM)": gbm["ATC_AIPW"],
})
ci_atc = ci_table(bootstrap_atc(d, B=B["atc_methods"]), point)
ci_atc.to_csv(RESULTS_DIR / "ci_atc_methods.csv")
print(ci_atc.round(4))

# 4) 購買機率
ci_buy = ci_table(bootstrap(d, B=B["buy"], y="buy"), estimate_t(d, y="buy"))
ci_buy.to_csv(RESULTS_DIR / "ci_buy.csv")
print(ci_buy.round(4))

# 5) 相對提升
lift = lift_table(d, {"post_spend": "Spending", "buy": "Purchase probability"}, B=B["lift"])
lift.to_csv(RESULTS_DIR / "ci_lift.csv")
print(lift.round(3))
