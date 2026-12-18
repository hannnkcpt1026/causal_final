"""Step 4：子群（年齡、前期花費、ps 的三等分）。"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from config import B, RESULTS_DIR
from src.data import load_final
from src.estimators import fit_ps_t
from src.heterogeneity import cate_lift_table, cate_table, diff_ci

d = load_final()
d["ps_all"] = fit_ps_t(d)[1]
VARS = ["age", "pre_spend", "ps_all"]

cate = cate_table(d, VARS, B=B["cate"])
cate.to_csv(RESULTS_DIR / "ci_cate.csv")
print(cate.round(4))

cate_lift = cate_lift_table(d, VARS, B=B["cate"])
cate_lift.to_csv(RESULTS_DIR / "ci_cate_lift.csv")
print(cate_lift.round(3))

diffs = pd.DataFrame([diff_ci(d, v, B=B["diff"]) for v in ["age", "pre_spend"]]).set_index("var")
diffs.to_csv(RESULTS_DIR / "diff_ci.csv")
print(diffs.round(3))
