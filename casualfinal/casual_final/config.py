"""專案設定：路徑、樣本、共變數、bootstrap 次數。"""
import os
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
QUICK = os.environ.get("HM_QUICK") == "1"   # 煙霧測試：B 很小，輸出到 _quick/

# 路徑（原始資料不進 repo；用環境變數 HM_DATA_DIR 指到你放 parquet 的資料夾）
DATA_DIR = Path(os.environ.get("HM_DATA_DIR", ROOT / "data" / "raw"))
PROC_DIR = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "results" / ("_quick" if QUICK else "")
FIG_DIR = ROOT / "figures" / ("_quick" if QUICK else "")
for _p in (PROC_DIR, RESULTS_DIR, FIG_DIR):
    _p.mkdir(parents=True, exist_ok=True)

# 樣本與時間切分
SAMPLE_FRAC = float(os.environ.get("HM_SAMPLE_FRAC", 0.02))
SEED = 42
T0 = pd.Timestamp("2019-09-20")   # T0 之前 = 前期共變數，之後 = 結果

# 共變數
COVS_T = ["pre_spend", "pre_items", "pre_days", "recency", "age"]       # 主分析
COVS_ALL = COVS_T[:3] + ["pre_online"] + COVS_T[3:] + ["age_missing"]   # 全樣本 overlap 圖
COVS_ON = COVS_T + ["age_missing"]                                      # 純線上 overlap 圖
LOG_COLS = ["pre_spend", "pre_items", "pre_days"]                       # 進 ps 前取 log1p
PS_CLIP = (0.01, 0.99)

# bootstrap 次數
B = dict(main=1000, atc_methods=200, buy=200, lift=200, cate=200, diff=500)
if QUICK:
    B = {k: 5 for k in B}
