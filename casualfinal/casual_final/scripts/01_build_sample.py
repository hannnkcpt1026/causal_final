"""Step 1：讀原始資料 → 建特徵 → 純線上樣本 → 最終樣本。需要 pyarrow。"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import (build_features, final_sample, load_customers, load_transactions,
                      online_only, sample_ids, save_processed)

cust = load_customers()
tx = load_transactions(sample_ids(cust))
print("transactions:", tx.shape, tx.t_dat.min().date(), "~", tx.t_dat.max().date())

df = build_features(tx, cust)
on = online_only(df)
on_t, hi = final_sample(on)

print("全部會員/非會員:", df.Z.value_counts().to_dict())
print("純線上         :", on.Z.value_counts().to_dict())
print(f"最終樣本       : {on_t.Z.value_counts().to_dict()}  (ps 上限 {hi:.3f})")

save_processed(df, "hm_analysis.parquet")
save_processed(on_t, "hm_final_sample.parquet")
save_processed(tx, "tx_sample.parquet")
