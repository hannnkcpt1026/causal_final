"""資料：讀取、抽樣、建特徵、取最終樣本。"""
import pandas as pd

from config import DATA_DIR, PROC_DIR, SAMPLE_FRAC, SEED, T0
from .estimators import fit_ps_t


def load_customers():
    return pd.read_parquet(DATA_DIR / "customers.parquet")


def sample_ids(cust):
    return cust["customer_id"].sample(frac=SAMPLE_FRAC, random_state=SEED)


def load_transactions(ids):
    """只讀抽樣顧客的交易"""
    import pyarrow.dataset as ds
    tx = (ds.dataset(str(DATA_DIR / "transactions_train.parquet"))
          .to_table(columns=["t_dat", "customer_id", "price", "sales_channel_id"],
                    filter=ds.field("customer_id").isin(list(ids)))
          .to_pandas())
    tx["t_dat"] = pd.to_datetime(tx["t_dat"])
    return tx


def build_features(tx, cust, t0=T0):
    """T0 前 → 共變數；T0 後 → post_spend；Z = 會員狀態 ACTIVE。"""
    pre, post = tx[tx.t_dat < t0], tx[tx.t_dat >= t0]
    X = pre.groupby("customer_id").agg(
        pre_spend=("price", "sum"),
        pre_items=("price", "size"),
        pre_days=("t_dat", "nunique"),
        pre_online=("sales_channel_id", lambda s: (s == 2).mean()),
        last_buy=("t_dat", "max"),
    )
    X["recency"] = (t0 - X.pop("last_buy")).dt.days
    Y = post.groupby("customer_id")["price"].sum().rename("post_spend")

    df = (X.join(Y, how="left").fillna({"post_spend": 0})
           .join(cust.set_index("customer_id")[["club_member_status", "age"]]))
    df = df[df.club_member_status.isin(["ACTIVE", "PRE-CREATE"])].copy()
    df["Z"] = (df.club_member_status == "ACTIVE").astype(int)
    df["age_missing"] = df["age"].isna().astype(int)
    df["age"] = df["age"].fillna(df["age"].median())
    df["buy"] = (df.post_spend > 0).astype(int)
    return df


def online_only(df):
    """前期線上購買占比 > 99%（結構性 positivity 問題，見簡報）。"""
    return df[df.pre_online > 0.99].copy()


def final_sample(on):
    """去掉年齡缺失 → 估 ps → 砍掉 ps 高於非會員最大值的會員。"""
    d = on[on.age_missing == 0].copy()
    d["ps"] = fit_ps_t(d)[1]
    hi = d.loc[d.Z == 0, "ps"].max()
    return d[d.ps <= hi].copy(), hi


# 中間檔（data/processed/，不進 git）
def save_processed(obj, name):
    obj.to_parquet(PROC_DIR / name)


def load_df():
    return pd.read_parquet(PROC_DIR / "hm_analysis.parquet")


def load_final():
    return pd.read_parquet(PROC_DIR / "hm_final_sample.parquet")


def load_tx():
    return pd.read_parquet(PROC_DIR / "tx_sample.parquet")
