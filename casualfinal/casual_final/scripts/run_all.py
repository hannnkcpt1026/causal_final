"""一次跑完全部步驟。
    python scripts/run_all.py                # 完整（B 見 config.py）
    python scripts/run_all.py --quick        # 煙霧測試，輸出到 _quick/
    python scripts/run_all.py --from-step 2  # 從第 2 步開始
"""
import argparse
import os
import runpy
from pathlib import Path

HERE = Path(__file__).resolve().parent
STEPS = ["01_build_sample.py", "02_estimate.py", "03_robustness.py",
         "04_heterogeneity.py", "05_figures.py"]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--from-step", type=int, default=1)
    args = ap.parse_args()
    if args.quick:
        os.environ["HM_QUICK"] = "1"      # 必須在 import config 之前設定
    for s in STEPS[args.from_step - 1:]:
        print(f"\n=== {s} ===")
        runpy.run_path(str(HERE / s), run_name="__main__")
