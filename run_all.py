"""Runs steps 1-5 in order:  python run_all.py"""
import subprocess, sys
for s in ["01_prepare_data.py", "02_explore_data.py", "03_train_models.py", "04_paytm_backtest.py", "05_simulation.py"]:
    print("\n" + "=" * 70 + f"\nRUNNING {s}\n" + "=" * 70)
    if subprocess.call([sys.executable, s]) != 0:
        sys.exit(f"\nStopped: {s} failed. Read the message above, fix it, run again.")
print("\nALL DONE. Look in outputs/tables and outputs/figures.")
