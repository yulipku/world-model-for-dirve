"""Cross-platform, offline test entry point after NumPy and Pillow installation."""
from pathlib import Path
import subprocess
import os
import sys
import tempfile

root = Path(__file__).resolve().parent
os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["PYTHONDONTWRITEBYTECODE"]="1"


def run(*args):
    subprocess.run([sys.executable,*args],cwd=root,check=True)


if __name__=="__main__":
    run("-m","unittest","discover","-s","tests","-v")
    with tempfile.TemporaryDirectory() as tmp:
        run("-m","bridges.omni","--dry-run","--chunks","2","--out",tmp)
    run("-m","loopwm","bench","--seeds","20","--out","runs/evaluation")
    run("-m","loopwm.stress","--out","runs/evaluation/stress.csv")
    print("Completed offline validation. See runs/evaluation/. No GPU weights used.")
