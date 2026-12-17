"""Run from the project root with Python 3.12. See README.md for installation."""
import os
import subprocess
import sys
from pathlib import Path

if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    os.chdir(root)
    os.environ["MPLBACKEND"] = "Agg"
    os.environ["PYTHONUTF8"] = "1"
    for module in ["src.modeling.train", "src.analysis", "src.notebooks", "src.dashboard",
                   "src.modeling.predict"]:
        subprocess.run([sys.executable, "-m", module], check=True)
    subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"], check=True)
    print("Complete. Open MaizeDemo.html to explore the fitted model.")
