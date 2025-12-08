from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"

def read_csv(name="train.csv"):
    p = DATA_DIR / name
    if not p.exists():
        raise FileNotFoundError(p)
    return pd.read_csv(p)
