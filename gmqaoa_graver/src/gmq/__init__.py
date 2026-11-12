"""GM-QAOA as the Graver sampler in GAMA."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = ROOT / "cache"
BOX_LO, BOX_HI = -2, 1  # kernel box {-2,-1,0,1}: 4 values per variable
