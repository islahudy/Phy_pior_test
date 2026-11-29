"""Independent experiment package: keep running P3 src/scripts assets untouched."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
