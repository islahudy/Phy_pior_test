"""Independent depth versus scene complexity experiment."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GROUPS = ('S0', 'S1', 'S2', 'S3', 'S4')
DEPTHS = (1, 2, 3, 4, 6, 8)
SEEDS = (0, 1, 2)
