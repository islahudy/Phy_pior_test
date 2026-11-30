"""Nested data scaling with validation selection and sealed test evaluation."""
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
GROUPS=('S0','S1','S2','S3','S4')
SIZES=(1024,8192,65536)
DEPTHS=(1,2,3,4,6,8)
SEEDS=(0,1,2)
