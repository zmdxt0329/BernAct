"""Prepare official RLBench TRAIN inputs and their content-bound native cache."""

from pathlib import Path
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "methods"))
from spatial_memory.prepare_assets import main

if __name__ == "__main__":
    main()
