"""Run this archived FHN benchmark configuration."""

from pathlib import Path
import sys


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from shared.fhn.run import main

    main([*sys.argv[1:], "--noise", "0", "--model", "SPIN-Stage1"])
