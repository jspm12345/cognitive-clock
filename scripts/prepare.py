"""Prepare the restricted numeric bundles documented in docs/inputs.md."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
from cognitive_clock.prepare import pack


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exports", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--clock-only", action="store_true", help="Pack only the cognitive cohort")
    args = parser.parse_args()
    n = pack(args.exports, args.destination, clock_only=args.clock_only)
    print(f"Packed {n} rows. Keep all derived files in protected storage.")
