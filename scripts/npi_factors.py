"""Reconstruct NPI-Q factors in the original reference frame and audit S2 inputs."""
from pathlib import Path
import argparse
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
from cognitive_clock.data import Cohort, check, ensure_outside, load_config
from cognitive_clock.symptoms import audit_factors


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    folder, out = ensure_outside(args.directory), ensure_outside(args.output)
    check(not out.is_relative_to(folder) and not folder.is_relative_to(out), "Separate input and output")
    check(not out.exists() or not any(out.iterdir()), "Choose an empty output directory")
    cohort = Cohort.read(folder, load_config())
    loadings, checks = audit_factors(folder, cohort)
    out.mkdir(exist_ok=True, parents=True)
    loadings.to_csv(out/"loadings.csv", index=False)
    checks.to_csv(out/"score_agreement.csv", index=False)
    check(checks.max_abs_difference.max() < 1e-5, "NPI-Q scores differ. Review the factor frame.")
    print("PASS | Three NPI-Q factors agree across all diagnostic groups.")
