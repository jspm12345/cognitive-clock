"""Local entry point. Run from a checkout with the pinned dependencies installed."""
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent/"src"))

if __name__ == "__main__":
    from cognitive_clock.cli import main
    main()
