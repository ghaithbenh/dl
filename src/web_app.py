from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from main import run_web  # noqa: E402


if __name__ == "__main__":
    run_web()
