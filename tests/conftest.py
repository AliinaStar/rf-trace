import sys
from pathlib import Path

# scripts/ is not a package; its modules import each other by name (kaggle_common).
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
