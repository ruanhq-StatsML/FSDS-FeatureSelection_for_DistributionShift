"""GitHub Actions adapter. For local files use optiver-attr prepare."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "part6" / "src")]
from build_features import SOURCE, download
from optiver_attribution.dataset import prepare

if __name__ == "__main__":
    labels = download(SOURCE["train"], Path("train.csv"))
    prepare("input", labels, dest="data")
