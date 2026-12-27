"""Build the search index: python scripts/build_index.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from newsrag.config import Settings  # noqa: E402
from newsrag.netfix import use_system_certs  # noqa: E402
from newsrag.retrieval import build_index  # noqa: E402

if __name__ == "__main__":
    use_system_certs()
    build_index(Settings())
