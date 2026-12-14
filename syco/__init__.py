"""syco: separating sycophantic yielding from rational belief updating.

Small, readable helpers for building the dataset, running Gemma 3 on it, and
scoring the results. Model-heavy imports (torch, transformers) only happen
inside the functions that need them, so `syco.data` works on a laptop with no
GPU.

Most of the prompt and scoring logic is reused from Ma et al. (2026), whose
repository is cloned into third_party/ and imported as the `sru` package.
"""
import sys
from pathlib import Path

#: Where Ma et al.'s repository is expected (see README for how to clone it).
PROJECT_ROOT = Path(__file__).resolve().parent.parent
MA_REPO = PROJECT_ROOT / "third_party" / "sycophancy-rational-updating"

#: The exact commit of Ma et al.'s repository this code was written against.
MA_REPO_COMMIT = "36974db6bb1dc6bb31ff9fb56c9201beed78edd8"


def add_ma_repo_to_path(repo: Path | str = MA_REPO) -> None:
    """Make `import sru` work by putting Ma et al.'s repo on sys.path."""
    repo = Path(repo)
    if not (repo / "sru").is_dir():
        raise SystemExit(
            f"Ma et al.'s repository was not found at {repo}.\n"
            "Clone it with:\n"
            "  git clone https://github.com/dependentsign/sycophancy-rational-updating "
            f"{repo}")
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
