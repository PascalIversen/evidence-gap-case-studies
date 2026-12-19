"""Check serialized PrePR-CT PyTorch Geometric cell datasets (`cells_*.pkl`) for `x == y`.

Usage:
    python verify_shipped_pickles.py path/to/Data/cells_*.pkl
"""
import argparse
import glob
import pickle
import numpy as np


def main():
    parser = argparse.ArgumentParser(
        description="Verify whether PrePR-CT cell tuples (x, y) satisfy x == y."
    )
    parser.add_argument(
        "paths",
        nargs="+",
        help="One or more paths or glob patterns pointing to cells_*.pkl files.",
    )
    args = parser.parse_args()

    files = []
    for pattern in args.paths:
        matched = sorted(glob.glob(pattern))
        files.extend(matched if matched else [pattern])

    for path in files:
        with open(path, "rb") as f:
            cells = pickle.load(f)
        eq = sum(int(np.array_equal(c.x.numpy(), c.y.numpy())) for c in cells)
        print(f"{path}: {eq}/{len(cells)} cells have x == y ({100.0 * eq / len(cells):.1f}%)")


if __name__ == "__main__":
    main()
