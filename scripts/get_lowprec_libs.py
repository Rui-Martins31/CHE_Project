"""Download the header-only libraries of the low-precision versions (DT = 3 to 7).

They go to knn/third_party/ (not in git), each at the commit used for the results:
    ml_dtypes   FP8 and FP4 types
    eigen       BF16 type, also needed by ml_dtypes (this is the commit ml_dtypes pins)
See docs/low-precision-libraries.md. The double and float versions do not need them.

Example:
    python scripts/get_lowprec_libs.py
"""

import subprocess
import sys
from pathlib import Path

THIRD_PARTY = Path(__file__).resolve().parents[1] / "knn" / "third_party"
LIBRARIES = {  # folder: (repository, commit, a header that must exist)
    "ml_dtypes": ("https://github.com/jax-ml/ml_dtypes.git",
                  "2bccc31997385b060825890aeb462a92a10841ba", "ml_dtypes/include/mxfloat.h"),
    "eigen": ("https://gitlab.com/libeigen/eigen.git",
              "e705485a725643d65b7432319eac407ee5588835", "Eigen/Core"),
}


def git(folder, *args):
    # core.autocrlf=false: keep the files byte for byte as in the repository
    return subprocess.run(["git", "-c", "core.autocrlf=false", *args], cwd=folder, check=True,
                          stdout=subprocess.PIPE, text=True).stdout.strip()


def main():
    for name, (url, commit, header) in LIBRARIES.items():
        folder = THIRD_PARTY / name
        folder.mkdir(parents=True, exist_ok=True)
        if not (folder / ".git").is_dir():
            git(folder, "init", "-q")
        if not (folder / header).is_file() or git(folder, "rev-parse", "HEAD") != commit:
            git(folder, "fetch", "-q", "--depth", "1", url, commit)
            git(folder, "checkout", "-q", "--detach", commit)
        print(f"{name}: {commit[:7]} in {folder}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
