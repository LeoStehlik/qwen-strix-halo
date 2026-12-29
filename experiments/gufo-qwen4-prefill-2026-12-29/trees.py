"""Verify the patches against v2026.12.3 without touching the supplied checkout's index."""

import argparse
import os
import subprocess as sp
import tempfile
from pathlib import Path

BASE = "0381ccf80c71f96ff5b3f8522ec8cb76c35a623b"
ROOT = Path(__file__).resolve().parent
TREES = {
    "qwen4-prefill": "216c065f58d2d22bcf8871f7de7fc1c37bb46685",
    "input-pitch": "e347f9694df7daf99c973cc2c759f52a95922312",
    "resident": "8286878cdc5430b915c51b0dcb73fb32e85e0003",
    "side": "46504f1fa72ee07094efee9524bf45fd61a9afbe",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path)
    a = parser.parse_args()
    with tempfile.TemporaryDirectory() as d:
        git = ["git", "-C", str(a.checkout)]
        original = sp.check_output(
            git + ["rev-parse", "--path-format=absolute", "--git-path", "objects"], text=True
        ).strip()
        objects = Path(d) / "objects"
        objects.mkdir()
        env = dict(
            os.environ,
            GIT_INDEX_FILE=str(Path(d) / "index"),
            GIT_OBJECT_DIRECTORY=str(objects),
            GIT_ALTERNATE_OBJECT_DIRECTORIES=original,
        )

        def run(*cmd):
            return sp.check_output(git + list(cmd), env=env, text=True).strip()

        if run("rev-parse", "v2026.12.3^{commit}") != BASE:
            raise ValueError("unexpected source tag")
        for arm, wanted in TREES.items():
            run("read-tree", BASE if arm == "qwen4-prefill" else TREES["qwen4-prefill"])
            run("apply", "--cached", str(ROOT / f"{arm}.patch"))
            got = run("write-tree")
            if got != wanted:
                raise ValueError(f"{arm} tree differs: {got}")
            print(arm, got)


if __name__ == "__main__":
    main()
