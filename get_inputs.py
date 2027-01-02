#!/usr/bin/env python3
"""Download everything the check needs from this repository's release: the 150 frozen inputs, the experimental structures
they are scored against, and the scorer with all its packages (Linux x86_64). Standard library only.

    python3 get_inputs.py [--data=data] [--archives=<directory with the .tar.xz already downloaded>] [--no-scorer]

data/inputs/<pdb_id>.json (656 MB in all), data/structures/<pdb_id>.cif (108 MB), one a target, and data/manifest.csv. Every
file is checked against SHA256SUMS and SHA256SUMS-structures. The structures are FoldBench's own files, unchanged.

scorer/ holds FoldBench's evaluation code, OpenStructure and DockQ v2 (scorer/ost) and the Python that score.py, compare.py
and pool.py run with (scorer/py). It works only where it was unpacked: after moving it, delete it and run this again.
--no-scorer leaves it out, for a machine that only folds."""
import argparse
import hashlib
import os
import platform
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
URL = "https://github.com/sokrypton/colabfold-agents-foldbench/releases/download/v1/"
# (what, archive, its sha256, the list of its files, size to say)
SETS = [
    ("inputs", "foldbench-inputs-v1.tar.xz", "d31dc42c35ef82ccb2dcff81c134f042cda77a299a7e597fcefcaaca9c912487", "SHA256SUMS", "101 MB"),
    ("structures", "foldbench-structures-v1.tar.xz", "36d1ccf54b45d07c684f14371868cf0e6d08f4769391b0e70a4de4ca4c8e72d3", "SHA256SUMS-structures", "15 MB"),
]
SCORER = ("foldbench-scorer-linux-x86_64-v1.tar.xz", "4b5a5ec0aebffce9c7a7cdd2333b4ec9b21f0cf99194127eac29f052667142a5", "304 MB")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(1 << 20):
            h.update(block)
    return h.hexdigest()


def get(name, digest, size, tmp, args):
    """The archive's path, downloaded to tmp unless --archives has it, its sha256 checked."""
    if args.archives:
        archive = os.path.join(args.archives, name)
        if not os.path.isfile(archive):
            sys.exit(f"{archive}: archive not found")
    else:
        archive = os.path.join(tmp, name)
        print(f"downloading {URL}{name} ({size})", flush=True)
        with urllib.request.urlopen(URL + name) as r, open(archive, "wb") as f:
            shutil.copyfileobj(r, f, 1 << 20)
    if sha256(archive) != digest:
        sys.exit(f"{archive}: not the archive of release v1 (its sha256 differs)")
    return archive


def fetch_scorer(args):
    name, digest, size = SCORER
    out = os.path.join(HERE, "scorer")
    ready = os.path.join(out, "ready")              # (says which archive, and where: its programs hold their own path)
    want = f"{digest} {out}\n"
    if os.path.isfile(ready):
        with open(ready) as rf:
            if rf.read() == want:
                print(f"scorer ready, in {out}")
                return
    if len(out.split()) != 1:
        sys.exit(f"{out}: FoldBench's scripts do not work from a folder with a space in its path. Move this repository, or use --no-scorer")
    if platform.system() != "Linux" or platform.machine() != "x86_64":
        print("scorer left out: it is built for Linux x86_64. Score on such a machine")
        return
    if os.path.exists(out):
        sys.exit(f"{out} is there but incomplete, from another version, or moved: delete it and run this again")
    with tempfile.TemporaryDirectory(dir=HERE, prefix="scorer-") as tmp:
        archive = get(name, digest, size, tmp, args)
        print("unpacking the scorer (1.4 GB)", flush=True)
        subprocess.run(["tar", "-xf", archive, "-C", tmp], check=True)
        os.rename(os.path.join(tmp, "scorer"), out)
    for env in ("ost", "py"):
        b = os.path.join(out, env, "bin")
        subprocess.run([os.path.join(b, "python"), os.path.join(b, "conda-unpack")], check=True)
    with open(ready, "w") as f:
        f.write(want)
    print(f"scorer ready, in {out}")


def fetch(what, archive_name, digest, sums, size, args):
    want = {}
    with open(os.path.join(HERE, sums)) as f:
        for lineno, line in enumerate(f, 1):
            parts = line.split()
            if not parts:
                continue
            if len(parts) != 2:
                sys.exit(f"{sums}:{lineno}: malformed checksum line")
            d, name = parts
            want[name] = d
    if not want:
        sys.exit(f"{sums}: no checksum entries found")
    out = os.path.join(args.data, what)
    os.makedirs(out, exist_ok=True)

    def wrong():
        return [n for n, d in want.items() if not os.path.isfile(os.path.join(out, n)) or sha256(os.path.join(out, n)) != d]

    if wrong():
        with tempfile.TemporaryDirectory(dir=args.data) as tmp:
            archive = get(archive_name, digest, size, tmp, args)
            with tarfile.open(archive, "r:xz") as t:
                for m in t:
                    name = os.path.basename(m.name)
                    if m.isfile() and name in want:      # (only the names we expect, only into data/<what>)
                        with t.extractfile(m) as src, open(os.path.join(out, name), "wb") as dst:
                            shutil.copyfileobj(src, dst, 1 << 20)
    bad = wrong()
    if bad:
        sys.exit(f"{len(bad)} {what} missing or changed: {bad[:5]}")
    print(f"{len(want)} {what} checked, in {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=os.path.join(HERE, "data"))
    ap.add_argument("--archives", default="")
    ap.add_argument("--no-scorer", action="store_true")
    args = ap.parse_args()
    for one in SETS:
        fetch(*one, args)
    dst_manifest = os.path.join(args.data, "manifest.csv")
    tmp_manifest = dst_manifest + ".part"
    try:
        shutil.copyfile(os.path.join(HERE, "manifest.csv"), tmp_manifest)
        os.replace(tmp_manifest, dst_manifest)
    except BaseException:
        if os.path.exists(tmp_manifest):
            try:
                os.remove(tmp_manifest)
            except OSError:
                pass
        raise
    if not args.no_scorer:
        fetch_scorer(args)


if __name__ == "__main__":
    main()
