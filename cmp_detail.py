"""cmp_detail.py DIR_A DIR_B [--keys k1,k2 | --find]: whether two scorings' detail JSONs agree (eval/run/detail of two runs).

Every value is compared, and every list in its order, except the lists under UNORDERED: OpenStructure fills those from Python
sets, so their order changes from one process to the next even in two stock runs. They are compared as multisets (sorted,
duplicates kept). Run-folder paths are unified. --find compares every list in order and reports which keys' lists differ
only in order, instead of using UNORDERED. Exit 1 when any file differs or the file sets differ."""
import collections
import json
import os
import re
import sys

UNORDERED = {"bs_ref_res", "bs_mdl_res", "reference_bad_bonds"}   # (OpenBind-0 seed 50: stock vs stock, stock vs #45)


def unify(s):
    return re.sub(r"/runs/[^/]+/", "/runs/RUN/", s)


def _sorted(v):
    return sorted(v, key=lambda e: json.dumps(e, sort_keys=True))


def equal(a, b, keys, found=None, key=None):
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(equal(a[k], b[k], keys, found, k) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return False
        if key in keys:
            return equal(_sorted(a), _sorted(b), keys, found)
        if all(equal(x, y, keys, found) for x, y in zip(a, b)):
            return True
        if found is not None and equal(_sorted(a), _sorted(b), keys, found):
            found[key] += 1
            return True
        return False
    if isinstance(a, str) and isinstance(b, str):
        return unify(a) == unify(b)
    return type(a) is type(b) and a == b


def jsons(d):
    out = {}
    for root, _, files in os.walk(d):
        for f in files:
            if f.endswith(".json"):
                out[os.path.relpath(os.path.join(root, f), d)] = os.path.join(root, f)
    return out


def main(argv):
    a_dir, b_dir = argv[1:3]
    find = "--find" in argv
    keys = set() if find else set(argv[argv.index("--keys") + 1].split(",")) if "--keys" in argv else UNORDERED
    found = collections.Counter() if find else None
    fa, fb = jsons(a_dir), jsons(b_dir)
    print("files", len(fa), len(fb), "same set" if fa.keys() == fb.keys() else "DIFFERENT SETS")
    exact = bad = 0
    for f in sorted(fa.keys() & fb.keys()):
        ta, tb = open(fa[f]).read(), open(fb[f]).read()
        if unify(ta) == unify(tb):
            exact += 1
        elif not equal(json.loads(ta), json.loads(tb), keys, found):
            bad += 1
            print("DIFF", f)
    print("byte-equal", exact, "equal otherwise", len(fa.keys() & fb.keys()) - exact - bad, "different", bad)
    if find:
        print("lists equal only as multisets, by key:", dict(found))
    return 1 if bad or fa.keys() != fb.keys() else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
