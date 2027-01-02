"""A fixed FoldBench subset: each task's targets drawn evenly across its token-count quartiles, seeded, so every branch and
card folds the same ones. A target drawn for one task is scored on every task that names it.

    python3 subset.py <manifest.csv> --out=<subset.txt> [--scale=1] [--within=<subset.txt>]

--scale multiplies every task's count (0.2 for a smoke run, 1 for the default ~150 targets, 0 for the whole benchmark).
--within draws only from another subset, so a smoke run's targets are some of the default's and need no inputs of their own.
"""
import argparse
import csv
import math
import os
import random
import sys

# targets a task at --scale=1; FoldBench's leaderboard omits the nucleic-acid monomers (too few targets), so do these
PER_TASK = {"monomer_protein": 30, "interface_protein_ligand": 30, "interface_protein_protein": 25,
            "interface_antibody_antigen": 20, "interface_protein_dna": 20, "interface_protein_rna": 15,
            "interface_protein_peptide": 10}
SEED = 20261219


def select_subset(rows, scale):
    if not math.isfinite(scale) or scale < 0:
        raise ValueError(f"--scale must be finite and >= 0, got {scale!r}")
    parsed = []
    for idx, r in enumerate(rows, 1):
        pdb_id = r.get("pdb_id")
        tasks = r.get("tasks")
        raw_tokens = r.get("tokens")
        if not isinstance(pdb_id, str) or not pdb_id.strip() or tasks is None or raw_tokens is None:
            raise ValueError(f"manifest row {idx}: missing required pdb_id/tasks/tokens field")
        if isinstance(raw_tokens, bool):
            raise ValueError(f"manifest row {idx} ({pdb_id}): invalid tokens {raw_tokens!r}")
        try:
            tokens = int(raw_tokens)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"manifest row {idx} ({pdb_id}): invalid tokens {raw_tokens!r}") from exc
        if tokens < 0:
            raise ValueError(f"manifest row {idx} ({pdb_id}): invalid tokens {raw_tokens!r}")
        parsed.append((pdb_id, tokens, set(tasks.split())))
    chosen = set()
    for task, n in PER_TASK.items():
        pool = sorted((r for r in parsed if task in r[2]), key=lambda r: (r[1], r[0]))
        if not pool:
            continue
        if scale == 0:
            chosen.update(r[0] for r in pool)
            continue
        want = max(1, round(n * scale))
        rng = random.Random(f"{SEED}-{task}")
        quart = [pool[i * len(pool) // 4:(i + 1) * len(pool) // 4] for i in range(4)]
        added = 0
        for q, part in enumerate(quart):
            k = want // 4 + (1 if q < want % 4 else 0)
            free = [r for r in part if r[0] not in chosen]
            take = rng.sample(free, min(k, len(free)))
            chosen.update(r[0] for r in take)
            added += len(take)
        if added < want:
            free = [r for r in pool if r[0] not in chosen]
            if free:
                chosen.update(r[0] for r in rng.sample(free, min(want - added, len(free))))
    return sorted(chosen)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("manifest")
    ap.add_argument("--out", required=True)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--within", help="draw only from this subset's targets")
    args = ap.parse_args(argv)
    if not math.isfinite(args.scale) or args.scale < 0:
        ap.error(f"--scale must be finite and >= 0, got {args.scale!r}")

    with open(args.manifest, newline="") as f:
        rows = list(csv.DictReader(f))
    if args.within:
        with open(args.within) as f:
            inside = set(f.read().split())
        for idx, r in enumerate(rows, 1):
            if "pdb_id" not in r:
                raise ValueError(f"manifest row {idx}: missing required pdb_id/tasks/tokens field")
        rows = [r for r in rows if r["pdb_id"] in inside]

    picked = select_subset(rows, args.scale)
    if not picked:
        sys.exit("subset is empty: no targets matched")
    chosen = set(picked)
    tmp = args.out + ".part"
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            f.write("\n".join(picked) + "\n")
        os.replace(tmp, args.out)
    except BaseException:
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass
        raise
    tok = sorted(int(r["tokens"]) for r in rows if r["pdb_id"] in chosen)
    print(f"{len(picked)} targets, tokens {tok[0]}..{tok[-1]} (median {tok[len(tok) // 2]})")
    for task in PER_TASK:
        print(f"  {task:28s} {sum(1 for r in rows if r['pdb_id'] in chosen and task in r['tasks'].split()):4d}")


if __name__ == "__main__":
    main()
