#!/usr/bin/env python3
"""How hard each target is for stock, from the reference scores: writes groups.csv, subset-quick.txt and
subset-long.txt. python3 groups.py

For DockQ a seed is a hit when the top-ranked sample reaches 0.23 on every interface scored for the target. For ligands it is a
hit when every ligand scored is placed correctly (RMSD below 2 A and lDDT-PLI above 0.8). The two are kept apart.

  easy    a hit on every seed
  medium  a hit on two seeds or more, not on all
  hard    a hit on one seed
  none    no hit on any seed: a target stock gets right one time in ten still shows no hit in 12 seeds 28% of the time
  unscored  no seed has a score

subset-quick.txt is a first look, not a verdict: the shortest easy targets of each kind.
subset-long.txt is for code that starts at 769 tokens, such as sparse attention: every easy or medium target of 769 to 2,048.

Tokens are the model's own count (model_tokens in manifest.csv: a modified residue is one token an atom)."""
import csv
import glob
import json
import os

import ligands
import pool

HERE = os.path.dirname(os.path.abspath(__file__))
KINDS = ("interface_protein_protein", "interface_antibody_antigen", "interface_protein_peptide", "interface_protein_dna", "interface_protein_rna")


def group(hits, seeds):
    if not seeds: return "unscored"
    return "easy" if hits == seeds else "none" if not hits else "hard" if hits == 1 else "medium"


def _write_atomic(path, writer):
    part = path + ".part"
    try:
        writer(part)
        os.replace(part, path)
    except BaseException:
        if os.path.exists(part):
            try:
                os.remove(part)
            except OSError:
                pass
        raise


def _write_text_atomic(path, text):
    def _writer(part):
        with open(part, "w") as f:
            f.write(text)
    _write_atomic(path, _writer)


def main():
    runs = sorted(glob.glob(os.path.join(glob.escape(HERE), "reference/stock-*-s*")))
    if not runs:
        raise SystemExit(f"{os.path.join(HERE, 'reference')}: no stock-*-s* reference runs found")
    with open(os.path.join(runs[0], "run.json")) as rf:
        asked = set(json.load(rf)["targets"])
    with open(os.path.join(HERE, "manifest.csv")) as mf:
        about = {r["pdb_id"]: r for r in csv.DictReader(mf)}
    missing = sorted(t for t in asked if t not in about)
    if missing:
        raise SystemExit(f"targets missing from manifest.csv: {', '.join(missing[:5])}")
    out = []
    for score, top, hit, kinds in (("dockq", lambda r: pool.top(r), lambda v: v >= pool.CUT, KINDS),
                                   ("ligand", ligands.top, ligands.success, ("interface_protein_ligand",))):
        seeds = {}
        for run in runs:
            by = {}
            for k, v in top(run).items(): by.setdefault(k[0], []).append(bool(hit(v)))
            for t, v in by.items(): seeds.setdefault(t, []).append(v)
        for t in sorted(asked):
            kind = [k for k in about[t]["tasks"].replace(";", " ").replace("|", " ").split() if k in kinds]
            if not kind: continue
            v = seeds.get(t, [])
            out.append(dict(score=score, target=t, kind=" ".join(k.replace("interface_", "") for k in kind), tokens=int(about[t]["model_tokens"]),
                            seeds=len(v), hits=sum(map(all, v)), interfaces=max(map(len, v), default=0),
                            interface_hits=sum(map(sum, v)), interface_scores=sum(map(len, v)),
                            group=(group(sum(map(all, v)), len(runs)) if v else "unscored")))
    if not out:
        raise SystemExit("no scored targets matched reference runs")
    def _write_groups(part):
        with open(part, "w", newline="") as f:
            w = csv.DictWriter(f, list(out[0]), lineterminator="\n"); w.writeheader(); w.writerows(out)
    _write_atomic(os.path.join(HERE, "groups.csv"), _write_groups)
    quick = []
    for kind in sorted({r["kind"] for r in out}):
        easy = sorted((r for r in out if r["kind"] == kind and r["group"] == "easy" and r["seeds"] == len(runs)), key=lambda r: int(about[r["target"]]["tokens"]))
        quick += [r["target"] for r in easy[:5 if kind == "protein_ligand" else 2]]
    quick = sorted(set(quick), key=lambda t: int(about[t]["tokens"]))
    _write_text_atomic(os.path.join(HERE, "subset-quick.txt"), "\n".join(quick) + "\n")
    long = sorted({r["target"] for r in out if r["group"] in ("easy", "medium") and 769 <= r["tokens"] <= 2048}, key=lambda t: int(about[t]["model_tokens"]))
    _write_text_atomic(os.path.join(HERE, "subset-long.txt"), "\n".join(long) + "\n")
    for score in ("dockq", "ligand"):
        n = [r["group"] for r in out if r["score"] == score]
        print(score, len(n), {g: n.count(g) for g in ("easy", "medium", "hard", "none", "unscored")})
    print("quick:", ", ".join(f"{t.split('-')[0]} ({about[t]['model_tokens']})" for t in quick))
    print("long:", ", ".join(f"{t.split('-')[0]} ({about[t]['model_tokens']})" for t in long))


if __name__ == "__main__":
    main()
