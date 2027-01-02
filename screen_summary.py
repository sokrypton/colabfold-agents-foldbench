"""Diagnostic interface tables. Never call FoldBench's drop-before-rank summary here."""
import csv
import math
import os
from collections import defaultdict
from pathlib import Path
from statistics import mean

if __package__:
    from .foldbench_eval import SCREEN, interface_key as key, sample_id
else:
    from foldbench_eval import SCREEN, interface_key as key, sample_id

SAMPLE_FIELDS = ["mode", "task", "pdb_id", "interface_chain_id_1", "interface_chain_id_2",
                 "seed", "sample", "ranking_score", "ranked", "selected", "status",
                 "self_check_failed", "dockq_score", "ligand_id", "rmsd", "lddt-pli", "hit"]
SUMMARY_FIELDS = ["mode", "task", "asked", "unscorable", "unavailable",
                  "ranked_scored", "ranked_hits", "ranked_mean_dockq",
                  "all_scored", "all_hits", "all_mean_dockq"]


def number(value, hi=1):
    if isinstance(value, bool):
        return None
    try:
        v = float(value)
    except (ValueError, TypeError):
        return None
    return v if math.isfinite(v) and 0 <= v <= hi else None


def measure(row, ligand):
    if ligand:
        return (None, number(row.get("rmsd"), math.inf),
                number(row.get("lddt-pli", row.get("lddt_pli"))), row.get("ligand_id", ""))
    return number(row.get("dockq_score")), None, None, ""


def sample_rows(task, wanted, raw, ranks, best, failed, unscorable):
    """Left join to requested interfaces and original samples, including missing rows."""
    ligand = task == "interface_protein_ligand"
    scores = {}
    for r in raw:
        pair = key(r)
        if pair not in wanted or pair[0] not in ranks:
            continue
        sample = sample_id(r)
        if sample not in ranks[pair[0]]:
            raise ValueError(f"{task}: unexpected sample {sample} for {pair}")
        value = measure(r, ligand)
        if scores.setdefault((pair, sample), value) != value:
            raise ValueError(f"{task}: conflicting scores for {pair} in sample {sample}")
    for pair in sorted(wanted):
        target, a, b = pair
        for sample, rank in sorted(ranks.get(target, {}).items()) or [(None, None)]:
            selected = sample is not None and best.get(target) == sample
            value = scores.get((pair, sample))
            dockq, rmsd, pli, ligand_id = value or (None, None, None, "")
            hit = None
            if ligand and rmsd is not None and pli is not None:
                hit = int(rmsd < 2 and pli > .8)
            elif dockq is not None:
                hit = int(dockq >= .23)
            status = "scored" if hit is not None else "invalid" if value else "missing"
            if sample is None:
                status = "failed" if target in failed else "no_prediction"
            seed, index = sample or (None, None)
            yield dict(mode=SCREEN, task=task, pdb_id=target, interface_chain_id_1=a, interface_chain_id_2=b,
                       seed=seed, sample=index, ranking_score=rank, ranked=int(target in best), selected=int(selected),
                       status=status, self_check_failed=int(pair in unscorable), dockq_score=dockq, ligand_id=ligand_id,
                       rmsd=rmsd, **{"lddt-pli": pli}, hit=hit)


def write_csv(path, rows, fieldnames=None):
    if fieldnames is not None:
        fields = list(fieldnames)
    elif rows:
        fields = list(rows[0])
    else:
        raise ValueError("fieldnames required when rows is empty")
    part = path.with_name(path.name + ".part")
    try:
        with part.open("w", newline="") as f:
            out = csv.DictWriter(f, fieldnames=fields)
            out.writeheader()
            out.writerows(rows)
        os.replace(part, path)
    except BaseException:
        part.unlink(missing_ok=True)
        raise


def write_screen(report, refs, best, want, tables, scored, unscorable, failed, omitted):
    ranks = defaultdict(dict)
    for r in refs:
        ranks[r["pdb_id"]][sample_id(r)] = r["ranking_score"]
    samples, summary = [], []
    for task, wanted in want.items():
        rows = list(sample_rows(task, wanted, tables[task], ranks, best, failed, unscorable[task]))
        samples.extend(rows)
        finite = [r for r in rows if r["hit"] is not None]
        picked = [r for r in finite if r["selected"]]
        if {key(r) for r in picked} != scored[task]:
            raise ValueError(f"{task}: screen disagrees with ranked coverage")
        line = dict(mode=SCREEN, task=task, asked=len(wanted), unscorable=len(unscorable[task]),
                    unavailable="structure lDDT, TM-score, rigid scores")
        for which, group in [("ranked", picked), ("all", finite)]:
            values = [r["dockq_score"] for r in group if r["dockq_score"] is not None]
            line[which + "_scored"] = len(group)
            line[which + "_hits"] = sum(r["hit"] for r in group)
            line[which + "_mean_dockq"] = mean(values) if values else None
        summary.append(line)
    for task, count in omitted.items():
        summary.append(dict(mode=SCREEN, task=task, asked=count, unavailable="monomer lDDT"))
    write_csv(Path(report) / "samples.csv", samples, SAMPLE_FIELDS)
    write_csv(Path(report) / "screen.csv", summary, SUMMARY_FIELDS)
