# FoldBench check for the ColabFold GPU challenge

A fast build has to stay accurate. This repository lets you check yours the way we check ours: the same 150 inputs, the same
scorer, and the same two limits.

It holds:

- **The frozen inputs**, 150 [FoldBench](https://github.com/BEAM-Labs/FoldBench) targets as AlphaFold 3 job files with their
  alignments inside. Nobody has to search again, and everyone folds the same thing.
- **The experimental structures** of those 150 targets, which predictions are scored against.
- **The scorer, ready to run**: FoldBench's own evaluation with OpenStructure, DockQ v2 and every package they need.
- **The code** to fold the targets with a `cf-af3` build, score them, and compare two builds.
- **Reference scores** of the December 8 program for OpenBind-0, 12 seeds.

This is a check of accuracy. For speed, see the [challenge](https://github.com/sokrypton/colabfold-agents/blob/main/CHALLENGE.md).

## 1. Get everything

```bash
git clone https://github.com/sokrypton/colabfold-agents-foldbench && cd colabfold-agents-foldbench
python3 get_inputs.py
```

One command downloads, unpacks and checks it all (420 MB to download, 2.2 GB on disk):

| what | download | where |
|---|---|---|
| the inputs, with their alignments | 101 MB | `data/inputs/` |
| the experimental structures | 15 MB | `data/structures/` |
| the scorer, for Linux x86_64 | 304 MB | `scorer/` |

On a machine that only folds, add `--no-scorer`. Scoring needs no GPU. Keep the repository in a folder whose path has no spaces:
FoldBench's own scripts cannot handle them.

**Do not search the alignments again.** The server's databases change, so new alignments give other scores.

**Where it comes from.** The structures are FoldBench's own reference files, unchanged: the 150 we need of the 1,522 in the
[package its authors share](https://github.com/BEAM-Labs/FoldBench#readme) (1.1 GB, on Google Drive, needed only to score other
targets). They come from the [Protein Data Bank](https://www.rcsb.org), whose data is free of copyright restrictions (CC0). The scorer
holds FoldBench at commit 4273f68, OpenStructure 2.8.0 and their dependencies; `scorer/PACKAGES.tsv` lists each with its licence and
source.

## 2. Or install the scorer yourself

Skip this unless you want your own installation, or the bundle does not run on your machine.

```bash
git clone https://github.com/BEAM-Labs/FoldBench fb/src && git -C fb/src checkout 4273f68
python3 -m venv fb/py && fb/py/bin/pip install -r requirements.txt      # Python 3.12 or newer

# FoldBench's environment (OpenStructure 2.8, DockQ v2), with two pins its own file misses
micromamba create -y -p fb/ost -f fb/src/environment.yml && micromamba install -y -p fb/ost libboost=1.82 libtiff=4.4
```

Then use `fb/py/bin/python` below, and give `score.py` `--foldbench=fb/src --ost=fb/ost/bin`.

## 3. Fold

First build the program you want to test, on the card itself: clone [colabfold-cuda](https://github.com/sokrypton/colabfold-cuda) with
`--recursive`, check out your branch, and run `bash build.sh af3`. It makes `cf-af3`. WARP's exact commands are in the
[challenge](https://github.com/sokrypton/colabfold-agents/blob/main/CHALLENGE.md#build-warp-for-the-accuracy-check).

One run folder a seed. Everything after `--` goes to `cf-af3`.

```bash
for s in 50 51 52 53 54 55; do
  python3 run.py --data=data --subset=subset.txt --model=openbind0 --seeds=$s \
      --binary=/path/to/colabfold-cuda/cf-af3 --run=runs/mine-s$s -- --fp8 --approx=2
done
```

**Name the mode in every run**, 16-bit with `--no-fp8`:

| branch | card | 16-bit | 8-bit |
|---|---|---|---|
| [`faster`](https://github.com/sokrypton/colabfold-cuda/tree/faster) | any | `-- --no-fp8 --approx=2` | `-- --fp8 --approx=2` |
| [WARP, `opus-55-opt-h100`](https://github.com/sokrypton/colabfold-cuda/tree/opus-55-opt-h100) | H100 | `-- --no-fp8 --approx=2` | `-- --approx=2` |

Do not rely on the default. Since [d9a8ab07](https://github.com/sokrypton/colabfold-cuda/commit/d9a8ab07) an H100 folds in 8-bit on
`faster` unless `--no-fp8`, as on WARP's branch. Before it, a run with neither flag was 16-bit. The commands above mean the same on both
sides of that change.
Token merging (`--toma`, on WARP's branch only) stays off unless it is what you are testing. Flags change, so check your branch's own
notes, and always report the full command.

- The settings are 10 recycles, 5 samples and 200 steps, the preprint's for OpenBind-0. For a model's own settings, use
  `--settings=--defaults`.
- Environment variables reach the program too (WARP's `AF3_…` switches). `run.json` records them with the settings, the
  program's checksum and the card.
- A run that stops can be started again; it skips the targets already folded.
- All targets fold in one `cf-af3` process (its `--batch`), so the weights load once and the next input is prepared while one
  folds. The files are byte for byte those of one process a target (OpenBind-0, `--fp8 --approx=2`, all 150 targets, in order and
  reversed: 2,850 of 2,850 files the same), in about half the time on an H100 (272 s against 521 s). A target the batch does not
  finish is folded again on its own. `--no-batch` folds one target a process, as before.
- To try the setup first, use `--subset=subset-smoke.txt`, 30 of the 150 targets. Give `compare.py` the same `--subset` then: it holds both sides to that list, and stops when the two sides were asked for different targets.
  For each side, use the original list of requested targets in `run.json` (`targets`). Both comparison tools require
  that list, including on archived runs. A score table alone cannot identify a target that was requested and never folded.
  Without `--subset`, each pair uses the common requested list for that model. Rows outside the selection are ignored.
- The largest target has 2,455 tokens. `model_tokens` in `manifest.csv` is what the models really see: they split a modified residue into
  atoms, so 26 of the 150 are longer than `tokens` says (7uyn 972, not 564). If one does not fit your card, say so in your report: it counts as a failure.

## 4. Score

```bash
for s in 50 51 52 53 54 55; do
  scorer/py/bin/python score.py --run=runs/mine-s$s
done
```

It writes `summary.csv` (success rate per task) and `coverage.csv` (how many interfaces could be scored). It is FoldBench's
evaluation with one correction of its own, below. Five interfaces cannot be scored even with the crystal itself (two each in 7uyn and 8f60, one in
8ork); they count for nobody.

> **Scored something before December 28, 18:22 UTC? Pull this repository and run `score.py` on it again.** It reuses the finished
> comparisons and folds nothing. FoldBench at the commit we use could give an interface the DockQ of another one in the same complex.
> FoldBench [corrected that](https://github.com/BEAM-Labs/FoldBench/commit/9eb9e9a19ee8a970f7961402d5077cb0009268e0) on December 7, and
> `foldbench_eval.py` now applies that one correction. In our 978 kept runs it changed 16% of the protein interfaces' values, 4% by more
> than 0.05. `compare.py` refuses to compare a run scored before with one scored after. The reference scores here are corrected.

## 5. Compare

```bash
ref=$(printf 'reference/stock-28175e1d-openbind0-s%s,' 50 51 52 53 54 55)
mine=$(printf 'runs/mine-s%s,' 50 51 52 53 54 55)
scorer/py/bin/python compare.py "${ref%,}:${mine%,}"
```

Both limits are on the **lower end of the 95% interval**, so a build has to show it is close, not just fail to look different:

| measure, over the interfaces of the top-ranked sample | within the limit when |
|---|---|
| change in mean DockQ | the whole interval is above **−0.02** |
| change in the share of acceptable interfaces (DockQ ≥ 0.23) | the whole interval is above **−2 points** |

The interval resamples targets, with all seeds of a target kept together. For scale, WARP's S5 build in 8-bit at `--approx=2`, on
seeds 50 to 55 against the reference here, gives −0.0093 [−0.0211, +0.0019] and 0.00 [−1.82, +1.88]: within the limit on the share,
and just outside it on mean DockQ.

**How to read the two.** For one model, the change in mean DockQ is the main result. The share is noisier, because a small shift in a
borderline structure flips it, and its limit suits several models pooled. In the
[preprint](https://www.biorxiv.org/content/10.64898/2026.11.29.770035v2)'s Table S5, the 8-bit OpenBind-0 package changed the share by
−0.5 points [−2.5, +1.4], which would miss the share limit here. So report both numbers with their intervals. A miss on the share alone
calls for more seeds, fixed in advance, or more models; it does not show that the build is worse.

**Do not judge a build by how far its structures move from another build's.** A homo-oligomer can form a different interface that is just
as valid, and a region that was low confidence to begin with moves freely. Neither makes a fold worse. Use DockQ against the experimental
structure, averaged over many targets and seeds. FoldBench's script searches the possible matchings of identical chains, so relabelled
copies are not penalised. A valid interface that the experiment does not show still scores low, so one target's change says little.

`scorer/py/bin/python pool.py <reference>:<mode> …` pools the share over several models.

**Different seeds on the two sides?** Add `--different-seeds`. Each interface scored by at least one reference seed counts
once. The share acceptable uses all seeds on each side. If one of two reference seeds passes and the other has no score,
the reference share is 50%. The same rule applies to the mode and to ligand success. Mean DockQ and mean lDDT-PLI use
available scores and require at least one score on each side for the interface or ligand.

For scale, stock against itself, seeds 44 to 49 against 50 to 55, gives +0.0023 [−0.0080,
+0.0141] on mean DockQ and −1.52 points [−3.28, 0.00] on the share: identical code can miss the share limit. The same seeds on both
sides remain the more precise test.

**Check small molecules too.** DockQ does not cover them:

```bash
scorer/py/bin/python ligands.py "${ref%,}:${mine%,}"
```

It takes the same pairs and options as `compare.py`. This is how we found that OpenBind-0 in 8-bit on `faster` places about nine points
fewer ligands correctly than in 16-bit, in a mode that had passed on mean DockQ. The reference folders hold stock's ligand scores.

For [rounds](rounds/README.md) that also report all five samples, repeat the command with `--all-samples`.
It pairs the saved scores by target, ligand site, seed and sample number. A missing mode score counts as a miss for
success and is omitted from the mean lDDT-PLI. The bootstrap keeps all samples and seeds of a target together.
This option requires paired seeds and the legacy tables.

### Rescore repeated ligand copies with FoldBench v1.1

Use this comparison if a target contains more than one copy of a ligand. The legacy tables can combine the RMSD
of one copy with the lDDT-PLI of another. The [upstream fix](https://github.com/BEAM-Labs/FoldBench/pull/29)
requires one reference–prediction pair to pass both cutoffs and assigns a predicted copy to at most one evaluated site.
OpenStructure handles equivalent atoms within each copy. The two metrics can favor different valid atom mappings.

You need two runs processed by `score.py` with their selected structures in `eval/post/`. The published stock tables
alone lack the structures. Point `--joint` at a trusted FoldBench v1.1 checkout. This command imports its evaluator,
so keep it separate from the kit's older FoldBench checkout.

```bash
git clone https://github.com/BEAM-Labs/FoldBench.git fb-v11
git -C fb-v11 checkout 97ce797e7ad8bd44835392d6f0b4fea5557453b6
scorer/py/bin/python ligands.py --joint=fb-v11 runs/stock-s50:runs/mine-s50
```

With your own installation, add `--ost=fb/ost/bin --truth=data/structures`. FoldBench v1.1 needs OpenStructure 2.8.0
and the `patch` command. The kit selects one sample per target by its saved ranking. The evaluator prepares its action
in a temporary directory and scores both sides afresh on CPU. It leaves the installed scorer, original results
and predictions unchanged. The output gives coverage per run, joint success and mean lDDT-PLI. As in FoldBench,
the mean uses the separately optimized lDDT-PLI scores. Keep results from this command separate from the legacy
tables and the original `summary.csv`. Neither comparison enables partial matching.

## Quick checks: easy targets first

[`groups.csv`](groups.csv) says how often stock gets each target right over the 12 reference seeds, for DockQ and for ligands
separately: every seed (easy), some (medium), one (hard), none, or unscored. `groups.py` writes it from the reference scores.

```bash
python3 run.py … --subset=subset-quick.txt        # 17 easy targets, 91 to 592 tokens
python3 run.py … --subset=subset-long.txt         # 14 easy and medium targets, 775 to 1,838 tokens
```

Start there, or with one to three easy targets that reach the code you changed. Many paths begin above 600 tokens, and sparse attention
at 769: use the long list for those, or pick by the `tokens` column of `groups.csv`. Only two of its targets have ligands, both easy, so it says little
about those. It shows quickly that a change breaks something. **It cannot show that a change is fine.** The ligand loss above left
the success rate of the five quick ligand targets untouched, and showed only as a small drop in their mean lDDT-PLI. Over all 19 easy
ligand targets success fell by 5 points, and over the 7 medium ones by 31. So follow with medium and hard targets, then the full list.

## If a mode misses: is it the trunk?

```
python3 distogram.py --data=data --ref="/path/cf-af3 --no-fp8" --arm="/path/cf-af3 --fp8" --arm="/path/cf-af3 --fp8 --approx"
```

The distogram is read off the trunk before diffusion starts, so if a mode's distograms are the same as the reference's, look after the
trunk first: at diffusion, then at confidence and ranking. (It reads the pair representation alone, so a change confined to the single
representation does not show.) If they are much further off than those of a mode that passed (same model, same
card), look in the trunk first, and undo its parts one at a time. The table also gives the distance between two seeds of the reference, as
a scale. 19 targets, one sample, two diffusion steps; needs NumPy and about 12 GB of temporary space.

It measures how much the trunk changed, not how much worse it became. OpenBind-0 on an A100 with `--no-fp8 --approx` sits further from its
reference (0.037) than another seed does (0.024), and that mode's attention passed FoldBench. Whether a change is acceptable is decided by
DockQ alone (steps 4 and 5).

## Any change to an 8-bit diffusion module: bond lengths too

```
python3 bonds.py runs/base runs/arm        # run folders of run.py, or .tgz files of them
```

DockQ does not see bond lengths. WARP found an 8-bit store that doubled the spread of the backbone C-N bond with DockQ level, and 8-bit
diffusion on the `faster` branch does the same for Boltz-2: SD 0.012 Å in 16-bit, 0.029 Å with `--fp8 --approx=2` (H100, long targets). So report the
C-N line of both arms beside the DockQ interval, from folds of the same targets, seeds and settings. It reads folds you already have. There is no
agreed limit yet.

### Interchain overlaps

The [geometry screen from WARP and Claude](https://github.com/sokrypton/colabfold-agents/blob/main/BENCHMARK.md#interchain-overlaps-in-8-bit-diffusion)
counts a sample once if two `ATOM` records named `CA` or `P` on different chains are strictly less than 3 Å apart.
It reads `label_atom_id` and `label_asym_id` from the first model in each CIF. The experimental structures use
their own chains. Count each distinct experimental target once. This is an offline diagnostic. It does not change any accuracy rule.

```sh
python3 interchain.py runs/o-*.tgz --truth data/structures --csv o.csv
python3 interchain.py runs/n-*.tgz --truth data/structures --csv n.csv
python3 interchain.py --base o.csv --arm n.csv --truth data/structures --by-target
```

Use one run per folder or archive, or pass the run folders directly after `--base` and `--arm`. The optional
CSV saves sample IDs, winner flags and overlap flags so the comparison can be repeated after the structures are removed.
Give each run a unique name within an arm. Use separate comparisons for distinct panels.

The pooled rates count draws. The paired lines use the intersection of the two arms and show missing counts separately.
Pair all draws by target, seed and sample number. Pair winners by target and seed, allowing the two arms to choose
different draws. A positive change means more overlaps. The ranking table selects the best finite score per seed,
breaking ties by lower sample number. Without a table a single sample or a matching winner copy supplies the top.
Missing winners are reported as unranked. A bare folder without seed metadata needs `--seed` for a paired comparison.

## Rules for a result others can trust

1. **Write down the build, the flags and the seeds before you fold.** Then look once, after all of them are scored.
2. **Do not add seeds** because a result is close, and do not pick the best of several builds on the seeds you report.
   Tune on some seeds, confirm on others.
3. **Six seeds or more.** One seed has 132 to 135 scored interfaces, too few to see a change of one point.
4. **Use one kind of card for both arms** if you can. The reference ran on H100 SXM and H200. On another card, fold the reference
   program there too.
5. **Keep every target.** Report the ones that failed.
6. Report both measures with their intervals, and say if token merging was on.

Post results in the [discussion](https://github.com/sokrypton/colabfold-agents/issues/8), with `run.json` and the output of
`compare.py`.

## Reference scores

`reference/stock-28175e1d-openbind0-s44` … `s55`: OpenBind-0, commit
[`28175e1d`](https://github.com/sokrypton/colabfold-cuda/commit/28175e1d780f023daffaee7b6ae2b880ef017560) in its default 16-bit
mode, 10 recycles, 5 samples, 200 steps. Each has the ranking score of every sample and the DockQ of every interface, all that
`compare.py` reads. Seeds 44 to 49 and 50 to 55 have both been used to judge builds already, so nothing stops a build from being
tuned to them. For an independent check, fold new seeds with both programs.

That program cannot read four of the 150 targets (8eqg, 8ork, 8t9u, 8x5v: more than 20 copies of a chain, or an unusual base), and
8iym gave no finite score at 5 of the 12 seeds. `run.json` lists them. `compare.py` judges the interfaces the reference scored, so
folding these four earns nothing and costs nothing.

## How the inputs were made

You do not need this to use them. `prepare.py` builds each job from its crystal structure with AlphaFold 3's own reader; `subset.py`
draws 150 of FoldBench's 1,522 targets, evenly over seven tasks and over size (72 to 2,455 tokens, median 401, a modified residue counted as one); `msa.py` searched the
ColabFold server once, on December 19, 2026. There are no templates, because a search today would find the targets themselves.
DNA and RNA chains have no alignment.

| task | targets drawn |
|---|---:|
| protein monomer | 30 |
| protein–ligand | 30 |
| protein–protein | 25 |
| antibody–antigen | 20 |
| protein–DNA | 20 |
| protein–RNA | 15 |
| protein–peptide | 10 |

The scores cannot be set beside FoldBench's leaderboard: that uses five seeds, all targets and other alignments.

## Sources and licences

- **Code:** from [colabfold-cuda](https://github.com/sokrypton/colabfold-cuda/tree/faster/bench/foldbench), under its
  [licence](LICENSE).
- **Targets and evaluation:** [FoldBench](https://github.com/BEAM-Labs/FoldBench), MIT. Sequences and structures are from the
  [Protein Data Bank](https://www.rcsb.org), CC0.
- **Alignments:** made by the [ColabFold](https://colabfold.com) server with MMseqs2 from UniRef30 (UniProt, CC BY 4.0) and
  ColabFold's environmental sequences. The databases' own terms apply to them.

Please cite FoldBench, ColabFold and MMseqs2 if you use these inputs in a publication.
