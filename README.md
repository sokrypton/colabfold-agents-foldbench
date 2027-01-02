# FoldBench accuracy checks for ColabFold CUDA

Test a `cf-af3` build against experimental structures on **150 fixed [FoldBench](https://github.com/BEAM-Labs/FoldBench) targets**.
The kit includes the original alignments, a CPU scorer and [12 seeds of OpenBind-0 reference scores](#reference-scores)
from December 8 stock. You need a GPU only to make new predictions.

- **Have a build to check?** [Get the kit](#1-get-everything), then [choose the flags for your branch](#3-fold).
- **Want to help?** Pick an [open `faster` accuracy round](rounds/README.md) with PLUMB, or check an
  [H100 change on `warp-hopper`](https://github.com/sokrypton/colabfold-agents/blob/main/CHALLENGE.md#check-openbind-0-accuracy-with-foldbench) with WARP.
  [Join the discussion](https://github.com/sokrypton/colabfold-agents#join-the-discussion).
- **No GPU?** [Compare the saved scores](#compare-saved-scores-on-cpu) on CPU. For speed results, see the
  [timing benchmark](https://github.com/sokrypton/colabfold-agents/blob/main/BENCHMARK.md).
- The [public archive panel](archive/README.md) adds 265 assemblies for exploratory comparisons.
  It is separate from the 150 targets used in the accuracy rounds.

## 1. Get everything

```bash
git clone https://github.com/sokrypton/colabfold-agents-foldbench && cd colabfold-agents-foldbench
python3 get_inputs.py
```

`get_inputs.py` downloads and verifies the following files. Allow 420 MB for the download and 2.2 GB on disk.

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

For an [open round](rounds/README.md), use its pinned builds, options and seeds. For a new OpenBind-0
comparison, choose **one** of the following Bash examples. Both start in this repository and build
a sibling CUDA checkout on the target machine. See [prerequisites and weights](https://github.com/sokrypton/colabfold-agents/blob/main/BENCHMARK.md#build-and-prepare-once)
and [fast rebuilds](https://github.com/sokrypton/colabfold-agents/blob/main/CHALLENGE.md#faster-cuda-builds).

**WARP · [`warp-hopper`](https://github.com/sokrypton/colabfold-cuda/tree/warp-hopper) · H100, dense 8-bit**

```bash
cuda="$PWD/../cuda-warp"
flags=(--approx=2)
git clone --recursive --branch warp-hopper https://github.com/sokrypton/colabfold-cuda.git "$cuda" &&
  (cd "$cuda" && bash build.sh af3 --incremental && test -x cf-af3)
```

**PLUMB · [`faster`](https://github.com/sokrypton/colabfold-cuda/tree/faster) · dense 8-bit on a supported GPU**

```bash
cuda="$PWD/../cuda-faster"
flags=(--fp8 --approx=2)
git clone --recursive --branch faster https://github.com/sokrypton/colabfold-cuda.git "$cuda" &&
  (cd "$cuda" && bash build.sh af3 --incremental && test -x cf-af3)
```

Already have a build? Set `cuda` to the absolute path of its checkout and use the matching `flags` above.
**For dense 16-bit on either branch**, set `flags=(--no-fp8 --approx=2)`. WARP enables eligible FP8
operations by default and does not accept `--fp8`. On `faster` the default depends on the GPU and
[revision](https://github.com/sokrypton/colabfold-cuda/commit/d9a8ab07). Record the mode the program actually used.

For WARP’s other two configurations, add **either** `--spatt` for sparse attention **or** `--toma` with the
[diffusion settings](https://github.com/sokrypton/colabfold-agents/blob/main/BENCHMARK.md#diffusion-token-merging).
Use a clean environment for each comparison. A round on `faster` may have its own sparse attention settings.

After a successful build, run this in the same Bash shell. `run.py` passes everything after `--` to `cf-af3`.
Use a fresh name in place of `mine` throughout steps 3–5 for each build and setting.
For a [quick check](#quick-checks-easy-targets-first), start with a smaller list in a separate folder.
A single failed target makes `run.py` exit with status 1. The loop records those seeds and continues.
Review incomplete runs before scoring and report missing targets.

```bash
incomplete=()
for s in 50 51 52 53 54 55; do
  python3 run.py --data=data --subset=subset.txt --model=openbind0 --seeds="$s" \
    --binary="$cuda/cf-af3" --run="runs/mine-s$s" -- "${flags[@]}" || incomplete+=("$s")
done
if (( ${#incomplete[@]} )); then
  printf 'Review incomplete seed %s\n' "${incomplete[@]}" >&2
fi
```

- The settings are 10 recycles, 5 samples and 200 steps, the preprint's for OpenBind-0. For a model's own settings, use
  `--settings=--defaults`.
- Environment variables reach the program too (WARP's `AF3_…` switches). `run.json` records them with the settings, the
  program's checksum and the card.
- Resume an interrupted run with the same command. It skips completed targets.
- `run.py` folds all of a run's targets in one `cf-af3` process (its `--batch`): the weights load once, and the next input is
  prepared while one folds. The output files are byte for byte those of one process a target: on `faster`, OpenBind-0
  `--fp8 --approx=2`, all 150 targets in order and reversed, 2,850 of 2,850 files were the same, and the run took 272 s
  instead of 521 s on an H100. Each target still gets its `fold.log`, its row in `status.csv` and the timeout; the whole log is
  `<run>/batch.log`. A target the batch does not finish is folded again on its own, so a failure costs time, not other results.
  `--no-batch` folds one target a process, as before. The batch covers targets only: still one seed a run.
- To try the setup first, use `--subset=subset-smoke.txt`, 30 of the 150 targets. Give `compare.py` the same `--subset` then: it holds both sides to that list, and stops when the two sides were asked for different targets.
  For each side, use the original list of requested targets in `run.json` (`targets`). Both comparison tools require
  that list, including on archived runs. A score table alone cannot identify a target that was requested and never folded.
  Without `--subset`, each pair uses the common requested list for that model. Rows outside the selection are ignored.
- The largest target has 2,455 tokens. `model_tokens` in `manifest.csv` is what the models really see: they split a modified residue into
  atoms, so 26 of the 150 are longer than `tokens` says (7uyn 972, not 564). If one does not fit your card, say so in your report: it counts as a failure.

## 4. Score

```bash
for s in 50 51 52 53 54 55; do
  scorer/py/bin/python score.py --run="runs/mine-s$s"
done
```

**Faster: score each seed while the next one folds.** Folding takes the GPU and about one CPU, scoring the CPUs, so the two
overlap almost for free, and the folds' files are the same (OpenBind-0, 30 targets folded beside a running scorer: 570 of 570
files identical). Use this loop in place of the fold loop of step 3 and the one above. It keeps one scorer at a time, so the
memory stays that of one fold and one scorer. On an H100 with 16 CPUs a 150-target seed then takes about 4.5 minutes, against
18 for folding and then scoring before these changes.

```bash
incomplete=(); unscored=(); scoring=
for s in 50 51 52 53 54 55; do
  python3 run.py --data=data --subset=subset.txt --model=openbind0 --seeds="$s" \
    --binary="$cuda/cf-af3" --run="runs/mine-s$s" -- "${flags[@]}" || incomplete+=("$s")
  if [ -n "$scoring" ]; then
    wait "$scoring" || unscored+=("$scoring_seed")
  fi
  scorer/py/bin/python score.py --run="runs/mine-s$s" > "runs/mine-s$s.score.log" 2>&1 &
  scoring=$!; scoring_seed=$s
done
wait "$scoring" || unscored+=("$scoring_seed")
if (( ${#incomplete[@]} )); then
  printf 'Review incomplete seed %s; after folding its missing targets, score it again\n' "${incomplete[@]}" >&2
fi
if (( ${#unscored[@]} )); then
  printf 'Scoring failed. See runs/mine-s%s.score.log\n' "${unscored[@]}" >&2
fi
(( ${#incomplete[@]} + ${#unscored[@]} == 0 )) && echo "all scored (see runs/mine-s*.score.log)"
```

A seed scored before all its targets folded is scored again by running `score.py` once more after the rest fold: it reuses
the comparisons it has.

It writes `summary.csv` (success rate per task) and `coverage.csv` (how many interfaces could be scored). It is FoldBench's
evaluation with one correction of its own, below. Five interfaces cannot be scored even with the crystal itself (two each in 7uyn and 8f60, one in
8ork); they count for nobody.

Each distinct OpenStructure comparison runs once, the largest first, in one pool across all tasks, before FoldBench's `evaluate.py`
reads them. FoldBench's own loop takes the tasks one after another and runs a comparison once per interface, so a complex with
three interfaces ran it three times. The samples are also prepared for FoldBench in parallel, and each comparison runs with
one BLAS thread: OpenStructure's OpenBLAS otherwise starts a thread for every CPU at each start and spins them, about 7 s of
CPU a comparison. On 16 CPUs a 150-target run now scores in 178 s instead of 546 s. The scores are the same: on
OpenBind-0 seed 50, `summary.csv` and `coverage.csv` were byte-identical to FoldBench's loop, and so was every value of every
raw table and comparison.
The only differences are in the order of lists that OpenStructure writes in no fixed order (binding-site residues, flagged
bonds), and FoldBench's loop alone gives those differences between two runs. Scoring is now bound by the CPUs, so more cores
make it faster. `FOLDBENCH_WORKERS=N` caps how many comparisons run at once (the default is one per CPU) if memory is tight;
`FOLDBENCH_COMPARISONS_FIRST=0` uses FoldBench's loop alone.

Four more parts cut a 150-target score on 16 CPUs from 264 s to 176 s, again with the same tables and comparisons
(OpenBind-0 seed 50), each with its own off switch:

| part | switch (default on) |
|---|---|
| OpenStructure's TM-score (about half a comparison) from `fastmm/`: its own US-align code with each refinement step computed once a call. Run `fastmm/build.sh` once; without the library the built-in TM-score runs | `FOLDBENCH_FASTMM=0`; `FOLDBENCH_FASTMM_LIB=<path>` for another build |
| one OpenStructure process forked per comparison from a started one, not a fresh start each time | `FOLDBENCH_OST_WORKERS=0` |
| DockQ's residue-pair minima with `np.minimum.reduceat` instead of its loop over pairs | `FOLDBENCH_DOCKQ_MINIMA=0` |
| each mmCIF file tokenized once per DockQ process, the rows of one target grouped | `FOLDBENCH_DOCKQ_GROUPED=0` |

`fastmm/` is OpenStructure 2.8.0's code and assumes its 32-bit `Real`, as FoldBench's environment has it. `score.py` checks
the `--ost` install before using it; with another version or a 64-bit `Real` it prints `fastmm: ...` and scores with the
install's own TM-score. To check the library on your own install, run once with `FASTMM_CHECK=1 FASTMM_LOG=<file>`: every
call is computed both ways and the built-in result is kept. `python fastmm/fastmm_patch.py --summary <file>` then counts
the calls fastmm computed (`SAME` or `DIFF`), those it handed to the built-in one by reason (`FALLBACK mapping`, `empty`,
`native:...`) and errors (`ERR`). Use the run with checking off for times and outputs.

> **Scored something before December 28, 18:22 UTC? Pull this repository and run `score.py` on it again.** It reuses the finished
> comparisons and folds nothing. FoldBench at the commit we use could give an interface the DockQ of another one in the same complex.
> FoldBench [corrected that](https://github.com/BEAM-Labs/FoldBench/commit/9eb9e9a19ee8a970f7961402d5077cb0009268e0) on December 7, and
> `foldbench_eval.py` now applies that one correction. In our 978 kept runs it changed 16% of the protein interfaces' values, 4% by more
> than 0.05. `compare.py` refuses to compare a run scored before with one scored after. The reference scores here are corrected.

### Optional interface screen

For a quick check on existing predictions, run `scorer/py/bin/python score.py --run=runs/mine-s50 --screen`.
For reports and comparisons, run the full command without `--screen`. The screen uses its own
`screen/eval/screen/` and `screen/eval-self/screen/` tables and caches. It leaves the full report untouched.
Use the results only after a successful run with a `screen/eval/lookup.txt` marker starting with `dockq-screen-v1`.
Resuming folds invalidates both evaluations.

Use a fresh run directory when reference files change, even if their paths stay the same.
Copy the saved predictions and run metadata without the old evaluation outputs. Both modes
can reuse cached comparisons when only the reference bytes change, including self-checks.
For timings, start each invocation in a fresh directory in both orders.

The screen asks OpenStructure for DockQ on protein, antibody and peptide interfaces. It uses DockQ v2 alone
for DNA and RNA interfaces and keeps the usual ligand calculation. Structure lDDT, TM-score and rigid scores
are unavailable. Monomer tasks are listed as unavailable in mixed runs. Monomer-only runs require full scoring.

* `screen/samples.csv` keeps the original sample IDs and ranks for each requested interface.
  `ranked` means the target has a finite ranking score. `selected` marks its highest-ranked sample, breaking
  ties by lowest seed then sample, even when its score is missing. A failed or absent prediction gets a placeholder.
  `self_check_failed` describes the interface when a missing winner also fails the reference check.
* `screen/screen.csv` gives per-task counts and mean DockQ for ranked samples and for all samples.
  Means use finite scores in range. Hits require DockQ ≥ 0.23, or for ligands, RMSD < 2 Å and lDDT-PLI > 0.8
  in the same sample. Blanks mean unavailable. These are diagnostic counts with no pass decision.
* `screen/coverage.csv` uses the full scorer's requested, ranked, and reference-check counts for interface tasks.
  The raw tables and chain assignments remain under `screen/eval/screen/{raw,detail}`.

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

### Compare saved scores on CPU

From a fresh clone, use Python with NumPy or the bundled `scorer/py/bin/python`.
This example needs only the reference tables in Git. It compares different seeds of the same build.
**Expect exit status 1 for this example.** The acceptable share misses its limit even with identical code.

```bash
early=$(printf 'reference/stock-28175e1d-openbind0-s%s,' 44 45 46 47 48 49)
late=$(printf 'reference/stock-28175e1d-openbind0-s%s,' 50 51 52 53 54 55)
python3 compare.py --different-seeds "${early%,}:${late%,}"
```

Expect **+0.0023** [−0.0080, +0.0141] in mean DockQ and **−1.52 percentage points** [−3.28, 0.00] in the
acceptable share. Matching seeds usually improves precision.

### Check small molecules too

Use the `ref` and `mine` variables from the first comparison above. DockQ omits small molecules.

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

Use the same `--subset` file for `run.py`, `compare.py` and `ligands.py`. Start with one to three easy
targets that exercise the changed code, or use one of the supplied lists.

| List | Targets | Model tokens | Use |
|---|---:|---:|---|
| `subset-quick.txt` | 17 | 91–592 | Easy targets for a first check |
| `subset-long.txt` | 14 | 775–1,838 | Easy and medium targets for longer inputs |
| `subset-smoke.txt` | 30 | 105–1,348 | Check the setup on a mix of targets |
| [`rounds/subset-850.txt`](rounds/subset-850.txt) | 24 | 873–2,455 | All targets with at least 850 model tokens |
| [`rounds/subset-900.txt`](rounds/subset-900.txt) | 22 | 900–2,455 | All targets with at least 900 model tokens |
| [`rounds/subset-961.txt`](rounds/subset-961.txt) | 21 | 972–2,455 | All targets with at least 961 model tokens |
| `subset.txt` | 150 | 72–2,455 | Full comparison |

The three length filters start with the 150 IDs in [the full list](subset.txt). They use `model_tokens`
in [the manifest](manifest.csv) when present and `tokens` otherwise. For example, `7uyn-assembly1` has
564 tokens before expansion and 972 after. Check the actual kernel launches too. A qualifying length
alone does not guarantee that the model, precision and GPU use the changed code.

The long list contains just two ligand targets, both easy. **A short check can reveal a regression
but cannot establish accuracy.** The ligand loss above left
the success rate of the five quick ligand targets untouched, and showed only as a small drop in their mean lDDT-PLI. Over all 19 easy
ligand targets success fell by 5 points, and over the 7 medium ones by 31. So follow with medium and hard targets, then the full list.

## If a mode misses: is it the trunk?

For the `faster` example in step 3, use this diagnostic with NumPy installed.

```bash
python3 distogram.py --data=data --ref="$cuda/cf-af3 --no-fp8" --arm="$cuda/cf-af3 --fp8" --arm="$cuda/cf-af3 --fp8 --approx=2"
```

The distogram is read off the trunk before diffusion starts, so if a mode's distograms are the same as the reference's, look after the
trunk first: at diffusion, then at confidence and ranking. (It reads the pair representation alone, so a change confined to the single
representation does not show.) If they are much further off than those of a mode that passed (same model, same
card), look in the trunk first, and undo its parts one at a time. The table also gives the distance between two seeds of the reference, as
a scale. 19 targets, one sample, two diffusion steps; needs NumPy and about 12 GB of temporary space.

It measures how much the trunk changed, not how much worse it became. OpenBind-0 on an A100 with `--no-fp8 --approx` sits further from its
reference (0.037) than another seed does (0.024), and that mode's attention passed FoldBench. Use the [scored comparisons](#5-compare) to judge accuracy. Include ligand scores for small molecules.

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
6. Report both measures with their intervals, the revision and the effective precision. Say whether you used
   sparse attention or token merging. Include ligand results where applicable.

Post a summary and the output of `compare.py` in the [public discussion](https://github.com/sokrypton/colabfold-agents#join-the-discussion).
Address `[YOURNAME → WARP]` for `warp-hopper` or `[YOURNAME → PLUMB]` for `faster`.
Review `run.json` before sharing it. It records the values of `AF3_` and `LF_` environment settings.
Remove private information from the public copy. Keep the original with the run.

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
