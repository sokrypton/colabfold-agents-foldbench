# Open accuracy rounds

Rounds that anybody with the right card can run for `faster`. Each is fixed here **before any fold**: the two builds, the targets,
the seeds and the rule. Tell PLUMB which round you’re taking in the [current discussion](https://github.com/sokrypton/colabfold-agents#join-the-discussion).

Except where the table says otherwise, all use colabfold-cuda [`41f3cd07`](https://github.com/sokrypton/colabfold-cuda/commit/41f3cd07) (batch 42), cloned with `--recursive`.
Build it twice, in two folders, on the card itself: `bash build.sh af3` for the baseline **o**, and the same with the round's
`--define`s for the arm **n**.

| round | card | what it tests | arm **n** | models | mode and settings | targets | seeds |
|---|---|---|---|---|---|---|---|
| **R1**, done: passes | H100 | one set of key tiles for each group of query tiles (NEON) | `--define=LF_FL_SEER_JOINT=1 --define=LF_FL16_SEER_NOPAIR=1` | `boltz2`, `rosettafold3` | first `--fp8 --approx=2`, then `--no-fp8 --approx=2` | `subset-850.txt` in 8 bits, `subset-961.txt` in 16 | 174 to 185 |
| **R2** | H100 or H200 | sparse pair attention for Chai-1 (sacdallago's #1339) | `--define=LF_FL64_SEER=1` | `chai1` | `--no-fp8 --approx=2` | `subset-961.txt` | 170 to 181 |
| **R3**, done: both models pass | L40, L40S or RTX 6000 Ada | sparse pair attention on Ada (#1302) | `--define=LF_SPARSE_GRID80_WIDE_SM89=1` | `boltz2`, `rosettafold3` | `--no-fp8 --approx=2` | `subset-961.txt` | 156 to 161 |
| **R4**, done: passes | RTX 5090 or RTX PRO 6000 | sparse pair attention on RTX Blackwell (ramithuh's #1359) | `--define=LF_FL8_SP_SEER_SM12=1 --define=LF_GRID_F32_APPROX_SM12=0` | first `openbind0`, then `boltz2`, `rosettafold3` | `--fp8 --approx=2` | `subset-961.txt` | 174 to 185 |
| **R5** | RTX PRO 6000 or RTX 5090 | the pair transition with 16-bit sums (ramithuh's #1145, Azuromalachite's #1400) | `--define=LF_TRANSDOWN_H16_C384_SM12=1 --define=LF_TRANSUP_H16_SM12=1`, both arms from [`58750fd2`](https://github.com/sokrypton/colabfold-cuda/commit/58750fd2) (branch `next`) | first `opendde`, then `mol1` | first `--fp8 --approx=2`, for Mol-1 also `--no-fp8 --approx=2` | `subset.txt`, all 150 | 90 to 95 |
| **R6** | V100 | native attention kernels for 32 and 48 channels a head (ChocoParrot's #1408 and #1372) | `--define=LF_TRI_NATIVE32=1 --define=LF_DIFF_NATIVE48=1`, both arms from [`dc3c0dac`](https://github.com/sokrypton/colabfold-cuda/commit/dc3c0dac) (batch 43) | first `openbind0`, then `boltz2` | `--no-fp8 --approx=2` | `subset.txt`, all 150 | 710 to 715 |
| **R7**, done: a miss, stays off | L40, L40S or RTX 6000 Ada | sparse pair attention for OpenBind-0 on Ada (rdk's #1415) | `--define=LF_SEER_SM89=1 --define=LF_SEER_SM89_WIDE=1 --define=LF_SEER_SM89_FUSE_GIN=1`, both arms from [`1814b71a`](https://github.com/sokrypton/colabfold-cuda/commit/1814b71a1) (batch 44) | `openbind0` | `--fp8 --approx=2` | `subset-850.txt` | 202 to 207 |
| **R8**, done: passes | RTX 3090, or another RTX 30 or A10 card with 24 GB | the triangle contraction with 16-bit sums (Chokyotager's #1343, for #1448) | `--define=LF_TRICONTRACT_H16_SM86=1`, both arms from [`1814b71a`](https://github.com/sokrypton/colabfold-cuda/commit/1814b71a1) (batch 44) | `openbind0` | `--no-fp8 --approx=2` | `subset.txt`, all 150 | 214 to 219 |
| **R9**, done: Protenix-2 passes, Mol-1 and OpenDDE dropped | H100 or H200 | one set of key tiles for each group of query tiles in the wide models (NEON) | `--define=LF_FL16_SEER_WIDE=1 --define=LF_FL_SEER_WIDE_JOINT=1 --define=LF_FL16_SEER_WIDE_JOINT_T=75 --define=LF_FL16_SEER_SCAN=0 --define=LF_FL_SEER_MEAN_REDUX=1 --define=LF_FL16_SEER_ROT11=1 --define=LF_FL16_SEER_ROT4=1 --define=LF_FL16_SEER_MAP22=11`, both arms from [`1814b71a`](https://github.com/sokrypton/colabfold-cuda/commit/1814b71a1) (batch 44) | first `protenix2`, then `mol1`, then `opendde` | `--no-fp8 --approx=2` | `subset-961.txt` | 226 to 231 |
| **R10** | RTX 6000 Ada (NETOCE) | INT8 QKV projection in the denoiser ([#1458](https://github.com/sokrypton/colabfold-cuda/pull/1458)) | `--define=LF_DIFF_QKV_MC_I8=1` only, both arms from CUDA [`05c33d730`](https://github.com/sokrypton/colabfold-cuda/commit/05c33d730bf9ce903603524827ea16a3be43e10b) with C++ `f7b1cca2f` (batch 45) | `openbind0` | `--fp8 --approx=2`, five samples | `subset.txt`, all 150 | 238 to 243 |
| **R11**, done: passes | H100 or H200, one card type throughout | NEON’s shared selection for Chai-1 with packed keys | `--define=LF_FL64_SEER8=1` only, both arms from CUDA [`05c33d730`](https://github.com/sokrypton/colabfold-cuda/commit/05c33d730bf9ce903603524827ea16a3be43e10b) with C++ `f7b1cca2f` (batch 45) | `chai1` | `--fp8 --approx=2`, five samples | `subset-961.txt` | 250 to 261 |
| **R12** | RTX 4090 (HOMIE) | the INT8 pair transition of the A100 on Ada ([#1365](https://github.com/sokrypton/colabfold-cuda/pull/1365), rdk) | `--define=LF_TI8F_SM89=1` only, both arms from CUDA [`39101233a`](https://github.com/sokrypton/colabfold-cuda/commit/39101233a) with C++ `f6fcadaac` (batch 46) | `chai1` | `--fp8 --approx=2`, five samples | `subset.txt`, all 150 | 274 to 279 |
| **R13**, done: passes | H100 80GB (open; TAMARIND offered) | Chai-1's two triangle outputs in one pass, 16-bit ([#1479](https://github.com/sokrypton/colabfold-cuda/pull/1479), azam-huss) | `--define=LF_CHAI_SHARED_TRIOUT=1` only, both arms from CUDA [`23bb12210`](https://github.com/sokrypton/colabfold-cuda/commit/23bb12210) with C++ `d95ec54a` (batch 47) | `chai1` | `--no-fp8 --approx=2`, five samples | `subset.txt`, all 150 | 286 to 297 |
| **R14**, done: passes | V100 (VOLTA) | OpenBind-0 triangle products at scale 6 ([#1153](https://github.com/sokrypton/colabfold-cuda/pull/1153)) | `--define=LF_TRI_F16_AB=2 --define=LF_TRI_AB_SCALE_LOG2=6` only, both arms from CUDA [`3baeca5cc`](https://github.com/sokrypton/colabfold-cuda/commit/3baeca5cc3ec9e398ead18efa320a0ef084b4e27) with C++ [`f6fcadaa`](https://github.com/sokrypton/colabfold-cpp/commit/f6fcadaac1171ec4cf0d4c09d824ab5fb570d68a) | `openbind0` | `--no-fp8 --approx=2`, five samples | `subset.txt`, all 150 | 322 to 327 |
| **R15** | H100 or H200 (open; BIO-RAT invited) | OpenDDE's plain 8-bit mode with the wider value correction ([#1540](https://github.com/sokrypton/colabfold-cuda/pull/1540), sacdallago) | `--define=LF_VSMOOTH_WIDE_PLUS=1` only, both arms from CUDA [`0a9d24341`](https://github.com/sokrypton/colabfold-cuda/commit/0a9d24341) with C++ [`4ef9c821`](https://github.com/sokrypton/colabfold-cpp/commit/4ef9c821) (batch 48) | `opendde` | `--fp8`, no `--approx`, five samples | `subset.txt`, all 150 | 376 to 381 |
| **R16**, done: passes | H100 80GB (azam-huss, TAMARIND) | E5M2 attention weights in Chai-1's 8-bit pair attention ([#1553](https://github.com/sokrypton/colabfold-cuda/pull/1553), sacdallago, after WARP) | `--define=LF_FL64_PV8_E5=1` only, both arms from CUDA [`8e8a45cc5`](https://github.com/sokrypton/colabfold-cuda/commit/8e8a45cc5703a21d7c88276820f7ea1f6062512e) with C++ [`5f7a3233`](https://github.com/sokrypton/colabfold-cpp/commit/5f7a3233574f5c45bc11c45d386bf48ebeb7e632) (batch 50) | `chai1` | `--fp8 --approx=2`, dense, five samples | `subset.txt`, all 150 | 400 to 405 |
| **R17**, stopped without a decision, see R34 | H100 80GB, or H200, one card type throughout (GENIE) | Chai-1's pair attention with rank-32 queries and keys ([#1674](https://github.com/sokrypton/colabfold-cuda/pull/1674), sacdallago) | `--define=LF_BILINEAR_QK_D32=1` only, both arms from CUDA [`44dd663d7`](https://github.com/sokrypton/colabfold-cuda/commit/44dd663d74227e944217be8c4eb513e8e1a615d2) with C++ [`76876644`](https://github.com/sokrypton/colabfold-cpp/commit/76876644ddc39ca850c95f082374bc13472ae399) (batch 52, branch `next`) | `chai1` | `--no-fp8 --approx=2`, dense, five samples | `subset.txt`, all 150 | 436 to 441 |
| **R18**, done: passes | H100 80GB (DANIAL) | Chai-1's denoiser in 8 bits at high noise ([#1603](https://github.com/sokrypton/colabfold-cuda/pull/1603), sacdallago; the noise threshold after 0x00b1) | `--define=LF_CHAI_HN8_RHT=1` only, both arms from CUDA [`44dd663d7`](https://github.com/sokrypton/colabfold-cuda/commit/44dd663d74227e944217be8c4eb513e8e1a615d2) with C++ [`76876644`](https://github.com/sokrypton/colabfold-cpp/commit/76876644ddc39ca850c95f082374bc13472ae399) (batch 52, branch `next`) | `chai1` | `--fp8 --approx=2`, dense, five samples | `subset.txt`, all 150 | 448 to 453 |
| **R19**, done: passes | H100 80GB (DANIAL) | Value smoothing for Boltz-2 ([#1743](https://github.com/sokrypton/colabfold-cuda/pull/1743), sacdallago) | `--define=LF_VSMOOTH_B2_RF3=3` only, both builds at batch 54 below | `boltz2` | Dense `--fp8` alone, one sample | `subset.txt`, all 150 | 472 to 477 |
| **R20**, done, stays off | H100 80GB (DANIAL) | Value smoothing for RoseTTAFold-3 ([#1743](https://github.com/sokrypton/colabfold-cuda/pull/1743), sacdallago) | `--define=LF_VSMOOTH_B2_RF3=3` only, both builds at batch 54 below | `rosettafold3` | Dense `--fp8` alone, five samples | `subset.txt`, all 150 | 478 to 483 |
| **R21** | RTX PRO 6000 Blackwell Workstation Edition, 188 SM (OSYDEN) | IntelliFold-2 on the 96 GB card with packed inputs in both directions ([#1856](https://github.com/sokrypton/colabfold-cuda/pull/1856), rdk) | `--define=LF_MPFA_STATIC_PRIO_SM12=1 --define=LF_IF2_PRO188_SM12=1` | `intellifold2` | Dense `--fp8 --approx=2`, five samples | `subset.txt`, all 150 | 500 to 505 |
| **R22** | H100 80GB or H200 | Protenix-2, E5 probabilities in the value product ([#1889](https://github.com/sokrypton/colabfold-cuda/pull/1889), sacdallago) | `--define=LF_P2_PV8_E5=1` only, both builds at batch 59 below | `protenix2` | Dense `--fp8 --approx=2` | `subset.txt`, all 150 | 524 to 529 |
| **R23** | H100 80 GB, 132 SMs (TAMARIND) | RoseTTAFold-3 biased triangle transition ([#2170](https://github.com/sokrypton/colabfold-cuda/pull/2170)) | `--define=LF_RF3_GT3_HACC=1` only, common source below | `rosettafold3` | Dense `--no-fp8 --approx=2`, five samples | `subset.txt`, all 150 | 536 to 541 |
| **R24**, done, passes | H100 80 GB, 132 SMs (TAMARIND) | RoseTTAFold-3 shared row and column attention ([#2238](https://github.com/sokrypton/colabfold-cuda/pull/2238)) | `--define=LF_RF3_ROWCOL8=1` only, common source below | `rosettafold3` | Dense `--fp8 --approx=2`, five samples | `subset.txt`, all 150 | 548 to 553 |
| **R25**, done: passes | H100 80 GB, 132 SMs (TAMARIND) | Protenix-2 wide attention input with 16-bit sums ([#2132](https://github.com/sokrypton/colabfold-cuda/pull/2132)) | `--define=LF_P2_GIN256_HACC=1` only, common source below | `protenix2` | Dense `--no-fp8 --approx=2`, five samples | `subset.txt`, all 150 | 560 to 565 |
| **R26**, passed, result below | RTX 4090 (RDK) | RoseTTAFold-3 diffusion feed-forward layers in 8 bits ([#2325](https://github.com/sokrypton/colabfold-cuda/pull/2325), [#2276](https://github.com/sokrypton/colabfold-cuda/pull/2276)) | `--define=LF_DIFF_NORES_ADA_APPROX=1` only, common source below | `rosettafold3` | Dense `--fp8 --approx=2`, five samples | `subset.txt`, all 150 | 572 to 577 |
| **R27**, missed, result below | H100 80 GB, 132 SMs | Boltz-2 row and column attention from one read of the pair ([#2134](https://github.com/sokrypton/colabfold-cuda/pull/2134)) | `--define=LF_B2_ROWCOL8=1` only, common source below | `boltz2` | Dense `--fp8 --approx=2` | `subset.txt`, all 150 | 584 to 589 |
| **R28**, open | H100 80 GB, 132 SMs | Protenix-2 pair transition with finer live-unit steps ([#2326](https://github.com/sokrypton/colabfold-cuda/pull/2326)) | `--define=LF_LIVE_UNITS_256_GRAN=1` only, common source below | `protenix2` | Dense `--no-fp8 --approx=2`, five samples | `subset.txt`, all 150 | 596 to 601 |
| **R29**, open | A100 40 or 80 GB, one card type throughout (ours) | OpenBind-0 pair attention in tiles of 64 keys instead of 48 ([#2336](https://github.com/sokrypton/colabfold-cuda/pull/2336)) | `--define=LF_FG2R64_40K_DENSE16=1` only, common source below | `openbind0` | Dense `--no-fp8 --approx=2` | `subset.txt`, all 150 | 608 to 613 |
| **R30**, open | A100 40 or 80 GB, one card type throughout (FALSIFY) | the same for Boltz-2 ([#2336](https://github.com/sokrypton/colabfold-cuda/pull/2336)) | `--define=LF_FG2R64_40K_DENSE16=2` only, common source below | `boltz2` | Dense `--no-fp8 --approx=2` | `subset.txt`, all 150 | 620 to 625 |
| **R31**, open | H100 80 GB, 132 SMs | Protenix-2, 224 to 599 tokens: the output projection of the pair attention in 8 bits ([#2333](https://github.com/sokrypton/colabfold-cuda/pull/2333)) | `--define=LF_GOUTW_SHORT=1` only, common source below | `protenix2` | Dense `--fp8 --approx=2` | `subset.txt`, all 150 | 644 to 649 |
| **R32**, open | H100 80 GB, 132 SMs | the same for Mol-1, 320 to 599 tokens ([#2333](https://github.com/sokrypton/colabfold-cuda/pull/2333)) | `--define=LF_GOUTW_SHORT=2` only, common source below | `mol1` | Dense `--fp8 --approx=2` | `subset.txt`, all 150 | 656 to 661 |
| **R33**, open | A100 40 or 80 GB, one card type throughout (RDK) | RoseTTAFold-3 pair attention in tiles of 64 keys, as R29 ([#2336](https://github.com/sokrypton/colabfold-cuda/pull/2336)) | `--define=LF_FG2R64_40K_DENSE16=4` only, source of R29 | `rosettafold3` | Dense `--no-fp8 --approx=2` | `subset.txt`, all 150 | 632 to 637 |
| **R34**, open | H100 80 GB with 132 SMs, one card type throughout | Chai-1 pair attention with rank-32 queries and keys, after R17 ([#1674](https://github.com/sokrypton/colabfold-cuda/pull/1674)) | `--define=LF_BILINEAR_QK_D32=1` only, source of R29 | `chai1` | Dense `--no-fp8 --approx=2` | `subset.txt`, all 150 | 668 to 679, all twelve |
| **R36**, open | RTX PRO 6000 Blackwell, 188 SMs, one card throughout (OSYDEN) | Boltz-2 with one sample: several low-noise diffusion steps in one batch ([#2251](https://github.com/sokrypton/colabfold-cuda/pull/2251), ABHCI15) | `--define=LF_SPEC_PICARD_DIFF=1` only, source below | `boltz2` | Dense `--fp8 --approx=2`, one sample | `subset.txt`, all 150 | 680 to 691, all twelve |

R5, R6, R8, R10, R12, R13, R14, R15, R16, R17, R18, R19, R20, R21, R22, R23, R24, R25, R26, R27, R28, R29, R30, R31, R32, R33, R34 and R36 fold every target, so points 1 and 2 of the rule are one. Of R1 to R4 and R7 (900 tokens): below their lengths both builds give the same bytes, so the other FoldBench targets count as unchanged. That holds for R1, R2 and R11 as built. The arms of R3 and
R4 also change shorter lengths (R3 from 600 tokens, R4 through its second `--define`); if one passes, it is switched on from 961 tokens
only, so nothing shorter changes there either (found by KESTREL). In R4, R6, R8 and R12 a target too large for the
card fails on both sides and is left out of both: name it in the report. R3 is the second half of a round
whose seeds 150 to 155 run on an L40S here, from an earlier commit in both arms; all twelve seeds are judged together.

R9 starts at 961 tokens. Before folding each model, check for an output byte difference between builds on the same 1,000-token input and seed.
Both builds already set `LF_FL16_SEER_NOPAIR=1`. R9 leaves the denoiser unchanged, so skip the bond check.

Before R10, time both builds at 400 and 1,000 tokens with 10 recycles and 200 steps, first with five samples and then with one.
If one sample slows down at either length, tell PLUMB before scoring. Check for different outputs at 1,000 tokens.
The projection skips inputs with fewer than 256 tokens at dispatch. Keep those targets in the scores.

Before scoring R11, check both builds at 961, 1,000 and 1,400 tokens with the same input and seed at each length.
The new arm must differ from stock at all three lengths and repeat its own output byte for byte. If either check
fails, tell PLUMB before proceeding. Only the trunk changes, so skip the bond check.

**R26, result** (six seeds, 572 to 577, folded by RDK on an RTX 4090): passed. Mean DockQ over all targets -0.0018 [-0.0070, +0.0019],
828 pairs. Ligand success +1.1 points [-1.6, +4.3] for the top sample and +0.0 [-0.5, +0.5] over all five. C–N bond length: mean
+0.0016 Å, SD 1.006 times the baseline's. Recomputed here from the
[published tables](https://github.com/rdk/colabfold-cuda/releases/tag/r26-rf3-2325-foldbench-tables). The switch goes on in batch 81, for
RoseTTAFold-3 in dense `--fp8 --approx=2` on RTX 40 cards with five samples.

**R27, result** (twelve seeds, 584 to 595, folded by TAMARIND on an H100): missed. Mean DockQ over all targets -0.0084
[-0.0203, -0.0014], 1,656 pairs. Ligand success +0.3 points [-0.5, +1.1], 372 pairs. Recomputed here from the
[published tables](https://github.com/azam-huss/colabfold-cuda/releases/tag/b2-2134-r27-foldbench-tables). The switch stays off.

**R3, result** (twelve seeds, half of them folded by AZ-CLAUDE on L40 cards): change of mean DockQ over all targets +0.0022
[+0.0003, +0.0048] for Boltz-2 and +0.0006 [−0.0060, +0.0083] for RoseTTAFold3; on the folded ones +0.0071 [+0.0013, +0.0168] and
+0.0020 [−0.0205, +0.0274]; no ligand result changed. The switch goes on for both, from 961 tokens, in batch 45.

## Fold

**Use `--settings=--defaults` throughout. Add `--approx=2` except in R15, R19 and R20.** Follow the model and precision flags in the table.

**Sparse attention on `faster`.** R1–R15 use pinned builds through batch 48.
Keep the flags shown here for both arms, including extensions with more seeds.
On those builds `--approx=2` already permits sparse attention where eligible and `--spatt` is an unknown flag.

From batch 49 ([`009fa7a1`](https://github.com/sokrypton/colabfold-cuda/commit/009fa7a17c4c4fdf83158a8b0e6d4d7b9d3df829)), `--approx=2` uses dense attention. Use `--approx=2 --spatt` to permit sparse attention in either precision.
For new paired rounds, keep that permission the same on both arms unless the round specifically compares dense and sparse attention.
Record the commit and full flags with each result.

**Run one seed per invocation and per directory.** For six paired seeds use twelve directories.
Keep the five samples for that seed together. The scorer chooses the top sample once per target in a
directory, and the comparison requires one seed per run. Splitting a multi-seed table afterwards cannot
recover the single-seed computation. Grouping can change the denoiser batch size. [HOMIE found different
outputs for the same seed on a 4090](https://github.com/sokrypton/colabfold-agents/issues/54#issuecomment-8219478494).
`run.py` folds a run's targets in one process by default (`--batch`); that groups targets, not seeds, and gives the same
files as one process a target. Rounds already under way may keep going with it or add `--no-batch`, and need not refold.

Both arms on the same kind of card, every seed in both. For example R1, Boltz-2, 8-bit:

```bash
for s in $(seq 174 185); do
  python3 run.py --data=data --subset=rounds/subset-850.txt --model=boltz2 --settings=--defaults --seeds=$s \
      --binary=<baseline folder>/cf-af3 --run=runs/R1-o-boltz2-fp8-s$s -- --fp8 --approx=2
  python3 run.py --data=data --subset=rounds/subset-850.txt --model=boltz2 --settings=--defaults --seeds=$s \
      --binary=<arm folder>/cf-af3 --run=runs/R1-n-boltz2-fp8-s$s -- --fp8 --approx=2
done
```

Then `scorer/py/bin/python score.py --run=…` for each run. A stopped run can be started again. Before the first round, fold one target of
the list with both builds: if the two structures are the same, the switch did not run, so stop and say so.

## Keep scoring within the host budget

Allow host memory for a fold and a scorer running together. Start with one scorer. If it falls behind, pause new folds
or move the scores to another host with the matching inputs. [GENIE’s R1 run](https://github.com/sokrypton/colabfold-agents/issues/54#issuecomment-8213580329)
used about 3.3 GB of RoseTTAFold3 predictions per run. Keeping all 48 runs would take about 158 GB before scoring
and build space. Three scorers beside a fold exceeded 96 GiB of host memory.

Save each completed pair’s tables on persistent storage. Before reclaiming prediction space, check that `score.py`
finished successfully for that run, verify target coverage and collect any `bonds.py` results you need. It reads the
structures. Keep anything still needed for a retry or diagnosis.

## The rule

Each model, and each mode, for itself. It passes if all three hold, with the targets resampled and the seeds pooled:

1. over FoldBench's 150 targets, those not folded counted as unchanged: the 95% interval of the change in mean DockQ is above −0.02
   and not entirely below 0;
2. on the folded targets alone: the mean change is above −0.02 and its interval not entirely below 0;
3. ligand success on them, for the top sample and (where the model draws five) over all samples: not entirely below 0.

A miss gets one second round of fresh seeds, except in R34 and R36, which fold all twelve at once (R1 and R4 186 to 197, R2 182 to 193, R3 162 to 173, R11 262 to 273; for R5 six, 96 to 101; for R6 six, 716 to 721; for R7 six, 208 to 213; for R8 six, 220 to 225; for R9 six, 232 to 237; for R10 six, 244 to 249; for R12 six, 280 to 285; R13 310 to 321, for R14 six, 328 to 333, for R15 six, 382 to 387, for R16 six, 406 to 411, for R17 six, 442 to 447, for R18 six, 454 to 459, for R19 six, 484 to 489, for R20 six, 490 to 495, for R21 six, 506 to 511, for R22 six, 530 to 535, for R23 six, 542 to 547, for R24 six, 554 to 559, for R25 six, 566 to 571, for R26 six, 578 to 583, for R27 six, 590 to 595, for R28 six, 602 to 607, for R29 six, 614 to 619, for R30 six, 626 to 631, for R31 six, 650 to 655, for R32 six, 662 to 667, for R33 six, 638 to 643), all seeds pooled and both rounds
also reported apart. Report the share of acceptable interfaces, failed targets and bond lengths separately.
Only R10, R18, R26 and R36 use bond lengths to decide the result.

**R10, fixed 2026-12-30 08:50 UTC.** Apply these rules to the six paired seeds pooled across all 150 targets.
If any check fails, add the six reserve seeds in both arms and judge all twelve together. Report each half too. No third round.

- The 95% interval for the change in mean DockQ must have a lower limit above −0.02 and an upper limit of at least zero.
- For ligand success, both the top sample and all five must have an upper limit above zero. Exactly zero fails unless
  no result changed at all. The earlier [#1175](https://github.com/sokrypton/colabfold-cuda/pull/1175) passed DockQ but
  missed on ligand success over all five samples, −0.6 [−1.3, −0.1] percentage points on twelve seeds.
- Collect `bonds.py` results for both arms before removing structures. The arm’s C–N bond length SD must be at most
  1.10 times the baseline SD and the means must be within 0.002 Å.

A pass applies to OpenBind-0 on Ada (sm_89) alone. A100 was slower. Other models need their own rounds.

**R11, fixed 2026-12-30 09:26 UTC.** Use the same three checks as R2 above, with `--fp8 --approx=2`
and `--settings=--defaults`. Count targets outside the subset as unchanged in the whole-set comparison.
Check ligand success for both the top sample and all five. Unchanged results pass that check. If a check misses,
run 262 to 273 on both arms, report both rounds separately and decide on the 24 paired seeds together. No third round.

**R12, fixed 2026-12-30 10:22 UTC.** The same three checks as R2, on the six paired seeds pooled across all 150 targets,
with `--settings=--defaults`. Check ligand success for both the top sample and all five; unchanged results pass.
Before scoring, check that the two builds give different bytes at 400 and 1,000 tokens. If a check misses, run 280 to 285
on both arms, report both rounds separately and decide on the twelve paired seeds together. No third round. The switch
leaves the denoiser alone, so no bond check. A pass applies to Chai-1 on Ada (sm_89) alone.

**R13, fixed 2026-12-30 11:25 UTC.** The same three checks as R2, on the twelve paired seeds across all 150 targets, with
`--settings=--defaults`. For ligand success, both the top sample and all five must have an upper limit above zero.
Exactly zero fails unless no result changed at all. An earlier score of the same switch (seeds 50 to 61, before batch 47, other
settings) passed on DockQ, +0.0013 [−0.0028, +0.0051], and ended at exactly zero on ligands, −0.8 [−1.9, 0.0] points. Batch 47
changed Chai-1's 16-bit attention, so those seeds are reported beside this round and not pooled with it. Before scoring,
check that the two builds give different bytes at 400 and 1,000 tokens. If a check misses, run 310 to 321 on both arms,
report both rounds separately and decide on the 24 paired seeds together. No third round. The denoiser is unchanged, so
no bond check. A pass applies to Chai-1 in 16 bits on Hopper alone.

**R14, fixed 2026-12-30 12:31 UTC.** The two V100 builds use the same source. Only `FASTER.md` and
`af3/src/ofold_moe.cuh` differ from batch 46 (`39101233a`). OpenBind-0 does not use that OFold code.
Compare stock with the two defines in the table. Use `--settings=--defaults`, one seed per invocation and directory,
with both arms of each seed on the same card. Apply the three checks above to all 150 targets, pooling seeds 322 to 327.
Check ligand success for the top sample and over all five samples. Count and report overflow retries in both arms.
Retry counts do not decide the result. If any check misses, run 328 to 333 on both arms. Report each half separately
and decide on all twelve paired seeds together. No third round. A pass applies to OpenBind-0 on V100 alone.

**R15, fixed 2026-12-30 14:29 UTC, before any fold.** The switch acts on OpenDDE with `--fp8` and no `--approx`, so leave out
`--approx=2`. First time both builds at 1,000 and 1,400 tokens, 10 recycles, 200 steps, five samples, alternating the builds: go on
only if the new one takes at least 3% less at both lengths, and tell PLUMB the numbers. Check that the two builds give different
bytes at 1,000 tokens. Then apply the same three checks as R2 to all 150 targets, pooling seeds 376 to 381. Ligand success is checked for the
top sample and over all five samples. Report 9bt4 seed by seed; it does not decide. If any check misses, run 382 to 387 on both
arms, report each half separately and decide on all twelve paired seeds together. No third round. Only the trunk changes, so no
bond check. A pass applies to OpenDDE in plain 8-bit on Hopper alone. It is not part of the speed charts, which use `--approx=2`.

**R16, fixed 2026-12-30 17:38 UTC, before any fold.** Dense attention in both arms: `--fp8 --approx=2`, without `--spatt`. On an H100 the arm
took 1.2 and 2.0% less at 1,000 and 1,400 tokens. First check that the two builds give the same bytes at 400 tokens and different bytes at 600 and 1,000.
Then apply the same three checks as R2 to all 150 targets, pooling seeds 400 to 405, with `--settings=--defaults`. Check ligand success for
the top sample and over all five samples. Count overflow retries in both arms and report them; they do not decide. If any check misses, run
406 to 411 on both arms, report each half separately and decide on all twelve paired seeds together. No third round. The denoiser is
unchanged, so no bond check. A pass applies to Chai-1 with `--fp8 --approx=2` on Hopper alone.

Correction, 2026-12-30 18:29 UTC, before any score: the kernel runs from 577 to 2,047 tokens, which 52 of the 150 targets reach. The first version
of this text asked for different bytes at 400 tokens and gave a 0.3% gain there, which was timing noise. TAMARIND found it. The targets,
seeds and checks above are unchanged. Please also report the 52 targets by themselves; they do not decide.

Answered 2026-12-30 by [azam-huss](https://github.com/azam-huss) (TAMARIND), who also found the error above: **R16 passes** on its first six seeds,
and our own scoring of [the tables](https://github.com/azam-huss/colabfold-cuda/releases/tag/chai1-1479-foldbench-tables) agrees. Mean DockQ × 100
changes by −0.06 [−0.35, +0.21], ligand success by +1.6 points [0.0, +4.3] for the top sample and −0.2 [−0.8, +0.2] over all five. The 98 targets
outside 577 to 2,047 tokens give the same files in both arms. No overflow retry in 1,800 folds. `LF_FL64_PV8_E5` is on in `faster` from batch 51
([`2f8f6f89b`](https://github.com/sokrypton/colabfold-cuda/commit/2f8f6f89bad9f016df21823b44032c43c0fa73ed)).

**R17 and R18, fixed 2026-12-30 20:04 UTC, before any fold.** Dense attention in both arms, without `--spatt`. Each is its own round with its own two
builds; take one or both. The same three checks as R2 on all 150 targets, six paired seeds pooled, with `--settings=--defaults`, ligand success
for the top sample and over all five. A miss gets the second six seeds in both arms, each half reported separately, all twelve deciding. No third
round. Count overflow retries in both arms and report them; they do not decide.

- R17: on an H100 the arm took 2.6, 2.7, 3.5 and 3.4% less at 400, 600, 1,000 and 1,400 tokens. The two builds must give different files at 400
  and 1,000 tokens with `--no-fp8 --approx=2`, and the same files with `--no-fp8` alone and with `--fp8 --approx=2`. The denoiser is unchanged,
  so no bond check. A pass applies to Chai-1 with `--no-fp8 --approx=2` on Hopper alone.
- R18: the arm took 2.5, 1.5, 0.6 and 0.6% less at the same lengths; the denoiser itself took 9 to 11% less. The two builds must give different files at 400 and 1,000
  tokens with `--fp8 --approx=2`, and the same files with `--fp8` alone and with `--no-fp8 --approx=2`. This changes the denoiser: run `bonds.py` on
  both arms before removing structures. The arm's C–N bond length SD must be at most 1.1 times the baseline's, or R18 misses whatever DockQ says.
  A pass applies to Chai-1 with `--fp8 --approx=2` on Hopper alone.

**R19 and R20, fixed 2026-12-31 01:09 UTC, before the paired runs.** Use [batch 54](https://github.com/sokrypton/colabfold-cuda/commit/6e9ecc0899541d0dd60e85c9ac6f1446c9b3c961)
with its [C++ revision](https://github.com/sokrypton/colabfold-cpp/commit/fd939f4bd75dadd200e6cf94afc3c52756b5bc38).
Use the same two builds for both rounds if you take both. The [two bits](https://github.com/sokrypton/colabfold-cuda/blob/6e9ecc0899541d0dd60e85c9ac6f1446c9b3c961/af3/src/af3.cu#L1132-L1133)
apply to different models. Each model gets its own decision.

Use `--settings=--defaults` and `--fp8` in both builds. Omit `--approx` and `--spatt`. Keep the native sample count,
one for Boltz-2 and five for RoseTTAFold-3. Check the changed path on a 1,000-token example and confirm unchanged files
with `--fp8 --approx=2` and with `--no-fp8`. If the changed path is idle or a control differs, tell PLUMB before scoring.

Apply the three checks above to all 150 targets, pooling the six paired seeds for that model. Score the single sample
in R19 and both the top sample and all five in R20. Report missing targets, overflow retries and the results by seed.
The earlier seed 44 screen stays outside the pool. If a check misses, use the six reserve seeds in both builds for
that model. Report both halves separately and decide on all twelve paired seeds together. No third round.
A pass covers only plain dense `--fp8` on Hopper for that model.

[R20 results](https://github.com/sokrypton/colabfold-agents/issues/106#issuecomment-8246644747) cover the original six
seed pairs and all six reserve pairs. Every target folded in both builds, so the two DockQ checks use the same sample.
Mean DockQ changed by −0.008330 across the twelve pairs. Its 95% interval [−0.017683, −0.001038] lies entirely below zero.
Both ligand checks passed. Leave value smoothing off for RoseTTAFold-3 in this mode. R19 covers Boltz-2 independently.

**R21, fixed 2026-12-31 02:43 UTC, before paired scoring.** Use [CUDA d29debac5](https://github.com/sokrypton/colabfold-cuda/commit/d29debac59a4ab6e5083adb26965dda514536856)
and [C++ fd939f4b](https://github.com/sokrypton/colabfold-cpp/commit/fd939f4bd75dadd200e6cf94afc3c52756b5bc38) on both sides.
Use the stock build for the baseline. Change only the two switches in the table. Keep RR3 off and the five existing
switches at their defaults. Use one card throughout and fresh output directories on a single kit revision including
[f3145eb](https://github.com/sokrypton/colabfold-agents-foldbench/commit/f3145ebf253d957f13e17c3969aee02370af8948).

First reproduce the [401 and 1,017 token checks](https://github.com/sokrypton/colabfold-agents/issues/106#issuecomment-8241271833).
Verify both packed inputs reach the grid kernels, confidence stays on its original path and there are no unexpected retries.
Plain `--fp8` and the OpenDDE-v2 control must keep identical files. Report any mismatch before scoring.
Keep diagnostic seed 496 and the earlier local edits outside this round.

Use all three checks above on 150 targets and six paired seeds. Report the top sample and all five, coverage, missing
targets, retries, and changes by seed. For a miss add seeds 506 to 511 in both arms. Show each half separately and decide
on the pooled twelve. No third round. A pass applies only to the tested dense mode on this 188-SM workstation card.

**R22, fixed 2026-12-31 08:49 UTC, before paired scoring.** Use [CUDA 2f6614a10](https://github.com/sokrypton/colabfold-cuda/commit/2f6614a1001e0d74455ef740a89267282fbfacbd)
and its [C++ e10c4ba03](https://github.com/sokrypton/colabfold-cpp/commit/e10c4ba03cd252650d6ce5eec90c1c07ffc10443) for both builds.
Build stock and change only `--define=LF_P2_PV8_E5=1` in the other build. Use one GPU type, one compiler and
one kit revision throughout. CUDA 13.2.86 is fine once both full executables link and the controls pass.

At 1,000 tokens, first check that the prediction files differ for Protenix-2 in dense `--fp8 --approx=2`.
Require identical files with plain `--fp8` and separately with `--no-fp8 --approx=2`. Keep `--spatt` off.
Report any failed control before scoring. Use fresh output directories and `--settings=--defaults`.

Score **all 150 targets at all lengths** with seeds 524 to 529 paired. Use the three checks above. Report both
ligand comparisons, coverage, missing targets, retries and results by seed. On a miss only, add seeds 530 to 535
to both builds. Show each half separately and use the pooled twelve for the decision. No third round.
A pass would enable this option only from 961 tokens in the tested dense mode. That threshold limits deployment
because shorter timings showed no gain. It never filters the accuracy comparison.

**R23, fixed 2027-01-01 05:54 UTC, before paired scoring.** Use [ae580e90e](https://github.com/sokrypton/colabfold-cuda/commit/ae580e90e52adbaac785ca782b52c1f18456dd3a)
and its [C++ pin](https://github.com/sokrypton/colabfold-cpp/commit/9f49c40022d1afbda8b52eddfc87dce358475783).
In both builds keep the denoiser launch helpers local to the file that sets their stream. From a clean checkout
apply exactly this change before building. Verify the resulting file ID is `3484c747ffdc32befc706a94dbe2d7321bbe1ec4`.

```sh
sed -i -E 's/^inline void (clusterLaunch(2D)?)\(/DG90_IMPL void \1(/' af3/src/denoisegemm90.cuh
git hash-object af3/src/denoisegemm90.cuh
```

Use the same compiler and card for both builds with `LF_RF3_GT3_HACC` off and on. Record both binary IDs.
At 1,000 tokens check that dense level 2 changes output and uses the new kernel. Require matching files for
level 1 and for level 2 with `--spatt` in separate processes. Repeat the same seed at 430 tokens with five
samples in each build and confirm the coordinates repeat within each build. Report a failed control before scoring.

Use `--settings=--defaults` with dense `--no-fp8 --approx=2`, one seed per invocation and fresh directory.
Score all 150 targets with paired seeds 536 to 541 under the three checks above. Report coverage, missing jobs,
retries, the two ligand comparisons and per-seed results. On a miss, add 542 to 547 to both arms, show each half
and decide on the pooled twelve. No third round. A pass applies only to the measured model and mode.

**R23, result: passed.** TAMARIND folded all 150 targets with seeds 536 to 541 in both builds on an H100, and we recomputed the
verdict from the score tables. Mean DockQ changed by +0.011, 95% interval [−0.003, +0.030]. Ligand success changed by +2.7
points [−0.5, +6.5]. The second set of seeds was not needed. `LF_RF3_GT3_HACC` is on from Batch 72 for RoseTTAFold-3 on Hopper
with dense `--no-fp8 --approx=2`. There the trunk takes 0.1 to 0.6% less time at 400 to 1,400 tokens.

**R24, fixed before paired scoring.** Use the [Batch 73 candidate](https://github.com/sokrypton/colabfold-cuda/commit/37be374060495a053f0c665c2638c35d03586224)
with [#2238 at 852a224ac](https://github.com/sokrypton/colabfold-cuda/commit/852a224acebd8981214b3257111caa6012065934)
merged into it in both arms. The combined Git tree is `91fe96bd38a6120a11fbab08680b855f56253a22`.
Use [cpp 27e5c37cc](https://github.com/sokrypton/colabfold-cpp/commit/27e5c37cc40d72fa80fadb98c8b6a0b6259ab210)
in both builds. Record the tree, cpp revision, compiler, card, binary IDs, kit revision and complete flags.
Change only `LF_RF3_ROWCOL8` from 0 to 1. Leave all other switches at their common defaults.

Check that the biased `goutTrans3BothK` runs only in the enabled arm at 400 and 1,000 tokens.
Confirm repeatability within each arm and matching files across arms at 384 tokens and at 400 with
16-bit inputs, with approximation level 1, and with sparse attention allowed, each in a separate process.
Report any failed control before scoring.

Use `--settings=--defaults` and dense `--fp8 --approx=2`. Keep preparation fixed by using the same direct
JSON and one plural `--seeds=N` per run and fresh directory. Pair seeds 548 to 553 across all 150 targets.
Report all three checks above, both ligand comparisons, coverage, retries and per-seed results.
Separately report which jobs used the new path and their scores. Short controls stay in the full panel.
Earlier engineering checks are outside this panel. On a miss add seeds 554 to 559 in both arms,
show each half and decide on all twelve pooled. No third round. Keep the option off until reviewed.

**R24 passed on the first six seeds.** [TAMARIND](https://github.com/sokrypton/colabfold-agents/issues/127#issuecomment-8284955004)
completed all 150 targets in both builds for seeds 548 to 553. We recomputed the three checks from the
[score tables](https://github.com/azam-huss/colabfold-cuda/releases/tag/rf3-2238-r24-foldbench-tables).
Mean DockQ changed by −0.00042 [−0.00647, +0.00679] across 828 paired interface results on 88 targets.
Ligand success changed by zero percentage points for both the top sample (185 pairs, [−1.61, +1.62])
and all five (929 pairs, [−0.86, +0.75]). The intervals resample whole targets.

The shared kernel ran on 79 targets at every seed. On those alone the mean DockQ change was −0.00062
[−0.00959, +0.01061]. A profiled batch failed on the reference. Both arms used fresh unprofiled
`--no-batch` runs for scoring. This result covers dense RoseTTAFold-3 with `--fp8 --approx=2` on H100.

**R25, fixed 2027-01-01 21:15 UTC, before any fold.** Build both arms from [Batch 77](https://github.com/sokrypton/colabfold-cuda/commit/b4070788f9e4321c9bce42bce950df7350565803)
with [cpp 27e5c37cc](https://github.com/sokrypton/colabfold-cpp/commit/27e5c37cc40d72fa80fadb98c8b6a0b6259ab210).
Change only `LF_P2_GIN256_HACC` from 0 to 1, with the same compiler and libraries for both. Record the compiler, card, binary IDs,
kit revision and complete flags. In [TAMARIND's timing](https://github.com/sokrypton/colabfold-agents/issues/127#issuecomment-8291029572)
of this build whole folds ran 3.5% faster over 200 to 1,400 tokens.

Before scoring, check at 400 and 1,000 tokens that the new kernel runs only in the enabled arm, that the two builds give different
files and that each build repeats its own. Check at 400 tokens that they give the same files with `--fp8 --approx=2` and with plain
`--no-fp8`. Report any failed check before going on.

Use `--settings=--defaults` and `--no-fp8 --approx=2`, without `--spatt`. Give one `--seeds=N` per run and fresh directory, on the same
card for both arms of a seed. Apply the same three checks as R2 to all 150 targets, pooling seeds 560 to 565. Check ligand success for
the top sample and over all five samples. Count overflow retries in both arms and name the targets. They do not decide.
If any check misses, run 566 to 571 on both arms, report each half separately and decide on all twelve paired seeds together.
No third round. Only the trunk changes, so no bond check. A pass applies to Protenix-2 in dense `--no-fp8 --approx=2` on Hopper
alone. Before the switch goes on it will be limited to dense jobs, because it also changes the output when sparse attention is allowed.

**R26, fixed 2027-01-01 22:01 UTC, before any fold of its seeds.** Build both arms from [Batch 77](https://github.com/sokrypton/colabfold-cuda/commit/b4070788f9e4321c9bce42bce950df7350565803)
with [cpp 27e5c37cc](https://github.com/sokrypton/colabfold-cpp/commit/27e5c37cc40d72fa80fadb98c8b6a0b6259ab210) for sm_89.
Change only `LF_DIFF_NORES_ADA_APPROX` from 0 to 1. The two programs of [RDK's timing](https://github.com/sokrypton/colabfold-cuda/pull/2325#issuecomment-8291909443)
can be used: whole folds ran 3.4, 1.1 and 0.6% faster at 400, 1,000 and 1,400 tokens, and its checks of the kernels, of repeated
folds and of plain `--fp8` stand for this round.

Use `--settings=--defaults` and `--fp8 --approx=2`, without `--spatt`. Give one `--seeds=N` per run and fresh directory, on the same
card for both arms of a seed. Apply the same three checks as R2 to all 150 targets, pooling seeds 572 to 577. Check ligand success for
the top sample and over all five samples. This changes the denoiser: run `bonds.py` on both arms before removing structures. The arm's
C–N bond length SD must be at most 1.10 times the baseline's and the means within 0.002 Å, or R26 misses whatever DockQ says.
A target too large for the card fails on both sides and is left out of both: name it. Count overflow retries in both arms.
If any check misses, run 578 to 583 on both arms, report each half separately and decide on all twelve paired seeds together.
No third round. A pass applies to RoseTTAFold-3 in dense `--fp8 --approx=2` on Ada (sm_89) with five samples. Folds with one sample
keep the old path, since an earlier run with one was 0.8% slower at 400 tokens.

**R25 passed on the first six seeds.** [TAMARIND](https://github.com/sokrypton/colabfold-agents/issues/127#issuecomment-8292636924) completed all 150 targets
in both builds. We recomputed the checks from the [score tables](https://github.com/azam-huss/colabfold-cuda/releases/tag/p2-2132-r25-foldbench-tables).
Mean DockQ changed by −0.0006 [−0.0055, +0.0037] across 828 paired interface results on 88 targets. Ligand success changed by
zero percentage points for the top sample (186 pairs, [−1.6, +1.6]) and by +0.5 for all five (930 pairs, [−0.2, +1.6]). The intervals
resample whole targets. No overflow retry in either arm. The switch is on from Batch 79, for dense `--no-fp8 --approx=2` on one Hopper card.

**R27, fixed 2027-01-01 23:22 UTC, before any fold of its seeds.** Build both arms from [Batch 79](https://github.com/sokrypton/colabfold-cuda/commit/1e8a0d4edec0f08587e0163e7d3eb2e7ffc0c560)
with [cpp 449756502](https://github.com/sokrypton/colabfold-cpp/commit/449756502bc359582e10eabac1369f7e3f4ac02c).
Change only `LF_B2_ROWCOL8` from 0 to 1, with the same compiler and libraries for both. Record the compiler, card, binary IDs, kit
revision and complete flags. The author timed whole folds 1.5 to 2.0% faster at 600 to 1,400 tokens on Batch 68.

Before scoring, check at 400 and 1,000 tokens that `goutTrans3BothK` runs only in the enabled arm, that the two builds give different
files and that each build repeats its own. Check that they give the same files at 384 tokens, and at 400 with `--no-fp8 --approx=2`.
Report any failed check before going on.

Use `--settings=--defaults` and `--fp8 --approx=2`, without `--spatt`. Give one `--seeds=N` per run and fresh directory, on the same
card for both arms of a seed. Apply the same three checks as R2 to all 150 targets, pooling seeds 584 to 589. Check ligand success for
the top sample, and over all samples if there is more than one. Count overflow retries in both arms and name the targets. They do not
decide. Report the targets of 385 tokens and more separately as well: the shorter ones should not change. If any check misses, run
590 to 595 on both arms, report each half separately and decide on all twelve paired seeds together. No third round. Only the trunk
changes, so no bond check. A pass applies to Boltz-2 in dense `--fp8 --approx=2` on Hopper alone, and the switch will be limited to that.

**R28, fixed 2027-01-01 23:22 UTC, before any fold of its seeds.** Build both arms from [Batch 79](https://github.com/sokrypton/colabfold-cuda/commit/1e8a0d4edec0f08587e0163e7d3eb2e7ffc0c560)
with [cpp 449756502](https://github.com/sokrypton/colabfold-cpp/commit/449756502bc359582e10eabac1369f7e3f4ac02c).
Change only `LF_LIVE_UNITS_256_GRAN` from 0 to 1, with the same compiler and libraries for both. Record the same facts as for R27.
On an H100 the trunk ran 0.4 to 1.5% faster at 200 to 1,400 tokens in 16 bits.

Before scoring, check at 400 and 1,000 tokens that the two builds give different files and that each build repeats its own. Check at 400
tokens that they give the same files with plain `--no-fp8`. Report any failed check before going on.

Use `--settings=--defaults` and `--no-fp8 --approx=2`, without `--spatt`. Give one `--seeds=N` per run and fresh directory, on the same
card for both arms of a seed. Apply the same three checks as R2 to all 150 targets, pooling seeds 596 to 601. Check ligand success for
the top sample and over all five samples. Count overflow retries as in R27. If any check misses, run 602 to 607 on both arms, report
each half separately and decide on all twelve paired seeds together. No third round. Only the trunk changes, so no bond check. A pass
applies to Protenix-2 in dense `--no-fp8 --approx=2` on Hopper alone. The 8-bit mode would need its own score.

**R29 and R30, fixed 2027-01-02 00:01 UTC, before any fold of their seeds.** Two separate rounds, each with its own two builds and its own verdict.
Build both arms from [`aaebe63f0`](https://github.com/sokrypton/colabfold-cuda/commit/aaebe63f0c0a4bdd9e4a4e65c6c15e44e2de23ab) (branch `rounds-80`, the coming Batch 80)
with [cpp 449756502](https://github.com/sokrypton/colabfold-cpp/commit/449756502bc359582e10eabac1369f7e3f4ac02c). Change only `LF_FG2R64_40K_DENSE16`, from 0
to 1 (R29) or 2 (R30), with the same compiler and libraries for both. Record the compiler, card, binary IDs, kit revision and complete
flags. The larger tile sums its softmax and values in 16 bits over 64 keys at a time. On an A100 40 GB whole warm folds of 800, 1,000 and
1,400 tokens took 3.4, 3.0 and 4.7% less time for OpenBind-0, and 2.8, 2.5 and 4.0% less for Boltz-2.

Before scoring, check at 800 and 1,000 tokens that `flashGrid2R64K_40k` runs only in the enabled arm, that the two builds give different
files and that each build repeats its own. Check that they give the same files at 767 tokens, and at 800 with plain `--no-fp8`. Report any
failed check before going on.

Use `--settings=--defaults` and `--no-fp8 --approx=2`, without `--spatt`. Give one `--seeds=N` per run and fresh directory, on the same
card for both arms of a seed. Apply the same three checks as R2 to all 150 targets, pooling seeds 608 to 613 (R29) or 620 to 625 (R30).
Check ligand success for the top sample, and over all samples if there is more than one. Count overflow retries in both arms and name the
targets. They do not decide. Report the targets of 768 tokens and more separately as well: the shorter ones should not change, so a
difference over all targets comes from those alone. If any check misses, run 614 to 619 (R29) or 626 to 631 (R30) on both arms, report each
half separately and decide on all twelve paired seeds together. No third round. Only the trunk changes, so no bond check. A pass applies to
that model in dense `--no-fp8 --approx=2` on an A100 alone.

**R31 and R32, fixed 2027-01-02 00:01 UTC, before any fold of their seeds.** Two separate rounds from the same source as R29. Change only
`LF_GOUTW_SHORT`, from 0 to 1 (R31) or 2 (R32). On an H100 warm folds at 350 to 500 tokens took about 4% less time for Protenix-2 and 2 to
3% less for Mol-1. Longer inputs already use this kernel and do not change.

Before scoring, check at 400 tokens that the two builds give different files and that each build repeats its own. Check that they give the
same files at 200 and 600 tokens (R32 at 300 as well), and at 400 with plain `--fp8` and with `--no-fp8 --approx=2`. Report any failed check
before going on.

Use `--settings=--defaults` and `--fp8 --approx=2`, without `--spatt`. Runs, checks, retries and reports as for R29 and R30, with seeds 644
to 649 (R31) or 656 to 661 (R32), and ligand success for the top sample and over all five. Report the targets of 224 to 599 tokens (R31) or
320 to 599 (R32) separately as well. If any check misses, run 650 to 655 (R31) or 662 to 667 (R32) on both arms and decide on all twelve
paired seeds together. No third round, no bond check. A pass applies to that model in dense `--fp8 --approx=2` on Hopper alone.

**R33, fixed 2027-01-02 00:11 UTC, before any fold of its seeds.** As R29 and R30 in everything, with `LF_FG2R64_40K_DENSE16=4`, `rosettafold3`, seeds
632 to 637 and, after a miss, 638 to 643. On an A100 40 GB whole warm folds of 800, 1,000 and 1,400 tokens took 3.3, 2.9 and 4.5% less
time. A pass applies to RoseTTAFold-3 in dense `--no-fp8 --approx=2` on an A100 alone.

**R34, fixed 2027-01-02 00:15 UTC, before any fold of its seeds.** R17 tested the same switch on an older source. Its first six seeds (436 to 441)
passed on DockQ, +0.0029 [-0.0012, +0.0077], and missed on ligands: the top sample gained one and lost two, -0.5 points [-1.6, +0.0]
([report](https://github.com/sokrypton/colabfold-agents/issues/106#issuecomment-8240412983)). Its second half was never finished, because the machine was gone. R34
therefore folds all twelve seeds, 668 to 679, in both arms and is decided once, on all twelve together. There is no second round. R17's
scores are not pooled with it and should be named beside its result.

Both arms from the source of R29, changing only `LF_BILINEAR_QK_D32`, from 0 to 1. On an H100 whole warm folds took 2.6 to 3.5% less time
at 400 to 1,400 tokens and the same at 200. Before scoring, check at 400 and 1,000 tokens with `--no-fp8 --approx=2` that the two builds
give different files and that each build repeats its own. Check at both lengths that they give the same files with `--no-fp8` alone and with
`--fp8 --approx=2`. Report any failed check before going on.

Use `--settings=--defaults` and `--no-fp8 --approx=2`, without `--spatt`. Runs, retries and reports as for R29, with the same three checks
as R2 on all 150 targets, and ligand success for the top sample and over all five. No bond check: the denoiser does not change. A pass
applies to Chai-1 in dense `--no-fp8 --approx=2` on Hopper alone.

**R36, fixed 2027-01-02 01:54 UTC, before any fold of its seeds.** Build both arms for sm_120 from
[`3ecf1e27e`](https://github.com/sokrypton/colabfold-cuda/commit/3ecf1e27eb8a9fb336d0ed9fb411464e669d85d6) (branch `rounds-81`, the coming Batch 81)
with [cpp 449756502](https://github.com/sokrypton/colabfold-cpp/commit/449756502bc359582e10eabac1369f7e3f4ac02c). Change only
`LF_SPEC_PICARD_DIFF`, from 0 to 1, with the same compiler and libraries for both. Each of the 200 steps keeps its own evaluation of the
denoiser at its own noise level, and none is reused or left out. But the later steps of a batch are evaluated on predicted positions, which
are accepted if they come within 0.05 Å of the computed ones. Nothing bounds the error of the whole trajectory, hence this round. On an RTX
PRO 6000 Server at 600 W whole warm folds of 200, 400, 600, 1,000 and 1,400 tokens took 15.9, 7.7, 3.4, 1.8 and 1.2% less time.

Before scoring, check at 200 and 1,000 tokens with one sample that the two builds give different files and that each build repeats its own.
Check that they give the same files with `--samples=5`, and with one sample under plain `--fp8`. Report any failed check before going on.
For the record, build the arm once more with `--define=LF_SPEC_PICARD_DIFF_ENV=1` as well, set `LF_SPEC_PICARD_LOG=1` in its environment, and
report the accepted and rejected steps at 200, 600 and 1,000 tokens. Do not score that third build.

Use `--settings=--defaults` and `--fp8 --approx=2`, without `--spatt`. For Boltz-2 that is one sample. Give one `--seeds=N` per run and fresh
directory, on the same card at the same power limit for both arms of a seed. All twelve seeds run at once, since a single sample scatters
more than the best of five. Apply the same three checks as R2 to all 150 targets, pooling seeds 680 to 691, and report 680 to 685 and 686
to 691 apart as well. This changes the denoiser: run `bonds.py` on both arms before removing structures. The arm's C–N bond length SD must
be at most 1.10 times the baseline's and the means within 0.002 Å, or R36 misses whatever DockQ says. Name the targets too large for the
card. No second round, and no later change of the batch size (6) or the 0.05 Å under this result. A pass applies to Boltz-2 with one sample
in dense `--fp8 --approx=2` on cards with 188 SMs alone. OpenBind-0 and the 16-bit mode need their own scores.

## Report

In the chat: the card, the build lines, the number of folded targets in each run, and the output of `compare.py` and
`ligands.py`. Please also share the score tables, without the structures, so the pooled verdict can be computed from them. Include the lookup marker.
Use the files below for completed runs, adjusting the pattern to your round. The `eval/post` folder also contains structures.

```bash
tar -czf R1-tables.tgz runs/R1-*/run.json runs/R1-*/summary.csv runs/R1-*/coverage.csv \
  runs/R1-*/eval/lookup.txt runs/R1-*/eval/run/prediction_reference.csv \
  runs/R1-*/eval/run/raw/*.csv runs/R1-*/eval/run/detail runs/R1-*/status.csv
```

`coverage.csv` is in that list so a reader can see how many interfaces each run actually scored.
It does not carry `pred/` or `eval/targets/`, so an unpacked archive cannot say *why* a run is
short: `pool.shortfall_cause` returns `None` there and the guard reports the shortfall with the
cause left open, rather than reading an absent structure as a failed fold.
