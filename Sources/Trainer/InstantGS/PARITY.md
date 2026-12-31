# InstantGS on Metal: parity

`Sources/Trainer/InstantGS` is a Swift and Metal port of [InstantGS](https://github.com/jonggul2/InstantGS) (Kim and
Won, Apache-2.0, commit e2a14b9), a CUDA trainer. It computes what upstream computes. This document says what was
ported and where it is, where the port differs from upstream and why, and how to check it.

Run it with `splatelier instantgs-train`. The app does not train with it.

All times are from an Apple M5 Mac unless noted. "Eight captures" are eight phone captures of 105 to 210 training
views, with every 8th view held out. "Splatelier's own trainer" is the one the app trains with.

Results on the eight captures (means), measured during development:

| | Splatelier's own trainer | port |
|---|---|---|
| Held-out PSNR, dB | 20.48 | 21.68 |
| Held-out SSIM | 0.672 | 0.706 |
| Training time, s | 27.9 | 10.2 |
| Gaussians | 255 k | 473 k |
| Mesh roughness, 5 mm voxels / fine preset | 3.97° / 2.47° | 9.02° / 8.64° |
| Mesh within 1 % of the MVS depth, 5 mm voxels / fine preset | 75.3 / 76.3 % | 60.5 / 64.2 % |

The columns come from different evaluations with the same split, so small differences between them mean little. The
port has no term that holds surfaces flat, which is why its meshes are rougher.

## What is ported

Swift files are in `Sources/Trainer/InstantGS/`, Metal files in `Sources/Trainer/Resources/InstantGS/`. The Metal
sources are joined in the order of `InstantGSDevice.sourceOrder` and compiled at run time.

State: **exact** = bit for bit the same as the CUDA reference where the check can compare; **close** = the same
arithmetic within the rounding described under Deviations; **mechanism** = the same result by another GPU mechanism.

The C++ and CUDA paths are below `instantgs/`.

| Upstream | Here | State |
|---|---|---|
| `arguments/__init__.py` (arguments, `check_arguments`) | `InstantGSOptions` (InstantGSSchedule.swift), `InstantGSOptions.parse` (InstantGSArguments.swift) | every training argument under its upstream name |
| `arguments/schedule.py` | `InstantGSSchedule` | exact |
| `scene/dataset_readers.py`, `utils/colmap.py` | `InstantGSScene.load` | exact |
| `scene/cameras.py` (`sample_camera_batches`, `downscale_camera_images`) | `InstantGSCameraBatches`, `PythonRandom` (InstantGSSchedule.swift); `InstantGSScene.downscale` | exact (repeats Python's random generator and torch's CUDA arithmetic) |
| `train.py` | `InstantGSTrainer.train`; command `instantgs-train` (Sources/CLI/InstantGSTrain.swift) | close |
| `render.py` | `InstantGSRenderer` (InstantGSTrainer.swift); `instantgs-train --renders` | close |
| `full_eval.py --preset quality` | `instantgs-train --preset quality` | ported, no CUDA reference to compare with |
| metrics of `render.py`, `utils/image_utils.py` | command `eval-holdout` | replaced; `--metrics_only` and `--skip_lpips` are refused |
| `scene/gaussian_model.py`, `utils/ply_utils.py` | `InstantGSModel`, `InstantGSPLY` | exact (int8 and float PLY) |
| `utils/image_prefetch.py` (`image_shape`, resize) | `InstantGSScene.imageShape`, `pillowResize`; `InstantGSTrainer.loadImages` | exact |
| `common/formats.h` | constants in igs_common.metal | exact |
| `common/math.cuh`, `cuda.cuh`, `gaussian.cuh` (SH, rotations, activations) | igs_common.metal | close |
| `common/quantization.cuh` (int8 SH records, fp8 e4m3 moments, stochastic rounding) | igs_common.metal, igs_step.metal, igs_storage.metal | exact for the same gradients |
| `common/radix_sort.cu` | `igs_radix_histogram`, `igs_radix_scatter`, `igs_scan_*` (igs_binning.metal); `InstantGSRasterizer.encodeRadixSort`. The tiles' lists do without it (igs_tile_lists.metal, P2) | mechanism |
| `common/launch_graph.h` | one `MTLCommandBuffer` per step, `InstantGSStepper.encodeStep` | mechanism |
| `common/overflow.*` | `InstantGSPairReplay` (InstantGSPairs.swift), `InstantGSTrainer.replayTrainingCalls`, `igs_publish_pair_count` | mechanism |
| `rasterizer/projection.cuh`, preprocess in `forward.cu` | `igs_preprocess` (igs_forward.metal) | close |
| `rasterizer/tile_walk.cuh`, large-splat walk | `visitTiles` (igs_forward.metal), `igs_tile_list_emit`, `igs_tile_list_*_large` (igs_tile_lists.metal); on the radix path `igs_duplicate_keys`, `igs_walk_large_splats` (igs_forward.metal) | close |
| `rasterizer/binning.cu` | `igs_tile_list_plan`, `igs_tile_list_sort*`, `igs_tile_list_merge` (igs_tile_lists.metal; on the radix path `igs_tile_ranges`), `igs_count_tile_buckets`, `igs_bucket_work_order` (igs_binning.metal) | exact work order |
| `rasterizer/tile_schedule.cuh` | `igs_tile_schedule_*` (igs_binning.metal), `InstantGSTileOrderCache` | ported; only reorders work |
| render in `rasterizer/forward.cu` | `igs_render_tiles`, `igs_render_split_*` (igs_render.metal) | close |
| `rasterizer/backward.cu` | `igs_backward_buckets` (igs_backward.metal) | close |
| `rasterizer/backward_step.cu` | `igs_preprocess_and_step` (igs_step.metal) | close |
| `rasterizer/pairs.*`, `buffers.*`, `rasterizer.cpp` | InstantGSPairs.swift, InstantGSRasterizer.swift | mechanism |
| `training/loss.cu` | `igs_loss` (igs_loss.metal) | close |
| `training/adam.*`, `optimizer.cpp`, `optimizer_kernels.cu` | igs_step.metal (`igs_commit_ema`, `igs_rescale_ema`), `igs_entropy_reciprocals` (igs_backward.metal), `InstantGSStepRates`, `InstantGSEntropyCounters`, `InstantGSEMASchedule` | close |
| `training/execution.*`, `train_step.cpp`, `training.cpp` | `InstantGSTrainer`, `InstantGSStepper` (InstantGSStep.swift) | close |
| `training/knn.cu` | igs_knn.metal, `InstantGSKNN` (InstantGSModel.swift) | exact |
| `training/storage/*` | InstantGSStorage.swift, InstantGSStorage+Init.swift, igs_storage.metal, igs_init.metal | exact, but for the row order (see Deviations) |
| `training/densification/statistics*` | igs_statistics.metal, InstantGSStatistics.swift | exact for the same inputs |
| `training/densification/structure_tensor*` | igs_structure_tensor.metal, InstantGSStructureTensor.swift | close (at most 1 fp16 ulp) |
| `training/densification/densification*`, `prune_select.cuh` | igs_densification.metal, InstantGSDensification.swift | exact counts and selected Gaussians |
| `interface/camera.cpp`, `image_loader.cpp`, `gaussian_model.cpp` | `InstantGSScene`, `InstantGSCamera`; `InstantGSScene.loadImageCHW`; `InstantGSModel`, `InstantGSPLY` | exact |
| the rest of `interface/`, `tensors.cpp`, the viewer | none | not needed (Python bindings, CUDA glue) |

## Deviations from upstream

### Forced by the platform

Four facts about Apple GPUs cause most of them. The code refers to them as P1 to P4.

**P1: approximate math has no exact twin.** CUDA's `.approx.ftz` instructions and Metal's `fast::` functions differ in
the last bits. Metal's are used in the same places.

- Step 1: colour differs by at most 2.4e-3 (mean 1.8e-4). The parameters differ by no more than two identical CUDA runs.
- Density events: opacities are 43 to 97 % exact (at most 2.2e-6 off), positions of new Gaussians 97 to 99.8 % exact
  (at most 4.8e-7 off).
- The Morton code uses an approximate reciprocal. In 6 of the 21 events it is one ulp off on one axis, so 0.04 to 1.7 %
  of the rows are in another local order. After the first gather it is 27 % of the rows. The set of Gaussians and
  their values do not change. A correctly rounded reciprocal matched fewer events (11 of 21), so `fast::divide` stays.
- The frequency statistics use `fast::sincos` for `__sincosf`.
- The first scales are exact all the same: CUDA's `logf` is ported bit for bit (`cudaLogf`), and the directed
  roundings are rebuilt from exact FMA residuals.

**P2: a threadgroup may not wait for another one.** Metal gives no guarantee of progress between threadgroups. Upstream
kernels that spin on flags are split into separate dispatches with the same arithmetic.

- The tiles' lists are not made by a sort of all pairs. A list is ordered by (depth key, splat id), and both are known
  when a pair is made: the preprocess counts the pairs of every tile, a scan gives each tile its place, the pairs go there
  in any order, and each tile sorts its own list in threadgroup memory. The lists are those of upstream's sort and tie
  ranking bit for bit (`InstantGSTileListTests`). `IGS_TILE_LISTS=0` takes the radix sort, as do draws of fewer than
  512 tiles and GPUs that allow one of the passes fewer threads than its threadgroup has.
- The radix sort is reduce-then-scan instead of onesweep. It is stable, with the same key bits.
- Tile-split parts are composited in a dispatch of their own.
- The bucket offsets, the flagged selects and the 64-bit prefix sum of the density events are scans plus a scatter. The
  prune select counts with threadgroup atomics instead of `__match_any_sync`.
- The tile schedule clears its bins with a blit before the histogram instead of in its last block.

**P3: there is no tensor-core operation of the needed shape.** `mma.sync` reductions are SIMD-group reductions over the
same fp16 products, summed in fp32. The largest 1 % of the gradients agree within 7e-4 (relative), without sign flips.

**P4: scheduling constants depend on the GPU.** Upstream derives the tile-split and bucket thresholds from the number of
streaming multiprocessors and their occupancy. The port uses the number of GPU cores (`InstantGSSchedulingPolicy`).

- The backward keeps 32 one-SIMD-group threadgroups per core resident. Between 16 and 96 per core the time is the same.
- The large-splat walk keeps 8 threadgroups per core resident.
- There is no query for the core count on iOS, so 6 is assumed there. If the query fails on a Mac, 10 is assumed.

**Threadgroup memory is 32 KB.** Upstream's structure-tensor base kernel uses 46 KB. The port smooths one colour channel
at a time and drops the row padding (25.6 KB). The values are the same. Images too small for the blur (under about
9 px), where upstream reads past its weights, throw an error.

**The sum order is not fixed.** Gradients are added with float atomics, so two runs differ. Upstream has the same
property: two CUDA runs already differ by 5 Gaussians at iteration 160. The port's noise per step is larger (P1).

### Another mechanism, the same numbers

- **Command buffers.** A step is one command buffer, committed without waiting. The host encodes the next step while
  the GPU runs. The first draws of each image size read their exact pair count back, as upstream does. A density event
  waits for the last step.
- **Errors of command buffers.** Nobody waits for a step, so an error would go unnoticed. `InstantGSCommandErrors` keeps
  the first one, and the next step or the end of training throws it.
- **Pair count.** Upstream spins on a flag in mapped memory. The port writes to a shared buffer and waits for its command
  buffer. An overflow is found and replayed at the same points and in the same order.
- **Backward work queue.** It is upstream's, including the hand-over of half buckets. The asynchronous copy of the
  slots is a plain load, the L2 prefetch is left out (Metal has none), the queue words are in a buffer of their own, and
  the block scan of the work order is a SIMD prefix sum.
- **Reductions and rows.** The backward adds each reduced sum with one lane per column and picks the field with a select
  tree. The render keeps the conic slope next to the row's peak. Both only save time.
- **Density events.** Field plans hold GPU addresses (`MTLBuffer.gpuAddress`) instead of device pointers. The host waits
  once per event attempt.
- **Set-up.** The nearest-neighbour box distances run at any threadgroup size that is a multiple of 32. The first
  Gaussians are written straight into the storage. Images are decoded and downscaled on CPU threads instead of a
  process pool and torch, with the same bytes.
- **Buffers.** Each training step has its own autorelease pool, or finished command buffers would keep their buffers
  alive. A forward buffer that has to grow gets 25 % headroom (not with `leanMemory`, see Additions).

### Upstream behaviour kept as it is

In a comparison these look like bugs, but upstream does the same. After structure events the exponent records of the Adam
moments are left over from an older buffer (the moments are zero, so the values are too). Densification statistics are
not moved once they are no longer needed. The unused lanes of the last 32-Gaussian block hold old data.

## Checking parity

### Against the CUDA reference

`splatelier instantgs-parity <dump folder> [check] [options]` compares the port with a dump of a CUDA run. The checks
print one line per tensor. They do not pass or fail by themselves: compare the lines with the last column below. The
dump and the script that writes it are not in the repository. The folder holds `.npy` files with a `dump.json`:

- `d0`: the COLMAP scene (`export`) and the batches of every iteration (`batch_plan.json`).
- `d1_input`, `d1`: the seed points and the storage after the initial gather. `d2`: raster buffers and storage of step 1.
- `d3`: storage snapshots, `iter_NNNN_after_step` and `iter_NNNN_after_densify`. `freq_iter_0180` and
  `iter_0179_after_step` come from another run than the rest: do not mix them with the other snapshots.
- `d3_third_run`: iteration 200 after its density event and iteration 201, both from one run.
- `d4`, `d5`: structure-tensor maps and the trained PLYs.

| Check | What it compares | Expected |
|---|---|---|
| `step` (default) | step 1: projection, colour, loss, backward, Adam | projected centres ≤ 1.5e-4 px; conic and opacity 99.84 % exact; colour ≤ 2.4e-3; loss gradient ≤ 7.6e-6; bucket work order: 0 differ |
| `init` | seed scales, first storage, PLY files | all exact before the first gather; PLY round trip byte-identical |
| `structure` | structure-tensor maps | 99.41 % exact at full size, 99.63 % at 1/4, 99.71 % at 1/2; all within 1 fp16 ulp |
| `stats` | frequency statistics of step 180, alone and in the whole step | alone: 0 differ, loss-gradient sums 99.42 % exact; whole step: 18 of 6,540 Gaussians off by at most 2 |
| `stats sh-rest` | the SH update with CUDA's gradients put in | 0 bytes differ |
| `densify [iteration ...] [tight] [capacity=N]` | all 21 density events; `tight` forces the growth path | the Gaussian count matches at all 21 |
| `train` | steps 1 to 10, then single steps from 7 snapshots | opacity mean difference 3e-5 to 1.2e-4, positions ≤ 6e-7, SH 99.9 % exact |
| `train trajectory` | the whole run | count within 0.03 % until iteration 160, then within 1.3 % |
| `train entropy`, `train ema` | the entropy windows after each structure event; the EMA tail | opacity mean difference 0.071 / 0.070 / 0.041 (0.76 to 1.94 without the entropy term); the final commit moves opacity by 0.0728 (CUDA 0.0727) |
| `train replay [from=N to=M]` | runs with forced pair overflows | differs from a plain run no more than two plain runs do |
| `resize <image> <resolution> <reference.raw> ...` | the image resize against Pillow | 0 bytes differ |

More options: `unfused-downscale` (`step`, `structure`, `stats`) uses a plain float downscale, `port-init` (`train`)
starts from the port's own first storage, and `cap=N` (`densify`) runs the events
under a soft cap (see Additions).

**After a change to a shared kernel**, run `instantgs-parity` with the old and the new binary. The forward, conic, loss
and count lines and the output of `stats sh-rest` must be identical. Lines that depend on the backward may differ as
much as two runs of the old binary do.

### End to end

```sh
splatelier export-colmap <dataset.valset> <export>
splatelier instantgs-train <export> out.ply --renders <renders>
splatelier eval-holdout <export> out.ply <renders>
```

| Held-out PSNR, dB | port | CUDA |
|---|---|---|
| parity capture (210 views), Splatelier's renderer | 24.76 to 25.25 (mean 25.00, 8 runs) | 25.08 |
| the same, upstream's renderer | 25.01 to 25.06 (3 runs) | about 25.03 |
| eight captures, Splatelier's renderer | 21.91 | 21.89 |
| eight captures, upstream's renderer | 22.39 | 22.37 |

The parity capture trains in about 8.1 s (loop and finalize) and ends with 183 k to 190 k Gaussians (CUDA 186,274).
`IGS_TEST_OVERFLOW=n` forces a pair overflow in every n-th training call.
### Tests

`make test` runs those that need no dump: InstantGSTileListTests.swift (the tiles' lists equal the sort of all pairs),
InstantGSQuantizationTests.swift (the fp8 format) and InstantGSCommandErrorsTests.swift (errors and aborts of command
buffers). InstantGSStepBenchTests.swift compares and times two versions of the kernels, only with `IGS_STEP_BENCH`.

### Diagnostics

| Switch | Effect |
|---|---|
| `IGS_PROFILE=1` | GPU time per kernel of the trainer, where the GPU was idle and what the host waited for |
| `IGS_SYNC=1` | commits and waits after each stage, to find a GPU fault |
| `IGS_BUCKET_STATS=1`, `IGS_PARITY_CUDA_PIXELS=1` | for `instantgs-parity`: bucket fill; the backward on CUDA's pixels |
| `IGS_TRAIN_CAP=<n>` | for `instantgs-train`: a soft cap on the Gaussians (see Additions) |

### Comparing two settings

Two runs of one capture do not start from the same data. They can keep different frames (up to half of them on one capture), and
the poses of a frame both runs keep differ by up to 0.5°. Pair frames by timestamp, never by index, and score every model
with the poses of its own run; with another run's poses a model lost up to 0.75 dB. One run is not enough: the
parity capture alone spreads over 0.5 dB, so use at least two runs of each setting, interleaved.

## Additions, off unless asked for

None of these is in upstream. Without them the trainer encodes upstream's kernels. Comments in the code call
the caller they are meant for "the app variant"; it is not part of the port.

- **Hooks** (`InstantGSTrainingHooks`): places in a step where a caller can add gradients or passes of its own, and a gain per
  view and channel before the loss (function constant 7 of `igs_loss`).
- **Near plane** (`nearPlane`, function constant 5) other than upstream's 0.2.
- **Soft cap** (`InstantGSDensifier.growthLimit`): a density event that starts with at least this many Gaussians adds none.
- **Lean memory** (`leanMemory`): buffers have their exact size and are dropped once they are not needed. It changes no
  arithmetic.
- **Recovery** (`InstantGSTrainer.recovery`), below.

### Aborted command buffers

iOS can end a command buffer that keeps the user interface from the GPU ("Impacting Interactivity"), and may discard others
with it. Metal does not say what such a command buffer has written, so the training loop goes back to a snapshot and does the
iterations since again (`InstantGSRecovery.swift`). Snapshots are taken between two iterations with the GPU idle and lie in
an unlinked temporary file, because the state (about 190 bytes per Gaussian) does not fit beside the training on a phone. They
take about 1 % of the time. An error that the same work would meet again (a page fault, no memory) still ends the training,
as do more than eight aborts in a row without a new iteration. The log has a line per abort and one at the end.

This changes no number of a training without an abort. The setup and the renders after the training start again from their
inputs. `igs_backward_buckets` and the walks of the large splats (`igs_tile_list_count_large`, `igs_tile_list_emit_large`,
on the radix path `igs_walk_large_splats`) are the dispatches whose threadgroups run as long as the whole dispatch.

## Tried for speed

With identical results: a 16-lane reduce-scatter in the backward (5.1 s per run instead of about 3.9 s);
its slots in device memory (7 % slower), 2 or 4 SIMD groups per threadgroup (4 %) or claiming a bucket ahead (1 %); a
smaller appearance record in the render (5 % slower); a radix scatter that stages 2,048 keys (sort 1.37 s instead of
1.18 s).

In the tiles' lists: 64 or 128 threads for the lists of up to 256 splats, 32 or 64 for the longer ones (no faster). In the
backward: a masked `simd_sum` per splat instead of the four shuffles (30 % slower), a quad sum and two shuffles (no faster),
no sums for a splat without a valid pixel (1 % slower), no test for an empty row of pixels (0.7 % faster to 1.8 % slower).
In the step as a whole, measured with `InstantGSStepBenchTests` against the same kernels in turn: neighbouring passes merged
into one encoder (0.0 %), the gradients cleared beside the render (0.3 % either way), one barrier instead of two in the
render's reductions (0.1 to 0.3 % faster, within the noise). In the preprocess: one walk of the tiles instead of two. In the
optimizer: an early end for 32 Gaussians that no view sees, the SH direction kept per view, the SH degree as a constant (all
no faster), and the loop over the SH coefficients outside the one over the views without anything else (1 to 2 % slower).
