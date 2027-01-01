# InstantGS on Metal: parity and the app variant

The app trains with a Swift and Metal port of [InstantGS](https://github.com/jonggul2/InstantGS) (Kim and Won,
Apache-2.0, commit e2a14b9), a CUDA trainer. This document says what was ported and where it is, where the port
differs from upstream and why, how to check it, what the app adds on top, and what was tried and dropped.

There are two layers. Keep them apart when you change something:

- **The faithful port** computes what upstream computes. Run it with `instantgs-train`, or with
  `TRAINER=instantgs splatelier train-capture`.
- **The app variant** (`InstantGSVariant`) adds Splatelier's own terms through hooks and Metal function constants.
  Without a variant, the trainer encodes upstream's kernels. The app always trains with the variant; on the Mac it is
  `TRAINER=instantgs-app`.

All times are from an Apple M5 Mac unless noted. "Eight captures" are eight phone captures of 105 to 210 training
views, with every 8th view held out. "Raw" PSNR compares the render with the photo as it is; "corrected" PSNR first
fits a colour correction per image. GB means 2^30 bytes. "Splatelier's own trainer" is the one the app had before
InstantGS; its code is gone, and its results are kept here for comparison.

Results on the eight captures (means):

| | Splatelier's own trainer | faithful port | app variant |
|---|---|---|---|
| Held-out PSNR raw / corrected, dB | 20.48 / 20.57 | 21.68 / not recorded | 21.60 / 22.07 |
| Held-out SSIM | 0.672 | 0.706 | 0.703 |
| Training time, s | 27.9 | 10.2 | 15.6 |
| Gaussians | 255 k | 473 k | 304 k |
| Mesh roughness, 5 mm voxels / fine preset | 3.97° / 2.47° | 9.02° / 8.64° | 3.43° / 2.18° |
| Mesh within 1 % of the MVS depth, 5 mm voxels / fine preset | 75.3 / 76.3 % | 60.5 / 64.2 % | 74.9 / 77.0 % |

The columns come from different evaluations with the same split, so small differences between them mean little. On an
iPhone 16 Pro the app's training takes about 30 s (600 frames; see `TrainingProgressPlan`).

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
  alive. A forward buffer that has to grow gets 25 % headroom (not in the app, see Memory).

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
starts from the port's own first storage, and `cap=N` (`densify`) sets the variant's Gaussian cap.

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
`splatelier instantgs-capture-scene <dataset.valset>` checks that the scene the app builds in memory equals the
exported one: poses, cameras, image bytes, seed points and radius were all identical.

### Tests

`make test` runs those that need no dump: InstantGSPreviewTests.swift (the live preview changes no byte the training
reads), InstantGSCommandErrorsTests.swift, AppPresetTests.swift (what the app trains with),
EnvironmentSwitchesTests.swift (how switches are read) and SplatViewerFileFilterTests.swift (the viewer takes the filter
and the alpha cut from the PLY header).

### Variant checks and diagnostics

| Switch | Effect |
|---|---|
| `IGS_VARIANT_CHECK=1` to `4` | the regularizer on the same parameters: 1 native against MLX, 2 MLX twice, 3 native twice, 4 MLX on the native tile lists with every intermediate |
| `IGS_VARIANT_ALPHA_CHECK=<iteration>,...` | the free-space gradient against central differences; expected relative error 5e-5 or less |
| `IGS_VARIANT_TRACE=1` | logs the transmittance behind the splats |
| `IGS_PROFILE=1`, `IGS_GEO_PROFILE=1`, `2` or `3` | GPU time per kernel of the trainer, where the GPU was idle and what the host waited for; GPU time per stage of the regularizer (2: per kernel; 3: also compared with the MLX path's kernels) |
| `IGS_GEO_KERNELS=1` or `0` | the regularizer's views on the Slang-compiled kernels instead of on compact data (`igs_geometry_view.metal`, the same result); 0: its surface depth and composite backward also with the MLX path's kernels and thread groups |
| `IGS_SYNC=1` | commits and waits after each stage, to find a GPU fault |
| `IGS_BUCKET_STATS=1`, `IGS_PARITY_CUDA_PIXELS=1` | for `instantgs-parity`: bucket fill; the backward on CUDA's pixels |
| `IGS_TRAIN_CAP=<n>` | for `instantgs-train`: the variant's Gaussian cap on a faithful run |
| `MEM_PROBE=1`, `MEM_PROBE_PAUSE=<label>` | logs memory at each stage, and every Metal buffer of the training at its peak; sleeps at that line |
| `MEM_PROBE_TRACE=1` or `2` | with it, the allocation at the start and end of every step's encoding; 2: also after waiting for the step, which slows the run |

### Comparing two settings

Two runs of one capture do not start from the same data. They can keep different frames (up to half of them on one capture), and
the poses of a frame both runs keep differ by up to 0.5°. Pair frames by timestamp, never by index, and score every model
with the poses of its own run; with another run's poses a model lost up to 0.75 dB. One run is not enough: the
parity capture alone spreads over 0.5 dB, so use at least two runs of each setting, interleaved. `floater-eval`
recomputes the MVS depth in each call, so its values move by about 10 %: compare models in one call.

## App variant

`InstantGSVariant.app` makes the variant, and `CaptureTraining.AppPreset.instantGS(gaussianCap:)` passes it to the app
with upstream's options (1,000 iterations, SH degree 3, black background).

### What it adds, and the defaults

| Part | Default | Why |
|---|---|---|
| Geometric regularization: surface depth against the MVS depth, and normal consistency (`InstantGSGeometryRegularizer`) | on, from 30 % to the last iteration, one view at a time | The app meshes the trained Gaussians. Without it the mesh roughness is 9.18° instead of 5.30° (at the first weights) |
| Its weights | normal 0.2, MVS depth 4.0 (Splatelier's 0.05 and 0.5, times 4 and 8) | InstantGS runs fewer steps, so the terms need more weight. Times 4: roughness 5.30° to 3.92°. The MVS depth doubled again: agreement with MVS 71.5 to 73.7 % |
| Its interval | every iteration | Another 0.20° flatter than every 2nd on the eight captures (two runs each, better on all), PSNR and floaters unchanged, for 6 s on an iPhone 16 Pro. Every 2nd had given 3.47° instead of every 4th's 3.92° |
| Its samples | 180 across the view, 9 search steps, MVS samples more than 8 % off left out | Splatelier's own settings |
| Kernels | native (`InstantGSNativeGeometry`) | 13.2 s instead of 15.0 s of training at the same interval |
| Near plane | 0.01 (upstream 0.2) | A capture is in metres and cameras get close. Held-out PSNR 21.99 instead of 21.82 dB |
| Photometric gains per view and channel (`InstantGSViewGains`) | on, from 30 % | Exposure changes no longer pull the colours. Corrected PSNR +0.18 dB, MVS agreement 73.7 to 74.8 %. Raw PSNR falls by 0.43 dB, as the held-out photos keep their own exposure |
| Multi-view photo and cycle terms (`InstantGSMultiView`) | photo 0.15, cycle 0.005 (a quarter of the paper's), from 60 % | DTU scans 24, 110, 114: mean Chamfer 1.09 to 0.78 mm. On the captures 0.09° rougher; coverage, thin parts, held-out PSNR and SSIM as before; see below |
| Free-space term (`InstantGSFreeSpace`) | weight 4, first view of every 2nd draw, from 30 % | Thins out Gaussians in front of the measured surface: floating alpha 24.2e-3 to about 10e-3, for 0.08 dB raw and 6 % time |
| Gaussian cap (`InstantGSDensifier.growthLimit`) | 300,000, soft; 600,000 at most | Count 473 k to 298 k, 11 to 22 % faster where it engages, same PSNR. The firm limit, twice the soft one, only bounds the memory: no capture measured so far reached it |
| Iteration count | upstream's 1,000 | A count per view saves time only with few views, and costs SSIM |
| Memory plan | `lean` | Peak footprint 6.84 to 3.47 GB, see Memory |

Notes on how the parts fit upstream's method:

- **Hooks.** The parts enter through `InstantGSTrainingHooks` and Metal function constants: 5 near plane, 6 extra
  gradients in the step, 7 view gains in the loss. An undefined constant compiles to upstream's code.
- **Regularization.** The loss of InstantGS is a mean over the batch. One view with the weights times the interval is
  on average Splatelier's objective per view. A Gaussian with an extra gradient is stepped also when its render gradient
  is zero. Without the regularization the app's mesh falls back to the MVS depth.
- **Gains.** Splatelier draws one view per step. Here a draw has several: the loss uses the gains from before the draw,
  then the views are fitted in batch order. The gains exist only in training; the model is the scene at the mean gain.
- **Free-space term.** It is neither upstream's nor from Splatelier's own trainer. It punishes the alpha composited more
  than max(2 cm, 3 %) in front of the MVS depth (eroded, so silhouettes do not count). It runs in a float pass of its own
  after the backward (`igs_variant_alpha_backward`), because such gradients can overflow the fp16 backward. The
  densification statistics do not see it, or it would select floaters to be split.
- **Multi-view terms.** Written from the text and formulas of Geometry-Grounded Gaussian Splatting (arXiv 2601.17835,
  App. C), without reading its code: 1 - NCC of the patch a sample's plane carries into a neighbour photo, and the cycle
  error through the neighbour's own surface depth. They join the regularized steps from 60 % of the iterations on and see
  the same surface depth and normal. What the paper leaves open and what is chosen instead is listed at the top of
  `InstantGSMultiView.swift`. The neighbour's depth is held, so the cycle term resists moves of a surface both views see.
  Only patches with texture carry the photo term. On a plain floor with thin joints it moves the joints and hardly the
  boards between them, which leaves shallow grooves along the joints. A room's corners come out sharper and so reach
  further out: a fusion grid that trims the depths' extremes then cuts them off (`TSDFFusion`).
- **Cap.** An event that starts at the cap or above adds nothing; the rest of the event runs as upstream's. An event that
  starts below the cap adds everything it selected. A capture that grows to 990 k without the cap ends at 465 k. The
  seed starts at 5/6 of the cap.
- **Export.** The PLY header records the filter (0.1 px²), the near plane, the alpha cut and the alpha clamp. The viewer
  takes the filter and the cut from there (`SplatViewerFileFilter`). With the viewer's standard filter these models
  lose 0.003 SSIM. The file goes through Splatelier's PLY cull (for example scales of 3 m and more).
- **Tone finish.** Before the export the colours get black and white levels and a gentle S curve from the capture's own
  photos (`ToneFinish`), one curve for the three channels. The PLY, the thumbnail and the mesh's colours have it; the mesh's
  geometry comes from the model before it. The scores in the
  log do not, and the commands that score a PLY against photos undo it from its header. `TONE=0` (the app's
  `SPLATELIER_TONE=0`) turns it off.
- **Haze removal.** The PLY and the thumbnail are saved without the soft splats in the open that no depth map confirms, or
  that stand in front of a measured surface, and that hardly show in the captured pictures (`HazeSplats`). The PLY's header
  says how many went. The scores and the mesh made in the same run use the whole model. Without depth, or when more than half of the
  splats would go, nothing is removed. `HAZE=0` (the app's `SPLATELIER_HAZE=0`) turns it off.
- **Around the training.** The app adds a thermal guard and a live preview (`InstantGSPreview`) between iterations.
  Neither changes the arithmetic.

### Switches

`TRAINER=instantgs-app splatelier train-capture` reads them; the table at the top of
`Sources/CLI/InstantGSVariantSwitches.swift` has the exact forms and ranges.

| Switch | Sets |
|---|---|
| `IGS_VARIANT_GEO=0`, `IGS_VARIANT_NATIVE=0` | no geometric regularization; Splatelier's MLX path instead of the native kernels |
| `IGS_VARIANT_EVERY`, `_VIEWS`, `_START`, `_END` | the regularization's interval, views per iteration and window |
| `IGS_VARIANT_NORMAL`, `_MVS`, `_TRUNC`, `_SAMPLES`, `_DEPTH_ITERS` | its weights, MVS truncation, samples across the view and depth-search steps |
| `IGS_VARIANT_NEAR`, `IGS_VARIANT_GAINS=0` | the near plane; no photometric gains |
| `IGS_VARIANT_FS`, `_FS_START`, `_FS_EVERY`, `_FS_VIEWS`, `_FS_MARGIN` | the free-space term (weight 0: off) |
| `IGS_VARIANT_MV=<photo>[,<cycle>]` | the multi-view terms' weights (the paper's: 0.6,0.02; 0: off) |
| `IGS_VARIANT_MV_START`, `_SAMPLES`, `_PATCH=<radius>[,<step>]`, `_VIEWS` | their start, samples across the view, patch and neighbours per view |
| `IGS_VARIANT_CAP` | the Gaussian cap (0: none) |
| `IGS_VARIANT_ITERS=n<count>` | the iteration count, with upstream's schedule scaled to it |

`IGS_ARGS='--<upstream argument> value ...'` changes upstream's options, and `IGS_LEAN=0` turns the memory plan off.
Both also work with `TRAINER=instantgs`. So do these:

| Switch | Sets |
|---|---|
| `IGS_RECOVERY=0` | no snapshots: an aborted command buffer ends the training (see "Aborted command buffers") |
| `IGS_GPU_TIMES=1` | logs the longest command buffers and encoders |
| `IGS_TILE_LISTS=0` | the tiles' lists from a radix sort of all pairs, as upstream |
| `IGS_INJECT_ABORT=<stage>@<iteration>[x<times>],...` | command buffers that count as aborted |
| `IGS_SCRAMBLE_WORK=1` | fills all work buffers with 0xFF before every step and event; the result must not change |

For timing on a device, the app reads `SPLATELIER_INSTANTGS_ITERS`, `_GEO_PROFILE`, `_GPU_TIMES=1` and `_PROFILE=1`
(as `IGS_PROFILE=1`) from its environment. The App Store build reads none of them.

### Native regularizer

`InstantGSNativeGeometry` runs the math of Splatelier's MLX path with the same Slang-compiled kernels, directly on the
trainer's buffers. `igs_geometry.metal` holds the glue. Three differences leave the result alone: the normal composite and
its backward run only at the pixels the loss samples; tile pairs go through the port's radix sort, so equal keys can be in
another order; and the host waits once per view, for the pair count.

On the same tile lists, depth, alpha and normals are bit-identical to the MLX path, and each backward stage agrees within
2e-5. The whole gradient agrees within 2e-6 for opacity and mostly within 6e-3 for positions. For scale and rotation it can
be 0.4 off. That is the conditioning of the depth gradient: the MLX path moves as much when its input changes by 1e-6.

A regularized view does the same with less work: its per-Gaussian kernels run only on the Gaussians in a tile list (about
28 %), the cooperative depth search keeps each Gaussian's ray terms and bisects each pass, and its backward runs on the
search's list (`gof_depth_native.slang`). On the Mac that takes 8.9 ms of GPU time per view instead of 11.6. Depth and
slope stay bit-identical, and the backwards' sums differ as two runs of the MLX path's kernels do (`IGS_GEO_PROFILE=3`).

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

### Memory

`InstantGSAppMemoryPlan.lean` applies to `train-capture` and the app, for both the port and the variant. The command
`instantgs-train` keeps upstream's allocations. None of the steps changes the arithmetic:

- The storage starts at 1.5 times the seed instead of upstream's 2 million Gaussians, and grows as upstream grows it. An
  explicit `--initial_capacity` stays.
- The structure tensor's intermediates are one set shared by all image groups.
- Forward and work buffers have their exact size, without the 25 % headroom, and the scratch of a gather is dropped after
  each density event, its work buffers once their commands have finished.
- The MVS depth is held once: the regularization and the free-space term read one Metal buffer per view, the MLX arrays go
  once it is filled, and the erosion of the free-space term runs on the GPU in each draw.
- Before a forward buffer of 1 MB or more is replaced by a larger one, the trainer waits for the commands in flight, so
  the old one is free by then. That happens a few dozen times in a training.
- The setup has an autorelease pool of its own. Without it the setup's buffers stayed until the end of the training.
- After training, everything but the parameters is released before the held-out renders. MLX's cache is limited to 256 MB
  while the thumbnail and the held-out views are rendered.

Peak footprint on the eight captures: 3.35 GB for the port (6.79 before), 3.47 GB for the variant (6.84 before), 4.15 GB for
Splatelier's own trainer. On about half of the captures the peak is now the MVS stage, before training.

### Known limits

- On one outdoor capture with much far scenery, the mesh agrees less with the MVS depth than the mesh of Splatelier's
  own trainer (51.6 % against 55.7 %). The cause is Gaussians 10 to 25 m from the cameras: without them it is 56.7 %.
  They are kept, because they draw the far scene.
- One run in about 160 fitted wrong gains (up to +0.67 stops) and lost 2.1 dB. It did not come back in 231 later runs. The
  log prints the spread of the exposures.
- Hazes in single held-out views come and go between runs. They dominate the mean floating alpha, so look at the
  median over the views too.

## Tried and not adopted

SSIM differences are against the default of the same evaluation. "Textured captures" are the three of the eight
with the finest texture. Rows marked *removed* have no code any more.

| Tried | Result | Key number |
|---|---|---|
| Regularization every 8th iteration | rougher mesh | 5.65° against 5.30° at every 4th |
| Regularization from 15 % instead of 30 %; stopped at 70 % | no gain on one capture, some on the other; loses most of the flattening | 3.48° both, 8.93° against 9.62°; 3.53° against 2.35° |
| 4 views per regularized iteration, at Splatelier's weights | costs more than higher weights and does less | 5.33° in 21.4 s against 3.48° in 12.9 s |
| Normal weight times 4, MVS weight only times 2 | flat, but drifts off the measured depth | MVS agreement 44.3 % against 51.5 % |
| MVS weight doubled once more (8.0) | helps one of two captures | agreement 76.5 to 78.0 %; 46.9 % both |
| Both weights times 8, every 4th iteration | flatter, but covers fewer of the flat areas on one capture | plane coverage 39.8 % against 45.5 % |
| MVS truncation 0.04 | better on one capture, worse on the other | +3.1 and -1.1 points of agreement |
| Near plane 0.05 | splats close to a camera are no longer trained away | floating alpha 8.01e-3 against 6.94e-3 |
| Least visited view for both terms (*removed*) | fewer unvisited views, but fine texture is lost | SSIM -0.002 to -0.005 on the textured captures |
| Alpha cut of the training draws at Splatelier's 4/255 instead of 1/256, with it (*removed*) | 25 % fewer floaters, 16 % faster, but fine texture is lost | SSIM -0.005 on the textured captures |
| The same cut, only until half of the run (*removed*) | part of the gain, part of the loss | floaters -17 %, SSIM -0.002 on the textured captures |
| The cut only for splats above 12 px (*removed*) | fewer floaters, still a loss on one capture | SSIM -0.0010 there |
| Least visited view for the free-space term only (*removed*) | the best candidate; still a small loss on one capture | floaters -24 %, SSIM -0.0011 there |
| The same with free-space weight 8 (*removed*) | fewer floaters, softer texture | floaters -32 %, SSIM -0.003 on one capture |
| Free-space term on all views of every draw | similar floaters, far slower | 19.2 s against 11.6 s without the term, on one capture |
| Iterations from the number of views, 6 per view (*removed*) | 40 % faster with half of the views, no gain with all | SSIM -0.005 with half of the views |
| Pixel-GS's gradient scaling: Gaussians near a camera count less when the densification picks what to grow (never merged) | fewer floaters on five of eight captures, more on one; slightly softer on two | floating alpha 9.34e-3 to 7.71e-3, but +37 % on one capture; SSIM -0.0011 and -0.0006; Tanks and Temples PSNR unchanged |
| Strict cap, a budget per event (*removed*) | the overshoot of the soft cap is useful: the prunes choose from more | SSIM 0.6591 to 0.6533 |
| Splatelier's SH background (*removed*) | the foreground already covers the far scene; the median of the floaters stays | training +81 %, PSNR +0.04 dB |
| Its learning rate times 10 at the start; its alpha loss in the fp16 backward (*removed*) | floaters unchanged; overflows, which led to the float pass the free-space term uses | floating alpha 9.4e-3 against 10.0e-3; up to 22 non-finite Gaussians per run |
| Pruning Gaussians beyond 6 or 3 times the scene scale, with that background (*removed*) | nearer Gaussians stand in for the far scene | SSIM 0.7027 to 0.6988 at 3 times |
| No seed points on the faces of the bounding box (`--no_sample_bbox_faces`) | no change | floating alpha 9.6e-3 against 10.0e-3 |

Tried for speed, with identical results: a 16-lane reduce-scatter in the backward (5.1 s per run instead of about 3.9 s);
its slots in device memory (7 % slower), 2 or 4 SIMD groups per threadgroup (4 %) or claiming a bucket ahead (1 %); a
smaller appearance record in the render (5 % slower); a radix scatter that stages 2,048 keys (sort 1.37 s instead of
1.18 s); 4 or 16 px tiles or a search limit per tile in the regularizer (no faster).

In the tiles' lists: 64 or 128 threads for the lists of up to 256 splats, 32 or 64 for the longer ones (no faster). In the
backward: a masked `simd_sum` per splat instead of the four shuffles (30 % slower), a quad sum and two shuffles (no faster),
no sums for a splat without a valid pixel (1 % slower), no test for an empty row of pixels (0.7 % faster to 1.8 % slower).
In the step as a whole, measured with `InstantGSStepBenchTests` against the same kernels in turn: neighbouring passes merged
into one encoder (0.0 %), the gradients cleared beside the render (0.3 % either way), one barrier instead of two in the
render's reductions (0.1 to 0.3 % faster, within the noise). In the preprocess: one walk of the tiles instead of two. In the
optimizer: an early end for 32 Gaussians that no view sees, the SH direction kept per view, the SH degree as a constant (all
no faster), and the loop over the SH coefficients outside the one over the views without anything else (1 to 2 % slower).
