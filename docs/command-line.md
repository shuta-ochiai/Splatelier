# Mac command-line tool

The Swift package builds a command-line tool, `splatelier`.

```sh
make build                                                   # swift build
make test                                                    # package tests via xcodebuild
scripts/run-release.sh train-capture <dataset.valset> out.ply
```

Main commands (run `splatelier` without arguments for the full usage):

```text
train <colmap_scene_dir> <output.ply> [--<argument> ...]  train on a COLMAP scene (InstantGS's arguments)
eval | compare | render                                   evaluate on a COLMAP scene
train-capture <dataset.valset> <output.ply>               retrain an app capture as the app does
                                                          (MESH_OBJ=<path> also writes a mesh)
preparation-video <dataset.valset> <folder>               videos of what the app shows before training
processing-film record <dataset.valset> <folder>          keeps what a display of training and meshing gets;
processing-film draw <folder> <video.mp4>                 the video from it
view | capture | stats | cull                             viewer and PLY tools
view-cad <model.step> [splats.ply]                        place a STEP model over splats in a window
convert <in.ply> <out.ext> [shDegree]                     convert a PLY to compressed PLY, SPZ, .splat,
                                                          GLB, SOG or OpenUSD (.usda)
```

- A capture can be saved from the app as a `.valset` dataset and shared to the Mac.
- `train` runs InstantGS as upstream has it, on undistorted scenes (SIMPLE_PINHOLE or PINHOLE
  cameras); `train-capture` adds the app's changes, unless `TRAINER=instantgs` leaves them out.
- `EVAL_HOLDOUT=N` with `train-capture` holds out every Nth frame and logs PSNR.
- Train and measure with release builds. `scripts/run-release.sh` builds release, adds MLX's
  metallib and runs the tool.
- GPU tests and training need Xcode's toolchain (`xcodebuild`), not plain `swift test`, because of
  MLX's Metal shaders.
- The viewer commands (`view`, `capture`, `view-cad`) need
  `scripts/build-metalsplatter-metallib.sh [debug|release]` first.
- STEP import links a Rust static library, `native/stepmesh` (built on
  [cadmpeg](https://github.com/cadmpeg/cadmpeg), Apache-2.0). Build its `StepMesh.xcframework` once
  with `scripts/build-stepmesh.sh` before building the package or the app; it needs Rust 1.97.1 with
  the `aarch64-apple-ios` and `aarch64-apple-ios-sim` targets.
