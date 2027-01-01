<p align="center">
  <img alt="Splatelier" src=".github/assets/header-light.png" width="100%">
</p>

<p align="center">
  <a href="LICENSE"><img alt="License: AGPL-3.0" src="https://img.shields.io/badge/license-AGPL--3.0-blue"></a>
  <a href="https://github.com/shuta-ochiai/Splatelier/tags"><img alt="Version" src="https://img.shields.io/github/v/tag/shuta-ochiai/Splatelier?label=version"></a>
  <img alt="Platform: iOS 18+" src="https://img.shields.io/badge/platform-iOS%2018%2B-blue">
  <img alt="Swift 6.0" src="https://img.shields.io/badge/Swift-6.0-orange?logo=swift&logoColor=white">
</p>

<div align="center">
  <video src="https://github.com/user-attachments/assets/dbe89a1d-8d6c-4d13-8a25-ed6a3f979690" width="100%"></video>
</div>

<p align="center">
  <a href="https://shuta-ochiai.github.io/Splatelier/"><b>Project page</b></a>: scenes trained on an iPhone that you can orbit in the browser, and short clips of capture and editing.
</p>

**Capture, train and view 3D Gaussian Splats entirely on your iPhone.**

Splatelier (from *splat* + *atelier*) turns a short walk around an object or a room into a 3D
Gaussian Splatting scene. Capture, camera pose refinement, training and viewing all run on the
device: no server, no upload, no desktop GPU.

Under the hood, the app trains with a port of [InstantGS](https://github.com/jonggul2/InstantGS) to Swift
and Metal, in about a minute on an iPhone 16 Pro. Bundle adjustment, multi-view stereo and meshing are
written in Swift on [MLX-Swift](https://github.com/ml-explore/mlx-swift) with kernels in
[Slang](https://github.com/shader-slang/slang) compiled to Metal.

> **Status:** early release. The app is built from source with Xcode and is not on the App Store.
> Expect rough edges, and expect settings and file formats to change.

## Features

- **Guided capture**: ARKit images and poses for about two minutes of walking, a live preview that shows
  which parts of the scene are covered, and motion-blurred frames left out of training. Before training,
  the app shows how many frames pass the check, and the capture's cameras and points in 3D while it prepares
  them.
- **On-device training**: bundle adjustment refines the ARKit poses and the lens, multi-view stereo
  provides depth maps and dense seed points, and the Gaussians are trained on the iPhone's GPU while a
  preview shows the model. Differences in exposure and white balance between the photos are evened out,
  haze is removed from the finished model, and training slows down when the device gets hot.
- **Mesh**: every trained scene also becomes a vertex-colored mesh, as fine as one pixel of the depth maps.
- **Built-in viewer**: orbit the result, choose the layers to show, measure distances, grade the
  colors, crop the splats with a box, sphere or lasso, and select and delete floaters. The Library
  lists your captures and opens `.ply`, `.splat` and `.spz` files you import; Orient stands a model
  that comes in on its side upright with quarter turns.
- **CAD models**: import a STEP model into a capture and place it by hand: drag it (it settles on
  floors and tables), turn it with its rings, a two-finger twist or quarter-turn buttons.
- **Export**: share the splats as a standard 3DGS PLY, compressed PLY, SPZ, `.splat`, glTF (GLB), SOG
  or OpenUSD (`.usda`), and the mesh (OBJ) generated from the trained scene.
- **English and Japanese**: the app follows the language of the device.
- **Mac tools**: retrain a capture from the app on a Mac, train and evaluate on COLMAP scenes, and
  convert PLY files from the command line.

## Requirements

- An iPhone or iPad with iOS 18 or later. ARKit capture and training need a real device, and
  training needs an A14 chip or newer (iPhone 12, iPad Air 4th generation and later), whose GPU has
  the SIMD group operations the training kernels use. LiDAR is not required; on devices that have
  it, an experimental switch on the Capture screen records LiDAR depth as well and uses it for the
  seed points (off by default).
- An Apple Silicon Mac with macOS 15 or later and Xcode 16 (iOS 18 SDK) to build the app.
- An Apple account added to Xcode as a development team, to sign the app.

## Install the app

1. Clone the repository and make your signing settings file:

   ```sh
   git clone https://github.com/shuta-ochiai/Splatelier.git
   cd Splatelier
   cp App/Config/Local.xcconfig.example App/Config/Local.xcconfig
   ```

2. In `App/Config/Local.xcconfig`, set `DEVELOPMENT_TEAM` to your team ID (shown in *Xcode →
   Settings → Accounts*) and `PRODUCT_BUNDLE_IDENTIFIER` to a bundle identifier your account can
   use. The file is ignored by git and survives regenerating the project, so the team and bundle
   identifier stay out of the repository. Then open `App/Splatelier.xcodeproj`.
3. Turn on Developer Mode on the device (*Settings → Privacy & Security → Developer Mode*).
4. Select the **Splatelier** scheme and your device, and run. The scheme builds in Release, because
   training in Debug is much slower.

The **Splatelier** scheme builds the app with every feature. The **Splatelier App Store** scheme
builds the version for the App Store (the `AppStore` configuration, with the `APP_STORE` flag): it
stops at the trained splats, with no mesh after training and no CAD models in the viewer, and
leaves out the experimental LiDAR depth, the wide-angle loop closure (its models are not bundled),
validation datasets and the information that is there for development
(`App/Splatelier/AppFeatures.swift`). Archive with that scheme for an App Store upload.

On iPhone the app is portrait only. On iPad it takes every orientation and any window size, as
iPadOS requires; columns of cards and buttons stay at a readable width in a wide window.

## Using the app

1. In the **Capture** tab, tap **Start capture** and walk slowly around the subject. Keep it in view
   and cover it from several heights.
2. Tap **Stop**. The same screen now shows the capture; tap **Start training**. Progress and a preview
   of the model appear in place.
3. When training finishes, a mesh is generated automatically and the result opens in the viewer.
   From there you can **Share** the files, or tap **Hint** for the controls. Trained models are
   listed in the **Library** tab and in the Files app.

Tips: even lighting and a textured subject give the best results. Shiny, transparent and plain
white surfaces are hard to reconstruct.

## Mac command-line tool

The Swift package also builds a command-line tool, `splatelier`.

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

## Development

### Editing the Xcode project

The Xcode project is generated from `App/project.yml` with [XcodeGen](https://github.com/yonaskolb/XcodeGen)
and checked in. Make project changes in `project.yml` and run `cd App && xcodegen generate`. Anything
set only in the `.xcodeproj` is lost on regeneration.

### Slang kernels

```sh
./scripts/install_slang.sh
./scripts/compile_slang.sh          # regenerate
./scripts/compile_slang.sh --check  # check that the checked-in output is current
```

The generated `.metal` and `.refl.json` files are checked in under `Sources/Trainer/Resources/Slang`,
so Slang is only needed to edit `.slang` kernels. Generation is deterministic, so comment-only edits
leave them unchanged.

### Animations

The launch animation and the capture-guide clips are rendered by `scripts/media/`
(`scripts/media/build_media.sh`; see its [README](scripts/media/README.md)). The videos are checked
in, so this is only needed to change them.

### Wide-angle loop closure models

The wide-angle loop closure runs FlexGlue's descriptor and transformer as Core ML models
and its correspondence head in MLX. The models are not in the repository (about 230 MB, and the
descriptor is a DINOv3 backbone under the [DINOv3 License](App/Splatelier/Licenses/DINOv3.txt)).
Export them once with `python scripts/flexglue/export_models.py` (needs torch, coremltools,
safetensors and `pip install git+https://github.com/cvg/FlexGlue`); they go to `App/FlexGlueModels/`,
which the app build compiles and bundles when present. The app then closes these loops in every
capture, and BA also measures tracks across wide view angles itself and solves again with them; without
the models it builds and runs without both. For `train-capture`, pass the folder as `WIDE_LOOP_MODELS=App/FlexGlueModels`.

For a build that is distributed, put a Core ML model key as `App/FlexGlueModels/flexglue.mlmodelkey`
(create it in Xcode: open one of the models, Utilities → Encryption Key → Create, with the app's
team): the models are then bundled encrypted, as the DINOv3 License asks not to invite reverse
engineering. An encrypted model fetches its key from Apple the first time it loads, so the first
run needs a network connection. Keep the key out of the repository (the folder
is ignored).

### Versions

The release version is `Splatelier.version` (`Sources/Trainer/Splatelier.swift`) and
`MARKETING_VERSION` in `App/Config/Version.xcconfig`; `scripts/version.sh set 0.8.0` writes both. The
app's build number is the number of commits up to the commit built, so every upload to App Store
Connect has a higher one; the app build writes it and the commit into the Info.plist. A trained PLY
names the version that wrote it in a header comment, and in the app the build and commit too:
`comment splatelier: written by Splatelier 0.8.0 (build 412, 1a2b3c4d5e6f)`.

### Continuous integration

CI builds the package and the iOS app, and checks that the generated Metal kernels match their Slang
sources and that the version is the same in the package, the app and the release tag. It does not
run the tests, because most of them need a Metal GPU: run `make test` locally.

### How it works

- **Frame selection**: frames whose recorded camera motion would blur them by more than 3 px over the
  exposure are left out (for datasets without the motion, an image-based blur test), and so are badly
  exposed ones.
- **Poses and lens**: bundle adjustment over ORB and ARKit feature tracks, with loop closures between
  frames that see the same ARKit feature points. The cameras are held to ARKit's frame-to-frame motion
  more than to its absolute poses, which its own loop closure can bend. A last bundle adjustment also
  solves the lens: one focal scale and the radial distortion for all frames, and the principal point of
  each frame, which the image stabilization shifts. Captures with few corners (a small object on a plain
  surface) are searched for fainter ones.
- **Wide-angle loop closure**: frames that see the same place from directions 45° or more apart (the two
  faces of a sign, the start and end of an orbit) are matched with
  [FlexGlue](https://github.com/cvg/FlexGlue) on the Neural Engine. A pose graph closes those loops, and
  bundle adjustment then uses the matches. This needs the models described above.
- **Depth and seed points**: multi-view stereo (plane sweep and SGM), coarse to fine: the whole depth range
  at 1/8 of the frame, then a narrow band around that depth at 1/2. With the experimental LiDAR switch,
  LiDAR depth joins the seed points.
- **Training**: a port of [InstantGS](https://github.com/jonggul2/InstantGS) with its schedule of 1000
  iterations, from a quarter of the resolution to all of it, its densification and its spherical harmonics
  of degree 3. The app adds:
  - terms that hold the surface to the multi-view stereo depth, keep its normals consistent and, from 60 %
    of the iterations on, compare patches of it between neighbouring photos;
  - a term that thins out Gaussians floating in front of the measured surface;
  - an exposure and white balance gain per frame;
  - a soft cap on the number of Gaussians, a near plane of 1 cm, and pauses when the device gets hot.
- **Finish**: the model gets black and white levels and a gentle S curve from the capture's own photos. It
  is saved without its haze: soft Gaussians in the open that no depth map confirms and that hardly show in
  the photos, but veil the views between them.
- **Output**: a standard 3DGS PLY (SH degree 3, black background), and a mesh: the depth of the Gaussians'
  surface is fused into a TSDF with voxels of one depth pixel (two where memory is short), extracted with
  Marching Cubes and simplified where it is flat and evenly colored. Models from earlier versions still
  open.
- **Viewer**: [MetalSplatter](https://github.com/scier/MetalSplatter) with local patches: blending that
  matches training, stochastic transparency while the camera moves, a mesh overlay and distance
  measurement. See [VENDORED.md](Vendor/MetalSplatter/VENDORED.md).

[PARITY.md](Sources/Trainer/InstantGS/PARITY.md) compares the port with the original and lists what the app
changes, with measurements, and what was tried and not adopted.

### Repository layout

```text
App/                       iOS app; project.yml is the source of truth
Sources/Trainer/           the InstantGS port (InstantGS/), renderer, BA and MVS, meshing, PLY I/O
Sources/Capture/           ARKit capture, training from captures, .valset storage
Sources/SplatViewerKit/    SwiftUI + MetalKit viewer
Sources/CLI/               command-line tool
native/stepmesh/           Rust library that converts STEP to USDZ (cadmpeg) for STEP import
scripts/                   build, release and animation scripts (scripts/media/ renders the animations)
slang/                     Slang kernel sources
Vendor/MetalSplatter/      vendored MetalSplatter with local patches
Tests/                     unit and GPU tests
```

## Acknowledgments

Splatelier is built on [mlx-swift](https://github.com/ml-explore/mlx-swift) (MIT) and
[Slang](https://github.com/shader-slang/slang), and its viewer is a modified copy of
[MetalSplatter](https://github.com/scier/MetalSplatter) (MIT, see
[VENDORED.md](Vendor/MetalSplatter/VENDORED.md)). Our changes to it are under the AGPL-3.0 like the rest of the app.

The app's trainer is a port of [InstantGS](https://github.com/jonggul2/InstantGS) by Jongyoon Kim and
Jungdam Won (Apache-2.0, [license text](App/Splatelier/Licenses/InstantGS.txt)) from its Python, C++ and
CUDA code to Swift and Metal, with changes for the app.

The wide-angle loop closure runs the models of [FlexGlue](https://github.com/cvg/FlexGlue)
(MIT; its descriptor backbone is [DINOv3](https://github.com/facebookresearch/dinov3) ConvNeXt-B under
the DINOv3 License): its transformer is exported in a layout for the Neural Engine and its
correspondence head is ported to MLX, both from FlexGlue's code.

We referred to the code of these projects while writing our own:

- [gsplat](https://github.com/nerfstudio-project/gsplat) (Apache-2.0): the numerical reference for
  the evaluation renderer (projection, rasterizer, spherical harmonics) and the PLY layout
- [VkSplat](https://github.com/harry7557558/vksplat) (Apache-2.0): the 32-bit tile and depth sort key
- [libSGM](https://github.com/fixstars/libSGM) (Apache-2.0): splitting SGM aggregation across a SIMD
  group, and the ratio of the default penalties
- [COLMAP](https://github.com/colmap/colmap) (BSD-3-Clause): the radial distortion model, and the
  binary reconstruction format
- [SuperSplat](https://github.com/playcanvas/supersplat) and the
  [PlayCanvas Engine](https://github.com/playcanvas/engine) (MIT): stochastic transparency in the
  viewer
- [splat-transform](https://github.com/playcanvas/splat-transform) (MIT): the compressed PLY, SOG
  and glTF (KHR_gaussian_splatting) export layouts, and the codebook quantization and Morton order
  used by them
- [ml-ane-transformers](https://github.com/apple/ml-ane-transformers): the channels-first layout and
  per-head attention of transformers for the Neural Engine

The animations in the app (`scripts/media/`) are drawn with these fonts, all under the SIL Open Font
License 1.1: [Instrument Serif](https://github.com/Instrument/instrument-serif),
[Lora](https://github.com/cyrealtype/Lora-Cyrillic) and
[Noto Sans JP](https://github.com/notofonts/noto-cjk).

Main papers:

- [3D Gaussian Splatting for Real-Time Radiance Field Rendering](https://arxiv.org/abs/2308.04079)
- [InstantGS: Redesigning 3D Gaussian Splatting for Subsecond Training](https://arxiv.org/abs/2612.29510):
  the app's trainer
- [PocketGS: On-Device Training of 3D Gaussian Splatting for High Perceptual Modeling](https://arxiv.org/abs/2601.17354):
  frame selection, bundle adjustment and multi-view stereo before the training
- [PPISP: Physically-Plausible Compensation and Control of Photometric Variations in Radiance Field Reconstruction](https://arxiv.org/abs/2601.18336)
  ([code](https://github.com/nv-tlabs/ppisp), Apache-2.0): per-frame exposure and white balance gain
- [Geometry-Grounded Gaussian Splatting](https://arxiv.org/abs/2601.17835): the surface of the Gaussians, and
  its comparison between photos during training
- [Semi-Global Matching](https://doi.org/10.1109/TPAMI.2007.1166) and Mobile3DRecon (ISMAR 2020):
  multi-view stereo
- [Bundle Adjustment — A Modern Synthesis](https://doi.org/10.1007/3-540-44480-7_21)
- [FlexGlue: Sparse-to-Dense Feature Matching and Visual Disambiguation](https://arxiv.org/abs/2610.32976):
  wide-angle loop closure

<details>
<summary>All papers whose methods Splatelier implements</summary>

| Method | Paper |
|---|---|
| 3D Gaussian Splatting | Kerbl et al. 2023, ACM TOG 42(4) |
| EWA splatting (viewer's 2D covariance) | Zwicker et al. 2001, IEEE Visualization |
| SteadySplats (viewer's temporal accumulation while moving) | Windisch et al. 2026, arXiv 2610.05576 |
| InstantGS (the app's trainer) | Kim & Won 2026, arXiv 2612.29510 |
| PocketGS (preparation before the training) | arXiv 2601.17354 |
| Mobile3DRecon | Yang et al. 2020, ISMAR |
| PPISP (exposure and white balance part) | arXiv 2601.18336 |
| Space-sweep multi-view matching | Collins 1996 |
| Semi-Global Matching | Hirschmüller 2005, 2008 |
| Census transform | Zabih & Woodfill 1994; Fife & Archibald 2013 |
| Stereo confidence measures | Hu & Mordohai 2012 |
| Bundle adjustment | Triggs et al. 2000; Solà et al. 2018 |
| Square-root bundle adjustment (point elimination by QR) | Demmel et al. 2021, CVPR |
| Shifted CholeskyQR | Fukaya et al. 2020, SIAM J. Sci. Comput. |
| FAST, BRIEF, ORB | Rosten & Drummond 2006; Calonder et al. 2010; Rublee et al. 2011 |
| Ratio test | Lowe 2004 |
| Similarity transform alignment | Umeyama 1991 |
| FlexGlue (wide-angle loop closure) | Lindenberger et al. 2026, arXiv 2610.32976 |
| DINOv3 (FlexGlue's descriptor backbone) | Siméoni et al. 2025, arXiv 2508.10104 |
| 1.5-entmax (FlexGlue's correspondence readout) | Peters et al. 2019, ACL |
| Transformers on the Apple Neural Engine | Apple Machine Learning Research 2022 |
| Pose graph optimization | Grisetti et al. 2010, IEEE ITS Magazine |
| RANSAC | Fischler & Bolles 1981 |
| Sampson error | Sampson 1982 |
| TSDF fusion | Curless & Levoy 1996 |
| Surfel fusion | Keller et al. 2013, 3DV |
| Marching Cubes | Lorensen & Cline 1987 |
| Quadric error metrics (mesh simplification) | Garland & Heckbert 1997, SIGGRAPH |
| Gaussian Opacity Fields | Yu et al. 2024, ACM TOG 43(6) |
| Sorted Opacity Fields | Radl et al. 2025, SIGGRAPH Asia |
| Geometry-Grounded Gaussian Splatting | Zhang et al. 2026, arXiv 2601.17835 |
| PGSR (patch comparison between photos, through the paper above) | Chen et al. 2024 |
| SSIM | Wang et al. 2004 |
| Spherical harmonics constants | Sloan 2008 |
| Closed-form 3×3 eigenvalues | Smith 1961 |
| Blur metric (edge width) | Marziliano et al. 2002 |

</details>

## License

From v0.8.0 on, Splatelier is licensed under the [GNU Affero General Public License v3.0](LICENSE)
(AGPL-3.0-only): you may use, change and share it, also commercially, but whoever you give the app or a
modified version to, or let use a modified version over a network, must be able to get its complete source
under the same license.

**Commercial license**: if you want to use the code in a product without these terms, for example in a
closed-source app, please write to [splatelierdgs@gmail.com](mailto:splatelierdgs@gmail.com).

Models, meshes and videos you make with Splatelier are yours; the license does not cover them.

v0.7.0 and earlier, and the code published up to pull request #100, stay available under the Apache License
2.0. Third-party components keep their own licenses, and files that contain ported code name both licenses
in their first line. Files without such a line are under the AGPL-3.0, except in `Vendor/`; generated kernels
follow their Slang source. See [CONTRIBUTING.md](CONTRIBUTING.md) before you send a pull request.
