# Development

## Repository layout

```text
App/                       iOS app; project.yml is the source of truth
Sources/Trainer/           the InstantGS port (InstantGS/), renderer, BA and MVS, meshing, PLY I/O
Sources/Capture/           ARKit capture, training from captures, .valset storage
Sources/SplatViewerKit/    SwiftUI + MetalKit viewer
Sources/CLI/               command-line tool
native/stepmesh/           Rust library that converts STEP to USDZ (cadmpeg) for STEP import
docs/                      how it works, development, command line, references
scripts/                   build, release and animation scripts (scripts/media/ renders the animations)
slang/                     Slang kernel sources
Vendor/MetalSplatter/      vendored MetalSplatter with local patches
Tests/                     unit and GPU tests
```

## App configurations

The **Splatelier** scheme builds the app with every feature, in Release, because training in Debug is much
slower. Training needs an A14 chip or newer, whose GPU has the SIMD group operations the kernels use.

The **Splatelier App Store** scheme builds the version for the App Store (the `AppStore` configuration, with the `APP_STORE` flag): it
stops at the trained splats, with no mesh after training and no CAD models in the viewer, and
leaves out the experimental LiDAR depth, the wide-angle loop closure (its models are not bundled),
validation datasets and the information that is there for development
(`App/Splatelier/AppFeatures.swift`). Archive with that scheme for an App Store upload.

On iPhone the app is portrait only. On iPad it takes every orientation and any window size, as
iPadOS requires; columns of cards and buttons stay at a readable width in a wide window.

## Editing the Xcode project

The Xcode project is generated from `App/project.yml` with [XcodeGen](https://github.com/yonaskolb/XcodeGen)
and checked in. Make project changes in `project.yml` and run `cd App && xcodegen generate`. Anything
set only in the `.xcodeproj` is lost on regeneration.

## Slang kernels

```sh
./scripts/install_slang.sh
./scripts/compile_slang.sh          # regenerate
./scripts/compile_slang.sh --check  # check that the checked-in output is current
```

The generated `.metal` and `.refl.json` files are checked in under `Sources/Trainer/Resources/Slang`,
so Slang is only needed to edit `.slang` kernels. Generation is deterministic, so comment-only edits
leave them unchanged.

## Animations

The launch animation and the capture-guide clips are rendered by `scripts/media/`
(`scripts/media/build_media.sh`; see its [README](../scripts/media/README.md)). The videos are checked
in, so this is only needed to change them.

## Wide-angle loop closure models

The wide-angle loop closure runs FlexGlue's descriptor and transformer as Core ML models
and its correspondence head in MLX. The models are not in the repository (about 230 MB, and the
descriptor is a DINOv3 backbone under the [DINOv3 License](../App/Splatelier/Licenses/DINOv3.txt)).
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

## Versions

The release version is `Splatelier.version` (`Sources/Trainer/Splatelier.swift`) and
`MARKETING_VERSION` in `App/Config/Version.xcconfig`; `scripts/version.sh set 0.8.0` writes both. The
app's build number is the number of commits up to the commit built, so every upload to App Store
Connect has a higher one; the app build writes it and the commit into the Info.plist. A trained PLY
names the version that wrote it in a header comment, and in the app the build and commit too:
`comment splatelier: written by Splatelier 0.8.0 (build 412, 1a2b3c4d5e6f)`.

## Continuous integration

CI builds the package and the iOS app, and checks that the generated Metal kernels match their Slang
sources and that the version is the same in the package, the app and the release tag. It does not
run the tests, because most of them need a Metal GPU: run `make test` locally.
