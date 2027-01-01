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
  <video src="https://github.com/user-attachments/assets/fc9a70f2-ca24-40ad-ab95-9746aa626d2f" width="100%"></video>
</div>

<p align="center">
  <a href="https://shuta-ochiai.github.io/Splatelier/"><b>Project page</b></a>: scenes trained on an iPhone that you can orbit in the browser, and short clips of capture and editing.
</p>

**Capture, train and view 3D Gaussian Splats entirely on your iPhone.**

Splatelier (from *splat* + *atelier*) turns a short walk around an object or a room into a 3D Gaussian
Splatting scene and a mesh. Everything runs on the device, with no server and no upload; the training takes
about a minute on an iPhone 16 Pro.

> **Status:** early release, built from source with Xcode and not on the App Store. Settings and file
> formats may change.

## Features

- **Guided capture**: a live preview shows which parts of the scene are covered, and blurred frames are left out.
- **On-device training**: refined camera poses, multi-view stereo depth and the Gaussians, all on the iPhone's
  GPU, while a moving 3D view follows the work.
- **Mesh**: a vertex-colored mesh of every trained scene.
- **Viewer and editing**: orbit, measure, grade the colors, crop, and remove floaters. Opens `.ply`, `.splat`
  and `.spz` files too, and places STEP CAD models in a scene.
- **Export**: PLY, compressed PLY, SPZ, `.splat`, GLB, SOG or OpenUSD, and the mesh as OBJ.
- **Mac tools**: retrain, evaluate and convert from the [command line](docs/command-line.md).

## Requirements

- An iPhone or iPad with iOS 18 and an A14 chip or newer (iPhone 12, iPad Air 4th generation and later). LiDAR
  is not needed.
- An Apple Silicon Mac with macOS 15 and Xcode 16, and an Apple account to sign the app.

## Install

1. Clone the repository and make your signing settings file:

   ```sh
   git clone https://github.com/shuta-ochiai/Splatelier.git
   cd Splatelier
   cp App/Config/Local.xcconfig.example App/Config/Local.xcconfig
   ```

2. In `App/Config/Local.xcconfig`, set `DEVELOPMENT_TEAM` (*Xcode → Settings → Accounts*) and a
   `PRODUCT_BUNDLE_IDENTIFIER` of your own. Git ignores the file.
3. Build the STEP importer once with `scripts/build-stepmesh.sh` (needs Rust; see
   [docs/command-line.md](docs/command-line.md)).
4. Turn on Developer Mode on the device (*Settings → Privacy & Security*).
5. Open `App/Splatelier.xcodeproj`, select the **Splatelier** scheme and your device, and run.

Matching photos across wide angles needs models that are not in the repository: see
[docs/development.md](docs/development.md#wide-angle-loop-closure-models). The app works without them.

## Use

1. In **Capture**, tap **Start capture** and walk slowly around the subject, at several heights.
2. Tap **Stop**, then **Start training**.
3. The result opens in the viewer. **Share** exports it, **Hint** shows the controls, and the **Library** keeps
   your models.

Even lighting and a textured subject work best. Shiny, transparent and plain white surfaces are hard.

## More

- [How it works](docs/how-it-works.md): from the frames to the finished model and mesh
- [Development](docs/development.md): project, kernels, versions, CI and repository layout
- [Command-line tool](docs/command-line.md)
- [PARITY.md](Sources/Trainer/InstantGS/PARITY.md): how the trainer differs from the original InstantGS

## Acknowledgments

The trainer is a port of [InstantGS](https://github.com/jonggul2/InstantGS) by Jongyoon Kim and Jungdam Won
(Apache-2.0) to Swift and Metal. Splatelier is built on [MLX-Swift](https://github.com/ml-explore/mlx-swift) and
[Slang](https://github.com/shader-slang/slang), its viewer on [MetalSplatter](https://github.com/scier/MetalSplatter),
and it matches wide angles with [FlexGlue](https://github.com/cvg/FlexGlue). All projects and papers it draws on:
[docs/references.md](docs/references.md).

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
