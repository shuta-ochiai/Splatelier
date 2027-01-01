# Acknowledgments and papers

## Software

Splatelier is built on [mlx-swift](https://github.com/ml-explore/mlx-swift) (MIT) and
[Slang](https://github.com/shader-slang/slang), and its viewer is a modified copy of
[MetalSplatter](https://github.com/scier/MetalSplatter) (MIT, see
[VENDORED.md](../Vendor/MetalSplatter/VENDORED.md)). Our changes to it are under the AGPL-3.0 like the rest of the app.

The app's trainer is a port of [InstantGS](https://github.com/jonggul2/InstantGS) by Jongyoon Kim and
Jungdam Won (Apache-2.0, [license text](../App/Splatelier/Licenses/InstantGS.txt)) from its Python, C++ and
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

## Main papers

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

## All papers whose methods Splatelier implements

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
