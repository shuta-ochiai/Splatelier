# How it works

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
  bundle adjustment then uses the matches. This needs [models that are not in the repository](development.md#wide-angle-loop-closure-models).
- **Depth and seed points**: multi-view stereo (plane sweep and SGM), coarse to fine: the whole depth range
  at 1/8 of the frame, then a narrow band around that depth at 1/2. With the experimental LiDAR switch on the Capture screen (off by default),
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
  measurement. See [VENDORED.md](../Vendor/MetalSplatter/VENDORED.md).

[PARITY.md](../Sources/Trainer/InstantGS/PARITY.md) compares the port with the original and lists what the app
changes, with measurements, and what was tried and not adopted.
