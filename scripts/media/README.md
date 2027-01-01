# App animations

The two animations the app plays are rendered by the scripts here. The videos themselves are
checked in under `App/Splatelier/`, so you only need this to change them. The video at the top of the
main README is built here too (see [README video](#readme-video)).

| Video | Script | Used by |
|---|---|---|
| `App/Splatelier/launch.mp4` (4.1 s, 1080×1920) | `render_launch.py` | `LaunchVideoView`, played after the OS launch screen; a tap skips it once the app is ready |
| `App/Splatelier/Guides/guide_*.mp4` (6–8 s loops, 1080×1080; `guide_*_ja.mp4` in Japanese) | `render_guides.py` | `GuideClipView`, capture tips on the Capture screen: fixed-order sets of clips, a set picked at random, a tap pauses, a swipe to the left goes to the next clip and a swipe to the right to the previous one |

## Rebuild

```
pip install numpy pillow     # and have ffmpeg installed
scripts/media/build_media.sh [launch|guides|all]
```

`build_media.sh` fetches the fonts (`fetch_fonts.sh`, into the git-ignored `scripts/media/fonts/`),
renders the frames into a temporary directory and encodes them (H.264, no audio, BT.709). If you
add or remove a clip, also run `cd App && xcodegen generate`.

Each renderer also writes single frames for a quick look:

```
python3 scripts/media/render_launch.py /tmp/out --only 240          # frame 240 of the launch video
python3 scripts/media/render_guides.py /tmp/out slow --only 2.5     # the guide frame at 2.5 s
python3 scripts/media/render_guides.py /tmp/out slow --lang ja --only 2.5   # the same in Japanese
```

## Launch video

- The background is `#161B46`, the same color as `LaunchBackground` in the asset catalog, so the
  OS launch screen turns into the video without a visible jump. Change both together.
- `--slow` stretches time (default 1.4, which makes the brush slower), `--no-title` leaves the
  "Splatelier" wordmark out. The wordmark's size and position are `TITLE_SIZE` and `TITLE_CY`.

## Capture guides

Eight scenes: `slow`, `turn`, `angles`, `pivot`, `loop`, `light`, `subjects`, `cool` (the last one is about the phone, not the shot: close other apps, unplug the charger, take the case off, so training does not slow down from heat). The title and
captions are drawn into the frames, so each scene is rendered twice: `guide_<scene>.mp4` in English
and `guide_<scene>_ja.mp4` in Japanese (`--lang ja`, the strings are in `JA` in `render_guides.py`).
`GuideSequence.url(for:)` picks the Japanese clip when the app runs in Japanese. To add a scene, add a `scene_*` function and register it in `SCENES`, put its name into
a set in `GuideSequence.sets` (`App/Splatelier/GuideClipView.swift`) and add it to the loop in `build_media.sh`.

## README video

The video at the top of the main README (56.6 s, 1280×800): the launch animation, the capture screen filling
in, what the app shows while it works, sped up, the trained splats with the camera swinging along the scene, the mesh of the same capture on the way back
(in its colors, then in gray) and an end card. One command builds it from a capture's `.valset` folder, its
trained model and its mesh, all three as exported from the app:

```
scripts/media/build_readme_video.sh --capture <capture.valset> --model <model.ply> --mesh <mesh.obj> --out readme.mp4
```

It needs a Mac with Xcode. The capture scene draws the app's capture screen on an iPhone; when that screen changes,
change `app_screen` in `render_readme_video.py` too. The other pictures come from the command-line tool:
`live-mvs-replay` replays the capture screen's view, `processing-film` prepares, trains and meshes the capture again
and draws the app's view of it, `render-path` draws the splats and the mesh as the app's viewer
does. The script builds the tool with `scripts/run-release.sh` unless `SPLATELIER_CLI=<path>` names a built one.

- `--draft`: half the size and a third of the frames, for a quick look.
- `--work <folder>` keeps the rendered pictures (otherwise they go to a temporary folder). With it,
  `--only launch|capture|process|splats|mesh|end` renders that scene again and puts the whole video together; without
  it, `--only` writes that scene alone.
- `--processing <folder>`: what `processing-film record` kept of the capture (about 500 MB), to skip that step. With
  `WIDE_LOOP_MODELS=<folder with the FlexGlue models>` in the environment, the recording shows the wide-angle matching.
- `--config <config.json>`: what changes per scene. `readme_video.json` holds every setting and its default; a
  config names only those that differ, as `readme_video_camellia.json` does for a camellia in a hedge:
  - `capture.first`, `capture.keyframes`: the stretch of the capture that is replayed. Each keyframe is shown
    for `seconds.keyframe`.
  - `swing.keys`: the cameras the swing goes through, two or more, each `{"eye": [x, y, z], "target": [x, y, z]}`
    in the capture's world (metres, Y up) or `{"camera": <n>}`, the n-th training camera. Without them the script
    picks two training cameras: level, well back from the subject and a good step apart. They are read from
    `<model>.cams.json` (or `--cameras`) if there is one, otherwise from the capture.
  - `swing.horizontal_fov`, `seconds`, `captions`, and `max_megabytes`, under which the video is compressed.

GitHub plays a `<video>` in a README only from its own `user-attachments` addresses, so the file is not checked
in. To replace the video, open the main README in GitHub's web editor, drop the new file into the text, copy the
`https://github.com/user-attachments/assets/...` address GitHub inserts into the `src` of the existing `<video>`
tag, and remove the inserted line. GitHub takes videos of up to 10 MB on a free plan.

## Fonts

Instrument Serif (the logo's typeface), Lora and Noto Sans JP, all SIL Open Font License 1.1. The
license texts are fetched next to the fonts. They are credited in [docs/references.md](../../docs/references.md). The README video also draws
text with Helvetica and SF Mono, which it reads from macOS.
