#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""The video at the top of the README, from a capture, its trained splats and its mesh.

  launch  : the end of the launch animation (render_launch.py)
  capture : the capture screen in a phone frame, filling in with splats (the CLI's live-mvs-replay)
  process : what the app shows while it works: cameras and points, the splats in training, the mesh (the CLI's processing-film)
  splats  : the trained splats, the camera swinging along the scene (the CLI's render-path)
  mesh    : back along the same path, the mesh in its colors, then in gray (render-path)
  end     : logo, tagline and address

usage: python3 render_readme_video.py --cli CLI --capture C.valset --model M.ply --mesh M.obj --out V.mp4
       [--config C.json] [--cameras M.cams.json] [--processing DIR] [--work DIR] [--only SCENE] [--draft]
Run it through build_readme_video.sh, which checks what it needs.
"""
import argparse, json, math, os, re, shutil, subprocess, sys, tempfile
from functools import lru_cache
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
SCENES = ["launch", "capture", "process", "splats", "mesh", "end"]
W, H = 1280, 800                         # the layout; --draft draws it at half the size
BG = (22, 27, 70)                        # launch-screen colour #161B46
DARK = (22, 22, 46)                      # behind the mesh, and the caption pills
LAV = (198, 187, 255); WHITE = (255, 255, 255); URL = (169, 171, 229)
RIM = (74, 77, 92)                       # the phone's edge
# The capture screen, as the app draws it on a 402x874 pt iPhone (measured from the same SwiftUI layout in the
# iOS 27 simulator): positions in points, colours as they come out on the screen.
SCREEN = (402, 874); PX = 3              # drawn at 3 pixels per point, like the phone, then scaled down
PHONE_X, PHONE_TOP, PHONE_BOTTOM = 890, 30, 770
RED = (255, 66, 69); ACCENT = (219, 194, 255)
SYMBOLS = {"cell": ("cellularbars", "semibold", (277, 26, 296.7, 39.7)),
           "wifi": ("wifi", "semibold", (306, 25.7, 324.7, 39.3)),
           "battery": ("battery.100percent", "regular", (333, 25.3, 362, 39)),
           "stop": ("stop.circle.fill", "regular", (170.7, 725.7, 187.3, 742.3)),
           "capture": ("camera.viewfinder", "medium", (147, 804, 169.3, 826.3)),
           "library": ("square.stack.3d.up.fill", "medium", (232.3, 802.3, 255.3, 827))}
# The text is the system's, as are the captions (macOS has the files).
SYSTEM = "/System/Library/Fonts/SFNS.ttf"
HELVETICA = "/System/Library/Fonts/Helvetica.ttc"
MONO = "/System/Library/Fonts/SFNSMono.ttf"


def fail(message):
    sys.exit(f"render_readme_video: {message}")


def smooth(x):
    x = min(1.0, max(0.0, x))
    return x * x * (3 - 2 * x)


# ---- configuration -------------------------------------------------------
def merged(base, over, where=""):
    """`over` laid over `base`; a name `base` does not have is a mistake."""
    out = dict(base)
    for k, v in over.items():
        if k not in base:
            fail(f"unknown setting {where}{k} in the config (known: {', '.join(base)})")
        out[k] = merged(base[k], v, f"{where}{k}.") if isinstance(base[k], dict) else v
    return out


def load_config(path):
    with open(os.path.join(HERE, "readme_video.json")) as f:
        config = json.load(f)
    if path:
        try:
            with open(path) as f:
                config = merged(config, json.load(f))
        except (OSError, ValueError) as e:
            fail(f"cannot read the config {path}: {e}")
    return config


# ---- cameras -------------------------------------------------------------
def training_cameras(capture, model, cameras):
    """Training cameras in time order: the model's cams.json, or else the poses in the capture."""
    for path in [cameras] if cameras else [os.path.splitext(p)[0] + ".cams.json" for p in (model, capture)]:
        if os.path.exists(path):
            with open(path) as f:
                entries = json.load(f)
            break
        if cameras:
            fail(f"no such file: {path}")
    else:
        with open(os.path.join(capture, "manifest.json")) as f:
            entries = json.load(f)["frames"]
    entries.sort(key=lambda e: e["timestamp"])
    m = np.array([e["viewmat"] for e in entries], float).reshape(-1, 4, 4)
    eyes = -np.einsum("nji,nj->ni", m[:, :3, :3], m[:, :3, 3])
    return eyes, m[:, 2, :3]


def mesh_vertices(path):
    with open(path) as f:
        rows = [line.split(None, 4)[1:4] for line in f if line.startswith("v ")]
    if not rows:
        fail(f"no vertices in {path}")
    return np.array(rows, float)


def surface_depths(eyes, forwards, vertices):
    """Distance to the mesh along each camera's axis: the nearest vertices within 2 degrees of it (nan: none)."""
    v = vertices[:: max(1, len(vertices) // 60000)]
    out = np.full(len(eyes), np.nan)
    for i, (eye, forward) in enumerate(zip(eyes, forwards)):
        d = v - eye
        z = d @ forward
        near = (z > 0.05) & (np.linalg.norm(d - z[:, None] * forward, axis=1) < z * math.tan(math.radians(2)))
        if near.sum() >= 3:
            out[i] = np.percentile(z[near], 10)
    return out


def derived_keys(eyes, forwards, depths):
    """Two training cameras to swing between: level, well back from what the capture looked at, both facing
    it, a good step apart, and with other training cameras near the way from one to the other."""
    ok = np.isfinite(depths)
    if ok.sum() < 2:
        fail("the mesh is not where the cameras look: is it of this capture? (or set swing.keys in the config)")
    points = eyes + forwards * np.nan_to_num(depths)[:, None]
    centre = np.median(points[ok], axis=0)
    reach = np.median(np.linalg.norm(points[ok] - centre, axis=1))
    usual = np.median(depths[ok])
    level = np.abs(np.degrees(np.arcsin(np.clip(forwards[:, 1], -1, 1)))) < 35
    good = np.where(ok & level & (np.linalg.norm(points - centre, axis=1) < 3 * reach + 1e-6))[0]
    if len(good) < 2:
        good = np.where(ok)[0]
    good = good[:: max(1, len(good) // 150)]
    yaw = np.arctan2(forwards[:, 0], -forwards[:, 2])
    best = None
    for a, i in enumerate(good):
        for j in good[a + 1:]:
            step = np.linalg.norm(eyes[i] - eyes[j]) / usual
            turn = abs(math.degrees((yaw[i] - yaw[j] + math.pi) % (2 * math.pi) - math.pi))
            middle = swing_camera([key_of(eyes[i], points[i]), key_of(eyes[j], points[j])], 0.5)[0]
            stray = np.linalg.norm(eyes - middle, axis=1).min() / usual
            score = (min(step, 1.5) + 0.8 * min(depths[i] / usual, 1.6) + 0.8 * min(depths[j] / usual, 1.6)
                     - 0.02 * max(0, turn - 60) - 2 * stray - abs(eyes[i][1] - eyes[j][1]) / usual)
            if best is None or score > best[0]:
                best = (score, i, j)
    _, i, j = best
    print(f"swing: from training camera {i} to {j} of {len(eyes)}")
    return [key_of(eyes[i], points[i]), key_of(eyes[j], points[j])]


def key_of(eye, target):
    """Target, heading, pitch and distance: what the swing interpolates, so that it goes around its target."""
    d = np.asarray(target, float) - np.asarray(eye, float)
    r = np.linalg.norm(d)
    if r < 1e-6:
        fail("a swing key whose eye and target are the same point")
    return np.array([*target, math.atan2(d[0], -d[2]), math.asin(d[1] / r), r])


def swing_keys(config, capture, model, mesh, cameras):
    keys = config["swing"]["keys"]
    if len(keys) == 1:
        fail("swing.keys needs two cameras or more (or none, to derive them)")
    if keys and all("eye" in k and "target" in k for k in keys):
        return [key_of(k["eye"], k["target"]) for k in keys]
    eyes, forwards = training_cameras(capture, model, cameras)
    depths = surface_depths(eyes, forwards, mesh_vertices(mesh))
    if not keys:
        return derived_keys(eyes, forwards, depths)
    out, usual = [], np.nanmedian(depths)
    for k in keys:
        if "eye" in k and "target" in k:
            out.append(key_of(k["eye"], k["target"]))
        elif isinstance(k.get("camera"), int) and 0 <= k["camera"] < len(eyes):
            i = k["camera"]
            depth = depths[i] if np.isfinite(depths[i]) else usual
            out.append(key_of(eyes[i], eyes[i] + forwards[i] * depth))
        else:
            fail(f'a swing key is {{"eye": [x, y, z], "target": [x, y, z]}} or {{"camera": 0...{len(eyes) - 1}}}, not {k}')
    return out


def swing_camera(keys, u):
    """Eye and target at u (0...1) of the way: a Catmull-Rom spline through the keys."""
    keys = np.array(keys)
    keys[:, 3] = np.unwrap(keys[:, 3])
    n = len(keys) - 1
    i = min(int(u * n), n - 1)
    t = u * n - i
    p = keys[i], keys[i + 1]
    m = [(keys[min(k + 1, n)] - keys[max(k - 1, 0)]) / (min(k + 1, n) - max(k - 1, 0)) for k in (i, i + 1)]
    k = ((2 * t**3 - 3 * t**2 + 1) * p[0] + (t**3 - 2 * t**2 + t) * m[0]
         + (3 * t**2 - 2 * t**3) * p[1] + (t**3 - t**2) * m[1])
    direction = np.array([math.sin(k[3]) * math.cos(k[4]), math.sin(k[4]), -math.cos(k[3]) * math.cos(k[4])])
    return k[:3] - direction * k[5], k[:3]


def camera_entry(eye, target, fov, w, h):
    """An entry of a cams.json: level, row-major OpenCV world-to-camera."""
    f = (target - eye) / np.linalg.norm(target - eye)
    right = np.cross(f, (0, 1, 0)); right /= np.linalg.norm(right)
    r = np.stack([right, np.cross(f, right), f])
    m = np.eye(4); m[:3, :3] = r; m[:3, 3] = -r @ eye
    focal = w / 2 / math.tan(math.radians(fov) / 2)
    return dict(viewmat=m.ravel().tolist(), intrinsics=[focal, focal, w / 2, h / 2], width=w, height=h)


# ---- pictures from the other tools ----------------------------------------
class Sources:
    """Renders what the scenes are put together from, into the work folder."""

    def __init__(self, args, config, k, fps):
        self.args, self.config, self.k, self.fps = args, config, k, fps
        self.work = args.work

    def folder(self, name):
        return os.path.join(self.work, name)

    def fresh(self, name):
        shutil.rmtree(self.folder(name), ignore_errors=True)
        os.makedirs(self.folder(name))
        return self.folder(name)

    def run(self, command, log, **env):
        path = os.path.join(self.work, log)
        with open(path, "w") as f:
            code = subprocess.run(command, stdout=f, stderr=subprocess.STDOUT, env={**os.environ, **env}).returncode
        with open(path) as f:
            text = f.read()
        if code != 0:
            fail(f"{' '.join(command[:2])} failed:\n" + "\n".join(text.splitlines()[-15:]))
        return text

    def launch(self):
        out = self.fresh("launch")
        w = int(640 * self.k)
        self.run([sys.executable, os.path.join(HERE, "render_launch.py"), out, "--w", str(w),
                  "--h", str(round(w * 16 / 9)), "--fps", str(self.fps)], "launch.log")

    def capture(self):
        """The replayed stretch alone, so that the view starts empty: a capture folder with only its frames."""
        c, out = self.config["capture"], self.fresh("capture")
        with open(os.path.join(self.args.capture, "manifest.json")) as f:
            manifest = json.load(f)
        frames = manifest["frames"][c["first"]:c["first"] + c["keyframes"]]
        if len(frames) < 2:
            fail(f"the capture has {len(manifest['frames'])} frames: capture.first and capture.keyframes leave none")
        manifest["frames"] = frames
        stretch = os.path.join(out, "stretch.valset")
        os.makedirs(stretch)
        for name in os.listdir(self.args.capture):
            if name != "manifest.json":
                os.symlink(os.path.join(self.args.capture, name), os.path.join(stretch, name))
        with open(os.path.join(stretch, "manifest.json"), "w") as f:
            json.dump(manifest, f)
        longest = max(frames[0]["width"], frames[0]["height"])
        text = self.run([self.args.cli, "live-mvs-replay", stretch, out], "capture.log", REPLAY_MODES="surfel",
                        SURFEL_VIDEO="1", SURFEL_SHOTS="1", SURFEL_RENDER=str(longest if self.k == 1 else longest // 2))
        splats = {int(a): int(b) for a, b in re.findall(r"\[surfel\] frame (\d+)/\d+: (\d+) surfels", text)}
        seconds = [f["timestamp"] - frames[0]["timestamp"] for f in frames]
        # Quarter turns clockwise that stand the pictures up: where the world's up points in the first.
        x, y = frames[0]["viewmat"][1], frames[0]["viewmat"][5]
        turns = (1 if x < 0 else 3) if abs(x) > abs(y) else (0 if y < 0 else 2)
        symbols = self.fresh(os.path.join("capture", "symbols"))
        self.run(["xcrun", "swift", os.path.join(HERE, "render_symbols.swift"), symbols]
                 + [f"{name}={symbol}:{weight}" for name, (symbol, weight, _) in SYMBOLS.items()], "symbols.log")
        info = dict(turns=turns, keyframes=[dict(seconds=s, splats=splats.get(i + 1, 0)) for i, s in enumerate(seconds)])
        with open(os.path.join(out, "info.json"), "w") as f:
            json.dump(info, f)

    def process(self):
        """The processing is recorded once: the capture is prepared, trained and meshed again for it, as the app does."""
        record, out, s = self.args.processing or self.folder("processing"), self.fresh("process"), self.config["seconds"]
        if not os.path.exists(os.path.join(record, "record.plist")):
            self.run([self.args.cli, "processing-film", "record", self.args.capture, record], "processing.log")
        film, rate, pictures = os.path.join(out, "film.mp4"), 30, self.fresh(os.path.join("process", "pictures"))
        text = self.run([self.args.cli, "processing-film", "draw", record, film], "process.log", SIZE=f"{W}x{H}", TITLES="0",
                        READ_SECONDS=str(s["process_read"]), MATCH_SECONDS=str(s["process_match"]), CORRECT_SECONDS=str(s["process_correct"]),
                        DEPTH_SECONDS=str(s["process_depth"]), SEED_SECONDS=str(s["process_seed"]), TRAIN_SECONDS=str(s["process_train"]),
                        MEASURE_SECONDS=str(s["process_measure"]), BUILD_SECONDS=str(s["process_build"]), HOLD_SECONDS=str(s["process_hold"]))
        self.run(["ffmpeg", "-v", "error", "-i", film, "-vf", f"select='not(mod(n,{rate // self.fps}))',scale={int(W * self.k)}:{int(H * self.k)}",
                  "-fps_mode", "passthrough", os.path.join(pictures, "%04d.png")], "process_frames.log")
        titles = [(round(float(t) * self.fps), title) for t, title in re.findall(r"^title ([\d.]+) (.*)$", text, re.M)]
        with open(os.path.join(out, "titles.json"), "w") as f:
            json.dump(titles, f)

    def path(self, counts, layers):
        """The splats on the way out, or the mesh on the way back."""
        a, w, h = self.args, int(W * self.k), int(H * self.k)
        keys = swing_keys(self.config, a.capture, a.model, a.mesh, a.cameras)
        fov = self.config["swing"]["horizontal_fov"]
        for layer in layers:
            self.fresh(os.path.join("path", layer))
        back = "splats" not in layers
        n = counts["mesh" if back else "splats"]
        us = [smooth(i / n) for i in range(n + 1 if back else n)]
        cameras = [camera_entry(*swing_camera(keys, 1 - u if back else u), fov, w, h) for u in us]
        name = "mesh" if back else "splats"
        with open(os.path.join(self.work, f"{name}_path.json"), "w") as f:
            json.dump(cameras, f)
        files = dict(splats=a.model, mesh=a.mesh, shaded=a.mesh)
        self.run([a.cli, "render-path", os.path.join(self.work, f"{name}_path.json"), self.folder("path")]
                 + [f"{layer}={files[layer]}" for layer in layers], f"{name}.log",
                 PATH_BACKGROUND="%02x%02x%02x" % DARK)

    def make(self, scene, counts):
        if scene in ("launch", "end"): self.launch()
        elif scene == "capture": self.capture()
        elif scene == "process": self.process()
        elif scene == "splats": self.path(counts, ["splats"])
        else: self.path(counts, ["mesh", "shaded"])


# ---- drawing ---------------------------------------------------------------
class Composer:
    def __init__(self, work, config, k, fps):
        self.work, self.config, self.k, self.fps = work, config, k, fps
        self.text = config["captions"]
        s = config["seconds"]
        self.n = {name: max(1, round(v * fps)) for name, v in s.items()}
        self.launch_frames = self.pictures("launch")
        info = os.path.join(work, "capture", "info.json")
        self.info = json.load(open(info)) if os.path.exists(info) else None
        keyframes = len(self.info["keyframes"]) if self.info else 1
        self.n["capture"] = self.n["capture_hold"] + self.n["keyframe"] * (keyframes - 1)
        titles = os.path.join(work, "process", "titles.json")
        self.titles = json.load(open(titles)) if os.path.exists(titles) else None
        self.n["process"] = max(1, len(self.pictures("process/pictures")))
        self.length = {scene: self.n[scene] for scene in SCENES}

    def pictures(self, name):
        folder = os.path.join(self.work, name)
        return sorted(os.path.join(folder, f) for f in os.listdir(folder) if f.endswith(".png")) \
            if os.path.isdir(folder) else []

    def has(self, scene):
        return bool({"launch": self.launch_frames, "end": self.launch_frames, "capture": self.info, "process": self.titles,
                     "splats": len(self.pictures("path/splats")) == self.n["splats"],
                     "mesh": len(self.pictures("path/shaded")) == self.n["mesh"] + 1}[scene])

    @lru_cache(None)
    def font(self, size, index=0, path=HELVETICA):
        return ImageFont.truetype(path, size * self.k, index=index)

    def px(self, *v):
        return [x * self.k for x in v]

    def blank(self, colour=BG):
        return Image.new("RGB", (int(W * self.k), int(H * self.k)), colour)

    def mask(self, box, radius, size):
        """An antialiased rounded rectangle."""
        q = 4
        x0, y0, x1, y1 = self.px(*box)
        bx, by = math.floor(x0), math.floor(y0)
        w, h = math.ceil(x1) - bx, math.ceil(y1) - by
        m = Image.new("L", (w * q, h * q), 0)
        ImageDraw.Draw(m).rounded_rectangle(
            [(x0 - bx) * q, (y0 - by) * q, (x1 - bx) * q - 1, (y1 - by) * q - 1], radius * self.k * q, fill=255)
        full = Image.new("L", size, 0)
        full.paste(m.resize((w, h), Image.LANCZOS), (bx, by))
        return full

    def rounded(self, im, box, radius, colour):
        im.paste(colour, (0, 0), self.cached_mask(box, radius, im.size))

    @lru_cache(None)
    def cached_mask(self, box, radius, size):
        return self.mask(box, radius, size)

    def words(self, im, x, y, text, font, colour, anchor="ls"):
        ImageDraw.Draw(im).text(self.px(x, y), text, font=font, fill=colour, anchor=anchor)

    def pill(self, im, text):
        font = self.font(36)
        self.rounded(im, (24, 710, 76 + font.getlength(text) / self.k, 776), 33, DARK)
        self.words(im, 50, 755, text, font, WHITE)

    # scenes: the picture at frame i of the scene (past its end: held)
    def launch(self, i):
        im = self.blank()
        shown = self.launch_frames[-(self.n["launch"] + 1):]
        logo = Image.open(shown[min(i, len(shown) - 1)]).convert("RGB")
        im.paste(logo, (round(W / 2 * self.k) - logo.width // 2, round(-123 * self.k)))
        return im

    def end(self, i):
        im = self.blank()
        logo = Image.open(self.launch_frames[-1]).convert("RGB")
        w = round(558 * self.k)
        logo = logo.resize((w, round(w * logo.height / logo.width)), Image.LANCZOS)
        im.paste(logo, (round(W / 2 * self.k) - w // 2, round(-220 * self.k)))
        a = min(1.0, max(0.0, (i - self.n["tagline_after"]) / self.n["tagline_fade"]))
        if a > 0:
            over = im.copy()
            self.words(over, W / 2, 640, self.text["tagline"], self.font(36), (241, 245, 255), "ms")
            self.words(over, W / 2, 712, self.text["address"], self.font(30, 0, MONO), URL, "ms")
            im = Image.blend(im, over, a)
        return im

    def capture(self, i):
        k = 0 if i < self.n["capture_hold"] else 1 + (i - self.n["capture_hold"]) // self.n["keyframe"]
        return self.capture_screen(min(k, len(self.info["keyframes"]) - 1))

    # The phone. The status bar, the title, the panels and the tab bar stand where the app has them.
    @lru_cache(None)
    def system_font(self, points, weight):
        font = ImageFont.truetype(SYSTEM, round(points * PX))
        font.set_variation_by_axes([100, max(17, points), 400, weight])      # width, optical size, grade, weight
        return font

    def screen_text(self, im, x, y, text, points, weight=400, colour=WHITE, tracking=0.0, opacity=1.0):
        """Centred at x on the baseline y (points); digits are equally wide, as in the app."""
        font = self.system_font(points, weight)
        widths = [font.getlength("0" if c.isdigit() else c) for c in text]
        at = x * PX - (sum(widths) + tracking * PX * (len(text) - 1)) / 2
        ink = Image.new("L", im.size, 0)
        draw = ImageDraw.Draw(ink)
        for c, w in zip(text, widths):
            draw.text((at + w / 2, y * PX), c, font=font, fill=round(255 * opacity), anchor="ms")
            at += w + tracking * PX
        im.paste(colour, (0, 0), ink)

    def screen_width(self, text, points, weight):
        font = self.system_font(points, weight)
        return sum(font.getlength("0" if c.isdigit() else c) for c in text) / PX

    @lru_cache(None)
    def screen_mask(self, box, radius):
        m = Image.new("L", (SCREEN[0] * PX, SCREEN[1] * PX), 0)
        ImageDraw.Draw(m).rounded_rectangle([round(v * PX) - (n > 1) for n, v in enumerate(box)], radius * PX, fill=255)
        return m

    @lru_cache(None)
    def symbol(self, name):
        """A symbol's shape, fitted to where it stands on the screen."""
        ink = Image.open(os.path.join(self.work, "capture", "symbols", f"{name}.png")).getchannel("A")
        x0, y0, x1, y1 = (round(v * PX) for v in SYMBOLS[name][2])
        return ink.crop(ink.getbbox()).resize((x1 - x0, y1 - y0), Image.LANCZOS), (x0, y0)

    def screen_symbol(self, im, name, colour=WHITE):
        ink, at = self.symbol(name)
        im.paste(colour, at, ink)

    @lru_cache(2)
    def app_screen(self, k):
        """The app's capture screen at keyframe k."""
        # The replay's row is camera image | the capture screen's view | a fixed viewpoint. The view fills the screen.
        row = Image.open(os.path.join(self.work, "capture", "frames", f"{k:04d}.png")).convert("RGB")
        w = row.width // 3
        view = row.crop((w, 0, 2 * w, row.height)).rotate(-90 * self.info["turns"], expand=True)
        size = (SCREEN[0] * PX, SCREEN[1] * PX)
        fill = max(size[0] / view.width, size[1] / view.height)
        cw, ch = size[0] / fill, size[1] / fill
        x, y = (view.width - cw) / 2, (view.height - ch) / 2
        im = view.resize(size, Image.LANCZOS, box=(x, y, x + cw, y + ch))
        # iOS's dark ultra-thin material: a blur, half its colour and contrast, a little gray.
        small = im.resize((size[0] // 6, size[1] // 6), Image.BOX).filter(ImageFilter.GaussianBlur(20 * PX / 6))
        blur = np.asarray(small, np.float32)
        gray = blur @ np.array([0.2126, 0.7152, 0.0722], np.float32)
        def tinted(contrast, colour, base):
            out = contrast * gray[..., None] + colour * (blur - gray[..., None]) + base
            return Image.fromarray(np.uint8(np.clip(out, 0, 255) + 0.5)).resize(size, Image.BICUBIC)
        material = tinted(0.56, 0.5, 30)
        # status bar and title
        self.screen_text(im, 81.5, 39, "9:41", 18, 600, tracking=-1)
        for name in ("cell", "wifi", "battery"):
            self.screen_symbol(im, name)
        self.rounded_on(im, (138.5, 14, 263.5, 50.5), 18.25, (0, 0, 0))
        self.screen_text(im, 201, 90.3, "Capture", 17, 600, tracking=-0.43)
        # how the capture is going
        key, limit = self.info["keyframes"][k], self.config["capture"]["frame_limit"]
        seconds = int(key["seconds"])
        columns = [("Tracking", "Normal"), ("Frames", f"{k + 1}/{limit}"),
                   ("Time", f"{seconds // 60}:{seconds % 60:02d}"), ("Splats", str(key["splats"]))]
        widths = [max(self.screen_width(a, 11, 400), self.screen_width(b, 12, 600)) for a, b in columns]
        total = sum(widths) + 16 * (len(columns) - 1)
        x = SCREEN[0] / 2 - total / 2
        im.paste(material, (0, 0), self.screen_mask((round(x - 14, 1), 124, round(x + total + 14, 1), 173.7), 24.8))
        for (a, b), w in zip(columns, widths):
            self.screen_text(im, x + w / 2, 144, a, 11, opacity=0.5)
            self.screen_text(im, x + w / 2, 160.7, b, 12, 600)
            x += w + 16
        # the stop button on its panel
        im.paste(material, (0, 0), self.screen_mask((16, 692.7, 386, 775), 16))
        self.rounded_on(im, (32, 708.7, 370, 759), 25.1, RED)
        self.screen_symbol(im, "stop")
        self.screen_text(im, 214.8, 740, "Stop", 17, tracking=-0.43)
        # the tab bar
        bar, chosen = (106.7, 791.3, 295.3, 852.7), (111, 795.3, 204.7, 848.7)
        self.rounded_on(im, bar, 30.7, (196, 194, 192))
        inner = tuple(v + d for v, d in zip(bar, (0.4, 0.4, -0.4, -0.4)))
        im.paste(tinted(0.97, 0.8, 9), (0, 0), self.screen_mask(inner, 30.3))
        im.paste(tinted(0.62, 0.5, 19), (0, 0), self.screen_mask(chosen, 26.7))
        self.screen_symbol(im, "capture", ACCENT)
        self.screen_text(im, 158, 839.7, "Capture", 10, 600, ACCENT)
        self.screen_symbol(im, "library")
        self.screen_text(im, 244.2, 839.7, "Library", 10, 600)
        return im

    def rounded_on(self, im, box, radius, colour):
        im.paste(colour, (0, 0), self.screen_mask(box, radius))

    @lru_cache(2)
    def capture_screen(self, k):
        im = self.blank()
        height = PHONE_BOTTOM - PHONE_TOP
        width = height * SCREEN[0] / SCREEN[1]
        box = (PHONE_X - width / 2, PHONE_TOP, PHONE_X + width / 2, PHONE_BOTTOM)
        radius = 62 * height / SCREEN[1]
        for d, colour in ((9, RIM), (7.5, (0, 0, 0))):
            self.rounded(im, (box[0] - d, box[1] - d, box[2] + d, box[3] + d), radius + d, colour)
        x0, y0, x1, y1 = (round(v) for v in self.px(*box))
        shown = self.blank()
        shown.paste(self.app_screen(k).resize((x1 - x0, y1 - y0), Image.LANCZOS), (x0, y0))
        im.paste(shown, (0, 0), self.cached_mask(box, radius, im.size))
        return im

    def process(self, i):
        shown = self.pictures("process/pictures")
        return Image.open(shown[min(i, len(shown) - 1)]).convert("RGB")

    def splats(self, i):
        shown = self.pictures("path/splats")
        return Image.open(shown[min(i, len(shown) - 1)]).convert("RGB")

    def mesh(self, i):
        def picture(layer):
            return Image.open(os.path.join(self.work, "path", layer, f"{min(i, self.n['mesh']):04d}.png")).convert("RGB")
        a = (i - self.n["gray_after"]) / self.n["gray_fade"]
        return picture("mesh") if a <= 0 else picture("shaded") if a >= 1 else Image.blend(picture("mesh"), picture("shaded"), a)

    def caption(self, im, scene, i):
        """Captions stay out of the fades: each stands at full strength until the next takes its place."""
        if scene == "capture":
            self.words(im, 110, 340, self.text["capture_title"], self.font(50, 1), LAV)
            for n, line in enumerate(self.text["capture_text"].split("\n")):
                self.words(im, 110, 420 + 66 * n, line, self.font(50), WHITE)
        elif scene == "process":
            title = ([t for start, t in self.titles if start <= i and t] or [next(t for _, t in self.titles if t)])[-1]
            self.pill(im, f'{self.text["process"]}{title[0].lower()}{title[1:]}')
        elif scene == "splats":
            self.pill(im, self.text["splats"])
        elif scene == "mesh":
            self.pill(im, self.text["mesh" if i <= self.n["gray_after"] else "gray"])

    def frames(self, scenes):
        """The frames of the scenes one after the other; the first ones of a scene fade in over the held last
        picture of the one before (the mesh takes over from the splats at once)."""
        fades = dict(capture=self.n["capture_fade"], process=self.n["process_fade"], splats=self.n["splats_fade"], end=self.n["end_fade"])
        before = None
        for scene in scenes:
            draw = getattr(self, scene)
            for i in range(self.length[scene]):
                im = draw(i)
                fade = fades.get(scene, 0) if before else 0
                named = scene, i
                if i < fade:
                    held = self.length[before] + i
                    im = Image.blend(getattr(self, before)(held), im, i / fade)
                    named = (before, held) if i < fade / 2 else named
                im = im.copy()           # some pictures are kept for the next frame
                self.caption(im, *named)
                yield im
            before = scene


# ---- encoding --------------------------------------------------------------
def encode(frames, size, fps, work, out, limit):
    """H.264, no audio, BT.709; compressed harder until the file is under `limit` megabytes."""
    master = os.path.join(work, "master.mkv")
    pipe = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{size[0]}x{size[1]}",
         "-framerate", str(fps), "-i", "-", "-vf",
         "scale=out_color_matrix=bt709:out_range=tv:flags=accurate_rnd+full_chroma_int,format=yuv420p",
         "-c:v", "libx264", "-preset", "ultrafast", "-qp", "0", master], stdin=subprocess.PIPE)
    count = 0
    try:
        for im in frames:
            pipe.stdin.write(im.tobytes()); count += 1
        pipe.stdin.close()
    except BrokenPipeError:
        pass
    if pipe.wait() != 0:
        fail("ffmpeg could not write the frames")
    for crf in range(20, 36, 2):
        subprocess.run(
            ["ffmpeg", "-v", "error", "-y", "-i", master, "-an", "-c:v", "libx264", "-preset", "slow", "-crf", str(crf),
             "-vf", "setparams=range=tv:colorspace=bt709:color_primaries=bt709:color_trc=bt709,format=yuv420p",
             "-movflags", "+faststart", out], check=True)
        megabytes = os.path.getsize(out) / 1e6
        if megabytes <= limit:
            break
    else:
        fail(f"{out} is still {megabytes:.1f} MB, more than max_megabytes")
    print(f"wrote {out}: {count / fps:.1f} s, {size[0]}x{size[1]}, {megabytes:.1f} MB (crf {crf})")


def main():
    ap = argparse.ArgumentParser(prog="build_readme_video.sh")
    ap.add_argument("--cli", required=True, help=argparse.SUPPRESS)
    ap.add_argument("--capture", required=True, help="the capture (.valset folder)")
    ap.add_argument("--model", required=True, help="its trained splats (.ply)")
    ap.add_argument("--mesh", required=True, help="its mesh (.obj)")
    ap.add_argument("--out", required=True, help="the video to write (.mp4)")
    ap.add_argument("--config", help="settings that differ from readme_video.json")
    ap.add_argument("--cameras", help="training cameras (default: <model>.cams.json, <capture>.cams.json, the capture's poses)")
    ap.add_argument("--processing", help="what processing-film record kept of the capture (default: recorded into the work folder)")
    ap.add_argument("--only", choices=SCENES, help="render this scene only: a video of it alone, or with the --work "
                                                   "folder of an earlier run the whole video again")
    ap.add_argument("--work", help="keep the rendered pictures in this folder (default: a temporary one)")
    ap.add_argument("--draft", action="store_true", help="half the size and a third of the frames")
    args = ap.parse_args()
    for name, kind in (("capture", os.path.isdir), ("model", os.path.isfile), ("mesh", os.path.isfile)):
        path = os.path.abspath(os.path.expanduser(getattr(args, name)))
        if not kind(path):
            fail(f"--{name}: no such {'folder' if kind is os.path.isdir else 'file'}: {path}")
        setattr(args, name, path)
    if not os.path.isfile(os.path.join(args.capture, "manifest.json")):
        fail(f"--capture: {args.capture} has no manifest.json (unzip the .valset.zip first)")
    if not args.mesh.lower().endswith(".obj"):
        fail("--mesh: an OBJ, as the app exports it")
    for path in (HELVETICA, MONO):
        if not os.path.exists(path):
            fail(f"missing font {path} (it comes with macOS)")
    out = os.path.abspath(args.out)
    if not os.path.isdir(os.path.dirname(out)):
        fail(f"--out: no such folder: {os.path.dirname(out)}")
    config = load_config(args.config)
    k, fps = (0.5, 10) if args.draft else (1, 30)
    temporary = None if args.work else tempfile.mkdtemp(prefix="readme_video_")
    args.work = os.path.abspath(args.work) if args.work else temporary
    os.makedirs(args.work, exist_ok=True)
    try:
        sources = Sources(args, config, k, fps)
        counts = Composer(args.work, config, k, fps).n
        for scene in [args.only] if args.only else ["launch", "capture", "process", "splats", "mesh"]:
            print(f"rendering: {scene}", flush=True)
            sources.make(scene, counts)
        composer = Composer(args.work, config, k, fps)
        whole = all(composer.has(s) for s in SCENES)
        if not whole and not args.only:
            fail(f"pictures are missing: see the logs with --work <folder> ({args.work})")
        frames = composer.frames(SCENES if whole else [args.only])
        encode(frames, (int(W * k), int(H * k)), fps, args.work, out, config["max_megabytes"])
    finally:
        if temporary:
            shutil.rmtree(temporary, ignore_errors=True)


if __name__ == "__main__":
    main()
