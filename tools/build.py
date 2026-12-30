"""Render every screenshot through every shader in shaders.json with RetroArch, and write the site to dist/.

Usage: python3 tools/build.py SLANG_SHADERS_FOLDER
Needs: retroarch, xvfb, dbus, mesa-vulkan-drivers, python3-numpy, python3-pil
Stops with an error, and leaves no usable dist/, if any input or render is wrong.
"""
import json, os, re, shutil, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
BUILD, DIST = ROOT / "build", ROOT / "dist"
W, H, SCALE = 240, 160, 4
CFG = """video_driver = "vulkan"
audio_driver = "null"
video_shader_enable = "true"
video_fullscreen = "false"
video_scale = "4.0"
video_gpu_screenshot = "true"
config_save_on_exit = "false"
video_font_enable = "false"
pause_nonactive = "false"
"""


def rgb(path):
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"))


def load_scenes():
    scenes, errors = {}, []
    for p in sorted((ROOT / "screenshots").iterdir()):
        if p.name.startswith("."):
            continue
        slug = re.sub(r"[^a-z0-9]+", "-", p.stem.lower()).strip("-")
        if p.suffix.lower() != ".png":
            errors.append(f"{p.name}: not a PNG")
        elif not slug or slug in scenes:
            errors.append(f"{p.name}: needs a different name")
        else:
            a = rgb(p)
            if a.shape != (H, W, 3):
                errors.append(f"{p.name}: is {a.shape[1]}x{a.shape[0]}, must be {W}x{H} (turn off GPU Screenshot in RetroArch)")
            label = re.sub(r"[-_\s]+", " ", p.stem).strip()
            scenes[slug] = (label[:1].upper() + label[1:], p, a)
    if not scenes and not errors:
        errors.append("no screenshots found")
    return scenes, errors


def write_preset(s, shaders):
    src = shaders / s["preset"]
    if not src.is_file():
        return f"{s['id']}: {s['preset']} is not in the shader collection"
    if "custom" in s:
        text = (ROOT / "custom-presets" / s["custom"]).read_text().replace("@SHADERS@", str(shaders))
    else:
        text = f'#reference "{src}"\n' + "".join(f'{k} = "{v}"\n' for k, v in s.get("params", {}).items())
    (BUILD / f"{s['id']}.slangp").write_text(text)


def render(job):
    sid, slug, shot = job
    out, log = BUILD / f"{sid}-{slug}.png", BUILD / f"{sid}-{slug}.log"
    cmd = ["dbus-run-session", "--", "xvfb-run", "-a", "-s", "-screen 0 1280x800x24", "retroarch", "-v",
           "-c", str(BUILD / "ra.cfg")]
    if sid != "raw":
        cmd += ["--set-shader", str(BUILD / f"{sid}.slangp")]
    cmd += ["--max-frames=12", "--max-frames-ss", f"--max-frames-ss-path={out}", str(shot)]
    env = dict(os.environ, XDG_RUNTIME_DIR=str(BUILD / "run"))
    why = "?"
    for _ in range(2):  # one retry, for a virtual display that did not come up
        out.unlink(missing_ok=True)
        try:
            with open(log, "wb") as f:
                code = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=env, timeout=60).returncode
            why = f"RetroArch exit code {code}"
        except subprocess.TimeoutExpired:
            why = "timed out"
            continue
        if code == 0 and out.is_file():
            size = rgb(out).shape
            return None if size == (H * SCALE, W * SCALE, 3) else f"{sid}, {slug}: wrong output size {size}"
    return f"{sid}, {slug}: {why}\n" + "\n".join(log.read_text(errors="replace").splitlines()[-8:])


def mgba(a):
    """mGBA's GBA color correction, from libretro/mgba src/platform/libretro/libretro.c"""
    q = ((a >> 3) / 31.0) ** 3.2
    m = np.array([[.82, .24, -.06], [.125, .665, .21], [.195, .075, .73]])
    f = (np.clip(np.clip(.94 * (q @ m.T), 0, None) ** (1 / 2.2), 0, 1) * 31 + .5).astype(int)
    r, g, b = f[..., 0], f[..., 1], f[..., 2]
    return np.stack([r << 3 | r >> 2, g << 3 | g >> 3, b << 3 | b >> 2], -1).astype("uint8")


def stats(a):
    """Mean CIELAB lightness and chroma."""
    s = a / 255.0
    lin = np.where(s <= .04045, s / 12.92, ((s + .055) / 1.055) ** 2.4)
    xyz = lin @ np.array([[.4124, .3576, .1805], [.2126, .7152, .0722], [.0193, .1192, .9505]]).T / [.9505, 1, 1.089]
    f = np.cbrt(xyz)
    return (116 * f[..., 1] - 16).mean(), np.hypot(500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])).mean()


def main():
    shaders = Path(sys.argv[1]).resolve()
    spec = json.loads((ROOT / "shaders.json").read_text())
    for d in (BUILD, DIST):
        shutil.rmtree(d, ignore_errors=True)
    (BUILD / "run").mkdir(parents=True, mode=0o700)
    (BUILD / "ra.cfg").write_text(CFG)

    scenes, errors = load_scenes()
    ids = [s["id"] for s in spec]
    if ids[:1] != ["raw"] or len(set(ids)) != len(ids):
        errors.append("shaders.json: must start with raw, and every id must be unique")
    errors += filter(None, (write_preset(s, shaders) for s in spec if "builtin" not in s))
    if errors:
        sys.exit("Build stopped:\n" + "\n".join(errors))

    jobs = [(s["id"], slug, v[1]) for s in spec if s.get("builtin") != "mgba" for slug, v in scenes.items()]
    with ThreadPoolExecutor(os.cpu_count() or 2) as ex:
        errors = [e for e in ex.map(render, jobs) if e]
    if errors:
        sys.exit("Build stopped:\n" + "\n".join(errors))

    img = {}
    for s in spec:
        same = True
        for slug, (_, _, shot) in scenes.items():
            if s.get("builtin") == "mgba":
                a = mgba(shot)
            else:
                a = rgb(BUILD / f"{s['id']}-{slug}.png")
                small = a[::SCALE, ::SCALE]
                if not s.get("lcd"):
                    if not (a == small.repeat(SCALE, 0).repeat(SCALE, 1)).all():
                        errors.append(f"{s['id']}: draws a pattern, so it needs \"lcd\": true in shaders.json")
                        break
                    a = small
                if s["id"] == "raw" and not (a == shot).all():
                    errors.append(f"raw, {slug}: RetroArch changed the picture without a shader")
            same &= a.shape == shot.shape and bool((a == shot).all())
            img[s["id"], slug] = a
        else:
            # RetroArch carries on without the shader when it fails to load
            if same and s["id"] != "raw":
                errors.append(f"{s['id']}: did nothing, so the shader probably failed to load")
    if errors:
        sys.exit("Build stopped:\n" + "\n".join(errors))

    mean = {i: np.mean([stats(img[i, slug]) for slug in scenes], 0) for i in ids}
    rows = []
    for s in spec:
        light, color = np.rint(mean[s["id"]] / np.maximum(mean["raw"], 1e-9) * 100).astype(int)
        numbers = f"Light {light}%" + ("" if s.get("lcd") else f", color {color}%")
        note = s.get("note", "")
        if s["id"] != "raw":
            note = f"{note}. {numbers}" if note else numbers
        path = "shaders_slang/" + s["preset"] if "preset" in s else ""
        rows.append([s["id"], s["label"], note, path, s.get("setting", ""), bool(s.get("lcd"))])
        print(f"{s['label']:26} {note}")

    (DIST / "img").mkdir(parents=True)
    for (sid, slug), a in img.items():
        Image.fromarray(a).save(DIST / "img" / f"{sid}-{slug}.png", optimize=True)
    data = {"scenes": [[slug, v[0]] for slug, v in scenes.items()], "shaders": rows}
    (DIST / "data.js").write_text("window.DATA=" + json.dumps(data, indent=1) + ";\n")
    shutil.copy(ROOT / "site/index.html", DIST)
    print(f"{len(scenes)} scenes, {len(spec)} shaders, {len(img)} pictures")


main()
