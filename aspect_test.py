#!/usr/bin/env python3
"""Does a portrait-shaped reference (0.68 aspect) hurt a landscape output (1.75
aspect) more than a reference cropped to match the output's aspect ratio?

ref_image_size="match" scales the reference DOWN to the output's pixel area
while preserving the reference's OWN aspect ratio (confirmed by reading
nodes_minimax_h3.py) -- it never stretches or pads the reference to the
output's shape. So this isn't testing "does the pipeline distort the image";
it's testing whether the reference's *shape* itself (how much of the frame
its content covers, how well its patch grid lines up with the output's
patch grid) affects how much detail survives into a high-resolution output.

Same seed/prompt/frame-count/turbo as the RES-1344x768-124f.mp4 run that
measured 888.4 sharpness with the original portrait ref1_front_bust.png
(832x1216). Only the reference image changes: ref1_landscape_crop.png
(832x475, cropped -- not stretched -- to a 1.75 aspect matching 1344x768).
"""
import base64
import json
import subprocess
import time
import urllib.request
from pathlib import Path

REFS = Path.home() / "mmh3" / "refs"
LOGS = Path.home() / "mmh3-logs"
URL = "http://127.0.0.1:11234/v1/video/generations"

WIDTH, HEIGHT, FRAMES = 1344, 768, 124

PROMPT = (
    "masterpiece, best quality, very aesthetic, ultra-detailed, "
    "beautiful detailed eyes, beautiful detailed face, "
    "a young woman with long light pink hair and heart-shaped pupils, "
    "black ribbon choker, heart-shaped hair clip, off-shoulder white knit sweater, "
    "pink pleated mini skirt, black thighhighs, "
    "soft anime illustration, pastel color palette, soft cel shading, glossy highlights, "
    "clean bright background, soft even lighting, light bloom, "
    "she smiles warmly, tilts her head, hair swaying gently, "
    "smooth natural motion, stable composition, matching <Picture 1>")


def build(ref_name):
    img = base64.b64encode((REFS / ref_name).read_bytes()).decode()
    return {
        "prompt": PROMPT,
        "width": WIDTH, "height": HEIGHT, "num_frames": FRAMES,
        "turbo": True, "audio": True, "seed": 20260813, "chain_windows": 1,
        "ref_images": [img],
    }


def check(path):
    import numpy as np
    d = json.loads(Path(path).read_text())
    if "data" not in d:
        return False, f"エラー応答: {json.dumps(d)[:200]}"
    a = np.frombuffer(base64.b64decode(d["data"]), np.uint8)
    if a.max() == 0:
        return False, "全画素0（数値破綻）"
    return True, f"{d['frames']}f {d['width']}x{d['height']} mean={a.mean():.1f}"


def run(label, ref_name):
    req = f"/tmp/req_{label}.json"
    Path(req).write_text(json.dumps(build(ref_name)))
    print(f"\n=== {label} (ref={ref_name}) 開始 ===", flush=True)
    start = time.time()
    try:
        r = urllib.request.Request(URL, data=Path(req).read_bytes(),
                                   headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(r, timeout=21600) as resp:
            Path(LOGS / f"{label}-response.json").write_bytes(resp.read())
    except Exception as e:
        print(f"[{label}] 失敗: {type(e).__name__}: {e}", flush=True)
        return False
    elapsed = time.time() - start
    ok, msg = check(LOGS / f"{label}-response.json")
    print(f"[{label}] {elapsed:.0f}秒  {'OK' if ok else 'NG'}  {msg}", flush=True)
    if ok:
        subprocess.run([str(Path.home()/"mmh3"/".venv"/"bin"/"python"),
                        str(Path.home()/"mmh3"/"mux.py"),
                        str(LOGS / f"{label}-response.json"),
                        str(LOGS / f"{label}.mp4")], capture_output=True)
    return ok


if __name__ == "__main__":
    run("ASPECT-1344x768-landscape-ref", "ref1_landscape_crop.png")
