#!/usr/bin/env python3
"""Find the resolution ceiling with the reference load stripped to a minimum.

At the 12-file limit, 864x480 blew up into an all-black clip. That run carried
23103 conditioning rows, because ref_image_size="match" scales every reference
image up with the generation canvas -- so raising resolution costs on both the
output side and the reference side.

This walks the resolution ladder with a single reference image (204 rows at
608x352) to see how much of that ceiling was the references rather than the
output latent itself. Frame count is pinned at the proven 124.
"""
import base64
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

REFS = Path.home() / "mmh3" / "refs"
LOGS = Path.home() / "mmh3-logs"
URL = "http://127.0.0.1:11234/v1/video/generations"

# 16:9 rungs from the official resolution table, all multiples of 32
LADDER = {
    "736x416": (736, 416),    # 0.31 MP
    "864x480": (864, 480),    # 0.41 MP -- blew up at 12 refs
    "960x544": (960, 544),    # 0.52 MP
    "1056x608": (1056, 608),  # 0.64 MP
    "1152x640": (1152, 640),  # 0.74 MP
    "1344x768": (1344, 768),  # 0.98 MP -- model's native cap
}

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


def build(w, h, frames):
    img = base64.b64encode((REFS / "ref1_front_bust.png").read_bytes()).decode()
    return {
        "prompt": PROMPT,
        "width": w, "height": h, "num_frames": frames,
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


def run(name, frames):
    w, h = LADDER[name]
    label = f"res{name}"
    req = f"/tmp/req_{label}.json"
    Path(req).write_text(json.dumps(build(w, h, frames)))
    print(f"\n=== {name} ({w*h/1e6:.2f}MP) / {frames}f 開始 ===", flush=True)

    watch = subprocess.Popen(["zsh", str(Path.home()/"mmh3"/"watch.sh"), label],
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    start = time.time()
    try:
        r = urllib.request.Request(URL, data=Path(req).read_bytes(),
                                   headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(r, timeout=21600) as resp:
            Path(LOGS / f"{label}-response.json").write_bytes(resp.read())
    except Exception as e:
        watch.terminate()
        print(f"[{label}] 失敗: {type(e).__name__}: {e}", flush=True)
        return False
    finally:
        watch.terminate()
    elapsed = time.time() - start

    ok, msg = check(LOGS / f"{label}-response.json")
    print(f"[{label}] {elapsed:.0f}秒  {'OK' if ok else 'NG'}  {msg}", flush=True)
    if ok:
        subprocess.run([str(Path.home()/"mmh3"/".venv"/"bin"/"python"),
                        str(Path.home()/"mmh3"/"mux.py"),
                        str(LOGS / f"{label}-response.json"),
                        str(LOGS / f"RES-{name}-{frames}f.mp4")], capture_output=True)
    with open(LOGS / "resolution-ladder.txt", "a") as f:
        f.write(f"{name}\t{w*h/1e6:.2f}MP\t{frames}f\t{elapsed:.0f}s\t{'OK' if ok else 'NG'}\t{msg}\n")
    return ok


if __name__ == "__main__":
    frames = int(sys.argv[1])
    for name in sys.argv[2:]:
        if not run(name, frames):
            print(f"\n{name} で破綻。ここが上限。", flush=True)
            break
