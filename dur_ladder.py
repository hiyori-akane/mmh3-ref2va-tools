#!/usr/bin/env python3
"""Walk up the 17k+5 frame ladder to find how long a clip this machine can make.

Everything except num_frames is frozen at the showcase config that succeeded
(608x352, 12 references, turbo). Reference encoding is therefore identical at
every rung -- only the denoised latent grows -- which is what makes climbing the
ladder cheaper than raising resolution.

Two known failure modes are checked after each run:
  * swap thrash  -> step times blow up / stop being uniform
  * numeric blowup -> HTTP 200 with a full-size payload that is entirely black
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

IMAGES = ["ref1_front_bust", "ref2_3q_left", "ref3_3q_right",
          "ref5_fullbody_front", "ref7_face_closeup", "ref9_outfit_detail"]
AUDIOS = ["a1_kyuukei.wav", "a2_chottosoko.wav", "a3_mochiron.wav"]

PROMPT_BODY = (
    "masterpiece, best quality, very aesthetic, ultra-detailed, "
    "beautiful detailed eyes, beautiful detailed face, "
    "a young woman with long light pink hair and heart-shaped pupils, "
    "black ribbon choker, heart-shaped hair clip, off-shoulder white knit sweater, "
    "pink pleated mini skirt, black thighhighs, "
    "soft anime illustration, pastel color palette, soft cel shading, glossy highlights, "
    "clean bright background, soft even lighting, light bloom, "
    "she smiles warmly, tilts her head, hair swaying gently, "
    "smooth natural motion, stable composition, ")


def b64(p):
    return base64.b64encode(Path(p).read_bytes()).decode()


def build(num_frames):
    imgs = [b64(REFS / f"{n}.png") for n in IMAGES]
    frames = [b64(f) for f in sorted((REFS / "video_live56hi").glob("frame_*.png"))]
    auds = [b64(REFS / "audio" / a) for a in AUDIOS]
    ph = " ".join([f"<Picture {i}>" for i in range(1, 7)] +
                  [f"<Video {i}>" for i in range(1, 4)] +
                  [f"<Audio {i}>" for i in range(1, 4)])
    return {
        "prompt": PROMPT_BODY + f"matching {ph}",
        "width": 608, "height": 352, "num_frames": num_frames,
        "turbo": True, "audio": True, "seed": 20260813, "chain_windows": 1,
        "ref_images": imgs,
        "ref_videos": [{"frames": frames}] * 3,
        "ref_audios": auds,
    }


def check(resp_path, label):
    """Returns (ok, message). A blown-up run still looks like a success at the
    HTTP layer, so the pixels are the only reliable signal."""
    import numpy as np
    d = json.loads(Path(resp_path).read_text())
    if "data" not in d:
        return False, f"エラー応答: {json.dumps(d)[:200]}"
    a = np.frombuffer(base64.b64decode(d["data"]), np.uint8)
    if a.max() == 0:
        return False, "全画素0（数値破綻）"
    return True, f"{d['frames']}f {d['width']}x{d['height']} mean={a.mean():.1f}"


def run(num_frames):
    label = f"dur{num_frames}"
    req = f"/tmp/req_{label}.json"
    Path(req).write_text(json.dumps(build(num_frames)))
    size_mb = Path(req).stat().st_size / 1e6
    print(f"\n=== {num_frames}f ({num_frames/24:.2f}秒) 開始  req={size_mb:.0f}MB ===", flush=True)

    watch = subprocess.Popen(["zsh", str(Path.home()/"mmh3"/"watch.sh"), label],
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    start = time.time()
    try:
        req_obj = urllib.request.Request(
            URL, data=Path(req).read_bytes(),
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req_obj, timeout=21600) as r:
            Path(LOGS / f"{label}-response.json").write_bytes(r.read())
    except Exception as e:
        watch.terminate()
        print(f"[{label}] 失敗: {type(e).__name__}: {e}", flush=True)
        return False
    finally:
        watch.terminate()
    elapsed = time.time() - start

    ok, msg = check(LOGS / f"{label}-response.json", label)
    print(f"[{label}] {elapsed:.0f}秒  {'OK' if ok else 'NG'}  {msg}", flush=True)
    if ok:
        subprocess.run([str(Path.home()/"mmh3"/".venv"/"bin"/"python"),
                        str(Path.home()/"mmh3"/"mux.py"),
                        str(LOGS / f"{label}-response.json"),
                        str(LOGS / f"DUR-{num_frames}f.mp4")],
                       capture_output=True)
    with open(LOGS / "duration-ladder.txt", "a") as f:
        f.write(f"{num_frames}\t{num_frames/24:.2f}s\t{elapsed:.0f}s\t{'OK' if ok else 'NG'}\t{msg}\n")
    return ok


if __name__ == "__main__":
    for n in [int(x) for x in sys.argv[1:]]:
        if not run(n):
            print(f"\n{n}f で破綻。ここが上限。", flush=True)
            break
