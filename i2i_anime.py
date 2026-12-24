#!/usr/bin/env python3
"""Convert live-action figure video frames to anime style via ComfyUI img2img.

The point is a MINIMAL domain change: keep the composition, poses and camera
framing of the source frames (that is the motion signal we want Ref2VA to pick
up) while moving photo -> anime. So: fixed seed across frames, one shared
prompt, and a denoise low enough that layout survives.
"""
import argparse
import json
import time
import urllib.request

COMFY = "http://127.0.0.1:8000"
CKPT = "waiIllustriousSDXL_v150.safetensors"
SEED = 20260813
STEPS = 28
CFG = 6.0
SAMPLER = "euler_ancestral"
SCHEDULER = "normal"

# The goal is a DOMAIN shift (photo -> anime), not a subject swap: the poses and
# camera framing are the motion signal we want to keep, so the prompt describes
# the existing composition in anime terms rather than fighting its shape. The
# negatives only push against photorealism, never against the subject's form.
POSITIVE = """masterpiece, best quality, very aesthetic, ultra-detailed,

soft anime illustration, anime screencap, pastel color palette, vibrant pastel tones,
clean bright atmosphere, soft cel shading, subtle gradient shading, glossy highlights,
soft even lighting, diffused light, light bloom,

two slender stylized characters posed on a light wooden floor, dynamic pose, high angle shot,

cute, charming, bright and clean,"""

NEGATIVE = """worst quality, low quality, normal quality, jpeg artifacts, blurry, lowres,

photorealistic, realistic skin texture, photograph, photo, 3d render, cgi,

harsh shadows, strong contrast, dramatic dark lighting, gloomy,
text, watermark, logo, signature,"""

LORAS = [
    ("add-detail-xl.safetensors", 1.0),
    ("spo_sdxl_10ep_4k-data_lora_webui.safetensors", 1.0),
]


def build_graph(image_name, denoise, prefix):
    g = {}
    g["4"] = {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": CKPT}}
    model_link = ["4", 0]
    clip_link = ["4", 1]
    for i, (lora_name, strength) in enumerate(LORAS):
        node_id = f"lora{i}"
        g[node_id] = {
            "class_type": "LoraLoader",
            "inputs": {
                "model": model_link, "clip": clip_link,
                "lora_name": lora_name, "strength_model": strength, "strength_clip": strength,
            },
        }
        model_link = [node_id, 0]
        clip_link = [node_id, 1]

    g["15"] = {"class_type": "LoadImage", "inputs": {"image": image_name}}
    # Inputs are pre-scaled to 1216x704 (~0.86 MP). SDXL degenerates into abstract
    # noise near the source's native 608x352 (0.21 MP), so the i2i runs at 2x and
    # the result is scaled back down for the H3 video reference.
    g["16"] = {"class_type": "VAEEncode", "inputs": {"pixels": ["15", 0], "vae": ["4", 2]}}
    g["6"] = {"class_type": "CLIPTextEncode", "inputs": {"clip": clip_link, "text": POSITIVE}}
    g["7"] = {"class_type": "CLIPTextEncode", "inputs": {"clip": clip_link, "text": NEGATIVE}}
    g["3"] = {
        "class_type": "KSampler",
        "inputs": {
            "model": model_link, "positive": ["6", 0], "negative": ["7", 0],
            "latent_image": ["16", 0],
            "seed": SEED, "steps": STEPS, "cfg": CFG,
            "sampler_name": SAMPLER, "scheduler": SCHEDULER, "denoise": denoise,
        },
    }
    g["8"] = {"class_type": "VAEDecode", "inputs": {"samples": ["3", 0], "vae": ["4", 2]}}
    g["9"] = {"class_type": "SaveImage", "inputs": {"images": ["8", 0], "filename_prefix": prefix}}
    return g


def queue_prompt(g, client_id):
    payload = json.dumps({"prompt": g, "client_id": client_id}).encode()
    req = urllib.request.Request(f"{COMFY}/prompt", data=payload,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req) as resp:
        return json.loads(resp.read())


def wait_history(prompt_id, timeout=900):
    start = time.time()
    while time.time() - start < timeout:
        with urllib.request.urlopen(f"{COMFY}/history/{prompt_id}") as resp:
            h = json.loads(resp.read())
        if prompt_id in h:
            return h[prompt_id]
        time.sleep(2)
    raise TimeoutError(f"prompt {prompt_id} did not finish in {timeout}s")


def run(image_name, denoise, prefix):
    result = queue_prompt(build_graph(image_name, denoise, prefix), "mmh3-i2i")
    pid = result.get("prompt_id")
    if not pid:
        print("QUEUE ERROR:", json.dumps(result)[:600])
        return None
    h = wait_history(pid)
    imgs = h.get("outputs", {}).get("9", {}).get("images", [])
    print(f"[{prefix}] denoise={denoise} status={h.get('status',{}).get('status_str')} -> {imgs}")
    return imgs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calibrate", action="store_true",
                    help="run frame 03 at several denoise values to pick one")
    ap.add_argument("--denoise", type=float, default=0.55)
    args = ap.parse_args()

    if args.calibrate:
        for d in (0.45, 0.55, 0.65):
            run("live5x2_03.png", d, f"cal2_d{int(d*100)}")
    else:
        for i in range(1, 6):
            run(f"live5x2_{i:02d}.png", args.denoise, f"anime5_{i:02d}")


if __name__ == "__main__":
    main()
