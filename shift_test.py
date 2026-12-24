#!/usr/bin/env python3
"""Does the sigma shift explain why high-resolution output goes soft?

MLX produced 1344x768 clips that measure no sharper than 608x352 -- detail peaks
at 736x416 and falls off above it. mlx-serve exposes no shift control, while
ComfyUI has MiniMaxH3SigmaShift. Note the H3 model config already defaults to
shift=12.0 / audio_shift=3.0, so the question is not "shift vs no shift" but
"does the shift need to scale with resolution".

Flow-matching schedules are usually shifted by roughly sqrt(token count), which
puts 1344x768 (4.8x the pixels of 608x352) at about 26 rather than 12.
"""
import argparse
import json
import time
import urllib.request
from pathlib import Path

COMFY = "http://127.0.0.1:8001"
UNET = "minimax_h3_ref2va_pruned_bf16.safetensors"
CLIP = "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"
VAE_VIDEO = "minimax_h3_video_vae_fp16.safetensors"
VAE_AUDIO = "minimax_h3_audio_vae_fp32.safetensors"

SEED = 20260813
STEPS = 20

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


def build(width, height, length, shift_video, shift_audio, prefix):
    g = {
        "1": {"class_type": "CLIPLoader",
              "inputs": {"clip_name": CLIP, "type": "minimax", "device": "default"}},
        "2": {"class_type": "VAELoader", "inputs": {"vae_name": VAE_VIDEO}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": VAE_AUDIO}},
        "4": {"class_type": "UNETLoader", "inputs": {"unet_name": UNET, "weight_dtype": "default"}},
        "100": {"class_type": "LoadImage", "inputs": {"image": "cr_ref1.png"}},
    }

    # shift_video=None means "leave the model's own default in place" so the
    # baseline arm is genuinely untouched rather than re-applying 12.0 by hand.
    if shift_video is None:
        model_src = ["4", 0]
    else:
        g["20"] = {"class_type": "MiniMaxH3SigmaShift", "inputs": {
            "model": ["4", 0], "shift_video": shift_video, "shift_audio": shift_audio}}
        model_src = ["20", 0]

    g["5"] = {"class_type": "MiniMaxH3ReferenceToVideo", "inputs": {
        "clip": ["1", 0], "vae": ["2", 0], "audio_vae": ["3", 0],
        "prompt": PROMPT, "width": width, "height": height, "length": length,
        "ref_image_size": "match",
        "ref_images.ref_image_0": ["100", 0]}}
    g["6"] = {"class_type": "RandomNoise", "inputs": {"noise_seed": SEED}}
    g["7"] = {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "res_multistep"}}
    g["8"] = {"class_type": "BasicScheduler", "inputs": {
        "model": model_src, "scheduler": "simple", "steps": STEPS, "denoise": 1.0}}
    g["9"] = {"class_type": "BasicGuider", "inputs": {"model": model_src, "conditioning": ["5", 0]}}
    g["10"] = {"class_type": "SamplerCustomAdvanced", "inputs": {
        "noise": ["6", 0], "guider": ["9", 0], "sampler": ["7", 0],
        "sigmas": ["8", 0], "latent_image": ["5", 1]}}
    g["11"] = {"class_type": "VAEDecode", "inputs": {"samples": ["10", 0], "vae": ["2", 0]}}
    g["12"] = {"class_type": "VAEDecodeAudio", "inputs": {"samples": ["10", 0], "vae": ["3", 0]}}
    g["13"] = {"class_type": "CreateVideo", "inputs": {"images": ["11", 0], "audio": ["12", 0], "fps": 24}}
    g["14"] = {"class_type": "SaveVideo", "inputs": {
        "video": ["13", 0], "filename_prefix": prefix, "format": "auto", "codec": "auto"}}
    return g


def run(width, height, length, shift_video, shift_audio, prefix):
    g = build(width, height, length, shift_video, shift_audio, prefix)
    label = f"shift={shift_video if shift_video is not None else 'default(12.0)'}"
    print(f"\n=== {width}x{height} / {length}f / {label} ===", flush=True)
    start = time.time()
    req = urllib.request.Request(
        f"{COMFY}/prompt",
        data=json.dumps({"prompt": g, "client_id": "shift-test"}).encode(),
        headers={"Content-Type": "application/json"})
    pid = json.loads(urllib.request.urlopen(req).read()).get("prompt_id")
    if not pid:
        print("QUEUE ERROR", flush=True)
        return
    while True:
        with urllib.request.urlopen(f"{COMFY}/history/{pid}") as r:
            h = json.loads(r.read())
        if pid in h:
            break
        time.sleep(10)
    st = h[pid].get("status", {})
    print(f"[{prefix}] {st.get('status_str')} in {time.time()-start:.0f}s", flush=True)
    if st.get("status_str") != "success":
        for m in st.get("messages", []):
            if m[0] == "execution_error":
                print(f"  ERROR: {m[1].get('exception_type')}: {m[1].get('exception_message')}",
                      flush=True)
    print(f"  outputs: {h[pid].get('outputs', {}).get('14', {})}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--width", type=int, default=1344)
    ap.add_argument("--height", type=int, default=768)
    ap.add_argument("--length", type=int, default=124)
    args = ap.parse_args()
    tag = f"{args.width}x{args.height}"

    # Baseline: the model's own shift (12.0). Then the sqrt-scaled value.
    # Keeping shift=26 fixed (the 1344x768-derived value) even at a smaller
    # resolution isolates whether shift *itself* moves sharpness, separately
    # from whether 26 happens to be the "correct" value for this canvas.
    run(args.width, args.height, args.length, None, None, f"shift_default_{tag}")
    run(args.width, args.height, args.length, 26.0, 3.0, f"shift_26_{tag}")
