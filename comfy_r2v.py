#!/usr/bin/env python3
"""Run the ComfyUI r2v (MiniMaxH3ReferenceToVideo) workflow, mirroring the MLX cases.

Same generation settings as the MLX runs (608x352 / 56 frames / seed 20260813) so
the two stacks can be compared directly. ComfyUI has no turbo LoRA path for H3, so
this uses the template's 20-step res_multistep schedule.

Reference inputs go in through Autogrow slots: ref_image_1.., ref_video_1..,
ref_audio_1.., which the node presents to the tokenizer as <Picture i> / <Video k>
/ <Audio j> in that fixed order.
"""
import argparse
import json
import time
import urllib.request

COMFY = "http://127.0.0.1:8001"
UNET = "minimax_h3_ref2va_pruned_bf16.safetensors"
CLIP = "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"
VAE_VIDEO = "minimax_h3_video_vae_fp16.safetensors"
VAE_AUDIO = "minimax_h3_audio_vae_fp32.safetensors"

SEED = 20260813
STEPS = 20
WIDTH, HEIGHT, LENGTH = 608, 352, 56

BASE_PROMPT = ("A young woman with long light pink hair, heart-shaped eyes, black ribbon "
               "choker, standing and smiling, gentle idle motion")


def build_graph(prefix, images=(), video_dirs=(), audios=(), ref_image_size="match"):
    """images: list of filenames already in ComfyUI/input.
    video_dirs: list of (glob-able) image-sequence prefixes staged as batches.
    audios: list of audio filenames in ComfyUI/input."""
    g = {
        "1": {"class_type": "CLIPLoader",
              "inputs": {"clip_name": CLIP, "type": "minimax", "device": "default"}},
        "2": {"class_type": "VAELoader", "inputs": {"vae_name": VAE_VIDEO}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": VAE_AUDIO}},
        "4": {"class_type": "UNETLoader", "inputs": {"unet_name": UNET, "weight_dtype": "default"}},
    }

    placeholders = []
    # Autogrow slots are addressed with DOTTED keys -- "ref_images.ref_image_0",
    # exactly as the official r2v template wires them. Two wrong forms to avoid:
    #   * flat "ref_image_0"            -> execute() rejects it as an unexpected kwarg
    #   * nested {"ref_images": {...}}  -> ACCEPTED but the [node, slot] pairs inside
    #                                      are never resolved as links, so the
    #                                      references are silently dropped and only
    #                                      the prompt's <Picture i> tags have any effect.
    # Slot numbering is zero-based; the prompt placeholders are one-based.
    ref_inputs = {}
    nid = 100

    for i, fn in enumerate(images, start=1):
        g[str(nid)] = {"class_type": "LoadImage", "inputs": {"image": fn}}
        ref_inputs[f"ref_images.ref_image_{i-1}"] = [str(nid), 0]
        placeholders.append(f"<Picture {i}>")
        nid += 1

    # A reference video is a batch of frames: load each frame and batch them.
    for k, frame_files in enumerate(video_dirs, start=1):
        batch_node = None
        for fn in frame_files:
            g[str(nid)] = {"class_type": "LoadImage", "inputs": {"image": fn}}
            this = [str(nid), 0]
            nid += 1
            if batch_node is None:
                batch_node = this
            else:
                g[str(nid)] = {"class_type": "ImageBatch",
                               "inputs": {"image1": batch_node, "image2": this}}
                batch_node = [str(nid), 0]
                nid += 1
        ref_inputs[f"ref_videos.ref_video_{k-1}"] = batch_node
        placeholders.append(f"<Video {k}>")

    for j, fn in enumerate(audios, start=1):
        g[str(nid)] = {"class_type": "LoadAudio", "inputs": {"audio": fn}}
        ref_inputs[f"ref_audios.ref_audio_{j-1}"] = [str(nid), 0]
        placeholders.append(f"<Audio {j}>")
        nid += 1

    prompt = BASE_PROMPT + (", matching " + " ".join(placeholders) if placeholders else "")

    g["5"] = {"class_type": "MiniMaxH3ReferenceToVideo", "inputs": {
        "clip": ["1", 0], "vae": ["2", 0], "audio_vae": ["3", 0],
        "prompt": prompt, "width": WIDTH, "height": HEIGHT, "length": LENGTH,
        "ref_image_size": ref_image_size, **ref_inputs}}
    g["6"] = {"class_type": "RandomNoise", "inputs": {"noise_seed": SEED}}
    g["7"] = {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "res_multistep"}}
    g["8"] = {"class_type": "BasicScheduler", "inputs": {
        "model": ["4", 0], "scheduler": "simple", "steps": STEPS, "denoise": 1.0}}
    g["9"] = {"class_type": "BasicGuider", "inputs": {"model": ["4", 0], "conditioning": ["5", 0]}}
    g["10"] = {"class_type": "SamplerCustomAdvanced", "inputs": {
        "noise": ["6", 0], "guider": ["9", 0], "sampler": ["7", 0],
        "sigmas": ["8", 0], "latent_image": ["5", 1]}}
    g["11"] = {"class_type": "VAEDecode", "inputs": {"samples": ["10", 0], "vae": ["2", 0]}}
    g["12"] = {"class_type": "VAEDecodeAudio", "inputs": {"samples": ["10", 0], "vae": ["3", 0]}}
    g["13"] = {"class_type": "CreateVideo", "inputs": {"images": ["11", 0], "audio": ["12", 0], "fps": 24}}
    g["14"] = {"class_type": "SaveVideo", "inputs": {
        "video": ["13", 0], "filename_prefix": prefix, "format": "auto", "codec": "auto"}}
    return g, prompt


def queue_prompt(g):
    payload = json.dumps({"prompt": g, "client_id": "mmh3-comfy-r2v"}).encode()
    req = urllib.request.Request(f"{COMFY}/prompt", data=payload,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req) as resp:
        return json.loads(resp.read())


def wait_history(prompt_id, timeout=10800):
    # full12 (12 references) runs past an hour on this machine, so the ceiling is
    # generous -- the earlier 3600s limit timed out on a job that had actually
    # succeeded and written its mp4.
    start = time.time()
    while time.time() - start < timeout:
        with urllib.request.urlopen(f"{COMFY}/history/{prompt_id}") as resp:
            h = json.loads(resp.read())
        if prompt_id in h:
            return h[prompt_id]
        time.sleep(5)
    raise TimeoutError(f"prompt {prompt_id} did not finish in {timeout}s")


def run(prefix, images=(), video_dirs=(), audios=(), ref_image_size="match"):
    g, prompt = build_graph(prefix, images, video_dirs, audios, ref_image_size)
    print(f"[{prefix}] nodes={len(g)}  prompt={prompt[:90]}...")
    start = time.time()
    res = queue_prompt(g)
    pid = res.get("prompt_id")
    if not pid:
        print(f"[{prefix}] QUEUE ERROR: {json.dumps(res)[:600]}")
        return
    h = wait_history(pid)
    elapsed = time.time() - start
    st = h.get("status", {})
    print(f"[{prefix}] {st.get('status_str')} in {elapsed:.1f}s")
    if st.get("status_str") != "success":
        for m in st.get("messages", []):
            if m[0] == "execution_error":
                print(f"[{prefix}] ERROR: {m[1].get('exception_type')}: {m[1].get('exception_message')}")
    out = h.get("outputs", {}).get("14", {})
    print(f"[{prefix}] outputs: {out}")
    return elapsed


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("case")
    args = ap.parse_args()

    IMGS9 = [f"cr_ref{i}.png" for i in range(1, 10)]
    V56 = [f"cr_v56_{i:03d}.png" for i in range(1, 57)]
    V5 = [f"cr_v5_{i:02d}.png" for i in range(1, 6)]

    cases = {
        "img1":  dict(prefix="cr_img1",  images=IMGS9[:1]),
        "img3":  dict(prefix="cr_img3",  images=IMGS9[:3]),
        "img9":  dict(prefix="cr_img9",  images=IMGS9),
        "vid5":  dict(prefix="cr_vid5",  images=IMGS9[:1], video_dirs=[V5]),
        "vid56": dict(prefix="cr_vid56", images=IMGS9[:1], video_dirs=[V56]),
        "aud1":  dict(prefix="cr_aud1",  images=IMGS9[:1], audios=["cr_a1.wav"]),
        "audonly": dict(prefix="cr_audonly", audios=["cr_a1.wav"]),
        "full12": dict(prefix="cr_full12", images=IMGS9[:6],
                       video_dirs=[V56, V56, V56], audios=["cr_a1.wav", "cr_a2.wav", "cr_a3.wav"]),
    }
    if args.case not in cases:
        raise SystemExit(f"unknown case; pick from {list(cases)}")
    run(**cases[args.case])

# --- 追加の対照ケース（動画参照の内容を極端に変えて効果を確認する） ---
def _extra_cases():
    return {
        # 参照画像そのものを5枚並べた動画参照。実写フィギュアとは似ても似つかない内容なので、
        # 動画参照が本当に効いているならvid5とは全く違う出力になるはず。
        "vidX": dict(prefix="cr_vidX", images=["cr_ref1.png"],
                     video_dirs=[[f"cr_vx_0{i}.png" for i in range(1, 6)]]),
    }
