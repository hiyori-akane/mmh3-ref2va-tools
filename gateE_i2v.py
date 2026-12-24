#!/usr/bin/env python3
"""Gate E: I2V test on MiniMax H3 via ComfyUI (native, port 8001).
Same 608x352/56 frames config as MLX R-1, using ref1_front_bust.png as the
first_frame, for a wall-clock speed comparison against MLX Ref2VA R-1 (148s).
"""
import json
import time
import urllib.request

COMFY = "http://127.0.0.1:8001"

PROMPT_TEXT = ("A young woman with long light pink hair, heart-shaped eyes, black ribbon "
               "choker, standing and smiling, gentle idle motion")

graph = {
    "1": {"class_type": "CLIPLoader", "inputs": {
        "clip_name": "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
        "type": "minimax", "device": "default"}},
    "2": {"class_type": "VAELoader", "inputs": {"vae_name": "minimax_h3_video_vae_fp16.safetensors"}},
    "3": {"class_type": "VAELoader", "inputs": {"vae_name": "minimax_h3_audio_vae_fp32.safetensors"}},
    "4": {"class_type": "UNETLoader", "inputs": {
        "unet_name": "minimax_h3_fl2va_pruned_bf16.safetensors", "weight_dtype": "default"}},
    "15": {"class_type": "LoadImage", "inputs": {"image": "ref1_front_bust.png"}},
    "5": {"class_type": "MiniMaxH3ImageToVideo", "inputs": {
        "clip": ["1", 0], "vae": ["2", 0], "first_frame": ["15", 0],
        "prompt": PROMPT_TEXT, "width": 608, "height": 352, "length": 56}},
    "6": {"class_type": "RandomNoise", "inputs": {"noise_seed": 20260813}},
    "7": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "res_multistep"}},
    "8": {"class_type": "BasicScheduler", "inputs": {
        "model": ["4", 0], "scheduler": "simple", "steps": 20, "denoise": 1.0}},
    "9": {"class_type": "BasicGuider", "inputs": {"model": ["4", 0], "conditioning": ["5", 0]}},
    "10": {"class_type": "SamplerCustomAdvanced", "inputs": {
        "noise": ["6", 0], "guider": ["9", 0], "sampler": ["7", 0],
        "sigmas": ["8", 0], "latent_image": ["5", 1]}},
    "11": {"class_type": "VAEDecode", "inputs": {"samples": ["10", 0], "vae": ["2", 0]}},
    "12": {"class_type": "VAEDecodeAudio", "inputs": {"samples": ["10", 0], "vae": ["3", 0]}},
    "13": {"class_type": "CreateVideo", "inputs": {"images": ["11", 0], "audio": ["12", 0], "fps": 24}},
    "14": {"class_type": "SaveVideo", "inputs": {
        "video": ["13", 0], "filename_prefix": "gateE_i2v", "format": "auto", "codec": "auto"}},
}


def queue_prompt(g, client_id):
    payload = json.dumps({"prompt": g, "client_id": client_id}).encode()
    req = urllib.request.Request(f"{COMFY}/prompt", data=payload, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req) as resp:
        return json.loads(resp.read())


def wait_history(prompt_id, timeout=1200):
    start = time.time()
    while time.time() - start < timeout:
        with urllib.request.urlopen(f"{COMFY}/history/{prompt_id}") as resp:
            h = json.loads(resp.read())
        if prompt_id in h:
            return h[prompt_id]
        time.sleep(3)
    raise TimeoutError(f"prompt {prompt_id} did not finish in {timeout}s")


if __name__ == "__main__":
    client_id = "gateE-i2v"
    start = time.time()
    result = queue_prompt(graph, client_id)
    pid = result.get("prompt_id")
    if not pid:
        print("QUEUE ERROR:", json.dumps(result, indent=2))
        raise SystemExit(1)
    print(f"queued as {pid}")
    h = wait_history(pid)
    elapsed = time.time() - start
    print(f"ELAPSED: {elapsed:.1f}s")
    print("status:", h.get("status"))
    print("outputs:", json.dumps(h.get("outputs", {}), indent=2))
