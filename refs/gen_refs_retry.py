#!/usr/bin/env python3
"""Retry ref4/ref8/ref9 with stronger camera-block emphasis (A1111-style (text:weight))."""
import json
import time
import urllib.request

from gen_refs import POS_FIXED, NEG_FIXED, LORAS, CKPT, SEED, STEPS, CFG, SAMPLER, SCHEDULER, WIDTH, HEIGHT, queue_prompt, wait_history

COMFY = "http://127.0.0.1:8000"

RETRY_SHOTS = [
    ("ref4_profile", "(upper body, profile, from side, facing to the side, looking to the side, eye level, side view of face:1.4),",
     "full body, wide shot, long shot, small face, cowboy shot, thigh-up shot, front view, facing viewer, looking at viewer, from behind, (looking at viewer:1.3),"),
    ("ref8_back", "(from behind, back view, facing away from viewer, back of head visible, long hair from behind, upper body, eye level:1.4),",
     "full body, wide shot, long shot, front view, facing viewer, looking at viewer, looking back, profile, (facing viewer:1.3),"),
    ("ref9_outfit_detail", "(close-up, focus on accessories, black ribbon choker, heart-shaped hair clip, detailed clothing texture, knit fabric texture, shallow depth of field, eye level:1.4),",
     "full body, wide shot, long shot, cowboy shot, from behind, profile,"),
]


def build_graph(camera, shot_neg, filename_prefix):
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
    g["6"] = {"class_type": "CLIPTextEncode", "inputs": {"clip": clip_link, "text": POS_FIXED.format(camera=camera)}}
    g["7"] = {"class_type": "CLIPTextEncode", "inputs": {"clip": clip_link, "text": NEG_FIXED.format(shot_neg=shot_neg)}}
    g["5"] = {"class_type": "EmptyLatentImage", "inputs": {"width": WIDTH, "height": HEIGHT, "batch_size": 1}}
    g["3"] = {
        "class_type": "KSampler",
        "inputs": {
            "model": model_link, "positive": ["6", 0], "negative": ["7", 0], "latent_image": ["5", 0],
            "seed": SEED, "steps": STEPS, "cfg": CFG, "sampler_name": SAMPLER, "scheduler": SCHEDULER, "denoise": 1.0,
        },
    }
    g["8"] = {"class_type": "VAEDecode", "inputs": {"samples": ["3", 0], "vae": ["4", 2]}}
    g["9"] = {"class_type": "SaveImage", "inputs": {"images": ["8", 0], "filename_prefix": filename_prefix + "_v2"}}
    return g


def main():
    client_id = "mmh3-ref-gen-retry"
    for name, camera, shot_neg in RETRY_SHOTS:
        graph = build_graph(camera, shot_neg, name)
        result = queue_prompt(graph, client_id)
        pid = result["prompt_id"]
        print(f"[{name}] queued as {pid}")
        h = wait_history(pid)
        outputs = h.get("outputs", {})
        img_info = outputs.get("9", {}).get("images", [])
        print(f"[{name}] status={h.get('status',{}).get('status_str')} images={img_info}")


if __name__ == "__main__":
    main()
