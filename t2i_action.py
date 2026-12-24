#!/usr/bin/env python3
"""Generate a 5-frame action sequence with t2i for use as a Ref2VA video reference.

Unlike R-8 (which converted live-action footage), these frames are born in the
target domain, so nothing about the reference is out-of-distribution. The pose
block is the only variable and it is placed early in the prompt -- position-based
emphasis, which is what actually worked when steering camera/pose during the
reference-image generation. Motion is deliberately large: the character crouches,
launches, peaks mid-air, falls and lands, travelling left -> right across frame.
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
WIDTH, HEIGHT = 1216, 704   # downscaled to 608x352 afterwards

# Everything except {pose} is frozen across the five frames.
POSITIVE = """masterpiece, best quality, very aesthetic, ultra-detailed, beautiful detailed eyes, beautiful detailed face,

soft anime illustration, pastel color palette, vibrant pastel tones, clean bright atmosphere,
no main lines, soft cel shading, subtle gradient shading, glossy highlights,
soft even lighting, diffused light, light bloom,

plain light gray background, simple background, seamless studio backdrop, no scenery,

{pose}

1girl, solo, young woman, balanced proportions, large breasts,
long light pink hair, straight long hair, light eyebrows, pink eyes, heart-shaped pupils,
off-shoulder white knit sweater, bare shoulders, pink pleated mini skirt, black thighhighs,
zettai ryouiki, black ribbon choker, heart-shaped hair clip, white sneakers,

dynamic action shot, energetic, cute, charming, bright and clean,

F2n5ia,"""

NEGATIVE = """worst quality, low quality, normal quality, jpeg artifacts, blurry, lowres,

bad anatomy, bad hands, missing fingers, extra digits, fewer digits, extra limbs, malformed limbs,
deformed, disfigured, bad proportions,

close-up, portrait, face focus, bust shot, upper body, headshot, cropped legs, cropped feet, out of frame,

static pose, standing still, motionless,

thick lineart, sketchy lines, flat shading only, monochrome,
harsh shadows, strong contrast, dramatic dark lighting, gloomy,
photorealistic, realistic skin texture, 3d render,
busy background, cluttered background, multiple girls, 2girls, scenery, outdoor background,
text, watermark, logo, signature,
nsfw, nude, exposed breasts, see-through,"""

# Five beats of one jump, with the subject also travelling across the frame so
# there is translation as well as pose change for the motion metrics to see.
POSES = [
    ("t2i5_01", "full body, wide shot, crouching low to the ground, knees deeply bent, "
                "gathering energy before a jump, leaning forward, arms drawn back, "
                "positioned at the far left of the frame, head to toe visible,"),
    ("t2i5_02", "full body, wide shot, pushing off the ground, launching upward, "
                "legs extending, arms swinging up, body leaning into the leap, hair lifting, "
                "positioned at the left of the frame, head to toe visible,"),
    ("t2i5_03", "full body, wide shot, at the apex of a high jump, airborne, feet far off the ground, "
                "arms spread wide open, legs apart, back arched, hair flying upward, skirt fluttering, "
                "positioned at the center of the frame, head to toe visible,"),
    ("t2i5_04", "full body, wide shot, falling back down from the jump, twisting mid-air, "
                "one arm up one arm out, legs tucked, hair swirling, "
                "positioned at the right of the frame, head to toe visible,"),
    ("t2i5_05", "full body, wide shot, landing on the ground, one knee bent deep, one leg extended, "
                "one hand touching the floor, dynamic landing pose, hair settling, "
                "positioned at the far right of the frame, head to toe visible,"),
]

LORAS = [
    ("add-detail-xl.safetensors", 1.5),
    ("ponyv4_noob1_2_adamW-000017.safetensors", 1.0),
    ("spo_sdxl_10ep_4k-data_lora_webui.safetensors", 1.0),
    ("Fantia_jap_style.safetensors", 0.6),
]


def build_graph(pose, prefix):
    g = {"4": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": CKPT}}}
    model_link, clip_link = ["4", 0], ["4", 1]
    for i, (lora_name, strength) in enumerate(LORAS):
        nid = f"lora{i}"
        g[nid] = {"class_type": "LoraLoader", "inputs": {
            "model": model_link, "clip": clip_link, "lora_name": lora_name,
            "strength_model": strength, "strength_clip": strength}}
        model_link, clip_link = [nid, 0], [nid, 1]

    g["6"] = {"class_type": "CLIPTextEncode",
              "inputs": {"clip": clip_link, "text": POSITIVE.format(pose=pose)}}
    g["7"] = {"class_type": "CLIPTextEncode", "inputs": {"clip": clip_link, "text": NEGATIVE}}
    g["5"] = {"class_type": "EmptyLatentImage",
              "inputs": {"width": WIDTH, "height": HEIGHT, "batch_size": 1}}
    g["3"] = {"class_type": "KSampler", "inputs": {
        "model": model_link, "positive": ["6", 0], "negative": ["7", 0], "latent_image": ["5", 0],
        "seed": SEED, "steps": STEPS, "cfg": CFG,
        "sampler_name": SAMPLER, "scheduler": SCHEDULER, "denoise": 1.0}}
    g["8"] = {"class_type": "VAEDecode", "inputs": {"samples": ["3", 0], "vae": ["4", 2]}}
    g["9"] = {"class_type": "SaveImage", "inputs": {"images": ["8", 0], "filename_prefix": prefix}}
    return g


def queue_prompt(g):
    payload = json.dumps({"prompt": g, "client_id": "mmh3-t2i"}).encode()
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", type=int, help="generate just this frame number (1-5)")
    args = ap.parse_args()

    todo = POSES if args.only is None else [POSES[args.only - 1]]
    for prefix, pose in todo:
        res = queue_prompt(build_graph(pose, prefix))
        pid = res.get("prompt_id")
        if not pid:
            print("QUEUE ERROR:", json.dumps(res)[:500])
            continue
        h = wait_history(pid)
        imgs = h.get("outputs", {}).get("9", {}).get("images", [])
        print(f"[{prefix}] {h.get('status',{}).get('status_str')} -> {imgs}")


if __name__ == "__main__":
    main()
