#!/usr/bin/env python3
"""Generate the 9 Hiyori Akane Ref2VA reference images via ComfyUI's HTTP API."""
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
WIDTH, HEIGHT = 832, 1216

POS_FIXED = """masterpiece, best quality, very aesthetic, ultra-detailed, beautiful detailed eyes, beautiful detailed face,

plain light gray background, simple background, seamless studio backdrop, no scenery,

soft anime illustration, pastel color palette, vibrant pastel tones, clean bright atmosphere,

1girl, solo, young woman, balanced proportions, large breasts,

standing, weight on one leg, contrapposto, one hand lightly on hip, heart-shaped pupils, heart in eyes, sparkling eyes,

soft smile, gentle happy expression, closed mouth, pink eyes,

off-shoulder white knit sweater, bare shoulders, exposed collarbone, pink pleated mini skirt, black thighhighs, zettai ryouiki, black ribbon choker, heart-shaped hair clip, white sneakers,

long light pink hair, straight long hair, light eyebrows, slightly pink cheeks, soft blush,

no main lines, soft cel shading, subtle gradient shading, glossy highlights,

soft even lighting, diffused light, soft frontal key light, light bloom,

{camera}

cute, charming, bright and clean,

F2n5ia,"""

NEG_FIXED = """worst quality, low quality, normal quality, jpeg artifacts, blurry, lowres,

bad anatomy, bad hands, missing fingers, extra digits, fewer digits, extra limbs, malformed limbs, deformed, disfigured, bad proportions,

bad eyes, asymmetric eyes, cross-eyed, closed eyes, half-closed eyes, extra eyes,

sitting, lying down, crouching,

thick lineart, sketchy lines, flat shading only, monochrome,

harsh shadows, strong contrast, dramatic dark lighting, gloomy,

photorealistic, realistic skin texture, 3d render,

busy background, cluttered background, multiple girls, scenery, outdoor background,

sad, angry, crying, expressionless,

text, watermark, logo, signature,

nsfw, nude, cleavage, exposed breasts, unbuttoned, see-through, wet clothes,

{shot_neg}"""

SHOTS = [
    ("ref1_front_bust", "upper body, front view, facing viewer, looking at viewer, eye level, centered composition, shallow depth of field,",
     "full body, wide shot, long shot, small face, cowboy shot, thigh-up shot, from behind, from side, profile,"),
    ("ref2_3q_left", "upper body, three-quarter view, body turned slightly to the left, looking at viewer, eye level, shallow depth of field,",
     "full body, wide shot, long shot, small face, cowboy shot, thigh-up shot, from behind, profile,"),
    ("ref3_3q_right", "upper body, three-quarter view, body turned slightly to the right, looking at viewer, eye level, shallow depth of field,",
     "full body, wide shot, long shot, small face, cowboy shot, thigh-up shot, from behind, profile,"),
    ("ref4_profile", "upper body, profile, from side, facing to the side, looking to the side, eye level, side view of face,",
     "full body, wide shot, long shot, small face, cowboy shot, thigh-up shot, front view, facing viewer, looking at viewer, from behind,"),
    ("ref5_fullbody_front", "full body, standing, front view, facing viewer, looking at viewer, eye level, full figure visible, feet visible, head to toe,",
     "close-up, portrait, face focus, cropped legs, cropped feet, out of frame, from behind, from side, profile,"),
    ("ref6_fullbody_3q", "full body, standing, three-quarter view, body turned slightly to the left, looking at viewer, full figure visible, feet visible, head to toe,",
     "close-up, portrait, face focus, cropped legs, cropped feet, out of frame, from behind, profile,"),
    ("ref7_face_closeup", "close-up, portrait, face focus, front view, looking at viewer, detailed face, detailed eyes, eye level,",
     "full body, wide shot, long shot, small face, cowboy shot, thigh-up shot, from behind, from side, profile,"),
    ("ref8_back", "from behind, back view, facing away from viewer, back of head visible, long hair from behind, upper body, eye level,",
     "full body, wide shot, long shot, front view, facing viewer, looking at viewer, looking back, profile,"),
    ("ref9_outfit_detail", "close-up, focus on accessories, black ribbon choker, heart-shaped hair clip, detailed clothing texture, knit fabric texture, shallow depth of field, eye level,",
     "full body, wide shot, long shot, cowboy shot, from behind, profile,"),
]

LORAS = [
    ("add-detail-xl.safetensors", 1.5),
    ("ponyv4_noob1_2_adamW-000017.safetensors", 1.0),
    ("spo_sdxl_10ep_4k-data_lora_webui.safetensors", 1.0),
    ("Fantia_jap_style.safetensors", 0.6),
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
                "model": model_link,
                "clip": clip_link,
                "lora_name": lora_name,
                "strength_model": strength,
                "strength_clip": strength,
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
            "model": model_link,
            "positive": ["6", 0],
            "negative": ["7", 0],
            "latent_image": ["5", 0],
            "seed": SEED,
            "steps": STEPS,
            "cfg": CFG,
            "sampler_name": SAMPLER,
            "scheduler": SCHEDULER,
            "denoise": 1.0,
        },
    }
    g["8"] = {"class_type": "VAEDecode", "inputs": {"samples": ["3", 0], "vae": ["4", 2]}}
    g["9"] = {"class_type": "SaveImage", "inputs": {"images": ["8", 0], "filename_prefix": filename_prefix}}
    return g


def queue_prompt(graph, client_id):
    payload = json.dumps({"prompt": graph, "client_id": client_id}).encode()
    req = urllib.request.Request(f"{COMFY}/prompt", data=payload, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req) as resp:
        return json.loads(resp.read())


def wait_history(prompt_id, timeout=600):
    start = time.time()
    while time.time() - start < timeout:
        with urllib.request.urlopen(f"{COMFY}/history/{prompt_id}") as resp:
            h = json.loads(resp.read())
        if prompt_id in h:
            return h[prompt_id]
        time.sleep(2)
    raise TimeoutError(f"prompt {prompt_id} did not finish in {timeout}s")


def main():
    client_id = "mmh3-ref-gen"
    for name, camera, shot_neg in SHOTS:
        graph = build_graph(camera, shot_neg, name)
        result = queue_prompt(graph, client_id)
        pid = result["prompt_id"]
        print(f"[{name}] queued as {pid}")
        h = wait_history(pid)
        status = h.get("status", {})
        outputs = h.get("outputs", {})
        img_info = outputs.get("9", {}).get("images", [])
        print(f"[{name}] status={status.get('status_str')} images={img_info}")


if __name__ == "__main__":
    main()
