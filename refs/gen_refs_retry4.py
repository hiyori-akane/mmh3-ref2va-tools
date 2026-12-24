#!/usr/bin/env python3
"""v5: ref8 = v2's weighted back-view camera phrase (which DID achieve the angle)
+ v3/v4's anti-blowout / color-lock negative prompt additions.
ref9 = fresh close-up attempt with reduced strength on the two LoRAs that seem to
be enforcing a standard bust-up composition (ponyv4, spo_sdxl), plus stronger
macro/crop language and negative against portrait/bust framing.
"""
from gen_refs import CKPT, SEED, STEPS, CFG, SAMPLER, SCHEDULER, WIDTH, HEIGHT, queue_prompt, wait_history

POS_FIXED = """masterpiece, best quality, very aesthetic, ultra-detailed, beautiful detailed eyes, beautiful detailed face,

plain light gray background, simple background, seamless studio backdrop, no scenery,

soft anime illustration, pastel color palette, vibrant pastel tones, clean bright atmosphere,

1girl, solo, young woman, balanced proportions, large breasts,

standing, weight on one leg, contrapposto, one hand lightly on hip,

off-shoulder white knit sweater, bare shoulders, exposed collarbone, pink pleated mini skirt, black thighhighs, zettai ryouiki, black ribbon choker, heart-shaped hair clip, white sneakers,

long light pink hair, straight long hair, light eyebrows, slightly pink cheeks, soft blush,

no main lines, soft cel shading, subtle gradient shading, glossy highlights,

soft even lighting, diffused light, soft frontal key light, light bloom,

{camera}

cute, charming, bright and clean,

F2n5ia,"""

NEG_FIXED = """worst quality, low quality, normal quality, jpeg artifacts, blurry, lowres,

bad anatomy, bad hands, missing fingers, extra digits, fewer digits, extra limbs, malformed limbs, deformed, disfigured, bad proportions,

sitting, lying down, crouching,

thick lineart, sketchy lines, flat shading only, monochrome,

harsh shadows, strong contrast, dramatic dark lighting, gloomy,

photorealistic, realistic skin texture, 3d render,

busy background, cluttered background, multiple girls, 2girls, extra face, duplicate face, scenery, outdoor background,

text, watermark, logo, signature,

nsfw, nude, cleavage, exposed breasts, unbuttoned, see-through, wet clothes,

white hair, colorless hair, discolored hair, overexposed, blown out highlights, washed out colors, low contrast,

{shot_neg}"""

REF8_CAMERA = "(from behind, back view, facing away from viewer, back of head visible, long hair from behind:1.4),"
REF8_NEG = "full body, wide shot, long shot, front view, facing viewer, looking at viewer, looking back, profile, (facing viewer:1.3),"

REF9_CAMERA = "(extreme close-up, macro shot, cropped head, cropped face, focus on neck and upper chest, black ribbon choker filling the frame, heart-shaped hair clip visible at frame edge, detailed clothing texture, knit fabric texture:1.5), product photography framing, tight crop,"
REF9_NEG = "full body, wide shot, long shot, cowboy shot, from behind, profile, full face, whole face visible, portrait, bust shot, upper body, headshot, medium shot,"

# ponyv4 / spo_sdxl seem to enforce a standard bust-up composition; lower their
# strength for ref9 only so the macro/crop instruction has more room to act.
LORAS_REF9 = [
    ("add-detail-xl.safetensors", 1.5),
    ("ponyv4_noob1_2_adamW-000017.safetensors", 0.4),
    ("spo_sdxl_10ep_4k-data_lora_webui.safetensors", 0.4),
    ("Fantia_jap_style.safetensors", 0.6),
]
LORAS_REF8 = [
    ("add-detail-xl.safetensors", 1.5),
    ("ponyv4_noob1_2_adamW-000017.safetensors", 1.0),
    ("spo_sdxl_10ep_4k-data_lora_webui.safetensors", 1.0),
    ("Fantia_jap_style.safetensors", 0.6),
]


def build_graph(camera, shot_neg, loras, filename_prefix):
    g = {}
    g["4"] = {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": CKPT}}
    model_link = ["4", 0]
    clip_link = ["4", 1]
    for i, (lora_name, strength) in enumerate(loras):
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
    g["9"] = {"class_type": "SaveImage", "inputs": {"images": ["8", 0], "filename_prefix": filename_prefix + "_v5"}}
    return g


def main():
    client_id = "mmh3-ref-gen-retry4"
    jobs = [
        ("ref8_back", REF8_CAMERA, REF8_NEG, LORAS_REF8),
        ("ref9_outfit_detail", REF9_CAMERA, REF9_NEG, LORAS_REF9),
    ]
    for name, camera, shot_neg, loras in jobs:
        graph = build_graph(camera, shot_neg, loras, name)
        result = queue_prompt(graph, client_id)
        pid = result["prompt_id"]
        print(f"[{name}] queued as {pid}")
        h = wait_history(pid)
        outputs = h.get("outputs", {})
        img_info = outputs.get("9", {}).get("images", [])
        print(f"[{name}] status={h.get('status',{}).get('status_str')} images={img_info}")


if __name__ == "__main__":
    main()
