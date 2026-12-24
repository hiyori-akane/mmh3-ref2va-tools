#!/usr/bin/env python3
"""Retry v4: ref8 and ref9 only.
ref8: drop face-expression tags that logically conflict with 'facing away' (can't
      see heart-eyes/smile from behind) instead of fighting them with weight/position.
ref9: force a tighter crop that physically excludes most of the face so the
      choker/hairclip/fabric become the actual subject, not just visible-in-frame.
"""
from gen_refs import LORAS, CKPT, SEED, STEPS, CFG, SAMPLER, SCHEDULER, WIDTH, HEIGHT, queue_prompt, wait_history

BASE_TOP = """masterpiece, best quality, very aesthetic, ultra-detailed, beautiful detailed eyes, beautiful detailed face,

plain light gray background, simple background, seamless studio backdrop, no scenery,

soft anime illustration, pastel color palette, vibrant pastel tones, clean bright atmosphere,

1girl, solo, young woman, balanced proportions, large breasts,

long light pink hair, straight long hair, light eyebrows,

off-shoulder white knit sweater, bare shoulders, exposed collarbone, pink pleated mini skirt, black thighhighs, zettai ryouiki, black ribbon choker, heart-shaped hair clip, white sneakers,

no main lines, soft cel shading, subtle gradient shading, glossy highlights,

soft even lighting, diffused light, soft frontal key light, light bloom,

{camera}

cute, charming, bright and clean,

F2n5ia,"""

NEG_BASE = """worst quality, low quality, normal quality, jpeg artifacts, blurry, lowres,

bad anatomy, bad hands, missing fingers, extra digits, fewer digits, extra limbs, malformed limbs, deformed, disfigured, bad proportions,

sitting, lying down, crouching,

thick lineart, sketchy lines, flat shading only, monochrome,

harsh shadows, strong contrast, dramatic dark lighting, gloomy,

photorealistic, realistic skin texture, 3d render,

busy background, cluttered background, multiple girls, 2girls, extra face, duplicate face, scenery, outdoor background,

text, watermark, logo, signature,

nsfw, nude, cleavage, exposed breasts, unbuttoned, see-through, wet clothes,

white hair, colorless hair, discolored hair, overexposed, blown out highlights,

{shot_neg}"""

SHOTS = [
    (
        "ref8_back",
        BASE_TOP.format(camera="standing, weight on one leg, contrapposto, from behind, back view, facing away from viewer, back of head visible, long hair cascading down the back, upper body, eye level, unseen face, face turned away,"),
        "full body, wide shot, long shot, front view, facing viewer, looking at viewer, looking back, profile, visible face, face visible, eye contact, heart-shaped pupils, smile, expression,",
    ),
    (
        "ref9_outfit_detail",
        BASE_TOP.format(camera="extreme close-up, macro shot, cropped head, cropped face, top of head out of frame, focus on neck and upper chest, black ribbon choker filling the frame, heart-shaped hair clip visible at frame edge, detailed clothing texture, knit fabric texture, shallow depth of field, product photography framing,"),
        "full body, wide shot, long shot, cowboy shot, from behind, profile, full face, whole face visible, eyes, face focus, portrait,",
    ),
]


def build_graph(pos_text, shot_neg, filename_prefix):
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
    g["6"] = {"class_type": "CLIPTextEncode", "inputs": {"clip": clip_link, "text": pos_text}}
    g["7"] = {"class_type": "CLIPTextEncode", "inputs": {"clip": clip_link, "text": NEG_BASE.format(shot_neg=shot_neg)}}
    g["5"] = {"class_type": "EmptyLatentImage", "inputs": {"width": WIDTH, "height": HEIGHT, "batch_size": 1}}
    g["3"] = {
        "class_type": "KSampler",
        "inputs": {
            "model": model_link, "positive": ["6", 0], "negative": ["7", 0], "latent_image": ["5", 0],
            "seed": SEED, "steps": STEPS, "cfg": CFG, "sampler_name": SAMPLER, "scheduler": SCHEDULER, "denoise": 1.0,
        },
    }
    g["8"] = {"class_type": "VAEDecode", "inputs": {"samples": ["3", 0], "vae": ["4", 2]}}
    g["9"] = {"class_type": "SaveImage", "inputs": {"images": ["8", 0], "filename_prefix": filename_prefix + "_v4"}}
    return g


def main():
    client_id = "mmh3-ref-gen-retry3"
    for name, pos_text, shot_neg in SHOTS:
        graph = build_graph(pos_text, shot_neg, name)
        result = queue_prompt(graph, client_id)
        pid = result["prompt_id"]
        print(f"[{name}] queued as {pid}")
        h = wait_history(pid)
        outputs = h.get("outputs", {})
        img_info = outputs.get("9", {}).get("images", [])
        print(f"[{name}] status={h.get('status',{}).get('status_str')} images={img_info}")


if __name__ == "__main__":
    main()
