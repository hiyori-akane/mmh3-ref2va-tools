#!/usr/bin/env python3
"""Build a /v1/video/generations request JSON for Gate D cases R-4..R-7.

ref_videos entries are {"frames": [base64 PNG, ...]} per the API's own
validation strings; ref_audios are base64 WAV strings.
"""
import argparse
import base64
import json
from pathlib import Path

REFS = Path.home() / "mmh3" / "refs"

IMAGE_ORDER = [
    "ref1_front_bust", "ref2_3q_left", "ref3_3q_right",
    "ref4_profile", "ref5_fullbody_front", "ref6_fullbody_3q",
    "ref7_face_closeup", "ref8_back", "ref9_outfit_detail",
]
VIDEO_DIRS = ["v1", "v2", "v3"]
AUDIO_FILES = ["a1_kyuukei.wav", "a2_chottosoko.wav", "a3_mochiron.wav"]

BASE_PROMPT = ("A young woman with long light pink hair, heart-shaped eyes, black ribbon "
               "choker, standing and smiling, gentle idle motion")


def b64(path):
    return base64.b64encode(Path(path).read_bytes()).decode()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", type=int, default=0)
    ap.add_argument("--videos", type=int, default=0)
    ap.add_argument("--audios", type=int, default=0)
    ap.add_argument("--audio-file", help="use one specific audio file instead of the first N")
    ap.add_argument("--video-dir",
                    help="use this frame directory for every video slot instead of v1/v2/v3. "
                         "Needed to match ComfyUI's full12, which feeds the same 56-frame clip "
                         "into all three slots (the default v1..v3 are 16-frame extractions that "
                         "the 17k+5 ladder truncates to 5).")
    ap.add_argument("--turbo-off", action="store_true",
                    help="disable the turbo LoRA. Needed to match ComfyUI, which has no "
                         "turbo path for H3 and always samples the full schedule.")
    ap.add_argument("--steps", type=int,
                    help="sampler steps (turbo defaults to 4; ComfyUI's template uses 20)")
    ap.add_argument("--width", type=int, default=608)
    ap.add_argument("--height", type=int, default=352)
    ap.add_argument("--num-frames", type=int, default=56)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    placeholders = []
    d = {
        "width": args.width, "height": args.height, "num_frames": args.num_frames,
        "turbo": not args.turbo_off, "audio": True, "seed": 20260813,
        "chain_windows": 1,
    }
    if args.steps:
        d["steps"] = args.steps

    if args.images:
        imgs = []
        for i, name in enumerate(IMAGE_ORDER[:args.images], start=1):
            imgs.append(b64(REFS / f"{name}.png"))
            placeholders.append(f"<Picture {i}>")
        d["ref_images"] = imgs

    if args.videos:
        vids = []
        for i in range(1, args.videos + 1):
            if args.video_dir:
                src = REFS / args.video_dir
            else:
                src = REFS / "video_frames" / VIDEO_DIRS[i - 1]
            frames = sorted(src.glob("frame_*.png"))
            vids.append({"frames": [b64(f) for f in frames]})
            placeholders.append(f"<Video {i}>")
        d["ref_videos"] = vids

    if args.audio_file:
        d["ref_audios"] = [b64(REFS / "audio" / args.audio_file)]
        placeholders.append("<Audio 1>")
    elif args.audios:
        auds = []
        for i, af in enumerate(AUDIO_FILES[:args.audios], start=1):
            auds.append(b64(REFS / "audio" / af))
            placeholders.append(f"<Audio {i}>")
        d["ref_audios"] = auds

    d["prompt"] = BASE_PROMPT + (", matching " + " ".join(placeholders) if placeholders else "")

    Path(args.out).write_text(json.dumps(d))
    size_mb = Path(args.out).stat().st_size / 1024 / 1024
    print(f"wrote {args.out} ({size_mb:.1f} MB)")
    print(f"  images={args.images} videos={args.videos} "
          f"audios={1 if args.audio_file else args.audios}")
    print(f"  prompt: {d['prompt']}")


if __name__ == "__main__":
    main()
