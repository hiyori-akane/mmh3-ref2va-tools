#!/usr/bin/env python3
"""
Ref2VA/FL2VA response JSON -> MP4 muxer.

mlx-serve's /v1/video/generations returns a FLAT JSON object (not nested):
  {frames, height, width, fps, format:"rgb8", data: base64 raw RGB8,
   audio_sample_rate, audio_channels, audio_format:"pcm_s16le", audio_data: base64 PCM}
Not an mp4 container. This script pipes both streams through ffmpeg to produce
a playable H.264/AAC mp4.

Usage: mux.py <response.json> <out.mp4>
"""
import argparse
import base64
import json
import subprocess
import sys
import tempfile
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("response_json")
    ap.add_argument("out_mp4")
    args = ap.parse_args()

    d = json.loads(Path(args.response_json).read_text())

    num_frames = d["frames"]
    height = d["height"]
    width = d["width"]
    fps = d.get("fps", 24)

    frame_bytes = base64.b64decode(d["data"])
    expected = num_frames * height * width * 3
    if len(frame_bytes) != expected:
        print(
            f"WARN: frame byte count {len(frame_bytes)} != expected {expected} "
            f"(num_frames={num_frames}, h={height}, w={width})",
            file=sys.stderr,
        )

    # A numerically blown-up run still returns HTTP 200 with a full-size payload,
    # so the only way to catch it is to look at the pixels. Refuse to write an
    # mp4 that is entirely black -- silently muxing one cost hours of wasted work.
    if max(frame_bytes) == 0:
        sys.exit("ERROR: every pixel is 0 -- the generation blew up (black output). "
                 "Not writing an mp4.")
    if d.get("audio_data"):
        pcm = base64.b64decode(d["audio_data"])
        saturated = sum(1 for i in range(0, min(len(pcm), 40000), 2)
                        if pcm[i:i+2] in (b"\xff\x7f", b"\x00\x80"))
        if saturated > 0.9 * (min(len(pcm), 40000) // 2):
            print("WARN: audio is pinned at the int16 rails -- likely the same blow-up.",
                  file=sys.stderr)

    with tempfile.TemporaryDirectory() as tmp:
        video_raw = Path(tmp) / "video.rgb"
        video_raw.write_bytes(frame_bytes)

        cmd = [
            "ffmpeg", "-y",
            "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{width}x{height}", "-r", str(fps),
            "-i", str(video_raw),
        ]

        if d.get("audio_data"):
            audio_raw = Path(tmp) / "audio.pcm"
            audio_raw.write_bytes(base64.b64decode(d["audio_data"]))
            sample_rate = d.get("audio_sample_rate", 32000)
            channels = d.get("audio_channels", 2)
            cmd += [
                "-f", "s16le", "-ar", str(sample_rate), "-ac", str(channels),
                "-i", str(audio_raw),
                "-c:v", "libx264", "-pix_fmt", "yuv420p",
                "-c:a", "aac",
                "-shortest",
            ]
        else:
            cmd += ["-c:v", "libx264", "-pix_fmt", "yuv420p"]

        cmd.append(args.out_mp4)

        subprocess.run(cmd, check=True)

    print(f"wrote {args.out_mp4}")


if __name__ == "__main__":
    main()
