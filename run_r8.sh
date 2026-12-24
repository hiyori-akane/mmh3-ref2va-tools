#!/bin/zsh
# R-8: does the photo->anime domain gap explain the missing motion transfer?
# Identical inputs to R-4 except the video reference frames, and this time the
# frame count is exactly 5 so nothing is silently truncated. R-8a is the
# live-action baseline on those same 5 frames; R-8b swaps in the anime versions.
set -e
cd ~/mmh3

for pair in "video_live5:R8a" "video_anime5:R8b"; do
  DIR="${pair%%:*}"
  LABEL="${pair##*:}"

  .venv/bin/python - "$DIR" "/tmp/req_${LABEL}.json" <<'PY'
import base64, json, sys
from pathlib import Path

vdir, out = sys.argv[1], sys.argv[2]
refs = Path.home() / "mmh3" / "refs"

img = base64.b64encode((refs / "ref1_front_bust.png").read_bytes()).decode()
frames = [base64.b64encode(f.read_bytes()).decode()
          for f in sorted((refs / vdir).glob("frame_*.png"))]

d = {
    "prompt": ("A young woman with long light pink hair, heart-shaped eyes, black ribbon "
               "choker, standing and smiling, gentle idle motion, matching "
               "<Picture 1> <Video 1>"),
    "width": 608, "height": 352, "num_frames": 56,
    "turbo": True, "audio": True, "seed": 20260813, "chain_windows": 1,
    "ref_images": [img],
    "ref_videos": [{"frames": frames}],
}
Path(out).write_text(json.dumps(d))
print(f"{vdir}: {len(frames)} frames -> {out}")
PY

  nohup zsh ~/mmh3/watch.sh "$LABEL" > /dev/null 2>&1 &
  WATCH_PID=$!

  START=$(date +%s)
  curl -s -X POST http://127.0.0.1:11234/v1/video/generations \
    -H "Content-Type: application/json" \
    --data-binary "@/tmp/req_${LABEL}.json" \
    -o ~/mmh3-logs/gateD-${LABEL}-response.json -w "HTTP:%{http_code}\n" --max-time 900
  END=$(date +%s)

  kill $WATCH_PID 2>/dev/null || true
  echo "[$LABEL] $DIR ELAPSED: $((END-START))s" | tee -a ~/mmh3-logs/gateD-R8-timing.txt

  .venv/bin/python mux.py ~/mmh3-logs/gateD-${LABEL}-response.json \
    ~/mmh3-logs/gateD-${LABEL}-output.mp4 2>&1 | tail -1
done

echo "=== R-8 done ==="
