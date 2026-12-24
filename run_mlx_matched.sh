#!/bin/zsh
# MLX re-measurement with ComfyUI-matched sampling (turbo off, 20 steps).
#
# The original MLX numbers used turbo LoRA at 4 steps while ComfyUI ran 20 steps,
# so every cross-stack speed figure was comparing different amounts of work. These
# eight cases mirror comfy_r2v.py one-for-one, with sampling held identical.
set -e
cd ~/mmh3

run_case () {
  local label="$1"; shift
  .venv/bin/python build_req.py "$@" --turbo-off --steps 20 --out "/tmp/req_M${label}.json"

  nohup zsh ~/mmh3/watch.sh "M${label}" > /dev/null 2>&1 &
  local w=$!

  local start=$(date +%s)
  curl -s -X POST http://127.0.0.1:11234/v1/video/generations \
    -H "Content-Type: application/json" --data-binary "@/tmp/req_M${label}.json" \
    -o ~/mmh3-logs/matched-M${label}-response.json -w "HTTP:%{http_code}\n" --max-time 21600
  local end=$(date +%s)

  kill $w 2>/dev/null || true
  echo "[M${label}] ELAPSED: $((end-start))s" | tee -a ~/mmh3-logs/matched-timing.txt

  .venv/bin/python mux.py ~/mmh3-logs/matched-M${label}-response.json \
    ~/mmh3-logs/matched-M${label}-output.mp4 2>&1 | tail -1
}

# Ordered cheapest-first so the light cases land even if the machine gives out.
run_case img1    --images 1
run_case img3    --images 3
run_case img9    --images 9
run_case aud1    --images 1 --audio-file a1_kyuukei.wav
run_case audonly --audio-file a1_kyuukei.wav
run_case vid5    --images 1 --videos 1 --video-dir video_live5
run_case vid56   --images 1 --videos 1 --video-dir video_live56hi
run_case full12  --images 6 --videos 3 --video-dir video_live56hi --audios 3

echo "=== matched re-measurement done ===" | tee -a ~/mmh3-logs/matched-timing.txt
