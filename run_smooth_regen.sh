#!/bin/zsh
# Re-generation script for cases that previously only had 4-step turbo LoRA runs.
# All runs use non-turbo 20-step sampling for smooth, artifact-free illustration quality.
# Existing turbo video files are preserved untouched.

set -e
cd ~/mmh3

LOGS=~/mmh3-logs
TIMING="$LOGS/smooth-regen-timing.txt"

echo "=== Smooth Re-generation started at $(date) ===" | tee -a "$TIMING"

run_case () {
  local label="$1"; shift
  local out_mp4_name="$1"; shift
  local req_file="/tmp/req_M${label}.json"
  local resp_file="$LOGS/matched-M${label}-response.json"
  local mp4_file="$LOGS/${out_mp4_name}"

  echo "\n========================================================" | tee -a "$TIMING"
  echo "Starting [${label}] -> ${out_mp4_name} ($(date))" | tee -a "$TIMING"
  echo "========================================================" | tee -a "$TIMING"

  .venv/bin/python build_req.py "$@" --turbo-off --steps 20 --out "$req_file"

  nohup zsh ~/mmh3/watch.sh "M${label}" > /dev/null 2>&1 &
  local w=$!

  local start=$(date +%s)
  curl -s -X POST http://127.0.0.1:11234/v1/video/generations \
    -H "Content-Type: application/json" --data-binary "@${req_file}" \
    -o "$resp_file" -w "HTTP:%{http_code}\n" --max-time 21600
  local end=$(date +%s)

  kill $w 2>/dev/null || true
  local elapsed=$((end - start))
  echo "[${label}] FINISHED: ${elapsed}s ($(date))" | tee -a "$TIMING"

  .venv/bin/python mux.py "$resp_file" "$mp4_file" 2>&1 | tail -2 | tee -a "$TIMING"
}

# 1. R-5b (画像1 + 音声2 a2_chottosoko.wav)
run_case aud2 "matched-Maud2-output.mp4" --images 1 --audio-file a2_chottosoko.wav

# 2. R-5c (画像1 + 音声3 a3_mochiron.wav)
run_case aud3 "matched-Maud3-output.mp4" --images 1 --audio-file a3_mochiron.wav

# 3. R-10 (画像1 + 実写動画56f 冒頭 video_live56)
run_case vid56head "matched-Mvid56head-output.mp4" --images 1 --videos 1 --video-dir video_live56

# 4. Hero 看板動画 (608x352 / 124f / 12ファイル上限)
run_case hero124f "HERO-608x352-124f-12refs-20step.mp4" --images 6 --videos 3 --video-dir video_live56hi --audios 3 --num-frames 124

echo "\n=== All smooth re-generations completed at $(date) ===" | tee -a "$TIMING"
