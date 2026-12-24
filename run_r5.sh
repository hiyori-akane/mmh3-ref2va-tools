#!/bin/zsh
# R-5: image 1 + audio 1, repeated for three different voice clips.
set -e
cd ~/mmh3

for pair in "a1_kyuukei.wav:R5a" "a2_chottosoko.wav:R5b" "a3_mochiron.wav:R5c"; do
  AUDIO="${pair%%:*}"
  LABEL="${pair##*:}"

  .venv/bin/python build_req.py --images 1 --audio-file "$AUDIO" --out "/tmp/req_${LABEL}.json"

  nohup zsh ~/mmh3/watch.sh "$LABEL" > /dev/null 2>&1 &
  WATCH_PID=$!

  START=$(date +%s)
  curl -s -X POST http://127.0.0.1:11234/v1/video/generations \
    -H "Content-Type: application/json" \
    --data-binary "@/tmp/req_${LABEL}.json" \
    -o ~/mmh3-logs/gateD-${LABEL}-response.json -w "HTTP:%{http_code}\n" --max-time 900
  END=$(date +%s)

  kill $WATCH_PID 2>/dev/null || true
  echo "[$LABEL] $AUDIO ELAPSED: $((END-START))s" | tee -a ~/mmh3-logs/gateD-R5-timing.txt

  .venv/bin/python mux.py ~/mmh3-logs/gateD-${LABEL}-response.json \
    ~/mmh3-logs/gateD-${LABEL}-output.mp4 2>&1 | tail -1
done

echo "=== R-5 all done ==="
