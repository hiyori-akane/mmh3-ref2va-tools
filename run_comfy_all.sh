#!/bin/zsh
# Run every ComfyUI r2v case, ordered so the scientifically important ones land
# first in case the machine gives out partway through.
cd ~/mmh3
for c in vid56 vid5 img1 img3 img9 aud1 audonly full12; do
  nohup zsh ~/mmh3/watch.sh "CR_$c" > /dev/null 2>&1 &
  W=$!
  .venv/bin/python comfy_r2v.py "$c" 2>&1 | tee -a ~/mmh3-logs/comfy-r2v-all.log
  kill $W 2>/dev/null || true
done
echo "=== ComfyUI r2v all cases done ===" | tee -a ~/mmh3-logs/comfy-r2v-all.log
