#!/bin/zsh
# ~/mmh3/watch.sh <label>
LOG=~/mmh3-logs/mem-$1-$(date +%H%M).log
while true; do
  printf "%s free=%s swap=%s physmem=%s\n" \
    "$(date +%H:%M:%S)" \
    "$(memory_pressure | grep -o '[0-9]*%' | tail -1)" \
    "$(sysctl -n vm.swapusage | awk '{print $3, $6}')" \
    "$(top -l 1 | grep PhysMem)"
  sleep 5
done | tee "$LOG"
