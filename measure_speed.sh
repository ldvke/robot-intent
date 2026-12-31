#!/usr/bin/env bash
# Measures one decision of the robot GPT on this machine: time and memory, with and without the KV cache.
# Wait until all training is finished, then:
#   bash measure_speed.sh
# Another model:  bash measure_speed.sh nohistory_1.bin fixed_none
# Plug the charger in and close other programs. The result is printed and saved in speed_<model>.log.
set -euo pipefail
cd "$(dirname "$0")"
weights=${1:-robot.bin}
history=${2:-fixed}
for f in fast.hpp core.hpp sim.hpp Makefile robot.txt speed.cpp "$weights"; do [ -e "$f" ] || { echo "$f is missing, stopping"; exit 1; }; done
if pgrep -x 'finetune|drive|tensor|sim' > /dev/null; then echo "training or driving is still running, so the times would be wrong. Stopping."; exit 1; fi
log="speed_$(basename "$weights" .bin).log"
[ ! -e "$log" ] || { echo "$log already exists, stopping"; exit 1; }
make speed
{
    date
    uname -srm
    lscpu | grep -E 'Model name|^CPU\(s\)' || true
    g++ --version | head -1
    echo "busy programs before the start (load): $(cut -d' ' -f1 /proc/loadavg)"
    ./speed --mode compare --count 50 --weights "$weights" --history "$history"
    ./speed --mode cache --count 200 --weights "$weights" --history "$history"
    ./speed --mode plain --count 50 --weights "$weights" --history "$history"
    ./speed --mode cache --count 200 --weights "$weights" --history "$history"
    echo "(the cache is measured twice: if the two differ a lot, something else was using the processor)"
} 2>&1 | tee "$log.part"
mv "$log.part" "$log"
echo "saved in $log"
