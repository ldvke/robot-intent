#!/usr/bin/env bash
# Trains the with-history model twice (two random starts) and drives each in the 10 trained scenarios.
# Run make and ./test first. Needs robot.txt here. Existing files are never overwritten.
set -euo pipefail
cd "$(dirname "$0")"
fresh() { for f in "$@"; do if [ -e "$f" ]; then echo "$f already exists, stopping"; exit 1; fi; done; }
if [ ! -e rich.txt ]; then
    pids=()
    for seed in 31 32 33 34; do ./sim rich --n 11250 --seed "$seed" --out "rich_$seed.txt" > /dev/null & pids+=($!); done
    for pid in "${pids[@]}"; do wait "$pid"; done
    cat rich_31.txt rich_32.txt rich_33.txt rich_34.txt > rich.txt
fi
for seed in 1 2; do
    name="history_$seed"
    fresh "$name.bin" "$name.log" "${name}_drive.log"
    ./finetune --fresh --rate 0.001 --action-weight 10 --history fixed --extra rich.txt --turns 12000 --check 1000 --seed "$seed" --out "$name.bin" > "$name.log"
    ./drive --weights "$name.bin" --history fixed --runs 10 --trained > "${name}_drive.log"
done
echo DONE
