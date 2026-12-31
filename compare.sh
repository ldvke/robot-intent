#!/usr/bin/env bash
# Trains the no-history model twice, then drives every model in all 14 scenarios, 20 runs each.
# Needs train.sh to be finished. Existing files are never overwritten.
set -euo pipefail
cd "$(dirname "$0")"
for f in rich.txt robot.txt history_1.bin history_2.bin; do [ -e "$f" ] || { echo "$f is missing, stopping"; exit 1; }; done
for f in nohistory_1.bin nohistory_2.bin nohistory_1.log nohistory_2.log all14_{nohistory_1,nohistory_2,history_1,history_2}.log; do [ ! -e "$f" ] || { echo "$f already exists, stopping"; exit 1; }; done
for seed in 1 2; do
    ./finetune --fresh --rate 0.001 --action-weight 10 --history fixed_none --extra rich.txt --turns 12000 --check 1000 --seed "$seed" --out "nohistory_$seed.bin" > "nohistory_$seed.log"
    echo "trained nohistory_$seed"
done
drive() { ./drive --weights "$2" --history "$3" --runs 20 > "all14_$1.log"; echo "drove $1"; }
drive history_1 history_1.bin fixed
drive nohistory_1 nohistory_1.bin fixed_none
drive history_2 history_2.bin fixed
drive nohistory_2 nohistory_2.bin fixed_none
echo DONE
