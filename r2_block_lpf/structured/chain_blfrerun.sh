#!/bin/zsh
# Rerun all Block LP-Feasible structured runs with the fixed Phase I (row/slack scaling, cold retry).
cd "$(dirname "$0")"
source ./waitidle.sh
until [ -f studyB_extra.done ]; do sleep 20; done
P=../.venv/bin/python
for n in 10000 100000 1000000; do for s in 20261210 20261211 20261212 20261213 20261214; do
 for m in 5 10 20; do waitidle; $P run_struct.py fewrows $m $n $s blf >> studyB_blf_v3fix.jsonl 2>>studyB_blfrerun.err; done
 for m in 1 2 3; do waitidle; $P run_struct.py knapsack $m $n $s blf >> studyB_blf_v3fix.jsonl 2>>studyB_blfrerun.err; done
done; done
echo done > studyB_blfrerun.done
