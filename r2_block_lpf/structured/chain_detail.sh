#!/bin/zsh
# HiGHS time split (presolve / IPM with and without crossover / simplex), seeds 1-2, n <= 1e5, 330 s alarm per instance.
cd "$(dirname "$0")"
source ./waitidle.sh
P=../.venv/bin/python
for n in 10000 100000; do for s in 20261210 20261211; do
 for m in 5 10 20; do waitidle; perl -e 'alarm 900; exec @ARGV' $P highs_detail.py fewrows $m $n $s >> studyB_highs_detail.jsonl 2>>studyB_detail.err; done
 for m in 1 3; do waitidle; perl -e 'alarm 900; exec @ARGV' $P highs_detail.py knapsack $m $n $s >> studyB_highs_detail.jsonl 2>>studyB_detail.err; done
done; done
echo done > studyB_detail.done
