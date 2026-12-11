#!/bin/zsh
# Study A test set, then study B. One process at a time (idle machine).
cd "$(dirname "$0")"
V=../blocklpf_v3; P=../.venv/bin/python
for fam in degen_block fhyz dense scaled; do for n in 250 500 1000; do for r in 10 5; do m=$((n/r))
 for s in 20261211 20261212 20261213 20261214; do for km in 0.5 2; do for p in dual stall geometric; do
  $P $V/pair.py ${fam}_m${m}_n${n}_s${s} $p $km >> studyA_test.jsonl 2>>studyA.err
 done; done; done; done; done; done
echo A > studyA.done
for n in 10000 100000 1000000; do for s in 20261210 20261211 20261212 20261213 20261214; do
 for m in 5 10 20; do $P run_struct.py fewrows $m $n $s >> studyB.jsonl 2>>studyB.err; done
 for m in 1 3; do $P run_struct.py knapsack $m $n $s >> studyB.jsonl 2>>studyB.err; done
done; done
echo B > studyB.done
