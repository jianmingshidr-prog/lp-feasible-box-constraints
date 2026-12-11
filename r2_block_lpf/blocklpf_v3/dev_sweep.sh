#!/bin/zsh
# Development sweep (seed 20261210 only; disclosed as the tuning set). One run at a time.
cd "$(dirname "$0")"
for fam in degen_block fhyz dense scaled; do for n in 500 1000; do for r in 10 5; do m=$((n/r))
for km in 0.5 2; do for p in dual geometric hybrid stall; do
 ../.venv/bin/python pair.py ${fam}_m${m}_n${n}_s20261210 $p $km >> dev_sweep.jsonl 2>>dev_sweep.err
done; done; done; done; done
echo done > dev_sweep.done
