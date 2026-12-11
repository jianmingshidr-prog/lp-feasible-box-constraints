#!/bin/zsh
cd "$(dirname "$0")"
S=20261210
for iid in fhyz_m100_n500_s$S dense_m100_n500_s$S scaled_m100_n500_s$S fhyz_m200_n1000_s$S dense_m200_n1000_s$S scaled_m200_n1000_s$S degen_block_m200_n1000_s$S fhyz_m200_n2000_s$S dense_m400_n2000_s$S scaled_m200_n2000_s$S; do
  for cfg in v1 strat1 flip2 prune5 initvc combo; do ../.venv/bin/python -B -W ignore bench.py $iid $cfg 0.5 2>/dev/null | grep '^{'; done
  for cfg in v1 strat1 combo; do ../.venv/bin/python -B -W ignore bench.py $iid $cfg 1.0 2>/dev/null | grep '^{'; done
done
