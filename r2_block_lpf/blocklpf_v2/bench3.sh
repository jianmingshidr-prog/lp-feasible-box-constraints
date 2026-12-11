#!/bin/zsh
cd "$(dirname "$0")"
S=20261210
for iid in fhyz_m100_n500_s$S dense_m100_n500_s$S scaled_m100_n500_s$S fhyz_m200_n1000_s$S dense_m200_n1000_s$S scaled_m200_n1000_s$S degen_block_m200_n1000_s$S fhyz_m200_n2000_s$S dense_m400_n2000_s$S scaled_m200_n2000_s$S; do
  ../.venv/bin/python -B -W ignore bench.py $iid v1 0.5 2>/dev/null | grep '^{'
  ../.venv/bin/python -B -W ignore bench.py $iid ips 1.0 2>/dev/null | grep '^{'
  ../.venv/bin/python -B -W ignore bench.py $iid ip 2.0 2>/dev/null | grep '^{'
  ../.venv/bin/python -B -W ignore bench.py $iid ips 2.0 2>/dev/null | grep '^{'
  ../.venv/bin/python -B -W ignore bench.py $iid combo 2.0 2>/dev/null | grep '^{'
  ../.venv/bin/python -B -W ignore bench.py $iid combo 4.0 2>/dev/null | grep '^{'
done
