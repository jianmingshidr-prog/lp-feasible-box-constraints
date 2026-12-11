#!/bin/zsh
# m=1 greedy reference; resource allocation m=2 (all methods; per-method process with 330 s alarm and skip-after-timeout).
cd "$(dirname "$0")"
source ./waitidle.sh
P=../.venv/bin/python
typeset -A SKIP
for n in 10000 100000 1000000; do for s in 20261210 20261211 20261212 20261213 20261214; do
 waitidle; $P greedy_m1.py $n $s >> studyB_greedy.jsonl 2>>studyB_extra.err
 for meth in highs_dual highs_dual_np highs_ipm highs_ipm_np highs_primal blf_dual blf_stall; do
  [[ $meth == highs_primal && $n -gt 10000 ]] && continue
  if [[ -n ${SKIP[$n$meth]} ]]; then echo "{\"instance\": \"knapsack_m2_n${n}_s$s\", \"family\": \"knapsack\", \"m\": 2, \"n\": $n, \"seed\": $s, \"method\": \"$meth\", \"status\": \"skipped_after_timeout\"}" >> studyB_m2.jsonl; continue; fi
  waitidle; out=$(perl -e 'alarm 330; exec @ARGV' $P run_struct.py knapsack 2 $n $s $meth 2>>studyB_extra.err)
  [[ -z $out ]] && out="{\"instance\": \"knapsack_m2_n${n}_s$s\", \"family\": \"knapsack\", \"m\": 2, \"n\": $n, \"seed\": $s, \"method\": \"$meth\", \"status\": \"time_limit\", \"wall_s\": 330}"
  echo $out >> studyB_m2.jsonl
  echo $out | grep -q '"status": "completed"' || SKIP[$n$meth]=1
 done
done; done
echo done > studyB_extra.done
