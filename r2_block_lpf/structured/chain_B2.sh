#!/bin/zsh
# Study B, n = 1e6 continuation (amendment): each method in its own process with a hard 330 s alarm
# (HiGHS overran its 300 s time_limit by up to 1000 s); a HiGHS variant that hits the limit on a seed
# is not run on the later seeds of the same (family, m) (skip rule as in the main protocol).
cd "$(dirname "$0")"
P=../.venv/bin/python
typeset -A SKIP
run1() { # fam m n s meth
  local key="$1_$2_$5"
  if [[ -n ${SKIP[$key]} ]]; then echo "{\"instance\": \"$1_m$2_n$3_s$4\", \"family\": \"$1\", \"m\": $2, \"n\": $3, \"seed\": $4, \"method\": \"$5\", \"status\": \"skipped_after_timeout\"}" >> studyB.jsonl; return; fi
  out=$(perl -e 'alarm 330; exec @ARGV' $P run_struct.py $1 $2 $3 $4 $5 2>>studyB.err)
  if [[ -z $out ]]; then out="{\"instance\": \"$1_m$2_n$3_s$4\", \"family\": \"$1\", \"m\": $2, \"n\": $3, \"seed\": $4, \"method\": \"$5\", \"status\": \"time_limit\", \"wall_s\": 330}"; fi
  echo $out >> studyB.jsonl
  if [[ $5 == highs* ]] && ! echo $out | grep -q '"status": "completed"'; then SKIP[$key]=1; fi
}
M="highs_dual highs_dual_np highs_ipm highs_ipm_np"
# finish seed 1 of knapsack m=1 and m=3 (dual/dual_np of m=1 already recorded as time limits)
SKIP[knapsack_1_highs_dual]=1; SKIP[knapsack_1_highs_dual_np]=1
for meth in highs_ipm highs_ipm_np; do run1 knapsack 1 1000000 20261210 $meth; done
for meth in ${=M}; do run1 knapsack 3 1000000 20261210 $meth; done
for s in 20261211 20261212 20261213 20261214; do
  for m in 5 10 20; do for meth in ${=M}; do run1 fewrows $m 1000000 $s $meth; done; done
  for m in 1 3; do for meth in ${=M}; do run1 knapsack $m 1000000 $s $meth; done; done
done
echo B > studyB.done
