# source me: waitidle blocks until the 1-minute load average is below 2.5 for 3 consecutive checks (machine idle apart from us)
waitidle() { local ok=0; while (( ok < 3 )); do l=$(sysctl -n vm.loadavg | awk '{print $2}'); if (( l < 2.5 )); then ok=$((ok+1)); else ok=0; fi; sleep 20; done; }
