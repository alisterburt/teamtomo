#!/bin/zsh
# Submit jobs one after another through the machine-wide GPU queue (gpuq).
# Each job is "profile_layers" or "NAME [run.py options]"; full runs are split
# into steps 1-4 and 5-8 so no queued job runs much over 20 minutes.
cd "${0:A:h}"
# Resources (measured: a run with --chunk 4 peaks at 6.4 GB; the layer profile is short).
FLAGS=(-g heavy -m 7)
# Wait for a job of ours that is already running, if given as WAIT_PID.
[[ -n $WAIT_PID ]] && while kill -0 $WAIT_PID 2>/dev/null; do sleep 15; done
PY=../../../.venv/bin/python
Q=~/.claude/scripts/gpuq
for job in "$@"; do
  if [[ $job == profile_layers ]]; then
    $Q run -n missa-layers -o missa-parity -g heavy -m 3 -- $PY -W ignore profile_layers.py 4 >> results/queue.log 2>&1
    continue
  fi
  words=(${(z)job}); name=$words[1]; opts=($words[2,-1])
  pieces=(1-4 5-8); [[ -n $ONLY_SECOND ]] && [[ $name == $ONLY_SECOND ]] && pieces=(5-8)
  for steps in $pieces; do
    $Q run -n missa-$name-$steps -o missa-parity $FLAGS -- \
      $PY -W ignore run.py $name --steps $steps $opts >> results/queue.log 2>&1 || break
  done
done
