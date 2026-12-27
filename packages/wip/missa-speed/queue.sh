#!/bin/zsh
# Run the given run.py jobs one after another, after any profiling has finished.
cd "${0:A:h}"
while pgrep -f profile_eval.py > /dev/null; do sleep 20; done
for job in "$@"; do
  ../../../.venv/bin/python -W ignore run.py ${(z)job} >> results/queue.log 2>&1
done
