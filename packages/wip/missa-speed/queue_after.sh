#!/bin/zsh
# Like queue.sh, but starts only once no other run.py or queue.sh job is running.
cd "${0:A:h}"
sleep 60
while pgrep -f "missa-speed.*queue\.sh|ignore run\.py" > /dev/null; do sleep 30; done
for job in "$@"; do
  ../../../.venv/bin/python -W ignore run.py ${(z)job} >> results/queue.log 2>&1
done
