#!/bin/zsh
cd "$(dirname "$0")/.."
for i in 0 1 2 3; do /opt/homebrew/bin/python3 scripts/v2_holistic.py $i/4 >> results/v2_holistic.log 2>&1 & done; wait
for i in 0 1 2 3; do /opt/homebrew/bin/python3 scripts/v2_holistic.py $i/4 >> results/v2_holistic.log 2>&1 & done; wait   # retry pass
kill $(lsof -ti tcp:11435 -sTCP:LISTEN) 2>/dev/null
echo "holistic done $(date)" >> results/v2_holistic.log
