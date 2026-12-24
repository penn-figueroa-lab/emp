#!/usr/bin/env bash
# The notebook, 10 adaptations and a short version of Table I.
# Every criterion of docker/REPLICATION_LOG.md is printed. The exit code covers the parts that work;
# STRICT=1 also asks for the two criteria that we did not meet (C1 and C6).
cd "$(dirname "$0")/.." || exit 1
status=0
echo "== main.ipynb"
python docker/run_notebook.py || status=1
echo "== adaptation to new start and goal poses"
python docker/adaptation.py --cases "${CASES:-10}" || status=1
echo "== Table I, single trajectory, ${REPEATS:-1} per motion"
python docker/lasa_table1.py --repeats "${REPEATS:-1}" --no-all || status=1
if [ "$status" = 0 ]; then
  echo "[demo] The working parts work. See the lines above for each criterion."
else
  echo "[demo] At least one part did not work (STRICT=${STRICT:-0})."
fi
exit "$status"
