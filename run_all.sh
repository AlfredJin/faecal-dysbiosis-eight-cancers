#!/usr/bin/env bash
# Reproduce every figure and every statistical table.
#
#   export PAN16S_DATA=/path/to/data        # meta.csv, species tables
#   export PAN16S_RESULTS=/path/to/results  # derived tables (written by stats/, read by figures/)
#   export PAN16S_FIGURES=/path/to/figures_out
#   bash run_all.sh
set -euo pipefail
cd "$(dirname "$0")"
PY=${PYTHON:-python}

echo "== statistics"
for f in stats/stat_*.py stats/table3.py; do
  [ -e "$f" ] || continue
  echo "-- $f"; "$PY" "$f"
done

echo "== figures"
for f in figures/fig*.py; do
  echo "-- $f"; "$PY" "$f"
done

echo "done; figures in ${PAN16S_FIGURES:-./figures_out}"
