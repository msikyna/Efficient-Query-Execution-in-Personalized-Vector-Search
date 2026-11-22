#!/bin/bash
set -euo pipefail

cd "$(dirname "$0")"
for size in 100000000 200000000 400000000; do
  job="$(qsub -v "ANON_EXPERIMENT_DIR=$PWD,ANON_LAION_SIZES=$size" run_experiment.sh)"
  echo "Submitted LAION $size: $job"
done
