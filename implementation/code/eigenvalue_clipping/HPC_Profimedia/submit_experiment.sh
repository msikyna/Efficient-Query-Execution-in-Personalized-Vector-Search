#!/bin/bash
set -euo pipefail

cd "$(dirname "$0")"
qsub -v "ANON_EXPERIMENT_DIR=$PWD" run_experiment.sh
