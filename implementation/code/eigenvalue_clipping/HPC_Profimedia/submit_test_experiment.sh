#!/bin/bash
set -euo pipefail

cd "$(dirname "$0")"
qsub -v "ANON_EXPERIMENT_DIR=$PWD,ANON_TEST_FILE_COUNT=${ANON_TEST_FILE_COUNT:-10},ANON_TEST_NPROBE=${ANON_TEST_NPROBE:-256}" run_test_experiment.sh
