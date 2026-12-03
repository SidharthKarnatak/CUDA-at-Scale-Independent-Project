#!/bin/bash
set -e
./scripts/get_data.sh 200
make
mkdir -p logs output
./pipeline --input_dir data --output_dir output --benchmark | tee logs/execution_log.txt
