#!/bin/bash

MODELS="Pendulum"
SAMPLES="900 4900 24900"
LOG_DIR="logs"

mkdir -p "$LOG_DIR"

for model in $MODELS; do
    log_file="$LOG_DIR/$model.log"
    for n in $SAMPLES; do
        echo "=== ODIMDP | $model | num_samples=$n ===" | tee -a "$log_file"
        python RunODIMDP.py --model "$model" --num_samples "$n" --noise_distr gaussian 2>&1 | tee -a "$log_file"
    done
    for n in $SAMPLES; do
        echo "=== IMDP | $model | num_samples=$n ===" | tee -a "$log_file"
        python RunIMDP.py --model "$model" --num_samples "$n" --noise_distr gaussian 2>&1 | tee -a "$log_file"
    done
done
