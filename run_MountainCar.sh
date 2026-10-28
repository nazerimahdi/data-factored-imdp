#!/bin/bash

MODEL="MountainCar"
SAMPLES="900 4900 24900"
LOG_DIR="logs"

mkdir -p "$LOG_DIR"
log_file="$LOG_DIR/$MODEL.log"

for n in $SAMPLES; do
    echo "=== ODIMDP | $MODEL | num_samples=$n ===" | tee -a "$log_file"
    python RunODIMDP.py --model "$MODEL" --num_samples "$n" --noise_distr gaussian 2>&1 | tee -a "$log_file"
done
for n in $SAMPLES; do
    echo "=== IMDP | $MODEL | num_samples=$n ===" | tee -a "$log_file"
    python RunIMDP.py --model "$MODEL" --num_samples "$n" --noise_distr gaussian 2>&1 | tee -a "$log_file"
done
