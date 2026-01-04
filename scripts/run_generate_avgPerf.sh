#!/usr/bin/env bash
set -e

output_root="/workspace/CL_exp/generate_outputs/exp_26_Qwen3-14B_baseline_dataid7_4"

for data_id in 7
do
    CUDA_VISIBLE_DEVICES=1 python generate_avgPerf.py \
        --base_model "/workspace/Qwen3-14B" \
        --dataset_id=${data_id} \
        --method_name "cl" \
        --model_type "" \
        --prompt_template "alpaca" \
        --max_task_id 14 \
        --use_latest_checkpoint False \
        --lora_checkpoint_path "/workspace/CL_exp/checkpoints/exp_26_Qwen3-14B_baseline_dataid7_4" \
        --output_root "${output_root}"
done