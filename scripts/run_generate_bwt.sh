#!/bin/bash

begin_id=0

end_id=15

output_root="/workspace/CL_exp/generate_outputs/exp_26_Qwen3-14B_baseline_dataid7_4"

for data_id in 7 
do
    echo "====== Dataset ${data_id} 开始生成 BWT 推理结果 ======"

    for ((ORDER=$begin_id; ORDER<end_id; ORDER++))
    do
        echo ">>> 当前 Task = $ORDER"

        CUDA_VISIBLE_DEVICES=5 python generate_bwt.py \
            --base_model "/workspace/Qwen3-14B" \
            --dataset_id=${data_id} \
            --service_begin_id=${ORDER} \
            --method_name='cl' \
            --model_type='' \
            --prompt_template 'alpaca' \
            --lora_checkpoint_path "/workspace/CL_exp/checkpoints/exp_26_Qwen3-14B_baseline_dataid7_4/" \
            --output_root "${output_root}"

        echo "--- Task $ORDER 生成完毕 ---"
        echo ""
    done
done