#!/bin/bash

export CUDA_VISIBLE_DEVICES=0   

export WANDB_MODE=offline                   
export WANDB_PROJECT=cl_memory_vanilla       
export WANDB_API_KEY="dummy_offline_key"     

export WANDB_DIR="/workspace/CL_exp/wandblog/exp_24_Llama31-8B_new91_errloss_data"  
mkdir -p "$WANDB_DIR"                        

begin_id=0

MEM_EPOCHS=2       
STEPS_PER_DAY=24   
MEM_RATIO=2        

for data_id in 7  
do
    for ((ORDERR=$begin_id; ORDERR<15; ORDERR++))
    do
        
        torchrun \
            --nproc_per_node=1 \
            --master_port=1288 \
            finetune_cl_ours_llama.py \
            --base_model '/workspace/Meta-Llama-3.1-8B' \
            --num_epochs 10 \
            --first_task_epochs 60 \
            --group_by_length \
            --lora_target_modules '["q_proj","v_proj"]' \
            --micro_batch_size 4 \
            --batch_size 32 \
            --max_input_length 512 \
            --dataset_id ${data_id} \
            --task_id ${ORDERR} \
            --output_path "/workspace/CL_exp/checkpoints/exp_24_Llama31-8B_new91_errloss_data/" \
            --wandb_project "${WANDB_PROJECT}" \
            --memory_epochs ${MEM_EPOCHS} \
            --steps_per_day ${STEPS_PER_DAY} \
            --memory_data_ratio ${MEM_RATIO}
    done
done
