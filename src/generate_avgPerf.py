import os
import sys
import json
import fire
import torch
import transformers
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
from utils.dataset_order import get_dataset_order
from utils.callbacks import Iteratorize, Stream
from utils.prompter import Prompter

if torch.cuda.is_available():
    device = "cuda"
else:
    device = "cpu"

try:
    if torch.backends.mps.is_available():
        device = "mps"
except:  
    pass


def main(
    base_model: str = "",
    lora_weights: str = "",
    prompt_template: str = "",  # The prompt template to use, will default to alpaca.
    testfile_name: str = "",
    output_file: str = "",
    dataset_id: int = 1,  
    method_name: str = "",
    model_type: str = "",
    hyper_para: int = 0,  
    use_latest_checkpoint: bool = False,  
    max_task_id: int = None,             
    output_root: str = "./output",      
    lora_checkpoint_path: str = "/workspace/CL_checkpoints_exp_1",  
):
    print(f"base_model: {base_model}")
    print(f"dataset_id: {dataset_id}")
    print(f"method_name: {method_name}")
    print(f"hyper_para: {hyper_para}")
    print(f"output_root: {output_root}")
    print(f"lora_checkpoint_path: {lora_checkpoint_path}")

    dataset_order = get_dataset_order(dataset_id)
    model_name = base_model.split("/")[-1] + "lora" + str(model_type)

    if max_task_id is not None:
        task_id_to_use = max_task_id
        service_name_to_use = dataset_order[task_id_to_use]
    elif use_latest_checkpoint:
        checkpoint_base = os.path.join(
            "../checkpoint_files",
            model_name + "_" + method_name + "_dataset_id_" + str(dataset_id),
        )
        if os.path.exists(checkpoint_base):
            max_task_id_found = -1
            for item in os.listdir(checkpoint_base):
                item_path = os.path.join(checkpoint_base, item)
                if os.path.isdir(item_path) and item[0].isdigit():
                    try:
                        task_id_tmp = int(item.split("-")[0])
                        if task_id_tmp > max_task_id_found:
                            max_task_id_found = task_id_tmp
                    except Exception:
                        pass
            if max_task_id_found >= 0:
                task_id_to_use = max_task_id_found
                service_name_to_use = dataset_order[task_id_to_use]
                print(
                    f"自动找到最新的 checkpoint: task_id={task_id_to_use}, "
                    f"service={service_name_to_use}"
                )
            else:
                task_id_to_use = len(dataset_order) - 1
                service_name_to_use = dataset_order[-1]
        else:
            task_id_to_use = len(dataset_order) - 1
            service_name_to_use = dataset_order[-1]
    else:
        task_id_to_use = len(dataset_order) - 1
        service_name_to_use = dataset_order[-1]

    lora_weights = os.path.join(
        lora_checkpoint_path,
        model_name + "_" + method_name + "_dataset_id_" + str(dataset_id),
        f"{task_id_to_use}-{service_name_to_use}",
    )

    if not os.path.exists(lora_weights):
        print(f"lora dir {lora_weights} not find!")
        sys.exit(1)

    output_dir = os.path.join(
        output_root,
        model_name + "_" + method_name + "_dataset_id_" + str(dataset_id) + "_avgPerf",
    )
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        
    print(f"lora_weights: {lora_weights}")
    print(f"output_dir: {output_dir}")
        
    prompter = Prompter(prompt_template)
    tokenizer = AutoTokenizer.from_pretrained(base_model)

    bos = tokenizer.bos_token_id
    eos = tokenizer.eos_token_id
    pad = tokenizer.pad_token_id
    print(f"[Tokenizer] bos={bos}, eos={eos}, pad={pad}")

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    tokenizer.padding_side = "left"

    if device == "cuda":
        model = AutoModelForCausalLM.from_pretrained(
            base_model,
            dtype=torch.float16,
            device_map="auto",
            trust_remote_code=True,
        )
        model = PeftModel.from_pretrained(
            model,
            lora_weights,
            dtype=torch.float16,
        )
    elif device == "mps":
        model = AutoModelForCausalLM.from_pretrained(
            base_model,
            device_map={"": device},
            dtype=torch.float16,
            trust_remote_code=True,
        )
        model = PeftModel.from_pretrained(
            model,
            lora_weights,
            device_map={"": device},
            dtype=torch.float16,
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            base_model,
            device_map={"": device},
            low_cpu_mem_usage=True,
            trust_remote_code=True,
        )
        model = PeftModel.from_pretrained(
            model,
            lora_weights,
            device_map={"": device},
        )

    model.config.pad_token_id = tokenizer.pad_token_id

    model.eval()
    if torch.__version__ >= "2" and sys.platform != "win32":
        try:
            model = torch.compile(model)
        except Exception:
            pass

    def evaluate(
        instruction,
        input=None,
        temperature=0.02,  
        top_p=0,
        top_k=1,
        num_beams=1,
        max_new_tokens=128,
        stream_output=False,
        **kwargs,
    ):
        prompt = prompter.generate_prompt(instruction, input)
        inputs = tokenizer(prompt, return_tensors="pt")
        input_ids = inputs["input_ids"].to(device)
        attention_mask = inputs.get("attention_mask", None)
        if attention_mask is not None:
            attention_mask = attention_mask.to(device)

        with torch.no_grad():
            generation_output = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                do_sample=True,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                num_beams=num_beams,
                max_new_tokens=max_new_tokens,
                return_dict_in_generate=True,
            )

        s = generation_output.sequences[0]
        output = tokenizer.decode(
            s,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=True,
        )
        return prompter.get_response(output)

    max_service_id = (
        task_id_to_use + 1
        if (use_latest_checkpoint or max_task_id is not None)
        else len(dataset_order)
    )

    for service_id in range(0, max_service_id):
        print(
            f"current service name: {dataset_order[service_id]}... begin generating!"
        )

        output_file = os.path.join(
            output_dir, f"{service_id}-{dataset_order[service_id]}_result.txt"
        )
        print(f"output filename: {output_file}")

        testfile_name = "../data_superni/test/" + dataset_order[service_id] + ".json"
        print(f"test filename: {testfile_name}")

        if not os.path.isfile(testfile_name):
            print(f"test file {testfile_name} not found!")
            sys.exit(1)

        if not os.path.isfile(output_file):
            result_out = open(output_file, "w", encoding="utf-8")
            begin_id = 0
            print("———— 从头开始写入 ————")
        else:
            with open(output_file, "r", encoding="utf-8") as f:
                lines = f.readlines()
                begin_id = len(lines)
            print(f"———— 从第 {begin_id} 行开始写入 ————")
            result_out = open(output_file, "a", encoding="utf-8")

        data = json.load(open(testfile_name, "r", encoding="utf-8"))

        for idx_ in range(begin_id, len(data)):
            sample = data[idx_]

            Response_list = []
            Response = evaluate(
                instruction=sample["instruction"], input=sample["input"]
            )
            Response_list.append(Response)

            print("idx:", idx_)
            print("Response list:", Response_list)
            print("Ground truth:", sample["output"])
            print()

            gold = " ".join(sample["output"].split())

            result_out.write(
                sample["id"] + "|||" + gold + "|||" + str(Response_list)
            )
            result_out.write("\n")

        result_out.close()
        print(f"current service name: {dataset_order[service_id]}... Generate End!")


if __name__ == "__main__":
    fire.Fire(main)
