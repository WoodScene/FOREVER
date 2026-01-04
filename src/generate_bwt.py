import os
import sys
import json
import fire
import torch
import transformers
from peft import PeftModel
from transformers import (
    GenerationConfig,
    AutoModelForCausalLM,
    AutoTokenizer,
)

from utils.callbacks import Iteratorize, Stream
from utils.prompter import Prompter
from utils.dataset_order import get_dataset_order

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
    prompt_template: str = "", 
    server_name: str = "0.0.0.0",
    share_gradio: bool = False,
    testfile_name: str = "",
    testfile_idx: str = "",
    output_file: str = "",
    dataset_id: int = 1,
    service_begin_id: int = 0,
    method_name: str = "",
    model_type: str = "",
    output_root: str = "./output",     
    lora_checkpoint_path: str = "/workspace/CL_checkpoints_exp_1",
):
    print(f"base_model: {base_model}")
    print(f"dataset_id: {dataset_id}")
    print(f"service_begin_id: {service_begin_id}")
    print(f"method_name: {method_name}")
    print(f"output_root: {output_root}")
    print(f"lora_checkpoint_path: {lora_checkpoint_path}")

    dataset_order = get_dataset_order(dataset_id)
    service_name = dataset_order[service_begin_id]
    model_name = base_model.split("/")[-1] + "lora" + str(model_type)
    print(f"model_name: {model_name}")

    lora_weights = os.path.join(
        lora_checkpoint_path,
        model_name + "_" + method_name + "_dataset_id_" + str(dataset_id),
        f"{service_begin_id}-{service_name}",
    )

    if not os.path.exists(lora_weights):
        print(f"lora dir {lora_weights} not find!")
        sys.exit(1)

    output_dir = os.path.join(
        output_root,
        model_name + "_" + method_name + "_dataset_id_" + str(dataset_id) + "_bwt",
    )
    os.makedirs(output_dir, exist_ok=True)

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
        )
        model = PeftModel.from_pretrained(
            model,
            lora_weights,
            device_map={"": device},
        )
    
    model.config.pad_token_id = tokenizer.pad_token_id

    model.eval()
    if torch.__version__ >= "2" and sys.platform != "win32":
        model = torch.compile(model)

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


    service_id = service_begin_id
    print(f"current service name: {dataset_order[service_id]}... begin generating!")

    output_file = os.path.join(
        output_dir,
        f"{service_id}-{dataset_order[service_id]}_result.txt",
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
        print("———————— 从头开始写入 ————————")
    else:
        with open(output_file, "r", encoding="utf-8") as f:
            begin_id = len(f.readlines())
        print(f"———————— 从第 {begin_id} 行开始写入 ————————")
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
    print(f"current service name: {service_name}... Generate End!")


if __name__ == "__main__":
    fire.Fire(main)
