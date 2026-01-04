import os
import sys
import json
from glob import glob
import argparse
import pandas as pd
from utils.dataset_order import get_dataset_order
from sklearn.metrics import accuracy_score
from rouge_score import rouge_scorer
import re

acc_task_list = ['task363', 'task875', 'task1687']


def compute_rouge_l_multiple(references, predictions):
    scorer = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=True)
    scores = [
        scorer.score(ref, pred)['rougeL'].fmeasure
        for ref, pred in zip(references, predictions)
    ]
    return sum(scores) / len(scores) if scores else 0.0


def cal_rouge_score(ground_truth_list, predictions_list):
    assert len(ground_truth_list) == len(predictions_list)
    rouge_l_score = compute_rouge_l_multiple(ground_truth_list, predictions_list)
    return rouge_l_score


def cal_accuracy(ground_truth_list, predictions_list):
    assert len(ground_truth_list) == len(predictions_list)
    accuracy = accuracy_score(ground_truth_list, predictions_list)
    return accuracy


def extract_class_label(prediction: str, task_id: str = None) -> str:
    text = prediction.lower().strip()
    
    if task_id == "task875":
        emotion_words = ['joy', 'love', 'anger', 'fear', 'surprise']
        for emotion in emotion_words:
            if re.search(r'\b' + emotion + r'\b', text):
                return emotion
        return text
    
    single_char_match = re.search(r'\b([PNpn])\b', text)
    if single_char_match:
        char = single_char_match.group(1)
        if task_id == "task363":
            return char.upper()
        elif task_id == "task1687":
            return char.lower()
        else:
            return char.lower()
    
    return text


def main(args):
    dataset_order = get_dataset_order(args.dataset_id)

    output_dir = os.path.join("../output", args.test_data_name)
    if not os.path.exists(output_dir):
        print(f"results dir {output_dir} not find!")
        sys.exit(1)

    if args.service_end_id is None:
        service_end_id = len(dataset_order) - 1
    else:
        service_end_id = min(args.service_end_id, len(dataset_order) - 1)

    avgPerf_list = []
    acc_task_num = 0

    print(f"evaluate services from 0 to {service_end_id}")
    for service_id in range(0, service_end_id + 1):
        task_id = dataset_order[service_id]
        print(f"task name: {task_id}")

        result_file = os.path.join(
            output_dir, f"{service_id}-{task_id}_result.txt"
        )
        if not os.path.exists(result_file):
            print(f"result file {result_file} not found, stop here.")
            break

        with open(result_file, "r", encoding="utf-8") as f:
            model_results = f.readlines()

        testfile_name = "../data_superni/test/" + task_id + ".json"
        if not os.path.exists(testfile_name):
            print(f"test file {testfile_name} not found!")
            sys.exit(1)

        with open(testfile_name, "r", encoding="utf-8") as f:
            test_lines = json.load(f)

        ground_truth_list = []
        predictions_list = []

        num_samples = min(len(test_lines), len(model_results))

        for idx_ in range(num_samples):
            ground_truth = test_lines[idx_]['output']
            result_line = model_results[idx_].rstrip("\n")

            print(idx_)

            raw_pred_str = result_line.split("|||")[-1]

            try:
                prediction = eval(raw_pred_str)[0]
            except Exception:
                prediction = raw_pred_str

            prediction = prediction.strip()
            sample_id = result_line.split("|||")[0]

            if "</s>" in prediction.lower():
                prediction = prediction.replace("</s>", "")

            if task_id in acc_task_list:
                prediction = extract_class_label(prediction, task_id=task_id)

            if test_lines[idx_]['id'].lower() != sample_id.lower():
                print("行没对齐！")
                print(sample_id, test_lines[idx_]['id'])
                sys.exit(1)

            ground_truth_list.append(ground_truth.lower())
            predictions_list.append(prediction.lower())

        if task_id in acc_task_list:
            acc_task_num += 1
            joint_accuracy = cal_accuracy(ground_truth_list, predictions_list)
            print(f"分类问题的结果是：{joint_accuracy}")
        else:
            joint_accuracy = cal_rouge_score(ground_truth_list, predictions_list)

        avgPerf_list.append(round(joint_accuracy, 4))

    print(f"average Performance is {sum(avgPerf_list) / len(avgPerf_list)}")
    print()
    print(f"acc task number is {acc_task_num}, it should be 3.")
    average_JGA = sum(avgPerf_list) / len(avgPerf_list)
    print(avgPerf_list)

    return average_JGA


if __name__ == '__main__':
    mean_list = []
    for data_id in range(1):
        parser = argparse.ArgumentParser()
        parser.add_argument("--dataset_id", default=data_id + 7, type=int)

        parser.add_argument(
            "--test_data_name",
            type=str,
            default="Qwen3-0.6Blora_vanilla_dataset_id_7_avgPerf",
            help="-averaging",
        )

        parser.add_argument(
            "--service_end_id",
            type=int,
            default=2,   
        )

        args = parser.parse_args()
        average_JGA = main(args)
        mean_list.append(average_JGA)

    import numpy as np
    print(np.mean(mean_list))
