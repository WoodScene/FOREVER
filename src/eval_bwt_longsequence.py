import os
import sys
import json
import argparse
import re
from utils.dataset_order import get_dataset_order
from sklearn.metrics import accuracy_score


def cal_accuracy(ground_truth_list, predictions_list):
    assert len(ground_truth_list) == len(predictions_list)
    return accuracy_score(ground_truth_list, predictions_list)


def _safe_eval_pred_list(s: str):
    try:
        x = eval(s)
        if isinstance(x, list) and len(x) > 0:
            return str(x[0])
        return str(x)
    except Exception:
        return s


def normalize_text(s: str) -> str:
    s = s.strip()
    s = s.replace("</s>", "")
    s = s.replace("\n", " ").replace("\r", " ")
    s = re.sub(r"\s+", " ", s)
    return s.strip().lower()


def extract_label_by_valid_set(prediction: str, valid_labels):
    pred = normalize_text(prediction)

    if pred in valid_labels:
        return pred

    sorted_labels = sorted(valid_labels, key=len, reverse=True)
    for lab in sorted_labels:
        if not lab:
            continue
        if re.search(r"[^a-z0-9_]", lab):
            if lab in pred:
                return lab
        else:
            if re.search(rf"\b{re.escape(lab)}\b", pred):
                return lab

    if pred:
        first_tok = pred.split(" ")[0].strip(" ,.;:!?\"'`()[]{}<>")
        if first_tok in valid_labels:
            return first_tok

    m = re.search(r"[a-z0-9_]+", pred)
    if m:
        cand = m.group(0)
        if cand in valid_labels:
            return cand

    return pred


def get_acc_scores_for_dir(output_dir, dataset_order, service_id_list):
    acc_list = []

    for service_id in service_id_list:
        task_id = dataset_order[service_id]
        result_file = os.path.join(output_dir, f"{service_id}-{task_id}_result.txt")
        if not os.path.exists(result_file):
            print(f"[ERROR] result file {result_file} not found!")
            sys.exit(1)

        model_results = open(result_file, "r", encoding="utf-8").readlines()

        testfile_name = f"../data_longsequence/test/{task_id}.json"
        if not os.path.exists(testfile_name):
            print(f"[ERROR] test file {testfile_name} not found!")
            sys.exit(1)

        test_lines = json.load(open(testfile_name, "r", encoding="utf-8"))

        print(f"scoring {result_file}")
        ground_truth_list = []
        predictions_list = []

        valid_labels = set()
        for item in test_lines:
            valid_labels.add(normalize_text(item["output"]))

        for idx_ in range(len(test_lines)):
            ground_truth = normalize_text(test_lines[idx_]["output"])
            result_line = model_results[idx_].strip()

            sample_id = result_line.split("|||")[0].strip().lower()
            if test_lines[idx_]["id"].strip().lower() != sample_id:
                print("行没对齐！")
                print(sample_id, test_lines[idx_]["id"])
                sys.exit(1)

            pred_raw = result_line.split("|||")[-1].strip()
            pred_str = _safe_eval_pred_list(pred_raw)

            pred_label = extract_label_by_valid_set(pred_str, valid_labels)

            ground_truth_list.append(ground_truth)
            predictions_list.append(pred_label)

        acc = cal_accuracy(ground_truth_list, predictions_list)
        print(f"[ACC] task {task_id} accuracy = {acc:.4f}")
        acc_list.append(acc)

    return acc_list


def resolve_output_dir(arg_path: str) -> str:
    if os.path.isabs(arg_path) or arg_path.startswith("./") or arg_path.startswith("../"):
        return arg_path
    return os.path.join("../output", arg_path)


def main(args):
    dataset_order = get_dataset_order(args.dataset_id)
    print(f"dataset_order: {dataset_order}")

    output_dir1 = resolve_output_dir(args.test_data_name)
    output_dir2 = resolve_output_dir(args.test_data_name2)

    if not os.path.exists(output_dir1):
        print(f"[ERROR] results dir {output_dir1} not found!")
        sys.exit(1)
    if not os.path.exists(output_dir2):
        print(f"[ERROR] results dir2 {output_dir2} not found!")
        sys.exit(1)

    max_bwt_service_id = len(dataset_order) - 2  

    common_service_ids = []
    for service_id in range(len(dataset_order)):
        if service_id > max_bwt_service_id:
            break
        task_id = dataset_order[service_id]
        f1 = os.path.join(output_dir1, f"{service_id}-{task_id}_result.txt")
        f2 = os.path.join(output_dir2, f"{service_id}-{task_id}_result.txt")
        if os.path.exists(f1) and os.path.exists(f2):
            common_service_ids.append(service_id)

    if not common_service_ids:
        print("[ERROR] no common result files between two dirs!")
        sys.exit(1)

    print(f"common service ids used for BWT: {common_service_ids}")

    avgPerf_list1 = get_acc_scores_for_dir(output_dir1, dataset_order, common_service_ids)
    print(f"avgPerf_list1 (bwt side): {avgPerf_list1}")

    avgPerf_list2 = get_acc_scores_for_dir(output_dir2, dataset_order, common_service_ids)
    print(f"avgPerf_list2 (avgPerf side): {avgPerf_list2}")

    avgPerf_diff = [avgPerf_list2[i] - avgPerf_list1[i] for i in range(len(avgPerf_list1))]
    print(f"BWT diff list: {avgPerf_diff}")
    bwt_value = sum(avgPerf_diff) / len(avgPerf_diff)
    print(f"\nBWT is {bwt_value}")

    return bwt_value


if __name__ == "__main__":
    dataset_id = 7
    model_name = "Qwen3-0.6Blora"
    method_name = "vanilla"

    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_id", default=dataset_id, type=int)
    parser.add_argument(
        "--test_data_name",
        type=str,
        default=f"{model_name}_{method_name}_dataset_id_{dataset_id}_bwt",
        help="bwt side results dir (can be absolute path)",
    )
    parser.add_argument(
        "--test_data_name2",
        type=str,
        default=f"{model_name}_{method_name}_dataset_id_{dataset_id}_avgPerf",
        help="avgPerf side results dir (can be absolute path)",
    )

    args = parser.parse_args()
    bwt = main(args)
    print("\nFinal BWT:", bwt)
