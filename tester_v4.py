import os
import json
import pandas
import pickle

folders = [
    "/checkpoint/albealfa/dumped/loss_exp",
]

PARAMS_KEYS = [
    "hamming_weight", 
    "variance_penalty",
    "loss_type",
    "lr",
    "clip_grad_norm",
    "model_seed",
    "min_attempts_scores",
    "sum_attempts_scores",
]


def process_experiment(folder, experiment):
    stdout = os.path.join(folder, f"{experiment}_0_log.out")
    result_path = os.path.join(folder, f"results_0.pkl")
    dict_obj = {"min_attempts_scores": float("inf"), "sum_attempts_scores": 0}

    if os.path.exists(stdout):
        with open(stdout, "r") as f:
            for line in f:
                if "__grid_params__: " in line:
                    dict_obj |= json.loads(line[17:].strip().replace("'", '"').replace("True", "true").replace("False", "false"))
                    break
    if os.path.exists(result_path):
        results = pickle.load(open(result_path, "rb"))
        for epoch, res in results.items():
            attempts = res["attempts_scores"]
            if attempts < dict_obj["min_attempts_scores"]:
                dict_obj["min_attempts_scores"] = attempts
            dict_obj["sum_attempts_scores"] += attempts
        if epoch != 249:
            dict_obj = {}
    return dict_obj


def is_experiment_folder(s):
    parts = s.split("_")
    if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
        return True
    return False


# data = [row.split() for row in subprocess.check_output(["squeue", "--me", "-o", "%i %j %t"]).decode("utf-8").split("\n") if row][1:]
# data = {job[0]: job[2] for job in data}

results = {}
for folder in folders:
    for name in os.listdir(folder):
        top_folder = os.path.join(folder, name)
        if os.path.isdir(top_folder):
            for subfolder in os.listdir(top_folder):
                subpath = os.path.join(top_folder, subfolder)
                if (
                    os.path.isdir(subpath)
                    and os.path.isfile(os.path.join(subpath, f"{subfolder}_0_log.err"))
                    and os.path.isfile(os.path.join(subpath, "params_0.pkl"))
                ):
                    try:
                        exp_result = process_experiment(subpath, subfolder)
                        results[subfolder] = exp_result
                    except Exception as e:
                        print(f"Error processing {subpath}: {e}")

df = pandas.DataFrame(results.values(), index=results.keys())
df = df[list(df.columns.intersection(PARAMS_KEYS))]

with open("output_fake1.txt", "w") as f:
    print(df.to_string(), file=f)
