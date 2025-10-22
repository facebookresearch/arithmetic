import os
import sys
import json
import pandas
import subprocess
import pickle
import math
import numpy as np

folders = []

# N=256 / 12
# folders += ["/checkpoint/albealfa/dumped/lwe_sl_no_rep_v14_256_12/2025_05_07_05_15_19"]
# folders += ["/checkpoint/albealfa/dumped/lwe_sl_no_rep_v14_256_12/2025_05_07_05_15_23"]
# folders += ["/checkpoint/albealfa/dumped/lwe_sl_no_rep_v15_256_12/2025_05_07_23_08_29"]
# folders += ["/checkpoint/albealfa/dumped/lwe_sl_no_rep_v15_256_12/2025_05_08_05_08_45"]
# folders += ["/checkpoint/albealfa/dumped/lwe_sl_no_rep_v15_256_12_more/2025_05_09_18_07_09"]
# folders += ["/checkpoint/albealfa/dumped/lwe_sl_no_rep_v15_256_12_more/2025_05_09_18_07_52"]
# folders += ["/checkpoint/albealfa/dumped/lwe_sl_no_rep_v15_256_12_more/2025_05_09_18_14_32"]

# N=256 / 20
folders += ["/checkpoint/eshika/dumped/lwe_sl_no_rep_v13_256_harder/2025_05_02_02_52_38"]
folders += ["/checkpoint/eshika/dumped/lwe_sl_no_rep_v13_256_harder/2025_05_02_02_52_42"]
# folders += ["/checkpoint/fcharton/dumped/lwe_sl_no_rep_v13_256_harder_new_reg/2025_05_04_18_55_29"]
# folders += ["/checkpoint/fcharton/dumped/lwe_sl_no_rep_v15_256_20/2025_05_09_18_20_15"]
folders += ["/checkpoint/albealfa/dumped/lwe_sl_no_rep_v15_256_20_harder/2025_05_11_23_05_54"]

# N=512 / 28
# folders += ["/checkpoint/albealfa/dumped/lwe_sl_no_rep_v13a_512/2025_05_02_01_28_39"]
# folders += ["/checkpoint/albealfa/dumped/lwe_sl_no_rep_v13a_512/2025_05_02_01_28_43"]
# folders += ["/checkpoint/fcharton/dumped/lwe_sl_no_rep_v13_512_new_reg/2025_05_04_18_57_48"]
# folders += ["/checkpoint/eshika/dumped/lwe_sl_no_rep_v15_512_28/2025_05_08_00_56_11"]
# folders += ["/checkpoint/albealfa/dumped/lwe_sl_no_rep_v15_512_28_more/2025_05_09_18_10_18"]
# folders += ["/checkpoint/eshika/dumped/lwe_sl_no_rep_v15_512_28_harder/2025_05_09_18_25_46"]

# # N=512 / 41
# folders += ["/checkpoint/eshika/dumped/lwe_sl_no_rep_v14_512_41/2025_05_07_15_57_21"]  # NOT USEFUL
# folders += ["/checkpoint/eshika/dumped/lwe_sl_no_rep_v14_512_41/2025_05_07_15_57_25"]  # NOT USEFUL
# folders += ["/checkpoint/fcharton/dumped/lwe_sl_no_rep_v15_512_41/2025_05_08_10_19_37"]
# folders += ["/checkpoint/albealfa/dumped/lwe_sl_no_rep_v15_512_41/2025_05_09_02_17_58"]

# # N=1024 / 26
# folders += ["/checkpoint/albealfa/dumped/lwe_sl_no_rep_v16_1024_26/2025_07_04_05_49_38"]

# # REBUTTAL
# folders += ["/checkpoint/albealfa/dumped/lwe_sl_no_rep_v17_256_12/2025_07_28_17_55_00"]
# folders += ["/checkpoint/albealfa/dumped/lwe_sl_no_rep_v17_256_20/2025_07_28_17_55_20"]
# folders += ["/checkpoint/albealfa/dumped/lwe_sl_no_rep_v17_512_41/2025_07_28_17_55_35"]
# folders += ["/checkpoint/albealfa/dumped/lwe_sl_no_rep_v17_512_28/2025_07_28_17_56_00"]

# folders += ["/checkpoint/eshika/dumped/interp_2/2025_08_05_19_36_30"]

FAST_COMPUTATION = True

PARAMS_KEYS = [
    # "N",
    # "Q",
    # "lr", 
    "data_folder",
    # "weight_decay",
    # "clip_grad_norm",
    "data_budget", 
    "hamming_weight", 
    "hamming_weight_cruel", 
    "secret_seed", 
    # "model_seed", 
    # "data_order_seed", 
    # "n_enc_layers", 
    # "hidden_dim", 
    # "add_cool_cruel_embedding", 
]

METRIC_KEYS = {"epoch": max}

BOUNDS = [20_000, 2_000, 1]
KEYS = PARAMS_KEYS + list(METRIC_KEYS.keys()) + ["attempts_old_scores", "attempts_scores", "attempts_scores_minimal_repetitions"] + [f"attempts_scores_{bound}_repetitions" for bound in BOUNDS]


def process_experiment(folder, experiment):
    date = folder.split("/")[-1]
    final_folder = os.path.join(folder, experiment)
    ngpus = len([x for x in os.listdir(final_folder) if x.endswith(".err")])

    dict_experiments = {}

    gpus = range(0, ngpus)
    for gpu in gpus:
        stdout = os.path.join(final_folder, f"{experiment}_{gpu}_log.out")
        params_path = os.path.join(final_folder, f"params_{gpu}.pkl")
        result_path = os.path.join(final_folder, f"results_{gpu}.pkl")
        dict_obj = {f"attempts_scores_{bound}_repetitions": None for bound in BOUNDS}

        if os.path.exists(stdout):
            with open(stdout, "r") as f:
                for line in f:
                    if "__grid_params__: " in line:
                        dict_obj |= json.loads(line[17:].strip().replace("'", '"').replace("True", "true").replace("False", "false"))
                        dict_obj["model_seed"] += gpu
                        dict_obj["data_folder"] = "real" if "all_data" in dict_obj["data_folder"] else "synthetic"
                        break
        if os.path.exists(result_path):
            results = pickle.load(open(result_path, "rb"))
            params = pickle.load(open(params_path, "rb"))
            indices = params.cruel_indices
            for epoch, res in results.items():
                for key, f in METRIC_KEYS.items():
                    if key in res:
                        dict_obj[key] = f(res[key], dict_obj.get(key, -float("inf") if f == max else float("inf")))

                binary_model_scores = results[epoch]["binary_model_scores"]
                secret_indices = np.flatnonzero(params.secret.astype(bool) & indices)
                idx = np.flatnonzero(indices)
                sorted_idx = idx[np.argsort(-binary_model_scores[idx])]
                pos_array = np.full(len(binary_model_scores), -1)
                pos_array[sorted_idx] = np.arange(len(sorted_idx))
                seq = np.sort(pos_array[secret_indices])
                attempts = sum(math.comb(s_i, i + 1) for i, s_i in enumerate(seq)) + 1

                if attempts < dict_obj.get("attempts_scores", float("inf")):
                    dict_obj["attempts_scores_minimal_repetitions"] = (dict_obj["epoch"] + 1) * params.batch_size * params.steps_per_epoch / params.data_budget
                    dict_obj["attempts_scores"] = attempts
                for bound in BOUNDS:
                    if attempts <= bound and dict_obj.get(f"attempts_scores_{bound}_repetitions", None) is None:
                        dict_obj[f"attempts_scores_{bound}_repetitions"] = (dict_obj["epoch"] + 1) * params.batch_size * params.steps_per_epoch / params.data_budget
        dict_experiments[gpu] = dict_obj

    return dict_experiments


def is_experiment_folder(s):
    parts = s.split("_")
    if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
        return True
    return False


# data = [row.split() for row in subprocess.check_output(["squeue", "--me", "-o", "%i %j %t"]).decode("utf-8").split("\n") if row][1:]
# data = {job[0]: job[2] for job in data}

results = {}
for folder in folders:
    to_run = []
    for experiment in os.listdir(folder):
        if is_experiment_folder(experiment):
            to_run.append(experiment)
    if len(to_run) == 0 and len(os.listdir(folder)) == 1 and os.listdir(folder)[0].isdigit():
        to_run.append(os.listdir(folder)[0])

    for experiment in to_run:
        name = folder.split("/")[-1] + "/" + experiment
        try:
            exp_result = process_experiment(folder, experiment)
            for ngpus, value in exp_result.items():
                results[f"{name}/{ngpus}"] = value
        except Exception as e:
            print(e)

df = pandas.DataFrame(results.values(), index=results.keys())
df = df[list(df.columns.intersection(KEYS))]

cols = ["data_budget", "data_folder", "hamming_weight", "hamming_weight_cruel", "secret_seed", "epoch", "attempts_scores_minimal_repetitions", "attempts_scores"] + [f"attempts_scores_{bound}_repetitions" for bound in BOUNDS]
df = df.loc[:, cols]

with open("output.txt", "w") as f:
    print(df.to_string(), file=f)
