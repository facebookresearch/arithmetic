import os
import sys
import json
import pandas
import subprocess
import pickle
import math
import numpy as np

folders = []

# NO MODEL SEED - N=256, logq=20, hwc=4/5
# folders += ["/checkpoint/albealfa/dumped/lwe_reduced_scaling_law_v2/2025_03_18_16_36_16"]
# folders += ["/checkpoint/albealfa/dumped/lwe_reduced_scaling_law_v2/2025_03_18_16_36_20"]
# folders += ["/checkpoint/albealfa/dumped/lwe_reduced_scaling_law_v2/2025_03_18_16_36_26"]
# folders += ["/checkpoint/albealfa/dumped/lwe_reduced_scaling_law_v2/2025_03_18_16_36_44"]
# folders += ["/checkpoint/albealfa/dumped/lwe_reduced_scaling_law_v2/2025_03_18_16_36_49"]
# folders += ["/checkpoint/albealfa/dumped/lwe_reduced_scaling_law_v2/2025_03_18_16_37_52"]
# folders += ["/checkpoint/albealfa/dumped/lwe_reduced_scaling_law_v2/2025_03_18_16_38_24"]
# folders += ["/checkpoint/albealfa/dumped/lwe_reduced_scaling_law_v2/2025_03_18_16_39_34"]

# NO MODEL SEED - please remove all secrets with secret_seed=7 and hamming_weight=39 and hwc=4 because one bit on the cruel was actually on the cool area, effectively making it hw=3
# folders += ["/checkpoint/albealfa/dumped/lwe_reduced_scaling_law_v6/2025_04_01_19_59_29"]
# folders += ["/checkpoint/albealfa/dumped/lwe_reduced_scaling_law_v6/2025_04_01_19_59_32"]
# folders += ["/checkpoint/albealfa/dumped/lwe_reduced_scaling_law_v6/2025_04_01_19_59_36"]
# folders += ["/checkpoint/albealfa/dumped/lwe_reduced_scaling_law_v6/2025_04_01_19_59_39"]
# folders += ["/checkpoint/albealfa/dumped/lwe_reduced_scaling_law_v6/2025_04_01_20_00_03"]
# folders += ["/checkpoint/albealfa/dumped/lwe_reduced_scaling_law_v6/2025_04_01_20_00_07"]
# folders += ["/checkpoint/albealfa/dumped/lwe_reduced_scaling_law_v6/2025_04_01_20_00_30"]
# folders += ["/checkpoint/albealfa/dumped/lwe_reduced_scaling_law_v6/2025_04_01_20_00_34"]
# folders += ["/checkpoint/albealfa/dumped/lwe_reduced_scaling_law_v6/2025_04_01_20_00_38"]
# folders += ["/checkpoint/albealfa/dumped/lwe_reduced_scaling_law_v6/2025_04_01_20_01_02"]
# folders += ["/checkpoint/albealfa/dumped/lwe_reduced_scaling_law_v6/2025_04_01_20_01_07"]
# folders += ["/checkpoint/albealfa/dumped/lwe_reduced_scaling_law_v6/2025_04_01_20_01_10"]
# folders += ["/checkpoint/albealfa/dumped/lwe_reduced_scaling_law_v6/2025_04_01_20_01_34"]
# folders += ["/checkpoint/albealfa/dumped/lwe_reduced_scaling_law_v6/2025_04_01_20_01_37"]
# folders += ["/checkpoint/albealfa/dumped/lwe_reduced_scaling_law_v6/2025_04_01_20_01_41"]
# folders += ["/checkpoint/albealfa/dumped/lwe_reduced_scaling_law_v6/2025_04_01_20_02_06"]
# folders += ["/checkpoint/albealfa/dumped/lwe_reduced_scaling_law_v6/2025_04_01_20_02_10"]
# folders += ["/checkpoint/albealfa/dumped/lwe_reduced_scaling_law_v6/2025_04_01_20_02_14"]
# folders += ["/checkpoint/albealfa/dumped/lwe_reduced_scaling_law_v6/2025_04_01_20_02_17"]
# folders += ["/checkpoint/albealfa/dumped/lwe_reduced_scaling_law_v6/2025_04_01_20_02_39"]
# folders += ["/checkpoint/albealfa/dumped/lwe_reduced_scaling_law_v6/2025_04_01_22_11_23"]
# folders += ["/checkpoint/albealfa/dumped/lwe_reduced_scaling_law_v6/2025_04_01_22_11_29"]
# folders += ["/checkpoint/albealfa/dumped/lwe_reduced_scaling_law_v6/2025_04_01_22_11_32"]
# folders += ["/checkpoint/albealfa/dumped/lwe_reduced_scaling_law_v6/2025_04_01_22_11_35"]
# folders += ["/checkpoint/albealfa/dumped/lwe_reduced_scaling_law_v6/2025_04_01_22_11_39"]
# folders += ["/checkpoint/albealfa/dumped/lwe_reduced_scaling_law_v6/2025_04_01_22_12_09"]
# folders += ["/checkpoint/albealfa/dumped/lwe_reduced_scaling_law_v6/2025_04_01_22_12_13"]
# folders += ["/checkpoint/albealfa/dumped/lwe_reduced_scaling_law_v6/2025_04_01_22_12_16"]
# folders += ["/checkpoint/albealfa/dumped/lwe_reduced_scaling_law_v6/2025_04_01_22_12_50"]
# folders += ["/checkpoint/albealfa/dumped/lwe_reduced_scaling_law_v6/2025_04_01_22_12_55"]
# folders += ["/checkpoint/albealfa/dumped/lwe_reduced_scaling_law_v6/2025_04_01_22_12_59"]
# folders += ["/checkpoint/albealfa/dumped/lwe_reduced_scaling_law_v6/2025_04_01_22_13_02"]
# folders += ["/checkpoint/albealfa/dumped/lwe_reduced_scaling_law_v6/2025_04_01_22_13_06"]
# folders += ["/checkpoint/albealfa/dumped/lwe_reduced_scaling_law_v6/2025_04_01_22_13_38"]
# folders += ["/checkpoint/albealfa/dumped/lwe_reduced_scaling_law_v6/2025_04_01_22_13_41"]
# folders += ["/checkpoint/albealfa/dumped/lwe_reduced_scaling_law_v6/2025_04_01_22_14_20"]
# folders += ["/checkpoint/albealfa/dumped/lwe_reduced_scaling_law_v6/2025_04_01_22_14_24"]
# folders += ["/checkpoint/albealfa/dumped/lwe_reduced_scaling_law_v6/2025_04_01_22_14_27"]
# folders += ["/checkpoint/albealfa/dumped/lwe_reduced_scaling_law_v6/2025_04_01_22_15_00"]
# folders += ["/checkpoint/albealfa/dumped/lwe_reduced_scaling_law_v6/2025_04_01_22_15_05"]

# DO NOT RUN AGAIN, FIND IT IN THE LOCAL SPREADSHEET - scaling law - killed, almost finished
folders += ["/checkpoint/albealfa/dumped/lwe_sl_no_rep_v9_N_256/2025_04_19_06_21_03"]
folders += ["/checkpoint/albealfa/dumped/lwe_sl_no_rep_v9_N_256/2025_04_19_06_21_07"]
folders += ["/checkpoint/albealfa/dumped/lwe_sl_no_rep_v9_N_256/2025_04_19_06_21_19"]
folders += ["/checkpoint/albealfa/dumped/lwe_sl_no_rep_v9_N_256/2025_04_19_06_21_23"]
folders += ["/checkpoint/albealfa/dumped/lwe_sl_no_rep_v9_N_256/2025_04_19_06_21_34"]
folders += ["/checkpoint/albealfa/dumped/lwe_sl_no_rep_v9_N_256/2025_04_19_06_21_38"]
folders += ["/checkpoint/albealfa/dumped/lwe_sl_no_rep_v9_N_256/2025_04_19_06_21_49"]
folders += ["/checkpoint/albealfa/dumped/lwe_sl_no_rep_v9_N_256/2025_04_19_06_21_53"]
folders += ["/checkpoint/albealfa/dumped/lwe_sl_no_rep_v9_N_256/2025_04_19_06_22_04"]
folders += ["/checkpoint/albealfa/dumped/lwe_sl_no_rep_v9_N_256/2025_04_19_06_22_08"]
folders += ["/checkpoint/albealfa/dumped/lwe_sl_no_rep_v9a_N_256/2025_04_20_20_06_56"]
folders += ["/checkpoint/albealfa/dumped/lwe_sl_no_rep_v9a_N_256/2025_04_20_20_07_00"]
folders += ["/checkpoint/albealfa/dumped/lwe_sl_no_rep_v9a_N_256/2025_04_20_20_07_03"]
folders += ["/checkpoint/albealfa/dumped/lwe_sl_no_rep_v9a_N_256/2025_04_20_20_07_07"]
folders += ["/checkpoint/albealfa/dumped/lwe_sl_no_rep_v9a_N_256/2025_04_20_20_07_11"]
folders += ["/checkpoint/albealfa/dumped/lwe_sl_no_rep_v9a_N_256/2025_04_20_20_07_15"]
folders += ["/checkpoint/albealfa/dumped/lwe_sl_no_rep_v9a_N_256/2025_04_20_20_07_19"]
folders += ["/checkpoint/albealfa/dumped/lwe_sl_no_rep_v9a_N_256/2025_04_20_20_07_23"]
folders += ["/checkpoint/albealfa/dumped/lwe_sl_no_rep_v9a_N_256/2025_04_20_20_07_27"]
folders += ["/checkpoint/albealfa/dumped/lwe_sl_no_rep_v9a_N_256/2025_04_20_20_07_31"]
folders += ["/checkpoint/albealfa/dumped/lwe_sl_no_rep_v9a_N_256/2025_04_20_20_07_35"]
folders += ["/checkpoint/albealfa/dumped/lwe_sl_no_rep_v9a_N_256/2025_04_20_20_27_15"]

# KILLED BY AWS - NEED TO RESTART
# folders += ["/checkpoint/albealfa/dumped/lwe_sl_no_rep_v11/2025_04_25_00_52_05"]
# folders += ["/checkpoint/albealfa/dumped/lwe_sl_no_rep_v11/2025_04_25_00_52_08"]
# folders += ["/checkpoint/albealfa/dumped/lwe_sl_no_rep_v11/2025_04_25_00_52_12"]
# folders += ["/checkpoint/albealfa/dumped/lwe_sl_no_rep_v11/2025_04_25_00_52_25"]
# folders += ["/checkpoint/albealfa/dumped/lwe_sl_no_rep_v11/2025_04_25_00_52_28"]
# folders += ["/checkpoint/albealfa/dumped/lwe_sl_no_rep_v11/2025_04_25_00_52_32"]
# folders += ["/checkpoint/albealfa/dumped/lwe_sl_no_rep_v11/2025_04_25_00_52_35"]
# folders += ["/checkpoint/albealfa/dumped/lwe_sl_no_rep_v11/2025_04_25_00_52_39"]
# folders += ["/checkpoint/albealfa/dumped/lwe_sl_no_rep_v11/2025_04_25_00_52_42"]
# folders += ["/checkpoint/albealfa/dumped/lwe_sl_no_rep_v11/2025_04_25_00_52_46"]
# folders += ["/checkpoint/albealfa/dumped/lwe_sl_no_rep_v11/2025_04_25_00_52_50"]
# folders += ["/checkpoint/albealfa/dumped/lwe_sl_no_rep_v11/2025_04_25_00_52_53"]
# folders += ["/checkpoint/albealfa/dumped/lwe_sl_no_rep_v11/2025_04_25_00_52_57"]
# folders += ["/checkpoint/albealfa/dumped/lwe_sl_no_rep_v11/2025_04_25_00_53_00"]
# folders += ["/checkpoint/albealfa/dumped/lwe_sl_no_rep_v11/2025_04_25_00_53_03"]
# folders += ["/checkpoint/albealfa/dumped/lwe_sl_no_rep_v11/2025_04_25_00_53_07"]
# folders += ["/checkpoint/albealfa/dumped/lwe_sl_no_rep_v11/2025_04_25_00_53_10"]
# folders += ["/checkpoint/albealfa/dumped/lwe_sl_no_rep_v11/2025_04_25_00_53_14"]
# folders += ["/checkpoint/albealfa/dumped/lwe_sl_no_rep_v11/2025_04_25_00_53_17"]
# folders += ["/checkpoint/albealfa/dumped/lwe_sl_no_rep_v11/2025_04_25_00_53_20"]
# folders += ["/checkpoint/albealfa/dumped/lwe_sl_no_rep_v11/2025_04_25_00_53_24"]
# folders += ["/checkpoint/albealfa/dumped/lwe_sl_no_rep_v11/2025_04_25_00_53_27"]
# folders += ["/checkpoint/albealfa/dumped/lwe_sl_no_rep_v11_b/2025_04_26_05_55_13"]
# folders += ["/checkpoint/albealfa/dumped/lwe_sl_no_rep_v11_b/2025_04_26_05_55_17"]
# folders += ["/checkpoint/albealfa/dumped/lwe_sl_no_rep_v11_b/2025_04_26_05_55_29"]
# folders += ["/checkpoint/albealfa/dumped/lwe_sl_no_rep_v11_b/2025_04_26_05_55_33"]
# folders += ["/checkpoint/albealfa/dumped/lwe_sl_no_rep_v11_b/2025_04_26_05_55_44"]
# folders += ["/checkpoint/albealfa/dumped/lwe_sl_no_rep_v11_b/2025_04_26_05_55_47"]
# folders += ["/checkpoint/albealfa/dumped/lwe_sl_no_rep_v11_b/2025_04_26_05_55_51"]
# folders += ["/checkpoint/albealfa/dumped/lwe_sl_no_rep_v11_b/2025_04_26_05_55_55"]
# folders += ["/checkpoint/albealfa/dumped/lwe_sl_no_rep_v11_b/2025_04_26_05_55_59"]
# folders += ["/checkpoint/albealfa/dumped/lwe_sl_no_rep_v11_b/2025_04_26_05_56_03"]
# folders += ["/checkpoint/albealfa/dumped/lwe_sl_no_rep_v11_b/2025_04_26_05_56_06"]
# folders += ["/checkpoint/albealfa/dumped/lwe_sl_no_rep_v11_b/2025_04_26_05_56_16"]

FAST_COMPUTATION = True

PARAMS_KEYS = [
    "N",
    "Q",
    "lr", 
    "data_folder",
    "weight_decay",
    "clip_grad_norm",
    "data_budget", 
    "hamming_weight", 
    "hamming_weight_cruel", 
    "secret_seed", 
    "model_seed", 
    "data_order_seed", 
    "n_enc_layers", 
    "hidden_dim", 
    "add_cool_cruel_embedding", 
    "status",
    "batch_size",
]

MODELS = 1
METRIC_KEYS = {"epoch": max, "recovered": max, "recovered_epoch": min, "attempts_1_epochs": min, "attempts_50_epochs": min, "attempts_200_epochs": min}

for model in range(MODELS):
    METRIC_KEYS.update(
        {
            f"standard_recovered_model_{model}": max,
            f"standard_num_bits_recovered_model_{model}": max,
            f"standard_recovered_epoch_model_{model}": max,
            f"cruel_lowest_pos_model_{model}": min,
            f"cruel_sum_pos_model_{model}": min,
            f"cruel_right_pos_model_{model}": max,
        }
    )

KEYS = PARAMS_KEYS + list(METRIC_KEYS.keys()) + [f"attempts_model_{model}" for model in range(MODELS)]


def process_experiment(folder, experiment):
    final_folder = os.path.join(folder, experiment)
    ngpus = len([x for x in os.listdir(final_folder) if x.endswith(".err")])
    stderr = os.path.join(final_folder, f"{experiment}_{ngpus-1}_log.err")
    stdout = os.path.join(final_folder, f"{experiment}_{ngpus-1}_log.out")
    params_path = os.path.join(final_folder, "params.pkl")
    result_path = os.path.join(final_folder, "results.pkl")
    dict_obj = {"status": "RUNNING"}
    date = folder.split("/")[-1]

    if os.path.exists(stdout):
        with open(stdout, "r") as f:
            for line in f:
                if "__grid_params__: " in line:
                    dict_obj |= json.loads(line[17:].strip().replace("'", '"').replace("True", "true").replace("False", "false"))
                    break
    if date <= "2025_04_16_06_21_53":
        if os.path.exists(stderr):
            with open(stderr, "r") as f:
                lines = [l for l in f]
                if FAST_COMPUTATION:
                    lines = lines[-400:]
            for line in lines:
                if "- {" in line:
                    res = json.loads("{" + line.split("- {")[-1].replace("'", '"').replace("False", "false").replace("True", "true"))
                    for key, f in METRIC_KEYS.items():
                        if key in res:
                            dict_obj[key] = f(res[key], dict_obj.get(key, -float("inf") if f == max else float("inf")))

                    for model in range(MODELS):
                        if f"cruel_lowest_pos_model_{model}" in dict_obj:
                            attempts = math.comb(dict_obj[f"cruel_lowest_pos_model_{model}"] + dict_obj["hamming_weight_cruel"], dict_obj["hamming_weight_cruel"])
                            if attempts <= 1 and dict_obj.get("attempts_1_epochs", None) is None:
                                dict_obj["attempts_1_epochs"] = dict_obj["epoch"]
                            if attempts <= 50 and dict_obj.get("attempts_50_epochs", None) is None:
                                dict_obj["attempts_50_epochs"] = dict_obj["epoch"]
                            if attempts <= 200 and dict_obj.get("attempts_200_epochs", None) is None:
                                dict_obj["attempts_200_epochs"] = dict_obj["epoch"]
                            dict_obj[f"attempts_model_{model}"] = attempts
                        else:
                            dict_obj[f"attempts_model_{model}"] = np.nan

                if "srun: Terminating" in line:
                    dict_obj["status"] = "ERROR"

    else:
        if os.path.exists(result_path):
            results = pickle.load(open(result_path, "rb"))
            params = pickle.load(open(params_path, "rb"))
            for epoch, res in results.items():
                for key, f in METRIC_KEYS.items():
                    if key in res:
                        dict_obj[key] = f(res[key], dict_obj.get(key, -float("inf") if f == max else float("inf")))

                for model in range(MODELS):
                    if f"cruel_lowest_pos_model_{model}" in dict_obj:
                        attempts = math.comb(dict_obj[f"cruel_lowest_pos_model_{model}"] + dict_obj["hamming_weight_cruel"], dict_obj["hamming_weight_cruel"])
                        if attempts <= 1 and dict_obj.get("attempts_1_epochs", None) is None:
                            dict_obj["attempts_1_epochs"] = dict_obj["epoch"]
                        if attempts <= 50 and dict_obj.get("attempts_50_epochs", None) is None:
                            dict_obj["attempts_50_epochs"] = dict_obj["epoch"]
                        if attempts <= 200 and dict_obj.get("attempts_200_epochs", None) is None:
                            dict_obj["attempts_200_epochs"] = dict_obj["epoch"]
                        dict_obj[f"attempts_model_{model}"] = attempts
                    else:
                        dict_obj[f"attempts_model_{model}"] = np.nan

    if dict_obj.get("recovered_0", 0):
        dict_obj["status"] = "RECOVERED"
    return dict_obj


def is_experiment_folder(s):
    parts = s.split("_")
    if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
        return True
    return False


data = [row.split() for row in subprocess.check_output(["squeue", "--me", "-o", "%i %j %t"]).decode("utf-8").split("\n") if row][1:]
data = {job[0]: job[2] for job in data}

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
            result = process_experiment(folder, experiment)
            if result["status"] != "RECOVERED":
                if data.get(experiment, None) is not None:
                    result["status"] = "RUNNING"
                elif data.get(experiment, None) is None and result["status"] == "RUNNING":
                    result["status"] = "FINISHED"
            results[name] = result
        except:
            pass

df = pandas.DataFrame(results.values(), index=results.keys())
df = df[list(df.columns.intersection(KEYS))]

cols = (df.nunique() != 1) | (df.isnull().any())
if "rd" in sys.argv:
    df = df.loc[:, cols]

with open("output.txt", "w") as f:
    print(df.to_string(), file=f)
