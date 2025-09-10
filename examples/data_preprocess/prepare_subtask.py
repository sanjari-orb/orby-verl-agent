# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
Preprocess the subtask dataset to parquet format
"""

import random
import os
import datasets
import pandas as pd

from verl.utils.hdfs_io import copy, makedirs
import argparse

CHENGS_128_SET = [
    f"browsergym/subtaskbench.online.{i}" for i in range(100, 229) if i != 189
]

# Full eval set
FULL_EVAL_SET = [
    f"browsergym/subtaskbench.online.{i}" for i in range(0, 239) if i != 189
]

# Training set env names
FULL_TRAIN_SET = [f"browsergym/subtaskbench.online_train.{i}" for i in range(0, 1443)]
TRAIN_DOC_TEST_SET = [
    f"browsergym/subtaskbench.online_train.{i}" for i in range(0, 244)
]
DROPDOWN_SET = [f"browsergym/subtaskbench.online_train.{i}" for i in range(244, 431)]

OVERFIT_1_TASK = [
    "browsergym/subtaskbench.online.61",
]

# For old script. We can use OVERFIT_1_TASK with env.rollout.n=8 instead.
LEGACY_1_TASK = [
    "browsergym/subtaskbench.online.61",
    "browsergym/subtaskbench.online.61",
    "browsergym/subtaskbench.online.61",
    "browsergym/subtaskbench.online.61",
    "browsergym/subtaskbench.online.61",
    "browsergym/subtaskbench.online.61",
    "browsergym/subtaskbench.online.61",
    "browsergym/subtaskbench.online.61",
]

OVERFIT_2_TASK = [
    "browsergym/subtaskbench.online.61",
    "browsergym/subtaskbench.online.44",
]

OVERFIT_4_TASK = [
    "browsergym/subtaskbench.online.61",
    "browsergym/subtaskbench.online.44",
    "browsergym/subtaskbench.online.231",
    "browsergym/subtaskbench.online.115",
]

EXP_10_SET = [
    "browsergym/subtaskbench.online.9",
    "browsergym/subtaskbench.online.115",
    "browsergym/subtaskbench.online.128",
    "browsergym/subtaskbench.online.129",
    "browsergym/subtaskbench.online.179",
    "browsergym/subtaskbench.online.231",
    "browsergym/subtaskbench.online.44",
    "browsergym/subtaskbench.online.61",
]

EXP_10_NO_SLIDER_SET = [
    "browsergym/subtaskbench.online.9",
    "browsergym/subtaskbench.online.115",
    "browsergym/subtaskbench.online.179",
    "browsergym/subtaskbench.online.231",
    "browsergym/subtaskbench.online.44",
    "browsergym/subtaskbench.online.61",
    "browsergym/subtaskbench.online.105",
    "browsergym/subtaskbench.online.149",
]

# fmt: off
SYSTEM_MENU_TRAINING_SET = {
    4, 14, 16, 23, 26, 27, 29, 33, 35, 43, 45, 46, 
    48, 55, 56, 58, 59, 60, 66, 70, 89, 94, 95, 97, 
    105, 108, 109, 110, 115, 629, 119, 121, 125, 129, 
    641, 642, 647, 136, 649, 139, 148, 150, 155, 667, 
    669, 1179, 1180, 1181, 161, 673, 163, 676, 1182, 
    1183, 167, 1184, 169, 170, 171, 172, 1188, 686, 687, 
    1191, 177, 1193, 1194, 180, 181, 1203, 1204, 184, 
    1205, 698, 699, 700, 1206, 702, 1207, 1208, 1212, 
    706, 195, 1213, 1214, 1215, 199, 712, 201, 202, 1228, 
    1229, 206, 207, 1230, 1231, 1232, 211, 1233, 1234, 
    1237, 1238, 1239, 220, 221, 222, 1245, 1246, 1247, 
    226, 1248, 1249, 229, 1250, 1251, 232, 1253, 234, 
    235, 1254, 237, 1255, 239, 1256, 1261, 1262, 1263, 
    1264, 1275, 1276, 1277, 1278, 1279, 1280, 1281, 1282, 
    1283, 1284, 1285, 1286, 1287, 1288, 1289, 1290, 1185, 
    1186, 1187, 861, 862, 1189, 864, 866, 867, 868, 869, 
    870, 1190, 872, 873, 874, 875, 876, 877, 878, 879, 880, 
    881, 882, 1192, 885, 1195, 906, 909, 917, 919, 441, 954, 
    956, 958, 448, 457, 465, 473, 481, 1216, 489
}
# fmt: on

# Generated with create_sampled_sets.py
TRAIN_SAMPLED_128_SET = [f'browsergym/subtaskbench.online_train.{i}' for i in [
    219, 20, 62, 0, 2, 200, 15, 42, 9, 122,
    186, 17, 132, 273, 261, 260, 248, 253, 252, 285,
    263, 267, 373, 270, 282, 363, 437, 502, 565, 621,
    618, 568, 508, 435, 503, 566, 617, 572, 619, 664,
    624, 648, 640, 627, 711, 674, 645, 653, 626, 633,
    628, 713, 752, 813, 803, 824, 759, 755, 823, 804,
    822, 805, 830, 799, 800, 847, 848, 892, 890, 897,
    886, 893, 859, 846, 863, 887, 896, 899, 922, 905,
    992, 960, 910, 967, 984, 908, 941, 913, 978, 904,
    903, 1020, 1173, 1044, 1054, 1035, 1058, 1050, 1046, 1040,
    1043, 1042, 1047, 1053, 1270, 1197, 1175, 1219, 1274, 1209,
    1240, 1259, 1176, 1235, 1292, 1224, 1435, 1422, 1297, 1430,
    1335, 1441, 1384, 1425, 1351, 1411, 1426, 1356
]]

NON_SYSTEM_MENU_TRAINING_SET = [
    f"browsergym/subtaskbench.online_train.{i}"
    for i in set(range(0, 1443)) - SYSTEM_MENU_TRAINING_SET
]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--local_dir", default="~/data/verl-agent/subtask/")
    parser.add_argument("--hdfs_dir", default=None)
    parser.add_argument("--task_set", default="legacy_1_task", type=str)
    parser.add_argument("--task_index", default=0, type=int)
    parser.add_argument("--train_data_size", default=200, type=int)
    parser.add_argument("--val_data_size", default=39, type=int)
    parser.add_argument("--random_seed", default=42, type=int)

    # We replicate the dataset with epoch here instead of in the training
    # code because the last incomplete batch will be dropped in the training.
    # For a dataset of 63 examples and batch size 32, the last 31 examples will
    # be dropped for each epoch during training. In total, 31 * epoch examples will
    # be dropped (almost half of the dataset). Instead, if we replicate the dataset
    # here, only one last incomplete batch will be dropped.
    parser.add_argument("--epoch", default=1, type=int)

    args = parser.parse_args()

    random.seed(args.random_seed)

    if args.task_set == "legacy_1_task":
        train_set = LEGACY_1_TASK
        test_set = LEGACY_1_TASK
    elif args.task_set == "overfit_1_task":
        train_set = OVERFIT_1_TASK
        test_set = OVERFIT_1_TASK
    elif args.task_set == "overfit_2_task":
        train_set = OVERFIT_2_TASK
        test_set = OVERFIT_2_TASK
    elif args.task_set == "overfit_4_task":
        train_set = OVERFIT_4_TASK
        test_set = OVERFIT_4_TASK
    elif args.task_set == "exp_10_set":
        train_set = EXP_10_SET
        test_set = EXP_10_SET
    elif args.task_set == "exp_10_no_slider_set":
        train_set = EXP_10_NO_SLIDER_SET
        test_set = EXP_10_NO_SLIDER_SET
    elif args.task_set == "select_one_from_task_set":
        train_set = EXP_10_SET
        train_set = [train_set[args.task_index]] * 8
        test_set = EXP_10_SET
        test_set = [test_set[args.task_index]] * 8
    elif args.task_set == "chengs_128_set":
        # Only split Cheng's dataset for now.
        random.shuffle(CHENGS_128_SET)
        train_set = CHENGS_128_SET[0 : args.train_data_size]
        test_set = CHENGS_128_SET[
            args.train_data_size : args.train_data_size + args.val_data_size
        ]
    elif args.task_set == "full_train_set":
        train_set = FULL_TRAIN_SET * args.epoch
        test_set = FULL_TRAIN_SET * args.epoch
        random.shuffle(train_set)
        random.shuffle(test_set)
    elif args.task_set == "train_doc_test_set":
        train_set = TRAIN_DOC_TEST_SET
        test_set = TRAIN_DOC_TEST_SET
    elif args.task_set == "dropdown_set":
        train_set = DROPDOWN_SET
        test_set = DROPDOWN_SET
    elif args.task_set == "full_eval_set":
        train_set = FULL_EVAL_SET * args.epoch
        test_set = FULL_EVAL_SET * args.epoch
        random.shuffle(train_set)
        random.shuffle(test_set)
    elif args.task_set == "random_eval_set":
        random.shuffle(FULL_EVAL_SET)
        train_set = FULL_EVAL_SET[0 : args.train_data_size] * args.epoch
        test_set = FULL_EVAL_SET[0 : args.val_data_size] * args.epoch
        random.shuffle(train_set)
        random.shuffle(test_set)
    elif args.task_set == "non_system_menu_training_set":
        train_set = NON_SYSTEM_MENU_TRAINING_SET * args.epoch
        test_set = NON_SYSTEM_MENU_TRAINING_SET * args.epoch
        random.shuffle(train_set)
        random.shuffle(test_set)
    elif args.task_set == "random_non_system_menu_training_set":
        random.shuffle(NON_SYSTEM_MENU_TRAINING_SET)
        train_set = NON_SYSTEM_MENU_TRAINING_SET[0 : args.train_data_size] * args.epoch
        test_set = NON_SYSTEM_MENU_TRAINING_SET[0 : args.val_data_size] * args.epoch
        random.shuffle(train_set)
        random.shuffle(test_set)
    elif args.task_set == "train_sampled_128_set":
        train_set = TRAIN_SAMPLED_128_SET * args.epoch
        test_set = TRAIN_SAMPLED_128_SET * args.epoch
        random.shuffle(train_set)
        random.shuffle(test_set)
    else:
        raise ValueError(f"Invalid task set: {args.task_set}")

    def create_subtask_data(dataset, split):
        data_list = []

        for idx, env_name in enumerate(dataset):
            data = {
                "data_source": "subtask",
                "prompt": [
                    {
                        "role": "user",
                        "content": "Complete the goal",
                    }
                ],
                "ability": "agent",
                "extra_info": {
                    "split": split,
                    "index": idx,
                    "env_name": env_name,
                },
            }
            data_list.append(data)
        return data_list

    # Create train and test datasets
    train_data = create_subtask_data(train_set, "train")
    test_data = create_subtask_data(test_set, "test")

    # Convert to datasets
    train_dataset = datasets.Dataset.from_pandas(pd.DataFrame(train_data))
    test_dataset = datasets.Dataset.from_pandas(pd.DataFrame(test_data))

    local_dir = args.local_dir
    hdfs_dir = args.hdfs_dir

    # Ensure local directory exists
    os.makedirs(local_dir, exist_ok=True)

    train_dataset.to_parquet(os.path.join(local_dir, "train.parquet"))
    test_dataset.to_parquet(os.path.join(local_dir, "test.parquet"))

    if hdfs_dir is not None:
        makedirs(hdfs_dir)
        copy(src=local_dir, dst=hdfs_dir)

    print(
        f"Created subtask dataset with {len(train_dataset)} train samples and {len(test_dataset)} test samples"
    )
    print(f"Saved to {local_dir}")
