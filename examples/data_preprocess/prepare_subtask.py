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
PROBLEMATIC_TRAINING_SET = {
    4, 5, 14, 16, 23, 26, 27, 29, 33, 35, 43, 44, 45, 46, 48, 55, 56, 58, 59, 60, 
    64, 66, 70, 89, 94, 95, 97, 101, 105, 106, 108, 109, 110, 115, 119, 121, 125, 
    129, 136, 139, 148, 150, 155, 161, 163, 167, 169, 170, 171, 172, 177, 180, 181, 
    184, 187, 195, 199, 201, 202, 206, 207, 211, 219, 220, 221, 222, 226, 229, 232, 
    234, 235, 237, 239, 246, 267, 268, 269, 272, 287, 290, 355, 361, 369, 373, 386, 
    392, 396, 421, 495, 496, 497, 500, 501, 502, 503, 504, 505, 506, 508, 510, 511, 
    512, 513, 514, 516, 518, 519, 520, 521, 522, 523, 524, 526, 528, 529, 530, 531, 
    533, 534, 535, 536, 537, 539, 541, 542, 543, 544, 545, 546, 548, 550, 552, 553, 
    554, 555, 556, 560, 561, 562, 563, 564, 565, 566, 569, 570, 573, 576, 579, 582, 
    585, 588, 591, 594, 597, 600, 603, 606, 609, 612, 615, 629, 632, 635, 641, 642, 
    645, 647, 649, 667, 668, 669, 670, 671, 672, 673, 674, 676, 679, 686, 687, 690, 
    693, 696, 698, 699, 700, 702, 706, 709, 712, 713, 714, 715, 716, 717, 718, 719, 
    720, 780, 781, 782, 783, 784, 785, 786, 787, 788, 789, 790, 791, 792, 793, 794, 
    795, 796, 797, 799, 802, 860, 861, 862, 863, 864, 865, 866, 867, 868, 869, 870, 
    871, 872, 873, 874, 875, 876, 877, 878, 879, 880, 881, 882, 885, 888, 889, 891, 
    892, 893, 894, 895, 896, 897, 898, 899, 900, 906, 907, 908, 909, 910, 911, 917, 
    918, 919, 920, 948, 954, 955, 956, 957, 958, 959, 960, 961, 962, 976, 977, 978, 
    979, 980, 987, 988, 989, 990, 1075, 1179, 1180, 1181, 1182, 1183, 1184, 1185, 1186, 
    1187, 1188, 1189, 1190, 1191, 1192, 1193, 1194, 1195, 1203, 1204, 1205, 1206, 1207, 
    1208, 1209, 1212, 1213, 1214, 1215, 1216, 1228, 1229, 1230, 1231, 1232, 1233, 1234, 
    1236, 1237, 1238, 1239, 1245, 1246, 1247, 1248, 1249, 1250, 1251, 1253, 1254, 1255, 
    1256, 1257, 1261, 1262, 1263, 1264, 1267, 1275, 1276, 1277, 1278, 1279, 1280, 1281, 
    1282, 1283, 1284, 1285, 1286, 1287, 1288, 1289, 1290, 1329, 1393, 1419,
    # date picker tasks with 0 SR:
    1282, 1283, 1284, 1285, 1286, 1287, 1288, 1289, 1290, 1329, 1393, 1419,  
    1258, 300, 328, 371, 376, 498, 499, 509, 517, 525, 532, 540, 547, 551, 644, 689, 8,
    926, 927, 928, 929, 930, 982, 983,
}

# Generated with create_sampled_sets.py --target_size 128
TRAIN_SAMPLED_128_SET = [f'browsergym/subtaskbench.online_train.{i}' for i in [
    233, 10, 62, 32, 17, 0, 49, 71, 9, 122,
    34, 200, 42, 277, 262, 270, 282, 375, 248, 303,
    263, 253, 324, 252, 261, 354, 434, 619, 568, 621,
    618, 493, 435, 617, 558, 616, 456, 473, 515, 695,
    626, 627, 662, 704, 630, 675, 684, 655, 624, 650,
    658, 654, 756, 823, 801, 830, 800, 821, 804, 741,
    827, 828, 752, 742, 813, 848, 887, 847, 841, 855,
    846, 890, 886, 853, 834, 856, 835, 884, 925, 903,
    992, 974, 913, 949, 902, 985, 942, 950, 904, 968,
    986, 1029, 1173, 1043, 1054, 1035, 1058, 1050, 1040, 1046,
    1042, 1044, 1047, 1053, 1295, 1175, 1219, 1197, 1265, 1259,
    1201, 1178, 1271, 1226, 1252, 1224, 1322, 1439, 1429, 1435,
    1424, 1371, 1425, 1426, 1401, 1343, 1391, 1431
]]
# fmt: on

# Generated with create_sampled_sets.py --target_size 256
TRAIN_SAMPLED_256_SET = [f'browsergym/subtaskbench.online_train.{i}' for i in [
    233, 10, 62, 32, 17, 0, 49, 71, 9, 122,
    34, 200, 42, 186, 132, 30, 74, 96, 127, 1,
    7, 19, 72, 36, 20, 68, 277, 262, 270, 282,
    375, 248, 303, 263, 253, 324, 252, 261, 354, 368,
    257, 265, 294, 289, 271, 298, 255, 332, 259, 276,
    326, 249, 434, 619, 568, 621, 618, 493, 435, 617,
    558, 616, 456, 473, 515, 567, 463, 559, 623, 598,
    454, 622, 438, 467, 453, 440, 432, 620, 695, 626,
    627, 662, 704, 630, 675, 684, 655, 624, 650, 658,
    654, 685, 653, 711, 683, 701, 636, 660, 625, 651,
    665, 708, 628, 664, 756, 823, 801, 830, 800, 821,
    804, 741, 827, 828, 752, 742, 813, 807, 803, 818,
    798, 814, 779, 810, 754, 832, 740, 819, 831, 817,
    848, 887, 847, 841, 855, 846, 890, 886, 853, 834,
    856, 835, 884, 851, 845, 844, 843, 833, 858, 838,
    837, 857, 849, 850, 883, 859, 925, 903, 992, 974,
    913, 949, 902, 985, 942, 950, 904, 968, 986, 914,
    934, 973, 924, 965, 938, 941, 972, 905, 993, 937,
    901, 1029, 1173, 1043, 1054, 1035, 1058, 1050, 1040, 1046,
    1042, 1044, 1047, 1053, 1051, 1048, 1041, 1049, 1052, 1045,
    1073, 1095, 1106, 1117, 1128, 1139, 1295, 1175, 1219, 1197,
    1265, 1259, 1201, 1178, 1271, 1226, 1252, 1224, 1177, 1176,
    1274, 1174, 1241, 1235, 1202, 1227, 1244, 1291, 1260, 1266,
    1240, 1322, 1439, 1429, 1435, 1424, 1371, 1425, 1426, 1401,
    1343, 1391, 1431, 1335, 1299, 1390, 1336, 1427, 1418, 1442,
    1436, 1392, 1351, 1421, 1297, 1374
]]

# fmt: on

FILTERED_TRAINING_SET = [
    f"browsergym/subtaskbench.online_train.{i}"
    for i in set(range(0, 1443)) - PROBLEMATIC_TRAINING_SET
]


def shuffle_dataset_with_epoch_boundaries(dataset, epoch):
    shuffled_dataset = []
    for _ in range(epoch):
        random.shuffle(dataset)
        shuffled_dataset.extend(dataset)
    return shuffled_dataset


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--local_dir", default="~/data/verl-agent/subtask/")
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
        train_set = shuffle_dataset_with_epoch_boundaries(FULL_EVAL_SET, args.epoch)
        test_set = shuffle_dataset_with_epoch_boundaries(FULL_EVAL_SET, args.epoch)
    elif args.task_set == "random_eval_set":
        random.shuffle(FULL_EVAL_SET)
        train_set = FULL_EVAL_SET[0 : args.train_data_size]
        test_set = FULL_EVAL_SET[0 : args.val_data_size]
        train_set = shuffle_dataset_with_epoch_boundaries(train_set, args.epoch)
        test_set = shuffle_dataset_with_epoch_boundaries(test_set, args.epoch)
    elif args.task_set == "filtered_training_set":
        train_set = shuffle_dataset_with_epoch_boundaries(FILTERED_TRAINING_SET, args.epoch)
        test_set = shuffle_dataset_with_epoch_boundaries(FILTERED_TRAINING_SET, args.epoch)
    elif args.task_set == "random_filtered_training_set":
        random.shuffle(FILTERED_TRAINING_SET)
        train_set = FILTERED_TRAINING_SET[0 : args.train_data_size]
        test_set = FILTERED_TRAINING_SET[0 : args.val_data_size]
        train_set = shuffle_dataset_with_epoch_boundaries(train_set, args.epoch)
        test_set = shuffle_dataset_with_epoch_boundaries(test_set, args.epoch)
    elif args.task_set == "train_sampled_128_set":
        train_set = shuffle_dataset_with_epoch_boundaries(TRAIN_SAMPLED_128_SET, args.epoch)
        test_set = shuffle_dataset_with_epoch_boundaries(TRAIN_SAMPLED_128_SET, args.epoch)
    elif args.task_set == "train_sampled_256_set":
        train_set = shuffle_dataset_with_epoch_boundaries(TRAIN_SAMPLED_256_SET, args.epoch)
        test_set = shuffle_dataset_with_epoch_boundaries(TRAIN_SAMPLED_256_SET, args.epoch)
    elif args.task_set == "train_sampled_256_and_dev_set":
        combined = TRAIN_SAMPLED_256_SET + FULL_EVAL_SET
        train_set = shuffle_dataset_with_epoch_boundaries(combined, args.epoch)
        test_set = shuffle_dataset_with_epoch_boundaries(combined, args.epoch)
    elif args.task_set == "train_and_dev_set":
        combined = FILTERED_TRAINING_SET + FULL_EVAL_SET
        train_set = shuffle_dataset_with_epoch_boundaries(combined, args.epoch)
        test_set = shuffle_dataset_with_epoch_boundaries(combined, args.epoch)        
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

    # Ensure local directory exists
    os.makedirs(local_dir, exist_ok=True)

    train_dataset.to_parquet(os.path.join(local_dir, "train.parquet"))
    test_dataset.to_parquet(os.path.join(local_dir, "test.parquet"))

    print(
        f"Created subtask dataset with {len(train_dataset)} train samples and {len(test_dataset)} test samples"
    )
    print(f"Saved to {local_dir}")
