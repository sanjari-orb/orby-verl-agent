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
    'browsergym/subtaskbench.online.100',
    'browsergym/subtaskbench.online.101',
    'browsergym/subtaskbench.online.102',
    'browsergym/subtaskbench.online.103',
    'browsergym/subtaskbench.online.104',
    'browsergym/subtaskbench.online.105',
    'browsergym/subtaskbench.online.106',
    'browsergym/subtaskbench.online.107',
    'browsergym/subtaskbench.online.108',
    'browsergym/subtaskbench.online.109',
    'browsergym/subtaskbench.online.110',
    'browsergym/subtaskbench.online.111',
    'browsergym/subtaskbench.online.112',
    'browsergym/subtaskbench.online.113',
    'browsergym/subtaskbench.online.114',
    'browsergym/subtaskbench.online.115',
    'browsergym/subtaskbench.online.116',
    'browsergym/subtaskbench.online.117',
    'browsergym/subtaskbench.online.118',
    'browsergym/subtaskbench.online.119',
    'browsergym/subtaskbench.online.120',
    'browsergym/subtaskbench.online.121',
    'browsergym/subtaskbench.online.122',
    'browsergym/subtaskbench.online.123',
    'browsergym/subtaskbench.online.124',
    'browsergym/subtaskbench.online.125',
    'browsergym/subtaskbench.online.126',
    'browsergym/subtaskbench.online.127',
    'browsergym/subtaskbench.online.128',
    'browsergym/subtaskbench.online.129',
    'browsergym/subtaskbench.online.130',
    'browsergym/subtaskbench.online.131',
    'browsergym/subtaskbench.online.132',
    'browsergym/subtaskbench.online.133',
    'browsergym/subtaskbench.online.134',
    'browsergym/subtaskbench.online.135',
    'browsergym/subtaskbench.online.136',
    'browsergym/subtaskbench.online.137',
    'browsergym/subtaskbench.online.138',
    'browsergym/subtaskbench.online.139',
    'browsergym/subtaskbench.online.140',
    'browsergym/subtaskbench.online.141',
    'browsergym/subtaskbench.online.142',
    'browsergym/subtaskbench.online.143',
    'browsergym/subtaskbench.online.144',
    'browsergym/subtaskbench.online.145',
    'browsergym/subtaskbench.online.146',
    'browsergym/subtaskbench.online.147',
    'browsergym/subtaskbench.online.148',
    'browsergym/subtaskbench.online.149',
    'browsergym/subtaskbench.online.150',
    'browsergym/subtaskbench.online.151',
    'browsergym/subtaskbench.online.152',
    'browsergym/subtaskbench.online.153',
    'browsergym/subtaskbench.online.154',
    'browsergym/subtaskbench.online.155',
    'browsergym/subtaskbench.online.156',
    'browsergym/subtaskbench.online.157',
    'browsergym/subtaskbench.online.158',
    'browsergym/subtaskbench.online.159',
    'browsergym/subtaskbench.online.160',
    'browsergym/subtaskbench.online.161',
    'browsergym/subtaskbench.online.162',
    'browsergym/subtaskbench.online.163',
    'browsergym/subtaskbench.online.164',
    'browsergym/subtaskbench.online.165',
    'browsergym/subtaskbench.online.166',
    'browsergym/subtaskbench.online.167',
    'browsergym/subtaskbench.online.168',
    'browsergym/subtaskbench.online.169',
    'browsergym/subtaskbench.online.170',
    'browsergym/subtaskbench.online.171',
    'browsergym/subtaskbench.online.172',
    'browsergym/subtaskbench.online.173',
    'browsergym/subtaskbench.online.174',
    'browsergym/subtaskbench.online.175',
    'browsergym/subtaskbench.online.176',
    'browsergym/subtaskbench.online.177',
    'browsergym/subtaskbench.online.178',
    'browsergym/subtaskbench.online.179',
    'browsergym/subtaskbench.online.180',
    'browsergym/subtaskbench.online.181',
    'browsergym/subtaskbench.online.182',
    'browsergym/subtaskbench.online.183',
    'browsergym/subtaskbench.online.184',
    'browsergym/subtaskbench.online.185',
    'browsergym/subtaskbench.online.186',
    'browsergym/subtaskbench.online.187',
    'browsergym/subtaskbench.online.188',
    #'browsergym/subtaskbench.online.189', # this one is broken
    'browsergym/subtaskbench.online.190',
    'browsergym/subtaskbench.online.191',
    'browsergym/subtaskbench.online.192',
    'browsergym/subtaskbench.online.193',
    'browsergym/subtaskbench.online.194',
    'browsergym/subtaskbench.online.195',
    'browsergym/subtaskbench.online.196',
    'browsergym/subtaskbench.online.197',
    'browsergym/subtaskbench.online.198',
    'browsergym/subtaskbench.online.199',
    'browsergym/subtaskbench.online.200',
    'browsergym/subtaskbench.online.201',
    'browsergym/subtaskbench.online.202',
    'browsergym/subtaskbench.online.203',
    'browsergym/subtaskbench.online.204',
    'browsergym/subtaskbench.online.205',
    'browsergym/subtaskbench.online.206',
    'browsergym/subtaskbench.online.207',
    'browsergym/subtaskbench.online.208',
    'browsergym/subtaskbench.online.209',
    'browsergym/subtaskbench.online.210',
    'browsergym/subtaskbench.online.211',
    'browsergym/subtaskbench.online.212',
    'browsergym/subtaskbench.online.213',
    'browsergym/subtaskbench.online.214',
    'browsergym/subtaskbench.online.215',
    'browsergym/subtaskbench.online.216',
    'browsergym/subtaskbench.online.217',
    'browsergym/subtaskbench.online.218',
    'browsergym/subtaskbench.online.219',
    'browsergym/subtaskbench.online.220',
    'browsergym/subtaskbench.online.221',
    'browsergym/subtaskbench.online.222',
    'browsergym/subtaskbench.online.223',
    'browsergym/subtaskbench.online.224',
    'browsergym/subtaskbench.online.225',
    'browsergym/subtaskbench.online.226',
    'browsergym/subtaskbench.online.227',
    'browsergym/subtaskbench.online.228',
]
#shuffle the CHENGS_128_SET
random.shuffle(CHENGS_128_SET)

OVERFIT_1_TASK = [
    'browsergym/subtaskbench.online.61',
]

# For old script. We can use OVERFIT_1_TASK with env.rollout.n=8 instead.
LEGACY_1_TASK = [
    'browsergym/subtaskbench.online.61',
    'browsergym/subtaskbench.online.61',
    'browsergym/subtaskbench.online.61',
    'browsergym/subtaskbench.online.61',
    'browsergym/subtaskbench.online.61',
    'browsergym/subtaskbench.online.61',
    'browsergym/subtaskbench.online.61',
    'browsergym/subtaskbench.online.61',
]

OVERFIT_2_TASK = [
    'browsergym/subtaskbench.online.61',
    'browsergym/subtaskbench.online.44',
    'browsergym/subtaskbench.online.61',
    'browsergym/subtaskbench.online.44',
    'browsergym/subtaskbench.online.61',
    'browsergym/subtaskbench.online.44',
    'browsergym/subtaskbench.online.61',
    'browsergym/subtaskbench.online.44',
]

OVERFIT_4_TASK = [
    'browsergym/subtaskbench.online.61',
    'browsergym/subtaskbench.online.44',
    'browsergym/subtaskbench.online.231',
    'browsergym/subtaskbench.online.115',
]

EXP_10_SET = [
    'browsergym/subtaskbench.online.9',
    'browsergym/subtaskbench.online.115',
    'browsergym/subtaskbench.online.128',
    'browsergym/subtaskbench.online.129',
    'browsergym/subtaskbench.online.179',
    'browsergym/subtaskbench.online.231',
    'browsergym/subtaskbench.online.44',
    'browsergym/subtaskbench.online.61',
]

EXP_10_NO_SLIDER_SET = [
    'browsergym/subtaskbench.online.9',
    'browsergym/subtaskbench.online.115',
    'browsergym/subtaskbench.online.179',
    'browsergym/subtaskbench.online.231',
    'browsergym/subtaskbench.online.44',
    'browsergym/subtaskbench.online.61',
    'browsergym/subtaskbench.online.105',
    'browsergym/subtaskbench.online.149',
]


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--local_dir', default='~/data/verl-agent/subtask/')
    parser.add_argument('--hdfs_dir', default=None)
    parser.add_argument('--task_set', default='legacy_1_task', type=str)
    parser.add_argument('--task_index', default=0, type=int)
    parser.add_argument('--train_data_size', default=200, type=int)
    parser.add_argument('--val_data_size', default=39, type=int)

    args = parser.parse_args()

    if args.task_set == 'legacy_1_task':
        train_set = LEGACY_1_TASK
        test_set = LEGACY_1_TASK
    elif args.task_set == 'overfit_1_task':
        train_set = OVERFIT_1_TASK
        test_set = OVERFIT_1_TASK
    elif args.task_set == 'overfit_2_task':
        train_set = OVERFIT_2_TASK
        test_set = OVERFIT_2_TASK
    elif args.task_set == 'overfit_4_task':
        train_set = OVERFIT_4_TASK
        test_set = OVERFIT_4_TASK
    elif args.task_set == 'exp_10_set':
        train_set = EXP_10_SET
        test_set = EXP_10_SET
    elif args.task_set == 'exp_10_no_slider_set':
        train_set = EXP_10_NO_SLIDER_SET
        test_set = EXP_10_NO_SLIDER_SET
    elif args.task_set == 'chengs_128_set':
        # Only split Cheng's dataset for now.
        train_set = CHENGS_128_SET[0:args.train_data_size]
        test_set = CHENGS_128_SET[args.train_data_size:args.train_data_size+args.val_data_size]
    else:
        raise ValueError(f"Invalid task set: {args.task_set}")

    def create_subtask_data(dataset, split):
        data_list = []

        for idx, env_name in enumerate(dataset):
            data = {
                "data_source": "subtask",
                "prompt": [{
                    "role": "user",
                    "content": "Complete the goal",
                }],
                "ability": "agent",
                "extra_info": {
                    'split': split,
                    'index': idx,
                    'env_name': env_name,
                }
            }
            data_list.append(data)
        return data_list

    # Create train and test datasets
    train_data = create_subtask_data(train_set, 'train')
    test_data = create_subtask_data(test_set, 'test')

    # Convert to datasets
    train_dataset = datasets.Dataset.from_pandas(pd.DataFrame(train_data))
    test_dataset = datasets.Dataset.from_pandas(pd.DataFrame(test_data))

    local_dir = args.local_dir
    hdfs_dir = args.hdfs_dir

    # Ensure local directory exists
    os.makedirs(local_dir, exist_ok=True)

    train_dataset.to_parquet(os.path.join(local_dir, 'train.parquet'))
    test_dataset.to_parquet(os.path.join(local_dir, 'test.parquet'))

    if hdfs_dir is not None:
        makedirs(hdfs_dir)
        copy(src=local_dir, dst=hdfs_dir)

    print(f"Created subtask dataset with {len(train_dataset)} train samples and {len(test_dataset)} test samples")
    print(f"Saved to {local_dir}")
