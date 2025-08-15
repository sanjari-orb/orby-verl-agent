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

exp_10_set = [
    'browsergym/subtaskbench.online.0',
    'browsergym/subtaskbench.online.1',
    'browsergym/subtaskbench.online.2',
    'browsergym/subtaskbench.online.3',
    'browsergym/subtaskbench.online.4',
    'browsergym/subtaskbench.online.5',
    'browsergym/subtaskbench.online.6',
    'browsergym/subtaskbench.online.7',
    'browsergym/subtaskbench.online.8',
    'browsergym/subtaskbench.online.9',
    'browsergym/subtaskbench.online.10',
    'browsergym/subtaskbench.online.11',
    'browsergym/subtaskbench.online.12',
    'browsergym/subtaskbench.online.13',
    'browsergym/subtaskbench.online.14',
    'browsergym/subtaskbench.online.15',
    'browsergym/subtaskbench.online.16',
    'browsergym/subtaskbench.online.17',
    'browsergym/subtaskbench.online.18',
    'browsergym/subtaskbench.online.19',
    'browsergym/subtaskbench.online.20',
    'browsergym/subtaskbench.online.21',
    'browsergym/subtaskbench.online.22',
    'browsergym/subtaskbench.online.23',
    'browsergym/subtaskbench.online.24',
    'browsergym/subtaskbench.online.25',
    'browsergym/subtaskbench.online.26',
    'browsergym/subtaskbench.online.27',
    'browsergym/subtaskbench.online.28',
    'browsergym/subtaskbench.online.29',
    'browsergym/subtaskbench.online.30',
    'browsergym/subtaskbench.online.31',
]
#shuffle the exp_10_set
random.shuffle(exp_10_set)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--local_dir', default='~/data/verl-agent/subtask/')
    parser.add_argument('--hdfs_dir', default=None)
    parser.add_argument('--train_data_size', default=200, type=int)
    parser.add_argument('--val_data_size', default=39, type=int)

    args = parser.parse_args()

    def create_subtask_data(start_idx, size, split):
        data_list = []
        #ids = [i for i in range(239) if (i >= 90 and i <= 97) or (i >= 75 and i <= 82)]
        #print(ids)
        for idx, env_name in enumerate(exp_10_set[start_idx:start_idx+size]):
            #env_name = f"browsergym/subtaskbench.online.{idx}"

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
    train_data = create_subtask_data(0, args.train_data_size, 'train')
    test_data = create_subtask_data(args.train_data_size, args.val_data_size, 'test')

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
