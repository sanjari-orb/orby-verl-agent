#!/usr/bin/env python3
"""
Create balanced sampled datasets that output task ID lists compatible with prepare_subtask.py
"""

import pandas as pd
import re
import random
from collections import defaultdict
from typing import List
import argparse
from difflib import SequenceMatcher

# System menu training set from prepare_subtask.py (task IDs to exclude)
SYSTEM_MENU_TRAINING_SET = {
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
    1282, 1283, 1284, 1285, 1286, 1287, 1288, 1289, 1290, 1329, 1393, 1419
}

# Bad tasks we identified during manual inspection; could be system menu, or bad evaluation etc.
BAD_TASKS = {
    889, 718, 268, 832, 1116, 948
}


def extract_action_type(goal: str) -> str:
    """Extract the main action type from goal text."""
    goal_lower = goal.lower()
    if re.search(r'select|choose|dropdown', goal_lower):
        return 'select'
    elif re.search(r'fill|enter', goal_lower):
        return 'fill_in'  
    elif re.search(r'set|drag|move|adjust', goal_lower):
        return 'set'
    elif re.search(r'check|checkbox', goal_lower):
        return 'check'
    elif re.search(r'click', goal_lower):
        return 'click'
    else:
        return 'other'


def calculate_similarity(s1: str, s2: str) -> float:
    """Calculate similarity ratio between two strings using difflib."""
    return SequenceMatcher(None, s1.lower(), s2.lower()).ratio()


def select_diverse_tasks_by_similarity(tasks: List, target_count: int) -> List:
    """Select diverse tasks using text similarity to maximize diversity."""
    if len(tasks) <= target_count:
        return tasks
    
    task_list = list(tasks)
    selected = []
    remaining = list(task_list)  # Copy the list
    
    # Start with a random task
    first_task = random.choice(remaining)
    selected.append(first_task)
    remaining.remove(first_task)
    
    # Greedily select tasks that are maximally different from already selected ones
    while len(selected) < target_count and remaining:
        best_task = None
        best_min_similarity = 1.0  # Start with maximum similarity
        
        for candidate in remaining:
            # Calculate maximum similarity to any already selected task
            max_similarity_to_selected = max(
                calculate_similarity(candidate['goal'], sel['goal']) 
                for sel in selected
            )
            
            # Choose the candidate with the smallest maximum similarity (most diverse)
            if max_similarity_to_selected < best_min_similarity:
                best_min_similarity = max_similarity_to_selected
                best_task = candidate
        
        # We should always find a best_task since remaining is not empty
        if best_task:
            selected.append(best_task)
            remaining.remove(best_task)
        else:
            # This should never happen, but if it does, just take the first remaining task
            selected.append(remaining.pop(0))
    
    return selected


def create_balanced_sample(df: pd.DataFrame, target_size: int, random_seed: int = 42) -> List[int]:
    """Create balanced sample and return task IDs."""
    random.seed(random_seed)
    
    # Add derived columns
    df['action_type'] = df['goal'].apply(extract_action_type)
    
    # Get unique websites and action types
    websites = df['start url'].unique()
    action_types = df['action_type'].unique()
    
    num_websites = len(websites)
    num_actions = len(action_types)
    
    print(f"Creating balanced sample of {target_size} tasks:")
    print(f"  - {num_websites} websites")
    print(f"  - {num_actions} action types ({', '.join(action_types)})")
    print()
    
    # Calculate even distribution across websites
    tasks_per_website = target_size // num_websites
    extra_for_websites = target_size % num_websites
    
    selected_task_ids = []
    
    # Sample by website with even distribution
    for i, website in enumerate(websites):
        website_target = tasks_per_website + (1 if i < extra_for_websites else 0)
        website_df = df[df['start url'] == website]
        
        # Convert to list of dicts for easier processing
        website_tasks = website_df.to_dict('records')
        
        # Use similarity-based selection to get diverse tasks
        website_selected = select_diverse_tasks_by_similarity(
            website_tasks, 
            website_target
        )
        
        # Collect task IDs
        website_task_ids = [task['task id'] for task in website_selected]
        selected_task_ids.extend(website_task_ids)
        
        # Print website summary
        website_actions_selected = defaultdict(int)
        for task in website_selected:
            website_actions_selected[task['action_type']] += 1
        
        website_name = website.split('/')[-1]
        actions_summary = ', '.join([f"{k}:{v}" for k, v in sorted(website_actions_selected.items())])
        print(f"  {website_name:<35} {len(website_selected):>3} tasks ({actions_summary})")
    
    return selected_task_ids


def print_report(df: pd.DataFrame, selected_task_ids: List[int]):
    """Print detailed sampling report."""
    selected_df = df[df['task id'].isin(selected_task_ids)].copy()
    # action_type column already exists from create_balanced_sample()
    
    print(f"\n{'='*60}")
    print(f"SAMPLING REPORT")
    print(f"{'='*60}")
    
    print(f"\nOriginal dataset: {len(df)} tasks")
    print(f"Selected dataset: {len(selected_task_ids)} tasks")
    print(f"Reduction ratio: {len(selected_task_ids)/len(df):.1%}")
    
    # Action type distribution  
    original_actions = df['action_type'].value_counts()
    selected_actions = selected_df['action_type'].value_counts()
    
    print(f"\nAction Type Distribution:")
    print(f"{'Type':<12} {'Original':<10} {'Selected':<10} {'Ratio':<8}")
    print("-" * 40)
    for action in sorted(original_actions.index):
        orig_count = original_actions.get(action, 0)
        sel_count = selected_actions.get(action, 0)
        ratio = f"{sel_count/orig_count:.1%}" if orig_count > 0 else "0%"
        print(f"{action:<12} {orig_count:<10} {sel_count:<10} {ratio:<8}")
    
    # Website distribution  
    original_websites = df['start url'].value_counts()
    selected_websites = selected_df['start url'].value_counts()
    
    print(f"\nWebsite Distribution:")
    print(f"{'Website':<35} {'Original':<10} {'Selected':<10} {'Ratio':<8}")
    print("-" * 63)
    for website in sorted(original_websites.index):
        website_name = website.split('/')[-1]
        orig_count = original_websites.get(website, 0)
        sel_count = selected_websites.get(website, 0)
        ratio = f"{sel_count/orig_count:.1%}" if orig_count > 0 else "0%"
        print(f"{website_name:<35} {orig_count:<10} {sel_count:<10} {ratio:<8}")
    
    print(f"\n{'='*60}")


def main():
    parser = argparse.ArgumentParser(description='Create balanced sampled datasets')
    parser.add_argument('--tsv_path', default='train_set.tsv', help='Path to train_set.tsv')
    parser.add_argument('--target_size', type=int, required=True, help='Target dataset size')
    parser.add_argument('--set_name', help='Set name (auto-generated if not provided)')
    parser.add_argument('--exclude_system_menu', action='store_true', default=True, help='Exclude system menu tasks (default: True)')
    parser.add_argument('--random_seed', type=int, default=42, help='Random seed')
    
    args = parser.parse_args()
    
    # Auto-generate set name
    if not args.set_name:
        args.set_name = f'TRAIN_SAMPLED_{args.target_size}_SET'
    
    # Load data
    df = pd.read_csv(args.tsv_path, sep='\t')
    print(f"Loaded {len(df)} total tasks from {args.tsv_path}")
    
    # Clean up URLs by stripping whitespace
    df['start url'] = df['start url'].str.strip()
    
    # Exclude system menu tasks by default
    if args.exclude_system_menu:
        all_excluded = SYSTEM_MENU_TRAINING_SET.union(BAD_TASKS)
        df = df[~df['task id'].isin(all_excluded)]
        print(f"Excluded {len(SYSTEM_MENU_TRAINING_SET)} system menu tasks and {len(BAD_TASKS)} bad tasks")
    
    print(f"Available for sampling: {len(df)} tasks")
    
    # Create sample
    selected_task_ids = create_balanced_sample(df, args.target_size, args.random_seed)
    
    # Print report
    print_report(df, selected_task_ids)
    
    # Save sampled data to TSV file
    sampled_df = df[df['task id'].isin(selected_task_ids)].copy()
    sampled_df = sampled_df.sort_values('task id').reset_index(drop=True)
    
    # Remove derived columns that weren't in original file
    columns_to_drop = ['action_type']
    sampled_df = sampled_df.drop(columns=[col for col in columns_to_drop if col in sampled_df.columns])
    
    # Generate output filename
    tsv_output_file = f"train_sampled_{args.target_size}_set.tsv"
    
    # Save TSV with exact same format as input
    sampled_df.to_csv(tsv_output_file, sep='\t', index=False)
    print(f"\nSaved {len(sampled_df)} sampled tasks to: {tsv_output_file}")
    
    # Output in prepare_subtask.py format
    print(f"\n# Copy this to prepare_subtask.py:")
    print(f"{args.set_name} = [f'browsergym/subtaskbench.online_train.{{i}}' for i in [")
    
    # Print IDs in rows of 10 for readability
    for i in range(0, len(selected_task_ids), 10):
        row_ids = selected_task_ids[i:i+10]
        row_str = ', '.join(map(str, row_ids))
        if i + 10 < len(selected_task_ids):
            row_str += ','
        print(f"    {row_str}")
    
    print(f"]]")
    
    print(f"\nTotal: {len(selected_task_ids)} task IDs")


if __name__ == '__main__':
    main()