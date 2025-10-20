# Copyright 2025 Nanyang Technological University (NTU), Singapore
# and the verl-agent (GiGPO) team.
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

import torch
import numpy as np
from verl import DataProto
from verl.utils.dataset.rl_dataset import collate_fn
from verl.utils.model import compute_position_id_with_mask
import verl.utils.torch_functional as verl_F
from transformers import PreTrainedTokenizer, AutoProcessor
import uuid
import random
import threading
from concurrent.futures import ThreadPoolExecutor
from verl.models.transformers.qwen2_vl import get_rope_index
from contextlib import contextmanager
from codetiming import Timer
from agent_system.multi_turn_rollout.utils import (
    process_image,
    to_list_of_dict,
    torch_to_numpy,
    filter_group_data,
)
from agent_system.environments import EnvironmentManagerBase
from typing import List, Dict, Any
from qwen_vl_utils import process_vision_info

# Import action parsing utilities for BrowserGym action conversion
import sys

from orby.digitalagent.utils.action_parsing_utils import (
    extract_content_by_tags,
    extract_action,
)
from orby.digitalagent.actions.browsergym_actions import (
    BrowserGymActions,
    click,
    complete,
    drag_and_release,
    hover,
    key_press,
    scroll,
    type,
    wait,
)

# Import trajectory recording utilities
from orby.trajectory_collector.utils import record_utils
from orby.digitalagent.utils import file_utils
from fm.trajectory_data_pb2 import TrajectoryData
from fm import action_data_pb2
import os
import ray
import warnings
import json


# Define response parsing tags (from sva_v3.py)
SVA_THINKING_TAG = "thinking"
SVA_ACTION_TAG = "action"
SVA_SHOULD_END_TAG = "should_end"
SVA_GOAL_ACHIEVED_TAG = "goal_achieved"
SVA_ANSWER_TAG = "answer"
SVA_REASONING_TAG = "reasoning"

from dataclasses import dataclass
from typing import Dict


@contextmanager
def _timer(name: str, timing_raw: Dict[str, float]):
    """Context manager for timing code execution.

    This utility function measures the execution time of code within its context
    and accumulates the timing information in the provided dictionary.

    Args:
        name (str): The name/identifier for this timing measurement.
        timing_raw (Dict[str, float]): Dictionary to store timing information.

    Yields:
        None: This is a context manager that yields control back to the code block.
    """
    with Timer(name=name, logger=None) as timer:
        yield
    if name not in timing_raw:
        timing_raw[name] = 0
    timing_raw[name] += timer.last


@dataclass
class RewardModelResponse:
    """The response from the reward model"""

    should_end: bool
    goal_achieved: bool
    answer: str
    reasoning: str


@dataclass
class ExecutorResponse:
    """The response from the executor model"""

    action: str
    thinking: str


class TrajectoryCollectorWithModel:
    def __init__(self, config, tokenizer: PreTrainedTokenizer, processor=None):
        """
        Initialize the TrajectoryProcessor class.

        Parameters:
            config: Configuration object containing data processing settings
            tokenizer (PreTrainedTokenizer): Tokenizer for text encoding and decoding
            processor: Image processor for multimodal inputs
        """
        self.config = config
        self.tokenizer = tokenizer
        self.processor = processor

    def preprocess_single_sample(
        self,
        item: int,
        gen_batch: DataProto,
        obs: Dict,
    ):
        """
        Process a single observation sample, organizing environment observations (text and/or images)
        into a format processable by the model.

        Parameters:
            item (int): Sample index in the batch
            gen_batch (DataProto): Batch data containing original prompts
            obs (Dict): Environment observation, may contain 'text', 'image', 'anchor' keys

        Returns:
            dict: Contains processed input data such as input_ids, attention_mask, etc.
        """

        data_source = gen_batch.non_tensor_batch["data_source"][item]

        messages = obs[item]
        raw_prompt = self.processor.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False
        )

        images, videos = process_vision_info(messages)
        multi_modal_data = {}

        if images:
            multi_modal_data["image"] = images

        if videos:
            multi_modal_data["video"] = [video.numpy() for video in videos]

        model_inputs = self.processor(
            text=[raw_prompt], images=images, videos=videos, return_tensors="pt"
        )

        input_ids = model_inputs.pop("input_ids")
        attention_mask = model_inputs.pop("attention_mask")

        raw_prompt_ids = self.tokenizer.encode(raw_prompt, add_special_tokens=False)

        if len(raw_prompt_ids) > self.config.data.max_prompt_length:
            if self.config.data.truncation == "left":
                raw_prompt_ids = raw_prompt_ids[-self.config.data.max_prompt_length :]
            elif self.condig.data.truncation == "right":
                raw_prompt_ids = raw_prompt_ids[: self.config.data.max_prompt_length]
            elif self.config.data.truncation == "middle":
                left_half = self.config.data.max_prompt_length // 2
                right_half = self.config.data.max_prompt_length - left_half
                raw_prompt_ids = (
                    raw_prompt_ids[:left_half] + raw_prompt_ids[-right_half:]
                )
            elif self.config.data.truncation == "error":
                raise RuntimeError(
                    f"Prompt length {len(raw_prompt_ids)} is longer than {self.config.data.max_prompt_length}."
                )

        input_ids, attention_mask = verl_F.postprocess_data(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_length=self.config.data.max_prompt_length,
            pad_token_id=self.tokenizer.pad_token_id,
            left_pad=True,
            truncation=self.config.data.truncation,
        )

        position_ids = get_rope_index(
            self.processor,
            input_ids=input_ids[0],
            image_grid_thw=model_inputs.get("image_grid_thw"),
            video_grid_thw=model_inputs.get("video_grid_thw"),
            second_per_grid_ts=model_inputs.get("second_per_grid_ts"),
            attention_mask=attention_mask[0],
        )  # (1, 3, seq_len)

        row_dict = {
            "input_ids": input_ids[0],
            "attention_mask": attention_mask[0],
            "position_ids": position_ids,
            "index": item,
            "data_source": data_source,
            "raw_prompt_ids": raw_prompt_ids,
        }

        if "second_per_grid_ts" in model_inputs:
            model_inputs.pop("second_per_grid_ts")

        # There's a trap here, multi_modal_inputs has to be a dict, not BatchFeature
        row_dict["multi_modal_data"] = multi_modal_data
        row_dict["multi_modal_inputs"] = dict(model_inputs)

        # second_per_grid_ts isn't used for training, just for mrope
        row_dict["multi_modal_inputs"].pop("second_per_grid_ts", None)

        return row_dict

    def preprocess_batch(
        self,
        gen_batch: DataProto,
        obs: Dict,
        num_threads: int = 64,
    ) -> DataProto:
        """
        Process a batch of observation samples, converting environment observations into model-processable format.

        Parameters:
            gen_batch (DataProto): Batch data containing original prompts
            obs (Dict): Environment observation dictionary
                - 'text' (None or List[str]): Text observation data
                - 'image' (np.ndarray or torch.Tensor): Image observation data
                - 'anchor' (None or Any): Anchor observation without any histories or additional info. (for GiGPO only).
            num_threads (int): Number of threads for parallel processing (default: 32)

        Returns:
            DataProto: Contains processed batch data with preserved metadata
        """
        batch_size = len(gen_batch.batch["input_ids"])
        processed_samples = [None] * batch_size

        # Process each sample in parallel using ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=num_threads) as executor:
            # Submit all tasks to the thread pool
            futures = {}
            for item in range(batch_size):
                future = executor.submit(
                    self.preprocess_single_sample,
                    item=item,
                    gen_batch=gen_batch,
                    obs=obs,
                )
                futures[future] = item

            # Collect results as they complete
            for future in futures:
                item = futures[future]
                processed_samples[item] = future.result()

        # Aggregate batch data
        batch = collate_fn(processed_samples)

        # Create DataProto with preserved metadata
        new_batch = DataProto.from_single_dict(
            data=batch, meta_info=gen_batch.meta_info
        )

        return new_batch

    def gather_rollout_data(
        self,
        total_batch_list: List[List[Dict]],
        episode_rewards: np.ndarray,
        episode_lengths: np.ndarray,
        success: Dict[str, np.ndarray],
        traj_uid: np.ndarray,
    ) -> DataProto:
        """
        Collect and organize trajectory data, handling batch size adjustments to meet parallel training requirements.

        Parameters:
            total_batch_list (List[List[Dict]): List of trajectory data for each environment
            episode_rewards (np.ndarray): Total rewards for each environment
            episode_lengths (np.ndarray): Total steps for each environment
            success (Dict[str, np.ndarray]): Success samples for each environment
            traj_uid (np.ndarray): Trajectory unique identifiers

        Returns:
            DataProto: Collected and organized trajectory data
        """
        batch_size = len(total_batch_list)

        episode_rewards_mean = np.mean(episode_rewards)
        episode_rewards_min = np.min(episode_rewards)
        episode_rewards_max = np.max(episode_rewards)

        episode_lengths_mean = np.mean(episode_lengths)
        episode_lengths_min = np.min(episode_lengths)
        episode_lengths_max = np.max(episode_lengths)

        success_rate = {}
        for key, value in success.items():
            success_rate[key] = np.mean(value)

        effective_batch = []
        for bs in range(batch_size):
            # sum the rewards for each data in total_batch_list[bs]
            for data in total_batch_list[bs]:
                assert (
                    traj_uid[bs] == data["traj_uid"]
                ), "data is not from the same trajectory"
                if data["active_masks"]:
                    # episode_rewards
                    data["episode_rewards"] = episode_rewards[bs]
                    data["episode_rewards_mean"] = episode_rewards_mean
                    data["episode_rewards_min"] = episode_rewards_min
                    data["episode_rewards_max"] = episode_rewards_max
                    # episode_lengths
                    data["episode_lengths"] = episode_lengths[bs]
                    data["episode_lengths_mean"] = episode_lengths_mean
                    data["episode_lengths_min"] = episode_lengths_min
                    data["episode_lengths_max"] = episode_lengths_max
                    # success_rate
                    for key, value in success_rate.items():
                        data[key] = value

                    effective_batch.append(data)

        # Convert trajectory data to DataProto format
        gen_batch_output = DataProto.from_single_dict(data=collate_fn(effective_batch))
        return gen_batch_output

    def _process_sva_v3_step(self, envs, obs, gen_batch, actor_rollout_wg, timing_raw):
        """
        Original 4-step processing with reward model and executor model.
        
        Returns:
            tuple: (rm_responses, rm_batch_output, executor_responses, executor_batch_output, rm_batch, executor_batch, rm_prompts, executor_prompts)
        """
        # Step 1: Generate reward model responses for all environments
        with _timer("step1_reward_model_call", timing_raw):
            rm_prompts = envs.envs.build_reward_model_prompts(obs)
            rm_batch = self.preprocess_batch(gen_batch=gen_batch, obs=rm_prompts)
            rm_batch_input = self._prepare_batch_for_generation(rm_batch, gen_batch)
            rm_batch_output = actor_rollout_wg.generate_sequences(rm_batch_input)
            rm_responses = self.tokenizer.batch_decode(
                rm_batch_output.batch["responses"], skip_special_tokens=True
            )

        # Step 2: Generate executor responses for all environments
        with _timer("step2_executor_call", timing_raw):
            executor_prompts = envs.envs.build_executor_prompts(obs)
            executor_batch = self.preprocess_batch(
                gen_batch=gen_batch, obs=executor_prompts
            )
            executor_batch_input = self._prepare_batch_for_generation(
                executor_batch, gen_batch
            )
            executor_batch_output = actor_rollout_wg.generate_sequences(
                executor_batch_input
            )
            executor_responses = self.tokenizer.batch_decode(
                executor_batch_output.batch["responses"], skip_special_tokens=True
            )
            
        return rm_responses, rm_batch_output, executor_responses, executor_batch_output, rm_batch, executor_batch, rm_prompts, executor_prompts

    def _process_sva_v4_step(self, envs, obs, gen_batch, actor_rollout_wg, timing_raw):
        """
        New sva_v4 design: only executor model, no reward model.
        
        Returns:
            tuple: (rm_responses, rm_batch_output, executor_responses, executor_batch_output, rm_batch, executor_batch, rm_prompts, executor_prompts)
                   rm_responses, rm_batch_output, rm_batch, and rm_prompts will be None for sva_v4
        """
        # Step 1: Generate executor responses for all environments (no reward model)
        with _timer("step1_executor_call_build_prompts", timing_raw):
            executor_prompts = envs.envs.build_executor_prompts(obs)
        with _timer("step1_executor_call_preprocess_batch", timing_raw):
            executor_batch = self.preprocess_batch(
                gen_batch=gen_batch, obs=executor_prompts
            )
        with _timer("step1_executor_call_prepare_batch", timing_raw):
            executor_batch_input = self._prepare_batch_for_generation(
                executor_batch, gen_batch
            )

        with _timer("step1_executor_call_generate", timing_raw):
            executor_batch_output = actor_rollout_wg.generate_sequences(
                executor_batch_input
            )
            executor_responses = self.tokenizer.batch_decode(
                executor_batch_output.batch["responses"], skip_special_tokens=True
            )

        # No reward model in sva_v4, return None for rm_responses, rm_batch_output, rm_batch, and rm_prompts
        return None, None, executor_responses, executor_batch_output, None, executor_batch, None, executor_prompts

    def vanilla_multi_turn_loop(
        self,
        gen_batch: DataProto,
        actor_rollout_wg,
        envs: EnvironmentManagerBase,
        debug_dir: str | None = None,
        timing_raw: Dict[str, float] | None = None,
    ) -> DataProto:
        """
        Collects trajectories through parallel agent-environment agent_loop using the model.

        Parameters:
            gen_batch (DataProto): Initial batch with prompts to start the agent_loop
            actor_rollout_wg: Worker group containing the actor model for policy decisions
            envs (EnvironmentManagerBase): Environment manager containing parallel environment instances
            debug_dir (str | None): Debug output directory for trajectory data
            timing_raw (Dict[str, float] | None): Dictionary to store timing information

        Returns:
            total_batch_list (List[Dict]): List of trajectory data for each environment
            episode_rewards (np.ndarray): Total rewards for each environment
            episode_lengths (np.ndarray): Total steps for each environment
            success (Dict[str, np.ndarray]): Success samples for each environment
            traj_uid (np.ndarray): Trajectory unique identifiers
        """
        # Initialize timing dictionary if not provided
        if timing_raw is None:
            timing_raw = {}
        # Initial observations from the environment
        obs, infos = envs.reset()
        goals = [o.get("goal", None) for o in obs]

        # Initialize trajectory collection
        lenght_obs = len(obs)

        # We do repeat in ray_trainer.py
        # if len(gen_batch.batch) != lenght_obs and self.config.env.rollout.n > 0:
        #     gen_batch = gen_batch.repeat(
        #         repeat_times=self.config.env.rollout.n, interleave=True
        #     )
        assert (
            len(gen_batch.batch) == lenght_obs
        ), f"gen_batch size {len(gen_batch.batch)} does not match obs size {lenght_obs}"

        batch_size = len(gen_batch.batch["input_ids"])

        # TODO: check correctness for GRPO.
        # uid_batch is created in ray_trainer.py as there might be sub-batch split
        # due to # env > # gpu.
        '''
        if self.config.env.rollout.n > 0:  # env grouping
            uid_batch = []
            for i in range(batch_size):
                if i % self.config.env.rollout.n == 0:
                    uid = str(uuid.uuid4())
                uid_batch.append(uid)
            uid_batch = np.array(uid_batch, dtype=object)
        else:  # no env grouping, set all to the same uid
            uid = str(uuid.uuid4())
            uid_batch = np.array(
                [uid for _ in range(len(gen_batch.batch))], dtype=object
            )
        '''
        uid_batch = gen_batch.non_tensor_batch["uid"]
        is_done = np.zeros(batch_size, dtype=bool)
        traj_uid = np.array(
            [str(uuid.uuid4()) for _ in range(batch_size)], dtype=object
        )
        total_batch_list = [[] for _ in range(batch_size)]
        total_infos = [[] for _ in range(batch_size)]
        episode_lengths = np.zeros(batch_size, dtype=np.int32)
        episode_rewards = np.zeros(batch_size, dtype=np.float32)

        # Initialize trajectory data for each environment if debug_dir is provided
        trajectory_data_list = []
        before_states = []
        if debug_dir:
            for i in range(batch_size):
                trajectory_data = TrajectoryData()
                trajectory_data.base_url = ""
                trajectory_data.goal = goals[i] if i < len(goals) and goals[i] else ""
                trajectory_data_list.append(trajectory_data)

                # Create initial state for each environment
                before_state = (
                    record_utils.record_web_state_from_browser_gym_observation(obs[i])
                )
                before_states.append(before_state)
        # Trajectory collection loop
        for _step in range(self.config.env.max_steps):
            active_masks = np.logical_not(is_done)

            # Check version from envs to determine which processing method to use
            version = getattr(envs.envs, 'agent_version', 'sva_v3')
            
            if version == 'sva_v4':
                # New sva_v4 design: only executor model, no reward model
                rm_responses, rm_batch_output, executor_responses, executor_batch_output, rm_batch, executor_batch, rm_prompts, executor_prompts = self._process_sva_v4_step(
                    envs, obs, gen_batch, actor_rollout_wg, timing_raw
                )
            else:
                # Original sva_v3 design: both reward model and executor model
                rm_responses, rm_batch_output, executor_responses, executor_batch_output, rm_batch, executor_batch, rm_prompts, executor_prompts = self._process_sva_v3_step(
                    envs, obs, gen_batch, actor_rollout_wg, timing_raw
                )

            # Step 3: Parse responses and prepare actions
            with _timer("step3_parse_actions", timing_raw):
                should_end_batch = []
                actions = []
                executor_thinking_list = []
                executor_action_list = []
                executor_indices = []

                if rm_responses is None:
                    # sva_v4: Only executor responses, no reward model
                    for i, executor_response in enumerate(executor_responses):
                        try:
                            # Parse executor response to extract thinking and action
                            parsed_executor_response = self._parse_model_response(
                                executor_response
                            )
                            # Convert parsed action to BrowserGym format
                            executor_action = (
                                self._convert_response_to_browsergym_action(
                                    parsed_executor_response.action
                                )
                            )
                            actions.append(executor_action)
                            should_end_batch.append(False)  # Never end early in sva_v4

                            # Store executor data for history update
                            executor_thinking_list.append(
                                parsed_executor_response.thinking
                            )
                            executor_action_list.append(
                                parsed_executor_response.action
                            )
                            executor_indices.append(i)
                        except:
                            print(f"Parse executor response error: {executor_response}")
                            actions.append(None)
                            should_end_batch.append(False)
                            executor_thinking_list.append(None)
                            executor_action_list.append(None)
                else:
                    # sva_v3: Original logic with reward model and executor
                    for i, rm_response in enumerate(rm_responses):
                        try:
                            # Parse reward model response
                            parsed_rm_response = self._parse_reward_model_response(
                                rm_response
                            )
                            should_end_batch.append(parsed_rm_response.should_end)

                            if parsed_rm_response.should_end:
                                # Use reward model response to create final action
                                try:
                                    final_action = (
                                        self._create_action_from_reward_model_response(
                                            parsed_rm_response
                                        )
                                    )
                                except:
                                    print(
                                        f"Parse RM final action error: {parsed_rm_response}"
                                    )
                                    final_action = None

                                actions.append(final_action)
                            else:
                                try:
                                    # Parse executor response to extract thinking and action
                                    parsed_executor_response = self._parse_model_response(
                                        executor_responses[i]
                                    )
                                    # Convert parsed action to BrowserGym format
                                    executor_action = (
                                        self._convert_response_to_browsergym_action(
                                            parsed_executor_response.action
                                        )
                                    )
                                except:
                                    print(
                                        f"Parse executor response error: {executor_responses[i]}"
                                    )
                                    parsed_executor_response = ExecutorResponse(
                                        thinking=None, action=None
                                    )
                                    executor_action = None

                                actions.append(executor_action)

                                # Store executor data for history update (only for executor responses)
                                executor_thinking_list.append(
                                    parsed_executor_response.thinking
                                )
                                executor_action_list.append(
                                    parsed_executor_response.action
                                )  # Use original action string, not converted
                                executor_indices.append(i)
                        except:
                            actions.append(None)
                            executor_thinking_list.append(None)
                            executor_action_list.append(None)
                            print(f"Parse reward model response error: {rm_response}")

                # Update prompt builders history only for executor responses
                # Create full-sized lists with empty strings for non-executor responses
                full_thinking_list = [None] * len(actions)
                full_action_list = [None] * len(actions)

                # Fill in executor responses at their correct positions
                for idx, (thinking, action) in zip(
                    executor_indices, zip(executor_thinking_list, executor_action_list)
                ):
                    full_thinking_list[idx] = thinking
                    full_action_list[idx] = action

                # Only call update if we have any executor responses
                envs.envs.update_prompt_builders_history(
                    full_thinking_list, full_action_list
                )

            # Step 4: Environment step execution
            with _timer("step4_env_step", timing_raw):
                next_obs, rewards, dones, infos = envs.step(actions)

            if len(rewards.shape) == 2:
                rewards = rewards.squeeze(1)
            if len(dones.shape) == 2:
                # dones is numpy, delete a dimension
                dones = dones.squeeze(1)

            # Determine action validity (will be set per batch below)
            action_validity = np.array([a is not None for a in actions])

            # Create reward tensor, only assign rewards for active environments
            episode_rewards += torch_to_numpy(rewards) * torch_to_numpy(active_masks)

            # If the episode is active and gets invalid action, reward -10.0.
            # episode_rewards += (
            #     -10.0
            #     * torch_to_numpy(np.logical_not(action_validity))
            #     * torch_to_numpy(active_masks)
            # )

            assert (
                len(rewards) == batch_size
            ), f"env should return rewards for all environments, got {len(rewards)} rewards for {batch_size} environments"

            # Step 5: Add batch(es) to trajectory
            with _timer("step5_add_to_trajectory", timing_raw):
                if rm_batch_output is not None:
                    # sva_v3: Add reward model batch for trajectory
                    rm_batch.non_tensor_batch["uid"] = uid_batch
                    rm_batch.non_tensor_batch["traj_uid"] = traj_uid
                    rm_batch.non_tensor_batch["active_masks"] = torch_to_numpy(
                        active_masks, is_object=True
                    )
                    rm_batch.non_tensor_batch["is_action_valid"] = action_validity
                    rm_batch.non_tensor_batch["step_type"] = ["reward_model"] * batch_size
                    rm_batch.non_tensor_batch["step_index"] = [_step] * batch_size
                    rm_batch = rm_batch.union(rm_batch_output)

                # Prepare executor batch for trajectory
                executor_batch.non_tensor_batch["uid"] = uid_batch
                executor_batch.non_tensor_batch["traj_uid"] = traj_uid
                executor_batch.non_tensor_batch["active_masks"] = torch_to_numpy(
                    active_masks, is_object=True
                )
                executor_batch.non_tensor_batch["is_action_valid"] = (
                    action_validity  # Use actual action validity
                )
                executor_batch.non_tensor_batch["step_type"] = ["executor"] * batch_size
                executor_batch.non_tensor_batch["step_index"] = [_step] * batch_size
                executor_batch = executor_batch.union(executor_batch_output)

                # Convert to list format
                executor_batch_list: list[dict] = to_list_of_dict(executor_batch)
                
                if rm_batch_output is not None:
                    # sva_v3: Both reward model and executor batches
                    rm_batch_list: list[dict] = to_list_of_dict(rm_batch)
                    
                    # Add batches to trajectory and update episode lengths
                    for i in range(batch_size):
                        # Only add to trajectory and update lengths if environment is still active
                        if active_masks[i]:
                            # Always add reward model step
                            total_batch_list[i].append(rm_batch_list[i])
                            episode_lengths[i] += 1
                            total_infos[i].append(infos[i])

                            if not should_end_batch[i]:
                                # Only add executor step if reward model didn't say should_end
                                total_batch_list[i].append(executor_batch_list[i])
                                episode_lengths[i] += 1
                                total_infos[i].append(infos[i])
                else:
                    # sva_v4: Only executor batch
                    for i in range(batch_size):
                        # Only add to trajectory and update lengths if environment is still active
                        if active_masks[i]:
                            # Only add executor step
                            total_batch_list[i].append(executor_batch_list[i])
                            episode_lengths[i] += 1
                            total_infos[i].append(infos[i])

            # Record trajectory data for each environment if debug_dir is provided
            if debug_dir:
                for i in range(batch_size):
                    if active_masks[i]:  # Only record if environment is still active
                        # Create after state for this environment
                        after_state = record_utils.record_web_state_from_browser_gym_observation(
                            observation=next_obs[i],
                            reward=rewards[i],
                            terminated=(
                                dones[i] if hasattr(dones, "__getitem__") else dones
                            ),
                            truncated=False,  # Assuming truncated is handled differently
                        )

                        # Build agent state from LLM interactions based on version
                        if version == 'sva_v4':
                            # sva_v4: Only executor data, no reward model
                            agent_state = self._build_agent_state_from_llm_interactions(
                                rm_response="",  # No reward model in sva_v4
                                executor_response=(
                                    executor_responses[i]
                                    if i < len(executor_responses)
                                    else ""
                                ),
                                rm_prompts=[],  # No reward model prompts in sva_v4
                                executor_prompts=(
                                    executor_prompts[i] if i < len(executor_prompts) else []
                                ),
                                should_end=is_done[i],  # Use previous step is_done, as current step can be done.
                            )
                        else:
                            # sva_v3: Both reward model and executor data
                            agent_state = self._build_agent_state_from_llm_interactions(
                                rm_response=(
                                    rm_responses[i] if rm_responses and i < len(rm_responses) else ""
                                ),
                                executor_response=(
                                    executor_responses[i]
                                    if i < len(executor_responses)
                                    else ""
                                ),
                                rm_prompts=rm_prompts[i] if rm_prompts and i < len(rm_prompts) else [],
                                executor_prompts=(
                                    executor_prompts[i] if i < len(executor_prompts) else []
                                ),
                                should_end=(
                                    should_end_batch[i]
                                    if i < len(should_end_batch)
                                    else False
                                ),
                            )

                        # Record action data
                        action_data = record_utils.record_action_data_from_browser_gym_interaction(
                            domain="",
                            action_string=(
                                str(actions[i]) if actions[i] is not None else ""
                            ),
                            after_state=after_state,
                            before_state=before_states[i],
                            agent_state=agent_state,
                        )

                        # Add to trajectory
                        trajectory_data_list[i].actions.extend([action_data])

                        # Update before state for next step
                        before_states[i] = after_state

            # Update done states - mark environments as done if reward model said should_end
            reward_model_dones = np.array(should_end_batch, dtype=bool)
            is_done = np.logical_or(is_done, dones)
            is_done = np.logical_or(is_done, reward_model_dones)
            # is_done = np.logical_or(is_done, np.logical_not(action_validity))

            # Update observations for next step
            obs = next_obs

            print("On-policy rollouts step", _step)
            print("Step rewards", rewards)
            print("Trajectory rewards", episode_rewards)
            print("Episode length", episode_lengths)
            print("Env done", dones)
            #print("RM done", reward_model_dones)
            print("Action invalid", np.logical_not(action_validity))
            print("Final done", is_done)

            # Break if all environments are done
            if is_done.all():
                break

        # Rewrite all 0 rewards to -0.2.
        # episode_rewards[episode_rewards == 0.0] = -1.0
        # print('Final trajectory rewards', episode_rewards)

        # Remove bad trajectories.
        is_bad_nodes = [ray.get(w.is_bad_worker.remote()) for w in envs.envs._workers]
        bad_node_index = [bi for bi, bv in enumerate(is_bad_nodes) if bv]
        print('Remove timeout trajectories:', is_bad_nodes)
        goals = [bv for bi, bv in enumerate(goals) if bi not in bad_node_index]
        total_infos = [bv for bi, bv in enumerate(total_infos) if bi not in bad_node_index]
        total_batch_list = [bv for bi, bv in enumerate(total_batch_list) if bi not in bad_node_index]
        trajectory_data_list = [bv for bi, bv in enumerate(trajectory_data_list) if bi not in bad_node_index]
        episode_rewards = [bv for bi, bv in enumerate(episode_rewards) if bi not in bad_node_index]
        episode_rewards = np.array(episode_rewards, dtype=np.float32)
        episode_lengths = [bv for bi, bv in enumerate(episode_lengths) if bi not in bad_node_index]
        episode_lengths = np.array(episode_lengths, dtype=np.int32)
        traj_uid = [bv for bi, bv in enumerate(traj_uid) if bi not in bad_node_index]

        success: Dict[str, np.ndarray] = envs.success_evaluator(
            total_infos=total_infos,
            total_batch_list=total_batch_list,
            episode_rewards=episode_rewards,
            episode_lengths=episode_lengths,
        )

        # Save trajectory data for each environment if debug_dir is provided
        if debug_dir:
            self._save_trajectory_data(
                trajectory_data_list=trajectory_data_list,
                episode_rewards=episode_rewards,
                episode_lengths=episode_lengths,
                goals=goals,
                traj_uid=traj_uid,
                debug_dir=debug_dir,
                total_infos=total_infos,
            )

        return total_batch_list, episode_rewards, episode_lengths, success, traj_uid

    def dynamic_multi_turn_loop(
        self,
        gen_batch: DataProto,
        actor_rollout_wg,
        envs: EnvironmentManagerBase,
    ) -> DataProto:
        """
        Conduct dynamic rollouts until a target batch size is met.
        Keeps sampling until the desired number of effective trajectories is collected.
        Adopted from DAPO (https://arxiv.org/abs/2503.14476)

        Args:
            gen_batch (DataProto): Initial batch for rollout.
            actor_rollout_wg: Actor model workers for generating responses.
            envs (EnvironmentManagerBase): Environment manager instance.

        Returns:
            total_batch_list (List[Dict]): Complete set of rollout steps.
            total_episode_rewards (np.ndarray): Accumulated rewards.
            total_episode_lengths (np.ndarray): Lengths per episode.
            total_success (Dict[str, np.ndarray]): Success metrics.
            total_traj_uid (np.ndarray): Trajectory IDs.
        """
        total_batch_list = []
        total_episode_rewards = []
        total_episode_lengths = []
        total_success = []
        total_traj_uid = []
        try_count: int = 0
        max_try_count = self.config.algorithm.filter_groups.max_num_gen_batches

        while (
            len(total_batch_list)
            < self.config.data.train_batch_size * self.config.env.rollout.n
            and try_count < max_try_count
        ):

            if len(total_batch_list) > 0:
                print(
                    f"valid num={len(total_batch_list)} < target num={self.config.data.train_batch_size * self.config.env.rollout.n}. Keep generating... ({try_count}/{max_try_count})"
                )
            try_count += 1

            batch_list, episode_rewards, episode_lengths, success, traj_uid = (
                self.vanilla_multi_turn_loop(
                    gen_batch=gen_batch,
                    actor_rollout_wg=actor_rollout_wg,
                    envs=envs,
                    timing_raw=None,  # Dynamic loop doesn't track timing per iteration
                )
            )
            batch_list, episode_rewards, episode_lengths, success, traj_uid = (
                filter_group_data(
                    batch_list=batch_list,
                    episode_rewards=episode_rewards,
                    episode_lengths=episode_lengths,
                    success=success,
                    traj_uid=traj_uid,
                    config=self.config,
                    last_try=(try_count == max_try_count),
                )
            )

            total_batch_list += batch_list
            total_episode_rewards.append(episode_rewards)
            total_episode_lengths.append(episode_lengths)
            total_success.append(success)
            total_traj_uid.append(traj_uid)

        total_episode_rewards = np.concatenate(total_episode_rewards, axis=0)
        total_episode_lengths = np.concatenate(total_episode_lengths, axis=0)
        total_success = {
            key: np.concatenate([success[key] for success in total_success], axis=0)
            for key in total_success[0].keys()
        }
        total_traj_uid = np.concatenate(total_traj_uid, axis=0)

        return (
            total_batch_list,
            total_episode_rewards,
            total_episode_lengths,
            total_success,
            total_traj_uid,
        )

    def multi_turn_loop(
        self,
        gen_batch: DataProto,
        actor_rollout_wg,
        envs: EnvironmentManagerBase,
        is_train: bool = True,
        debug_dir: str | None = None,
        timing_raw: Dict[str, float] | None = None,
    ) -> DataProto:
        """
        Select and run the appropriate rollout loop (dynamic or vanilla) using the model.

        Args:
            gen_batch (DataProto): Initial prompt batch.
            actor_rollout_wg: Actor model workers for generating responses.
            envs (EnvironmentManagerBase): Environment manager for interaction.
            is_train (bool): Whether in training mode (affects dynamic sampling).
            debug_dir (str | None): Debug output directory for trajectory data.
            timing_raw (Dict[str, float] | None): Dictionary to store timing information.

        Returns:
            DataProto: Final collected trajectory data with metadata.
        """
        # Initial observations from the environment
        if self.config.algorithm.filter_groups.enable and is_train:
            # Dynamic Sampling (for DAPO and Dynamic GiGPO)
            (
                total_batch_list,
                total_episode_rewards,
                total_episode_lengths,
                total_success,
                total_traj_uid,
            ) = self.dynamic_multi_turn_loop(
                gen_batch=gen_batch,
                actor_rollout_wg=actor_rollout_wg,
                envs=envs,
            )
        else:
            # Vanilla Sampling
            (
                total_batch_list,
                total_episode_rewards,
                total_episode_lengths,
                total_success,
                total_traj_uid,
            ) = self.vanilla_multi_turn_loop(
                gen_batch=gen_batch,
                actor_rollout_wg=actor_rollout_wg,
                envs=envs,
                debug_dir=debug_dir,
                timing_raw=timing_raw,
            )
        assert len(total_batch_list) == len(total_episode_rewards)
        assert len(total_batch_list) == len(total_episode_lengths)
        assert len(total_batch_list) == len(total_traj_uid)

        # Create trajectory data
        # This contains flatten step-level examples from all trajectories.
        gen_batch_output: DataProto = self.gather_rollout_data(
            total_batch_list=total_batch_list,
            episode_rewards=total_episode_rewards,
            episode_lengths=total_episode_lengths,
            success=total_success,
            traj_uid=total_traj_uid,
        )

        return gen_batch_output

    def _extract_tag_content(self, text: str, tag: str) -> str:
        """Extract content from XML-style tags.

        Args:
            text: The text to search in
            tag: The tag name to extract content from

        Returns:
            str: The content inside the tags, or empty string if not found
        """
        import re

        pattern = f"<{tag}>(.*?)</{tag}>"
        match = re.search(pattern, text, re.IGNORECASE | re.DOTALL)
        if match:
            return match.group(1).strip()
        return ""

    def _parse_model_response(self, text_response: str) -> ExecutorResponse:
        """
        Parse executor model response to extract thinking and action.
        Adapted from sva_v3.py _parse_model_response method.

        Args:
            text_response (str): The response from the model

        Returns:
            ExecutorResponse: The parsed action and thinking
        """
        contents = extract_content_by_tags(
            text_response, [SVA_THINKING_TAG, SVA_ACTION_TAG]
        )
        thinking, action = contents[SVA_THINKING_TAG], contents[SVA_ACTION_TAG]

        if thinking is not None:
            thinking = thinking.strip().replace("\n", " ")
        else:
            thinking = ""
        if action is not None:
            action = action.strip()
        if not action:
            raise ValueError("No action found in the response.")

        return ExecutorResponse(action, thinking)

    def _parse_reward_model_response(
        self, reward_model_response: str
    ) -> RewardModelResponse:
        """
        Parse reward model response to extract should_end, goal_achieved, answer, and reasoning.
        Adapted from sva_v3.py _parse_reward_model_response method.

        Args:
            reward_model_response (str): The response from the reward model

        Returns:
            RewardModelResponse: The parsed response from the reward model
        """
        contents = extract_content_by_tags(
            reward_model_response,
            [
                SVA_SHOULD_END_TAG,
                SVA_GOAL_ACHIEVED_TAG,
                SVA_ANSWER_TAG,
                SVA_REASONING_TAG,
            ],
        )

        if contents[SVA_SHOULD_END_TAG] is not None:
            should_end = contents[SVA_SHOULD_END_TAG].strip().lower() == "true"
        else:
            should_end = False
        if contents[SVA_GOAL_ACHIEVED_TAG] is not None:
            goal_achieved = contents[SVA_GOAL_ACHIEVED_TAG].strip().lower() == "true"
        else:
            goal_achieved = False
        if contents[SVA_ANSWER_TAG] is not None:
            answer = contents[SVA_ANSWER_TAG].strip()
        else:
            answer = ""
        if contents[SVA_REASONING_TAG] is not None:
            reasoning = contents[SVA_REASONING_TAG].strip().replace("\n", " ")
        else:
            reasoning = ""

        return RewardModelResponse(should_end, goal_achieved, answer, reasoning)

    def _convert_response_to_browsergym_action(self, action: str) -> str:
        """
        Convert the response to a BrowserGym action.
        Adapted from sva_v3.py _convert_response_to_browsergym_action method.

        Args:
            action: The action string from the model response

        Returns:
            str: The converted BrowserGym action
        """
        if extract_action(action) not in BrowserGymActions.get_action_space():
            raise ValueError(f"Invalid action: {action}")
        return eval(action)

    def _create_action_from_reward_model_response(
        self, reward_model_response: RewardModelResponse
    ) -> str:
        """
        Create a return action from the parsed reward model response.
        Adapted from sva_v3.py _create_action_from_reward_model_response method.

        Args:
            reward_model_response (RewardModelResponse): The parsed response from the reward model

        Returns:
            str: The final action string (typically a complete action)
        """
        if reward_model_response.goal_achieved:
            return complete(answer=reward_model_response.answer)
        else:
            return complete(infeasible_reason=reward_model_response.reasoning)

    def _filter_batch_by_mask(self, batch: DataProto, mask: List[bool]) -> DataProto:
        """Filter a DataProto batch by a boolean mask.

        Args:
            batch: The DataProto batch to filter
            mask: Boolean mask indicating which items to keep

        Returns:
            DataProto: Filtered batch containing only items where mask is True
        """
        # Create filtered batch data
        filtered_batch = {}
        filtered_non_tensor_batch = {}

        # Filter tensor batch
        for key, value in batch.batch.items():
            if hasattr(value, "__len__") and len(value) == len(mask):
                filtered_batch[key] = [v for i, v in enumerate(value) if mask[i]]
            else:
                filtered_batch[key] = value

        # Filter non-tensor batch
        for key, value in batch.non_tensor_batch.items():
            if hasattr(value, "__len__") and len(value) == len(mask):
                filtered_non_tensor_batch[key] = [
                    v for i, v in enumerate(value) if mask[i]
                ]
            else:
                filtered_non_tensor_batch[key] = value

        # Create new DataProto
        return DataProto.from_single_dict(
            data={
                "batch": filtered_batch,
                "non_tensor_batch": filtered_non_tensor_batch,
            },
            meta_info=batch.meta_info,
        )

    def _prepare_batch_for_generation(
        self, batch: DataProto, gen_batch: DataProto
    ) -> DataProto:
        """Prepare batch for model generation by removing keys that are not needed.

        Args:
            batch: The processed batch from preprocess_batch
            gen_batch: The original generation batch for metadata

        Returns:
            DataProto: Batch ready for model generation with unnecessary keys removed
        """
        # Standard keys to remove from tensor batch
        batch_keys_to_pop = ["input_ids", "attention_mask", "position_ids"]

        # Standard keys to remove from non_tensor_batch
        # raw_prompt_ids is very important to be used by vllm rollout, do not remove.
        non_tensor_batch_keys_to_pop = ["raw_prompt_ids"]

        # Conditionally add keys that might exist
        if "multi_modal_data" in batch.non_tensor_batch:
            non_tensor_batch_keys_to_pop.append("multi_modal_data")
        if "raw_prompt" in batch.non_tensor_batch:
            non_tensor_batch_keys_to_pop.append("raw_prompt")
        if "tools_kwargs" in batch.non_tensor_batch:
            non_tensor_batch_keys_to_pop.append("tools_kwargs")

        # Pop the keys and prepare batch input
        batch_input = batch.pop(
            batch_keys=batch_keys_to_pop,
            non_tensor_batch_keys=non_tensor_batch_keys_to_pop,
        )

        # Set metadata
        batch_input.meta_info = gen_batch.meta_info

        return batch_input

    def _save_single_pb_file(self, trajectory_data: TrajectoryData, file_path: str):
        """Save a single protobuf file.

        Args:
            trajectory_data: TrajectoryData proto to save
            file_path: Path to save the pb file
        """
        with file_utils.open(file_path, "wb") as f:
            f.write(trajectory_data.SerializeToString())

    def _save_single_json_file(self, data: dict, file_path: str):
        """Save a single JSON file.

        Args:
            data: Dictionary data to save as JSON
            file_path: Path to save the JSON file
        """
        with file_utils.open(file_path, "w") as f:
            json.dump(data, f, indent=2)

    def _save_trajectory_data(
        self,
        trajectory_data_list: List[TrajectoryData],
        episode_rewards: np.ndarray,
        episode_lengths: np.ndarray,
        goals: List[str],
        traj_uid: np.ndarray,
        debug_dir: str,
        total_infos: List[List[Dict]],
    ):
        """Save trajectory data proto files for each environment using multithreading.

        Args:
            trajectory_data_list: List of TrajectoryData protos for each environment
            episode_rewards: Final rewards for each environment
            episode_lengths: Episode lengths for each environment
            goals: Goals for each environment
            traj_uid: Trajectory UIDs for each environment
            debug_dir: Debug output directory
        """
        from orby.digitalagent.utils import file_utils

        # Prepare all data first
        tasks = []

        for i in range(len(trajectory_data_list)):
            # Create directory for each environment using trajectory UID
            env_debug_dir = os.path.join(debug_dir, f"env_{i}_{str(traj_uid[i])[:8]}")
            file_utils.makedirs(env_debug_dir, exist_ok=True)

            # Set success/failure status based on reward
            if episode_rewards[i] > 0:
                trajectory_data_list[i].success.CopyFrom(
                    TrajectoryData.ResultSuccess(
                        answer=f"Got reward {episode_rewards[i]}"
                    )
                )
            else:
                trajectory_data_list[i].failure.CopyFrom(
                    TrajectoryData.ResultFailure(
                        failure_message=TrajectoryData.ResultFailure.FailureMessage.FAILURE_MESSAGE_UNSPECIFIED
                    )
                )

            # Prepare pb file task
            pb_file_path = os.path.join(env_debug_dir, "trajectory.pb.xz")
            tasks.append(("pb", trajectory_data_list[i], pb_file_path))

            # Prepare JSON data
            # Get env_name from the first available info for this environment index
            env_name = total_infos[i][0]["env_name"]

            debugging_data_row = {
                "example": env_name,
                "goal": goals[i] if i < len(goals) and goals[i] else "",
                "reward": float(episode_rewards[i]),
                "success": bool(episode_rewards[i] > 0),
                "steps": int(episode_lengths[i]),
                "debug_output_dir": env_debug_dir,
                "traj_uid": str(traj_uid[i]),
            }

            # Prepare JSON file task
            json_file_path = os.path.join(env_debug_dir, "results.json")
            tasks.append(("json", debugging_data_row, json_file_path))

        # Execute all file write tasks in parallel
        with ThreadPoolExecutor(max_workers=32) as executor:
            futures = []
            for task_type, data, file_path in tasks:
                if task_type == "pb":
                    future = executor.submit(self._save_single_pb_file, data, file_path)
                else:  # json
                    future = executor.submit(
                        self._save_single_json_file, data, file_path
                    )
                futures.append(future)

            # Wait for all tasks to complete
            for future in futures:
                future.result()  # This will raise any exceptions that occurred

    def _build_agent_state_from_llm_interactions(
        self,
        rm_response: str,
        executor_response: str,
        rm_prompts: List,
        executor_prompts: List,
        should_end: bool,
    ) -> action_data_pb2.AgentState:
        """Build AgentState from LLM interactions during rollout.

        This method converts the reward model and executor prompts/responses into
        LLMInteraction objects and packages them into an AgentState, similar to
        how it's done in eval_loop.py.

        Args:
            rm_response: Response from reward model
            executor_response: Response from executor model
            rm_prompts: Messages/prompts sent to reward model
            executor_prompts: Messages/prompts sent to executor model
            should_end: Whether the episode should end by reward model
        Returns:
            action_data_pb2.AgentState: State containing LLM interactions
        """
        from orby.digitalagent.agent import utils as agent_utils
        from fm import llm_data_pb2

        llm_interactions = []

        # Create LLM interaction for reward model call
        if rm_prompts and rm_response:
            try:
                # Restore original image URL structure before building agent state
                restored_rm_prompts = self._restore_image_entries_in_messages(
                    rm_prompts
                )
                rm_llm_messages = agent_utils.convert_messages_to_llm_interactions(
                    restored_rm_prompts
                )
                rm_interaction = llm_data_pb2.LLMInteraction(
                    model_family="reward_model",  # Since we don't have access to actual model info
                    model_name="reward_model",
                    llm_messages=rm_llm_messages,
                    response=str(rm_response),
                )
                llm_interactions.append(rm_interaction)
            except Exception as e:
                import traceback

                print(f"Failed to create reward model LLM interaction: {e}")
                print(f"Reward model prompts type: {type(rm_prompts)}")
                print(f"Reward model prompts content: {rm_prompts}")
                print(f"Reward model response: {rm_response}")
                print(f"Full traceback: {traceback.format_exc()}")

        # Create LLM interaction for executor model call
        if executor_prompts and executor_response and not should_end:
            try:
                # Restore original image URL structure before building agent state
                restored_executor_prompts = self._restore_image_entries_in_messages(
                    executor_prompts
                )
                executor_llm_messages = (
                    agent_utils.convert_messages_to_llm_interactions(
                        restored_executor_prompts
                    )
                )
                executor_interaction = llm_data_pb2.LLMInteraction(
                    model_family="executor_model",  # Since we don't have access to actual model info
                    model_name="executor_model",
                    llm_messages=executor_llm_messages,
                    response=str(executor_response),
                )
                llm_interactions.append(executor_interaction)
            except Exception as e:
                import traceback

                print(f"Failed to create executor model LLM interaction: {e}")
                print(f"Executor prompts type: {type(executor_prompts)}")
                print(f"Executor prompts content: {executor_prompts}")
                print(f"Executor response: {executor_response}")
                print(f"Full traceback: {traceback.format_exc()}")

        # Create and return AgentState with the LLM interactions
        return action_data_pb2.AgentState(llm_interactions=llm_interactions)

    def _restore_image_entries_in_messages(
        self, messages: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """Restore messages to original image URL structure for agent state building.

        This function reverses the effect of _process_image_entries_in_messages() from
        subtask envs.py, which flattens nested image URL keys. The agent state building
        expects the original nested structure.

        Converts from:
            {"type": "image_url", "image_url": "url_value"}
        Back to:
            {"type": "image_url", "image_url": {"url": "url_value"}}

        Args:
            messages: List of message dictionaries to restore

        Returns:
            List of message dictionaries with restored image URL structure
        """
        import copy

        # Create a deep copy to avoid modifying the original messages
        restored_messages = copy.deepcopy(messages)

        for message in restored_messages:
            # Check if message has 'content' and it's a list (multimodal content)
            if "content" in message and isinstance(message["content"], list):
                for content_item in message["content"]:
                    if isinstance(content_item, dict):
                        # Handle image entries with flattened url structure
                        if (
                            content_item.get("type") == "image_url"
                            and "image_url" in content_item
                            and isinstance(
                                content_item["image_url"], str
                            )  # Currently flattened
                        ):
                            # Restore the nested structure
                            url_value = content_item["image_url"]
                            content_item["image_url"] = {"url": url_value}

        return restored_messages
