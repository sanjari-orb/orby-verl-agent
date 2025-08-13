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
from verl.models.transformers.qwen2_vl import get_rope_index
from agent_system.multi_turn_rollout.utils import process_image, to_list_of_dict, torch_to_numpy, filter_group_data
from agent_system.environments import EnvironmentManagerBase
from typing import List, Dict
from qwen_vl_utils import process_vision_info


class TrajectoryCollectorWithoutModel:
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

        raw_prompt = gen_batch.non_tensor_batch['raw_prompt'][item]
        data_source = gen_batch.non_tensor_batch['data_source'][item]

        messages = obs[item]
        raw_prompt = self.processor.apply_chat_template(
            messages, add_generation_prompt=False, tokenize=False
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

        input_ids, attention_mask = verl_F.postprocess_data(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_length=self.config.data.max_prompt_length,
            pad_token_id=self.tokenizer.pad_token_id,
            left_pad=True,
            truncation=self.config.data.truncation,
        )

        position_ids = [
            get_rope_index(
                self.processor,
                input_ids=input_ids[0],
                image_grid_thw=model_inputs.get("image_grid_thw"),
                video_grid_thw=model_inputs.get("video_grid_thw"),
                second_per_grid_ts=model_inputs.get("second_per_grid_ts"),
                attention_mask=attention_mask[0],
            )
        ]  # (1, 3, seq_len)
        
        row_dict = {
            'input_ids': input_ids[0],
            'attention_mask': attention_mask[0],
            'position_ids': position_ids[0],
            'index': item,
            'data_source': data_source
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
    ) -> DataProto:
        """
        Process a batch of observation samples, converting environment observations into model-processable format.
        
        Parameters:
            gen_batch (DataProto): Batch data containing original prompts
            obs (Dict): Environment observation dictionary
                - 'text' (None or List[str]): Text observation data
                - 'image' (np.ndarray or torch.Tensor): Image observation data
                - 'anchor' (None or Any): Anchor observation without any histories or additional info. (for GiGPO only).
        
        Returns:
            DataProto: Contains processed batch data with preserved metadata
        """
        batch_size = len(gen_batch.batch['input_ids'])
        processed_samples = []
        
        # Process each sample in parallel
        for item in range(batch_size):
            # Extract per-sample observations
            processed = self.preprocess_single_sample(
                item=item,
                gen_batch=gen_batch,
                obs=obs,
            )
            processed_samples.append(processed)
        
        # Aggregate batch data
        batch = collate_fn(processed_samples)
        
        # Create DataProto with preserved metadata
        new_batch = DataProto.from_single_dict(
            data=batch,
            meta_info=gen_batch.meta_info
        )

        return new_batch

    def generate_fake_batch_output(self, batch_input: DataProto) -> DataProto:
        """
        Generate fake batch output with random actions instead of using the model.
        
        Parameters:
            batch_input (DataProto): Input batch data
            
        Returns:
            DataProto: Fake batch output with random responses
        """
        batch_size = len(batch_input.batch['input_ids'])
        
        # Generate random thinking components
        fake_thinking = [
            "I need to analyze the current page and find the best element to interact with.",
            "Looking at the screen, I can see several interactive elements that might be relevant.",
            "Let me identify the most appropriate action based on the goal and current state.",
            "I should examine the webpage layout to determine the next logical step.",
            "Based on the task requirements, I need to locate the correct UI element.",
            "The current observation shows various options, let me choose the most suitable one.",
            "I'll evaluate the available actions and select the one that moves us closer to the goal.",
            "Time to take action on the most promising element I can see on the page."
        ]
        
        # Generate random action strings
        fake_actions = [
            "click(100, 200)",
            "type('hello world')",
            "scroll(0, -3)",
            "click(300, 400)",
            "type('test input')",
            "key('Enter')",
            "wait(1000)",
            "click(50, 100)"
        ]
        
        # Create fake responses with thinking and action components
        fake_responses = []
        for i in range(batch_size):
            # Randomly select thinking and action
            thinking = random.choice(fake_thinking)
            action = random.choice(fake_actions)
            
            # Combine thinking and action components
            full_response = f"<think>{thinking}</think><action>{action}</action>"
            
            # Tokenize the full response
            response_tokens = self.tokenizer.encode(full_response, add_special_tokens=False)
            fake_responses.append(torch.tensor(response_tokens, dtype=torch.long))
        
        # Pad responses to same length
        max_len = 256
        padded_responses = []
        for resp in fake_responses:
            padded = torch.zeros(max_len, dtype=torch.long)
            padded[:len(resp)] = resp
            padded_responses.append(padded)
        
        # Create fake batch output
        fake_batch_data = {
            'responses': torch.stack(padded_responses),
            'response_length': torch.tensor([len(resp) for resp in fake_responses], dtype=torch.long)
        }
        
        # Create DataProto with fake data
        fake_batch_output = DataProto.from_single_dict(
            data=fake_batch_data,
            meta_info=batch_input.meta_info
        )
        fake_batch_output.union(batch_input)
        
        return fake_batch_output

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
                assert traj_uid[bs] == data['traj_uid'], "data is not from the same trajectory"
                if data['active_masks']:
                    # episode_rewards
                    data['episode_rewards'] = episode_rewards[bs]
                    data['episode_rewards_mean'] = episode_rewards_mean
                    data['episode_rewards_min'] = episode_rewards_min
                    data['episode_rewards_max'] = episode_rewards_max
                    # episode_lengths
                    data['episode_lengths'] = episode_lengths[bs]
                    data['episode_lengths_mean'] = episode_lengths_mean
                    data['episode_lengths_min'] = episode_lengths_min
                    data['episode_lengths_max'] = episode_lengths_max
                    # success_rate
                    for key, value in success_rate.items():
                        data[key] = value

                    effective_batch.append(data)

        # Convert trajectory data to DataProto format
        gen_batch_output = DataProto.from_single_dict(
            data=collate_fn(effective_batch)
        )
        return gen_batch_output

    def vanilla_multi_turn_loop(
            self,
            gen_batch: DataProto, 
            envs: EnvironmentManagerBase,
            ) -> DataProto:
        """
        Collects trajectories through parallel agent-environment agent_loop without using a model.
        Instead generates fake random actions for testing environment rollout.
        
        Parameters:
            gen_batch (DataProto): Initial batch with prompts to start the agent_loop
            envs (EnvironmentManagerBase): Environment manager containing parallel environment instances
        
        Returns:
            total_batch_list (List[Dict]): List of trajectory data for each environment
            episode_rewards (np.ndarray): Total rewards for each environment
            episode_lengths (np.ndarray): Total steps for each environment
            success (Dict[str, np.ndarray]): Success samples for each environment
            traj_uid (np.ndarray): Trajectory unique identifiers
        """
        # Initial observations from the environment
        obs, infos = envs.reset()
        # Initialize trajectory collection
        lenght_obs = len(obs)
        if len(gen_batch.batch) != lenght_obs and self.config.env.rollout.n > 0:
            gen_batch = gen_batch.repeat(repeat_times=self.config.env.rollout.n, interleave=True)
        assert len(gen_batch.batch) == lenght_obs, f"gen_batch size {len(gen_batch.batch)} does not match obs size {lenght_obs}"

        batch_size = len(gen_batch.batch['input_ids'])
        batch_output = None
        
        if self.config.env.rollout.n > 0: # env grouping
            uid_batch = []
            for i in range(batch_size):
                if i % self.config.env.rollout.n == 0:
                    uid = str(uuid.uuid4())
                uid_batch.append(uid)
            uid_batch = np.array(uid_batch, dtype=object)
        else: # no env grouping, set all to the same uid
            uid = str(uuid.uuid4())
            uid_batch = np.array([uid for _ in range(len(gen_batch.batch))], dtype=object)
        is_done = np.zeros(batch_size, dtype=bool)
        traj_uid = np.array([str(uuid.uuid4()) for _ in range(batch_size)], dtype=object)
        total_batch_list = [[] for _ in range(batch_size)]
        total_infos = [[] for _ in range(batch_size)]
        episode_lengths = np.zeros(batch_size, dtype=np.int32)
        episode_rewards = np.zeros(batch_size, dtype=np.float32)
        # Trajectory collection loop
        for _step in range(self.config.env.max_steps):
            active_masks = np.logical_not(is_done)

            batch = self.preprocess_batch(gen_batch=gen_batch, obs=obs)
            batch_keys_to_pop = ["input_ids", "attention_mask", "position_ids"]
            non_tensor_batch_keys_to_pop = []
            if "multi_modal_data" in batch.non_tensor_batch:
                non_tensor_batch_keys_to_pop.append("multi_modal_data")
            if "raw_prompt" in batch.non_tensor_batch:
                non_tensor_batch_keys_to_pop.append("raw_prompt")
            if "tools_kwargs" in batch.non_tensor_batch:
                non_tensor_batch_keys_to_pop.append("tools_kwargs")
            batch_input = batch.pop(
                batch_keys=batch_keys_to_pop,
                non_tensor_batch_keys=non_tensor_batch_keys_to_pop,
            )

            batch_input.meta_info = gen_batch.meta_info

            # Generate fake batch output instead of using the model
            batch_output = self.generate_fake_batch_output(batch_input)

            batch.non_tensor_batch['uid'] = uid_batch
            batch.non_tensor_batch['traj_uid'] = traj_uid

            batch = batch.union(batch_output)
            
            text_actions = self.tokenizer.batch_decode(batch.batch['responses'], skip_special_tokens=True)
            
            next_obs, rewards, dones, infos = envs.step(text_actions)

            
            if len(rewards.shape) == 2:
                rewards = rewards.squeeze(1)
            if len(dones.shape) == 2:
                # dones is numpy, delete a dimension
                dones = dones.squeeze(1)

            if 'is_action_valid' in infos[0]:
                batch.non_tensor_batch['is_action_valid'] = np.array([info['is_action_valid'] for info in infos], dtype=bool)
            else:
                batch.non_tensor_batch['is_action_valid'] = np.ones(batch_size, dtype=bool)

            # Create reward tensor, only assign rewards for active environments
            episode_rewards += torch_to_numpy(rewards) * torch_to_numpy(active_masks)
            episode_lengths[active_masks] += 1

            assert len(rewards) == batch_size, f"env should return rewards for all environments, got {len(rewards)} rewards for {batch_size} environments"
            batch.non_tensor_batch['rewards'] = torch_to_numpy(rewards, is_object=True)
            batch.non_tensor_batch['active_masks'] = torch_to_numpy(active_masks, is_object=True)
            
            # Update episode lengths for active environments
            batch_list: list[dict] = to_list_of_dict(batch)

            for i in range(batch_size):
                total_batch_list[i].append(batch_list[i])
                total_infos[i].append(infos[i])

            # Update done states
            is_done = np.logical_or(is_done, dones)
                
            # Update observations for next step
            obs = next_obs

            # Break if all environments are done
            if is_done.all():
                break
        
        success: Dict[str, np.ndarray] = envs.success_evaluator(
                    total_infos=total_infos,
                    total_batch_list=total_batch_list,
                    episode_rewards=episode_rewards, 
                    episode_lengths=episode_lengths,
                    )
        
        return total_batch_list, episode_rewards, episode_lengths, success, traj_uid
    
    def dynamic_multi_turn_loop(
            self,
            gen_batch: DataProto, 
            envs: EnvironmentManagerBase,
            ) -> DataProto:
        """
        Conduct dynamic rollouts until a target batch size is met. 
        Keeps sampling until the desired number of effective trajectories is collected.
        Adopted from DAPO (https://arxiv.org/abs/2503.14476)

        Args:
            gen_batch (DataProto): Initial batch for rollout.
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

        while len(total_batch_list) < self.config.data.train_batch_size * self.config.env.rollout.n and try_count < max_try_count:

            if len(total_batch_list) > 0:
                print(f"valid num={len(total_batch_list)} < target num={self.config.data.train_batch_size * self.config.env.rollout.n}. Keep generating... ({try_count}/{max_try_count})")
            try_count += 1

            batch_list, episode_rewards, episode_lengths, success, traj_uid = self.vanilla_multi_turn_loop(
                gen_batch=gen_batch,
                envs=envs,
            )
            batch_list, episode_rewards, episode_lengths, success, traj_uid = filter_group_data(batch_list=batch_list,
                                                                                                episode_rewards=episode_rewards, 
                                                                                                episode_lengths=episode_lengths, 
                                                                                                success=success, 
                                                                                                traj_uid=traj_uid, 
                                                                                                config=self.config,
                                                                                                last_try=(try_count == max_try_count),
                                                                                                )
            
            total_batch_list += batch_list
            total_episode_rewards.append(episode_rewards)
            total_episode_lengths.append(episode_lengths)
            total_success.append(success)
            total_traj_uid.append(traj_uid)

        total_episode_rewards = np.concatenate(total_episode_rewards, axis=0)
        total_episode_lengths = np.concatenate(total_episode_lengths, axis=0)
        total_success = {key: np.concatenate([success[key] for success in total_success], axis=0) for key in total_success[0].keys()}
        total_traj_uid = np.concatenate(total_traj_uid, axis=0)

        return total_batch_list, total_episode_rewards, total_episode_lengths, total_success, total_traj_uid

    def multi_turn_loop(
            self,
            gen_batch: DataProto, 
            envs: EnvironmentManagerBase,
            is_train: bool = True,
            ) -> DataProto:
        """
        Select and run the appropriate rollout loop (dynamic or vanilla) without using a model.

        Args:
            gen_batch (DataProto): Initial prompt batch.
            envs (EnvironmentManagerBase): Environment manager for interaction.
            is_train (bool): Whether in training mode (affects dynamic sampling).

        Returns:
            DataProto: Final collected trajectory data with metadata.
        """
        # Initial observations from the environment
        if self.config.algorithm.filter_groups.enable and is_train:
            # Dynamic Sampling (for DAPO and Dynamic GiGPO)
            total_batch_list, total_episode_rewards, total_episode_lengths, total_success, total_traj_uid = \
                self.dynamic_multi_turn_loop(
                gen_batch=gen_batch,
                envs=envs,
            )
        else:
            # Vanilla Sampling   
            total_batch_list, total_episode_rewards, total_episode_lengths, total_success, total_traj_uid = \
                self.vanilla_multi_turn_loop(
                gen_batch=gen_batch,
                envs=envs,
            )
        assert len(total_batch_list) == len(total_episode_rewards)
        assert len(total_batch_list) == len(total_episode_lengths)
        assert len(total_batch_list) == len(total_traj_uid)
        

        # Create trajectory data
        gen_batch_output: DataProto = self.gather_rollout_data(
            total_batch_list=total_batch_list,
            episode_rewards=total_episode_rewards,
            episode_lengths=total_episode_lengths,
            success=total_success,
            traj_uid=total_traj_uid,
        )
        
        return gen_batch_output


def main():
    """Main function to test TrajectoryCollectorWithoutModel with Subtask environment."""
    import os
    import sys
    from types import SimpleNamespace
    from transformers import AutoTokenizer
    
    # Add paths for digital-agent imports
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../../..'))
    digital_agent_root = os.path.join(repo_root, 'digital-agent')
    if digital_agent_root not in sys.path:
        sys.path.insert(0, digital_agent_root)
    
    try:
        from agent_system.environments.env_manager import make_envs
        from verl import DataProto
    except ImportError as e:
        print(f"❌ Failed to import required modules: {e}")
        print("Make sure digital-agent dependencies are installed:")
        print("  1. cd digital-agent/")
        print("  2. pip install -r requirements.txt")
        print("  3. . scripts/setup_browsergym.sh")
        return
    
    print("🚀 Testing TrajectoryCollectorWithoutModel with Subtask Environment")
    print("="*80)
    
    # Create a config class that supports get() method
    class Config:
        def __init__(self):
            self.data = ConfigSection()
            self.env = ConfigSection()  
            self.algorithm = ConfigSection()
    
    class ConfigSection:
        def __init__(self):
            pass
        
        def get(self, key, default=None):
            return getattr(self, key, default)
    
    # Create config object
    config = Config()
    
    # Data config
    config.data.max_prompt_length = 7680
    config.data.truncation = 'error'
    config.data.train_batch_size = 1  # Use 1 for testing
    config.data.val_batch_size = 1
    config.data.return_raw_chat = False
    
    # Environment config
    config.env.env_name = "subtask"  # Required for make_envs
    config.env.seed = 42
    config.env.max_steps = 5  # Keep short for testing
    config.env.headless = True
    config.env.viewport_width = 1280
    config.env.viewport_height = 720
    config.env.allow_multiple_actions = False
    config.env.static_port = 3000
    config.env.rollout = ConfigSection()
    config.env.rollout.n = 2  # Group size
    
    # Algorithm config for filtering
    config.algorithm.filter_groups = ConfigSection()
    config.algorithm.filter_groups.enable = False
    config.algorithm.filter_groups.max_num_gen_batches = 3
    
    # Initialize tokenizer
    print("📝 Initializing tokenizer...")
    try:
        processor = AutoProcessor.from_pretrained("Qwen/Qwen2.5-VL-3B-Instruct")
        tokenizer = processor.tokenizer
        print("✅ Tokenizer initialized")
    except Exception as e:
        print(f"❌ Failed to initialize tokenizer: {e}")
        return
    
    # Initialize trajectory collector
    print("🔧 Initializing TrajectoryCollectorWithoutModel...")
    try:
        collector = TrajectoryCollectorWithoutModel(
            config=config,
            tokenizer=tokenizer,
            processor=processor  # No multimodal for this test
        )
        print("✅ TrajectoryCollectorWithoutModel initialized")
    except Exception as e:
        print(f"❌ Failed to initialize collector: {e}")
        return
    
    # Build subtask environment using make_envs
    print("🌐 Building Subtask environment using make_envs...")
    try:
        envs, val_envs = make_envs(config)
        print("✅ Subtask environments created (training and validation)")
        print(f"   Training envs: {envs}")
        print(f"   Validation envs: {val_envs}")
        
        # Use training envs for testing
        print("🔧 Using training environment for rollout testing")
    except Exception as e:
        print(f"❌ Failed to create environment: {e}")
        print("Make sure BrowserGym and digital-agent components are properly installed")
        import traceback
        traceback.print_exc()
        return
    
    # Create initial batch data
    print("📦 Creating initial batch data...")
    try:
        # Create fake initial prompts
        batch_size = config.data.train_batch_size * config.env.rollout.n  # train_batch_size * group_n
        fake_prompts = [
            "Complete the web task: Find and click the submit button",
            "Navigate the website: Search for 'example' and click on first result"
        ]
        # Repeat prompts to match batch size
        fake_prompts = (fake_prompts * ((batch_size // len(fake_prompts)) + 1))[:batch_size]
        
        # Tokenize the prompts
        tokenized = tokenizer(
            fake_prompts,
            padding=True,
            truncation=True,
            max_length=config.data.max_prompt_length,
            return_tensors='pt'
        )
        
        # Create batch data
        batch_data = {
            'input_ids': tokenized['input_ids'],
            'attention_mask': tokenized['attention_mask']
        }
        
        # Create non-tensor batch data
        non_tensor_data = {
            'raw_prompt': [[{"role": "user", "content": prompt}] for prompt in fake_prompts],
            'data_source': ['subtask'] * batch_size
        }
        
        # Create DataProto
        gen_batch = DataProto.from_single_dict(data=batch_data)
        gen_batch.non_tensor_batch = non_tensor_data
        
        print(f"✅ Created initial batch with {batch_size} samples")
        print(f"   Prompt 1: {fake_prompts[0][:50]}...")
        print(f"   Prompt 2: {fake_prompts[1][:50]}...")
        
    except Exception as e:
        print(f"❌ Failed to create initial batch: {e}")
        return
    
    # Run trajectory collection
    print("\n🎮 Running trajectory collection...")
    print("-" * 50)
    
    try:
        # Run the multi-turn loop without model
        result_batch = collector.multi_turn_loop(
            gen_batch=gen_batch,
            envs=envs,
            is_train=False
        )
        
        print("\n✅ Trajectory collection completed!")
        print("📊 Results:")
        print(f"   Collected trajectories: {len(result_batch.batch) if hasattr(result_batch, 'batch') else 'N/A'}")
        
        # Show some statistics
        if hasattr(result_batch, 'batch') and 'episode_rewards' in result_batch.batch:
            rewards = result_batch.batch['episode_rewards']
            print(f"   Episode rewards: {rewards}")
            print(f"   Mean reward: {torch.mean(rewards).item():.2f}")
        
        if hasattr(result_batch, 'batch') and 'episode_lengths' in result_batch.batch:
            lengths = result_batch.batch['episode_lengths']
            print(f"   Episode lengths: {lengths}")
            print(f"   Mean length: {torch.mean(lengths.float()).item():.2f}")
        
        print(f"   Batch keys: {list(result_batch.batch.keys()) if hasattr(result_batch, 'batch') else 'N/A'}")
        
    except Exception as e:
        print(f"❌ Trajectory collection failed: {e}")
        import traceback
        traceback.print_exc()
    
    finally:
        # Clean up environments
        print("\n🧹 Cleaning up...")
        try:
            envs.close()
            print("✅ Training environment closed")
        except:
            pass
        try:
            val_envs.close()
            print("✅ Validation environment closed")
        except:
            pass
    
    print("\n🎉 Test completed!")


if __name__ == "__main__":
    main()
