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

import ray
try:
    import gymnasium as gym
except ImportError:
    import gym
import numpy as np
import socket
import time
import logging
from typing import List, Dict, Any, Optional, Tuple

logger = logging.getLogger(__name__)

# Import digital-agent components
try:
    import browsergym.subtaskbench
    from subtask_benchmark.utils import (
        WebReplayServerSessionHandler,
        StaticWebAppServerSessionHandler,
    )
    from orby.digitalagent.utils import env_utils
    from orby.digitalagent.utils import action_parsing_utils
    from orby.digitalagent.actions.browsergym_actions import BrowserGymActionSet
    from browsergym.core.action.highlevel import HighLevelActionSet
    import browsergym.visualwebarena
    import browsergym.workarena
    DIGITAL_AGENT_AVAILABLE = True
except ImportError as e:
    logger.warning(f"Digital agent components not available: {e}")
    DIGITAL_AGENT_AVAILABLE = False


def find_unused_port():
    """Finds an unused port on the system."""
    sock = socket.socket()
    sock.bind(("", 0))
    port = sock.getsockname()[1]
    sock.close()
    return port


@ray.remote(num_cpus=0.2)
class SubtaskWorker:
    """Ray remote actor for subtask environments."""
    
    def __init__(self, seed: int, env_kwargs: Dict[str, Any]):
        if not DIGITAL_AGENT_AVAILABLE:
            raise ImportError("Digital agent components are required for subtask environment")
        
        self.seed = seed
        self.env_kwargs = env_kwargs
        self.env = None
        self.server_handler = None
        self.current_env_name = None
        self._rng = np.random.RandomState(seed)
        
        # Default viewport configuration
        self.viewport_config = {
            'width': env_kwargs.get('viewport_width', 1280),
            'height': env_kwargs.get('viewport_height', 720)
        }
        
    def _setup_environment(self, env_name: str) -> gym.Env:
        """Setup a subtask environment with proper server handling."""
        kwargs = {
            "evaluate_reward_on_terminal_msgs": True,
            "headless": self.env_kwargs.get('headless', True),
            "viewport": self.viewport_config
        }
        
        try:
            if "subtaskbench.online" in env_name:
                port = find_unused_port()
                self.server_handler = WebReplayServerSessionHandler(
                    env_name.replace("browsergym/subtaskbench.", ""),
                    browser_args={
                        "force-device-scale-factor": 1,
                        "allow-running-insecure-content": True,
                        "disable-web-security": True,
                        "disable-site-isolation-trials": True,
                        "disable-features": "VizDisplayCompositor",
                    },
                    viewport_width=self.viewport_config['width'],
                    viewport_height=self.viewport_config['height'],
                    debugging_port=port,
                )
                self.server_handler.setup_webreplay_server(
                    run_headless=self.env_kwargs.get('headless', True)
                )
                kwargs["cdp_port"] = port
                kwargs["connect_via_cdp"] = True
                
            elif "subtaskbench.static" in env_name:
                self.server_handler = StaticWebAppServerSessionHandler(
                    env_name.replace("browsergym/subtaskbench.", ""), 
                    self.env_kwargs.get('static_port', 3000)
                )
                self.server_handler.setup_static_server(
                    run_headless=self.env_kwargs.get('headless', True)
                )
                kwargs["connect_via_cdp"] = False
                
            # Create the environment
            env = env_utils.make(env_name, **kwargs)
            
            # Setup action mapping
            action_set = HighLevelActionSet(
                subsets=self.env_kwargs.get('action_subsets', ['coord', 'click', 'type', 'scroll', 'key']),
                strict=False,
                multiaction=self.env_kwargs.get('allow_multiple_actions', False),
                demo_mode="off",
            )
            env.unwrapped.action_mapping = action_set.to_python_code
            
            return env
            
        except Exception as e:
            logger.error(f"Failed to setup environment {env_name}: {e}")
            if self.server_handler:
                try:
                    self.server_handler.close()
                except:
                    pass
                self.server_handler = None
            raise e
    
    def reset(self, env_name: str) -> Tuple[str, Dict[str, Any]]:
        """Reset the environment with a specific subtask environment."""
        # Clean up previous environment if different
        if self.current_env_name != env_name:
            self._cleanup_current_env()
            
        # Setup new environment
        if self.env is None or self.current_env_name != env_name:
            self.env = self._setup_environment(env_name)
            self.current_env_name = env_name
            
        # Reset the environment
        obs, info = self.env.reset()
        
        # Process observation for consistency with other envs
        text_obs = self._extract_text_observation(obs)
        info = dict(info or {})
        info['goal'] = obs.get('goal', '')
        info['available_actions'] = self._get_available_actions()
        info['env_name'] = env_name
        
        return text_obs, info
    
    def step(self, action: str) -> Tuple[str, float, bool, Dict[str, Any]]:
        """Execute a step in the environment."""
        if self.env is None:
            raise RuntimeError("Environment not initialized. Call reset() first.")
            
        try:
            obs, reward, terminated, truncated, info = self.env.step(action)
            done = terminated or truncated
            
            # Process observation
            text_obs = self._extract_text_observation(obs)
            
            # Process info
            info = dict(info or {})
            info['available_actions'] = self._get_available_actions()
            info['terminated'] = terminated
            info['truncated'] = truncated
            
            # Normalize reward - subtask environments typically return 0 or 1
            if reward > 0:
                info['won'] = True
                reward = 10.0  # Scale up for consistency with other envs
            else:
                info['won'] = False
                reward = 0.0
                
            return text_obs, reward, done, info
            
        except Exception as e:
            logger.error(f"Error during step: {e}")
            # Return safe defaults on error
            return "", 0.0, True, {'error': str(e), 'available_actions': []}
    
    def _extract_text_observation(self, obs: Dict[str, Any]) -> str:
        """Extract text observation from the BrowserGym observation."""
        if isinstance(obs, dict):
            # Primary text sources in order of preference
            if 'text' in obs and obs['text']:
                return obs['text']
            elif 'goal' in obs:
                return f"Goal: {obs['goal']}"
            elif 'last_action' in obs:
                return f"Last action: {obs['last_action']}"
            else:
                return "No text observation available"
        else:
            return str(obs)
    
    def _get_available_actions(self) -> List[str]:
        """Get available actions for the current state."""
        # Subtask environments typically have open-ended action spaces
        # Return common web interaction actions
        return [
            'click', 'type', 'scroll', 'key_press', 'hover', 
            'drag_and_drop', 'wait', 'complete'
        ]
    
    def _cleanup_current_env(self):
        """Clean up current environment and server handler."""
        if self.env:
            try:
                self.env.close()
            except:
                pass
            self.env = None
            
        if self.server_handler:
            try:
                self.server_handler.close()
            except:
                pass
            self.server_handler = None
            
        self.current_env_name = None
    
    def close(self):
        """Close the worker and clean up resources."""
        self._cleanup_current_env()


class SubtaskMultiProcessEnv(gym.Env):
    """A vectorized Ray-based wrapper for subtask environments."""
    
    def __init__(
        self,
        seed: int = 0,
        env_num: int = 1,
        group_n: int = 1,
        is_train: bool = True,
        env_kwargs: Dict[str, Any] = None,
    ):
        super().__init__()
        
        if not DIGITAL_AGENT_AVAILABLE:
            raise ImportError("Digital agent components are required for subtask environment")
        
        # Initialize Ray if not already initialized
        if not ray.is_initialized():
            ray.init()
            
        self.group_n = group_n
        self.env_num = env_num
        self.num_processes = env_num * group_n
        self.is_train = is_train
        self._rng = np.random.RandomState(seed)
        
        # Default environment kwargs
        self._env_kwargs = env_kwargs if env_kwargs is not None else {
            'headless': True,
            'viewport_width': 1280,
            'viewport_height': 720,
            'action_subsets': ['coord', 'click', 'type', 'scroll', 'key'],
            'allow_multiple_actions': False
        }
        
        # Initialize workers
        self._workers = []
        for i in range(self.num_processes):
            worker = SubtaskWorker.remote(seed + i, self._env_kwargs)
            self._workers.append(worker)
            
        # Define available subtask environments
        self.available_envs = [
            "browsergym/subtaskbench.online.shopping",
            "browsergym/subtaskbench.online.form_filling", 
            "browsergym/subtaskbench.online.navigation",
            "browsergym/subtaskbench.static.calculator",
            "browsergym/subtaskbench.static.todo_app"
        ]
        
        if not self.is_train:
            # Use a subset for evaluation
            self.env_indices = list(range(min(len(self.available_envs), 10)))
        else:
            # Use all available environments for training
            self.env_indices = list(range(len(self.available_envs)))
            
        logger.info(f"SubtaskMultiProcessEnv initialized with {len(self.env_indices)} environments")
    
    def reset(self) -> Tuple[List[str], List[Dict[str, Any]]]:
        """Reset all environments with randomly selected subtask environments."""
        # Select random environments for each worker group
        selected_envs = []
        for i in range(self.env_num):
            env_idx = self._rng.choice(self.env_indices)
            env_name = self.available_envs[env_idx]
            # Repeat for group_n workers
            selected_envs.extend([env_name] * self.group_n)
        
        # Send reset commands to all workers
        futures = []
        for worker, env_name in zip(self._workers, selected_envs):
            future = worker.reset.remote(env_name)
            futures.append(future)
            
        # Collect results
        results = ray.get(futures)
        obs_list, info_list = [], []
        for obs, info in results:
            obs_list.append(obs)
            info_list.append(info)
            
        return obs_list, info_list
    
    def step(self, actions: List[str]) -> Tuple[List[str], List[float], List[bool], List[Dict[str, Any]]]:
        """Execute actions in all environments."""
        if len(actions) != self.num_processes:
            raise ValueError(f'Expected {self.num_processes} actions, got {len(actions)}')
            
        # Send step commands to all workers
        futures = []
        for worker, action in zip(self._workers, actions):
            future = worker.step.remote(action)
            futures.append(future)
            
        # Collect results
        results = ray.get(futures)
        obs_list, reward_list, done_list, info_list = [], [], [], []
        for obs, reward, done, info in results:
            obs_list.append(obs)
            reward_list.append(reward)
            done_list.append(done)
            info_list.append(info)
            
        return obs_list, reward_list, done_list, info_list
    
    def get_admissible_commands(self) -> List[List[str]]:
        """Get admissible commands for all environments."""
        # For subtask environments, return the common action set for all workers
        common_actions = [
            'click', 'type', 'scroll', 'key_press', 'hover', 
            'drag_and_drop', 'wait', 'complete'
        ]
        return [common_actions] * self.num_processes
    
    def close(self):
        """Close all workers and clean up resources."""
        if getattr(self, '_closed', False):
            return
            
        # Close all workers
        close_futures = []
        for worker in self._workers:
            future = worker.close.remote()
            close_futures.append(future)
            
        # Wait for all workers to close
        ray.get(close_futures)
        
        # Kill all Ray actors
        for worker in self._workers:
            ray.kill(worker)
            
        self._closed = True
    
    def __del__(self):
        self.close()


def build_subtask_envs(
    seed: int = 0,
    env_num: int = 1,  
    group_n: int = 1,
    is_train: bool = True,
    env_kwargs: Dict[str, Any] = None,
) -> SubtaskMultiProcessEnv:
    """Build subtask environments compatible with verl-agent training."""
    return SubtaskMultiProcessEnv(
        seed=seed,
        env_num=env_num,
        group_n=group_n,
        is_train=is_train,
        env_kwargs=env_kwargs,
    )