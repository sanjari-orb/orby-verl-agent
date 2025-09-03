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
import logging
import multiprocessing
import queue
import psutil
import re
from concurrent.futures import ThreadPoolExecutor
from typing import List, Dict, Any, Optional, Tuple
from PIL import Image, ImageDraw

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
    from orby.digitalagent.actions.browsergym_actions import BrowserGymActions
    from browsergym.core.action.highlevel import HighLevelActionSet
    from orby.digitalagent.prompts.default import sva_v3 as prompts_v3
    from orby.digitalagent.prompts.default import sva_v4 as prompts_v4
    from orby.digitalagent.agent.utils import prompt_to_messages

    DIGITAL_AGENT_AVAILABLE = True
except ImportError as e:
    logger.warning(f"Digital agent components not available: {e}")
    DIGITAL_AGENT_AVAILABLE = False


DUMMY_OBS = {
    'url': '',
    'goal': '',
    'screenshot': np.zeros((28, 28, 3), dtype=np.uint8),
    'dom_object': {},
    'axtree_object': {},
}


def find_unused_port():
    """Finds an unused port on the system."""
    sock = socket.socket()
    sock.bind(("", 0))
    port = sock.getsockname()[1]
    sock.close()
    return port


def parse_action_coordinates(action_str: str) -> List[Tuple[float, float]]:
    """Parse coordinates from action strings.
    
    Args:
        action_str: Action string like "click(324.5, 12)" or "drag_and_release(100, 200, 300, 400)"
        
    Returns:
        List of (x, y) coordinate tuples. Empty list if no coordinates found.
    """
    if not action_str:
        return []
    
    # Define patterns for actions with coordinates
    coordinate_actions = {
        'click': r'click\s*\(\s*([0-9.]+)\s*,\s*([0-9.]+)',
        'hover': r'hover\s*\(\s*([0-9.]+)\s*,\s*([0-9.]+)',
        'scroll': r'scroll\s*\(\s*([0-9.]+)\s*,\s*([0-9.]+)',
        'type': r'type\s*\(\s*([0-9.]+)\s*,\s*([0-9.]+)',
        'drag_and_release': r'drag_and_release\s*\(\s*([0-9.]+)\s*,\s*([0-9.]+)\s*,\s*([0-9.]+)\s*,\s*([0-9.]+)'
    }
    
    coordinates = []
    
    for action_name, pattern in coordinate_actions.items():
        matches = re.findall(pattern, action_str, re.IGNORECASE)
        for match in matches:
            if action_name == 'drag_and_release' and len(match) == 4:
                # drag_and_release has two coordinate pairs: start (x1, y1) and end (x2, y2)
                x1, y1, x2, y2 = map(float, match)
                coordinates.append((x1, y1))
                coordinates.append((x2, y2))
            elif len(match) == 2:
                # Other actions have single coordinate pair
                x, y = map(float, match)
                coordinates.append((x, y))
    
    return coordinates


def plot_coordinates_on_screenshot(screenshot, coordinates: List[Tuple[float, float]]) -> Any:
    """Plot coordinates as colored dots on a screenshot.
    
    Args:
        screenshot: Screenshot numpy array
        coordinates: List of (x, y) coordinate tuples
        
    Returns:
        Modified screenshot numpy array with plotted coordinates
    """
    if not coordinates:
        return screenshot
    
    try:
        # Convert numpy array to PIL Image
        if isinstance(screenshot, np.ndarray):
            # Handle different numpy array formats
            image = Image.fromarray(screenshot)
        else:
            # If already PIL Image, use it directly
            image = screenshot
        
        # Convert to RGBA for transparency support
        if image.mode != 'RGBA':
            image = image.convert('RGBA')
        
        # Create drawing context
        draw = ImageDraw.Draw(image)
        
        # Plot coordinates as colored dots
        dot_radius = 5
        for i, (x, y) in enumerate(coordinates):
            # First coordinate: lighter red, second coordinate: lighter blue
            color = (220, 50, 50, 128) if i == 0 else (50, 50, 220, 128)  # Semi-transparent lighter red/blue
            
            # Draw triangle pointing down
            triangle_points = [
                (x, y - dot_radius),  # top point
                (x - dot_radius, y + dot_radius),  # bottom left
                (x + dot_radius, y + dot_radius)   # bottom right
            ]
            draw.polygon(triangle_points, fill=color, outline=color)
        
        # Convert back to RGB with proper alpha blending
        if image.mode == 'RGBA':
            # Create RGB background from original screenshot
            if isinstance(screenshot, np.ndarray):
                background = Image.fromarray(screenshot).convert('RGB')
            else:
                background = screenshot.convert('RGB')
            # Composite the RGBA image onto the original RGB background
            image = Image.alpha_composite(background.convert('RGBA'), image).convert('RGB')
        return np.asarray(image)
            
    except Exception as e:
        logger.warning(f"Failed to plot coordinates on screenshot: {e}")
        return screenshot


class SubtaskPromptBuilder:
    """A prompt builder that creates text observations for subtask environments using copied SvaV3 functionality."""

    def __init__(self, action_history_length: int = 2, agent_version: str = "sva_v3", plot_coordinates: bool = False):
        if not DIGITAL_AGENT_AVAILABLE:
            raise ImportError(
                "Digital agent components required for SubtaskPromptBuilder"
            )

        # Initialize action hints from BrowserGymActions
        from orby.digitalagent.actions.browsergym_actions import BrowserGymActions

        self.action_hints = BrowserGymActions.print_docstrings()

        # Initialize history tracking
        self.goal = None
        self.screenshot_history = []
        self.response_history = []
        # The action history length (follow SvaV3 convention)
        self.action_history_length = (
            action_history_length if action_history_length >= 0 else -1
        )

        self.agent_version = agent_version
        # Track total number of steps taken for correct step ID numbering
        self.total_steps = 0
        # Control whether to plot coordinates on screenshots
        self.plot_coordinates = plot_coordinates
        
    def _create_history_str(self) -> tuple[dict, str]:
        """
        Create a string representation of the action history (copied from SvaV3).
        Now includes coordinate plotting on screenshots for actions with coordinates if enabled.

        Returns:
            tuple[dict, str]: The image dictionary and the history string
        """
        history_str = ""
        image_dict = {}

        if len(self.response_history) == 0:
            return image_dict, history_str

        # Calculate the starting step ID based on total steps and current history length
        # If we have truncated history, we need to start from the correct step number
        start_step_id = self.total_steps - len(self.response_history) + 1

        # Follow SvaV3 logic: len(screenshot_history) - 1 should equal len(response_history)
        # because screenshot_history includes current screenshot
        for i, (screenshot, (thought, action)) in enumerate(
            zip(self.screenshot_history[:-1], self.response_history)
        ):
            # Calculate correct step ID for this history entry
            step_id = start_step_id + i
            
            # Plot coordinates on screenshot if coordinate plotting is enabled
            if self.plot_coordinates:
                coordinates = parse_action_coordinates(action)
                if coordinates:
                    screenshot = plot_coordinates_on_screenshot(screenshot, coordinates)
            
            # Add the screenshot to the image dictionary for prompt rendering
            image_name = f"screenshot_{step_id}"
            image_dict[image_name] = screenshot

            # Add the thought and action to the history string
            history_str += f"Step {step_id}:\n"
            history_str += f"<image:{image_name}>"
            history_str += f"<thought>{thought}</thought>\n"
            history_str += f"<action>{action}</action>\n"
            history_str += "\n"

        # Remove the last newline
        history_str = history_str.rstrip()
        
        # Add legend for coordinate dots if we have history and coordinate plotting is enabled
        if history_str and self.plot_coordinates:
            history_str = "If present in screenshot, red triangle: first action coordinate, blue triangle: second action coordinate if present\n\n" + history_str

        return image_dict, history_str

    def _prepare_prompt_variables(self, obs: Dict[str, Any]) -> Dict[str, Any]:
        """Prepare common variables for prompt rendering.

        Args:
            obs: BrowserGym observation dictionary

        Returns:
            Tuple of (variables dict, goal, screenshots) for prompt rendering
            screenshots: List of last action_history_length screenshots
        """
        # Extract goal and screenshot from observation
        goal = obs["goal"]
        screenshot = obs["screenshot"]

        # Update the agent state similar to how SvaV3 does it
        self.goal = goal

        # Add screenshot to history (similar to SvaV3 update method)
        self.screenshot_history.append(screenshot)
        # Limit screenshot history based on action_history_length
        # Keep action_history_length + 1 screenshots (current + history)
        if self.action_history_length > 0:
            self.screenshot_history = self.screenshot_history[
                -(self.action_history_length + 1) :
            ]

        # Create history and image dict
        image_dict, history_str = self._create_history_str()

        # Prepare variables for prompt rendering
        variables = {
            "goal": self.goal,
            "action_hints": self.action_hints,
            "current_screenshot": screenshot,
            "history": history_str,
        }
        variables.update(image_dict)

        return variables

    def update_response_history(self, thinking: str, action: str):
        """Update the response history with thinking and action, similar to SvaV3.

        Args:
            thinking: The thinking/reasoning from the agent response
            action: The action from the agent response
        """
        if not thinking or not action:
            # If the action is None, remove the last screenshot from the history
            self.screenshot_history.pop(-1)
            return
        if self.action_history_length != 0:
            self.response_history.append([thinking, action])
            # Increment total step counter
            self.total_steps += 1
            # Limit response history based on action_history_length
            if self.action_history_length > 0:
                self.response_history = self.response_history[
                    -self.action_history_length :
                ]

    def reset(self, goal: str = None):
        """Reset the prompt builder state for a new task.

        Args:
            goal: Optional goal to set for the new task
        """
        if goal is not None:
            self.goal = goal
        self.screenshot_history = []
        self.response_history = []
        self.total_steps = 0

    def _process_image_entries_in_messages(
        self, messages: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """Process messages to handle nested image URL keys.

        This function looks for image entries in messages that might have nested 'url' keys
        created by prepare_image_input in digital-agent, and flattens them to use 'image_url'
        directly. Modifies messages in place.

        Args:
            messages: List of message dictionaries (modified in place)

        Returns:
            The same messages list (for convenience)
        """
        for message in messages:
            # Check if message has 'content' and it's a list (multimodal content)
            if "content" in message and isinstance(message["content"], list):
                for content_item in message["content"]:
                    if isinstance(content_item, dict):
                        # Handle image entries with nested url key
                        if (
                            content_item.get("type") == "image_url"
                            and "image_url" in content_item
                            and isinstance(content_item["image_url"], dict)
                            and "url" in content_item["image_url"]
                        ):

                            # Extract the URL and flatten the structure in place
                            url_value = content_item["image_url"]["url"]
                            content_item["image_url"] = url_value

        return messages

    def build_executor_prompt(self, obs: Dict[str, Any]) -> Dict[str, Any]:
        """Build executor prompt using SvaV3's prompt building functionality.

        Args:
            obs: BrowserGym observation dictionary

        Returns:
            Dictionary containing:
            - prompt: rendered prompt string
            - images: dictionary of images for the prompt
            - messages: formatted messages for model input
            - prompt_type: 'executor'
        """
        variables = self._prepare_prompt_variables(obs)

        if self.agent_version == "sva_v3":
            prompt, images = prompts_v3.render(**variables, block="executor")
        elif self.agent_version == "sva_v4":
            prompt, images = prompts_v4.render(**variables)
        else:
            raise ValueError(f"Unsupported agent verion: {self.agent_version}")

        # Convert to messages format
        messages = prompt_to_messages(prompt, images=images)

        # Process messages to handle nested image URL keys
        processed_messages = self._process_image_entries_in_messages(messages)

        return processed_messages

    def build_reward_model_prompt(self, obs: Dict[str, Any]) -> Dict[str, Any]:
        """Build reward model prompt using SvaV3's prompt building functionality.

        Args:
            obs: BrowserGym observation dictionary

        Returns:
            Dictionary containing:
            - prompt: rendered prompt string
            - images: dictionary of images for the prompt
            - messages: formatted messages for model input
            - prompt_type: 'reward_model'
        """
        variables = self._prepare_prompt_variables(obs)

        # Use SvaV3's prompt rendering to create the reward model prompt
        prompt, images = prompts_v3.render(**variables, block="reward_model")

        # Convert to messages format
        messages = prompt_to_messages(prompt, images=images)

        # Process messages to handle nested image URL keys
        processed_messages = self._process_image_entries_in_messages(messages)

        return processed_messages


def _kill_process_tree(pid):
    """Kill a process and all its children recursively."""
    try:
        parent = psutil.Process(pid)
        children = parent.children(recursive=True)
        
        # Kill children first
        for child in children:
            try:
                child.kill()
            except psutil.NoSuchProcess:
                pass
        
        # Kill parent
        try:
            parent.kill()
        except psutil.NoSuchProcess:
            pass
            
        # Wait for processes to terminate
        gone, alive = psutil.wait_procs(children + [parent], timeout=3)
        
        # Force kill any remaining processes
        for proc in alive:
            try:
                proc.kill()
            except psutil.NoSuchProcess:
                pass
                
    except psutil.NoSuchProcess:
        pass  # Process already dead
    except Exception as e:
        logger.warning(f"Error killing process tree {pid}: {e}")


def _subtask_worker_process(seed: int, env_kwargs: Dict[str, Any], input_queue, output_queue):
    """Worker process that runs the actual SubtaskWorker."""
    try:
        # Create the actual worker instance in this process
        worker = _SubtaskWorkerImpl(seed, env_kwargs)
        
        while True:
            try:
                # Get command from input queue
                command = input_queue.get(timeout=1.0)
                
                if command is None:  # Shutdown signal
                    break
                    
                method_name, args, kwargs = command
                
                # Execute the method
                if method_name == 'reset':
                    result = worker.reset(*args, **kwargs)
                elif method_name == 'step':
                    result = worker.step(*args, **kwargs)
                elif method_name == 'close':
                    worker.close()
                    result = None
                else:
                    raise ValueError(f"Unknown method: {method_name}")
                
                # Send result back
                output_queue.put(('success', result))
                
                if method_name == 'close':
                    break
                    
            except queue.Empty:
                continue  # Check for new commands
            except Exception as e:
                # Send error back
                output_queue.put(('error', e))
                
    except Exception as e:
        logger.error(f"Worker process failed to start: {e}")
        output_queue.put(('error', e))
    finally:
        try:
            worker.close()
        except:
            pass


class _SubtaskWorkerImpl:
    """Internal implementation of SubtaskWorker that runs in a separate process."""

    def __init__(self, seed: int, env_kwargs: Dict[str, Any]):
        if not DIGITAL_AGENT_AVAILABLE:
            raise ImportError(
                "Digital agent components are required for subtask environment"
            )

        self.seed = seed
        self.env_kwargs = env_kwargs
        self.env = None
        self.server_handler = None
        self.current_env_name = None
        self._rng = np.random.RandomState(seed)
        
        # Store last observation and info for None action handling
        self.last_obs = None
        self.last_info = None

        # Default viewport configuration
        self.viewport_config = {
            "width": env_kwargs.get("viewport_width", 1280),
            "height": env_kwargs.get("viewport_height", 720),
        }

    def _setup_environment(self, env_name: str) -> gym.Env:
        """Setup a subtask environment with proper server handling."""
        kwargs = {
            "evaluate_reward_on_terminal_msgs": True,
            "headless": self.env_kwargs.get("headless", True),
            "viewport": self.viewport_config,
            "ignore_html_observations": True,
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
                    viewport_width=self.viewport_config["width"],
                    viewport_height=self.viewport_config["height"],
                    debugging_port=port,
                )
                self.server_handler.setup_webreplay_server(
                    run_headless=self.env_kwargs.get("headless", True)
                )
                kwargs["cdp_port"] = port
                kwargs["connect_via_cdp"] = True

            elif "subtaskbench.static" in env_name:
                self.server_handler = StaticWebAppServerSessionHandler(
                    env_name.replace("browsergym/subtaskbench.", ""),
                    self.env_kwargs.get("static_port", 3000),
                )
                self.server_handler.setup_static_server(
                    run_headless=self.env_kwargs.get("headless", True)
                )
                kwargs["connect_via_cdp"] = False

            # Create the environment
            env = env_utils.make(env_name, **kwargs)

            # Setup action mapping
            action_set = HighLevelActionSet(
                subsets=self.env_kwargs.get(
                    "action_subsets", ["chat", "infeas", "coord"]
                ),
                strict=False,
                multiaction=self.env_kwargs.get("allow_multiple_actions", False),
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

    def reset(self, env_name: str) -> Tuple[Any, Dict[str, Any]]:
        """Reset the environment with a specific subtask environment."""
        # Clean up previous environment if different
        self._cleanup_current_env()

        # Setup new environment
        self.env = self._setup_environment(env_name)
        self.current_env_name = env_name

        # Reset the environment
        obs, info = self.env.reset()

        # Return observation (raw or text) and enhanced info
        info = dict(info or {})
        info["goal"] = obs.get("goal", "")
        info["env_name"] = env_name
        info["won"] = False

        # Store last obs and info
        self.last_obs = obs
        self.last_info = info

        # Return raw observation
        return obs, info

    def step(self, action: str) -> Tuple[Any, float, bool, Dict[str, Any]]:
        """Execute a step in the environment without timeout (timeout handled at process level)."""
        if self.env is None:
            raise RuntimeError("Environment not initialized. Call reset() first.")

        if action is None:
            print(f'Got None action for {self.current_env_name}, returning last obs/info')
            # Return the last observation and info when action is None (usually invalid action parsed)
            if self.last_obs is not None and self.last_info is not None:
                return self.last_obs, 0.0, False, self.last_info
            else:
                raise RuntimeError("No previous observation available for None action")
        
        try:
            # Execute env.step() - timeout is handled at the process level
            obs, reward, terminated, truncated, info = self.env.step(action)
            
        except Exception as e:
            logger.error(f"Error during environment step: {e}")
            # Clean up environment since it's likely in a bad state
            self._cleanup_current_env()
            raise
        
        done = terminated or truncated

        # Process info
        info = dict(info or {})
        info["terminated"] = terminated
        info["truncated"] = truncated
        info["env_name"] = self.current_env_name
        
        # Normalize reward - subtask environments typically return 0 or 1
        if reward > 0:
            info["won"] = True
            reward = 10.0  # Scale up for consistency with other envs
        else:
            info["won"] = False
            reward = 0.0
        
        # Store last obs and info for potential None action handling
        self.last_obs = obs
        self.last_info = info

        # Return raw observation
        return obs, reward, done, info

    def _cleanup_current_env(self):
        """Clean up current environment and server handler."""
        if self.server_handler:
            try:
                self.server_handler.cleanup()
            except Exception as e:
                logger.warning(f"Error server_handler.cleanup(): {e}")

            self.server_handler = None

        if self.env:
            try:
                self.env.close()
            except Exception as e:
                logger.warning(f"Error env.close(): {e}")
            self.env = None

        self.current_env_name = None
        # Clear last obs/info when cleaning up
        self.last_obs = None
        self.last_info = None

    def close(self):
        """Close the worker and clean up resources."""
        self._cleanup_current_env()


@ray.remote(num_cpus=1)
class SubtaskWorker:
    """Ray remote actor for subtask environments with process-based timeout handling."""

    def __init__(self, seed: int, env_kwargs: Dict[str, Any]):
        self.seed = seed
        self.env_kwargs = env_kwargs
        self.process = None
        self.input_queue = None
        self.output_queue = None
        self.timeout_seconds = env_kwargs.get("timeout_seconds", 60)  # Default 1 minute timeout
        self.is_bad_worker = False  # Track if this worker has timed out
        self.last_results = {}  # Store last results for each method when worker is bad

    def is_bad_worker(self):
        return self.is_bad_worker
        
    def _start_worker_process(self):
        """Start the worker process with input/output queues."""
        if self.process is not None and self.process.is_alive():
            return  # Process already running
            
        # Create multiprocessing queues
        self.input_queue = multiprocessing.Queue()
        self.output_queue = multiprocessing.Queue()
        
        # Start the worker process
        self.process = multiprocessing.Process(
            target=_subtask_worker_process,
            args=(self.seed, self.env_kwargs, self.input_queue, self.output_queue)
        )
        self.process.start()
        
    def _call_worker_method(self, method_name: str, *args, **kwargs):
        """Call a method on the worker process with timeout handling."""
        # If worker is bad, directly return previous results without calling input_queue
        if self.is_bad_worker:
            logger.warning(f"Worker is marked as bad, returning previous result for {method_name}")
            if method_name in self.last_results:
                return self.last_results[method_name]
            else:
                # Return default values if no previous result exists
                if method_name == 'reset':
                    # Return empty observation and info for reset
                    return DUMMY_OBS, {'env_name': '', 'goal': '', 'won': False}
                elif method_name == 'step':
                    # Return empty observation, zero reward, done=True, and info
                    return DUMMY_OBS, 0.0, True, {'env_name': '', 'terminated': True, 'truncated': False, 'won': False}
                elif method_name == 'close':
                    return None
                else:
                    raise RuntimeError(f"Bad worker has no previous result for method: {method_name}")
        
        self._start_worker_process()
        
        try:
            # Send command to worker process
            self.input_queue.put((method_name, args, kwargs))
            
            # Wait for result with timeout
            try:
                status, result = self.output_queue.get(timeout=self.timeout_seconds)
                import random
                if random.random() > 0.7:
                    raise ValueError("test dummy")
                if status == 'error':
                    # If it's an exception, re-raise it
                    if isinstance(result, Exception):
                        raise result
                    else:
                        raise RuntimeError(f"Worker process error: {result}")
                
                # Store successful result for potential future use
                self.last_results[method_name] = result
                return result
                
            except Exception as e:
                # Timeout occurred - mark worker as bad and kill the process
                print(f'Subtask worker call method error: {e}')
                self.is_bad_worker = True  # Mark this worker as bad
                self._kill_worker_process()
                
                # Return last known result if available
                if method_name in self.last_results:
                    return self.last_results[method_name]
                else:
                    # Return default values if no previous result exists
                    if method_name == 'reset':
                        # Return empty observation and info for reset
                        return DUMMY_OBS, {'env_name': '', 'goal': '', 'won': False}
                    elif method_name == 'step':
                        # Return empty observation, zero reward, done=True, and info
                        return DUMMY_OBS, 0.0, True, {'env_name': '', 'terminated': True, 'truncated': False, 'won': False}
                    elif method_name == 'close':
                        return None
                    else:
                        raise RuntimeError(f"Bad worker has no previous result for method: {method_name}")
                
        except Exception as e:
            # Kill process on any error to ensure clean state
            self._kill_worker_process()
            raise
    
    def _kill_worker_process(self):
        """Kill the worker process and all its children."""
        if self.process is not None:
            try:
                if self.process.is_alive():
                    # Kill the process tree (including all subprocesses)
                    _kill_process_tree(self.process.pid)
                    
                    # Wait briefly for process to die
                    self.process.join(timeout=3.0)
                    
                    # Force terminate if still alive
                    if self.process.is_alive():
                        self.process.terminate()
                        self.process.join(timeout=2.0)
                    
                    # Force kill if still alive
                    if self.process.is_alive():
                        self.process.kill()
                        self.process.join()
                        
            except Exception as e:
                logger.warning(f"Error killing worker process: {e}")
            finally:
                self.process = None
                
        # Close queues
        if self.input_queue is not None:
            try:
                self.input_queue.close()
            except:
                pass
            self.input_queue = None
            
        if self.output_queue is not None:
            try:
                self.output_queue.close()
            except:
                pass
            self.output_queue = None

    def reset(self, env_name: str) -> Tuple[Any, Dict[str, Any]]:
        """Reset the environment with a specific subtask environment."""
        return self._call_worker_method('reset', env_name)

    def step(self, action: str) -> Tuple[Any, float, bool, Dict[str, Any]]:
        """Execute a step in the environment with timeout protection."""
        return self._call_worker_method('step', action)

    def close(self):
        """Close the worker and clean up resources."""
        try:
            # Try to close gracefully first
            if self.process is not None and self.process.is_alive():
                self._call_worker_method('close')
        except:
            pass  # Ignore errors during graceful close
        finally:
            # Always kill the process to ensure cleanup
            self._kill_worker_process()


class SubtaskMultiProcessEnv(gym.Env):
    """A vectorized Ray-based wrapper for subtask environments."""

    def __init__(
        self,
        seed: int = 0,
        is_train: bool = True,
        env_kwargs: Dict[str, Any] = None,
        env_names: List[str] = None,
        agent_version: str = "sva_v3",
        plot_coordinates: bool = False,
        placement_groups: List = None,
    ):
        super().__init__()

        if not DIGITAL_AGENT_AVAILABLE:
            raise ImportError(
                "Digital agent components are required for subtask environment"
            )

        # Initialize Ray if not already initialized
        if not ray.is_initialized():
            ray.init()

        self.agent_version = agent_version
        self.plot_coordinates = plot_coordinates
        self.env_num = len(env_names)
        self._placement_groups = placement_groups

        assert len(self._placement_groups) == self.env_num, f"Expected {self.env_num} placement groups, got {len(self._placement_groups)}"

        self.is_train = is_train
        self._rng = np.random.RandomState(seed)

        # Default environment kwargs
        self._env_kwargs = (
            env_kwargs
            if env_kwargs is not None
            else {
                "headless": True,
                "viewport_width": 1280,
                "viewport_height": 720,
                "action_subsets": ["chat", "infeas", "coord"],
                "allow_multiple_actions": False,
            }
        )

        # Initialize workers with round-robin placement group assignment
        self._workers = []
        try:
            for i in range(self.env_num):
                # Assign workers to placement groups with 1-to-1 mapping
                placement_group = self._placement_groups[i]
                
                worker = SubtaskWorker.options(
                    placement_group=placement_group,
                    placement_group_bundle_index=0
                ).remote(seed + i, self._env_kwargs)
                self._workers.append(worker)                
        except Exception as e:
            logger.error(f"Failed to create workers: {e}")
            # Clean up any created workers
            for worker in self._workers:
                try:
                    ray.kill(worker)
                except:
                    pass
            # Note: Placement groups are managed by the trainer, not cleaned up here
            raise

        # Initialize prompt builders - one per environment
        self.prompt_builders = []
        for i in range(self.env_num):
            prompt_builder = SubtaskPromptBuilder(
                agent_version=self.agent_version, 
                plot_coordinates=self.plot_coordinates
            )
            self.prompt_builders.append(prompt_builder)

        # Use provided env_names or empty list
        self.available_envs = env_names
        self.env_indices = list(range(len(self.available_envs)))

        logger.info(
            f"SubtaskMultiProcessEnv initialized with {len(self.env_indices)} environments"
        )

    def reset(self) -> Tuple[List[Any], List[Dict[str, Any]]]:
        """Reset all environments with randomly selected subtask environments.

        Returns:
            Tuple containing:
            - List of observations (raw dicts or prompt dicts depending on use_prompt_observations setting)
            - List of info dictionaries

        When use_prompt_observations=True, observations are dictionaries with keys like:
        - 'executor': {'prompt': str, 'images': dict, 'messages': list}
        - 'reward_model': {'prompt': str, 'images': dict, 'messages': list}
        """
        # Select random environments for each worker group
        selected_envs = []
        for i in range(self.env_num):
            env_idx = i # self._rng.choice(self.env_indices)
            env_name = self.available_envs[env_idx]
            selected_envs.append(env_name)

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

        # Reset prompt builders with goals from observations
        goals = []
        for obs in obs_list:
            goal = obs.get("goal", "") if isinstance(obs, dict) else ""
            goals.append(goal)
        self.reset_prompt_builders(goals)

        return obs_list, info_list

    def step(
        self, actions: List[str]
    ) -> Tuple[List[Any], List[float], List[bool], List[Dict[str, Any]]]:
        """Execute actions in all environments.

        Args:
            actions: List of action strings to execute

        Returns:
            Tuple containing:
            - List of observations (raw dicts or prompt dicts depending on use_prompt_observations setting)
            - List of rewards
            - List of done flags
            - List of info dictionaries

        When use_prompt_observations=True, observations are dictionaries with keys like:
        - 'executor': {'prompt': str, 'images': dict, 'messages': list}
        - 'reward_model': {'prompt': str, 'images': dict, 'messages': list}
        """
        if len(actions) != self.env_num:
            raise ValueError(
                f"Expected {self.env_num} actions, got {len(actions)}"
            )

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

    def build_executor_prompts(self, obs_list: List[Any]) -> List[Dict[str, Any]]:
        """Build executor prompts for all environments using their individual prompt builders.

        Args:
            obs_list: List of observations from all environments

        Returns:
            List of prompt dictionaries, one per environment
        """
        if len(obs_list) != self.env_num:
            raise ValueError(
                f"Expected {self.env_num} observations, got {len(obs_list)}"
            )

        def build_prompt(i, obs):
            return self.prompt_builders[i].build_executor_prompt(obs)

        # Use ThreadPoolExecutor with 64 threads to parallelize prompt building
        with ThreadPoolExecutor(max_workers=64) as executor:
            futures = [executor.submit(build_prompt, i, obs) for i, obs in enumerate(obs_list)]
            prompts = [future.result() for future in futures]

        return prompts

    def build_reward_model_prompts(self, obs_list: List[Any]) -> List[Dict[str, Any]]:
        """Build reward model prompts for all environments using their individual prompt builders.

        Args:
            obs_list: List of observations from all environments

        Returns:
            List of prompt dictionaries, one per environment
        """
        if len(obs_list) != self.env_num:
            raise ValueError(
                f"Expected {self.env_num} observations, got {len(obs_list)}"
            )

        prompts = []
        for i, obs in enumerate(obs_list):
            prompt_dict = self.prompt_builders[i].build_reward_model_prompt(obs)
            prompts.append(prompt_dict)

        return prompts

    def update_prompt_builders_history(
        self, thinking_list: List[str], action_list: List[str]
    ):
        """Update the response history for all prompt builders.

        Args:
            thinking_list: List of thinking/reasoning responses from the model
            action_list: List of actions taken by each environment
        """
        if (
            len(thinking_list) != self.env_num
            or len(action_list) != self.env_num
        ):
            raise ValueError(
                f"Expected {self.env_num} thinking and action entries"
            )

        for i, (thinking, action) in enumerate(zip(thinking_list, action_list)):
            self.prompt_builders[i].update_response_history(thinking, action)

    def reset_prompt_builders(self, goals: List[str] = None):
        """Reset all prompt builders for new episodes.

        Args:
            goals: Optional list of goals for each environment
        """
        if goals is not None and len(goals) != self.env_num:
            raise ValueError(f"Expected {self.env_num} goals, got {len(goals)}")

        for i, prompt_builder in enumerate(self.prompt_builders):
            goal = goals[i] if goals is not None else None
            prompt_builder.reset(goal=goal)

    def close(self, forced=False):
        """Close all workers and clean up resources.
        
        Args:
            forced (bool): If True, directly kill Ray workers without waiting for graceful shutdown.
        """
        forced = False
        if forced:
            # Forced close: directly kill all Ray actors without waiting
            logger.info("Forced close: directly killing all Ray workers")
            for worker in self._workers:
                try:
                    ray.kill(worker)
                except Exception as e:
                    logger.warning(f"Error killing Ray worker: {e}")
        else:
            # Graceful close: wait for workers to close properly
            close_futures = []
            for worker in self._workers:
                future = worker.close.remote()
                close_futures.append(future)

            try:
                # Wait for all workers to close with a timeout
                ray.get(close_futures, timeout=30.0)
            except Exception as e:
                logger.warning(f"Error during graceful close, killing workers: {e}")
                for worker in self._workers:
                    try:
                        ray.kill(worker)
                    except Exception as e:
                        logger.warning(f"Error killing Ray worker: {e}")
            else:
                # Graceful close successful, still kill actors to ensure cleanup
                for worker in self._workers:
                    try:
                        ray.kill(worker)
                    except Exception as e:
                        logger.warning(f"Error killing Ray worker after graceful close: {e}")


def build_subtask_envs(
    seed: int = 0,
    is_train: bool = True,
    env_kwargs: Dict[str, Any] = None,
    env_names: List[str] = None,
    agent_version: str = "sva_v3",
    plot_coordinates: bool = False,
    placement_groups: List = None,
) -> SubtaskMultiProcessEnv:
    """Build subtask environments compatible with verl-agent training."""
    return SubtaskMultiProcessEnv(
        seed=seed,
        is_train=is_train,
        env_kwargs=env_kwargs,
        env_names=env_names,
        agent_version=agent_version,
        plot_coordinates=plot_coordinates,
        placement_groups=placement_groups
    )
