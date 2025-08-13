"""
Test the subtask environment with a random policy.

This script runs the subtask environment with random actions to test
the environment setup without requiring model training.
"""
import random
import time
import logging
import sys
import os
from typing import List, Dict, Any

# Add the repo root to the path for imports
repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../../../..'))
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)

# Add digital-agent to the path for trajectory collection utilities
digital_agent_root = os.path.join(repo_root, 'digital-agent')
if digital_agent_root not in sys.path:
    sys.path.insert(0, digital_agent_root)

try:
    from rich import print
    from rich.markup import escape
    RICH_AVAILABLE = True
except ImportError:
    RICH_AVAILABLE = False
    def print(*args, **kwargs):
        __builtins__['print'](*args, **kwargs)
    def escape(text):
        return text

from agent_system.environments.env_package.subtask.envs import build_subtask_envs

try:
    from orby.trajectory_collector.utils import record_utils
    from fm import action_data_pb2
    TRAJECTORY_UTILS_AVAILABLE = True
except ImportError as e:
    TRAJECTORY_UTILS_AVAILABLE = False
    trajectory_import_error = e

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def truncate_field(value: Any, max_length: int = 200) -> str:
    """Truncate long fields for printing."""
    if isinstance(value, bytes):
        truncated = value[:max_length//4] if len(value) > max_length//4 else value
        return f"<bytes: {len(value)} bytes, showing first {len(truncated)}: {truncated!r}>"
    elif isinstance(value, (list, tuple)):
        if len(value) > 5:  # Show only first 5 items for long lists
            items_str = ", ".join(str(item)[:50] for item in value[:5])
            return f"<{type(value).__name__}: {len(value)} items, showing first 5: [{items_str}, ...]>"
        else:
            items_str = ", ".join(str(item)[:50] for item in value)
            return f"<{type(value).__name__}: {len(value)} items: [{items_str}]>"
    elif isinstance(value, str) and len(value) > max_length:
        return f"<string: {len(value)} chars: {value[:max_length]!r}...>"
    elif hasattr(value, '__dict__'):
        # For objects with attributes, show type and first few attributes
        attrs = list(vars(value).keys())[:3]
        return f"<{type(value).__name__} object with {len(vars(value))} attributes: {attrs}...>"
    else:
        return str(value)


def build_and_print_action_data_from_obs_list(obs_list, action_string: str, before_state=None, reward: float = 0.0, done: bool = False, title_prefix: str = "Action Data"):
    """Build and print action_data for all observations in obs_list."""
    if not TRAJECTORY_UTILS_AVAILABLE or not obs_list:
        return before_state
    
    updated_before_state = before_state
    
    for i, obs in enumerate(obs_list):
        if isinstance(obs, dict):
            try:
                # Create after_state from the raw observation
                after_state = record_utils.record_web_state_from_browser_gym_observation(
                    observation=obs,
                    reward=reward,
                    terminated=done,
                    truncated=False  # Assume not truncated for simplicity
                )
                
                # Create a simple agent state (empty since we don't have LLM interactions)
                agent_state = action_data_pb2.AgentState()
                
                # Build action_data
                action_data = record_utils.record_action_data_from_browser_gym_interaction(
                    domain=obs.get('url', 'localhost').split('/')[2] if 'url' in obs else "localhost",
                    action_string=action_string,
                    after_state=after_state,
                    before_state=before_state if i == 0 else None,  # Only use before_state for first obs
                    agent_state=agent_state
                )
                
                # Print action_data fields
                print_action_data_fields(action_data, f"{title_prefix} - Obs[{i}]")
                
                # Update before_state for next iteration (use first obs)
                if i == 0:
                    updated_before_state = after_state
                    
            except Exception as e:
                print(f"⚠️  Could not build action_data for obs[{i}]: {e}")
                logger.debug(f"Action data error for obs[{i}]: {e}", exc_info=True)
    
    return updated_before_state


def print_obs_list(obs_list, title: str = "Observations"):
    """Print all observations with their keys and basic info."""
    print(f"📝 {title}: {len(obs_list)} total")
    for i, obs in enumerate(obs_list):
        if isinstance(obs, dict):
            print(f"📝 Obs[{i}] keys: {list(obs.keys())}")
            # Show goal if available
            if 'goal' in obs:
                print(f"📝 Obs[{i}] goal: {obs['goal']}")
            # Show URL if available
            if 'url' in obs:
                print(f"📝 Obs[{i}] URL: {obs['url']}")
        else:
            print(f"📝 Obs[{i}] type: {type(obs)}")


def print_webstate_fields(web_state, title: str = "WebState"):
    """Print WebState fields with truncation for large data."""
    print(f"\n📋 {title}")
    print("=" * 50)
    
    # WebState fields based on the proto definition:
    # string fingerprint, string url, string html, Viewport viewport, 
    # Element root_element, BrowserGymObservation browser_gym_observation
    
    try:
        print(f"  fingerprint: {web_state.fingerprint}")
        print(f"  url: {web_state.url}")
        
        # Truncate HTML content
        html_content = web_state.html if web_state.html else ""
        if len(html_content) > 200:
            print(f"  html: <string: {len(html_content)} chars: {html_content[:200]!r}...>")
        else:
            print(f"  html: {html_content!r}")
        
        # Handle viewport (contains screenshot)
        if web_state.viewport.ByteSize() > 0:
            print(f"  viewport:")
            if web_state.viewport.screenshot.ByteSize() > 0:
                screenshot_size = len(web_state.viewport.screenshot.content)
                print(f"    screenshot: <DocumentBlob: {screenshot_size} bytes, mime_type: {web_state.viewport.screenshot.mime_type}>")
            else:
                print(f"    screenshot: <empty>")
            
            if web_state.viewport.viewport_rect.ByteSize() > 0:
                rect = web_state.viewport.viewport_rect
                print(f"    viewport_rect: x={rect.x}, y={rect.y}, width={rect.width}, height={rect.height}")
            else:
                print(f"    viewport_rect: <empty>")
        else:
            print(f"  viewport: <empty protobuf message>")
        
        # Handle root_element
        if web_state.root_element.ByteSize() > 0:
            print(f"  root_element: <Element object with {len(web_state.root_element.ListFields())} fields>")
        else:
            print(f"  root_element: <empty protobuf message>")
        
        # Handle BrowserGymObservation
        if web_state.browser_gym_observation.ByteSize() > 0:
            obs = web_state.browser_gym_observation
            print(f"  browser_gym_observation:")
            print(f"    reward: {obs.reward}")
            print(f"    terminated: {obs.terminated}")
            print(f"    truncated: {obs.truncated}")
            print(f"    chat_messages: {len(obs.chat_messages)} messages")
            print(f"    legacy_goal: {obs.legacy_goal[:100]}{'...' if len(obs.legacy_goal) > 100 else ''}")
            print(f"    goals: {len(obs.goals)} goal objects")
            print(f"    open_pages_urls: {len(obs.open_pages_urls)} URLs")
            print(f"    active_page_index: {obs.active_page_index}")
            
            # Truncate DOM and axtree (these are JSON strings)
            dom_len = len(obs.dom) if obs.dom else 0
            print(f"    dom: <string: {dom_len} chars>")
            
            axtree_len = len(obs.axtree) if obs.axtree else 0
            print(f"    axtree: <string: {axtree_len} chars>")
            
            extra_props_len = len(obs.extra_element_properties) if obs.extra_element_properties else 0
            print(f"    extra_element_properties: <string: {extra_props_len} chars>")
            
            print(f"    focused_element_bid: {obs.focused_element_bid}")
            print(f"    last_action: {obs.last_action}")
            print(f"    last_action_error: {obs.last_action_error}")
            
            if obs.elapsed_time.ByteSize() > 0:
                print(f"    elapsed_time: {obs.elapsed_time.seconds}s")
            else:
                print(f"    elapsed_time: <empty>")
        else:
            print(f"  browser_gym_observation: <empty protobuf message>")
            
    except Exception as e:
        print(f"  Error accessing WebState fields: {e}")
    
    print("=" * 50)


def print_action_data_fields(action_data, title: str = "Action Data"):
    """Print action_data fields with truncation for large data."""
    print(f"\n📋 {title}")
    print("=" * 50)
    
    # Get all field names from the protobuf message
    field_names = [field.name for field in action_data.DESCRIPTOR.fields]
    
    for field_name in field_names:
        # Skip WebState fields - they'll be printed separately with detailed info
        if field_name in ['before_state', 'after_state']:
            continue
            
        try:
            value = getattr(action_data, field_name)
            # Check if field has any content
            if hasattr(value, 'ByteSize') and value.ByteSize() == 0:
                print(f"  {field_name}: <empty protobuf message>")
            elif value is None or (hasattr(value, '__len__') and len(value) == 0):
                print(f"  {field_name}: <empty>")
            else:
                truncated_value = truncate_field(value)
                print(f"  {field_name}: {truncated_value}")
        except Exception as e:
            print(f"  {field_name}: <error accessing field: {e}>")
    
    # Print detailed WebState information for before_state and after_state
    if hasattr(action_data, 'before_state') and action_data.before_state.ByteSize() > 0:
        print_webstate_fields(action_data.before_state, "Before State (WebState)")
    
    if hasattr(action_data, 'after_state') and action_data.after_state.ByteSize() > 0:
        print_webstate_fields(action_data.after_state, "After State (WebState)")
    
    print("=" * 50)


class RandomSubtaskPolicy:
    """A simple random policy for subtask environments."""
    
    def __init__(self, seed: int = 42):
        self.rng = random.Random(seed)
        # Common actions for web-based subtask environments
        self.action_templates = [
            'click("Submit")',
            'click("Next")',
            'click("Search")',
            'click("Login")',
            'click("Add to Cart")',
            'type(text="test")',
            'type(text="example")',
            'type(text="user@example.com")',
            'type(text="password123")',
            'scroll(coord=[640, 360], direction="down")',
            'scroll(coord=[640, 360], direction="up")',
            'key("Enter")',
            'key("Tab")',
            'key("Escape")',
            'wait()',
            'complete()',
        ]
    
    def forward(self, observation: str, available_actions: List[str]) -> str:
        """Generate a random action based on the observation and available actions."""
        # For subtask environments, we'll use a mix of template actions and simple commands
        action_pool = self.action_templates.copy()
        
        # Add simple action names from available_actions if they exist
        for action in available_actions:
            if action in ['click', 'type', 'scroll', 'key_press', 'hover', 'wait', 'complete']:
                action_pool.append(action)
        
        # Select a random action
        selected_action = self.rng.choice(action_pool)
        
        # If it's a simple action name, convert to a basic template
        if selected_action in available_actions and '(' not in selected_action:
            if selected_action == 'click':
                selected_action = 'click("Submit")'
            elif selected_action == 'type':
                selected_action = 'type(text="test")'
            elif selected_action == 'scroll':
                selected_action = 'scroll(coord=[640, 360], direction="down")'
            elif selected_action == 'key_press':
                selected_action = 'key("Enter")'
        
        return selected_action


def run_single_episode(env, policy, max_steps: int = 50):
    """Run a single episode with the random policy."""
    print("\n" + "="*80)
    print("🎮 Starting new episode")
    print("="*80)
    
    if not TRAJECTORY_UTILS_AVAILABLE:
        print(f"⚠️  Trajectory utilities not available: {trajectory_import_error}")
        print("   Action data building will be skipped.")
    
    # Reset environment
    obs_list, info_list = env.reset()
    
    # For simplicity, just run the first environment instance
    raw_obs = obs_list[0] if obs_list else {}
    info = info_list[0] if info_list else {}
    
    print(f"🎯 Goal: {info.get('goal', 'No goal specified')}")
    print(f"🌐 Environment: {info.get('env_name', 'Unknown')}")
    
    # Show all raw observations
    print_obs_list(obs_list, "Initial observations")
    
    step_count = 0
    total_reward = 0
    before_state = None
    
    # Try to create initial states and print action_data for all observations
    before_state = build_and_print_action_data_from_obs_list(
        obs_list=obs_list,
        action_string="<initial_state>",
        before_state=None,
        reward=0.0,
        done=False,
        title_prefix="Initial State"
    )
    
    if before_state:
        print(f"✅ Created initial web state from obs for tracking")
    else:
        print(f"⚠️  Could not create initial web state for tracking")
    
    while step_count < max_steps:
        # Get available actions
        available_actions = info.get('available_actions', [])
        print(f"\n📋 Step {step_count + 1}")
        print(f"Available actions: {available_actions}")
        
        # Generate action using random policy (using goal from info as context)
        context = info.get('goal', 'No goal')
        action = policy.forward(context, available_actions)
        print(f"🎲 Taking random action: {escape(action)}")
        
        # Execute action
        try:
            obs_list, reward_list, done_list, info_list = env.step([action] * env.group_n)
            
            # Get raw observation and other data
            raw_obs = obs_list[0] if obs_list else {}
            reward = reward_list[0] if reward_list else 0
            done = done_list[0] if done_list else True
            info = info_list[0] if info_list else {}
            
            total_reward += reward
            step_count += 1
            
            print(f"💰 Reward: {reward} (Total: {total_reward})")
            
            # Show all raw observations after step
            print_obs_list(obs_list, f"Observations after step {step_count}")
            
            # Try to build action_data from all raw observations
            before_state = build_and_print_action_data_from_obs_list(
                obs_list=obs_list,
                action_string=action,
                before_state=before_state,
                reward=reward,
                done=done,
                title_prefix=f"Action Data for Step {step_count}"
            )
            
            if info.get('won', False):
                print("🎉 Task completed successfully!")
                break
            elif done:
                print("❌ Episode terminated")
                break
                
            # Add small delay to make output readable
            time.sleep(0.5)
            
        except Exception as e:
            print(f"❌ Error during step: {e}")
            logger.error(f"Step error: {e}")
            break
    
    print(f"\n📊 Episode Summary:")
    print(f"   Steps taken: {step_count}")
    print(f"   Total reward: {total_reward}")
    print(f"   Task completed: {'Yes' if info.get('won', False) else 'No'}")
    
    return total_reward, step_count, info.get('won', False)


def main():
    """Main function to run the random policy test."""
    print("🚀 Starting Subtask Environment Random Policy Test")
    print("="*80)
    
    # Environment configuration
    env_config = {
        'headless': True,  # Set to False to see browser (if display available)
        'viewport_width': 1280,
        'viewport_height': 720,
        'action_subsets': ["chat", "infeas", "coord"],
        'allow_multiple_actions': False
    }

    group_n = 2
    
    # Build environment with 1 worker for simplicity
    try:
        env = build_subtask_envs(
            seed=42,
            env_num=1,
            group_n=group_n,
            is_train=False,  # Use evaluation mode for fewer environments
            env_kwargs=env_config
        )
        print("✅ Environment created successfully")
        
        # Create random policy
        policy = RandomSubtaskPolicy(seed=42)
        print("🎲 Random policy initialized")
        
        # Run multiple episodes
        num_episodes = 3
        results = []
        
        for episode in range(num_episodes):
            print(f"\n🎬 Episode {episode + 1}/{num_episodes}")
            try:
                reward, steps, won = run_single_episode(env, policy, max_steps=20)
                results.append((reward, steps, won))
            except Exception as e:
                print(f"❌ Episode {episode + 1} failed: {e}")
                logger.error(f"Episode error: {e}")
                continue
        
        # Summary
        print("\n" + "="*80)
        print("📈 FINAL RESULTS")
        print("="*80)
        
        if results:
            total_rewards = [r[0] for r in results]
            total_steps = [r[1] for r in results]
            wins = [r[2] for r in results]
            
            print(f"Episodes completed: {len(results)}")
            print(f"Average reward: {sum(total_rewards) / len(total_rewards):.2f}")
            print(f"Average steps: {sum(total_steps) / len(total_steps):.1f}")
            print(f"Success rate: {sum(wins)} / {len(results)} ({100 * sum(wins) / len(results):.1f}%)")
            
            for i, (reward, steps, won) in enumerate(results):
                status = "✅ Won" if won else "❌ Lost"
                print(f"  Episode {i+1}: {reward:.1f} reward, {steps} steps, {status}")
        else:
            print("❌ No episodes completed successfully")
            
    except ImportError as e:
        print(f"❌ Missing dependencies: {e}")
        print("Please ensure digital-agent components are installed:")
        print("  1. cd digital-agent/")
        print("  2. pip install -r requirements.txt")
        print("  3. . scripts/setup_browsergym.sh")
        
    except Exception as e:
        print(f"❌ Environment setup failed: {e}")
        logger.error(f"Setup error: {e}")
        
    finally:
        # Clean up
        try:
            env.close()
            print("🧹 Environment cleaned up")
        except:
            pass


if __name__ == '__main__':
    main()
