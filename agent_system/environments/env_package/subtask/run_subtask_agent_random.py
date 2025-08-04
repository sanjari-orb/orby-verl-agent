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
from typing import List

# Add the repo root to the path for imports
repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../../../..'))
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)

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

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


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
    
    # Reset environment
    obs_list, info_list = env.reset()
    
    # For simplicity, just run the first environment instance
    obs = obs_list[0] if obs_list else ""
    info = info_list[0] if info_list else {}
    
    print(f"🎯 Goal: {info.get('goal', 'No goal specified')}")
    print(f"🌐 Environment: {info.get('env_name', 'Unknown')}")
    print(f"📝 Initial observation: {escape(obs[:200])}{'...' if len(obs) > 200 else ''}")
    
    step_count = 0
    total_reward = 0
    
    while step_count < max_steps:
        # Get available actions
        available_actions = info.get('available_actions', [])
        print(f"\n📋 Step {step_count + 1}")
        print(f"Available actions: {available_actions}")
        
        # Generate action using random policy
        action = policy.forward(obs, available_actions)
        print(f"🎲 Taking random action: {escape(action)}")
        
        # Execute action
        try:
            obs_list, reward_list, done_list, info_list = env.step([action])
            
            obs = obs_list[0] if obs_list else ""
            reward = reward_list[0] if reward_list else 0
            done = done_list[0] if done_list else True
            info = info_list[0] if info_list else {}
            
            total_reward += reward
            step_count += 1
            
            print(f"💰 Reward: {reward} (Total: {total_reward})")
            print(f"📝 New observation: {escape(obs[:200])}{'...' if len(obs) > 200 else ''}")
            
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
        'action_subsets': ['coord', 'click', 'type', 'scroll', 'key'],
        'allow_multiple_actions': False
    }
    
    # Build environment with 1 worker for simplicity
    try:
        env = build_subtask_envs(
            seed=42,
            env_num=1,
            group_n=1,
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