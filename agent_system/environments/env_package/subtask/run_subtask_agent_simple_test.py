"""
Simple test for subtask environment random policy (without full environment setup).

This script tests the basic structure and can be used to verify the random policy
logic before attempting full environment initialization.
"""
import random
import time
import logging
from typing import List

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


class MockSubtaskEnv:
    """Mock subtask environment for testing the random policy."""
    
    def __init__(self):
        self.step_count = 0
        self.max_steps = 20
        self.current_task = "Navigate to shopping cart and complete checkout"
        self.rng = random.Random(42)
    
    def reset(self):
        """Reset the mock environment."""
        self.step_count = 0
        obs = f"Welcome! Your task is: {self.current_task}. You are on the homepage."
        info = {
            'goal': self.current_task,
            'available_actions': ['click', 'type', 'scroll', 'key_press', 'hover', 'wait', 'complete'],
            'env_name': 'mock_subtask_env'
        }
        return obs, info
    
    def step(self, action: str):
        """Execute a step in the mock environment."""
        self.step_count += 1
        
        # Simulate different responses based on action
        if 'click' in action.lower():
            obs = f"Clicked on element. Page updated. Current step: {self.step_count}"
            reward = 0.1
        elif 'type' in action.lower():
            obs = f"Typed text into field. Form updated. Current step: {self.step_count}"
            reward = 0.1
        elif 'complete' in action.lower():
            obs = "Task completion attempted!"
            reward = 1.0 if self.rng.random() > 0.7 else 0.0  # 30% success rate
        else:
            obs = f"Performed action: {action}. Current step: {self.step_count}"
            reward = 0.05
        
        # Check if episode is done
        done = self.step_count >= self.max_steps or (reward == 1.0)
        won = reward == 1.0
        
        info = {
            'available_actions': ['click', 'type', 'scroll', 'key_press', 'hover', 'wait', 'complete'],
            'won': won,
            'terminated': done,
            'truncated': self.step_count >= self.max_steps
        }
        
        return obs, reward, done, info


def run_mock_episode(env, policy, max_steps: int = 20):
    """Run a single episode with the mock environment."""
    print("\n" + "="*60)
    print("🎮 Starting mock episode")
    print("="*60)
    
    # Reset environment
    obs, info = env.reset()
    
    print(f"🎯 Goal: {info.get('goal', 'No goal specified')}")
    print(f"🌐 Environment: {info.get('env_name', 'Unknown')}")
    print(f"📝 Initial observation: {obs}")
    
    step_count = 0
    total_reward = 0
    
    while step_count < max_steps:
        # Get available actions
        available_actions = info.get('available_actions', [])
        print(f"\n📋 Step {step_count + 1}")
        print(f"Available actions: {available_actions}")
        
        # Generate action using random policy
        action = policy.forward(obs, available_actions)
        print(f"🎲 Taking random action: {action}")
        
        # Execute action
        obs, reward, done, info = env.step(action)
        
        total_reward += reward
        step_count += 1
        
        print(f"💰 Reward: {reward} (Total: {total_reward:.2f})")
        print(f"📝 New observation: {obs}")
        
        if info.get('won', False):
            print("🎉 Task completed successfully!")
            break
        elif done:
            print("❌ Episode terminated")
            break
            
        # Add small delay to make output readable
        time.sleep(0.2)
    
    print(f"\n📊 Episode Summary:")
    print(f"   Steps taken: {step_count}")
    print(f"   Total reward: {total_reward:.2f}")
    print(f"   Task completed: {'Yes' if info.get('won', False) else 'No'}")
    
    return total_reward, step_count, info.get('won', False)


def test_policy_logic():
    """Test the random policy logic independently."""
    print("🧪 Testing Random Policy Logic")
    print("="*40)
    
    policy = RandomSubtaskPolicy(seed=42)
    
    # Test with different observation/action combinations
    test_cases = [
        ("Welcome to the website", ['click', 'type', 'scroll']),
        ("Please fill out the form", ['type', 'click', 'submit']),
        ("Shopping cart is empty", ['click', 'search', 'navigate']),
        ("Login required", ['type', 'click', 'key_press']),
    ]
    
    for obs, actions in test_cases:
        action = policy.forward(obs, actions)
        print(f"Observation: {obs}")
        print(f"Available: {actions}")
        print(f"Selected: {action}")
        print("-" * 40)
    
    print("✅ Policy logic test completed")


def main():
    """Main function to run the mock test."""
    print("🚀 Starting Subtask Environment Mock Test")
    print("="*50)
    
    # Test policy logic first
    test_policy_logic()
    
    # Create mock environment and policy
    env = MockSubtaskEnv()
    policy = RandomSubtaskPolicy(seed=42)
    print("🎲 Mock environment and random policy initialized")
    
    # Run multiple episodes
    num_episodes = 3
    results = []
    
    for episode in range(num_episodes):
        print(f"\n🎬 Episode {episode + 1}/{num_episodes}")
        try:
            reward, steps, won = run_mock_episode(env, policy, max_steps=15)
            results.append((reward, steps, won))
        except Exception as e:
            print(f"❌ Episode {episode + 1} failed: {e}")
            logger.error(f"Episode error: {e}")
            continue
    
    # Summary
    print("\n" + "="*50)
    print("📈 FINAL RESULTS")
    print("="*50)
    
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
            print(f"  Episode {i+1}: {reward:.2f} reward, {steps} steps, {status}")
        
        print("\n✅ Mock test completed successfully!")
        print("This indicates the random policy structure is working correctly.")
        print("\nTo test with real subtask environments:")
        print("1. Ensure digital-agent dependencies are installed")
        print("2. Fix any protobuf version conflicts")
        print("3. Use the full run_subtask_agent_random.py script")
    else:
        print("❌ No episodes completed successfully")


if __name__ == '__main__':
    main()