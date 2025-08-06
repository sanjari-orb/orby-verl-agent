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

from typing import List, Tuple
import re
import logging

logger = logging.getLogger(__name__)


def subtask_projection(actions: List[str], admissible_actions: List[List[str]] = None) -> Tuple[List[str], List[int]]:
    """
    Project natural language actions to subtask environment actions.
    
    Args:
        actions: List of action strings from the agent
        admissible_actions: List of admissible actions for each environment (optional)
        
    Returns:
        Tuple of (processed_actions, validity_flags)
        
    Expected action format:
        <think>reasoning about the task...</think><action>click(button)</action>
    """
    processed_actions = []
    valids = []
    
    for i, action_str in enumerate(actions):
        original_str = action_str
        valid = 1
        
        try:
            # Extract thinking and action components
            think_content = _extract_tag_content(action_str, "thinking")
            action_content = _extract_tag_content(action_str, "action")
            
            # Validate format requirements
            if not think_content:
                logger.warning(f"Action {i}: Missing <think> tag")
                valid = 0
                
            if not action_content:
                logger.warning(f"Action {i}: Missing <action> tag")
                valid = 0
                action_content = "wait"  # Default fallback action
            
            # Check for Chinese characters (marking as invalid)
            if re.search(r'[\u4e00-\u9fff]', original_str):
                logger.warning(f"Action {i}: Contains Chinese characters")
                valid = 0
            
            # Process the action content
            processed_action = _process_action_content(action_content)
            
            # Validate against admissible actions if provided
            if admissible_actions and i < len(admissible_actions):
                if not _is_action_admissible(processed_action, admissible_actions[i]):
                    logger.warning(f"Action {i}: Not in admissible actions - {processed_action}")
                    # Don't mark as invalid since subtask environments have flexible action spaces
                    # valid = 0
            
            processed_actions.append(processed_action)
            valids.append(valid)
            
        except Exception as e:
            logger.error(f"Error processing action {i}: {e}")
            processed_actions.append("wait")  # Safe fallback
            valids.append(0)
    
    return processed_actions, valids


def _extract_tag_content(text: str, tag: str) -> str:
    """Extract content between XML-style tags."""
    pattern = f"<{tag}>(.*?)</{tag}>"
    match = re.search(pattern, text, re.DOTALL | re.IGNORECASE)
    if match:
        return match.group(1).strip()
    return ""


def _process_action_content(action_content: str) -> str:
    """Process and normalize action content for subtask environments."""
    if not action_content:
        return "wait"
    
    # Clean up the action string
    action_content = action_content.strip().lower()
    
    # Handle common action patterns and normalize them
    action_mappings = {
        # Click actions
        'click': 'click',
        'tap': 'click', 
        'press': 'click',
        'select': 'click',
        
        # Type actions  
        'type': 'type',
        'input': 'type',
        'enter': 'type',
        'fill': 'type',
        
        # Navigation actions
        'scroll': 'scroll',
        'scroll up': 'scroll(up)',
        'scroll down': 'scroll(down)',
        'page up': 'key_press(Page_Up)',
        'page down': 'key_press(Page_Down)',
        
        # Keyboard actions
        'tab': 'key_press(Tab)',
        'enter': 'key_press(Return)',
        'escape': 'key_press(Escape)',
        'backspace': 'key_press(BackSpace)',
        
        # Other actions
        'hover': 'hover',
        'drag': 'drag_and_drop',
        'wait': 'wait',
        'complete': 'complete',
        'finish': 'complete',
        'done': 'complete'
    }
    
    # Check for direct matches first
    for pattern, mapped_action in action_mappings.items():
        if action_content == pattern or action_content.startswith(pattern):
            return mapped_action
    
    # Handle more complex action patterns
    if 'click' in action_content:
        # Extract click targets if possible
        if '(' in action_content and ')' in action_content:
            return action_content  # Keep as-is if already formatted
        else:
            return 'click'
            
    elif 'type' in action_content or 'input' in action_content:
        # Extract text to type if possible
        if '(' in action_content and ')' in action_content:
            return action_content
        else:
            return 'type'
            
    elif 'scroll' in action_content:
        if 'up' in action_content:
            return 'scroll(up)'
        elif 'down' in action_content:
            return 'scroll(down)'
        else:
            return 'scroll'
    
    # If no pattern matches, return the original content
    # Subtask environments can handle flexible action formats
    return action_content


def _is_action_admissible(action: str, admissible_actions: List[str]) -> bool:
    """Check if an action is in the admissible action list."""
    if not admissible_actions:
        return True  # If no constraints, all actions are admissible
    
    # Extract the base action type for comparison
    base_action = action.split('(')[0].strip()
    
    for admissible in admissible_actions:
        if base_action == admissible or action == admissible:
            return True
        
        # Also check if the base action type matches
        admissible_base = admissible.split('(')[0].strip()
        if base_action == admissible_base:
            return True
    
    return False
