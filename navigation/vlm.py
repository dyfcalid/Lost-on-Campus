import io
import os
import re
import base64
from PIL import Image, ImageDraw, ImageFont
from openai import OpenAI
from navigation.history import HistoryManager
from navigation.utils import sanitize_messages_for_log
from typing import List, Dict, Any, Optional
import time
import json
import copy

# ---------------------------------------------------------------------------
# Guided Decoding Regex Patterns for vLLM
# Max 5000 chars for Thought, max 5 actions in Action array
# ---------------------------------------------------------------------------
# Strict CoT mode: Thought must start with "1. Goal Analysis ..." (5-step structured reasoning).
GUIDED_ACTION_COT_REGEX = r'\{"Thought":\s*"1\.?\s*Goal Analysis[:\s][^"]{1,5000}",\s*"Action":\s*\[("[WASDQEX]")(,\s*"[WASDQEX]"){0,4}\]\}'

# Free-form thought (no CoT structure enforced): {"Thought": "...", "Action": [...]}
GUIDED_ACTION_THOUGHT_REGEX = r'\{"Thought":\s*"[^"]{1,5000}",\s*"Action":\s*\[("[WASDQEX]")(,\s*"[WASDQEX]"){0,4}\]\}'

# Simplest mode (no thought at all): {"Action": ["W", "A", ...]}
GUIDED_ACTION_SIMPLE_REGEX = r'\{"Action":\s*\[("[WASDQEX]")(,\s*"[WASDQEX]"){0,4}\]\}'

# Verification response regex: {"Thought": "...", "Decision": "APPROVE|CORRECT", "Action": ["W", "A", ...]}
GUIDED_VERIFY_REGEX = r'\{"Thought":\s*"[^"]{1,5000}",\s*"Decision":\s*"(APPROVE|CORRECT)",\s*"Action":\s*\[("[WASDQEX]")(,\s*"[WASDQEX]"){0,4}\]\}'


# ---------------------------------------------------------------------------
# JSON Schemas for structured output with OpenAI / Gemini providers 
# ---------------------------------------------------------------------------
_ACTION_LETTERS = ["W", "A", "S", "D", "Q", "E", "X"]

ACTION_COT_SCHEMA = {
    "type": "object",
    "properties": {
        "Thought": {"type": "string"},
        "Action": {
            "type": "array",
            "items": {"type": "string", "enum": _ACTION_LETTERS},
        },
    },
    "required": ["Thought", "Action"],
    "additionalProperties": False,
}

ACTION_SIMPLE_SCHEMA = {
    "type": "object",
    "properties": {
        "Action": {
            "type": "array",
            "items": {"type": "string", "enum": _ACTION_LETTERS},
        },
    },
    "required": ["Action"],
    "additionalProperties": False,
}

VERIFY_SCHEMA = {
    "type": "object",
    "properties": {
        "Thought": {"type": "string"},
        "Decision": {"type": "string", "enum": ["APPROVE", "CORRECT"]},
        "Action": {
            "type": "array",
            "items": {"type": "string", "enum": _ACTION_LETTERS},
        },
    },
    "required": ["Thought", "Decision", "Action"],
    "additionalProperties": False,
}


def _detect_provider(model_name: str) -> str:
    """Heuristically detect provider from the model name."""
    name = (model_name or "").lower()
    if (
        name.startswith("gpt-")
        or name.startswith("gpt5")
        or name.startswith("chatgpt")
        or re.match(r"^o[134]\b", name)
        or re.match(r"^o[134]-", name)
    ):
        return "openai"
    if name.startswith("gemini") or "gemini" in name:
        return "gemini"
    return "vllm"


# Default base URLs for each non-vLLM provider
_DEFAULT_BASE_URLS = {
    "openai": "https://api.openai.com/v1",
    "gemini": "https://generativelanguage.googleapis.com/v1beta/openai/",
}


class VLMAgent:
    """
    Encapsulates all logic for interacting with a Vision Language Model (VLM)
    for navigation tasks.
    """
    
    def __init__(self, config, logging_fn=print):
        """
        Initializes the VLM agent.

        Args:
            config (dict): Configuration dictionary containing parameters for
                           the agent, API, prompts, and observations.
            logging_fn (callable): A function to use for logging (e.g., partial(log)).
        """
        self.config = config
        self.model_name = config.get('model_name', 'Qwen/Qwen3-VL-32B-Instruct')

        # Determine provider: explicit > heuristic from model name.
        provider = (config.get('provider') or _detect_provider(self.model_name)).lower()
        if provider not in ('vllm', 'openai', 'gemini'):
            raise ValueError(f"Unsupported provider: {provider!r} (expected vllm | openai | gemini)")
        self.provider = provider

        # Resolve API key with sensible env-var fallbacks per provider.
        api_key = config.get('api_key')
        if not api_key:
            if provider == 'openai':
                api_key = os.getenv('OPENAI_API_KEY', 'xxxx')
            elif provider == 'gemini':
                api_key = os.getenv('GEMINI_API_KEY') or os.getenv('GOOGLE_API_KEY', 'xxxx')
            else:
                api_key = 'xxxx'
        self.api_key = api_key

        # Resolve base_url: explicit > provider default > vLLM local default.
        base_url = config.get('base_url')
        if not base_url:
            base_url = _DEFAULT_BASE_URLS.get(provider, 'http://localhost:8002/v1')
        self.base_url = base_url

        self.client = OpenAI(api_key=self.api_key, base_url=self.base_url)
        self.msg_history = []
        self.msg_multi_turn = config.get('msg_multi_turn', 1)

        # Add structured history
        self.history_manager = HistoryManager(
            max_length=config.get('history_length', 100), 
            sliding_window=5, 
            grid_length=8, 
            loop_detection_window=5
        )
        
        # Guided decoding configuration
        self.use_guided_decoding = config.get('use_guided_decoding', True)
        self.use_similarity = config.get('use_similarity', True)
        self.use_annotate_image = config.get('use_annotate_image', True)
        self.use_stitch_image = config.get('use_stitch_image', False)
        
        # Build system messages once during initialization
        self.system_message = self._build_system_message()
        if self.config.get('system_prompt_config', {}).get('use_verification', True):
            self.system_message_verification = self._build_system_message(mode='verification')
        self.logging_fn = logging_fn
        self._has_logged_system_prompt = False

    @staticmethod
    def encode_image_to_base64(image: Image.Image, format="JPEG") -> str:
        """Encodes a PIL Image to a base64 string."""
        buffered = io.BytesIO()
        image.save(buffered, format=format)
        img_byte = buffered.getvalue()
        return base64.b64encode(img_byte).decode('utf-8')

    @staticmethod
    def annotate_image(
        img: Image.Image,
        label: str,
        label_bar_h: int = 32,
    ) -> Image.Image:
        """
        Draw a label bar at the top of the image without changing its size or resolution.
        """
        img = img.copy()
        draw = ImageDraw.Draw(img)
        try:
            font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 22)
        except OSError:
            font = ImageFont.load_default()
        draw.rectangle([(0, 0), (img.width, label_bar_h)], fill=(0, 0, 0))
        bbox = font.getbbox(label)
        tw = bbox[2] - bbox[0]
        tx = (img.width - tw) // 2
        draw.text((tx, 4), label, fill=(255, 255, 255), font=font)
        return img

    @staticmethod
    def stitch_images_horizontal(
        img_left: Image.Image,
        img_right: Image.Image,
        label_left: str = "",
        label_right: str = "",
        separator_width: int = 6,
        target_height: int = 512,
    ) -> Image.Image:
        """
        Horizontally concatenate two PIL images with a thick vertical separator
        and optional text labels at the top of each half.
        """
        def resize_to_height(img, h):
            w = int(img.width * h / img.height)
            return img.resize((w, h), Image.Resampling.LANCZOS)

        left = resize_to_height(img_left, target_height)
        right = resize_to_height(img_right, target_height)

        if label_left:
            left = VLMAgent.annotate_image(left, label_left)
        if label_right:
            right = VLMAgent.annotate_image(right, label_right)

        canvas_w = left.width + right.width
        canvas = Image.new("RGB", (canvas_w, target_height), (0, 0, 0))
        canvas.paste(left, (0, 0))
        canvas.paste(right, (left.width, 0))

        draw = ImageDraw.Draw(canvas)
        sep_x = left.width
        sep_x0 = max(0, sep_x - separator_width // 2)
        sep_x1 = min(canvas_w - 1, sep_x0 + separator_width - 1)
        draw.rectangle([(sep_x0, 0), (sep_x1, target_height)], fill=(0, 0, 0))

        return canvas

    @staticmethod
    def extract_command(llm_output: str) -> List[str]:
        """
        Extracts a command list from the LLM's output.
        Optimized for guided decoding JSON format, with fallback for legacy formats.
        
        Expected format with guided decoding:
        {"Thought": "...", "Action": ["W", "A", ...]}
        or
        {"Action": ["W", "A", ...]}
        """
        valid_actions = {'W', 'A', 'S', 'D', 'Q', 'E', 'X'}
        
        # Clean the output - remove any leading/trailing whitespace
        llm_output = llm_output.strip()
        
        # Strategy 1: Direct JSON parse (most likely with guided decoding)
        try:
            parsed = json.loads(llm_output)
            if isinstance(parsed, dict) and "Action" in parsed:
                action = parsed["Action"]
                if isinstance(action, list):
                    result = [str(a).strip().upper() for a in action if str(a).strip().upper() in valid_actions]
                    if result:
                        return result
                elif isinstance(action, str):
                    action = action.strip().upper()
                    if action in valid_actions:
                        return [action]
        except (json.JSONDecodeError, TypeError):
            pass
        
        # Strategy 2: Find JSON object in output (handles extra text around JSON)
        json_match = re.search(r'\{[^{}]*"Action"[^{}]*\}', llm_output, re.DOTALL)
        if json_match:
            try:
                parsed = json.loads(json_match.group(0))
                if isinstance(parsed, dict) and "Action" in parsed:
                    action = parsed["Action"]
                    if isinstance(action, list):
                        result = [str(a).strip().upper() for a in action if str(a).strip().upper() in valid_actions]
                        if result:
                            return result
                    elif isinstance(action, str):
                        action = action.strip().upper()
                        if action in valid_actions:
                            return [action]
            except (json.JSONDecodeError, TypeError):
                pass
        
        # Strategy 3: Extract action array directly using regex
        # Matches: "Action": ["W", "A", "D"] or "Action": ["X"]
        action_array_match = re.search(r'"Action"\s*:\s*\[([^\]]+)\]', llm_output)
        if action_array_match:
            action_content = action_array_match.group(1)
            # Extract quoted letters
            actions = re.findall(r'"([WASDQEX])"', action_content.upper())
            if actions:
                return actions
        
        # Strategy 4: Legacy fallback - bare bracket format [W, A, D]
        bracket_match = re.search(r'\[([^\]]+)\]', llm_output)
        if bracket_match:
            content = bracket_match.group(1)
            # Try to extract action letters
            items = [item.strip().strip('\'"').upper() for item in content.split(',')]
            result = [item for item in items if item in valid_actions]
            if result:
                return result
        
        # Strategy 5: Last resort - find any valid action letters in the output
        # Only use this if we find a clear pattern like "Action: W" or "action is W"
        single_action_match = re.search(r'[Aa]ction[:\s]+([WASDQEX])(?:[^A-Za-z]|$)', llm_output)
        if single_action_match:
            return [single_action_match.group(1).upper()]
        
        return []

    def set_goal_image(self, goal_image: Image.Image):
        """Set the goal image for history grid visualization."""
        self.goal_image = goal_image
    
    def _build_action_space_text(self) -> str:
        """Generates the action space description from config."""
        # Define the action space for the VLM prompt
        action_space = {
            'W': 'Move forward for 1 meter.',
            'S': 'Move backward for 1 meter.',
            'A': 'Turn left by 45 degrees.',
            'D': 'Turn right by 45 degrees.',
            'Q': 'Turn left by 15 degrees.',
            'E': 'Turn right by 15 degrees.',
            'X': 'Stop and declare arrival. Use this ONLY when your forward view extremely matches the goal image, sufficiently close to the position and clearly visible without obstruction.'
        }
        return "\n".join([f"- '{key}': {desc}" for key, desc in action_space.items()])

    def _build_system_message(self, mode=None) -> List[dict]:
        """Builds the main system prompt based on configuration."""
        
        prompt_config = self.config.get('system_prompt_config', {})
        use_principles = prompt_config.get('use_principles', True)
        use_cot = prompt_config.get('use_cot', True)
        use_thought = prompt_config.get('use_thought', True)
        use_verification = prompt_config.get('use_verification', True)
        
        action_space_text = self._build_action_space_text()
        
        core_principles_text = (
            "**Core Principles:**\n"
            "- **Success First:** Finding and reaching the goal is the most important objective.\n"
            "- **Efficiency:** Reach the goal using the most direct path possible. Avoid unnecessary repetitive left-right rotations, detours, or back-and-forth movements. BAD EXAMPLE: [A, D, A, D] or [Q, E, Q, E] or [W, S, W, S]. If you turned left, do NOT immediately turn right (and vice versa). Make a decision and commit to it for at least 2-3 steps.\n"
            "- **Alignment**: The goal image should be centered in the front view.\n"
            "- **Obstacle Awareness:** If there are obstacles in your path, choose actions that navigate around them while still aiming to reach the goal efficiently. Prioritize navigation on paved roads. You must maintain a safe distance from buildings to prevent collisions or intersections.\n"
            "- **Observation Utilization:** In **Goal and Observation**, the Goal Image and current Front View are presented for comparison. In **Surrounding Views**, additional views from different angles are provided. Use all views to inform your decisions. Images may appear blurry, which is normal.\n"
            "- **Temporal Analysis:** Use the Navigation History (action sequence and history grid) to understand your trajectory over time. Analyze whether you are getting closer, repeating actions, or stuck in loops.\n"
        ) if use_principles else ""

        similarity_text = (
            "- **Similarity**: You can use the provided similarity score to assist in your judgment (from -1 to 1, higher is better). It can serve as feedback and a stop sign, but other factors should be analyzed comprehensively. Additionally, a low score after proximity may indicate an incorrect 'goal'.\n"
        ) if self.use_similarity else ""
        core_principles_text += similarity_text

        if not use_thought:
            # No thought at all: directly output Action list.
            response_format_text = (
                "**Response Format (STRICT JSON):**\n"
                "You MUST respond with a valid JSON object in EXACTLY this format:\n"
                '{"Action": ["W", "Q", "A", "X"]}\n'
                "- 'Action': An array of action letters, each quoted separately\n"
                "- Valid actions: W, A, S, D, Q, E, X\n"
                "- Do NOT add any text before or after the JSON object\n"
            )
        elif use_cot:
            # Full CoT: structured 5-step reasoning + action.
            response_format_text = (
                "**Mandatory Thought Process:**\n"
                "1.  **Goal Analysis:** Describe the key features of the Goal Image in detail.\n"
                "2.  **Observation Analysis:** Describe your current observations, especially the front view and surrounding views, and identify potential paths.\n"
                "3.  **History Analysis:** Review the Navigation History. What actions have been taken? Was the previous planning accurate enough to approach the target? Did the sequence fall into oscillation or a looping pattern? What can be learned to better plan future steps?\n"
                "4.  **Comparison & Reasoning & Self-Correction:** Compare the front view with the goal. Identify which direction best matches the goal. Based on Observation and History Analysis, correct and decide which is the most logical next step to make progress towards the goal?\n"
                "5.  **Final Action:** Summarize your thought process and provide the best action sequence.\n"
                "**Response Format (STRICT JSON):**\n"
                "You MUST respond with a valid JSON object in EXACTLY this format:\n"
                '{"Thought": Your detailed thought process here, "Action": ["W", "A", "D"]}\n'
                "- 'Thought': Reasoning content that includes the complete thought process (escape quotes with backslash)\n"
                "- 'Action': An array of action letters, each quoted separately\n"
                "- Valid actions: W, A, S, D, Q, E, X\n"
                "- Do NOT add any text before or after the JSON object\n"
            )
        else:
            # Free-form thought without enforced CoT structure.
            response_format_text = (
                "**Response Format (STRICT JSON):**\n"
                "You MUST respond with a valid JSON object in EXACTLY this format:\n"
                '{"Thought": Your detailed thought process here, "Action": ["W", "A", "D"]}\n'
                "- 'Thought': Reasoning content that includes the complete thought process (escape quotes with backslash)\n"
                "- 'Action': An array of action letters, each quoted separately\n"
                "- Valid actions: W, A, S, D, Q, E, X\n"
                "- Do NOT add any text before or after the JSON object\n"
            )
        
        verification_text = (
            "**Verification Mode:**\n"
            "Sometimes you will be shown simulated future results of your proposed actions. "
            "In this case, carefully review each simulated step:\n"
            "- Verify the reasoning of previous proposals\n"
            "- Check if the actions lead toward the goal\n"
            "- Identify any collision risks\n"
            "- Confirm the path is efficient\n"
            "**Response Format in Verification Mode (STRICT JSON):**\n"
            "You MUST respond with a valid JSON object in EXACTLY this format:\n"
            '{"Thought": brief verification reasoning, "Decision": APPROVE or CORRECT, "Action": ["W", "A", "D"]}\n'
            "- 'Thought' should focus on verification reasoning (approve/correct), not next-step planning\n"
            "- If APPROVE: Output the EXACT SAME action sequence that was proposed\n"
            "- If CORRECT: Output a CORRECTED version of those specific actions\n"
            "- Do NOT add any text before or after the JSON object\n"
        ) if use_verification else ""

        system_text = (
            "You are a highly skilled goal-oriented navigation robot tasked with reaching the location and orientation depicted in the **Goal Image**. Your goal is to move until your current **front view** matches the **Goal Image**.\n"
            # "**Navigation Reasoning:** Apply advanced navigation skills autonomously to decide the next action. For example, if the view is unclear or ambiguous, moving closer to verify details rather than just observing from a distance.\n"
            f"**Your available actions are:**\n{action_space_text}\n"
            f"{core_principles_text}"
        )
        if mode == 'verification':
            system_text += verification_text
        else:
            system_text += response_format_text

        return [
            {
                "role": "system", 
                "content": [
                    {"type": "text", "text": system_text}
                ]
            }
        ]

    def _format_step_observation(self, step_info: dict, is_history: bool = False, use_F: bool = True, use_L: bool = True, use_R: bool = True, use_pano: bool = True) -> List[dict]:
        """
        Formats a single step's observation into OpenAI message content blocks.
        """
        obs_config = self.config.get('observation_config', {})
        content = []
        
        prefix = f"[Step {step_info.get('iteration', '?')}] " if is_history else ""
        
        # Front View
        if obs_config.get('include_front_view', True) and use_F:
            content.extend([
                {"type": "text", "text": f"{prefix}<front view>"},
                {
                    "type": "image_url", 
                    "image_url": {"url": f"data:image/jpeg;base64,{step_info['b64_faces']['F']}", "detail": "high", "name": "front"},
                },
            ])
            if obs_config.get('include_depth', False):
                content.extend([
                    {"type": "text", "text": f"{prefix}<front depth>"},
                    {
                        "type": "image_url", 
                        "image_url": {"url": f"data:image/jpeg;base64,{step_info['b64_depths']['F']}", "detail": "high", "name": "front_depth"},
                    },
                ])

        # Left/Right Views
        if obs_config.get('include_left_view', True) and use_L:
            content.extend([
                {"type": "text", "text": f"{prefix}<left view>"},
                {
                    "type": "image_url", 
                    "image_url": {"url": f"data:image/jpeg;base64,{step_info['b64_faces']['L']}", "detail": "high", "name": "left"},
                },
            ])
        if obs_config.get('include_right_view', True) and use_R:
            content.extend([
                {"type": "text", "text": f"{prefix}<right view>"},
                {
                    "type": "image_url", 
                    "image_url": {"url": f"data:image/jpeg;base64,{step_info['b64_faces']['R']}", "detail": "high", "name": "right"},
                },
            ])

        # Panorama
        if obs_config.get('include_pano', True) and use_pano:
            content.extend([
                {"type": "text", "text": f"{prefix}<panoramic view>"},
                {
                    "type": "image_url", 
                    "image_url": {"url": f"data:image/jpeg;base64,{step_info['b64_panorama']}", "detail": "high", "name": "panorama"},
                },
            ])

        return content
    
    def _build_history_content(self, step_info: dict) -> List[dict]:
        """Recalls history from HistoryManager and formats it."""
        prompt_config = self.config.get('system_prompt_config', {})
        if not prompt_config.get('use_history', True):
            return []
        mode = 'grid' if prompt_config.get('use_grid', True) else 'sliding_window'

        # Get last N steps
        steps = self.history_manager.get_history(mode=mode)
        
        history_content = []
        
        if not steps:
            return history_content

        # Add Action History Summary text
        action_seq = [s.action for s in steps]
        action_history_str = ", ".join(action_seq)
        history_content.append({
            "type": "text", 
            "text": f"Historical Actions Sequence of last {len(steps)} steps: [ {action_history_str} ].\n"
        })
    
        #  Add Navigation History Grid
        if prompt_config.get('use_grid', True):
            # Generate history grid with temporal annotations
            history_grid_b64 = self.history_manager.get_history_grid_base64(
                current_image=step_info['img_front'],
                current_step=step_info['iteration'],
                current_similarity=step_info['similarity_score'] if self.use_similarity else None,
                goal_image=self.goal_image,
                cols=3,
                show_similarity=self.use_similarity,
            )
            
            history_content.extend([
                {"type": "text", "text": f"Navigation History Grid (read left to right, top to bottom chronologically):\n"},
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{history_grid_b64}",
                                  "detail": "high", "name": "history_grid"},
                },
            ])
        # Add Navigation History Sequence
        else:
            for step in steps:
                # Reconstruct observation content
                history_content.append({
                    "type": "text", 
                    "text": f"Navigation History Image Sequence:\n"
                })
                step_obs_content = self._format_step_observation(step.observation, is_history=True, use_F=True, use_L=False, use_R=False, use_pano=False)
                history_content.extend(step_obs_content)
            
        return history_content
    
    def _sanitize_messages_for_provider(self, messages: List[dict]) -> List[dict]:
        """
        Strip vLLM-specific extension fields (e.g. ``image_url.name``) when
        targeting providers that may reject unknown fields. vLLM accepts the
        original messages unchanged.
        """
        if self.provider == 'vllm':
            return messages

        sanitized: List[dict] = []
        for msg in messages:
            new_msg = {"role": msg.get("role")}
            content = msg.get("content")
            if isinstance(content, list):
                new_content = []
                for item in content:
                    if not isinstance(item, dict):
                        new_content.append(item)
                        continue
                    if item.get("type") == "image_url":
                        iu = item.get("image_url", {}) or {}
                        new_iu = {"url": iu.get("url")}
                        if "detail" in iu:
                            new_iu["detail"] = iu["detail"]
                        new_content.append({"type": "image_url", "image_url": new_iu})
                    else:
                        new_content.append(item)
                new_msg["content"] = new_content
            else:
                new_msg["content"] = content
            sanitized.append(new_msg)
        return sanitized

    def _build_request_kwargs(self, messages: List[dict], mode: str) -> Dict[str, Any]:
        """
        Build provider-aware ``client.chat.completions.create`` kwargs.

        Args:
            messages: Pre-built chat messages (system + history + user).
            mode: One of ``'action_cot'``, ``'action_simple'``, ``'verify'``.
                Determines which structured-output constraint is applied.
        """
        if mode == 'verify':
            regex = GUIDED_VERIFY_REGEX
            schema = VERIFY_SCHEMA
            schema_name = "verification_response"
        elif mode == 'action_simple':
            regex = GUIDED_ACTION_SIMPLE_REGEX
            schema = ACTION_SIMPLE_SCHEMA
            schema_name = "action_response"
        elif mode == 'action_thought':
            regex = GUIDED_ACTION_THOUGHT_REGEX
            schema = ACTION_COT_SCHEMA
            schema_name = "action_response"
        else:
            regex = GUIDED_ACTION_COT_REGEX
            schema = ACTION_COT_SCHEMA
            schema_name = "action_response"

        request_kwargs: Dict[str, Any] = {
            "model": self.model_name,
            "messages": self._sanitize_messages_for_provider(messages),
        }

        if self.provider in {"openai", "gemini"}:
            request_kwargs["reasoning_effort"] = "low"

        extra_body = {"chat_template_kwargs": {"enable_thinking": False}}

        if self.use_guided_decoding:
            if self.provider == 'vllm':
                # extra_body.update({
                #         "guided_regex": guided_regex,
                #         "guided_decoding_backend": "outlines",
                #     }) # vllm version < 0.12
                extra_body.update({"structured_outputs": {"regex": regex}}) # vllm version >= 0.12
                request_kwargs["extra_body"] = extra_body
            else:
                # OpenAI & Gemini OpenAI-compat both expose structured outputs via ``response_format`` with a JSON schema.
                request_kwargs["response_format"] = {
                    "type": "json_schema",
                    "json_schema": {
                        "name": schema_name,
                        "schema": copy.deepcopy(schema),
                        "strict": True,
                    },
                }

        if self.config.get('temperature') is not None:
            request_kwargs["temperature"] = self.config.get('temperature')

        return request_kwargs

    def _resource_usage(self, response: Any) -> None:
        usage =  getattr(response, "usage", None)
        if usage:
            self.logging_fn(f"==========Usage: {usage}==========\n")

    def _log_input_messages(self, title: str, messages: List[dict], user_messages: List[dict]) -> None:
        """Log full prompt once, then only user messages to avoid repeated system prompt logs."""
        messages_to_log = messages if not self._has_logged_system_prompt else user_messages
        self.logging_fn(f"{'='*50}{title}{'='*50}\n{sanitize_messages_for_log(messages_to_log)}")
        self._has_logged_system_prompt = True

    def _log_assistant_output(self, title: str, content: Any) -> None:
        """Log assistant response in a compact and readable format."""
        text = "" if content is None else (content if isinstance(content, str) else str(content))
        try:
            parsed = json.loads(text)
            if isinstance(parsed, dict):
                thought = parsed.get("Thought")
                action = parsed.get("Action")

                if isinstance(thought, str):
                    thought_text = thought.replace("\\n", "\n")
                    thought_text = thought_text.replace("\n\n", "\n")
                    lines = [f"Thought:\n{thought_text}"]

                    if "Decision" in parsed:
                        lines.append(f"Decision: {parsed.get('Decision')}")

                    if action is not None:
                        action_text = json.dumps(action, ensure_ascii=False)
                        lines.append(f"Action: {action_text}")

                    text = "\n".join(lines)
                else:
                    text = json.dumps(parsed, ensure_ascii=False)
            elif isinstance(parsed, list):
                text = json.dumps(parsed, ensure_ascii=False)
        except (json.JSONDecodeError, TypeError):
            pass

        response_log = sanitize_messages_for_log([
            {
                "role": "assistant",
                "content": text,
            }
        ])
        self.logging_fn(f"{'='*50}{title}{'='*50}\n{response_log}")

    def _build_user_prompt(self, step_info: dict) -> dict:
        """Constructs the full user message with 5 Markdown-anchored modules."""
        obs_config = self.config.get('observation_config', {})
        full_content: List[dict] = []

        # ── Module 1: Task and Status ─────────────────────────────────
        status_text = (
            f"# Navigation Task Status"
            f"\n- **Current step:** {step_info['iteration']}"
            # f"\n- **Similarity score:** {step_info['similarity_score']:.4f}"
        )
        if self.history_manager.detect_oscillation():
            status_text += (
                "\n- **WARNING:** Oscillating behavior detected! "
                "Stop repetitive left-right or forward-backward movements. "
                "Commit to a new direction for at least 2-3 steps."
            )
        full_content.append({"type": "text", "text": status_text})

        # ── Module 2: Goal and Observation ─────────────────────────────
        full_content.append({"type": "text", "text": "\n## Goal and Observation\n"})
        if self.use_stitch_image:
            front_goal_img = self.stitch_images_horizontal(
                step_info['img_front'],
                self.goal_image,
                label_left="Front View" if self.use_annotate_image else "",
                label_right="Goal Image" if self.use_annotate_image else "",
            )
            front_goal_b64 = self.encode_image_to_base64(front_goal_img)
            full_content.append({
                "type": "text",
                "text": "Current Front View (Left half) and the Goal Image (Right half):\n"
            })
            full_content.append({
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{front_goal_b64}",
                              "detail": "high", "name": "front_and_goal"},
            })
        else:
            goal_img = self.goal_image
            if self.use_annotate_image:
                goal_img = self.annotate_image(goal_img, "Goal Image")
            goal_b64 = self.encode_image_to_base64(goal_img)
            full_content.append({"type": "text", "text": "Goal Image:\n"})
            full_content.append({
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{goal_b64}",
                              "detail": "high", "name": "goal"},
            })

            front_img = step_info['img_front']
            if self.use_annotate_image:
                front_img = self.annotate_image(front_img, "Front View")
            front_b64 = self.encode_image_to_base64(front_img)
            full_content.append({"type": "text", "text": "\nCurrent Front View:\n"})
            full_content.append({
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{front_b64}",
                              "detail": "high", "name": "front"},
            })

        # ── Module 3: Surrounding Views ───────────────────────────────
        include_lr = (obs_config.get('include_left_view', True)
                      and obs_config.get('include_right_view', True))
        include_pano = obs_config.get('include_pano', True)

        if include_lr or include_pano:
            full_content.append({"type": "text", "text": "\n## Surrounding Views\n"})

        if include_lr and step_info.get('img_left') and step_info.get('img_right'):
            if self.use_stitch_image:
                lr_img = self.stitch_images_horizontal(
                    step_info['img_left'],
                    step_info['img_right'],
                    label_left="90° Left View" if self.use_annotate_image else "",
                    label_right="90° Right View" if self.use_annotate_image else "",
                )
                lr_b64 = self.encode_image_to_base64(lr_img)
                full_content.extend([
                    {"type": "text", "text": "Left view and Right view (90°):\n"},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{lr_b64}",
                                      "detail": "high", "name": "left_and_right"},
                    },
                ])
            else:
                left_img = step_info['img_left']
                right_img = step_info['img_right']
                if self.use_annotate_image:
                    left_img = self.annotate_image(left_img, "90° Left View")
                    right_img = self.annotate_image(right_img, "90° Right View")
                left_b64 = self.encode_image_to_base64(left_img)
                right_b64 = self.encode_image_to_base64(right_img)
                full_content.extend([
                    {"type": "text", "text": "90° Left View:\n"},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{left_b64}",
                                      "detail": "high", "name": "left"},
                    },
                    {"type": "text", "text": "\n90° Right View:\n"},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{right_b64}",
                                      "detail": "high", "name": "right"},
                    },
                ])

        if include_pano:
            full_content.extend([
                {"type": "text", "text": "\nPanoramic view (360°):\n"},
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{step_info['b64_panorama']}",
                                  "detail": "high", "name": "panorama"},
                },
            ])

        # ── Module 4: Navigation History ──────────────────────────────
        history_content = self._build_history_content(step_info)
        if history_content:
            full_content.append({"type": "text", "text": "\n## Navigation History\n"})
            full_content.extend(history_content)

        # ── Module 5: Instructions ────────────────────────────────────
        full_content.append({"type": "text", "text":
            "\n## Instructions\n"
            # "**Perspective:** The Front View is captured by a camera looking straight ahead. "
            # "The 90° Left / Right Views are captured by rotating that camera 90° to each side. "
            # "The Goal Image shows what your front view should look like when you arrive.\n"
            # f"You are at **step {step_info['iteration']}**. "
            "Given all history and current observations, infer your position and decide the next action sequence.\n"
            "**IMPORTANT: You MUST respond with ONLY a valid JSON object, no other text.**"
        })

        return [{"role": "user", "content": full_content}]

    def get_action(self, step_info: dict) -> Optional[Dict[str, Any]]:
        """
        Gets the next action(s) from the VLM with retry logic.
        
        Returns:
            dict or None: A dictionary containing:
                - 'action_list': List[str]
                - 'response_text': str
                - 'model_input': dict (the prompt sent)
            Returns None if all retries fail.
        """
        user_prompt = self._build_user_prompt(step_info)
        if self.msg_multi_turn <= 1:
            messages = self.system_message + user_prompt
        elif self.config.get('system_prompt_config', {}).get('use_verification', True):
            messages = self.system_message + self.msg_history[-(self.msg_multi_turn-1)*4:] + user_prompt
        else:
            messages = self.system_message + self.msg_history[-(self.msg_multi_turn-1)*2:] + user_prompt
        log_tag = self.provider.upper()
        self._log_input_messages(f"{log_tag} input messages", messages, user_prompt)

        # Determine which structured-output mode to use based on CoT / Thought settings.
        prompt_config = self.config.get('system_prompt_config', {})
        use_cot = prompt_config.get('use_cot', True)
        use_thought = prompt_config.get('use_thought', True)
        if not use_thought:
            action_mode = 'action_simple'
        elif use_cot:
            action_mode = 'action_cot'
        else:
            action_mode = 'action_thought'

        retries = 3
        for attempt in range(retries):
            try:
                request_kwargs = self._build_request_kwargs(messages, mode=action_mode)

                response = self.client.chat.completions.create(**request_kwargs)
                response_message = response.choices[0].message
                response_text = response_message.content
                self._log_assistant_output(f"{log_tag} output messages", response_text)
                self._resource_usage(response)

                command = self.extract_command(response_text)
                
                # Validate extracted command
                if not command:
                    self.logging_fn(f"Warning: No valid command extracted (Attempt {attempt+1}/{retries})")
                    if attempt < retries - 1:
                        continue
                
                # Update message history
                self.msg_history.extend(user_prompt)
                self.msg_history.append({
                    "role": "assistant",
                    "content": response_text
                })
                if self.config.get('system_prompt_config', {}).get('use_verification', True):
                    if len(self.msg_history) > self.msg_multi_turn * 4:
                        self.msg_history = self.msg_history[-self.msg_multi_turn * 4:]
                else:
                    if len(self.msg_history) > self.msg_multi_turn * 2:
                        self.msg_history = self.msg_history[-self.msg_multi_turn * 2:]
                
                # Return all artifacts needed for history and execution
                return {
                    'action_list': command,
                    'response_text': response_text,
                    'model_input': user_prompt
                }

            except Exception as e:
                self.logging_fn(f"Error calling VLM API (Attempt {attempt+1}/{retries}): {e}")
                time.sleep(1) # Wait briefly before retry
        
        self.logging_fn("All retries failed.")
        return None

    def verify_action(self, step_info: dict, simulated_steps: list) -> dict:
        """
        Asks the VLM to verify the proposed action sequence based on simulated results.
        
        Args:
            step_info: Current step information
            simulated_steps: List of simulated step results from ActionSimulator
            
        Returns:
            dict containing:
            - 'approved': Boolean, whether the sequence is approved
            - 'corrected_actions': List of corrected actions (if not approved)
            - 'reasoning': VLM's reasoning
        """
        
        verification_prompt = self._build_verification_prompt(step_info, simulated_steps)

        messages = self.system_message_verification + self.msg_history + verification_prompt

        log_tag = self.provider.upper()
        self._log_input_messages(f"{log_tag} input messages (verification)", messages, verification_prompt)
        retries = 3
        for attempt in range(retries):
            try:
                request_kwargs = self._build_request_kwargs(messages, mode='verify')

                response = self.client.chat.completions.create(**request_kwargs)
                response_text = response.choices[0].message.content
                self._log_assistant_output(f"{log_tag} output messages (verification):", response_text)
                self._resource_usage(response)

                command = self.extract_command(response_text)
                
                # Validate extracted command
                if not command:
                    self.logging_fn(f"Warning: No valid command extracted during verification (Attempt {attempt+1}/{retries})")
                    if attempt < retries - 1:
                        continue
                
                # Update message history
                if self.msg_multi_turn <= 1:
                    self.msg_history = []
                else:
                    self.msg_history.extend(verification_prompt)
                    self.msg_history.append({
                        "role": "assistant",
                        "content": response_text
                    })
                    if len(self.msg_history) > self.msg_multi_turn * 4:
                        self.msg_history = self.msg_history[-self.msg_multi_turn * 4:]

                return {
                        'action_list': command,
                        'response_text': response_text,
                        'model_input': verification_prompt
                    }

            except Exception as e:
                self.logging_fn(f"Error calling VLM API during verification (Attempt {attempt+1}/{retries}): {e}")
                time.sleep(1) # Wait briefly before retry

        # Default to approving original sequence on error
        return {
                'action_list': [],
                'response_text': 'Error during verification, proceeding with original plan',
                'model_input': verification_prompt
            }

    def _build_verification_prompt(self, step_info: dict, simulated_steps: list) -> dict:
        content = []

        proposed_actions = [s['action'] for s in simulated_steps]
        proposed_actions_json = json.dumps(proposed_actions)
        content.extend([
            {
                "type": "text",
                "text": (
                    f"Now, you are in the Verification Mode. Your proposed actions {proposed_actions_json} have been simulated.\n"
                    f"Review the results below and provide your final decision (approve/correct).\n"
                )
            }
        ])
        # Add simulated observations
        for i, sim_step in enumerate(simulated_steps):
            b64_img = VLMAgent.encode_image_to_base64(sim_step['rendered_front'])
            
            content.extend([
                {
                    "type": "text",
                    "text": f"**Simulated Step {i+1}: Action '{sim_step['action']}'**"
                },
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/jpeg;base64,{b64_img}",
                        "detail": "high",
                        "name": f"sim_step_{i}"
                    }
                }
            ])
            
        # Add goal image for reference
        content.extend([
            {"type": "text", "text": "**Goal Image** (for reference):"},
            {
                "type": "image_url",
                "image_url": {
                    "url": f"data:image/jpeg;base64,{step_info['b64_goal']}",
                    "detail": "high",
                    "name": "goal"
                }
            }
        ])

        content.extend([
            {"type": "text", "text": "**IMPORTANT: You MUST respond with ONLY a valid JSON object, no other text.**"}
        ])

        return [{"role": "user", "content": content}]
