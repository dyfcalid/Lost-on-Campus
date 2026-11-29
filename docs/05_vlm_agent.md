# VLM Agent

[← Back to README](../README.md)

## Configuration

`render_vlm*.py` instantiates `VLMAgent` (`navigation/vlm.py`) from a `vlm_config` dictionary. The most important fields are:

```python
vlm_config = {
    'api_key': 'xxxx',
    'base_url': 'http://localhost:8002/v1',
    'model_name': 'Qwen/Qwen3-VL-32B-Instruct',
    'temperature': None,

    'history_length': 100,           # Cap on retained history steps
    'msg_multi_turn': 1,             # Multi-turn messages kept in the prompt
    'use_guided_decoding': True,     # vLLM regex-guided decoding
    'use_similarity': False,         # Insert similarity hints into the prompt
    'use_stitch_image': False,       # Stitch multi-view images into a single image
    'use_annotate_image': True,      # Add a label bar at the top of each view

    'system_prompt_config': {
        'use_principles': True,      # Include the Core Principles section
        'use_thought': True,         # Output a Thought field
        'use_cot': True,             # Enforce a 5-step structured CoT
        'use_history': True,         # Include action history + grid
        'use_grid': True,            # Include the Navigation History Grid
        'use_verification': False,   # Enable the two-stage verify / correct mode
    },
    'observation_config': {
        'include_front_view': True,
        'include_left_view':  True,
        'include_right_view': True,
        'include_pano':       False,
        'include_back_view':  False,
        'include_up_view':    False,
        'include_down_view':  False,
        'include_depth':      False,
    },
}
```

Several prompt components can also be switched from the command line (`--no_thought`, `--no_cot`, `--no_principles`, `--no_history`, `--verification`). See the key flags in [Closed-loop Navigation](03_navigation.md#2-run-vlm-navigation).

## Output format

The VLM must produce output that strictly matches one of the following schemas (selected by the prompt configuration):

```text
{"Thought": "1. Goal Analysis ...", "Action": ["W", "Q", "W"]}      # strict CoT
{"Thought": "...",                  "Action": ["W", ...]}           # free-form thought
{"Action": ["W", ...]}                                              # no thought
```

When verification is enabled, the second-stage call additionally outputs:

```text
{"Thought": "...", "Decision": "APPROVE|CORRECT", "Action": ["W", ...]}
```

## Action space

The agent has 7 discrete actions:

| Letter | Meaning |
|:---:|---|
| `W` | Move forward (default 1 m, subject to collision check) |
| `S` | Move backward |
| `A` | Turn left (default 45°) |
| `D` | Turn right (default 45°) |
| `Q` | Turn left (default 15°) |
| `E` | Turn right (default 15°) |
| `X` | Stop / terminate the episode |

Each VLM call returns at most 5 actions (enforced by the `GUIDED_*_REGEX` patterns). Before execution, a depth-based collision predictor (`determine_collision`) may downgrade an action to a no-op and log the event.

---

[← Back to README](../README.md)
