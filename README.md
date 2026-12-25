# comfyui-h3-llm-plan

ComfyUI nodes for MiniMax H3 long-video continuity:

- `H3LLMSegmentPlan` — local 9B model selects the 14.0s overlap anchor from time-coded candidates; code deterministically splits the single 30s prompt into Part1/Part2 (no marker). H3-MC samples a 17.0s window (413f); Geiru drop trims the last 17f, so the delivered seam is 16.5s. Starting Part2 at 14s gives a 2.5s prompt overlap.
- `H3LLMContinuityPlan` — local Ollama LLM plans the second-window prompt (conservative start-state normalization; deterministic gates; never rewrites shots).
- `H3UNETLoaderGate` — loads the H3 UNET only after the LLM plan signal, so the plan runs on the full GPU before H3 occupies VRAM.

## Install

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/RM2-0/comfyui-h3-llm-plan.git
# restart ComfyUI
```

Requires a local Ollama server and the model configured in the node inputs. No external API is used.

Default example on 5090:

- model: `s1gnature/qwen3.5-uncensored:9b-q4_k_m`
- host: `http://127.0.0.1:11435`

## Nodes

### `H3LLMContinuityPlan`

Inputs: `prompt`, `model`, `host`; optional `keep_alive`, `enabled`, `out_path`.

Returns the planned prompt. Plan diagnostics are written under `ComfyUI/output/h3_llm_plans/` (override with `H3_LLM_PLAN_DIR`).

### `H3UNETLoaderGate`

Inputs: `signal` (STRING, usually the plan output), `unet_name`, `weight_dtype`.

Loads the diffusion model after the signal arrives; otherwise behaves like `UNETLoader`.

## Files

- `__init__.py`
- `llm_plan_core.py`
- `llm_client.py`
- `conservative_prompt.py`
