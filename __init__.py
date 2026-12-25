"""ComfyUI node: H3 conservative second-window continuity plan via local LLM."""
import json, os, sys, time
from pathlib import Path
import torch
import folder_paths
import comfy.sd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
from llm_plan_core import plan_text, segment_prompt


class H3LLMContinuityPlan:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "prompt": ("STRING", {"multiline": True, "default": ""}),
                "model": ("STRING", {"default": "s1gnature/qwen3.5-uncensored:9b-q4_k_m"}),
                "host": ("STRING", {"default": "http://127.0.0.1:11435"}),
            },
            "optional": {
                "keep_alive": ("STRING", {"default": "0"}),
                "enabled": ("BOOLEAN", {"default": True}),
                "out_path": ("STRING", {"default": ""}),
            },
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("planned_prompt",)
    FUNCTION = "run"
    CATEGORY = "H3/continuity"

    def run(self, prompt, model, host, keep_alive="0", enabled=True, out_path=""):
        if not enabled or not prompt:
            return (prompt,)
        os.environ["LLM_KEEP_ALIVE"] = keep_alive
        new_text, plan = plan_text(prompt, model=model, host=host)
        if out_path:
            try:
                Path(out_path).parent.mkdir(parents=True, exist_ok=True)
                Path(out_path).write_text(new_text, encoding="utf-8")
            except Exception:
                pass
        try:
            default_dir = Path(folder_paths.get_output_directory()) / "h3_llm_plans"
            outdir = Path(os.environ.get("H3_LLM_PLAN_DIR", str(default_dir)))
            outdir.mkdir(parents=True, exist_ok=True)
            (outdir / ("plan_%s.json" % time.strftime("%Y%m%d_%H%M%S"))).write_text(
                json.dumps({"plan": plan, "prompt_chars": len(prompt), "new_chars": len(new_text), "model": model, "host": host},
                           ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception:
            pass
        print("H3LLMContinuityPlan: action=%s chars=%d->%d model=%s host=%s" % (
            plan.get("action"), len(prompt), len(new_text), model, host), flush=True)
        return (new_text,)






class H3LLMSegmentPlan:
    """Choose the 16.5s window boundary with the local 9B model, then split the
    original single prompt deterministically into Part1/Part2 (no marker needed)."""
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "prompt": ("STRING", {"multiline": True, "default": ""}),
            "model": ("STRING", {"default": "s1gnature/qwen3.5-uncensored:9b-q4_k_m"}),
            "host": ("STRING", {"default": "http://127.0.0.1:11435"}),
        }, "optional": {
            "keep_alive": ("STRING", {"default": "0"}),
            "out_path": ("STRING", {"default": ""}),
        }}

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("part1", "part2")
    FUNCTION = "run"
    CATEGORY = "H3/continuity"

    def run(self, prompt, model, host, keep_alive="0", out_path=""):
        if not prompt:
            return (prompt, prompt)
        os.environ["LLM_KEEP_ALIVE"] = keep_alive
        part1, part2, plan = segment_prompt(prompt, model=model, host=host)
        if out_path:
            try:
                Path(out_path).parent.mkdir(parents=True, exist_ok=True)
                Path(out_path).write_text(part2, encoding="utf-8")
            except Exception:
                pass
        try:
            default_dir = Path(folder_paths.get_output_directory()) / "h3_llm_plans"
            outdir = Path(os.environ.get("H3_LLM_PLAN_DIR", str(default_dir)))
            outdir.mkdir(parents=True, exist_ok=True)
            (outdir / ("segment_%s.json" % time.strftime("%Y%m%d_%H%M%S"))).write_text(
                json.dumps({"plan": plan, "model": model, "host": host, "chars": len(prompt)},
                           ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception:
            pass
        print("H3LLMSegmentPlan: anchor=%.2fs part1=%d part2=%d" % (
            plan.get("anchor_seconds", -1), len(part1), len(part2)), flush=True)
        return (part1, part2)


class H3UNETLoaderGate:
    """Load H3 UNET only after the LLM plan signal has arrived. Keeps LLM plan on
    the full GPU and prevents H3's 32GB model from loading concurrently."""
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "signal": ("STRING", {"forceInput": True}),
            "unet_name": (folder_paths.get_filename_list("diffusion_models"),),
            "weight_dtype": (["default", "fp8_e4m3fn", "fp8_e4m3fn_fast", "fp8_e5m2"], {"advanced": True}),
        }}

    RETURN_TYPES = ("MODEL",)
    RETURN_NAMES = ("model",)
    FUNCTION = "load_unet"
    CATEGORY = "H3/continuity"

    def load_unet(self, signal, unet_name, weight_dtype="default"):
        model_options = {}
        if weight_dtype == "fp8_e4m3fn":
            model_options["dtype"] = torch.float8_e4m3fn
        elif weight_dtype == "fp8_e4m3fn_fast":
            model_options["dtype"] = torch.float8_e4m3fn
            model_options["fp8_optimizations"] = True
        elif weight_dtype == "fp8_e5m2":
            model_options["dtype"] = torch.float8_e5m2
        unet_path = folder_paths.get_full_path_or_raise("diffusion_models", unet_name)
        model = comfy.sd.load_diffusion_model(unet_path, model_options=model_options)
        return (model,)


NODE_CLASS_MAPPINGS = {"H3LLMContinuityPlan": H3LLMContinuityPlan, "H3LLMSegmentPlan": H3LLMSegmentPlan, "H3UNETLoaderGate": H3UNETLoaderGate}
NODE_DISPLAY_NAME_MAPPINGS = {"H3LLMContinuityPlan": "H3 LLM Continuity Plan (uncensored)",
                              "H3LLMSegmentPlan": "H3 LLM Segment Plan (9B, no marker)",
                              "H3UNETLoaderGate": "H3 UNET Loader Gate (after LLM plan)"}
