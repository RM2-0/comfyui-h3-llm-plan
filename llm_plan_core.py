#!/usr/bin/env python3
"""In-workflow LLM planner: deterministic gate + Qwen3.5-uncensored line edit-plan."""
import json, re, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from llm_client import chat
import conservative_prompt as CP

SYS = """你是“第 2 段起始状态”编辑规划器。输入是带行号的第 2 段提示词；只输出行号和行内短语替换，不输出整段新提示词。
只处理起始状态：参考图定义块（首帧图/唯一首帧图/0.0s 构图从它开始…）整块删除；[Continuation] 块（本段开场就是 Part 1 最后…穿越…）整块删除；summary/detailed 中仍有“从参考首帧/开场场景开始”或“继续穿框/油彩薄膜”的起始句用 old/new 替换为“从上一段最后一帧继续/已在当前场景中”；不得改动作、镜头、人物、服装、场景、风格、声音、时长、负向约束，不得改 [Shot N] 行。
输出 JSON：
{"action":"edit"|"noop","delete_reference_lines":[start,end]|null,"delete_continuation_lines":[start,end]|null,"replacements":[{"line":7,"old":"该行内逐字子串","new":"替换文本"}],"reason":"一句中文理由"}
行号按输入编号；start/end 闭区间。参考图块包含“参考图定义”到“参考模式”整段；若输入有 summary: 不要删 summary 行。若没有首帧图/0.0s/已完成过渡，action=noop。即使文本写了“本段延续/接缝不切镜”，只要有首帧图或 0.0s 从开场场景开始，仍 action=edit。
重要：只删参考图块和 [Continuation] 块还不够。只要 summary 仍有 from hyper-real gallery photography/through the canvas 或 本段紧接...穿越画布...继续穿过画框/油彩薄膜，或 detailed 仍有 参考图 <Picture 1> 是唯一首帧图/参考图：0.0s 构图从它开始，或单段 prompt 仍有 本段开场就是 Part 1 最后穿画框，就必须在 replacements 中把它们改写为“从上一段最后一帧继续/已在当前场景中”；只删块不改这些行会被判失败。"""


def _rng(x):
    if not x:
        return None
    if isinstance(x, int):
        return [x, x]
    if isinstance(x, (list, tuple)) and len(x) == 1:
        return [int(x[0]), int(x[0])]
    return [int(x[0]), int(x[1])]


def plan_text(text, model=None, host=None):
    """Return (new_text, plan). Raises ValueError if the plan does not validate."""
    if not CP.has_start_anchor(text):
        return text, {"action": "noop", "reason": "no first-frame/0.0s anchor; deterministic pass-through"}
    model = model or "s1gnature/qwen3.5-uncensored:9b-q4_k_m"
    host = host or "http://127.0.0.1:11436"
    lines = text.splitlines()
    numbered = "\n".join(f"{i+1}: {l}" for i, l in enumerate(lines))
    content, _, dt = chat(
        [{"role": "system", "content": SYS}, {"role": "user", "content": "带行号输入：\n" + numbered}],
        model=model, host=host, num_predict=2048, timeout=600,
    )
    try:
        plan = json.loads(content)
    except Exception as e:
        raise ValueError("LLM plan JSON parse failed: %s | %s" % (e, content[:300]))
    if plan.get("action") != "edit":
        return text, plan
    rr, cr = _rng(plan.get("delete_reference_lines")), _rng(plan.get("delete_continuation_lines"))
    for label, rg in (("ref", rr), ("cont", cr)):
        if rg and not (1 <= rg[0] <= rg[1] <= len(lines)):
            raise ValueError(f"{label} bad range {rg}")
    new_lines = list(lines)
    for r in plan.get("replacements") or []:
        ln, old, repl = r.get("line"), r.get("old"), r.get("new")
        if not isinstance(ln, int) or not (1 <= ln <= len(lines)):
            raise ValueError(f"bad line {ln}")
        if old is None or repl is None or old not in new_lines[ln - 1] or new_lines[ln - 1].count(old) != 1:
            raise ValueError(f"old not uniquely in line {ln}: {str(old)[:60]}")
        new_lines[ln - 1] = new_lines[ln - 1].replace(old, repl, 1)
    delete = set()
    if rr: delete.update(range(rr[0] - 1, rr[1]))
    if cr: delete.update(range(cr[0] - 1, cr[1]))
    out_lines = []
    for idx, line in enumerate(new_lines):
        if rr and idx == rr[0] - 1: out_lines.append(CP.ROLE_WITHOUT_FIRST_FRAME if hasattr(CP, 'ROLE_WITHOUT_FIRST_FRAME') else _ROLE)
        if cr and idx == cr[0] - 1: out_lines.append(_FIELD)
        if idx in delete: continue
        out_lines.append(line)
    out = "\n".join(out_lines) + "\n"
    def shots(t): return [l for l in t.splitlines() if re.match(r"^\[Shot \d+\]", l)]
    checks = {
        "shots_identical": shots(text) == shots(out),
        "no_reference_def_header": "参考图定义" not in out,
        "no_first_frame_term": "唯一首帧图" not in out and "是唯一首帧图" not in out,
        "no_zero_opening": "0.0s 构图从它开始" not in out,
        "no_old_continuation": "本段开场就是 Part 1 最后" not in out,
        "has_continuation": any(x in out for x in ["上一段", "上一帧"]),
    }
    bad = [k for k, v in checks.items() if not v]
    if bad:
        raise ValueError("LLM plan validation failed: %s" % ",".join(bad))
    plan["checks"] = checks
    plan["seconds"] = round(dt, 2)
    plan["model"] = model
    return out, plan

_ROLE = """参考图使用方式：
<Picture 1> 仅作为人物外观与画风参考，不是本段首帧；不要取参考图的背景或构图。本段从上一段最后一帧继续；不重新开场、不回放、不重新入画。"""
_FIELD = "本段从上一段最后一帧继续，0.0s 不重新开场；接缝不切镜、不回放、不重复；无对白、无字幕、无文字。"
