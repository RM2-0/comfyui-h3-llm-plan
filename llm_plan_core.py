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
    # Post-fix: some small-model plans only replace parts of the [Continuation]
    # block and leave "画布表面进入画中世界"/"本段开场就是 Part 1 最后" in place.
    # Strip those residual start-state lines deterministically; never touch shots.
    _fixed = []
    for line in out_lines:
        if re.match(r"^\[Shot \d+\]", line):
            _fixed.append(line); continue
        if (line.startswith("[Continuation]") or "从画布表面进入画中世界" in line
                or "本段开场就是 Part 1 最后" in line or "继续穿过画框" in line or "油彩薄膜" in line):
            _fixed.append(_FIELD)
            continue
        # Remove residual first-scene parentheticals (e.g. "（深灰极简美术馆，…）")
        # that a small model may leave inside an otherwise normalized sentence.
        line = re.sub(r"（[^）]*(?:美术馆|gallery)[^）]*）", "", line)
        line = re.sub(r"\([^)]*(?:美术馆|gallery)[^)]*\)", "", line)
        _fixed.append(line)
    out = "\n".join(_fixed) + "\n"
    def shots(t): return [l for l in t.splitlines() if re.match(r"^\[Shot \d+\]", l)]
    checks = {
        "shots_identical": shots(text) == shots(out),
        "no_reference_def_header": "参考图定义" not in out,
        "no_first_frame_term": "唯一首帧图" not in out and "是唯一首帧图" not in out,
        "no_zero_opening": "0.0s 构图从它开始" not in out,
        "no_old_continuation": "本段开场就是 Part 1 最后" not in out,
        "no_canvas_entry": "从画布表面进入画中世界" not in out and "继续穿过画框" not in out and "油彩薄膜" not in out,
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


SEG_SYS = """你是 30 秒提示词的第二窗口边界选择器。H3-MC 每段按 17.0s 采样（413f），Geiru drop 剪掉末 17 帧，实际交付首段 396f = 16.5s 接缝；窗口2 的提示词要从 14.0s 的事件开始，提前 2.5s 作为重叠，避免接缝回滚。
只能从候选列表中选择一个“窗口2提示词起点锚点”，不能改写、不能创作。选择“起点时间在 13.5–14.5s 的候选（目标 14.0s）”；不要选 10s 的 Beat 开头，也不要选 17s 或 20s 的事件。
只输出 JSON：{"index": 整数, "reason": "中文一句"}。"""


def _event_candidates(text, low=10.0):
    """Extract candidate window-2 start anchors from time-coded events. Returns
    [(seconds, anchor_text)]. The anchor is a verbatim substring starting at an
    event/time expression, so code can cut the original prompt without rewriting."""
    import re as _re
    pat = _re.compile(r'(At(?: about)?\s+)(\d{1,2}):(\d{2}(?:\.\d+)?)')
    out, seen = [], set()
    for m in pat.finditer(text):
        s = int(m.group(2)) * 60 + float(m.group(3))
        if s < low:
            continue
        a = text[m.start():m.start() + 80].split('\n')[0].strip()
        if not a or a in seen:
            continue
        seen.add(a)
        out.append((s, a))
    return out


def segment_prompt(text, model=None, host=None):
    """Choose the 14.0s overlap anchor with 9B, then cut the original prompt deterministically.
    H3-MC samples a 17.0s window (413f on the 24fps grid); Geiru drop trims the
    last 17 frames, so the delivered first clip is 396f = 16.5s. Starting part2
    at 14.0s gives a 2.5s prompt-overlap before the 16.5s seam. Does not rewrite
    any action text. Returns (part1, part2, plan)."""
    model = model or "s1gnature/qwen3.5-uncensored:9b-q4_k_m"
    host = host or "http://127.0.0.1:11435"
    cands = _event_candidates(text)
    if not cands:
        raise ValueError("LLM segment failed: no time-coded event candidates")
    listing = "\n".join(f"{i}: {s:.2f}s | {a}" for i, (s, a) in enumerate(cands))
    content, _, dt = chat(
        [{"role": "system", "content": SEG_SYS},
         {"role": "user", "content": "候选（index: 时间, 文本）:\n" + listing}],
        model=model, host=host, fmt="json", num_ctx=8192, num_predict=256, timeout=300,
    )
    plan = {"action": "segment", "seconds": round(dt, 2), "model": model}
    try:
        p = json.loads(content)
        idx = int(p.get("index"))
        if not (0 <= idx < len(cands)):
            raise ValueError("index out of range")
    except Exception as e:
        raise ValueError("LLM segment JSON failed: %s | %s" % (e, content[:200]))
    s, anchor = cands[idx]
    if s < 13.5:
        raise ValueError("LLM segment chose anchor %.2fs < 13.5s" % s)
    if s > 14.5:
        raise ValueError("LLM segment chose anchor %.2fs > 14.5s" % s)
    pos = text.find(anchor)
    if pos < 0 or text.count(anchor) != 1:
        raise ValueError("LLM segment anchor not unique: %r" % anchor[:80])
    part1, part2 = text[:pos], text[pos:]
    if not part1.strip() or not part2.strip():
        raise ValueError("LLM segment produced empty part")
    plan.update({"cut_time": 14.0, "h3_window": 17.0, "seam_time": 16.5,
                 "trim_frames": 17, "delivered_first_frames": 396,
                 "anchor": anchor, "anchor_seconds": s,
                 "anchor_index": idx, "char_pos": pos, "part1_chars": len(part1),
                 "part2_chars": len(part2), "candidates": len(cands)})
    return part1, part2, plan
