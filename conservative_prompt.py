#!/usr/bin/env python3
"""Conservative continuation prompt builder.

Rules:
- Never paraphrase or generate content. All user action/camera/style text is kept verbatim.
- L1 (default) removes only:
  1) the reference-image definition block (which calls Picture 1 the first frame),
  2) the detailed-description sentence that starts at the gallery/first frame,
  and adds a fixed continuation header + a role-only reference line.
- L2 additionally removes only the summary opening-state phrase "from hyper-real gallery
  photography, through the canvas, into ..." and the "继续穿过画框/油彩薄膜，" clause.
- A diff is emitted so a reviewer can verify no other text changed.
"""
import argparse, json, re
from pathlib import Path

FIXED_ROLE = (
    "参考图使用方式：\n"
    "<Picture 1> 仅作为人物外观与画风参考，不是本段首帧；不要取参考图的背景或构图。"
    "本段紧接 Part 1 的穿越画布，16.5s 接缝处不切镜；全程严格一镜到底、连续摄影机运动、"
    "无切镜、无隐藏剪辑、无画面跳跃、无硬切、无闪白、无淡入淡出、无瞬移、无画风突然跳变；"
    "无对白、无旁白、无字幕、无文字、无Logo、无水印；只有画中世界环境、脚步、花瓣/颜料/笔触、"
    "柔和氛围音乐与自然声；不要说话声/人声旁白；无多余人物；每只手五根手指；人体结构正常；"
    "摄影机不得穿过实体墙壁或人物。\n"
    "本段从上一段最后一帧继续；不重新开场、不回放、不重新入画。"
)

FIXED_ROLE_HANDOFF = (
    "参考图使用方式：\n"
    "<Picture 1> 是本段首帧：上一段最后一帧；本段 0.0s 从 <Picture 1> 继续，不重新开场、不回放、不重新入画。\n"
    "<Picture 2> 仅作为人物外观与画风参考，不要取参考图2的背景或构图。"
    "本段紧接 Part 1 的穿越画布，16.5s 接缝处不切镜；全程严格一镜到底、连续摄影机运动、"
    "无切镜、无隐藏剪辑、无画面跳跃、无硬切、无闪白、无淡入淡出、无瞬移、无画风突然跳变；"
    "无对白、无旁白、无字幕、无文字、无Logo、无水印；只有画中世界环境、脚步、花瓣/颜料/笔触、"
    "柔和氛围音乐与自然声；不要说话声/人声旁白；无多余人物；每只手五根手指；人体结构正常；"
    "摄影机不得穿过实体墙壁或人物。"
)

DETAILED_START_RE = re.compile(
    r"参考图 <Picture 1> 是唯一首帧图/参考图：0\.0s 构图从它开始（[^）]*）；"
)

SUMMARY_OPENING = (
    "from hyper-real gallery photography, through the canvas, into a three-dimensional "
    "impasto oil-painting world."
)


def build_l1(text: str, handoff: bool = False):
    """Return (new_text, diff). Only the allowed start-state spans are replaced."""
    diff = []
    # 1) reference definition block: from the "参考图定义" line up to the blank line before summary:
    m = re.search(
        r"^\s*参考图定义.*?(?=^\s*(?:summary:|PART 2 OF 2|detailed_description:|\[Shot))",
        text, flags=re.S | re.M)
    if not m:
        raise ValueError("reference-definition block not found")
    removed_def = m.group(0)
    role = FIXED_ROLE_HANDOFF if handoff else FIXED_ROLE
    out = text[:m.start()] + role + "\n\n" + text[m.end():]
    diff.append({"kind": "remove_reference_first_frame_block", "old": removed_def[:160] + " ...",
                 "old_chars": len(removed_def), "new": role[:160] + " ...", "new_chars": len(role)})
    # 2) detailed-description first-frame sentence
    m = DETAILED_START_RE.search(out)
    if m:
        old = m.group(0)
        new = "本段 0.0s 从 <Picture 1> 继续；" if handoff else "本段 0.0s 从上一段最后一帧继续；"
        out = out[:m.start()] + new + out[m.end():]
        diff.append({"kind": "replace_detailed_start", "old": old, "old_chars": len(old), "new": new,
                     "new_chars": len(new)})
    else:
        diff.append({"kind": "replace_detailed_start", "skipped": "no detailed 0.0s gallery sentence"})
    return out, diff


def build_l2(text: str, handoff: bool = False):
    out, diff = build_l1(text, handoff=handoff)
    # Only opening-state phrases in the summary describing the already-completed gallery passage.
    if SUMMARY_OPENING in out:
        out = out.replace(SUMMARY_OPENING, "continuing inside a three-dimensional impasto oil-painting world.", 1)
        diff.append({"kind": "remove_summary_gallery_opening", "old": SUMMARY_OPENING,
                     "new": "continuing inside a three-dimensional impasto oil-painting world."})
    old = "继续穿过画框/油彩薄膜，"
    if old in out:
        out = out.replace(old, "继续，", 1)
        diff.append({"kind": "remove_summary_frame_pass_opening", "old": old, "new": "继续，"})
    return out, diff



CONTINUATION_RE = re.compile(r"\[Continuation\][^\n]*")
FIELD_CONTINUATION = (
    "[Continuation] local 0.000–1.625s（global 16.5–18.125）：本段开场就是 Part 1 最后画面的延续，"
    "接缝处不切镜、不回放、不重复；女子已在花海小径上，镜头紧跟她的肩部；"
    "花海、蜿蜒河流、远山、蓝金旋涡天空逐渐呈现三维空间层次；摄影机连续、不切镜、不瞬移；"
    "无对白；无文字；只有画中世界环境/油彩/花瓣/脚步与氛围音乐。"
)


def build_l3(text: str, handoff: bool = False):
    """L2 + replace only the already-completed gallery/frame-crossing opening text
    in summary and [Continuation] with a field-state continuation. Shot 1-3 action text
    is kept verbatim. No new action beats are invented.
    """
    out, diff = build_l2(text, handoff=handoff)
    # summary: remove the already-completed '穿越画布...继续...进入' start state
    old_sum = "本段紧接 Part 1 的 12–16.5s 穿越画布：16.5s 接缝不切镜、不回放，继续，进入立体花海/河流/远山；"
    new_sum = "本段紧接 Part 1 最后一帧：16.5s 接缝不切镜、不回放；画面已在立体花海/河流/远山中继续；"
    if old_sum in out:
        out = out.replace(old_sum, new_sum, 1)
        diff.append({"kind": "normalize_summary_start_state", "old": old_sum, "new": new_sum})
    m = CONTINUATION_RE.search(out)
    if m:
        old_cont = m.group(0)
        out = out[:m.start()] + FIELD_CONTINUATION + out[m.end():]
        diff.append({"kind": "normalize_continuation_start_state", "old": old_cont[:200] + " ...",
                     "old_chars": len(old_cont), "new": FIELD_CONTINUATION[:200] + " ...",
                     "new_chars": len(FIELD_CONTINUATION)})
    else:
        diff.append({"kind": "normalize_continuation_start_state", "skipped": "no [Continuation] line"})
    # dursweep-style single-paragraph Part2: no summary:/[Continuation], but still has a
    # completed gallery/frame crossing at its opening. Normalize only that opening.
    old_generic = (
        "本段开场就是 Part 1 最后穿画框、油彩薄膜、进入立体画中世界的延续，接缝处不切镜、不重开、不回放；"
        "女子/镜头继续穿过画框，油彩薄膜沿身体展开；彩色颜料掠过镜头边缘；"
        "平面油画连续延伸为立体花海/蜿蜒河流/远山/蓝金旋涡天空；"
    )
    new_generic = (
        "本段开场就是 Part 1 最后一帧的延续，接缝处不切镜、不重开、不回放；"
        "女子已在立体花海/蜿蜒河流/远山/蓝金旋涡天空之中；"
    )
    if old_generic in out:
        out = out.replace(old_generic, new_generic, 1)
        diff.append({"kind": "normalize_generic_frame_opening", "old": old_generic, "new": new_generic})
    if not any(d.get("kind") in ("normalize_summary_start_state", "normalize_continuation_start_state", "normalize_generic_frame_opening") and "old" in d for d in diff):
        diff.append({"kind": "generic_opening", "skipped": "no recognized completed-transition opening; left unchanged"})
    return out, diff


FIRST_FRAME_ANCHOR_PATTERNS = [
    "首帧图",
    "0.0s 构图从它开始",
    "参考图 <Picture 1> 是唯一首帧图",
    "唯一首帧图/参考图",
    "first frame",
    "first-frame",
]


def has_start_anchor(text: str) -> bool:
    return any(x in text for x in FIRST_FRAME_ANCHOR_PATTERNS)


def build_auto(text: str, handoff: bool = False):
    """Sample-agnostic policy: only edit when the prompt explicitly re-anchors the
    second window to a first frame / 0.0s opening. If the prompt already continues
    from the previous frame (food/horror/one_take style), leave it byte-identical.

    Returns (new_text, diff_list, action) where action is 'noop' or 'l3'.
    """
    if not has_start_anchor(text):
        return text, [{"kind": "noop",
                       "reason": "no reference-first-frame / 0.0s opening anchor found; prompt already continues from previous frame"}], "noop"
    out, diff = build_l3(text, handoff=handoff)
    return out, diff, "l3"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="src", required=True)
    ap.add_argument("--out", dest="dst", required=True)
    ap.add_argument("--diff", required=True)
    ap.add_argument("--mode", choices=["auto", "l1", "l2", "l3"], default="auto")
    ap.add_argument("--handoff", action="store_true", help="Picture 1 is the previous last frame; Picture 2 is character reference")
    a = ap.parse_args()
    source = Path(a.src).read_text(encoding="utf-8")
    action = a.mode
    if a.mode == "auto":
        new, diff, action = build_auto(source, handoff=a.handoff)
    elif a.mode == "l1":
        new, diff = build_l1(source, handoff=a.handoff)
    elif a.mode == "l2":
        new, diff = build_l2(source, handoff=a.handoff)
    else:
        new, diff = build_l3(source, handoff=a.handoff)
    Path(a.dst).parent.mkdir(parents=True, exist_ok=True)
    Path(a.dst).write_text(new, encoding="utf-8")
    report = {
        "source": str(a.src), "output": str(a.dst), "mode": a.mode, "handoff": a.handoff, "action": action,
        "source_chars": len(source), "output_chars": len(new),
        "source_bytes": len(source.encode("utf-8")), "output_bytes": len(new.encode("utf-8")),
        "allowed_changes": diff,
        "policy": "No action/camera/character/style sentences rewritten; only start-state spans removed/replaced.",
    }
    Path(a.diff).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("source_chars", "output_chars", "mode")}, ensure_ascii=False))
    for d in diff:
        print("CHANGE", d["kind"], "old_chars", d.get("old_chars"), "new_chars", d.get("new_chars"))


if __name__ == "__main__":
    main()
