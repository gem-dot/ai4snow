"""A shared review for the tool loop and the asynchronous video handoff.

The model chooses a teaching priority and asks a review question. Measurements,
source labels, exercises and progression checks come from controlled records.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

from . import teaching_rag
from .coaching import relevant_skill
from .motion_report import review_events
from .pose_evidence import MIN_COVERAGE, MIN_SAMPLES, verified_pose


@dataclass(frozen=True)
class Focus:
    title: str
    question: str
    check: str
    terms: str


FOCI = {
    "rhythm": Focus(
        "转弯衔接",
        "前一个弯结束后，进入下一个弯时有没有明显的停顿？",
        "回看相邻弯的连接处，记录哪里需要额外停顿。弯的大小和线路不同，不必刻意追求等时。",
        "衔接|节奏|停顿|连续|流畅|换向|换刃|转弯",
    ),
    "shape": Focus(
        "弯形与控速",
        "弯尾能否沿预定线路完成转向，还是需要临时改变线路？",
        "在相似坡度和机位下复拍，核对每次出弯能否落在预想的方向并保持可控。",
        "弯形|弯尾|出弯|方向|线路|控速|速度",
    ),
    "balance": Focus(
        "动态平衡",
        "转向时，身体能否保持放松，留出继续屈伸的余量？",
        "从侧面复拍，观察转向前后踝膝是否仍能灵活调整，请现场教练核对。",
        "平衡|站姿|膝|踝|屈伸|重心|腿形|双腿|髋|雪靴|腿部",
    ),
    "edge": Focus(
        "换刃前后的控制",
        "从旧刃过渡到新刃时，滑行方向的变化是否连贯？",
        "分开回看前刃和后刃的过渡，记录哪一侧能在换向后按计划减速并停稳。",
        "刃|过渡|换向|转向",
    ),
    "leaf": Focus(
        "落叶飘换向",
        "换方向时，是先减速再横移，还是完全停下后才重新起动？",
        "分别观察向两侧横移时能否主动减速、改变方向并按意愿停住，先不追求速度。",
        "刃|横移|换向|换方|减速|停止|停顿|停住",
    ),
}

# Match concepts in the current manual hits, never assume a particular edition/page.
# Each paraphrase is limited to the teaching concept checked by both terms.
CONCEPTS = {
    "rhythm": [
        (("时机", "协调性", "持续时间"), "动作的时机既包括何时开始，也包括持续多久。"),
        (("回转期", "换刃期", "连接"), "可以把形成弯的过程和连接相邻弯的换刃过程分开观察。"),
    ],
    "shape": [(("转弯形状", "控制速度"), "弯形是调整滑行速度的一种手段。")],
    "edge": [
        (("换刃", "开始用刃", "平板"), "可把两侧用刃和中间的平板过渡分开理解。"),
        (("回转期", "换刃期", "连接"), "换刃期连接相邻的转弯，值得单独回看。"),
    ],
    "leaf": [
        (("钟摆", "改变方向时停止"), "钟摆练习可以单独观察改变方向时是否停住。"),
        (("钟摆", "压力分布", "速度控制"), "钟摆练习用来体会压力分配对方向和控速的影响。"),
    ],
    "balance": [(("平衡", "动态", "支撑面"), "平衡需要持续调整，不能靠保持一个固定姿势完成。")],
}
QUERIES = {
    "rhythm": "单板 转弯 节奏 协调性",
    "shape": "单板 连续转弯 节奏控制",
    "edge": "单板 换刃 用刃 顺序",
    "leaf": "单板 落叶飘 换方向总停",
    "balance": "单板 站姿 平衡",
}


def turn_number(query):
    match = re.search(
        r"第\s*([0-9]{1,3}|[一二两三四五六七八九十])\s*个?\s*(?:候选)?(?:转弯|弯|段(?!视频|录像|滑行))", query
    )
    if not match:
        return None
    value = match[1].replace("两", "二")
    return int(value) if value.isdigit() else "零一二三四五六七八九十".index(value)


def replay_feedback(query):
    """Only a learner's report, never a new video observation."""
    if re.search("是不是|有没有|是否|假如|如果|会不会|看不清|不确定", query):
        return None
    if re.search("停不下来|刹不住|停不稳|还不会停|不能停稳", query):
        return "stop"
    if re.search("我.{0,6}(?:能|可以)(?:稳定|主动)?停稳了", query):
        return "reset"
    if re.search("没(?:有)?(?:明显的?)?停顿|没有卡顿|衔接很顺", query):
        return "smooth"
    if re.search("有(?:点|明显的?)?停顿|会停一下|总是停|接不上|卡了一下|卡住了", query):
        return "pause"
    return None


def pose_question(query):
    return bool(re.search("膝盖|膝关节|屈膝|伸膝|弯膝|屈伸|后坐|重心|压得够|蹲得|腿弯|腿伸|膝角", query))


def personal_pose_question(query, has_prior):
    if not pose_question(query):
        return False
    if re.search("这段|视频里|这个弯|刚刚|这次|刚才|回看", query):
        return True
    if re.search("怎么练|如何练|什么意思|原理|教学|怎么学|一般|不看视频", query):
        return False
    return bool(re.search("我|视频|有没|够吗|够不够|是不是|多少度", query) or has_prior)


def is_followup(query):
    if re.search("比较|对比|换个话题|不用视频|不看视频|别的|不再|不要|取消|放弃|无关", query):
        return False
    if (
        pose_question(query)
        and re.search("我想学|通用|一般|原理|教学", query)
        and not re.search("这个弯|这段视频", query)
    ):
        return False
    if not re.search("这段|视频|刚才|这个弯|上次|那我|下次|接下来|刚刚", query) and (
        teaching_rag.requested(query) or re.search("落叶|犁式|平行转弯|换刃|站姿|小回转|大回转|卡宾", query)
    ):
        return False
    return bool(
        replay_feedback(query)
        or re.search(
            "这个弯|这一弯|刚刚那个弯|上次重点|继续练|怎么练|如何练|再练|怎么验证|如何复核|注意什么|怎么提升|下次.{0,6}(?:练|改善|重点|改进)",
            query,
        )
        or re.fullmatch(r"(?:我(?:是|练|滑|学)的?)?(?:单板|双板)(?:初学者|新手|中级|高级)?[。！! ]*", query)
    )


def teaching_request(query):
    return bool(
        re.search(
            "重点练|重点训练|练习的重点|下一次应该|怎么练|怎么改|哪里需要|提升|改进|改正|纠正|建议|训练计划|值得关注|表现怎么样",
            query,
        )
        or turn_number(query) is not None
    )


def _options(query, profile):
    board = profile["discipline"]["value"]
    technique = profile["current_technique"]["value"] or ""
    query = " ".join(
        p
        for p in re.split("，|。|,|但|改练|而是", query)
        if not re.search("不再|不要|不想|不练|取消|放弃", p)
    )
    if re.search("站姿|重心|平衡", query) or pose_question(query):
        return ["balance"]
    if re.search("控速|弯形|线路", query):
        return ["shape"]
    if "节奏" in query:
        return ["rhythm"]
    if board == "snowboard":
        for text in (query, technique):
            if "落叶" in text:
                return ["leaf"]
            if "换刃" in text:
                return ["edge"]
    return ["rhythm", "shape"]


def review_packet(state, metrics):
    """Derive a reproducible shortlist. A large residual is a replay cue, never a diagnosis."""
    query = state["user_query"]
    profile = state["coach_profile"]
    prior = state.get("prior_review", {})
    requested = turn_number(query)
    if requested is None:
        requested = prior.get("turn_id")
    options = _options(query, profile)
    if prior.get("discipline") == profile["discipline"]["value"] and (
        prior.get("focus") in options or (options == ["rhythm", "shape"] and prior.get("focus") in FOCI)
    ):
        options = [prior["focus"]]
    systems = teaching_rag.requested(query)
    if prior.get("discipline") == profile["discipline"]["value"] and not systems:
        systems = prior.get("systems", [])
    events = [e for e in review_events(metrics) if e["end_sec"] > e["start_sec"]]
    # A clipped first or last segment is a poor default for a duration comparison.
    interior = [
        e
        for e in events
        if metrics["analysis_window_start"] < e["start_frame"]
        and e["end_frame"] < metrics["analysis_window_end"]
    ]
    poses = {e["turn_id"]: verified_pose(state["task_id"], e) for e in events}
    usable = [e for e in events if (poses[e["turn_id"]] or {}).get("status") == "usable"]
    pool = [e for e in usable if e in interior] or usable or interior or events
    ranked = sorted(pool, key=lambda e: (-e["max_abs_deviation"], e["start_frame"]))
    choices = [e for e in events if e["turn_id"] == requested] if requested is not None else ranked[:1]
    pose = poses[choices[0]["turn_id"]] if choices else None
    if (
        pose
        and pose.get("pattern") in ("smaller_middle", "larger_middle")
        and options == ["rhythm", "shape"]
        and not prior
    ):
        options = ["balance"]
    feedback = replay_feedback(query)
    if feedback == "reset":
        feedback = None
    elif not feedback and prior.get("discipline") == profile["discipline"]["value"]:
        feedback = prior.get("learner_report")
    if prior.get("learner_report") == "stop" and replay_feedback(query) != "reset":
        feedback = "stop"
    if feedback in ("pause", "smooth") and ("rhythm" not in options or not prior):
        feedback = None
    contrast = None
    if choices and choices[0] in interior and not prior and not pose:
        other = min(interior, key=lambda e: (e["max_abs_deviation"], e["start_frame"]))
        if other["max_abs_deviation"] < choices[0]["max_abs_deviation"]:
            contrast = other["turn_id"]
    return {
        "task_id": state["task_id"],
        "pose": pose,
        "pose_question": pose_question(query),
        "position_question": bool(re.search("后坐|重心|前倾|后仰", query)),
        "requested_turn": requested,
        "events": events,
        "choices": [e["turn_id"] for e in choices],
        "contrast_id": contrast,
        "learner_report": feedback,
        "options": options,
        "followup": bool(prior),
        "discipline": profile["discipline"]["value"],
        "level": profile["skill_level"]["value"],
        "systems": systems,
    }


def retrieve_lessons(config, packet):
    """Query a teaching topic only. No user text, task IDs, metrics or diagnoses go to retrieval."""
    if config.rag_mode not in ("local", "http"):
        return [], "off"
    if packet["discipline"] != "snowboard":
        return [], "out_of_scope"
    topic = packet["options"][0]
    systems = packet["systems"]
    query = " ".join(systems + [QUERIES[topic]])
    if systems == ["JSBA"] and topic in ("edge", "rhythm"):
        query = "JSBA 转弯节奏 换刃期"
    profile = {"discipline": {"value": "snowboard"}, "skill_level": {"value": packet["level"]}}
    result = teaching_rag.lookup(config, query, profile, "general_coaching") or {}
    lessons = []
    for hit in result.get("hits", []):
        if hit.get("kind") != "manual" or hit.get("lang") != "zh" or not isinstance(hit.get("text"), str):
            continue
        for key in packet["options"]:
            for terms, principle in CONCEPTS[key]:
                if all(term in hit["text"] for term in terms):
                    lessons.append(
                        {
                            "focus": key,
                            "principle": principle,
                            "system": hit["system"],
                            **teaching_rag.citations([hit])[0],
                        }
                    )
                    break
    return lessons, result.get("mode", "no_match")


def prompt_for(packet, lessons):
    # No raw textbook passages in a model trace or checkpoint.
    brief = {
        **packet,
        "events": [
            {
                k: round(v, 3) if isinstance(v, float) else v
                for k, v in e.items()
                if k not in ("source", "limitation", "pose")
            }
            for e in packet["events"]
            if e["turn_id"] in packet["choices"] or e["turn_id"] == packet["contrast_id"]
        ],
        "options": {k: FOCI[k].title for k in packet["options"]},
        "lessons": [{k: l[k] for k in ("id", "principle", "focus")} for l in lessons],
    }
    return (
        "\n视频复盘证据包："
        + json.dumps(brief, ensure_ascii=False, separators=(",", ":"))
        + '\n只返回 JSON {"turn_id":整数或null,"focus":"选项键","question":"一个回看问题","ids":["教材ID"]}。'
        "选最贴合用户目标的一个 focus，优先有匹配教材的选项。turn_id 只能取 choices，空时填 null。contrast_id 仅供对照。"
        "事件只用于定位，曲线偏差不是错误。question 是给用户的观察问题，不下结论，不用数字、评分、因果、指令。"
        "pose 是当前弯等时三段的双腿二维髋膝踝投影夹角中位数。仅 usable 能描述变化，mixed 不支持一致趋势。"
        "可提问让用户慢放核对腿形与机位变化。不得推断真实关节角、重心、负荷或屈伸是否达标。"
        "learner_report 是用户口述，不当作视频事实。平衡问题关注髋膝、雪靴能否看清，衔接问题关注方向变化和停顿。"
        "只问一个能通过画面核对的细节，用“能否、是否、有没有”提问，不复述弯号，不预设动作错误。只选同一 focus 的当前教材 ID，无则空数组。"
    )


def _replay_question(key, pose):
    if key != "balance" or not pose:
        return FOCI[key].question
    if pose["status"] == "insufficient":
        return "把画面停在看不清的位置，能否同时辨认髋、膝和两只雪靴？"
    if pose["pattern"] == "mixed":
        return "换向时有没有一条腿被另一条腿挡住，或者转到了镜头侧面？"
    return "慢放到中段，髋和雪靴的间距有没有随腿形一起变化？"


def check_plan(raw, packet, lessons):
    """Reject fields independently. Free text cannot supply a measurement, diagnosis or drill."""
    if packet["learner_report"] == "stop" or (packet["requested_turn"] is not None and not packet["choices"]):
        # The graph intentionally skipped the model. No draft fields were rejected.
        return {
            "focus": packet["options"][0],
            "turn_id": next(iter(packet["choices"]), None),
            "question": "",
            "refs": [],
            "rejected": [],
        }
    rejected = []
    try:
        data = json.loads(raw.strip().removeprefix("```json").removesuffix("```"))
        if not isinstance(data, dict):
            raise ValueError
    except (ValueError, TypeError, AttributeError, RecursionError):
        data = {}
        rejected.append("format")
    key = data.get("focus")
    if key not in packet["options"]:
        key = packet["options"][0]
        rejected.append("focus")
    turn = data.get("turn_id")
    if type(turn) is not int or turn not in packet["choices"]:
        turn = next(iter(packet["choices"]), None)
        if turn is not None or data.get("turn_id") is not None:
            rejected.append("turn_id")
    question = data.get("question")
    pose = packet.get("pose")
    if isinstance(question, str):
        question = re.sub("你(?=能否|是否|有没有)", "", question.strip())
        if turn and turn_number(question) == turn:
            question = re.sub(r"^回看第[一二两三四五六七八九十0-9]+个弯时，", "", question)
    if not (
        isinstance(question, str)
        and re.fullmatch(r"[\u4e00-\u9fff，、]{6,55}[？?]", question)
        and re.search("能否|是否|有没有", question)
        and re.search(FOCI[key].terms, question)
        and not re.search("偏早|偏晚|诊断|达标|不够|过度|过多|不足|确实|过深|过浅", question)
        and (not pose or pose["status"] != "insufficient" or re.search("遮挡|看清|辨认|入镜", question))
        and not re.search(
            "危险|野雪|野外|起飞|腾空|摔倒|雪崩|悬崖|高速|受力|打分|肯定|一定|证明|应该|建议|请|尝试|需要|必须|评估|你|已经|明显|说明|既然|造成|导致|因为|错误|过早|过晚|太快|太慢|后坐|跳|陡|加速|冲|受伤|牛顿|角度|得分|实测|[零二三四五六七八九十百千万]",
            question,
        )
        and (packet.get("discipline") == "snowboard" or not re.search("单板|前刃|后刃|落叶", question))
    ):
        question = _replay_question(key, pose)
        rejected.append("question")
    ids = data.get("ids", [])
    candidates = {r["id"]: r for r in lessons if r["focus"] == key}
    refs = []
    if isinstance(ids, list) and all(isinstance(i, str) and i in candidates for i in ids):
        refs = [candidates[i] for i in dict.fromkeys(ids)]
    if set(packet["systems"]) - {r["system"] for r in refs} or (not refs and (ids or candidates)):
        rejected.append("ids")
        refs = []
    if packet["requested_turn"] is not None and turn is None:
        refs = []
    return {"focus": key, "turn_id": turn, "question": question, "refs": refs, "rejected": rejected}


def pose_details(packet):
    p = packet["pose"]
    if not p or packet["learner_report"] == "stop":
        return ""
    text = f"\n\n**候选弯 {p['turn_id']} 的投影证据**　来源 {p['source']}，第 {p['frames'][0]}–{p['frames'][1]} 帧。按时间均分三段。"
    if p["status"] == "insufficient":
        return text + "各段有效帧为 " + "、".join(f"{a}/{b}" for a, b in p["coverage"]) + "，不输出角度。"
    for label, part in zip(("前段", "中段", "后段"), p["phases"]):
        a, b = part["median_deg"]
        text += f"\n- {label}有效 {part['valid']}/{part['frames']} 帧，左右髋膝踝投影夹角中位数 {a:.1f}°、{b:.1f}°。"
    return text + "\n左右沿用姿态模型标记，不能据此认定前后脚或承重侧。"


def pose_reading(packet, event):
    p = packet["pose"]
    if not p:
        return "缺少能与这一弯对应的可靠关键点，无法评价屈伸幅度。" if packet["pose_question"] else ""
    if p["status"] == "insufficient":
        gaps = "、".join(
            name
            for name, (valid, total) in zip(("前段", "中段", "后段"), p["coverage"])
            if valid < max(MIN_SAMPLES, MIN_COVERAGE * total)
        )
        return f"这一弯的{gaps}缺少可靠的双腿关键点，不能判断屈伸变化。复拍时尽量让髋、膝和雪靴同时入镜。"
    if p["pattern"] == "mixed":
        return "把这段回放分成三等份，两条腿的画面夹角没有呈现一致、明确的中段变化。暂时无法判断是否在中段集中屈伸。"
    a, b, _ = p["phases"]
    step = (event["end_sec"] - event["start_sec"]) / (event["end_frame"] - event["start_frame"])
    start = event["start_sec"] + a["frames"] * step
    end = start + (b["frames"] - 1) * step
    smaller = p["pattern"] == "smaller_middle"
    direction, interpretation = ("小", "屈腿") if smaller else ("大", "伸腿")
    return (
        f"**画面观察**　中段（{start:.2f}–{end:.2f} 秒）两侧髋、膝、踝在画面中形成的夹角中位数都比前后段更{direction}。"
        f"\n\n**待核实的解释**　这可能对应中段{interpretation}，也可能是转向时腿与镜头的夹角变了。慢放时对照髋和雪靴的相对位置，若腿部明显侧转或互相遮挡，先保留判断。"
    )


def render_review(packet, plan, profile):
    key = plan["focus"]
    focus = FOCI[key]
    turns = packet["events"]
    chosen = next((e for e in turns if e["turn_id"] == plan["turn_id"]), None)
    lines = []
    if not chosen and packet["requested_turn"] is not None:
        return f"没有找到第 {packet['requested_turn']} 个候选转弯的有效时间段。请告诉我想回看的大致时间，避免把其他弯当成这一弯。"
    if packet["learner_report"] == "stop":
        return "你提到还不能稳定停住。先暂停连续转弯练习，请现场教练确认能主动减速和停稳，再考虑衔接。这是根据你的描述调整练习，曲线无法判断你的制动能力。"
    if packet["position_question"]:
        lines.append("当前单机位画面无法确定身体重心相对雪板的位置，也不能据此确认后坐。")
    if chosen and packet["followup"] and not packet["pose_question"]:
        lines.append(
            f"**下次的目标是{focus.title}。** 用第 {chosen['turn_id']} 段（{chosen['start_sec']:.2f}–{chosen['end_sec']:.2f} 秒）做回放对照。"
        )
        if packet["learner_report"] == "pause":
            lines.append(
                "你回看时提到有停顿。先把回放放慢，找出滑行方向不再变化的那一刻，再看下一弯从哪里开始。仅凭曲线无法判断停顿原因。"
            )
        elif packet["learner_report"] == "smooth":
            lines.append(
                "按你的回看，衔接已经顺畅。保留这个节奏，下次观察它能否重复出现，不用为了贴合参考曲线改动作。"
            )
        else:
            lines.append("**观察问题**　" + plan["question"])
    elif chosen:
        e = chosen
        lines.append(
            f"**先看第 {e['turn_id']} 个候选弯的{focus.title}**（{e['start_sec']:.2f}–{e['end_sec']:.2f} 秒）。"
        )
        reading = pose_reading(packet, e)
        if reading:
            lines.append(reading)
            if packet["pose_question"]:
                lines.append("二维投影不能给出真实膝关节角度，也没有足够依据判断蹲得够不够。")
        else:
            lines.append(
                f"从 {e['max_abs_deviation_sec']:.2f} 秒附近往前后看。这里的视觉压力代理曲线与参考曲线相差最大，适合拿来定位回放。"
            )
        lines.append("**回看时问自己**　" + plan["question"])
        other = next((v for v in turns if v["turn_id"] == packet["contrast_id"]), None)
        if other:
            timing = ""
            if key == "rhythm":
                timing = f"两段时长分别约 {e['end_sec'] - e['start_sec']:.2f} 和 {other['end_sec'] - other['start_sec']:.2f} 秒。"
            lines.append(
                f"再用第 {other['turn_id']} 段（{other['start_sec']:.2f}–{other['end_sec']:.2f} 秒）对照，它的最大偏差较小。{timing}线路和机位也会影响结果，不能据此判定哪一弯更好。"
            )
        if key == "rhythm":
            lines.append(
                "若画面里有停顿，先看它发生在出弯还是进入下一弯时。若衔接顺畅，就保留原来的节奏，不用为了缩小曲线偏差去改动作。"
            )
        elif not reading:
            lines.append("曲线只用来定位回看片段。请先用画面核对这个问题，再决定是否需要调整。")
    else:
        lines.append("目前只有汇总指标，缺少可核对的逐弯时间段。下面是通用练习，无法据此诊断个人动作。")
    if plan["refs"]:
        for ref in plan["refs"]:
            lines.append("**教学依据**　" + ref["principle"] + "（" + ref["label"] + "）")
    elif packet["systems"]:
        lines.append("这次没有足够的可核验教材引用，以下建议仅供一般练习。")
    board = packet["discipline"]
    if board == "unknown":
        lines.append("**下一步**　下一次用相近机位复拍核对。你练的是单板还是双板？")
    elif board == "alpine_ski":
        lines.append(
            "**下一步**　这套视频指标还不能判断双板专项技术。先在回放里标记每次出弯方向，再对照下一段的起始方向，看两者能否自然衔接。"
        )
    else:
        topic = {"leaf": "落叶飘", "balance": "站姿", "edge": "换刃", "rhythm": "转弯", "shape": "转弯"}[key]
        skill = relevant_skill(topic, {**profile, "current_technique": {"value": None}})
        if skill:
            drill = skill["safe_drills"]
            if key in ("rhythm", "shape") and packet["level"] in ("intermediate", "advanced"):
                drill = (
                    "在熟悉的缓坡以可控速度滑一组大小相近的弯，在每次换向时默数节拍，留意哪次衔接需要等待。"
                    if key == "rhythm"
                    else "在熟悉的缓坡选定一个出弯方向，用可控速度完成圆弧，停稳后再重复，观察线路能否复现。"
                )
            if key == "balance" and packet["pose"]:
                drill += "先比较动作能否自然重复，不需要刻意蹲得更低，也不必追求某个画面角度。"
            if packet["followup"] and chosen:
                if key == "rhythm" and packet["learner_report"] == "pause":
                    drill = "先单独完成一个弯并停稳。能稳定控速后，再由教练陪同连接两个弯，只观察连接处是否还要等一下。"
                elif key == "rhythm" and packet["learner_report"] == "smooth":
                    drill = "按原来的速度和线路重复一次，观察能否保持同样连贯的换向，不增加难度。"
                lines.append(
                    "**练习顺序**\n- 在熟悉的空旷缓坡先确认能主动减速并停稳。做不到就先请现场教练协助。\n- "
                    + drill
                    + "\n- 结束后回看相近机位的片段，对照这次的练习目标，记录哪一次最容易做到。"
                )
            else:
                lines.append("**通用练习**　" + drill + "前提是已掌握" + skill["prerequisites"] + "。")
            lines.append("**复核**　" + focus.check)
    return "\n\n".join(lines)
