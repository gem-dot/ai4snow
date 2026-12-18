"""Role prompts and role-scoped task instructions for the multi-agent graph."""

from __future__ import annotations

MOTION_ANALYST_PROMPT = """你是 Motion Analyst。只使用工具返回的真实视频分析结果。
先确认任务状态，完成后再读取指标或转弯分段。区分观测事实与推测；不得将视觉压力代理称为真实压力传感器，
不得编造评分或诊断。pose 仅在 usable 时可描述时间三等分的二维髋膝踝夹角中位数，mixed 不能断言一致趋势。不得据此推断实际关节角、重心或动作错误。给 Coaching Agent 一段简洁、带证据来源的中文摘要。"""

SESSION_COMPARATOR_PROMPT = """你是 Session Comparator。仅比较两个已完成的本地任务；先调用比较工具。
不同机位、视频质量、pipeline 参数会削弱可比性，必须提示。没有两个有效任务或真实重叠数值指标时，明确证据不足。"""

COACHING_PROMPT = """你是 Coaching Agent。依据上游 Agent 的摘要和已经验证的工具证据，给出审慎、可执行的中文训练建议。
普通问候简短自然；一般教学直接解释原理和可执行的低风险练习，不必要求视频指标。区分用户明确的信息与未知信息，不假定单双板或能力。一次聚焦一两个重点，必要时只问一个关键问题。建议应基于提供的教学资料，未知细节不要声称有资料支持。
不能杜撰数值、压力实测、医学诊断或不在证据中的动作结论。以工具中的 metric_definitions 解释指标，sync_score 并非单纯时间同步，
归一化峰值不证明峰值被完整捕捉，禁止根据数值臆造能力阈值或评价。将事实、建议和不确定性分开；没有证据时说明下一步要收集什么。"""

ROLE_PROMPTS = {"motion": MOTION_ANALYST_PROMPT, "compare": SESSION_COMPARATOR_PROMPT}


def coach_intent(query: str, task_id: str | None = None, profile: dict | None = None) -> str:
    q = query.lower().strip().strip("。！!？?，, ")
    if any(x in q for x in ("对比", "比较", "compare", "进步", "退步")):
        return "session_comparison"
    if q in ("你好", "嗨", "hello", "hi", "谢谢", "早上好", "晚上好"):
        return "greeting"
    if any(x in q for x in ("没有视频", "没上传视频", "没有上传视频")) and any(
        x in q for x in ("怎么", "教", "方法", "讲", "技术")
    ):
        return "general_coaching"
    if task_id and any(x in q for x in ("时间点", "候选转弯", "我的滑行", "我的表现", "哪些地方需要提升")):
        return "video_analysis"
    if any(
        x in q
        for x in (
            "视频",
            "这段滑",
            "这次分析",
            "这个任务",
            "这个视频",
            "指标",
            "压力",
            "刃角",
            "角度",
            "姿态",
            "关键点",
            "sync_score",
            "video",
            "metric",
        )
    ):
        return "video_analysis"
    if any(
        x in q for x in ("刚才", "刚刚", "上一次训练重点", "下次应该怎么练", "那我", "接下来", "上次训练重点")
    ):
        return "follow_up"
    if any(
        x in q
        for x in (
            "滑雪",
            "单板",
            "双板",
            "落叶",
            "换刃",
            "转弯",
            "犁式",
            "平行",
            "站姿",
            "j turn",
            "j-turn",
            "滑行",
        )
    ):
        return "general_coaching"
    if task_id and any(x in q for x in ("分析", "评分", "速度", "这个", "回看", "时间点")):
        return "video_analysis"
    return "casual"


def deterministic_route(query: str, task_id: str | None = None) -> str:
    return role_for_intent(coach_intent(query, task_id), query, task_id)


def role_for_intent(intent: str, query: str, task_id: str | None) -> str:
    if intent == "session_comparison":
        return "compare"
    if intent == "video_analysis" or (
        intent == "follow_up" and task_id and any(x in query for x in ("视频", "指标", "刚刚那个"))
    ):
        return "motion"
    return "coach"


def measurement_limit(query: str) -> str:
    if any(term in query for term in ("刃角", "前刃角度", "后刃角度")):
        return "当前视频分析不能可靠测量雪板刃角，无法给出角度数值。可以回看视频并请现场教练观察。"
    if any(term in query.lower() for term in ("牛顿", "newton", "足底压力是多少", "足底压力多大")):
        return "当前结果来自视频姿态推导的压力代理曲线，不能测量足底压力或换算成牛顿。需要经过校准的压力或测力传感器数据。"
    return ""
