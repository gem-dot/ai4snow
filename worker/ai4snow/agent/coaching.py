"""Small, source-linked coaching knowledge and conservative session context."""
from __future__ import annotations

import re

SOURCE_BOARD = 'https://thesnowpros.org/wp-content/uploads/2026/10/PSIA-AASI_National_Snowboard_Activities_List_v1.0_10_26.pdf'
SOURCE_SKI = 'https://www.thesnowpros.org/download/alpine-ski-PG-jan24.pdf'

def skill(id, discipline, level, terms, goal, drill, prerequisite):
    return dict(skill_id=id, discipline=discipline, applicable_level=level, keywords=terms,
                prerequisites=prerequisite, learning_goal=goal,
                common_observations='先观察速度控制、平衡和停止能力；不要假定用户有某个错误。',
                possible_explanations='不稳定可能与动作、坡度或雪况有关，需现场确认。',
                safe_drills=drill, verification_method='在可控速度下重复并观察能否稳定停止；必要时请现场教练核查。',
                limitations='一般教学知识，不证明当前视频或用户存在某种动作；坡度、雪况和能力须现场确认。',
                sources=[SOURCE_BOARD if discipline == 'snowboard' else SOURCE_SKI], version='1.0 / 2026-11')

SKILLS = [
 skill('board_balance','snowboard','beginner',('站姿','平衡','重心'),'在板上保持可调整的平衡','平地练习自然屈伸和重心回到板上，再在平缓初学区短距离练习。','安全站立与停止'),
 skill('board_edge','snowboard','beginner',('刃','侧滑','换刃'),'逐步体验前后刃与速度控制','先在缓坡分别练习两侧边刃的侧滑与停住；在掌握停止之后再由教练协助连接转弯。','两侧安全停止'),
 skill('board_leaf','snowboard','beginner',('落叶','飘'),'在可控侧滑中改变行进方向','在宽阔缓坡先练侧滑和停止，再轻微改变身体重心向左或右横移，速度增加时先停止；两侧分别练习。','能够侧滑并停止'),
 skill('board_jturn','snowboard','beginner',('j turn','j-turn','j弯'),'从直滑过渡到横坡停住','在足够平缓、空旷的位置，在现场教练指导下由短距离直滑逐步转向横坡并停住。','直滑与停止'),
 skill('board_turn','snowboard','beginner',('转弯','节奏','连续'),'以可控速度逐步连接转弯','先分别完成单个转弯并停稳，再在适合的缓坡连接两个转弯，观察速度与节奏。','两侧单个转弯与停止'),
 skill('ski_balance','alpine_ski','beginner',('站姿','平衡','重心'),'保持可调整的双板平衡','在平地感受脚底支撑与踝膝屈伸，再在初学区练习滑行和停止。','安全停止'),
 skill('ski_wedge','alpine_ski','beginner',('犁式','转弯'),'在低速下控制双板转弯形状','在平缓初学区练习犁式滑行和停住，再在教练指导下练习单个转弯。','犁式停止'),
 skill('ski_parallel','alpine_ski','intermediate',('平行','节奏','阶段'),'在控制速度的前提下逐步过渡平行转弯','在能稳定犁式转弯后，在合适缓坡由教练观察转弯并逐渐尝试双板平行。','稳定犁式转弯'),
]

def update_profile(existing, query):
    p = dict(existing or {})
    # Keep only positive, explicit user statements; negations clear stale values.
    for name in ('discipline', 'skill_level'):
        p.setdefault(name, {'value':'unknown','source':'unknown'})
    for name in ('training_goal','current_technique','terrain','riding_stance'):
        p.setdefault(name, {'value':None,'source':'unknown'})
    clauses = re.split(r'[，,。；;！!？?]|但是|但|而是|(?=我是)|(?=改练)', query)
    previous = p['discipline'].get('value', 'unknown')
    for clause in clauses:
        negative = bool(re.search(r'不再|不是|不学|不练|不想|不打算|别练|不要|取消|放弃|停止|改掉', clause))
        mentions = [(v, term) for v, term in [('snowboard','单板'),('alpine_ski','双板')] if term in clause]
        if len(mentions) == 1:
            value, term = mentions[0]
            explicit = bool(re.search(r'我|学|滑|改|换|练|是', clause))
            if negative and p['discipline'].get('value') == value:
                p['discipline']={'value':'unknown','source':'user_correction'}
            elif explicit and not negative:
                p['discipline']={'value':value,'source':'user_explicit'}
        for value, cues in [('beginner',('初学者','刚开始学','新手','零基础')),('intermediate',('我是中级','中级水平')),('advanced',('我是高级','高级水平'))]:
            if any(cue in clause for cue in cues) and not negative:
                p['skill_level']={'value':value,'source':'user_explicit'}
        cues = ('落叶飘','换刃','犁式','平行转弯','j turn','J turn')
        for cue in cues:
            if cue in clause:
                for field in ('current_technique','training_goal'):
                    if negative:
                        if p[field].get('value') == cue: p[field]={'value':None,'source':'user_correction'}
                    else:
                        p[field]={'value':cue,'source':'user_explicit'}
                break
    if p['discipline']['value'] != previous and previous != 'unknown':
        for field in ('training_goal','current_technique','riding_stance'):
            if not any(p[field].get('value') and str(p[field]['value']) in part and not re.search(r'不再|不是|不学|不练|不想|不打算|别练|不要|取消|放弃|停止', part) for part in clauses):
                p[field]={'value':None,'source':'user_correction'}
    return p

def relevant_skill(query, profile):
    discipline=profile.get('discipline',{}).get('value','unknown')
    technique=profile.get('current_technique',{}).get('value') or ''
    text=(query+' '+technique).lower()
    candidates=[s for s in SKILLS if any(term.lower() in text for term in s['keywords']) and (discipline=='unknown' or s['discipline']==discipline)]
    level=profile.get('skill_level',{}).get('value','unknown')
    if level == 'beginner': candidates=[s for s in candidates if s['applicable_level']=='beginner']
    # A named technique may select general knowledge but must not alter profile.
    if discipline=='unknown' and ('落叶' in text or 'j turn' in text or 'j-turn' in text): candidates=[s for s in candidates if s['discipline']=='snowboard']
    if discipline=='unknown' and len({s['discipline'] for s in candidates})>1: return None
    return candidates[0] if candidates else None
