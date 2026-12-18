"""Checked targets in the two local editions. Development regression, not held-out data."""
import json
from statistics import median
from time import perf_counter

from .retrieve import local

# (query, acceptable PDF pages, required phrase in the selected chunk)
GUIDE = [
    ('CASI 站姿和平衡怎么理解', [43], '站姿'),
    ('CASI 下半身旋转的动作', [48], '旋转'),
    ('CASI 什么是用刃', [49], '用刃'),
    ('CASI 反弓和倾斜有什么关系', [50], '折叠'),
    ('CASI 压力是什么技能', [51], '感知'),
    ('CASI 怎么通过压力控制速度', [53], '速度'),
    ('CASI 时机和协调性是什么', [55], '协调'),
    ('CASI 快速入门五步概述', [66], '目标'),
    ('单板初学者的自然站姿', [70,43], '站姿'),
    ('CASI 单脚滑板式移动', [71], '单脚'),
    ('单板直线滑行要点', [73,74], '直线滑行'),
    ('CASI 落叶飘怎么滑', [79,80], '钟摆'),
    ('单板落叶飘换方向时总停，应该关注什么？', [80], '避免在改变方向时停止'),
    ('CASI 加强版落叶飘', [81,82], '加强版'),
    ('单板换刃的正确顺序', [85], '换刃顺序'),
    ('CASI 刻滑转弯入门', [97,98], '刻滑'),
    ('CASI 反脚滑行怎么开始', [101,102], '反脚'),
    ('CASI what is edging?', [49], 'edging'),
    ('CASI pressure control for speed management', [53], 'speed'),
    ('CASI timing and coordination', [55], 'timing'),
    ('CASI What is a power pendulum?', [81,82], 'power pendulum'),
    ('CASI 英文版普通落叶飘', [79,80], 'pendulum'),
    ('CASI introduction to carving', [97,98], 'carv'),
    ('CASI straight running', [73,74], 'straight'),
]
# Separate paraphrases, added after selecting the default ranking method.
EXTENSION = [
    ('CASI 怎么让身体保持动态平衡？', [43,45,108], '平衡'),
    ('CASI 板头朝哪边，如何判断前脚？', [69], '前脚'),
    ('CASI 如何在推坡滑行时控制速度？', [75,76,77,78], '速度'),
    ('CASI 初学者如何把两个转弯连得流畅？', [87,88], '转弯'),
    ('CASI 刻滑留下的轨迹像铅笔线吗？', [97], '铅笔线'),
    ('CASI 雪包地形如何吸收起伏？', [110], '吸收'),
    ('CASI 雪板的有效刃与板腰', [184], '板腰'),
    ('CASI 转弯中下半身怎么失重和调节压力？', [51,52], '压力'),
    ('CASI how to manage speed with pressure?', [53], 'speed'),
    ('CASI how does the board change direction with edging?', [49], 'direction'),
    ('CASI how to ride switch for the first time?', [101,102], 'switch'),
    ('CASI how do I move across the slope with a pendulum?', [79,80], 'pendulum'),
]
BADGES = [
    ('JSBA 一级自由滑', 1, 'フリー'), ('JSBA 一级大弯', 1, 'ロング'),
    ('JSBA 1級 ショート', 1, 'ショート'), ('JSBA 二级自由滑', 2, 'フリー'),
    ('JSBA 二级长弯', 2, 'ロング'), ('JSBA 二级短弯看什么', 2, 'カービングターンショート'),
    ('JSBA 三级大弯', 3, 'ロング'), ('JSBA 三级小弯', 3, 'ショート'),
    ('JSBA 四级长弯', 4, 'ロング'), ('JSBA 四级中弯', 4, 'ミドル'),
    ('JSBA 五级连续转弯', 5, '連続'), ('JSBA 五级停止', 5, '停止'),
]
NEGATIVE = ['双板平行式转弯', '我的视频压力多大', 'CASI 火星地质', 'JSBA 新教程第90页怎么说',
            'JSBA 六级大弯', 'JSBA 三级自由滑', '你好', 'JSBA TECH.TEST 一级短弯',
            'CASI 我的足底压力是多少', 'JSBA 一级跳台考核标准', 'JSBA 二级短弯如何训练',
            'CASI 中文教材第999页']


def evaluate(engine, mode, guide=GUIDE, badges=BADGES):
    rows, times = [], []
    for i, (q, target, phrase) in enumerate(guide + badges):
        t = perf_counter()
        response = engine.search(q, mode=mode)
        times.append((perf_counter()-t)*1000)
        hits = response['hits']
        rank = None
        for n, hit in enumerate(hits, 1):
            if i < len(guide):
                match = (hit['lang'] == ('zh' if any('一' <= ch <= '鿿' for ch in q) and '英文' not in q else 'en') and hit['pdf_page'] in target
                         and phrase.lower() in hit['text'].lower())
            else:
                match = hit['grade'] == target and phrase in hit['title']
            if match:
                rank = n
                break
        rows.append(dict(query=q, target=target, rank=rank, mode=response['mode'], ids=[h['id'] for h in hits]))
    def scores(data):
        ranks = [r['rank'] for r in data if r['rank']]
        return dict(n=len(data), top1=ranks.count(1), top3=len(ranks),
                    mrr3=round(sum(1/r for r in ranks)/len(data), 4) if data else None)
    negatives = [q for q in NEGATIVE if engine.search(q, mode=mode)['hits']]
    return dict(casi=scores(rows[:len(guide)]), jsba=scores(rows[len(guide):]),
                total=scores(rows), negative_count=len(NEGATIVE), false_matches=negatives,
                median_ms=round(median(times[:len(guide)]),2),
                dense_queries=sum(r['mode']=='hybrid' for r in rows), cases=rows)


if __name__ == '__main__':
    engine = local()
    results = {mode: evaluate(engine, mode) for mode in ['bm25','hybrid']}
    results.update({'extra_' + mode: evaluate(engine, mode, EXTENSION, []) for mode in ['bm25','hybrid']})
    print(json.dumps(results, indent=2, ensure_ascii=False))
