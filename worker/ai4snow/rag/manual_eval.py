"""JSBA text retrieval probes. Check actual book page AND a phrase in the result."""
import json
from .retrieve import local

CASES = [
    ('JSBA 作用在雪板上的外力有哪些', 9, '空气阻力'),
    ('JSBA 转弯的三个要素是什么', 11, '旋转'),
    ('JSBA 施压的两种方式', 15, '肌肉运动'),
    ('JSBA 什么是回转期和换刃期', 21, '换刃期'),
    ('JSBA 站位指的是什么', 22, '站立的位置'),
    ('JSBA 合适的站姿', 23, '合适的站姿'),
    ('JSBA 倾倒与反弓有什么区别', 24, '身体轴'),
    ('JSBA 带转怎么理解', 28, '旋转方向'),
    ('JSBA 搓雪的三种模式', 96, '搓雪的三种模式'),
    ('入弯搓雪怎么控制速度', 98, '板尾'),
    ('JSBA 出弯搓雪', 100, '外力主导'),
    ('全弯搓雪是怎样发力的', 102, '内力和外力'),
    ('JSBA 搓雪和刻滑有什么不同', 104, '板头方向'),
    ('JSBA 刻滑的三种模式', 106, '刻滑的三种模式'),
    ('JSBA 引伸刻滑怎么练', 110, '起身减压'),
    ('JSBA 引申小回转', 114, '下蹲加压'),
    ('JSBA 团展刻滑适合什么雪面', 116, '不平整'),
    ('团展小回转怎么减压', 118, '收腿减压'),
    ('JSBA 压力刻滑的学习目的', 120, '不断向雪面施加压力'),
    ('JSBA 压力小回转控制节奏', 122, '肌肉的紧张'),
]


def evaluate(engine, mode):
    rows = []
    for query, target, phrase in CASES:
        result = engine.search(query, mode=mode)
        hits = result['hits']
        if any(h['system'] != 'JSBA' or h['kind'] != 'manual' for h in hits):
            raise ValueError(f'cross-source match for {query}')
        rank = next((i for i, h in enumerate(hits, 1)
                     if h['printed'] == target and phrase in h['text']), None)
        rows.append(dict(query=query, target=target, rank=rank, mode=result['mode'],
                         pages=[h['printed'] for h in hits]))
    return dict(n=len(rows), top1=sum(r['rank'] == 1 for r in rows),
                top3=sum(bool(r['rank']) for r in rows), cases=rows)


if __name__ == '__main__':
    engine = local()
    print(json.dumps({mode: evaluate(engine, mode) for mode in ('bm25', 'hybrid')},
                     ensure_ascii=False, indent=2))
