"""Post-tuning diagnostic: exact target passage in the Chinese edition, no pass threshold."""
import json

from .evaluate import evaluate
from .retrieve import local

# These target a narrower passage than the topic-level development checks.
PROBES = [
    ('单板站姿看着没问题，但是身体很僵，为什么还是没法保持平衡？', [45], '僵硬'),
    ('CASI 为什么用腿带着雪板转会比较灵敏？', [48], '较低的关节'),
    ('单板用刃时，坡的陡缓和转弯半径对角度有影响吗？', [49], '转弯半径'),
    ('CASI 如果只靠身体往弯内倒，什么时候会不够用？', [50], '倾斜'),
    ('CASI 屈伸两条腿能不能调节滑行时的压力？', [51], '伸展双腿'),
    ('CASI 熟练的人是更早还是更晚给板子施加压力？', [53], '更早'),
    ('单板新手以前玩过滑板，这能帮我决定哪只脚放前面吗？', [69], '滑板'),
    ('单板做落叶飘时，前刃和后刃是不是都得练？', [80], '两种'),
    ('CASI 进阶落叶飘走的是弧线还是斜着横移？', [81], '弧线'),
    ('单板转弯时从一个刃到另一个刃，中间板底要不要放平？', [84,85], '平板'),
    ('单板刻滑时为什么有些板能画出更窄的弯？', [97], '半径越小'),
    ('单板过雪包如何让板子贴住雪面？', [110], '保持接触'),
]

if __name__ == '__main__':
    engine = local()
    print(json.dumps({mode: evaluate(engine, mode, PROBES, []) for mode in ('bm25','hybrid')},
                     ensure_ascii=False, indent=2))
