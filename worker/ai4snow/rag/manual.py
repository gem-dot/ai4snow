"""Chinese JSBA excerpt. Pagination is specific to this two-up PDF."""
from pathlib import Path

from .chunk import Chunk, clean
from .index import digest

FILE = 'JSBA技术滑行手册.pdf'
SHA256 = 'e7901585d51b1cdf341117cd8b98d7b06ec133e6681aa9fbde2229ce58c8b274'
# First printed page of each PDF spread, visually checked against the footers.
SPREADS = [
    (6, '平衡', '单板滑雪是平衡运动'),
    (8, '平衡', '应对外力的平衡'),
    (10, '转弯的机制', '雪板为什么会弯曲、转弯的三个要素'),
    (12, '转弯的机制', '立刃'),
    (14, '转弯的机制', '施压与压力的调整'),
    (16, '转弯的机制', '旋转'),
    (18, '转弯的控制', '转弯的控制'),
    (20, '转弯的控制', '弯的形成'),
    (22, '转弯的控制', '站位和站姿'),
    (24, '转弯的控制', '倾倒与反弓'),
    (26, '转弯的控制', '屈伸'),
    (28, '转弯的控制', '带转与偏差角度'),
    (34, '技术体系', '单板滑雪的技术体系及流程'),
    (94, '进阶技术', '搓雪与刻滑的进阶技术'),
    (96, '搓雪型转弯', '搓雪的三种模式'),
    (98, '搓雪型转弯', '入弯搓雪'),
    (100, '搓雪型转弯', '出弯搓雪'),
    (102, '搓雪型转弯', '全弯搓雪'),
    (104, '进阶技术', '搓雪和刻滑的不同'),
    (106, '刻滑型转弯', '刻滑的三种模式'),
    (108, '刻滑型转弯', '基础刻滑（走刃）'),
    (110, '刻滑型转弯', '引申刻滑'),
    (112, '刻滑型转弯', '引申刻滑的重点'),
    (114, '刻滑型转弯', '引申小回转'),
    (116, '刻滑型转弯', '团展刻滑'),
    (118, '刻滑型转弯', '团展小回转'),
    (120, '刻滑型转弯', '压力刻滑'),
    (122, '刻滑型转弯', '压力小回转'),
]


def split_spread(page):
    # A PDF block can contain a heading on one side and a caption on the other.
    # Assign lines before joining wrapped text. Preserve PDF column order.
    sides = [[], []]
    captions = [[], []]
    number = page.number + 1
    for block in page.get_text('dict', flags=0)['blocks']:
        parts = {0: [], 1: []}
        for line in block['lines']:
            x, y, *_ = line['bbox']
            side = int(x >= page.rect.width / 2)
            value = clean(''.join(s['text'] for s in line['spans']))
            if value:
                # The slide export puts both style labels before both captions.
                # Only sort the single-column caption areas, not the main prose.
                if ((side and number in (17, 18, 19, 22, 24, 25, 26, 27, 29))
                        or (not side and number == 11 and x >= 270)):
                    captions[side].append((y, value))
                else:
                    parts[side].append((y, value))
        for side, lines in parts.items():
            # Keep separate captions apart if combined in one PDF block.
            last_y = None
            for y, text in lines:
                if last_y is None or y < last_y - 2 or y - last_y > 30:
                    sides[side].append(text)
                else:
                    sides[side][-1] += text
                last_y = y
    for side, lines in enumerate(captions):
        for y, text in sorted(lines):
            if text in ('八字自由式', '一顺竞技式', '前刃滑行', '后刃滑行') or not sides[side]:
                sides[side].append(text)
            else:
                sides[side][-1] += text
    return ['\n'.join(blocks) for blocks in sides]


def manual_chunks(path: Path):
    import pymupdf
    if digest(path) != SHA256:
        raise ValueError('JSBA PDF changed. Verify edition and spread pagination before indexing.')
    with pymupdf.open(path) as doc:
        if len(doc) != len(SPREADS) + 1:
            raise ValueError('unexpected JSBA page count')
        for pdf_page, (left, section, title) in enumerate(SPREADS, 2):
            for side, text in enumerate(split_spread(doc[pdf_page - 1])):
                printed = left + side
                if printed == 25:  # diagram with only three labels
                    continue
                if len(text) < 20 or len(text) > 900:
                    raise ValueError(f'check JSBA extraction on printed page {printed}')
                yield Chunk(f'jsba-manual-zh-{printed}', 'JSBA', 'zh', '中文节选',
                            path.name, section, title, text, pdf_page, printed)
