"""Layout-aware CASI page chunks and JSBA badge-test rows. Build-time only."""
import re
from dataclasses import asdict, dataclass
from pathlib import Path

JSBA_URL = "https://www.jsba.or.jp/education/badgetest/"


@dataclass(frozen=True)
class Chunk:
    id: str
    system: str
    lang: str
    edition: str
    source: str
    section: str
    title: str
    text: str
    pdf_page: int | None = None
    printed: int | None = None
    grade: int | None = None

    def record(self):
        return asdict(self)


def clean(value):
    value = re.sub(r'(?<=\w)-\n(?=[a-z])', '', value)
    value = re.sub(r'\s+', ' ', value).strip()
    return re.sub(r'(?<=[\u3000-\u9fff]) (?=[\u3000-\u9fff])', '', value)


def pack(blocks, limit):
    part = ''
    for block in blocks:
        if part and len(part) + len(block) + 1 > limit:
            yield part
            part = ''
        while len(block) > limit:
            end = max(block.rfind(sep, 0, limit) for sep in ('。', '！', '.', ' ', '•')) + 1
            if end < limit // 2:
                end = limit
            yield block[:end].strip()
            block = block[end:].strip()
        part = (part + '\n' + block).strip()
    if part:
        yield part


def page_parts(page, lang):
    # Text blocks retain column boundaries. Separate the left/right cue boxes
    # even if the PDF places both headings before their bullet lists.
    blocks = sorted(page.get_text('blocks'), key=lambda b: (b[1], b[0]))
    printed, section, title = None, '', ''
    groups = {'body': [], 'left': [], 'right': []}
    cue_y = min((b[1] for b in blocks if re.match(r'关键词[:：]|KEY WORDS:', b[4].strip())), default=9999)
    for x, y, right, _, raw, *_ in blocks:
        value = clean(raw)
        if not value:
            continue
        if y > 686 and (x < 40 or right > 540) and value.isdigit():
            printed = int(value)
            continue
        if y < 20:
            header, _, raw = raw.strip().partition('\n')
            section = clean(header)
            value = clean(raw)
            if not value:
                continue
        if not title and y < 110 and len(clean(raw.splitlines()[0])) in range(2, 64):
            title = clean(raw.splitlines()[0])
        group = 'body'
        if y >= cue_y - 2 and right - x < 280:
            group = 'left' if x < 280 else 'right'
        groups[group].append(value)
    for key, items in groups.items():
        for text in pack(items, 340 if lang == 'zh' else 850):
            if len(text) >= 12:
                label = title if key == 'body' else items[0].split('•')[0].strip()[:45]
                yield printed, section, label, text


def casi(path: Path, lang: str):
    import pymupdf
    with pymupdf.open(path) as doc:
        year = re.search(r'©\s*(\d{4})', doc[1].get_text())[1]
        for page in doc:
            for i, (printed, section, title, text) in enumerate(page_parts(page, lang)):
                num = page.number + 1
                if num <= 2 or not section:
                    continue
                yield Chunk(f'casi-{lang}-{year}-{num}-{i}', 'CASI', lang, year,
                            path.name, section, title, text, num, printed)


def jsba(path: Path):
    from bs4 import BeautifulSoup
    soup = BeautifulSoup(path.read_text(encoding='utf-8'), 'html.parser')
    heading = soup.find('h3', string=re.compile('バッジテスト実技内容'))
    if not heading:
        raise ValueError('JSBA badge table not found')
    grade, remaining = None, 0
    seen = set()
    for row in heading.find_next('table').tbody.find_all('tr'):
        if row.th:
            if remaining:
                raise ValueError('incomplete grade')
            grade = int(row.th.get_text(strip=True).removesuffix('級'))
            remaining = int(row.th.get('rowspan', 1))
        if remaining <= 0 or grade not in range(1, 6):
            raise ValueError('invalid grade')
        title, slope, points = [clean(c.get_text(' ', strip=True)) for c in row.find_all('td')]
        if not all((title, slope, points)) or (grade, title) in seen:
            raise ValueError('duplicate or incomplete row')
        seen.add((grade, title))
        remaining -= 1
        yield Chunk(f'jsba-badge-{grade}-{remaining}', 'JSBA', 'ja', 'Badge Test',
                    JSBA_URL, f'{grade}級', title, f'{slope}\n{points}', grade=grade)
    if remaining or {g for g, _ in seen} != set(range(1, 6)):
        raise ValueError('incomplete JSBA table')
