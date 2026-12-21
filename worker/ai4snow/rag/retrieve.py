"""Language-aware BM25 and reciprocal rank fusion over the local corpus."""
import math
import re
import subprocess
import unicodedata
from collections import Counter, defaultdict
from functools import lru_cache

try:
    from math import sumprod
except ImportError:  # Python 3.11
    def sumprod(a, b):
        return sum(x*y for x,y in zip(a,b))

from .index import INDEX, digest, embed, load

# User vocabulary, Chinese textbook vocabulary and English lookup forms.
TERMS = [
    ('落叶飘|落叶漂|落叶|钟摆|falling leaf|pendulum', '左右钟摆式滑行', 'pendulum'),
    ('加强版|强力钟摆|进阶落叶|进阶钟摆|power pendulum', '加强版左右钟摆式滑行', 'power pendulum'),
    ('搓雪|推坡|侧滑|sideslip', '推坡滑行', 'sideslipping'),
    ('紧绷|太紧张|僵硬|很僵|绷紧|放松|stiff', '放松 僵硬 增强平衡', 'relaxed stiff balance'),
    ('腿.{0,5}(带|转|引导)|用脚转|下肢转向|脚踝转', '下半身旋转运动', 'lower body rotation'),
    ('往弯内倒|往里倒|倒向|内倾|向弯内倾|inclination', '倾斜 倒向', 'inclination'),
    ('板底.{0,6}放平|板子放平|平刃|刃到另一个刃|换边', '换刃顺序 平板', 'edge change flat base'),
    ('站姿|站立姿势|stance|position and balance', '站姿和平衡', 'position balance'),
    ('立刃|用刃|edging', '用刃', 'edging'),
    ('快速入门|quick ?ride', '快速入门滑行系统', 'quickride system'),
    ('折叠|反弓|angulation', '倾斜和折叠', 'angulation inclination'),
    ('换刃|切刃|edge change', '换刃顺序', 'edge change'),
    ('刻滑|刻划|卡宾|carving', '刻滑转弯', 'carving'),
    ('时机|协调|timing', '时机和协调性', 'timing coordination'),
    ('下肢旋转|下半身旋转|lower body rotation', '下半身旋转运动', 'lower body rotation'),
    ('加压|减压|压力|pressure', '压力', 'pressure'),
    ('判断前脚|确定前脚|哪只脚.{0,4}前|惯用脚|前脚选择|lead foot', '固定前脚 确定前脚', 'front foot'),
    ('反脚|反足|switch riding|ride switch|riding switch', '反脚滑行', 'switch riding'),
    ('单脚滑板|单脚移动|单脚滑动|skating', '单脚滑板式移动', 'skating'),
    ('直滑|直线滑|straight run', '直线滑行', 'straight running'),
    ('后刃|脚跟刃|heelside', '脚跟侧', 'heelside'),
    ('前刃|脚尖刃|toeside', '脚尖侧', 'toeside'),
    ('j[ -]?(turn|弯)', 'J字型转弯', 'j-turn'),
    ('儿童|小孩|children', '儿童教学', 'teaching children'),
]
BADGE = [('大弯|长弯|长转|ロング|long turn', 'ロング'),
         ('小弯|短弯|短转|ショート|short turn', 'ショート'),
         ('中弯|ミドル|middle turn', 'ミドル'),
         ('自由滑|自由骑|フリー|free ?rid', 'フリー'),
         ('连续|連続|linked turn', '連続'), ('停止|刹车|板头下落|ノーズ|stop', '停止')]


def normalized(text):
    return unicodedata.normalize('NFKC', text).lower()


def tokens(text):
    for part in re.findall(r'[a-z0-9]+|[ぁ-ヿ一-鿿]+', normalized(text)):
        if part.isascii():
            if part not in {'the','a','of','an','to','is','in','what','how','and','do','i'}:
                yield part
        else:
            for i in range(len(part)-1):
                yield part[i:i+2]


JSBA_TERMS = re.compile(r'团展|引申刻滑|引伸刻滑|引申小回转|压力刻滑|压力小回转|[入出全]弯搓雪|一顺竞技式|八字自由式')


def requested(q):
    names = [s for s in ('CASI', 'JSBA') if s.lower() in normalized(q)]
    if not names and JSBA_TERMS.search(q):
        return ['JSBA']
    return names


def eligible(q, discipline='unknown'):
    q = normalized(q)
    if discipline == 'alpine_ski' or re.search('双板|犁式|平行式|视频|实测|牛顿|我的压力|足底压力|多少牛|诊断|雪崩|悬崖|高风险跳台', q):
        return False
    return bool(requested(q) or re.search('落叶|单板|钟摆|quick ?ride|j[ -]?(turn|弯)|snowboard', q)
                or discipline == 'snowboard' and re.search('转弯|刻滑|压力|换刃|立刃|平衡|滑行|站姿|滑雪|反脚', q))


def badge_matches(rows, q):
    if re.search(r'教材|教程|教本|第?\d+页|tech\.?\s*test|教练考试|怎么练|练习方法|如何训练|怎么训练|教学方法|跳台|跳跃|单板公园', q):
        return []
    grades = re.findall(r'([0-9一二三四五六七八九十]+)\s*[级級]', q)
    grades = [g.translate(str.maketrans('一二三四五', '12345')) for g in grades]
    skills = [term for pat, term in BADGE if re.search(pat, q)]
    if not skills and not re.search(r'项目|考什么|考哪些|考核|内容|要求|标准|种目|項目', q):
        return []
    if not grades and not skills:
        return []
    if any(g not in ('1','2','3','4','5') for g in grades):
        return []
    return [r for r in rows if (not grades or str(r['grade']) in grades)
            and (not skills or any(s in r['title'] for s in skills))]


class Retriever:
    def __init__(self, path=INDEX):
        doc = load(path)
        self.rows = doc.pop('chunks')
        self.meta = doc
        self.binary = path.parent / 'embed'
        self.dense = bool(doc['encoder'] and self.binary.is_file() and digest(self.binary) == doc['encoder'])
        self.badges = [r for r in self.rows if r['system'] == 'JSBA' and r['grade'] is not None]
        self.manual = {i for i, r in enumerate(self.rows)
                       if r['system'] == 'JSBA' and r['pdf_page'] is not None}
        self.postings = defaultdict(list)
        self.manual_postings = defaultdict(list)
        lengths = []
        for i, r in enumerate(self.rows):
            counts = Counter(tokens((r['title'] + ' ') * 2 + r['text']))
            lengths.append(sum(counts.values()))
            postings = self.manual_postings if i in self.manual else self.postings
            for term, count in counts.items():
                postings[term].append((i, count))
        self.lengths = lengths
        # Keep the original corpus statistics stable when adding a new language-matched source.
        self.base_size = len(lengths) - len(self.manual)
        manual_length = sum(lengths[i] for i in self.manual)
        self.manual_avg = manual_length / max(1, len(self.manual))
        self.avg = (sum(lengths) - manual_length) / max(1, self.base_size)

    def lexical(self, query, allowed):
        if allowed is self.manual:
            postings, size, avg = self.manual_postings, len(self.manual), self.manual_avg
        else:
            postings, size, avg = self.postings, self.base_size, self.avg
        scores = Counter()
        for term in sorted(set(tokens(query))):
            entries = postings.get(term, ())
            weight = math.log((size+1)/(len(entries)+.5))
            for i, freq in entries:
                if i in allowed:
                    scores[i] += weight * freq * 2.2 / (freq + 1.2*(.25 + .75*self.lengths[i]/avg))
        return scores

    def jsba(self, q, k, mode):
        if re.search(r'考级|考试|考核|检定|考什么|[0-9一二三四五六七八九十]\s*[级級]|badge|tech\.?\s*test', q):
            return badge_matches(self.badges, q)[:k], 'badge'
        if not self.manual or re.search(r'新版|新教程|2025|2026|最新版', q):
            return [], 'no_match'
        page = re.search(r'(pdf|书页|印刷页)?\s*第?\s*(\d+)\s*页', q)
        if page:
            key = 'pdf_page' if page[1] == 'pdf' else 'printed'
            return [self.rows[i] for i in sorted(self.manual)
                    if self.rows[i][key] == int(page[2])][:k], 'page'
        query = re.sub(r'jsba|casi|技术滑行手册|手册|中文|教程|教材|单板滑雪|单板', ' ', q)
        for alias, term in [('引伸', '引申'), ('立刃角', '立刃'), ('倾斜', '倾倒'),
                            ('刻划', '刻滑'), ('小弯', '小回转'), ('短弯', '小回转'),
                            ('长弯', '大回转'), ('大弯', '大回转'), ('搓板', '搓雪')]:
            query = query.replace(alias, term)
        if not re.search('搓雪|刻滑|走刃|弯|回转|带转|偏差角|立刃|换刃|反弓|倾倒|屈伸|引申|团展|'
                         '站姿|站位|加压|施压|压力|减压|平衡|旋转|重力|外力|侧弧|雪板|技术体系|一顺|八字', query):
            return [], 'no_match'
        # Remove common question phrases so they don't outweigh a short skill name.
        query = re.sub('指的是什么|是什么意思|是什么|有什么不同|有什么区别|的区别|的差别|怎么区分|如何区分|'
                       '什么是|怎么练|怎么理解|如何练习', ' ', query).strip()
        skills = [s for s in ('引申', '团展', '压力') if s in query]
        if len(skills) >= 2 and '小回转' not in query:
            query += ' ' + ' '.join(s + '刻滑' for s in skills)
        lexical = self.lexical(query, self.manual)
        for i in lexical:
            row = self.rows[i]
            title = row['title'].split('（')[0]
            if title in query:
                lexical[i] *= 3
            if title in row['text'][:80]:
                lexical[i] *= 1.2
        scores, used = self.fuse(lexical, self.manual, 'zh', query, mode)
        # Each spread shares its title. Prefer the side with the actual definition
        # or lesson over a short companion caption with the same title.
        for i in scores:
            row = self.rows[i]
            lead = row['text'][:110]
            if row['title'] in query and row['title'] in lead:
                scores[i] *= 1.9
            if query and ('什么是' + query) in lead:
                scores[i] *= 2
            if '学习目的' in lead and row['title'] in query:
                scores[i] *= 1.3
            if '换刃期' in query and '回转期' in query and '换刃期' in lead and '回转期' in lead:
                scores[i] *= 1.4
        ranked = [self.rows[i] for i, _ in scores.most_common() if i in lexical]
        # Keep a source for each distinct technique when comparing several turns.
        selected = []
        if len(skills) >= 2:
            suffix = '小回转' if '小回转' in query else '刻滑'
            for skill in skills:
                match = next((r for r in ranked if r['title'] == skill + suffix), None)
                if match:
                    selected.append(match)
        return (selected + [r for r in ranked if r not in selected])[:k], used

    def casi(self, q, k, mode, level):
        lang = 'en' if '英文' in q or not re.search('[一-鿿]', q) else 'zh'
        # Printed page and PDF page are separate coordinates in the Chinese edition.
        page = re.search(r'(pdf|书页|印刷页)?\s*第?\s*([0-9]{1,4})\s*页', q)
        if page:
            field = 'pdf_page' if page[1] == 'pdf' else 'printed'
            matches = [r for r in self.rows if r['system'] == 'CASI'
                       and r['lang'] == lang and r[field] == int(page[2])]
            return matches[:k], 'page'
        query = re.sub(r'casi|单板|英文版?|中文版?|snowboard', ' ', q).strip()
        query = re.sub(r'没(?:有)?问题|无问题', '', query)
        extra = [zh if lang == 'zh' else en for pat, zh, en in TERMS if re.search(pat, query)]
        both_edges = any(x in extra for x in ('脚跟侧','heelside')) and any(x in extra for x in ('脚尖侧','toeside'))
        if both_edges:
            extra.append('脚尖侧和脚跟侧' if lang == 'zh' else 'toeside heelside')
            extra = [s for s in extra if s not in ('脚跟侧','脚尖侧','heelside','toeside')]
        if not extra and not both_edges and not re.search('滑行|滑雪|转弯|平衡|控制速度|生物力学|装备|滚落线|技术|转向|旋转|雪板|板刃|有效刃|前脚|固定器|雪包|质心|重心|雪道|turn|balanc|riding|rotation|terrain|board|edge', query):
            return [], 'no_match'
        if extra and re.search('开始|初次|第一次|first time|入门', query):
            extra.append('介绍' if lang == 'zh' else 'introducing')
        if re.search('停|卡住|刹住|stop', query):
            extra.append('停止' if lang == 'zh' else 'stopping')
        if re.search('换方向|换向|变向', query):
            extra.append('改变方向' if lang == 'zh' else 'changing direction')
        if lang == 'en':
            query = re.sub(r'introduction to|intro to', 'introducing', query)
        expanded = ' '.join([query, *extra])
        allowed = {i for i, r in enumerate(self.rows) if r['system'] == 'CASI' and r['lang'] == lang}
        lexical = self.lexical(expanded, allowed)
        if not lexical or (not extra and max(lexical.values()) < 4):
            return [], 'no_match'
        # Prefer the introductory chapter for beginner queries. Keep technique
        # definitions accessible, without elevating advanced freestyle material.
        concepts = {word for term in extra for word in term.split()}
        for i in lexical:
            r = self.rows[i]
            if level == 'beginner' or re.search('初学|入门|新手|beginner', q):
                if re.search('第五章|CHAPTER 5', r['section']):
                    lexical[i] *= 1.25
            if re.search('第四章|第五章|第六章|CHAPTER [456]', r['section']):
                lexical[i] *= 1.15
            lead = normalized(r['text'][:65])
            # Prefer matches for the normalized technical concepts over incidental
            # words in long natural-language questions.
            if concepts:
                body = normalized(r['text'])
                coverage = sum(word in body for word in concepts) / len(concepts)
                lexical[i] *= 1 + coverage
            if expanded.strip() and query and query in lead:
                lexical[i] *= 1.6
            if any(term in lead for term in extra if len(term) > 3):
                lexical[i] *= 1.35
            if any(term in normalized(r['title']) for term in extra):
                lexical[i] *= 1.3
        scores, used = self.fuse(lexical, allowed, lang, expanded, mode)
        return self.rerank_casi(scores, lexical, both_edges, query, extra, k), used

    def fuse(self, lexical, allowed, lang, expanded, mode):
        rankings = [lexical.most_common(40)]
        used = 'bm25_fallback' if mode == 'hybrid' else 'bm25'
        if self.dense and mode == 'hybrid':
            try:
                vec, = embed(self.binary, [(lang, expanded)])
                if vec:
                    dense = Counter({i: sumprod(vec, self.rows[i]['vector']) for i in allowed
                                     if len(self.rows[i]['vector']) == len(vec)})
                    if dense:
                        rankings.append(dense.most_common(40))
                        used = 'hybrid'
            except (OSError, subprocess.SubprocessError, ValueError):
                used = 'bm25_fallback'
        scores = Counter()
        for weight, ranking in zip((1.0, .65), rankings):
            for rank, (i, _) in enumerate(ranking):
                scores[i] += weight / (10 + rank)
        return scores, used

    def rerank_casi(self, scores, lexical, both_edges, query, extra, k):
        for i in scores:
            r = self.rows[i]
            title = normalized(r['title']).split('•')[0].strip()
            body = normalized(r['text'])
            if both_edges:
                # Prefer shared guidance over a one-sided keyword box.
                if re.search('关键词|key words', title):
                    scores[i] *= .45
                elif ('脚尖' in body and '脚跟' in body) or ('toeside' in body and 'heelside' in body):
                    scores[i] *= 1.8
            if re.search('加强版|power pendulum', title) and not re.search('加强|power|强力|进阶', query):
                scores[i] *= .38
            if re.sub('^(关键词|key words): *', '', title) in extra:
                scores[i] *= 1.3
            if re.search('停|纠正|问题|总是|反馈|stop', query) and re.search('反馈|改正|鼓励|feedback|encourage', body):
                scores[i] *= 1.8
                if re.search('避免|avoid', body) and re.search('停|stop', body):
                    scores[i] *= 2
            if re.search('关键词|key words', title) and not re.search('前刃|后刃|脚跟|脚尖|heel|toe', query):
                if not any(term in title for term in extra):
                    scores[i] *= .75
            if '入门' in query and '入门' in title:
                scores[i] *= 1.25
            if re.search('概述|步骤|五步', query) and '概述' in title:
                scores[i] *= 1.5
        seen, result = set(), []
        for i, score in scores.most_common():
            r = self.rows[i]
            if not lexical[i] or r['pdf_page'] in seen:
                continue
            seen.add(r['pdf_page'])
            result.append(r)
            if len(result) == k:
                break
        return result

    def search(self, query, system='auto', k=3, mode='bm25', level='unknown', discipline='unknown'):
        q = normalized(query)
        systems = requested(q)
        if system != 'auto':
            if systems and system not in systems:
                return {'hits': [], 'mode': 'conflict'}
            systems = [system]
        if not eligible(q + ' ' + ' '.join(systems), discipline):
            return {'hits': [], 'mode': 'out_of_scope'}
        systems = systems or ['CASI']
        hits, used = [], 'badge'
        if 'CASI' in systems:
            items, used = self.casi(q, k, mode, level)
            hits.extend(items)
        if 'JSBA' in systems:
            items, jsba_mode = self.jsba(q, k, mode)
            used = jsba_mode if len(systems) == 1 else used + '+' + jsba_mode
            hits.extend(items)
        return {'hits': [{key:v for key,v in r.items() if key != 'vector'} for r in hits],
                'mode': used, 'missing': [s for s in systems if not any(r['system']==s for r in hits)]}


@lru_cache(maxsize=2)
def cached(path, modified):
    return Retriever(path)


def local(path=INDEX):
    return cached(path, path.stat().st_mtime_ns)
