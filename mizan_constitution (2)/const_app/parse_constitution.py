"""PDF text -> JSON converter for the Constitution of Pakistan.
Usage: python parse_constitution.py <input.txt> <output.json>
The input is the text extracted from the PDF (pdftotext / pypdf)."""
import json, re, sys

src, dst = sys.argv[1], sys.argv[2]
raw = open(src, encoding='utf-8', errors='ignore').read().replace('\r', '')
lines = raw.split('\n')

# ---------- 1. Table of contents -> structure ----------
body_start = next(i for i, l in enumerate(lines) if l.strip() == 'Preamble' and i > 400)
toc = lines[:body_start]
toc = [l.rstrip() for l in toc]
LEAD = re.compile(r'\.{3,}\s*\d+\s*$|\.{2,}\s*\d+\s*$')
# join wrapped toc lines: a logical entry ends with dot leader + page
entries, buf = [], ''
start_toc = next(i for i, l in enumerate(toc) if l.strip().startswith('Preamble'))
for l in toc[start_toc:]:
    s = l.strip()
    if not s or s.startswith('CONSTITUTION OF PAKISTAN') or re.fullmatch(r'[ivxlc]+', s):
        continue
    buf = (buf + ' ' + s).strip() if buf else s
    if LEAD.search(buf):
        entries.append(re.sub(r'\.{2,}\s*(\d+)\s*$', r' | \1', buf)); buf = ''
art_toc, struct = [], []   # struct: ('part'|'chapter'|'heading'|'schedule', text, page)
ART = re.compile(r'^(\d+[A-Z]{0,2})\.\s*(.+?)\s*\|\s*(\d+)$')
for e in entries:
    m = ART.match(e)
    if m and not e.upper().startswith(('PART', 'CHAPTER')):
        art_toc.append({'number': m.group(1), 'title': m.group(2).strip(' .'), 'page': int(m.group(3))})
        continue
    m2 = re.match(r'^(.*?)\s*\|\s*(\d+)$', e)
    t = m2.group(1).strip(' .[')
    if re.match(r'^PART [IVX]+$', t): struct.append(('part', t, art_toc[-1]['number'] if art_toc else None))
    elif re.match(r'^CHAPTER', t): struct.append(('chapter', t, None))
    else: struct.append(('heading', t, None))
# attach structure markers to following article
markers = {}   # article index -> list
cursor_marker = 0
# rebuild order: walk entries again in order to know the article each marker precedes
order, idx = [], 0
for e in entries:
    m = ART.match(e)
    if m and not e.upper().startswith(('PART', 'CHAPTER')):
        order.append(('art', idx)); idx += 1
    else:
        order.append(('mk', e))
pending = []
art_marks = {}
i_art = 0
for kind, v in order:
    if kind == 'mk':
        m2 = re.match(r'^(.*?)\s*\|\s*(\d+)$', v); pending.append(m2.group(1).strip(' .['))
    else:
        art_marks[v] = pending; pending = []
trailing_marks = pending   # annex & schedules entries

# ---------- 2. Clean the body ----------
body = lines[body_start:]
out = []
i = 0
while i < len(body):
    s = body[i].strip()
    if s == 'CONSTITUTION OF PAKISTAN':
        out.append('\f'); i += 2 if i + 1 < len(body) and re.fullmatch(r'\d+|[ivx]+', body[i+1].strip()) else 1; continue
    out.append(body[i].rstrip()); i += 1
pages = '\n'.join(out).split('\f')

FOOT_START = re.compile(r'^\s*\d{1,2}\s*$')
def strip_footnotes(page):
    ls = page.split('\n')
    cut = None
    for k in range(len(ls) - 1):
        if FOOT_START.match(ls[k]) and ls[k + 1].startswith(' ') and re.match(r'^\s*(Subs|Ins|Added|New|See|Omitted|Re-?num|The |Clause|Article|Explanation|Sub-|Substituted|Para|Proviso|Now|Words|Full stop|Inserted|Deleted|Amdt|w\.?e|Entry|Item|This|Sch|Sixth|Footnote|Cl|Art|Dele|Repealed|Original|\()', ls[k + 1]):
            cut = k; break
        if ls[k].strip().startswith('_____') and k > 3:
            # separator before footnotes
            nxt = [x for x in ls[k+1:k+4] if x.strip()]
            if nxt and FOOT_START.match(nxt[0]):
                cut = k; break
    notes = []
    if cut is not None:
        notes = [x.strip() for x in ls[cut:] if x.strip()]
        ls = ls[:cut]
    return ls, notes

clean_lines, page_of_line = [], []
for pno, pg in enumerate(pages):
    ls, notes = strip_footnotes(pg)
    for l in ls:
        clean_lines.append(l); page_of_line.append(pno)

def tidy(s):
    s = re.sub(r'(?<=\w)\d+\[', '[', s) if False else s
    s = re.sub(r'\b\d{1,2}\[', '[', s)         # footnote marker before bracket
    s = s.replace('[', '').replace(']', '')
    s = s.replace('‖', '"').replace('―', '"').replace('’', "'").replace('‘', "'")
    s = s.replace('**', '').replace('‗', "'").replace('‘', "'")
    s = re.sub(r'\s?\d\*', '', s)
    s = re.sub(r'[ \t]+', ' ', s)
    return s.strip()

# remove lone footnote-marker lines and underscores
body_lines = []
for l in clean_lines:
    t = l.strip()
    if re.fullmatch(r'\d{1,2}', t) or re.fullmatch(r'_{3,}', t) or t == '':
        continue
    body_lines.append(l)

# ---------- 3. locate article headings sequentially ----------
def norm(s): return re.sub(r'[^a-z0-9]', '', s.lower())
heads = []
pos = 0
for n, a in enumerate(art_toc):
    key = norm(a['title'])[:18]
    num = a['number']
    found = None
    for j in range(pos, len(body_lines)):
        t = tidy(body_lines[j])
        if re.match(r'^' + re.escape(num) + r'\.\s', t + ' ') and norm(t.split('.', 1)[1])[:18] == key[:18] or (re.match(r'^' + re.escape(num) + r'\.\s', t + ' ') and norm(t)[len(num):][:10] == key[:10]):
            # heading must be followed (within 3 lines) by body line starting with the same number
            ahead = [tidy(x) for x in body_lines[j + 1:j + 4]]
            if any(re.match(r'^' + re.escape(num) + r'\.', x) for x in ahead):
                found = j; break
    if found is None:
        # fallback: any line starting with "num. " whose text is the first 10 chars of title
        for j in range(pos, len(body_lines)):
            t = tidy(body_lines[j])
            if re.match(r'^' + re.escape(num) + r'\.\s', t + ' ') and key[:8] in norm(t):
                found = j; break
    if found is None:
        # second fallback: heading split over lines / odd markers (e.g. "214. [" then "**]Oath of Office")
        for j in range(pos, len(body_lines)):
            t = tidy(body_lines[j])
            if re.match(r'^' + re.escape(num) + r'\.(\s|$)', t):
                ahead = [tidy(x) for x in body_lines[j + 1:j + 5]]
                if any(re.match(r'^' + re.escape(num) + r'\.\s', x) for x in ahead) and key[:6] in norm(' '.join([t] + ahead[:2])):
                    found = j; break
    heads.append(found)
    if found is not None: pos = found + 1
missing = [art_toc[i]['number'] for i, h in enumerate(heads) if h is None]

# ---------- 4. build article text ----------
PARTL = re.compile(r'^PART [IVX]+\s*$')
CHAPL = re.compile(r'^CHAPTER \d+[A-Z]?\.?\s*[–—-]')
ANNEXL = re.compile(r'^\[?(ANNEX|(FIRST|SECOND|THIRD|FOURTH|FIFTH) SCHEDULE)')
head_set = {norm(h) for h in (m for ms in art_marks.values() for m in ms)}
articles = []
valid = [(i, h) for i, h in enumerate(heads) if h is not None]
for k, (i, h) in enumerate(valid):
    end = valid[k + 1][1] if k + 1 < len(valid) else len(body_lines)
    seg = body_lines[h:end]
    # title may wrap to a second line: drop heading lines until body line starting "num."
    num = art_toc[i]['number']
    b = 0
    for t in range(min(4, len(seg))):
        if t > 0 and re.match(r'^\[?\s*\d*\[?\s*' + re.escape(num) + r'\.', tidy(seg[t]) if True else ''):
            b = t; break
    if b == 0 and len(seg) > 1: b = 1
    text_lines = seg[b:]
    # cut at part / chapter / annex / schedule / sub-heading
    cut = len(text_lines)
    for t, l in enumerate(text_lines):
        s = l.strip()
        if PARTL.match(s) or CHAPL.match(s) or ANNEXL.match(s):
            cut = t; break
    text_lines = text_lines[:cut]
    # drop trailing structural headings (as in TOC)
    while text_lines and (norm(tidy(text_lines[-1])) in head_set):
        text_lines.pop()
    tl = [tidy(x) for x in text_lines if tidy(x)]
    # drop trailing sub-headings that belong to the next article (short, no sentence end)
    while len(tl) > 1 and len(tl[-1]) < 80 and (tl[-1][0].isupper() or tl[-1] == 'subordinate to it') and (not re.search(r'[\.;:\)—,]\s*$', tl[-1]) or re.match(r'^\d+[A-Z]{1,2}\.\s?[A-Z]', tl[-1])) and not re.match(r'^(\(|\d)', tl[-1]):
        tl.pop()
    txt = '\n'.join(tl)
    txt = re.sub(r'(\*\s*){2,}', '', txt)
    txt = re.sub(r'(?<=\.)\s+\d+[A-Z]{1,2}\.[A-Z][^\n]*$', '', txt)
    txt = re.sub(r'[ \t]+\n', '\n', txt).strip()
    txt = re.sub(r'\n(?![\(\[]?[0-9a-zA-Z]{1,4}[\)\.]\s|Provided|Explanation|—)', ' ', txt) if False else txt
    mnum = re.match(r'^\s*(\d+[A-Z]{0,2})\.', tidy(seg[b])) if seg else None
    real = mnum.group(1) if mnum else num
    articles.append({'number': real, 'toc_number': num, 'title': art_toc[i]['title'], 'page': art_toc[i]['page'], 'text': txt, '_head': h})
# fix: join soft-wrapped lines -> paragraphs by clause markers
def paragraphs(txt):
    ps, cur = [], ''
    for ln in txt.split('\n'):
        if re.match(r'^(\(\w{1,5}\)|\d+[A-Z]?\.|Provided|Explanation|Illustration)', ln) and cur:
            ps.append(cur.strip()); cur = ln
        else:
            cur = (cur + ' ' + ln).strip()
    if cur: ps.append(cur.strip())
    return ps
for a in articles:
    a['paragraphs'] = paragraphs(a['text'])
    a['text'] = '\n'.join(a['paragraphs'])

# ---------- 5. part / chapter assignment from the body ----------
part_lines = [(j, l.strip()) for j, l in enumerate(body_lines) if PARTL.match(l.strip())]
chap_lines = []
for j, l in enumerate(body_lines):
    if CHAPL.match(l.strip()):
        t = tidy(l)
        k = j + 1
        while k < len(body_lines) and re.fullmatch(r"[A-Z ,\-–—()'&]+", tidy(body_lines[k])) and len(tidy(body_lines[k])) > 3:
            t += ' ' + tidy(body_lines[k]); k += 1
        chap_lines.append((j, re.sub(r'\s+', ' ', t)))
part_titles = {}
for j, name in part_lines:
    part_titles.setdefault(name, tidy(body_lines[j + 1]))
for a in articles:
    h = a.pop('_head')
    p = [x for x in part_lines if x[0] < h]
    a['part'] = p[-1][1] if p else None
    a['part_title'] = part_titles.get(a['part'])
    pj = p[-1][0] if p else -1
    c = [x for x in chap_lines if pj < x[0] < h]
    a['chapter'] = c[-1][1] if c else None
    a['id'] = 'Art-' + a['number']

# ---------- 6. preamble, annex, schedules ----------
def find(pattern, start=0):
    for j in range(start, len(body_lines)):
        if re.match(pattern, body_lines[j].strip()): return j
    return None
pre_s = 0
pre_e = find(r'^PART I$')
preamble = '\n'.join(tidy(x) for x in body_lines[pre_s:pre_e] if tidy(x))
last_art_line = valid[-1][1]
idx_annex = find(r'^\[?ANNEX', last_art_line)
idx_s = {}
for name in ['FIRST', 'SECOND', 'THIRD', 'FOURTH', 'FIFTH']:
    idx_s[name] = find(r'^\[?' + name + r' SCHEDULE', idx_annex or last_art_line)
marks = [('Annex (Objectives Resolution)', idx_annex)] + [(f'{n.title()} Schedule', idx_s[n]) for n in idx_s]
marks = [m for m in marks if m[1] is not None]
marks.sort(key=lambda x: x[1])
# last article's text must stop at the annex
for a in articles:
    if a['number'] == '280' and idx_annex:
        pass
schedules = []
for k, (name, st) in enumerate(marks):
    en = marks[k + 1][1] if k + 1 < len(marks) else len(body_lines)
    chunk = [tidy(x) for x in body_lines[st + 1:en] if tidy(x)]
    txt = '\n'.join(chunk)
    schedules.append({'id': 'Sch-' + name.split()[0], 'name': name, 'paragraphs': paragraphs(txt), 'text': txt})

doc = {
    'title': 'The Constitution of the Islamic Republic of Pakistan',
    'edition': 'As modified up to the 28th February, 2012 (National Assembly of Pakistan, Sixth Edition)',
    'source': 'Official PDF text supplied by the project team',
    'preamble': preamble,
    'articles': articles,
    'annex_and_schedules': schedules,
}
json.dump(doc, open(dst, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
print('articles in TOC:', len(art_toc), '| parsed:', len(articles), '| missing:', missing)
print('schedules:', [(s['name'], len(s['text'])) for s in schedules])
lens = sorted(articles, key=lambda a: len(a['text']))
print('shortest:', [(a['number'], len(a['text'])) for a in lens[:6]])
print('longest:', [(a['number'], len(a['text'])) for a in lens[-4:]])
