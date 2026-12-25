"""Add another law text (statute, rules, judgment) so Mizan can answer from it too.

Usage (in the project folder, venv active):
    python add_source.py "C:\\path\\Contract_Act_1872.pdf" "Contract Act, 1872"
    python add_source.py my_law.txt "Name of the law"
Then run:  python build_index.py
Only add texts you are allowed to use (for example official government or court websites).
"""
import json, re, sys
from pathlib import Path

def read_text(path):
    p = Path(path)
    if p.suffix.lower() == ".pdf":
        from pypdf import PdfReader
        return "\n".join((pg.extract_text() or "") for pg in PdfReader(str(p)).pages)
    return p.read_text(encoding="utf-8", errors="ignore")

HEAD = re.compile(r"^\s*(?:Section\s+)?(\d{1,3}(?:-[A-Z]{1,2}|[A-Z]{1,2})?)\.\s+(\S.*)$")

def _num_key(n):
    m = re.match(r"(\d+)", n)
    return int(m.group(1)) if m else 0

def clean(text):
    text = text.replace("\r", "")
    # drop trailing notes / footnotes block (compiled statutes put them after the last section)
    cut = re.search(r"\n\s*(?:Source::|Notes\s*\n)", text)
    if cut:
        text = text[:cut.start()]
    # some PDFs break "295-C." over three lines
    text = re.sub(r"(?m)^(\s*\d{1,3})\s*-\s*\n\s*([A-Z]{1,2})\.\s*\n\s*", r"\1-\2. ", text)
    # footnote markers such as  "113[:] 113"  or  "1[(1) ...] 1"
    text = re.sub(r"\b\d{1,3}\[", "", text)
    text = re.sub(r"\]\s*\d{1,3}\b", "", text)
    text = re.sub(r"\n\s*\[\s*\n", "\n", text)
    text = re.sub(r"\n\s*\]\s*\n", "\n", text)
    return text


FOOT = re.compile(r"^\d{1,3}(?:Subs|Ins|Rep|Added|Omitted|Words|The |Clause|Proviso|Expl|Illus|See |Sub-|Sec|S\.\s*\d|Ss\.\s*\d|Para|Cl\.|Item|Inserted|Substituted|Repealed|Amend|Ord|Act|Now|Prov|Full|Marginal|For |This |Para)")

def _inline_from(text):
    """Official Pakistan Code PDFs: a table of contents first, then sections as '302. Title. Text...',
    footnotes as lines like '2Subs. by ...' and 'Page 107 of 179' markers."""
    text = text.replace("\r", "")
    lines = []
    for ln in text.split("\n"):
        t = ln.strip()
        if re.match(r"^Page \d+ of \d+$", t) or re.match(r"^\d{1,3}$", t) or FOOT.match(t) or re.match(r"^_{3,}$", t) or t.startswith("Dated:"):
            continue
        lines.append(t)
    body = "\n".join(lines)
    body = re.sub(r"(?m)^\*\s*", "", body)
    body = re.sub(r"(?m)^\[\s+", "", body)
    body = re.sub(r"\d{1,3}\[", "[", body)
    body = re.sub(r"\[\s*\*(?:\s*\*)*\s*\]", "(omitted)", body)
    body = body.replace("[", "").replace("]", "")
    lines = body.split("\n")
    H = re.compile(r"^(\d{1,4}[A-Z]{0,2})\.\s*(\S.*)$")
    starts, last = [], 0
    for i, ln in enumerate(lines):
        mm = H.match(ln)
        if not mm:
            continue
        tag = mm.group(1)
        n = _num_key(tag)
        if not (last <= n <= last + 150) and len(tag) > 1 and tag[0].isdigit() and last <= _num_key(tag[1:]) <= last + 150:
            tag = tag[1:]; n = _num_key(tag)      # footnote digit glued to the number ('1500.' = footnote 1 + s.500)
        if last <= n <= last + 150 and not (n == last and any(x[1] == tag for x in starts)):
            starts.append((i, tag)); last = n
    sections = []
    for k, (i, num) in enumerate(starts):
        j = starts[k + 1][0] if k + 1 < len(starts) else len(lines)
        blk = "\n".join(lines[i:j]).strip()
        blk = re.sub(r"^\d{1,4}[A-Z]{0,2}\.\s*", "", blk)
        flat = re.sub(r"\s+", " ", blk)
        t = re.search(r"\.(?:__|\s)\s*(?=[A-Z(_\u2018\"'\u201c]|$)|__", flat)
        title = flat[:t.start()] if t and t.start() < 200 else flat[:90]
        if len(title) > 100:
            cut = title.rfind(" ", 0, 100)
            title = title[:cut if cut > 30 else 100]
        rest = blk[len(title):].lstrip(" .\n_")
        paras = [re.sub(r"\s+", " ", x).strip() for x in re.split(r"\n(?=\(\w{1,4}\)\s)|\n\s*\n", rest) if len(x.strip()) > 3]
        if not paras:
            paras = [("(omitted or repealed)" if re.search(r"omitted|repealed", flat[:80], re.I) else "(no text)")]
        sections.append({"heading": f"s.{num} {title.strip()}"[:110], "number": num, "paragraphs": paras})
    return sections


def split_sections_inline(text):
    """Try each place where a line starts with '1. ' (contents list, then the real section 1) and keep the best parse."""
    text = text.replace("\r", "")
    best, best_score = [], -1
    cands = [m.start() for m in re.finditer(r"(?m)^\s*1\.\s+[A-Z][^\n]*?\.(?:__|\s+[A-Z(\u2018\u201c])", text)][:3]
    for c in cands or [0]:
        cut = re.search(r"(?m)^\s*\[?1?SCHEDULE[\s\u2013-]*(I|1)\b\.?\s*$", text[c:])
        part = text[c:c + cut.start()] if cut else text[c:]
        secs = _inline_from(part)
        score = sum(len(" ".join(x["paragraphs"])) for x in secs)
        if score > best_score:
            best, best_score = secs, score
    return best

def split_sections(text):
    """Section starts are lines like '302. Punishment of ...'. Numbers must keep increasing (this rejects list items such as '1. ...')."""
    if re.search(r"(?m)^Page \d+ of \d+\s*$", text):
        return split_sections_inline(text)
    lines = clean(text).split("\n")
    starts, last = [], 0
    for i, ln in enumerate(lines):
        m = HEAD.match(ln)
        if not m:
            continue
        n = _num_key(m.group(1))
        if n >= last and n <= last + 40 and (re.match(r"[A-Z\[]", m.group(2)) or n > 0):
            if n == last and any(_num_key(x[1]) == n and x[1] == m.group(1) for x in starts):
                continue
            starts.append((i, m.group(1), m.group(2)))
            last = n
    sections = []
    for k, (i, num, title) in enumerate(starts):
        j = starts[k + 1][0] if k + 1 < len(starts) else len(lines)
        block = lines[i + 1:j]
        title = title.strip()
        while block and not title.endswith(":") and len(title) < 160 and block[0].strip() and not re.match(r"\s*(\(|Whoever|Every|Nothing|In |The |A |Any |If |Where)", block[0]) and k >= 0 and len(block[0]) < 90 and title[-1:] not in ".;":
            title += " " + block.pop(0).strip()
        title = title.rstrip(":").strip()
        body = "\n".join(block).strip()
        paras = [re.sub(r"\s+", " ", x).strip() for x in re.split(r"\n\s*\n|\n(?=\(\w{1,4}\)\s)", body) if len(x.strip()) > 3]
        if not paras:
            paras = ["(omitted or repealed)"]
        sections.append({"heading": f"s.{num} {title}"[:110], "number": num, "paragraphs": paras})
    return sections

if __name__ == "__main__":
    if len(sys.argv) < 3:
        print(__doc__); sys.exit(1)
    src, name = sys.argv[1], sys.argv[2]
    secs = split_sections(read_text(src))
    out = Path(__file__).resolve().parent / "data" / "sources"
    out.mkdir(parents=True, exist_ok=True)
    fn = out / (re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_") + ".json")
    fn.write_text(json.dumps({"name": name, "source_file": Path(src).name, "sections": secs}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Added '{name}': {len(secs)} sections -> {fn}\nNow run: python build_index.py")
