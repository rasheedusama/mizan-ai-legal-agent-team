"""Offline legal engine for Mizan (Constitution edition).

No API, no internet, no vector-database service. Everything runs on the
laptop from the JSON dataset built from the Constitution of Pakistan.

Layers
  KnowledgeBase   : loads data/constitution.json, builds + saves a search index (TF-IDF)
  Agents / Team   : Legal Researcher, Contract Analyst, Legal Strategist, Legal Team Lead
  helpers         : PDF reading, key points, recommendations
"""
import json
import pickle
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from plain_language import CLAUSE_HELP, PLAIN, RISK_UR, TIPS_UR

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "constitution.json"
INDEX_PATH = BASE_DIR / "data" / "index.pkl"
CASES_PATH = BASE_DIR / "data" / "cases.json"
SOURCES_DIR = BASE_DIR / "data" / "sources"
CHUNK_CHARS = 900
DISCLAIMER = ("This analysis is generated automatically from the text of the Constitution of Pakistan "
              "(as modified up to 28 February 2012) and simple rules. It is information only, not legal advice.")

# ----------------------------------------------------------------------
# Query expansion: everyday words -> words used in the Constitution
# ----------------------------------------------------------------------
SYNONYMS = {
    # --- Code of Criminal Procedure (only matters when data/sources/Code_of_Criminal_Procedure.json is added) ---
    r"\bbail\b|released on bail|bail bond": "bail non-bailable offence when bail may be taken 496 497 498 power to direct admission to bail",
    r"pre-?arrest bail|anticipatory bail|before arrest": "Power to direct admission to bail 498 pre-arrest bail",
    r"\bfir\b|first information|register (a )?(case|complaint)|police refuse|report (a )?crime": "Information in cognizable cases Information in cognizable cases 154 first information report",
    r"arrest(ed)? without warrant|police arrest|can police arrest|\barrest\b": "arrest without warrant when police may arrest without warrant 54 person arrested not to be detained more than twenty-four hours",
    r"remand|24 hours|twenty-four hours|police custody|physical remand": "Procedure when investigation cannot be completed in twenty-four hours 167 detention remand Magistrate",
    r"confession|statement before magistrate|164": "Power to record statements and confessions 164",
    r"search warrant|search (of )?(my )?(house|home)|raid": "search warrant 96 search of places entry",
    r"summons|warrant of arrest|court notice": "summons warrant of arrest issue of summons",
    r"\bappeal\b|appeal against conviction|revision": "appeal from conviction appeals revision High Court Court of Session",
    r"compound(ing)?|compromise|settle(ment)? (a |the )?case|sulah|razi": "Compounding offences 345 compoundable composition of offences",
    r"charge sheet|challan|police report|investigation report": "Report of police-officer 173 challan investigation completed",
    r"private complaint|file (a )?complaint|complaint to magistrate": "Complaints to Magistrates cognizance of offences by Magistrates",
    r"police not (registering|filing)|refuses? to register": "Justice of the Peace 22A police refuses to register FIR",
    r"own (a )?property|own (a )?(house|land|plot)|buy (a )?(house|land|plot)|sell (my )?(house|land)|property rights?": "Article 23 provision as to property every citizen shall have the right to acquire hold and dispose of property in any part of Pakistan",
    r"qisas|diyat|diat|\bwali\b": "qisas diyat definition of qisas diyat arsh daman wali qatl-i-amd 299 304 306 307 308",
    # --- Pakistan Penal Code (only matters when data/sources/Pakistan_Penal_Code.json is added) ---
    r"murder|kill(ing|ed)?\b|homicide|manslaughter": "Punishment of qatl-i-amd Punishment of qatl-i-amd whoever commits qatl-e-amd punished with death as qisas imprisonment for life ta'zir",
    r"blasphem|derogatory remarks|holy prophet|insult (islam|prophet)": "Use of derogatory remarks in respect of the Holy Prophet defiling Holy Qur'an outraging religious feelings",
    r"cheque|check bounce|dishonou?red? cheque": "dishonestly issuing a cheque 489-F",
    r"\bhurt\b|injur(y|ed)|beat(ing)? up|wound": "hurt grievous hurt itlaf daman arsh punishment for causing hurt",
    r"\brape\b|sexual assault": "rape zina-bil-jabr punishment for rape",
    r"kidnap|abduct": "kidnapping abducting punishment for kidnapping",
    r"steal|stolen|\btheft\b|burglar|robbery|dacoity|snatch": "theft robbery dacoity punishment for theft house-breaking",
    r"fraud|scam|cheat|forg(e|ery)|fake document": "cheating dishonestly inducing delivery of property forgery punishment",
    r"defam|slander|libel|insult": "defamation punishment for defamation 499 500",
    r"threat|blackmail|intimidat": "criminal intimidation punishment 506",
    r"children|child (age|responsib)|minor (crime|offen)": "nothing is an offence done by a child under seven years of age maturity of understanding",
    r"self[- ]self defence|right of private defence": "right of private defence of the body and of property",
    r"how many provinces|which provinces|provinces (of|in) pakistan|capital of pakistan|\bislamabad\b|name of (the )?country|federal republic|territories of pakistan": "Pakistan shall be a Federal Republic territories Provinces Balochistan Khyber Pakhtunkhwa Punjab Sindh Islamabad Capital Territory",
    r"protest|rally|demonstrat|gather|meeting": "freedom of assembly peaceful meetings without arms public order",
    r"live (and|or) work|move|travel|settle|any part of pakistan|relocat": "freedom of movement remain in enter move freely settle any part of Pakistan",
    r"retro|old act|already (done|committed)|backdated|ex post": "protection against retrospective punishment law punishable heavier penalty",
    r"testify|witness|confession|self-?incrimin|against himself": "no person accused of an offence shall be compelled to be a witness against himself double punishment",
    r"voting age|age to vote|minimum voting|who can vote|eligible to vote": "entitled to vote citizen not less than eighteen years electoral roll",
    r"judges? (are )?appointed|appoint(ment)? of judges|appoints? judges": "Judicial Commission of Pakistan appointment of Judges Parliamentary Committee",
    r"(rights? (is |are )?violat|violates? my rights?|\bwrit\b)": "High Court enforcement of Fundamental Rights order aggrieved party any person performing functions",
    r"directly|suo ?motu|public importance": "original jurisdiction Supreme Court enforcement of Fundamental Rights question of public importance",
    r"governor.{0,20}appoint|appoint.{0,20}governor": "Governor shall be appointed by the President after consultation with the Provincial Government",
    r"minimum age|factory|hazardous|\bage\b.{0,15}work": "child below the age of fourteen years factory mine hazardous employment",
    r"who elects the president|elect(s|ed|ion of)? (the )?president": "President elected electoral college members of both Houses Provincial Assemblies",
    r"how many seats|seats in the national assembly": "three hundred and forty-two seats National Assembly",
    r"arrest|police|custody|detain|detention|remand|bail|handcuff": "arrested detained custody magistrate twenty-four hours legal practitioner preventive detention",
    r"speech|press|media|journalist|expression|censor": "freedom of speech expression press",
    r"\bvot(e|er|ing)\b|election|poll|ballot|candidate": "election Election Commission electoral roll vote general elections",
    r"property|land|acquire|acquisition|compensation|confiscat": "property acquisition compulsory compensation",
    r"religion|religious|worship|minorit|christian|hindu|non-muslim": "religion minorities profess practise propagate religion worship",
    r"women|woman|gender|\bsex\b|female|discriminat": "discrimination sex women equal citizens",
    r"educat|school|literacy|child": "education children free compulsory",
    r"\btax\b|taxation|levy|revenue": "tax taxation Federal Consolidated Fund",
    r"emergenc|martial": "Proclamation of Emergency",
    r"amend": "amendment of Constitution two-thirds majority bill",
    r"language|urdu|english": "language Urdu English",
    r"business|trade|profession|occupation|compet": "trade business profession",
    r"slave|forced|bonded|labou?r|worker|employ": "slavery forced labour child labour trafficking",
    r"army|military|armed forces|defence|soldier": "Armed Forces defence oath",
    r"caretaker|care-taker|dissol": "caretaker Prime Minister dissolution",
    r"impeach|remov(e|al)|resign": "removal impeachment resignation office",
    r"privacy|dignity|home|house": "dignity of man privacy of home",
    r"association|union|party|assembl|protest|rally": "freedom of association assembly political party",
    r"fair trial|due process|lawyer|counsel": "fair trial due process legal practitioner",
    r"citizen|citizenship|nationality": "citizen citizens",
    r"oath": "oath of office",
    r"zakat|riba|usury|interest|islamic|shariah|sharia|quran|sunnah": "Islamic Council of Islamic Ideology Federal Shariat Court Holy Quran Sunnah riba",
    r"judge|judicial|judiciary|court|supreme|high court": "Judges Supreme Court High Court judiciary",
    r"prime minister|\bpm\b": "Prime Minister Federal Government Cabinet",
    r"president": "President of Pakistan",
    r"parliament|national assembly|senate|senator|mna|\bmp\b|legislat": "Majlis-e-Shoora Parliament National Assembly Senate",
    r"province|provincial|governor|chief minister": "Province Governor Chief Minister Provincial Assembly",
    r"qualif|eligib|disqualif|age limit|requirements|who can (be|become)": "Qualifications for membership of Majlis-e-Shoora disqualifications sagacious righteous honest not convicted",
    r"\bsenate\b": "Senate Constitution of Senate members elected",
    r"caretaker|care-taker": "caretaker Cabinet appointment of Caretaker Prime Minister Chief Minister",
    r"salary|pay|pension|remunerat": "remuneration salary pension",
    r"information|right to know": "right to information public importance",
    r"loyal|treason|constitution (break|abrog)": "high treason abrogates subverts Constitution",
}
STOP_EXTRA = {"article", "pakistan", "shall", "may", "law", "please", "tell", "explain", "mean", "means", "meaning",
              "give", "show", "list", "state", "says", "say", "can", "does", "what", "which", "who", "how", "under", "constitution"}

def tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())

def article_sort_key(num):
    m = re.match(r"(\d+)([A-Z]*)", num)
    return (int(m.group(1)), m.group(2)) if m else (9999, num)

OTHER_LAWS = [
    (r"\bfir\b|criminal procedure|crpc|bail|\barrest warrant|police station procedure", "criminal procedure law (Code of Criminal Procedure)"),
    (r"register (a )?(company|business|firm)|secp|companies act|incorporat|partnership|ntn|sales tax|income tax return|tax return|\bfbr\b", "company and tax laws (Companies Act, Income Tax Ordinance)"),
    (r"divorce|khula|custody of child|nikah|marriage (law|registration)|inheritance|(make|write|draft) (a )?will|last will|succession|maintenance", "family and personal laws (Muslim Family Laws Ordinance and related laws)"),
    (r"tenant|rent (law|agreement)|landlord|sale deed|transfer of property|registry|mutation", "property and rent laws (Transfer of Property Act, rent laws)"),
    (r"breach of contract|specific performance|contract act|damages for", "contract law (Contract Act, 1872)"),
    (r"labou?r court|minimum wage|termination of employment|gratuity|eobi|industrial relations", "labour laws (Industrial Relations Act, Standing Orders and related laws)"),
    (r"cheque|bounced|negotiable instrument|bank loan|recovery of", "banking and negotiable-instrument laws"),
]

CASE_ALIASES = {
    "tamizuddin": ["tamizuddin", "tamiz-ud-din", "tamiz ud din", "tamizuddin khan"], "dosso": ["dosso"], "asma": ["asma jilani", "asma jillani"],
    "nusrat": ["nusrat bhutto", "begum nusrat"], "benazir88": ["benazir bhutto v", "benazir bhutto case"], "darshan": ["darshan masih"],
    "nawaz93": ["nawaz sharif v president", "nawaz sharif case 1993"], "shehla": ["shehla zia"], "aljehad": ["al-jehad", "al jehad", "judges case", "judges' case"],
    "zafar": ["zafar ali shah"], "asfandyar": ["asfandyar", "nab ordinance"], "pco": ["pco judges", "pco case", "3 november 2007"],
    "liaquat": ["liaquat hussain"], "dba": ["district bar association"], "sami18": ["sami ullah baloch"], "sami24": ["lifetime disqualification"],
}
CASE_GENERIC = {"case", "cases", "judgment", "judgement", "landmark", "precedent", "verdict", "ruling", "court", "supreme", "decided", "held", "decide", "dealt", "talks", "regarding", "best", "famous", "important"}
CASE_SYN = {
    r"letter|notice|suo ?motu|post card|postcard": "suo motu letter petition epistolary jurisdiction Article 184(3) human rights",
    r"public interest|locus standi|standing": "public interest litigation locus standi Article 184(3)",
    r"environment|pollution|clean|health hazard|radiation": "environment right to life Article 9 dignity",
    r"martial law|coup|takeover|take over|usurp|army rule": "martial law doctrine of necessity coup",
    r"military court|civilians.*army|army act": "military courts civilians trial",
    r"disqualif|sadiq|ameen|62\(1\)\(f\)|honest": "Article 62(1)(f) disqualification honest lifetime",
    r"dissol": "dissolution National Assembly Article 58(2)(b)",
    r"judges? (appoint|selection)|appointment of judges": "appointment of judges consultation independence of judiciary",
    r"emergency": "emergency 3 November 2007 Provisional Constitutional Order",
    r"amendment|basic structure": "amendment basic structure salient features judicial review",
    r"forced labou?r|bonded|brick kiln|slavery": "bonded labour forced labour Article 11",
}
CASE_WORDS = r"\b(case|cases|judgment|judgement|precedent|landmark|supreme court (held|decided|ruled)|court (held|decided|ruled)|verdict|ruling)\b"

# ----------------------------------------------------------------------
# Knowledge base
# ----------------------------------------------------------------------
class KnowledgeBase:
    def __init__(self, data_path=DATA_PATH, index_path=INDEX_PATH, rebuild=False):
        self.data_path, self.index_path = Path(data_path), Path(index_path)
        self.data = json.loads(self.data_path.read_text(encoding="utf-8"))
        self.articles = {a["number"]: a for a in self.data["articles"]}
        self.chunks = self._make_chunks()
        self._load_cases()
        stamp = (self.data_path.stat().st_mtime_ns, len(self.chunks), sum(len(c['search']) for c in self.chunks))
        loaded = False
        if not rebuild and self.index_path.exists():
            try:
                saved = pickle.loads(self.index_path.read_bytes())
                if saved.get("stamp") == stamp:
                    self.vectorizer, self.matrix = saved["vectorizer"], saved["matrix"]
                    loaded = True
            except Exception:
                loaded = False
        if not loaded:
            self._fit()
            try:
                self.index_path.write_bytes(pickle.dumps({"stamp": stamp, "vectorizer": self.vectorizer, "matrix": self.matrix}))
            except Exception:
                pass

    def _load_cases(self):
        self.cases, self.cvec, self.cmat = [], None, None
        if CASES_PATH.exists():
            try:
                self.cases = json.loads(CASES_PATH.read_text(encoding="utf-8"))["cases"]
                self.cvec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
                self.cmat = self.cvec.fit_transform([f"{c['name']} {c['topics']} {c['topics']} {c['summary']}" for c in self.cases])
            except Exception:
                self.cases = []

    def search_cases(self, query, refs=(), k=3):
        """Landmark cases: by case name, by linked articles, or by topic similarity."""
        if not self.cases:
            return []
        q = query.lower()
        out = {}
        for i, c in enumerate(self.cases):
            if any(a in q for a in CASE_ALIASES.get(c["id"], [])):
                out[i] = 1.0
        extra = " ".join(add for pat, add in CASE_SYN.items() if re.search(pat, q))
        words = [w for w in tokenize(query + " " + extra) if w not in STOP_EXTRA and w not in CASE_GENERIC]
        if words:
            sims = (self.cmat @ self.cvec.transform([" ".join(words)]).T).toarray().ravel()
            wants_cases = bool(re.search(CASE_WORDS, q))
            for i, c in enumerate(self.cases):
                sc = float(sims[i])
                linked = any(a in refs for a in c["articles"])
                if sc >= (0.14 if wants_cases else 0.22) or (linked and sc >= 0.06):
                    out[i] = max(out.get(i, 0), sc + (0.15 if linked else 0))
        ranked = sorted(out.items(), key=lambda kv: -kv[1])[:k]
        return [dict(self.cases[i], cscore=sc) for i, sc in ranked]

    # ---- build chunks ------------------------------------------------
    def _make_chunks(self):
        chunks = []
        def add(kind, ref, title, part, chapter, paras):
            buf = ""
            for p in paras:
                if buf and len(buf) + len(p) > CHUNK_CHARS:
                    chunks.append(self._chunk(kind, ref, title, part, chapter, buf)); buf = ""
                buf = (buf + "\n" + p).strip()
            if buf:
                chunks.append(self._chunk(kind, ref, title, part, chapter, buf))
        pre = self.data.get("preamble", "")
        add("preamble", "Preamble", "Preamble", None, None, [x for x in pre.split("\n") if x])
        for a in self.data["articles"]:
            add("article", a["number"], a["title"], a.get("part"), a.get("chapter"), a["paragraphs"] or [a["text"]])
        for s in self.data.get("annex_and_schedules", []):
            add("schedule", s["name"], s["name"], None, None, s["paragraphs"] or [s["text"]])
        # extra law texts added by the user with add_source.py (statutes, judgments, rules...)
        self.sources = []
        if SOURCES_DIR.exists():
            for f in sorted(SOURCES_DIR.glob("*.json")):
                try:
                    src = json.loads(f.read_text(encoding="utf-8"))
                    self.sources.append(src["name"])
                    if src["name"] not in LOADED_LAWS:
                        LOADED_LAWS.append(src["name"])
                    for sec in src["sections"]:
                        sec = dict(sec, paragraphs=[_clean_src(x) for x in sec["paragraphs"]])
                        num = sec.get("number")
                        if num:
                            ttl = re.sub(r"^s\.\S+\s*", "", sec["heading"]).strip() or sec["heading"]
                            add("source", f"{src['name']} s.{num}", ttl, None, None, sec["paragraphs"])
                        else:
                            add("source", f"{src['name']} {sec['heading']}".strip(), f"{src['name']} - {sec['heading']}".strip(" -"), None, None, sec["paragraphs"])
                except Exception:
                    continue
        return chunks

    @staticmethod
    def _chunk(kind, ref, title, part, chapter, text):
        label = "Preamble" if kind == "preamble" else (f"Article {ref}" if kind == "article" else ref)
        extra = PLAIN[ref][0] if kind == "article" and ref in PLAIN else ""
        return {"kind": kind, "ref": ref, "title": title, "part": part, "chapter": chapter, "text": text,
                "label": label, "search": f"{title} {title} {text} {extra} {extra}"}

    def _fit(self):
        self.vectorizer = TfidfVectorizer(lowercase=True, stop_words="english", ngram_range=(1, 2),
                                          sublinear_tf=True, min_df=1, max_df=0.85)
        self.matrix = self.vectorizer.fit_transform([c["search"] for c in self.chunks])

    # ---- search ------------------------------------------------------
    def expand(self, query):
        q = query.lower()
        extra = [add for pat, add in SYNONYMS.items() if re.search(pat, q)]
        return query + " " + " ".join(extra)

    def search(self, query, k=5, expand=True):
        """Return up to k article-level hits: {ref,label,title,part,chapter,score,chunk_text}."""
        explicit = self.explicit_refs(query)
        qtxt = self.expand(query) if expand else query
        words = [w for w in tokenize(qtxt) if w not in STOP_EXTRA]
        if not words:
            return [self._hit_from_article(n, 1.0) for n in explicit][:k]
        qv = self.vectorizer.transform([" ".join(words)])
        sims = (self.matrix @ qv.T).toarray().ravel()
        best = {}
        for i in np.argsort(-sims)[:60]:
            s = float(sims[i])
            if s <= 0:
                break
            c = self.chunks[i]
            key = c["label"]
            if key not in best or s > best[key]["score"]:
                best[key] = {"ref": c["ref"], "label": c["label"], "kind": c["kind"], "title": c["title"], "part": c["part"],
                             "chapter": c["chapter"], "score": s, "chunk_text": c["text"]}
        # nudge well-known sections, and honour "section 302" / "s. 497 CrPC" style mentions
        for pat, refs in PINS:
            if re.search(pat, query, flags=re.I):
                for r in refs:
                    if r in best:
                        best[r]["score"] += 0.12
                    else:
                        c = next((c for c in self.chunks if c["kind"] == "source" and c["label"] == r), None)
                        if c and best:
                            best[r] = {"ref": c["ref"], "label": c["label"], "kind": c["kind"], "title": c["title"], "part": c["part"],
                                       "chapter": c["chapter"], "score": 0.2, "chunk_text": c["text"]}
        for qpat, tpat in DEMOTE:
            if re.search(qpat, query, flags=re.I) and not re.search(tpat, query, flags=re.I):
                for h in best.values():
                    if h["kind"] == "source" and re.search(tpat, h["title"], flags=re.I):
                        h["score"] -= 0.3
        for m in re.finditer(r"\b(?:section|sec\.?|s\.)\s*(\d{1,3}\s?-?[A-Z]{0,2})\b", query, flags=re.I):
            num = re.sub(r"[\s-]", "", m.group(1)).upper()
            want_cr = re.search(r"crpc|criminal procedure|cr\.?p\.?c", query, flags=re.I)
            want_pc = re.search(r"\bppc\b|penal code", query, flags=re.I)
            for lbl, h in best.items():
                if h["kind"] == "source" and lbl.endswith(" s." + num):
                    ok = (want_cr and "Criminal Procedure" in lbl) or (want_pc and "Penal Code" in lbl) or not (want_cr or want_pc)
                    if ok:
                        h["score"] += 0.6
        hits = sorted(best.values(), key=lambda h: -h["score"])
        # explicit "Article 19" mentions are always placed first
        out, seen = [], set()
        for n in explicit:
            if n in self.articles:
                out.append(self._hit_from_article(n, max(hits[0]["score"] if hits else 0.5, 0.5) + 0.2)); seen.add(f"Article {n}")
        for h in hits:
            if h["label"] not in seen:
                out.append(h); seen.add(h["label"])
        return out[:k]

    def _hit_from_article(self, num, score):
        a = self.articles[num]
        return {"ref": num, "label": f"Article {num}", "kind": "article", "title": a["title"], "part": a.get("part"),
                "chapter": a.get("chapter"), "score": score, "chunk_text": a["text"][:CHUNK_CHARS]}

    @staticmethod
    def explicit_refs(query):
        found = []
        for m in re.finditer(r"\b(?:article|art\.?)\s*(\d{1,3}\s?[A-Z]{0,2})\b", query, flags=re.I):
            n = re.sub(r"\s", "", m.group(1)).upper()
            found.append(n)
        return found

    def source_info(self, ref):
        """(title, full text) of an added-law section, or None."""
        ch = [c for c in self.chunks if c["kind"] == "source" and c["ref"] == ref]
        if not ch:
            return None
        return ch[0]["title"], "\n".join(c["text"] for c in ch)

    def source_text(self, ref, max_chars=1400):
        """Full text of an added-law section (all its chunks joined)."""
        txt = "\n".join(c["text"] for c in self.chunks if c["kind"] == "source" and c["ref"] == ref)
        return txt[:max_chars]

    def best_paragraphs(self, num, query, n=2, max_chars=800):
        a = self.articles.get(num)
        if not a:
            return ""
        qw = {w for w in tokenize(self.expand(query)) if w not in STOP_EXTRA and len(w) > 2}
        scored = []
        for i, p in enumerate(a["paragraphs"]):
            pw = set(tokenize(p))
            scored.append((len(qw & pw) / (1 + 0.02 * len(pw)), -i, p))
        scored.sort(reverse=True)
        picked = sorted(scored[:n], key=lambda x: -x[1])
        text = "\n".join(p for _, _, p in picked)
        text = re.sub(r"^\d+[A-Z]{0,2}\.\s+", "", text)
        if a["paragraphs"] and a["paragraphs"][0] not in text and len(a["paragraphs"]) > 1 and len(text) < max_chars // 2:
            text = a["paragraphs"][0] + "\n" + text
        return text if len(text) <= max_chars else text[:max_chars].rsplit(" ", 1)[0] + " …"

    def cross_refs(self, num, limit=3):
        a = self.articles.get(num)
        if not a:
            return []
        seen, out = set(), []
        for m in re.finditer(r"\bArticles?\s+(\d{1,3}[A-Z]{0,2})", a["text"]):
            n = m.group(1)
            if n != num and n in self.articles and n not in seen:
                seen.add(n); out.append(n)
        return out[:limit]

    def stats(self):
        return {"extra_sources": len(self.sources), "cases": len(self.cases), "articles": len(self.articles), "chunks": len(self.chunks),
                "schedules": len(self.data.get("annex_and_schedules", [])), "vocabulary": len(self.vectorizer.vocabulary_)}

def confidence(score):
    return "High" if score >= 0.30 else ("Medium" if score >= 0.15 else "Low")

def fmt_ref(h):
    part = (h.get("part") or "").replace("PART", "Part").strip() or None
    chap = (h.get("chapter") or "").split("–")[-1].strip().title() if h.get("chapter") else None
    where = " · ".join(x for x in [part, chap] if x)
    return f"**{h['label']}: {h['title']}**" + (f"  \n*{where}*" if where else "")

# ----------------------------------------------------------------------
# PDF reading and clause splitting
# ----------------------------------------------------------------------
def read_pdf_text(file_like):
    from pypdf import PdfReader
    reader = PdfReader(file_like)
    pages = [(p.extract_text() or "") for p in reader.pages]
    text = "\n".join(pages).strip()
    if len(text) < 40:
        raise ValueError("no_text")
    return text

def split_clauses(text):
    text = re.sub(r"[ \t]+", " ", text.replace("\r", ""))
    parts = re.split(r"\n(?=\s*(?:\d+(?:\.\d+)*[\.\)]\s|\([a-z0-9]{1,3}\)\s|[A-Z][A-Z \-&]{6,}\n))", text)
    clauses, buf = [], ""
    for p in parts:
        p = re.sub(r"\s*\n\s*", " ", p).strip()
        if not p:
            continue
        if len(p) < 60 and buf and not re.match(r"\s*(?:\d+(?:\.\d+)*[\.\)]|\([a-z0-9]{1,3}\))\s", p):
            buf += " " + p
        else:
            if buf:
                clauses.append(buf)
            buf = p
    if buf:
        clauses.append(buf)
    out = []
    for c in clauses:
        if len(c) > 1400:
            out.extend(s.strip() for s in re.findall(r".{200,900}?(?:\.\s|$)", c) if s.strip())
        else:
            out.append(c)
    return out

# ----------------------------------------------------------------------
# Contract analysis rules (Contract Analyst + Legal Strategist knowledge)
# ----------------------------------------------------------------------
TOPICS = {
    "Parties and definitions": r"\bparties\b|\bhereinafter\b|\"[A-Z][a-z]+\"\s+means|between\s+.{0,60}\band\b",
    "Term and renewal": r"\bterm\b|\bduration\b|renew|commenc|effective date",
    "Payment and fees": r"payment|\bfees?\b|invoice|compensation|\bprice\b|\bsalary\b|\brent\b",
    "Liability": r"liabilit|damages|loss",
    "Indemnity": r"indemnif|hold harmless",
    "Termination": r"terminat|cancel",
    "Confidentiality": r"confidential|non-?disclosure|\bNDA\b|proprietary information",
    "Intellectual property": r"intellectual property|copyright|patent|trade-?mark|work product|work for hire|source code",
    "Governing law and disputes": r"governing law|governed by|jurisdiction|arbitrat|dispute|courts? of",
    "Non-compete and exclusivity": r"non-?compete|exclusiv|competitor",
    "Warranties": r"warrant|represent",
    "Force majeure": r"force majeure|act of god",
    "Data protection": r"personal data|privacy|data protection",
}
EXPECTED = ["Term and renewal", "Payment and fees", "Liability", "Termination", "Confidentiality", "Governing law and disputes"]

RISKS = [
    # id, severity, label, regex, why, recommendation, articles
    ("R1", "High", "Unlimited or uncapped liability",
     r"(unlimited|without (any )?limit|no limit|not (be )?limited).{0,60}liabilit|liabilit.{0,80}(unlimited|without (any )?limit|shall not be (limited|capped))",
     "One party may have to pay for every loss, however large.",
     "Ask for a cap (for example the fees paid in the last 12 months) and exclude indirect or consequential losses.", []),
    ("R2", "Medium", "Automatic renewal",
     r"automatic(ally)?\s+renew|renews?\s+automatically|auto-?renew|(shall|will)\s+be\s+renewed\s+for",
     "The contract continues for another period unless it is cancelled in time, often with a long notice period.",
     "Note the cancellation deadline in a calendar, shorten the notice period, or require a reminder before renewal.", []),
    ("R3", "High", "One-sided termination right",
     r"terminate.{0,80}(at any time|without cause|without (any )?notice|sole discretion|for any reason)|sole discretion.{0,60}terminat",
     "One party can end the contract suddenly while the other cannot.",
     "Make termination mutual, require written notice (for example 30 days) and a cure period for breaches.", []),
    ("R4", "Medium", "Broad transfer of intellectual property",
     r"(assigns?|transfers?|vests?).{0,80}(all|any|entire).{0,60}(intellectual property|rights|work|ownership)|work(s)? made for hire",
     "Ownership of everything created may pass to the other party, possibly including your own earlier tools or code.",
     "Limit the assignment to deliverables paid for, and keep ownership of background tools and pre-existing work.", ["24"]),
    ("R5", "High", "Restriction on working or doing business (non-compete)",
     r"non-?compete|shall not.{0,60}(compet|work for|provide services to|engage (in|with)).{0,60}(competitor|competing|similar)|exclusive(ly)?\s+(for|with)\b",
     "You may be prevented from earning a living in your field or from serving other clients.",
     "Limit the duration, area and scope of the restriction, or remove it.", ["18"]),
    ("R6", "Medium", "Penalty or liquidated damages",
     r"penalt(y|ies)|liquidated damages|forfeit",
     "A fixed sum or loss of deposit may be demanded even if the actual loss is small.",
     "Ask for a reasonable amount linked to the real loss and a clear definition of when it applies.", ["23", "24"]),
    ("R7", "High", "Very broad indemnity",
     r"indemnif.{0,120}(any and all|all claims|whatsoever|of any kind)|hold harmless.{0,60}(any and all|all)",
     "You may have to pay for claims you did not cause.",
     "Limit the indemnity to claims caused by your own breach or negligence, with a cap.", []),
    ("R8", "Medium", "Waiver of the right to go to court or claim",
     r"waives?\s+(all|any|its|his|her|their).{0,40}(right|claim|remed)|(irrevocably|forever)\s+waive|(no|not).{0,20}(right|entitled).{0,30}(to )?(sue|approach (a |any )?court|legal action)",
     "You may lose important legal remedies in advance.",
     "Remove or narrow the waiver so that statutory rights and access to a court or fair arbitration remain.", ["10A", "4"]),
    ("R9", "Medium", "Foreign law or distant forum",
     r"governed by.{0,30}(laws? of|law of)\s+(?!Pakistan|the Islamic Republic)[A-Z][a-z]+|(courts?|arbitration).{0,40}(London|Singapore|Dubai|New York|Delaware|outside Pakistan)",
     "Disputes may have to be fought under another country's law or in a far-away, costly place.",
     "Prefer Pakistani law and a local forum (for example Karachi or Lahore), or at least a neutral and affordable arbitration venue.", []),
    ("R10", "Medium", "Overbroad silence or gag clause",
     r"(shall not|must not|may not).{0,50}(disparage|criticiz|speak|comment|publicly).{0,60}|confidential.{0,80}(perpetual|indefinite|forever|without (any )?time limit)",
     "You may be silenced about legitimate matters, or bound forever.",
     "Set a time limit on confidentiality and allow disclosures required by law or to professional advisers.", ["19"]),
    ("R11", "High", "Discriminatory condition",
     r"(only|exclusively|solely).{0,30}\b(male|female|men|women|muslims?|non-?muslims?)\b|\b(gender|religion|caste|race|sect)\b.{0,50}(preference|not eligible|ineligible|reject|disqualif)",
     "A condition based on sex, religion, caste or race may be unlawful or contrary to constitutional values of equality.",
     "Replace it with neutral, job-related criteria and take legal advice before using the clause.", ["25", "26", "27"]),
    ("R12", "High", "Forced labour or withholding of documents",
     r"(forced|bonded|compulsory) labou?r|surrender.{0,40}(passport|CNIC|original\s+(?:\w+\s+){0,2}(documents|certificates))|work without (pay|wages?|compensation)|(retain|keep|hold).{0,40}(passport|CNIC|original\s+(?:\w+\s+){0,2}(documents|certificates))",
     "Forced or bonded work and holding someone's identity documents can be illegal.",
     "Do not accept this clause. Seek legal advice immediately.", ["11"]),
    ("R13", "Medium", "Seizure of property or deposits",
     r"(seiz|confiscat|forfeit|withhold).{0,60}(property|assets?|deposit|salary|wages?)",
     "Your property or money could be taken without a fair process.",
     "Allow deductions only for clearly defined, proven losses, and provide a way to challenge them.", ["23", "24"]),
    ("R14", "Low", "One-sided change of terms",
     r"(may|reserves? the right to).{0,40}(amend|modify|change|vary).{0,60}(at any time|unilateral|without (prior )?(notice|consent))",
     "The other party can change the rules after you sign.",
     "Require written agreement from both sides for any change.", []),
    ("R15", "Medium", "Child labour",
     r"\b(child|minor)\b.{0,50}(employ|work|labou?r)|(employ|work).{0,50}\b(child|minor)\b|under (the age of )?(14|fourteen)",
     "Employing children in factories, mines or hazardous work is prohibited.",
     "Check the age rules carefully and take legal advice.", ["11"]),
]
RISK_BY_ID = {r[0]: r for r in RISKS}
SEV_ORDER = {"High": 0, "Medium": 1, "Low": 2}
GOV_PATTERN = r"Government of Pakistan|Federal Government|Provincial Government|Government of (Sindh|Punjab|Balochistan|Khyber)|Ministry|Division of the Government"

def analyze_contract(kb, text):
    clauses = split_clauses(text)
    topics = {}
    for name, pat in TOPICS.items():
        idx = [i for i, c in enumerate(clauses) if re.search(pat, c, flags=re.I)]
        if idx:
            topics[name] = idx
    risks = []
    for rid, sev, label, pat, why, rec, arts in RISKS:
        hits = [i for i, c in enumerate(clauses) if re.search(pat, c, flags=re.I)]
        if hits:
            risks.append({"id": rid, "severity": sev, "label": label, "why": why, "recommendation": rec, "articles": arts,
                          "clause_idx": hits[:3], "quotes": [clauses[i] for i in hits[:2]]})
    # absence rule
    if "Liability" in topics and not any(r["id"] == "R1" for r in risks) and \
            not re.search(r"(cap|not exceed|limited to|maximum liability|aggregate liability)", text, flags=re.I):
        risks.append({"id": "R0", "severity": "Medium", "label": "No visible limit on liability",
                      "why": "Liability is mentioned but no cap or limit was found.",
                      "recommendation": "Add a clear cap and exclude indirect or consequential losses.", "articles": [],
                      "clause_idx": topics["Liability"][:2], "quotes": [clauses[i] for i in topics["Liability"][:2]]})
    risks.sort(key=lambda r: (SEV_ORDER[r["severity"]], r["id"]))
    missing = [t for t in EXPECTED if t not in topics]
    obligations = []
    for c in clauses:
        for s in re.split(r"(?<=[\.;])\s+", c):
            if re.search(r"\b(shall|must|agrees? to|is obliged to|undertakes? to|will pay|responsible for)\b", s, flags=re.I) and 30 < len(s) < 320:
                obligations.append(s.strip())
    government = bool(re.search(GOV_PATTERN, text))
    return {"clauses": clauses, "topics": topics, "risks": risks, "missing": missing,
            "obligations": obligations[:12], "government": government, "words": len(text.split())}

def document_queries(info, text):
    qs = []
    for r in info["risks"][:4]:
        qs.append((r["label"], r["label"] + " " + " ".join(r["quotes"])[:300]))
    for t in list(info["topics"])[:4]:
        qs.append((t, t))
    if not qs:
        qs.append(("Document overview", text[:1200]))
    return qs


def clause_label(clauses, i):
    m = re.match(r"\s*(\d+(?:\.\d+)*)[\.\)]\s", clauses[i])
    return m.group(1) if m else f"#{i + 1}"

# Questions whose best sections are well known: nudge them to the top (only matters when the law text is loaded)
def _clean_src(x):
    """Tidy text copied from official PDFs: odd semicolons, soft hyphens, leftover footnotes, '__' dashes."""
    x = x.replace("\u037e", ";").replace("\uff1b", ";").replace("\xad", "-")
    x = re.sub(r"\b(?:Ins|Subs|Rep|Added|Omitted)\.\s*by\b[^.]{0,200}?ss?\.\s*\d+[A-Za-z]*(?:\s*and\s*Sch(?:edule)?\.?)?\.", "", x)
    x = re.sub(r"\s*_{2,}\s*", " – ", x)
    return re.sub(r"\s{2,}", " ", x).strip()

# sections that look similar but are a different offence: push down for the matching question
DEMOTE = [(r"murder|kill(ing|ed)?\b|homicide|qatl", r"shibh|bis-sabab|khata")]

PINS = [
    (r"murder|kill(ing|ed)?\b|homicide|qatl", ["Pakistan Penal Code s.302", "Pakistan Penal Code s.300", "Pakistan Penal Code s.304"]),
    (r"\btheft\b|steal|stole|stolen", ["Pakistan Penal Code s.379", "Pakistan Penal Code s.378"]),
    (r"cheat|fraud|scam", ["Pakistan Penal Code s.420", "Pakistan Penal Code s.415"]),
    (r"\bbail\b", ["Code of Criminal Procedure s.497", "Code of Criminal Procedure s.498", "Code of Criminal Procedure s.496"]),
    (r"\bfir\b|first information", ["Code of Criminal Procedure s.154"]),
    (r"arrest(ed)? without warrant|police arrest|can police arrest", ["Code of Criminal Procedure s.54"]),
    (r"remand|24 hours|twenty-four hours", ["Code of Criminal Procedure s.167", "Code of Criminal Procedure s.61"]),
    (r"cheque", ["Pakistan Penal Code s.489F"]),
    (r"defam", ["Pakistan Penal Code s.500", "Pakistan Penal Code s.499"]),
]

LEGAL_SIGNAL = (r"\b(law|laws|legal|illegal|lawful|section|sections|article|punish\w*|crime|criminal|offen[cs]e|court|police|arrest\w*|bail|fir|steal\w*|stole|theft|murder\w*|kill\w*|fraud|cheat\w*|forg\w*|case|rights?|penalty|jail|prison|sentence|accused|complaint|judge|remand|custody|charge[sd]?|appeal|trial|witness|hurt|rape|kidnap\w*|blasphem\w*|defam\w*|threat\w*|cheque|property)\b")

OFFTOPIC = r"\b(poem|poetry|joke|recipe|biryani|cricket|football|movie|song|lyrics|horoscope|bitcoin|crypto|stock price|laptop|phone|mobile|python|javascript|code|essay|story|weather|translate|homework|math|calculate)\b"

FACTS_PAT = (r"\bwho (was|were|wrote|founded|invented|discovered|won|built|started|created|killed)\b"
             r"|\b(first|second|third|last|current|present|former|latest|new|old)\s+(prime minister|president|chief justice|governor|chief minister|speaker|ruler|leader)\b"
             r"|\bwho is (the )?(current|present|new)\b|\bwhen (was|did|were)\b|\bwhich year\b|\bwhat year\b|\bborn\b|\bdied\b|\bpopulation\b"
             r"|\bnational (flag|anthem|animal|bird|flower|sport|poet|dress)\b|\b(history|biography) of\b")

def facts_message(ur):
    if ur:
        return ("Yeh tareekhi ya mojooda maloomat ka sawal hai (kaun kab kis ohde par tha). Constitution sirf yeh batata hai ke koi ohda **kaise kaam karta hai** "
                "(intikhab, ikhtiyarat, halaf, hatana), yeh nahi ke us par kaun tha ya hai. Mizan is dataset se bahar jawab nahi deta.\n\n"
                "Aap yeh poochh sakte hain: How is the Prime Minister elected?  |  What oath does the President take?  |  How can the President be removed?")
    return ("This is a question about history or about who currently holds an office. The Constitution explains how an office **works** "
            "(election, powers, oath, removal), not who held or holds it, and Mizan does not answer from outside its dataset.\n\n"
            "You can ask, for example: How is the Prime Minister elected?  |  What oath does the President take?  |  How can the President be removed?")

LOADED_LAWS = []   # names of added laws (filled by KnowledgeBase), e.g. Pakistan Penal Code

def oos_message(ur):
    laws = ", ".join(LOADED_LAWS)
    ex = ("What are the rights of an arrested person?  |  Is freedom of speech guaranteed?  |  How is the Prime Minister elected?  |  What is Article 25?"
          + ("  |  What is the punishment for theft?  |  How do I get bail?" if LOADED_LAWS else ""))
    if ur:
        return ("**Yeh hamara kaam nahi.** Mizan sirf **Pakistan ke Constitution**" + (f", {laws}" if laws else "") +
                " (aur is se mutalliq muqaddamat, aur aap ke upload kiye hue contract) par kaam karta hai, kisi aur mauzu par nahi.\n\n"
                "Aap yeh poochh sakte hain: " + ex)
    return ("**This is outside what Mizan does.** Mizan works only on the **Constitution of Pakistan**" + (f", the {laws}" if laws else "") +
            " (with linked landmark cases, and any contract you upload). It does not answer questions on other topics such as weather, sports or general knowledge.\n\n"
            "You can ask, for example: " + ex)

def case_block(cases, ur):
    if not cases:
        return ""
    L = ["#### " + ("Mutalliqa ahem muqaddamat (landmark cases)" if ur else "Related landmark cases") + "\n"]
    for c in cases:
        cite = c["citation"] + ("" if c.get("verified") else (" - citation ko dobara check karein" if ur else " - please verify the citation"))
        L.append(f"**{c['name']}** ({c['year']}, {c['court']})  \n*{cite}*\n\n{c['ur'] if ur else c['summary']}\n\n[{'Zariya' if ur else 'Source'}]({c['source']})\n")
    L.append("*" + ("Yeh chuninda muqaddamat ka khulasa hai, poora faisla nahi. Hawala dene se pehle asal faisla parhein." if ur
             else "These are short summaries of selected cases, not the full judgments. Read the original judgment before citing it.") + "*\n")
    return "\n".join(L)

def is_ur(lang):
    return lang == "Roman Urdu"

def plain_for(ref, lang):
    """(simple explanation, tip) for an article, or (None, None)."""
    row = PLAIN.get(ref)
    if not row:
        return None, None
    en, ur, tip = row
    if is_ur(lang):
        return ur, TIPS_UR.get(ref, "")
    return en, tip

MONEY = r"(?:Rs\.?|PKR|USD|US\$|\$|EUR|GBP)\s?[\d,]+(?:\.\d+)?(?:\s?(?:million|lakh|lac|crore|k))?"
DURATION = r"\b(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten|twelve|thirty|sixty|ninety)\s*(?:\(\d+\)\s*)?(?:calendar |working |business )?(?:days?|weeks?|months?|years?)\b"
DATE = r"\b\d{1,2}(?:st|nd|rd|th)?\s+(?:January|February|March|April|May|June|July|August|September|October|November|December),?\s+\d{4}\b|\b(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2},?\s+\d{4}\b|\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b"

def extract_facts(text):
    def uniq(pat, flags=re.I, n=8):
        out = []
        for m in re.finditer(pat, text, flags):
            v = re.sub(r"\s+", " ", m.group(0)).strip().rstrip(",;:.")
            if v.lower() not in [x.lower() for x in out]:
                out.append(v)
        return out[:n]
    parties = []
    m = re.search(r"between\s+(.{3,80}?)\s+(?:and|&)\s+(.{3,80}?)(?=,\s|\.\s|\.$|\s\((?:the|hereinafter|\"))", text, flags=re.I | re.S)
    if m:
        parties = [re.sub(r"\s+", " ", m.group(1)).strip(), re.sub(r"\s+", " ", m.group(2)).strip()]
    law = re.search(r"governed by (?:and construed in accordance with )?the laws? of ([A-Z][a-z]+(?: [A-Z][a-z]+){0,2})", text)
    return {"Parties": parties, "Amounts": uniq(MONEY, flags=0), "Time periods": uniq(DURATION), "Dates": uniq(DATE),
            "Governing law": [law.group(1).strip()] if law else []}

def overall_rating(risks):
    hi = sum(r["severity"] == "High" for r in risks); me = sum(r["severity"] == "Medium" for r in risks)
    if hi >= 2 or hi + me >= 5: return "High risk"
    if hi == 1 or me >= 2: return "Medium risk"
    if risks: return "Low risk"
    return "No major issues found"

# ----------------------------------------------------------------------
# Agents and Team (same roles as the original project, running offline)
# ----------------------------------------------------------------------
@dataclass
class Agent:
    name: str
    role: str
    instructions: list
    handler: callable = None

    def run(self, task):
        return self.handler(task)

@dataclass
class RunOutput:
    content: str
    data: dict = field(default_factory=dict)

def _excerpt_block(kb, hit, query, n=2, max_chars=700):
    body = kb.best_paragraphs(hit["ref"], query, n=n, max_chars=max_chars) if hit["kind"] == "article" else kb.source_text(hit["ref"], 1500)
    quoted = "\n".join("> " + ln for ln in body.split("\n") if ln.strip())
    return f"{fmt_ref(hit)}\n\n{quoted}\n"

class LegalTeam:
    """Team Lead + three specialists. Each specialist is a plain Python function over the
    knowledge base; the lead decides who works on a request and merges the results."""

    def __init__(self, kb, doc_text=None):
        self.kb, self.doc_text, self.lang = kb, doc_text, "English"
        self.info = analyze_contract(kb, doc_text) if doc_text else None
        self.name = "Legal Team Lead"
        self.members = {
            "Legal Researcher": Agent("Legal Researcher", "Legal research specialist",
                ["Find relevant provisions of the Constitution", "Quote the exact text with article numbers",
                 "Show related provisions through cross-references", "Always search the knowledge base first"], self._research),
            "Contract Analyst": Agent("Contract Analyst", "Contract analysis specialist",
                ["Split the document into clauses", "Identify key terms, obligations and missing clauses",
                 "Refer to the specific clause text"], self._analyze),
            "Legal Strategist": Agent("Legal Strategist", "Legal strategy specialist",
                ["Rank risks by severity", "Give actionable recommendations", "Consider both risks and opportunities"], self._strategy),
        }

    # ---- specialists --------------------------------------------------
    def _research(self, task):
        q, lang = task.get("question"), task.get("lang", "English")
        ur = is_ur(lang)
        if q:
            hits = self.kb.search(q, k=6)
            case_hits = self.kb.search_cases(q, refs=())
            wants_cases = bool(re.search(CASE_WORDS, q, flags=re.I))
            case_strong = [c for c in case_hits if c["cscore"] >= (0.15 if wants_cases else 0.3)]

            def cases_only():
                arts = sorted({a for c in case_strong for a in c["articles"] if a in self.kb.articles}, key=article_sort_key)
                md = "### " + ("Muqaddamat se jawab" if ur else "Answer from landmark cases") + "\n\n" + case_block(case_strong, ur)
                if arts:
                    md += ("\n**Mutalliqa dafaat:** " if ur else "\n**Related articles:** ") + ", ".join(f"Article {a} ({self.kb.articles[a]['title']})" for a in arts) + "\n"
                return {"markdown": md, "refs": arts, "confidence": "Medium", "cases": [c["id"] for c in case_strong]}

            if case_strong and (case_strong[0]["cscore"] >= 1.0 or wants_cases):   # asked by case name or about cases
                return cases_only()
            if not hits or hits[0]["score"] < 0.05:
                return cases_only() if case_strong else {"markdown": oos_message(ur), "refs": [], "confidence": "Low"}
            top = hits[0]["score"]
            missing = [n for n in self.kb.explicit_refs(q) if n not in self.kb.articles]
            if missing and len(missing) == len(self.kb.explicit_refs(q)):
                msg = (f"Article {missing[0]} Constitution mein maujood nahi. Constitution mein tarteeb-war articles 1 se 280 tak hain (kuch mein A, B waghaira lagta hai, jaise 25A)." if ur
                       else f"There is no Article {missing[0]} in the Constitution. Its numbered articles run from 1 to 280 (some carry a letter such as 25A).")
                return {"markdown": msg, "refs": [], "confidence": "Low"}
            if re.search(r"represent me|be my (lawyer|advocate|attorney)|file (a )?(case|suit|petition) for me|should i sue|will i win|my chances|give me legal advice", q, flags=re.I):
                msg = ("Mizan ek maloomati tool hai, wakeel nahi. Yeh aap ki taraf se adalat mein pesh nahi ho sakta aur na hi qanooni mashwara de sakta hai. Apne muamlay ke liye licensed wakeel se milein."
                       if ur else "Mizan is an information tool, not a lawyer. It cannot represent you, file a case, predict the outcome or give legal advice. For your own matter, please consult a licensed lawyer.")
                return {"markdown": msg, "refs": [], "confidence": "Low"}
            if not self.doc_text and re.search(r"\b(is|are|does|do|can)\b.{0,25}\b(this|my|the|our) (contract|agreement|document|deed|lease)\b", q, flags=re.I):
                msg = ("Contract ya document ke bare mein jawab ke liye pehle PDF upload karein aur Contract Review ya Risk Assessment chunein." if ur
                       else "To answer questions about a contract or document, please upload the PDF first and choose Contract Review or Risk Assessment. Without the document there is nothing to check.")
                return {"markdown": msg, "refs": [], "confidence": "Low"}
            from_source = (hits[0]["kind"] == "source" and top >= 0.15 and bool(re.search(LEGAL_SIGNAL, q, flags=re.I)))
            if not from_source and not self.kb.explicit_refs(q) and re.search(FACTS_PAT, q, flags=re.I):
                if case_strong:
                    return cases_only()
                return {"markdown": facts_message(ur), "refs": [], "confidence": "Low"}
            if not from_source and not self.kb.explicit_refs(q) and (re.search(OFFTOPIC, q, flags=re.I) or top < 0.10 or (top < 0.15 and not any(re.search(pt, q.lower()) for pt in SYNONYMS))) \
                    and not any(re.search(pat, q, flags=re.I) for pat, _ in OTHER_LAWS):
                if case_strong:
                    return cases_only()
                return {"markdown": oos_message(ur), "refs": [], "confidence": "Low"}
            other = next((name for pat, name in OTHER_LAWS if re.search(pat, q, flags=re.I)), None)
            if other and from_source:
                src_name = hits[0]["label"].rsplit(" s.", 1)[0].lower()
                toks = {w for w in re.findall(r"[a-z]{4,}", src_name) if w not in {"pakistan", "code", "laws", "law", "ordinance", "act"}}
                if toks & set(re.findall(r"[a-z]{4,}", other.lower())):
                    other = None   # the added law text is exactly the law this question needs
            if other and not self.kb.explicit_refs(q):
                msg = (f"Yeh sawal mukhtalif qanoon se mutalliq lagta hai: **{other}**. Yeh qawaneen loaded law texts (Constitution aur jo qawaneen add kiye gaye) mein shamil nahi. Mehrbani kar ke wakeel se rujoo karein."
                       if ur else f"This question looks like it belongs to **{other}**, which is not part of the loaded law texts (Constitution and any added laws). Please consult a lawyer or the relevant law.")
                return {"markdown": msg, "refs": [], "confidence": "Low"}
            strong = [h for h in hits if h["score"] >= max(0.12, 0.4 * top) and (h["kind"] != "schedule" or h["score"] >= 0.8 * top)][:3]
            rest = [h for h in hits if h not in strong]
            refs = [h["ref"] for h in strong]
            md = []
            if top < 0.15:
                md.append(("> ⚠ Match kamzor hai. Ho sakta hai Constitution is sawal ka jawab na deti ho. Neeche sirf sab se qareebi dafaat hain.\n" if ur
                           else "> ⚠ Weak match. The Constitution may not answer this question. Below are only the closest provisions.\n"))
            # 1) Short answer in everyday words
            simple = []
            for h in strong:
                en_txt, tip = plain_for(h["ref"], lang)
                if en_txt:
                    simple.append((h, en_txt, tip))
            if simple:
                names = " & ".join(f"**{h['label']} ({h['title']})**" for h, _, _ in simple[:3])
                first = re.split(r"(?<=[.!?])\s", simple[0][1], maxsplit=1)[0]
                md.append("#### " + ("Mukhtasar jawab" if ur else "Short answer") + "\n")
                md.append((f"Aap ka sawal zyada tar {names} se mutalliq hai. {first}" if ur
                           else f"Your question is mainly covered by {names}. {first}") + "\n")
            only_src = bool(strong) and all(h["kind"] == "source" for h in strong)
            md.append("#### " + (("Qanoon kya kehta hai" if ur else "What the law text says") if only_src else
                                 ("Aasaan alfaaz mein (article-wari)" if ur else "In simple words, article by article")) + "\n")
            if simple:
                for h, txt, tip in simple:
                    md.append(f"**{h['label']} – {h['title']}**\n\n{txt}\n")
                    if tip and not re.search(r"clause|contract|shart|muahid", tip, flags=re.I):
                        md.append(("**Aap kya kar sakte hain:** " if ur else "**What you can do:** ") + tip + "\n")
            elif any(h["kind"] == "source" for h in strong):
                names = ", ".join(sorted({h["label"].rsplit(" s.", 1)[0] for h in strong if h["kind"] == "source"}))
                md.append((f"Yeh jawab {names} ke matn se hai. Aasaan lafzon mein wazahat ke liye local AI chalayein; warna neeche asal matn dekhein." if ur
                           else f"This comes from the text of the {names}. Turn on the local AI for a plain-language explanation; otherwise read the exact text below.") + "\n")
            else:
                md.append(("Is sawal ke liye asaan wazahat tayyar nahi hai. Neeche asal matn diya gaya hai." if ur
                           else "A simplified note is not prepared for these provisions yet. The exact text is given below.") + "\n")
            # 2) Exact text
            md.append("#### " + ("Asal matn" if ur else "Exact text") + "\n")
            for h in strong:
                md.append(_excerpt_block(self.kb, h, q))
            related = []
            for h in strong[:2]:
                related += [n for n in self.kb.cross_refs(h["ref"]) if n not in refs]
            if related:
                md.append(("**Mutalliqa dafaat:** " if ur else "**Related provisions mentioned in the text:** ") +
                          ", ".join(f"Article {n} ({self.kb.articles[n]['title']})" for n in dict.fromkeys(related)) + "\n")
            also = [f"{h['label']} ({h['title']})" for h in rest[:2] if h["kind"] == "article"]
            if also:
                md.append(("**Mumkin hai yeh bhi mutalliq hon:** " if ur else "**Other possible matches:** ") + "; ".join(also) + "\n")
            cases_shown = [c for c in self.kb.search_cases(q, refs=refs) if c["cscore"] >= 0.2][:3]
            if cases_shown:
                md.append(case_block(cases_shown, ur))
            # optional: local AI explains the retrieved texts in simple words (checked against the sources)
            ai_used, ai_note = False, None
            ai_sources = [{"ref": h["ref"], "label": h["label"], "title": h["title"],
                           "text": self.kb.best_paragraphs(h["ref"], q, n=4, max_chars=1100) if h["kind"] == "article" else self.kb.source_text(h["ref"], 1300)}
                          for h in strong[:4]]
            ai_cases = [{"name": c["name"], "citation": c["citation"], "summary": c["summary"]} for c in cases_shown]
            if task.get("smart"):
                try:
                    import llm
                    srcs = [{"ref": h["ref"], "label": h["label"], "title": h["title"],
                             "text": self.kb.best_paragraphs(h["ref"], q, n=4, max_chars=1400) if h["kind"] == "article" else self.kb.source_text(h["ref"], 1500)}
                            for h in strong]
                    text, info = llm.explain(q, srcs, cases_shown, lang)
                    if text:
                        head = ("#### Aasaan jawab (local AI ne neeche ke matn se likha)" if ur else "#### Explained simply (written by the local AI from the texts below)")
                        warn = ("*AI ka likha hua khulasa hai. Asal matn se milakar dekhein.*" if ur else "*AI-written summary of the texts below. Always compare it with the exact text.*")
                        md.insert(0, f"{head}\n\n{text}\n\n{warn}\n")
                        ai_used = True
                    else:
                        ai_note = info
                except Exception as e:
                    ai_note = f"error:{type(e).__name__}"
            return {"markdown": "\n".join(md), "refs": refs, "confidence": confidence(top), "cases": [c["id"] for c in cases_shown],
                    "ai_used": ai_used, "ai_note": ai_note, "ai_sources": ai_sources, "ai_cases": ai_cases}
        # document-based research
        sections, refs = [], []
        found = {}
        for label, query in document_queries(self.info, self.doc_text):
            for h in self.kb.search(query, k=2):
                if h["score"] >= 0.2 and h["label"] not in found:
                    found[h["label"]] = (label, h, query)
        items = list(found.values())[:6]
        for label, h, query in items:
            note, _tip = plain_for(h["ref"], task.get("lang", "English"))
            simple = (f"**{'Aasaan alfaaz mein' if is_ur(task.get('lang')) else 'In simple words'}:** {note}\n\n" if note else "")
            sections.append(f"*{'Is wajah se' if is_ur(task.get('lang')) else 'Prompted by'}: {label}*\n\n{simple}" + _excerpt_block(self.kb, h, query))
            refs.append(h["ref"])
        if not items:
            return {"markdown": "No clearly related constitutional provisions were found for this document. The Constitution sets general principles; contracts are mainly governed by ordinary statutes such as the Contract Act, 1872, which is not part of this dataset.", "refs": [], "confidence": "Low"}
        return {"markdown": "\n".join(sections), "refs": refs, "confidence": "Medium"}

    def _analyze(self, task):
        info, lang = self.info, task.get("lang", "English")
        ur = is_ur(lang)
        risks = info["risks"]
        hi = sum(r["severity"] == "High" for r in risks); me = sum(r["severity"] == "Medium" for r in risks); lo = len(risks) - hi - me
        L = []
        L.append("#### " + ("Ek nazar mein" if ur else "At a glance") + "\n")
        L.append(f"**{'Kul andaza' if ur else 'Overall'}: {overall_rating(risks)}**  \n"
                 f"{info['words']} {'alfaaz' if ur else 'words'} · {len(info['clauses'])} {'shiqain' if ur else 'clauses'} · "
                 f"{hi} {'high' if ur else 'high'} / {me} medium / {lo} low {'khatray' if ur else 'risks'}\n")
        if risks:
            L.append(("**Sab se pehle yeh dekhein:**" if ur else "**Look at these first:**"))
            for r in risks[:3]:
                why = RISK_UR.get(r["id"], r["why"]) if ur else r["why"]
                L.append(f"- **{r['label']}** (clause {', '.join(clause_label(info['clauses'], i) for i in r['clause_idx'][:3])}): {why}")
            L.append("")
        facts = extract_facts(self.doc_text)
        rows = [(k, v) for k, v in facts.items() if v]
        if rows:
            L.append("#### " + ("Ahem maloomat (khud nikali gayi)" if ur else "Key facts found") + "\n")
            for k, v in rows:
                L.append(f"- **{k}:** " + "; ".join(v))
            L.append("")
        L.append("#### " + ("Shiq-ba-shiq asaan wazahat" if ur else "Clause-by-clause in plain words") + "\n")
        risk_by_clause = {}
        for r in risks:
            for i in r["clause_idx"]:
                risk_by_clause.setdefault(i, []).append(r)
        topic_by_clause = {}
        for name, idx in info["topics"].items():
            for i in idx:
                topic_by_clause.setdefault(i, []).append(name)
        shown = 0
        for i, c in enumerate(info["clauses"]):
            ts, rs = topic_by_clause.get(i, []), risk_by_clause.get(i, [])
            if not ts and not rs:
                continue
            shown += 1
            if shown > 30:
                L.append("*" + ("Baqi shiqain mukhtasar karne ke liye nahi dikhayi gayin." if ur else "Remaining clauses are not listed to keep this short.") + "*")
                break
            title = ", ".join(ts) if ts else ("Aam shiq" if ur else "General clause")
            snippet = c if len(c) <= 220 else c[:220].rsplit(" ", 1)[0] + " …"
            L.append(f"**{'Shiq' if ur else 'Clause'} {clause_label(info['clauses'], i)}: {title}**\n\n> {snippet}\n")
            for t in ts[:2]:
                en, uu, check = CLAUSE_HELP.get(t, ("", "", ""))
                L.append(f"- {'Matlab' if ur else 'What it means'}: {uu if ur else en}")
                if check and not ur:
                    L.append(f"- Check: {check}")
            for r in rs:
                why = RISK_UR.get(r["id"], r["why"]) if ur else r["why"]
                L.append(f"- ⚠ **{r['severity']}: {r['label']}** – {why}")
            L.append("")
        if shown == 0:
            L.append(("Koi pehchani hui shiq nahi mili." if ur else "No recognisable clauses were found.") + "\n")
        if info["obligations"]:
            L.append("#### " + ("Zimmedariyan" if ur else "Who must do what") + "\n")
            L += [f"- {o}" for o in info["obligations"][:8]]
            L.append("")
        if info["missing"]:
            L.append("#### " + ("Jo aam shiqain nahi milin" if ur else "Common clauses not found") + "\n")
            L += [f"- {m}" for m in info["missing"]]
            L.append("")
        return {"markdown": "\n".join(L), "risks": risks}

    def _strategy(self, task):
        risks, lang = self.info["risks"], task.get("lang", "English")
        ur = is_ur(lang)
        if not risks:
            return {"markdown": ("Built-in checks ko koi khatarnak alfaaz nahi mile. Is ka matlab yeh nahi ke document mehfooz hai: ahem muahide wakeel se dikhwayein."
                                 if ur else "No risky wording was detected by the built-in checks. This does not mean the document is safe: have important contracts reviewed by a lawyer."), "risks": []}
        lines = []
        for r in risks:
            q = r["quotes"][0] if r["quotes"] else ""
            q = (q[:260] + " …") if len(q) > 260 else q
            why = RISK_UR.get(r["id"], r["why"]) if ur else r["why"]
            lines.append(f"**{r['severity']} {'khatra' if ur else 'risk'}: {r['label']}**\n\n{why}\n\n> {q}\n\n*{'Tajweez' if ur else 'Suggested action'}:* {r['recommendation']}\n")
        return {"markdown": "\n".join(lines), "risks": risks}

    # ---- compliance (constitutional touchpoints) -----------------------
    def _compliance(self):
        rows, used = [], set()
        for r in self.info["risks"]:
            for n in r["articles"]:
                if n in self.kb.articles and (r["id"], n) not in used:
                    used.add((r["id"], n))
                    a = self.kb.articles[n]
                    excerpt = self.kb.best_paragraphs(n, r["label"], n=1, max_chars=420)
                    note, _t = plain_for(n, self.lang)
                    simple = (f"\n{note}\n" if note else "")
                    rows.append(f"**{r['label']}** {'ka talluq' if is_ur(self.lang) else 'may touch'} **Article {n}: {a['title']}**\n{simple}\n> " + excerpt.replace("\n", "\n> ") + "\n")
        if self.info["government"] and "173" in self.kb.articles:
            a = self.kb.articles["173"]
            rows.append("**The document refers to a Government body**, so **Article 173: " + a["title"] + "** is relevant.\n\n> " +
                        self.kb.best_paragraphs("173", "contracts executive authority property", n=1, max_chars=420).replace("\n", "\n> ") + "\n")
        note = ("*How to read this:* Fundamental rights (Articles 8 to 28) are mainly rights against the State (see Article 7). "
                "For a contract between private parties they act as guidance on public policy, and the detailed rules come from ordinary laws "
                "such as the Contract Act, 1872 and labour or company laws, which are not part of this dataset.\n")
        if not rows:
            return {"markdown": "No constitutional touchpoints were found by the built-in checks.\n\n" + note, "articles": []}
        return {"markdown": "\n".join(rows) + "\n" + note, "articles": sorted({n for _, n in used}, key=article_sort_key)}

    # ---- lead -----------------------------------------------------------
    def run(self, request):
        """request = {"mode": str, "question": str|None}"""
        mode, question = request["mode"], (request.get("question") or "").strip()
        self.lang = request.get("lang", "English")
        lang = self.lang
        agents = request["agents"]
        data, md = {"mode": mode, "lang": lang}, []
        if mode == "Custom Query":
            r = self.members["Legal Researcher"].run({"question": question, "lang": lang, "smart": request.get("smart", False)})
            md.append(f"### {('Qanooni matn se jawab' if is_ur(lang) else 'Answer from the law texts') if self.kb.sources else ('Constitution se jawab' if is_ur(lang) else 'Answer from the Constitution')}\n\n*{'Match' if is_ur(lang) else 'Match confidence'}: {r.get('confidence', 'Low')}*\n\n" + r["markdown"])
            data.update({"refs": r.get("refs", []), "confidence": r.get("confidence"), "question": question, "ai_used": r.get("ai_used", False), "ai_note": r.get("ai_note"), "ai_sources": r.get("ai_sources", []), "ai_cases": r.get("ai_cases", [])})
            if self.info:
                st = self._strategy({"lang": lang})
                data["risks"] = st["risks"]
        elif mode == "Contract Review":
            a = self.members["Contract Analyst"].run({"lang": lang})
            md.append("### Contract review\n\n" + a["markdown"])
            data.update({"risks": a["risks"], "refs": []})
        elif mode == "Legal Research":
            r = self.members["Legal Researcher"].run({"lang": lang})
            md.append("### Relevant constitutional provisions\n\n" + r["markdown"])
            data.update({"refs": r["refs"], "risks": self.info["risks"]})
        elif mode == "Risk Assessment":
            a = self.members["Contract Analyst"].run({"lang": lang}); s = self.members["Legal Strategist"].run({"lang": lang})
            md.append("### Risk assessment\n\n" + s["markdown"])
            md.append("### Supporting contract details\n\n" + a["markdown"])
            data.update({"risks": s["risks"], "refs": []})
        elif mode == "Compliance Check":
            a = self.members["Contract Analyst"].run({"lang": lang}); r = self.members["Legal Researcher"].run({"lang": lang})
            c = self._compliance(); s = self.members["Legal Strategist"].run({"lang": lang})
            md.append("### Constitutional touchpoints\n\n" + c["markdown"])
            md.append("### Related provisions found in the Constitution\n\n" + r["markdown"])
            md.append("### Contract-level risks\n\n" + s["markdown"])
            data.update({"risks": s["risks"], "refs": list(dict.fromkeys(c["articles"] + r["refs"]))})
        md.append("---\n*" + DISCLAIMER + (" Added law texts: " + ", ".join(self.kb.sources) + " (official Pakistan Code text dated 30-11-2025; check the current official version)." if self.kb.sources else "") + "*")
        data["agents"] = agents; data["lang"] = lang
        return RunOutput(content="\n\n".join(md), data=data)

# ----------------------------------------------------------------------
# Result tabs
# ----------------------------------------------------------------------
def _first_sentence(text, n=260):
    t = re.sub(r"\s+", " ", text).strip()
    t = re.sub(r"^\(?1\)\s*", "", t)
    parts = re.split(r"(?<=[\.;:])\s", t)
    out = parts[0]
    for nxt in parts[1:3]:
        if len(out) >= 140 or len(out) + len(nxt) > n:
            break
        out += " " + nxt
    if len(out) > n:
        out = out[:n].rsplit(" ", 1)[0] + "…"
    return out

def make_key_points(kb, result):
    d = result["data"]; pts = []; ur = is_ur(d.get("lang"))
    if d.get("mode") == "Custom Query":
        for ref in d.get("refs", [])[:4]:
            a = kb.articles.get(ref)
            if a:
                body = re.sub(r"^\d+[A-Z]{0,2}\.\s+", "", a["paragraphs"][0]) if a["paragraphs"] else ""
                first = re.split(r"(?<=[\.;:])\s", body, maxsplit=1)[0]
                pts.append(f"- **Article {ref} ({a['title']}):** {first[:260]}")
                continue
            info = kb.source_info(ref)
            if info:
                pts.append(f"- **{ref} ({info[0]}):** {_first_sentence(info[1])}")
        if not pts:
            pts.append("- Is sawal par koi mazboot match nahi mila. Alfaaz badal kar ya article/section number likh kar dekhein." if ur
                       else "- No strong match was found. Try different words or an article/section number.")
        pts.append(("- Match ka andaza: " if ur else "- Match confidence: ") + f"**{d.get('confidence', 'Low')}**.")
        return "\n".join(pts)
    risks = d.get("risks", [])
    if risks:
        hi = [r for r in risks if r["severity"] == "High"]; me = [r for r in risks if r["severity"] == "Medium"]
        pts.append(f"- **{len(risks)} risk(s) detected:** {len(hi)} high, {len(me)} medium, {len(risks) - len(hi) - len(me)} low.")
        pts += [f"- **{r['severity']}:** {r['label']}" for r in risks[:6]]
    else:
        pts.append("- No risky wording was detected by the built-in checks.")
    for ref in d.get("refs", [])[:4]:
        a = kb.articles.get(ref)
        if a:
            pts.append(f"- Related provision: **Article {ref}** – {a['title']}")
    pts.append("- Review the full analysis tab for the exact wording and clause numbers.")
    return "\n".join(pts)

def make_recommendations(kb, result):
    d = result["data"]; recs = []
    if d.get("mode") == "Custom Query" and not d.get("risks"):
        recs = ["- Read the quoted article in full, including its provisos and clauses, in the official text.",
                "- Check whether a later amendment or an ordinary law (for example a Code or Act) gives the detailed rule.",
                "- For a real legal problem, consult a qualified lawyer; this tool only explains the text."]
        ur = is_ur(d.get("lang"))
        src_refs = [r for r in d.get("refs", []) if r not in kb.articles and kb.source_info(r)]
        if src_refs:
            recs = (["- Poora section official text mein parhein (sharten aur provisos saath), aur dekhein ke baad ki tarmeem to nahi aayi.",
                     "- Natija aksar haalat par munhasir hota hai (jurm ki qism, niyyat, saboot, case ka marhala). Isliye sirf ek section par bharosa na karein.",
                     "- Asal masle ke liye licensed wakeel se milein; yeh tool sirf matn samjhata hai, mashwara nahi deta."] if ur else
                    ["- Read the whole section in the official text, including its provisos, and check for later amendments.",
                     "- The result usually depends on the facts (type of offence, intention, proof, stage of the case), so do not rely on one section alone.",
                     "- For a real case, consult a licensed lawyer; this tool explains the text, it does not give advice."])
            seen = set()
            for ref in src_refs[:2]:
                info = kb.source_info(ref)
                for m in re.finditer(r"[Ss]ections?\s+(\d{1,3}[A-Z]{0,2})", info[1]):
                    law = ref.rsplit(" s.", 1)[0]
                    rel = f"{law} s.{m.group(1)}"
                    if rel not in seen and rel != ref and kb.source_info(rel) and len(seen) < 4:
                        seen.add(rel)
                        recs.append(f"- {'Yeh bhi parhein' if ur else 'Also read'}: **{rel}** ({kb.source_info(rel)[0]}).")
            if any("Criminal Procedure" not in r for r in src_refs) and any("Code of Criminal Procedure" in kb.sources for _ in [0]):
                recs.append("- Giraftari, bail, FIR aur trial ke tareeqe ke liye Code of Criminal Procedure (CrPC) ke sections bhi dekhein." if ur
                            else "- For arrest, bail, FIR and trial procedure, also look at the Code of Criminal Procedure (CrPC) sections.")
        for ref in d.get("refs", [])[:2]:
            if ref in kb.articles:
                recs.append(f"- Also read **Article {ref}: {kb.articles[ref]['title']}** in full.")
        return "\n".join(recs)
    risks = d.get("risks", [])
    for sev in ("High", "Medium", "Low"):
        group = [r for r in risks if r["severity"] == sev]
        if group:
            recs.append(f"**{sev} priority**\n")
            recs += [f"- **{r['label']}:** {r['recommendation']}" for r in group]
            recs.append("")
    if not risks:
        recs.append("- Keep a signed copy, note all dates and deadlines, and have important contracts reviewed by a lawyer.")
    recs.append("- Do not sign until every unclear clause has been explained to you in writing.")
    recs.append("- Take a qualified lawyer's advice before relying on this analysis.")
    return "\n".join(recs)