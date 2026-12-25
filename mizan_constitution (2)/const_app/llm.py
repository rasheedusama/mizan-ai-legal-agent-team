"""Optional local AI writer (Ollama). Runs on the same computer, no internet, no API key.

Mizan first finds the exact articles (retrieval). If a local model is available, the model is asked to
EXPLAIN those articles in simple words, using ONLY the supplied text. The answer is then checked: if it cites an
article that was not supplied, it is thrown away and the built-in explanation is used instead.

Install (optional):  https://ollama.com  then in a terminal:  ollama pull llama3.1:8b
"""
import json
import os
import re
import urllib.request

HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
PREFERRED = ["llama3.1:8b", "llama3.1", "qwen2.5:7b", "mistral", "llama3.2:3b", "llama3.2", "gemma2:9b", "phi3"]
TIMEOUT = int(os.getenv("MIZAN_LLM_TIMEOUT", "180"))


def _get(path, timeout=1.5):
    with urllib.request.urlopen(HOST + path, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def available_model():
    """Name of the model to use, or None when Ollama is not running / has no model."""
    try:
        names = [m["name"] for m in _get("/api/tags").get("models", [])]
    except Exception:
        return None
    want = os.getenv("MIZAN_MODEL")
    if want:
        return want if any(n == want or n.startswith(want) for n in names) else None
    for p in PREFERRED:
        for n in names:
            if n == p or n.startswith(p + ":") or n == p + ":latest":
                return n
    return names[0] if names else None


SYSTEM = (
    "You are Mizan, a careful legal-information assistant for ordinary people in Pakistan. "
    "Answer ONLY from the SOURCES given. Never use outside knowledge, never invent articles, cases or numbers. "
    "Answer the person's exact question; if it has several parts, answer each part. "
    "If the sources do not fully answer the question, say clearly what is missing (for example a criminal-law section or a statute that is not in the sources) and do not guess. "
    "Write for someone with no legal background: short sentences, everyday words, explain any legal term in brackets. "
    "Structure: (1) 'Short answer' in 1-2 sentences that directly answers the question. "
    "(2) 'Explanation' as 3-5 short bullet points; after each point give the source in square brackets using the exact label, like [Article 19] or [Pakistan Penal Code s.302]. "
    "(3) 'What this means for you' in 1-2 sentences. "
    "Only cite articles or sections that appear in the SOURCES. If a source is a penal-code section, state the punishment exactly as written and do not add other punishments. This is information, not legal advice; do not tell the person they will win or lose."
)


def build_prompt(question, sources, cases, lang):
    parts = []
    for s in sources:
        parts.append(f"[{s['label']}] {s['title']}\n{s['text']}")
    for c in cases:
        parts.append(f"[Case: {c['name']}, {c['citation']}] {c['summary']}")
    if lang == "Roman Urdu":
        lang_line = ("LANGUAGE: Write the WHOLE answer in Roman Urdu (Urdu written in English letters), simple and clear, like explaining to a neighbour. "
                     "Use exactly these three headings: 'Mukhtasar jawab:', 'Wazahat:', 'Aap ke liye matlab:'. "
                     "Keep article/section numbers, law names and case names in English inside [square brackets]. Do not answer in English.")
        tail = "Ab Roman Urdu mein jawab likhein (Mukhtasar jawab, Wazahat, Aap ke liye matlab)."
    else:
        lang_line = "LANGUAGE: Write the answer in simple English."
        tail = ""
    return f"{SYSTEM}\n{lang_line}\n\nSOURCES:\n" + "\n\n".join(parts) + f"\n\nQUESTION: {question}\n{tail}\nANSWER:"


def cited_articles(text):
    return {m.upper() for m in re.findall(r"Article\s+(\d{1,3}[A-Za-z]{0,2})", text)}


SEC_PAT = r"(?:Sections?|\bs\.|\bss\.)\s*(\d{1,3}(?:-[A-Za-z]{1,2}|[A-Za-z]{1,2})?)"


def cited_sections(text):
    return {m.upper() for m in re.findall(SEC_PAT, text, flags=re.I)}


def unsupported(text, sources):
    """Articles / sections the answer cites that were neither supplied nor mentioned inside the supplied texts."""
    blob = " ".join(f"{x.get('label','')} {x.get('ref','')} {x.get('text','')}" for x in sources)
    ok_art = {a.upper() for a in re.findall(r"Article\s+(\d{1,3}[A-Za-z]{0,2})", blob)} | {str(x["ref"]).upper() for x in sources}
    ok_sec = {a.upper() for a in re.findall(SEC_PAT, blob, flags=re.I)}
    bad = {"Article " + a for a in cited_articles(text) - ok_art} | {"Section " + a for a in cited_sections(text) - ok_sec}
    return bad


def explain(question, sources, cases=(), lang="English", model=None):
    """Return (text, model) or (None, reason). `sources` = [{label,title,text,ref}]"""
    model = model or available_model()
    if not model:
        return None, "no_model"
    prompt = build_prompt(question, sources, list(cases), lang)
    body = json.dumps({"model": model, "prompt": prompt, "stream": False,
                       "options": {"temperature": 0.2, "num_ctx": 4096, "num_predict": 380}}).encode("utf-8")
    req = urllib.request.Request(HOST + "/api/generate", data=body, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
            text = json.loads(r.read().decode("utf-8")).get("response", "").strip()
    except Exception as e:  # timeout, connection, bad json
        return None, f"error:{type(e).__name__}"
    if len(text) < 40:
        return None, "empty"
    bad = unsupported(text, sources)
    if bad:
        return None, "unsupported_citation:" + ",".join(sorted(bad))
    return text, model


class Streamer:
    """Streams the model's answer token by token. Iterate it (e.g. st.write_stream), then check .text / .ok / .reason.
    The citation check runs after streaming ends; if it fails, .ok is False and the caller shows the built-in answer."""

    def __init__(self, question, sources, cases=(), lang="English", model=None):
        self.model = model or available_model()
        self.sources = sources
        self.prompt = build_prompt(question, sources, list(cases), lang)
        self.text, self.ok, self.reason = "", False, None

    def __iter__(self):
        if not self.model:
            self.reason = "no_model"
            return
        body = json.dumps({"model": self.model, "prompt": self.prompt, "stream": True,
                           "options": {"temperature": 0.2, "num_ctx": 4096, "num_predict": 450}}).encode("utf-8")
        req = urllib.request.Request(HOST + "/api/generate", data=body, headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
                for line in r:
                    if not line.strip():
                        continue
                    d = json.loads(line.decode("utf-8"))
                    piece = d.get("response", "")
                    if piece:
                        self.text += piece
                        yield piece
                    if d.get("done"):
                        break
        except Exception as e:
            self.reason = f"error:{type(e).__name__}"
            return
        self.text = self.text.strip()
        bad = unsupported(self.text, self.sources)
        if len(self.text) < 40:
            self.reason = "empty"
        elif bad:
            self.reason = "unsupported_citation:" + ",".join(sorted(bad))
        else:
            self.ok = True
