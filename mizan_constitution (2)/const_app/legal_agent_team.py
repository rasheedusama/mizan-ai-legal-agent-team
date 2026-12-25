import base64
import logging
import os
from datetime import datetime
from io import BytesIO
from pathlib import Path

import streamlit as st

import llm
from local_engine import (
    DISCLAIMER, KnowledgeBase, LegalTeam, RunOutput, make_key_points, make_recommendations, read_pdf_text,
)

BASE_DIR = Path(__file__).resolve().parent

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("mizan")

# ----------------------------------------------------------------------
# Settings (yahan se badal sakte hain)
# ----------------------------------------------------------------------
BRAND_NAME = "Mizan"            # naam badalna ho to sirf yahan
BRAND_URDU = "میزان"             # Urdu likhawat (khali chhor dein to hat jayegi)
BRAND_TAGLINE = "AI Legal Agent Team"

# Footer ki maloomat
PROJECT_LABEL = "Final Year Project"
PROJECT_YEAR = "2026"
TEAM = [("Usama Rasheed", "UR"), ("Sahil", "S")]   # (naam, initials). Sahil ka poora naam yahan likh dein
UNIVERSITY = "SZABIST Karachi"                       # ghalat ho to badal dein, khali chhorein to hat jayegi
SUPERVISOR = ""                                      # jaise "Supervised by Dr. ...". Khali = nahi dikhega
LOCATION = "Karachi, Pakistan"
GITHUB_URL = ""                                      # link daalenge to icon nazar aayega
LINKEDIN_URL = ""

# .env ki zaroorat nahi. Debug detail dekhne ke liye SHOW_DEBUG=1 set karein.
SHOW_DEBUG = os.getenv("SHOW_DEBUG") == "1"

# ----------------------------------------------------------------------
# Analysis types (nav icons Material Symbols ke naam hain)
# ----------------------------------------------------------------------
ANALYSIS_CONFIGS = {
    "Contract Review": {
        "label": "Contract Review",
        "icon": ":material/description:",
        "query": "Review this contract and identify key terms, obligations, and potential issues.",
        "agents": ["Contract Analyst"],
        "description": "Detailed contract analysis focusing on terms and obligations",
    },
    "Legal Research": {
        "label": "Legal Research",
        "icon": ":material/travel_explore:",
        "query": "Find the constitutional provisions related to this document.",
        "agents": ["Legal Researcher"],
        "description": "Finds the articles of the Constitution of Pakistan that relate to your document",
    },
    "Risk Assessment": {
        "label": "Risk Assessment",
        "icon": ":material/gpp_maybe:",
        "query": "Analyze potential legal risks and liabilities in this document.",
        "agents": ["Contract Analyst", "Legal Strategist"],
        "description": "Combined risk analysis and strategic assessment",
    },
    "Compliance Check": {
        "label": "Compliance Check",
        "icon": ":material/verified_user:",
        "query": "Check this document for regulatory compliance issues.",
        "agents": ["Legal Researcher", "Contract Analyst", "Legal Strategist"],
        "description": "Checks your document against the rights and rules in the Constitution",
    },
    "Custom Query": {
        "label": "Ask a Question",
        "icon": ":material/question_answer:",
        "query": None,
        "agents": ["Legal Researcher", "Contract Analyst", "Legal Strategist"],
        "description": "Ask anything about the Constitution of Pakistan. A document is optional",
    },
}
NAV_ORDER = list(ANALYSIS_CONFIGS.keys())

AGENT_ICONS = {
    "Legal Researcher": "search",
    "Contract Analyst": "doc",
    "Legal Strategist": "compass",
}

TEAM_CARDS = [
    ("scales", "Team Lead", "Reads your question, decides who should work on it and puts the answer together."),
    ("search", "Legal Researcher", "Searches the Constitution of Pakistan and quotes the exact article."),
    ("doc", "Contract Analyst", "Goes through clauses, obligations and unusual terms one by one."),
    ("compass", "Legal Strategist", "Weighs the risks and turns them into practical next steps."),
]

# ----------------------------------------------------------------------
# Icons: line icons jo CSS mask se rang badal lete hain
# ----------------------------------------------------------------------
ICON_PATHS = {
    "scales": "M12 3v18M7 21h10M5 7h14M5 7l-3 7a3 3 0 0 0 6 0L5 7zM19 7l-3 7a3 3 0 0 0 6 0L19 7z",
    "doc": "M7 3h7l5 5v13H7zM14 3v5h5M10 13h6M10 17h6",
    "search": "M11 4a7 7 0 1 0 0 14 7 7 0 0 0 0-14zM21 21l-5-5M8.5 11h5",
    "alert": "M12 3l8 3v6c0 5-3.5 8-8 9-4.5-1-8-4-8-9V6zM12 8v5M12 16.5v.01",
    "check": "M5 12.5l4.5 4.5L19 7.5",
    "upload": "M12 16V4M7 9l5-5 5 5M4 17v3h16v-3",
    "lock": "M6 11h12v10H6zM8.5 11V8a3.5 3.5 0 0 1 7 0v3",
    "compass": "M12 3a9 9 0 1 0 0 18 9 9 0 0 0 0-18zM15.5 8.5l-2 5-5 2 2-5z",
    "cap": "M2 9l10-5 10 5-10 5zM6 11.5V16c0 1.5 3 3 6 3s6-1.5 6-3v-4.5M22 9v6",
    "pin": "M12 21s7-6.2 7-11a7 7 0 1 0-14 0c0 4.8 7 11 7 11zM12 12a2.5 2.5 0 1 0 0-5 2.5 2.5 0 0 0 0 5z",
    "code": "M8 8l-5 4 5 4M16 8l5 4-5 4M14 5l-4 14",
    "link": "M10 14a4 4 0 0 0 5.7 0l3-3a4 4 0 0 0-5.7-5.7l-1 1M14 10a4 4 0 0 0-5.7 0l-3 3a4 4 0 0 0 5.7 5.7l1-1",
    "user": "M12 12a4 4 0 1 0 0-8 4 4 0 0 0 0 8zM4 21c0-4 3.6-6 8-6s8 2 8 6",
}


def _b64(text: str) -> str:
    return base64.b64encode(text.encode("utf-8")).decode("ascii")


def icon(name: str) -> str:
    return f'<i class="ic ic-{name}"></i>'


PATTERN_SVG = (
    "<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 96 96'>"
    "<g transform='translate(30 30) scale(1.5)' fill='none' stroke='#E4C98B' stroke-opacity='.13' "
    "stroke-width='1.1' stroke-linecap='round' stroke-linejoin='round'>"
    f"<path d='{ICON_PATHS['scales']}'/></g></svg>"
)


def build_css(active_index: int) -> str:
    css_path = BASE_DIR / "styles.css"
    css = css_path.read_text(encoding="utf-8") if css_path.exists() else ""

    root_vars = [f'--pattern: url("data:image/svg+xml;base64,{_b64(PATTERN_SVG)}");']
    icon_rules = []
    for name, path in ICON_PATHS.items():
        svg = (
            "<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='#000' "
            "stroke-width='1.7' stroke-linecap='round' stroke-linejoin='round'>"
            f"<path d='{path}'/></svg>"
        )
        icon_rules.append(f'.ic-{name} {{ --m: url("data:image/svg+xml;base64,{_b64(svg)}"); }}')

    css += "\n:root { " + " ".join(root_vars) + " }\n" + "\n".join(icon_rules)

    # Active nav card
    css += f"""
.st-key-nav_{active_index} button {{
  background: linear-gradient(170deg, #0f4f3e, #06281f) !important;
  border-color: #06281f !important;
  color: #fff !important;
  box-shadow: 0 22px 36px -18px rgba(6, 40, 31, .8);
}}
.st-key-nav_{active_index} button [data-testid="stIconMaterial"] {{
  background: #b98a3c !important; color: #06281f !important; border-color: #e4c98b !important;
}}
.st-key-nav_{active_index} button p {{ color: #fff !important; }}
"""
    return css



# ----------------------------------------------------------------------
# Backend: offline engine (no API, no internet). See local_engine.py
# ----------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def load_kb():
    """Constitution JSON load karo aur search index banao (pehli baar), phir cache."""
    return KnowledgeBase()


@st.cache_data(ttl=20, show_spinner=False)
def local_ai_model():
    """Ollama chal raha ho to model ka naam, warna None (har 20 second mein dobara check)."""
    return llm.available_model()


def init_session_state():
    defaults = {
        "legal_team": None,
        "doc_text": None,
        "current_doc": None,
        "analysis_type": "Custom Query",
        "result": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def friendly_error(e: Exception) -> str:
    log.error("Backend error: %s", e)
    if str(e) == "no_text":
        text = "This PDF has no readable text (it may be a scan). Please upload a text-based PDF."
    else:
        text = "Something went wrong while processing your request. Please try again."
    if SHOW_DEBUG:
        text += f"\n\n{e}"
    return text


def get_team():
    """Team banao: document ho to document ke saath, warna sirf Constitution ke saath."""
    return LegalTeam(load_kb(), st.session_state.doc_text)


def build_request(analysis_type: str, user_query):
    cfg = ANALYSIS_CONFIGS[analysis_type]
    return {"mode": analysis_type, "question": user_query, "agents": cfg["agents"],
            "lang": st.session_state.get("lang", "English"),
            "smart": False}


def key_points_for(analysis_type: str, analysis_data: dict) -> str:
    return make_key_points(load_kb(), {"data": analysis_data})


def recommendations_for(analysis_type: str, analysis_data: dict) -> str:
    return make_recommendations(load_kb(), {"data": analysis_data})


# ----------------------------------------------------------------------
# UI pieces
# ----------------------------------------------------------------------
def select_analysis(name: str):
    st.session_state.analysis_type = name


def brand_html() -> str:
    urdu = f'<span class="brand-ur" lang="ur" dir="rtl">{BRAND_URDU}</span>' if BRAND_URDU else ""
    return (
        '<span class="brand">'
        f'<span class="logo">{icon("scales")}</span>'
        f'<span class="brand-text"><span class="brand-name">{BRAND_NAME}</span>'
        f'<span class="brand-sub">{BRAND_TAGLINE}</span></span>{urdu}</span>'
    )


def render_hero():
    points = "".join(
        f'<li><span class="tick">{icon("check")}</span>{t}</li>'
        for t in ("Answers quoted from the Constitution of Pakistan", "Risky clauses flagged in plain language", "Works fully offline on its own data")
    )
    html = (
        '<div class="band hero-band"><div class="wrap">'
        f'<div class="topbar">{brand_html()}'
        '</div>'
        '<div class="hero-grid">'
        '<div class="hero-copy">'
        f'<div class="fyp-tag">{icon("cap")}{PROJECT_LABEL} {PROJECT_YEAR}</div>'
        '<div class="hero-title" role="heading" aria-level="1">The Constitution of Pakistan, explained by a legal team.</div>'
        f'<p class="hero-text">{BRAND_NAME} is trained on the full text of the Constitution. Ask a question, or upload a contract and see which articles apply. '
        'Made for law students, lawyers and business owners in Pakistan.</p>'
        f'<ul class="hero-points">{points}</ul>'
        '</div>'
        '<div class="doc-stage"><div class="doc-sheet">'
        '<div class="how-title">How it works</div>'
        '<ol class="how">'
        f'<li><span class="orb">{icon("upload")}</span><div><b>Ask or upload</b><p>Type a question, or add a contract, agreement or notice (optional).</p></div></li>'
        f'<li><span class="orb">{icon("search")}</span><div><b>The team searches the Constitution</b><p>Researcher, analyst and strategist work on it together.</p></div></li>'
        f'<li><span class="orb">{icon("doc")}</span><div><b>Get a clear answer</b><p>Exact articles, key points and recommendations in plain language.</p></div></li>'
        '</ol>'
        f'<div class="how-foot">{icon("lock")}Runs on your own computer. Nothing is sent online.</div>'
        '</div></div>'
        '</div></div></div>'
    )
    st.markdown(html, unsafe_allow_html=True)


def render_nav():
    st.markdown(
        '<div class="section-head"><div class="section-title">What would you like to do?</div>'
        '<p class="section-sub">Pick a mode. The team adjusts its approach to match.</p></div>',
        unsafe_allow_html=True,
    )
    with st.container(key="nav_grid"):
        for i, name in enumerate(NAV_ORDER):
            cfg = ANALYSIS_CONFIGS[name]
            st.button(
                cfg["label"],
                key=f"nav_{i}",
                icon=cfg["icon"],
                on_click=select_analysis,
                args=(name,),
            )




def render_upload_card():
    uploaded_file = None
    st.markdown(
        '<div class="panel-title"><span class="step-no">1</span>Upload your document</div>'
        '<div class="panel-sub">Optional for questions. Needed for the reviews. PDF contracts, agreements or notices.</div>',
        unsafe_allow_html=True,
    )
    uploaded_file = st.file_uploader(
        "Upload legal document", type=["pdf"], label_visibility="collapsed"
    )

    if uploaded_file:
        if uploaded_file.name != st.session_state.current_doc:
            with st.spinner("Reading your document..."):
                try:
                    text = read_pdf_text(BytesIO(uploaded_file.getvalue()))
                    st.session_state.doc_text = text
                    st.session_state.legal_team = get_team()
                    st.session_state.current_doc = uploaded_file.name
                    st.session_state.result = None
                except Exception as e:
                    st.session_state.doc_text = None
                    st.session_state.legal_team = None
                    st.session_state.current_doc = None
                    st.error(friendly_error(e))
        if st.session_state.legal_team and st.session_state.current_doc == uploaded_file.name:
            st.markdown(
                f'<div class="status-ok">{icon("check")}Ready: {uploaded_file.name}</div>',
                unsafe_allow_html=True,
            )
    else:
        if st.session_state.current_doc:  # file hata di gayi
            st.session_state.doc_text = None
            st.session_state.legal_team = None
            st.session_state.current_doc = None
            st.session_state.result = None
        st.markdown(
            '<div class="empty-hint">No document yet. You can still ask questions about the Constitution.</div>',
            unsafe_allow_html=True,
        )
    return uploaded_file


def render_work_card(uploaded_file):
    analysis_type = st.session_state.analysis_type
    cfg = ANALYSIS_CONFIGS[analysis_type]
    has_doc = bool(uploaded_file and st.session_state.legal_team
                   and st.session_state.current_doc == uploaded_file.name)
    needs_doc = analysis_type != "Custom Query"
    ready = has_doc or not needs_doc

    chips = "".join(
        f'<span class="chip"><span class="mini">{icon(AGENT_ICONS[a])}</span>{a}</span>'
        for a in cfg["agents"]
    )
    st.markdown(
        f'<div class="panel-title"><span class="step-no">2</span>{cfg["label"]}</div>'
        f'<div class="panel-sub">{cfg["description"]}.</div>'
        f'<div class="chips">{chips}</div>',
        unsafe_allow_html=True,
    )

    user_query = None
    if analysis_type == "Custom Query":
        user_query = st.text_area(
            "Your question",
            placeholder="For example: What are the rights of an arrested person?",
            height=120,
            label_visibility="collapsed",
            key="custom_query",
        )

    st.segmented_control(
        "Explain in", ["English", "Roman Urdu"], default="English", key="lang",
        label_visibility="collapsed", selection_mode="single",
    )
    if not st.session_state.get("lang"):
        st.session_state["lang"] = "English"
    if analysis_type == "Custom Query":
        model = local_ai_model()
        if model:
            st.toggle("Write answer with local AI (recommended)", value=True, key="use_ai")
            st.markdown(f'<div class="empty-hint" style="margin-top:-.2rem">Local AI ready ({model}): it writes the answer from the matched articles. The exact articles are shown below it.</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="empty-hint" style="margin-top:-.2rem">Answers appear instantly. Optional: install Ollama for fuller written explanations.</div>', unsafe_allow_html=True)
    label = "Get answer" if analysis_type == "Custom Query" else "Analyze document"
    clicked = st.button(label, key="analyze_btn", icon=":material/gavel:", disabled=not ready)
    if not ready:
        st.markdown(
            '<div class="empty-hint">Upload a document first, then press Analyze.</div>',
            unsafe_allow_html=True,
        )

    if clicked:
        if analysis_type == "Custom Query" and not (user_query or "").strip():
            st.warning("Please type your question first.")
            return
        with st.spinner("The legal team is working..."):
            try:
                team = st.session_state.legal_team if has_doc else get_team()
                out: RunOutput = team.run(build_request(analysis_type, user_query))
                st.session_state.result = {
                    "type": analysis_type,
                    "doc": uploaded_file.name if has_doc else None,
                    "analysis": out.content,
                    "data": out.data,
                    "key_points": None,
                    "recommendations": None,
                }
            except Exception as e:
                st.session_state.result = None
                st.error(friendly_error(e))


def render_workbench():
    with st.container(key="workbench"):
        render_nav()
        st.markdown('<div class="wb-rule"></div>', unsafe_allow_html=True)
        with st.container(key="wb_cols"):
            left, right = st.columns([1, 1.35], gap="medium")
            with left:
                uploaded_file = render_upload_card()
            with right:
                render_work_card(uploaded_file)




def render_results():
    result = st.session_state.result
    if not result:
        return

    cfg = ANALYSIS_CONFIGS[result["type"]]
    meta = f'Document: {result["doc"]}' if result.get("doc") else "Source: Constitution of Pakistan" + "".join(f", {n}" for n in getattr(load_kb(), "sources", []))
    with st.container(key="result_wrap"):
        with st.container(key="result_card"):
            st.markdown(
                f'<div class="result-head">{cfg["label"]} results</div>'
                f'<div class="result-meta">{meta}</div>',
                unsafe_allow_html=True,
            )
            note = (result.get("data") or {}).get("ai_note")
            if note and note != "no_model":
                st.info("The smart explanation was not used this time (its output could not be checked against the articles), so the built-in explanation is shown.")
            tabs = st.tabs(["Analysis", "Key Points", "Recommendations"])

            with tabs[0]:
                data = result.get("data") or {}
                if result["type"] == "Custom Query" and data.get("ai_sources") and local_ai_model():
                    head = "Aasaan jawab (local AI)" if data.get("lang") == "Roman Urdu" else "Answer (written by the local AI from the articles below)"
                    foot = "*AI-written from the matched articles only. Always compare it with the exact text below.*"
                    if result.get("ai_text"):
                        st.markdown(f"#### {head}\n\n{result['ai_text']}\n\n{foot}")
                    elif st.session_state.get("use_ai", True) and not result.get("ai_tried"):
                        st.markdown(f"#### {head}")
                        stream = llm.Streamer(data.get("question", ""), data["ai_sources"], data.get("ai_cases", []), data.get("lang", "English"))
                        box = st.write_stream(stream)
                        result["ai_tried"] = True
                        if stream.ok:
                            result["ai_text"] = stream.text
                            st.markdown(foot)
                        else:
                            result["ai_fail"] = stream.reason
                            st.warning("The AI answer could not be verified against the articles (or the AI was unavailable), so it is hidden. The built-in answer below is still valid.")
                        st.session_state.result = result
                        if stream.ok:
                            st.rerun()
                    elif result.get("ai_fail"):
                        st.warning("The AI answer could not be verified against the articles, so the built-in answer below is shown.")
                st.markdown(result["analysis"] or "No analysis was returned.")

            for tab, field, label, fn in (
                (tabs[1], "key_points", "Create key points", key_points_for),
                (tabs[2], "recommendations", "Create recommendations", recommendations_for),
            ):
                with tab:
                    if result[field]:
                        st.markdown(result[field])
                    elif st.button(label, key=f"gen_{field}"):
                        with st.spinner("Working on it..."):
                            try:
                                result[field] = fn(result["type"], result["data"])
                                st.session_state.result = result
                                st.rerun()
                            except Exception as e:
                                st.error(friendly_error(e))


def render_team_section():
    cards = "".join(
        f'<div class="agent"><span class="orb">{icon(ic)}</span>'
        f'<div class="agent-name">{name}</div><p>{text}</p></div>'
        for ic, name, text in TEAM_CARDS
    )
    st.markdown(
        '<section class="team"><div class="section-head" style="margin-bottom:0">'
        '<div class="section-title">Meet your legal team</div>'
        '<p class="section-sub">Four specialists work on every request, the same way a small legal practice would.</p></div>'
        f'<div class="team-grid">{cards}</div></section>',
        unsafe_allow_html=True,
    )


def render_footer():
    people = "".join(
        f'<span class="person"><span class="av">{initials}</span><span class="nm">{name}</span></span>'
        for name, initials in TEAM
    )
    names = " and ".join(n for n, _ in TEAM)

    lines = []
    if UNIVERSITY:
        lines.append(f'<div class="f-line">{icon("cap")}{UNIVERSITY}</div>')
    if SUPERVISOR:
        lines.append(f'<div class="f-line">{icon("user")}{SUPERVISOR}</div>')
    project_lines = "".join(lines)

    socials = ""
    if GITHUB_URL:
        socials += f'<a class="social" href="{GITHUB_URL}" target="_blank" rel="noopener" aria-label="GitHub">{icon("code")}</a>'
    if LINKEDIN_URL:
        socials += f'<a class="social" href="{LINKEDIN_URL}" target="_blank" rel="noopener" aria-label="LinkedIn">{icon("link")}</a>'
    socials_html = f'<div class="socials">{socials}</div>' if socials else ""

    st.markdown(
        '<div class="band footer-band"><div class="footer-top"></div><div class="wrap">'
        '<div class="footer-grid">'
        f'<div>{brand_html()}<p class="f-blurb">A legal assistant trained on the Constitution of Pakistan. A team of specialists searches, reads and advises, '
        'so you can understand your rights and your documents.</p></div>'
        f'<div><div class="f-label">{icon("cap")}{PROJECT_LABEL} {PROJECT_YEAR}</div>'
        f'<div class="f-title">Designed and built by</div><div class="people">{people}</div>{project_lines}</div>'
        f'<div><div class="f-label">{icon("pin")}Based in</div>'
        f'<div class="f-line">{LOCATION}</div>'
        '<p class="f-note">Answers come from the text of the Constitution (as modified up to 28 February 2012) for information only. They are not legal advice, so please check important decisions with a qualified lawyer.</p>'
        f'{socials_html}</div>'
        '</div>'
        f'<div class="footer-bottom"><span>&copy; {datetime.now().year} {BRAND_NAME}. {PROJECT_LABEL} by {names}.</span>'
        '<span>Made in Pakistan</span></div>'
        '</div></div>',
        unsafe_allow_html=True,
    )


def main():
    st.set_page_config(
        page_title=f"{BRAND_NAME} | {BRAND_TAGLINE}",
        page_icon="⚖️",
        layout="wide",
        initial_sidebar_state="collapsed",
        menu_items={"Get help": None, "Report a bug": None, "About": None},
    )
    init_session_state()

    active = NAV_ORDER.index(st.session_state.analysis_type)
    st.markdown(f"<style>{build_css(active)}</style>", unsafe_allow_html=True)

    render_hero()
    render_workbench()
    render_results()
    render_team_section()
    render_footer()


if __name__ == "__main__":
    main()