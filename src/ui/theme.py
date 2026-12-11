"""Visual theme for the FinRAG web app: midnight black, pure white, lime green.

Palette
    Midnight Black  #0B0B0C   page background
    Pure White      #FFFFFF   text
    Lime Green      #C6F432   accent: highlights, primary buttons, active tab, glow
Type
    Serif display (Instrument Serif) for headlines, Inter for body text,
    JetBrains Mono for small uppercase labels. Each falls back to a system font offline.
"""
from html import escape

import streamlit as st

BLACK = "#0B0B0C"
WHITE = "#FFFFFF"
LIME = "#C6F432"
LIME_SHADES = ["#C6F432", "#8DB01F", "#55691A"]  # chart series, strongest first

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Instrument+Serif:ital@0;1&family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;500&display=swap');

:root {{
  --black: {BLACK}; --white: {WHITE}; --lime: {LIME};
  --panel: #121214; --panel-2: #0F0F11; --line: #222428; --muted: #8A8F98;
  --serif: 'Instrument Serif', 'Times New Roman', Georgia, serif;
  --sans: 'Inter', system-ui, -apple-system, 'Segoe UI', sans-serif;
  --mono: 'JetBrains Mono', ui-monospace, 'Cascadia Mono', Consolas, monospace;
}}

/* page */
.stApp {{
  background:
    radial-gradient(900px 420px at 50% -6%, rgba(198,244,50,.16), transparent 62%),
    radial-gradient(700px 300px at 50% 105%, rgba(198,244,50,.06), transparent 70%),
    var(--black);
  color: var(--white);
  font-family: var(--sans);
}}
[data-testid="stHeader"] {{ background: transparent; }}
[data-testid="stMainBlockContainer"], .block-container {{ padding-top: 2.2rem; max-width: 1180px; }}
p, li, label, .stMarkdown {{ font-family: var(--sans); }}
h1, h2, h3, h4 {{ font-family: var(--serif) !important; font-weight: 400 !important; letter-spacing: -.01em; color: var(--white); }}
h4 {{ font-size: 1.7rem !important; }}
h5 {{ font-family: var(--mono) !important; font-size: .78rem !important; text-transform: uppercase; letter-spacing: .1em; color: var(--muted) !important; }}
[data-testid="stCaptionContainer"], .stCaption {{ color: var(--muted) !important; }}
code {{ color: var(--lime) !important; background: rgba(198,244,50,.08) !important; }}
hr {{ border-color: var(--line) !important; }}
a {{ color: var(--lime) !important; }}

/* sidebar */
[data-testid="stSidebar"] {{ background: var(--panel-2); border-right: 1px solid var(--line); }}
.fr-brand {{ display: flex; align-items: center; gap: 10px; font-family: var(--sans); font-weight: 600; font-size: 1.15rem; color: var(--white); margin: 4px 0 2px; }}
.fr-brand-mark {{ width: 22px; height: 22px; border-radius: 6px; background: var(--white); color: var(--black);
  display: grid; place-items: center; font-family: var(--mono); font-size: .8rem; font-weight: 700; }}
.fr-brand-sub {{ font-family: var(--mono); font-size: .7rem; letter-spacing: .08em; text-transform: uppercase; color: var(--muted); margin-bottom: 8px; }}
.fr-dot {{ color: var(--lime); }}

/* labels on inputs */
[data-testid="stWidgetLabel"] p {{ font-family: var(--mono); font-size: .72rem; text-transform: uppercase; letter-spacing: .1em; color: var(--muted); }}

/* hero */
.fr-hero {{ display: grid; grid-template-columns: 170px 1fr 170px; align-items: center; gap: 12px; margin: 6px 0 26px; }}
.fr-hero-center {{ text-align: center; }}
.fr-eyebrow {{ display: inline-flex; align-items: center; gap: 8px; font-family: var(--mono); font-size: .72rem; letter-spacing: .12em;
  text-transform: uppercase; color: var(--white); border: 1px solid var(--line); background: rgba(255,255,255,.03);
  padding: 5px 12px; border-radius: 999px; margin-bottom: 14px; }}
.fr-eyebrow::before {{ content: ''; width: 6px; height: 6px; border-radius: 50%; background: var(--lime); box-shadow: 0 0 10px var(--lime); }}
.fr-title {{ font-family: var(--serif) !important; font-size: clamp(2.8rem, 5.6vw, 4.6rem) !important; line-height: 1.02 !important;
  color: var(--white); margin: 0; font-weight: 400; letter-spacing: -.015em; }}
.fr-title em {{ color: var(--lime); font-style: italic; }}
.fr-sub {{ font-family: var(--mono) !important; font-size: .8rem !important; color: #C9CCD1; margin: 18px auto 0; max-width: 520px; line-height: 1.6 !important; }}
.fr-stat {{ margin: 14px 0; }}
.fr-stat-right {{ text-align: right; }}
.fr-stat-num {{ font-family: var(--serif); font-size: 2.1rem; line-height: 1; color: var(--white); }}
.fr-stat-label {{ font-family: var(--mono); font-size: .62rem; letter-spacing: .12em; text-transform: uppercase; color: var(--muted); margin-top: 6px; }}
@media (max-width: 900px) {{ .fr-hero {{ grid-template-columns: 1fr; }} .fr-stat, .fr-stat-right {{ text-align: center; }} }}

/* tabs as pills (covers both the newer stTab markup and the older baseweb tabs) */
.stTabs [role="tablist"] {{ gap: 8px; border-bottom: 1px solid var(--line); padding-bottom: 12px; }}
.stTabs [role="tab"] {{ padding: 7px 18px !important; border-radius: 999px !important; border: 1px solid var(--line) !important;
  background: transparent; height: auto !important; margin: 0 !important; transition: all .15s ease; }}
.stTabs [role="tab"] p {{ font-family: var(--mono) !important; font-size: .72rem !important; letter-spacing: .12em;
  text-transform: uppercase; color: var(--muted) !important; margin: 0 !important; }}
.stTabs [role="tab"]:hover {{ border-color: #3A3D42 !important; }}
.stTabs [role="tab"]:hover p {{ color: var(--white) !important; }}
.stTabs [role="tab"][aria-selected="true"] {{ background: var(--lime) !important; border-color: var(--lime) !important;
  box-shadow: 0 0 22px -6px rgba(198,244,50,.6); }}
.stTabs [role="tab"][aria-selected="true"] p {{ color: var(--black) !important; font-weight: 600; }}
.stTabs .react-aria-SelectionIndicator, .stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] {{ display: none !important; }}
[data-testid="stTabPanel"], .stTabs [role="tabpanel"] {{ padding-top: 18px; }}

/* buttons */
.stButton > button, .stDownloadButton > button {{ border-radius: 999px; border: 1px solid var(--line); background: var(--panel);
  color: var(--white); font-family: var(--sans); font-weight: 500; transition: all .15s ease; }}
.stButton > button:hover {{ border-color: var(--lime); color: var(--lime); background: rgba(198,244,50,.05); }}
.stButton > button[kind="primary"] {{ background: var(--lime); color: var(--black); border: none; font-weight: 600;
  box-shadow: 0 0 24px -6px rgba(198,244,50,.55); }}
.stButton > button[kind="primary"]:hover {{ color: var(--black); filter: brightness(1.06); }}

/* example-question cards */
.st-key-examples .stButton > button {{ border-radius: 16px; min-height: 92px; height: 100%; text-align: left; justify-content: flex-start;
  align-items: flex-start; padding: 16px 18px; background: linear-gradient(180deg, #151517, #0F0F11); }}
.st-key-examples .stButton > button p, .st-key-examples .stButton > button div {{ font-family: var(--sans); font-size: .92rem; line-height: 1.45;
  text-align: left; white-space: normal !important; overflow: visible !important; text-overflow: clip !important; }}
.fr-section-label {{ font-family: var(--mono); font-size: .7rem; letter-spacing: .12em; text-transform: uppercase; color: var(--muted); margin: 4px 0 10px; }}
.fr-section-label::before {{ content: '\\25CF  '; color: var(--lime); }}

/* chat */
[data-testid="stChatMessage"] {{ background: linear-gradient(180deg, #141416, #0F0F11); border: 1px solid var(--line);
  border-radius: 18px; padding: 14px 18px; margin-bottom: 12px; }}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarAssistant"]) {{ border-color: rgba(198,244,50,.35);
  box-shadow: 0 0 46px -18px rgba(198,244,50,.45); }}
[data-testid="stChatMessageAvatarAssistant"] {{ background: var(--lime) !important; color: var(--black) !important; }}
[data-testid="stChatMessageAvatarUser"] {{ background: var(--white) !important; color: var(--black) !important; }}
[data-testid="stChatMessage"] strong {{ color: var(--lime); font-weight: 600; }}
[data-testid="stChatInput"] {{ border-radius: 999px; border: 1px solid var(--line); background: var(--panel); }}
[data-testid="stChatInput"]:focus-within {{ border-color: var(--lime); box-shadow: 0 0 0 1px var(--lime); }}
[data-testid="stBottom"] > div, [data-testid="stBottomBlockContainer"] {{ background: transparent; }}

/* expanders, metrics, alerts, tables */
[data-testid="stExpander"] details {{ background: var(--panel-2); border: 1px solid var(--line); border-radius: 14px; }}
[data-testid="stExpander"] summary p {{ font-family: var(--mono); font-size: .74rem; letter-spacing: .08em; text-transform: uppercase; }}
[data-testid="stMetric"] {{ background: linear-gradient(180deg, #151517, #0F0F11); border: 1px solid var(--line); border-radius: 16px; padding: 14px 16px; }}
[data-testid="stMetricLabel"] p {{ font-family: var(--mono); font-size: .66rem; letter-spacing: .12em; text-transform: uppercase; color: var(--muted); }}
[data-testid="stMetricValue"], [data-testid="stMetricValue"] div {{ font-family: var(--serif) !important; font-size: 2.6rem !important;
  font-weight: 400 !important; color: var(--white); }}
[data-testid="stMetricDelta"] {{ font-family: var(--mono); font-size: .72rem; }}
[data-testid="stAlert"] {{ border-radius: 14px; }}
[data-testid="stDataFrame"] {{ border: 1px solid var(--line); border-radius: 14px; overflow: hidden; }}
[data-testid="stFileUploaderDropzone"] {{ background: var(--panel-2); border: 1px dashed #34373C; border-radius: 14px; }}
</style>
"""


def inject():
    st.markdown(CSS, unsafe_allow_html=True)


def brand(subtitle: str):
    st.markdown(
        f'<div class="fr-brand"><span class="fr-brand-mark">F</span><span>FinRAG<span class="fr-dot">.</span></span></div>'
        f'<div class="fr-brand-sub">{escape(subtitle)}</div>',
        unsafe_allow_html=True,
    )


def _stat(num: str, label: str, right: bool = False) -> str:
    cls = "fr-stat fr-stat-right" if right else "fr-stat"
    return f'<div class="{cls}"><div class="fr-stat-num">{escape(num)}</div><div class="fr-stat-label">{escape(label)}</div></div>'


def hero(left: list[tuple[str, str]], right: list[tuple[str, str]], compact: bool = False):
    """Big serif headline with an italic lime word, flanked by stat columns."""
    if compact:
        st.markdown(
            '<div style="text-align:center;margin:0 0 18px"><div class="fr-title" style="font-size:2.3rem !important">'
            'Answers <em>faster</em> than your analyst.</div></div>',
            unsafe_allow_html=True,
        )
        return
    st.markdown(
        '<div class="fr-hero">'
        f'<div>{"".join(_stat(n, l) for n, l in left)}</div>'
        '<div class="fr-hero-center">'
        '<div class="fr-eyebrow">Agentic RAG · annual reports</div>'
        '<div class="fr-title">Answers <em>faster</em><br>than your analyst.</div>'
        '<div class="fr-sub">Ask anything across company annual reports. Every answer cites the exact page, '
        "and the agent says so when the reports don't have it.</div>"
        "</div>"
        f'<div>{"".join(_stat(n, l, right=True) for n, l in right)}</div>'
        "</div>",
        unsafe_allow_html=True,
    )


def section_label(text: str):
    st.markdown(f'<div class="fr-section-label">{escape(text)}</div>', unsafe_allow_html=True)
