"""네온 다크 테마(CSS)와 히어로 배너."""

import random

import matplotlib.pyplot as plt
import streamlit as st

from .taunts import pick

BG = "#120c1f"
PANEL = "#1c1230"
TEXT = "#f4e9ff"

_CSS = """
<style>
.stApp { background: radial-gradient(circle at 15% 0%, #3a0f4f 0%, #120c1f 45%, #0a0714 100%); }
[data-testid="stSidebar"] { background: linear-gradient(180deg, #2a0b3d 0%, #150a26 100%);
  border-right: 1px solid #ff2e9355; }
html, body, .stApp, [data-testid="stMarkdownContainer"], label, p, li, span { color: #ffffff; }
.stApp { font-size: 17px; }
h1, h2, h3, h4 { color: #ffffff !important; letter-spacing: .5px; text-shadow: 0 1px 6px #000a; }
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] * { color: #e6d6ff !important; opacity: 1 !important; font-size: 15px; }
[data-testid="stMetricLabel"], [data-testid="stMetricLabel"] * { color: #ffd6f0 !important; font-size: 15px; font-weight: 600; }
[data-testid="stMetricValue"] { color: #ffffff !important; font-size: 2rem; font-weight: 800; }
[data-testid="stAlert"] { background: #24143a !important; border: 1px solid #ff5fb0aa; border-radius: 14px; }
[data-testid="stAlert"] * { color: #ffffff !important; }
[data-testid="stSidebar"] * { color: #ffffff; }
[data-testid="stExpander"], [data-testid="stForm"] { background: #1c1230; border-radius: 14px; }
.stTabs [data-baseweb="tab"] { color: #f0e2ff; font-size: 16px; }
[data-testid="stMetric"] { background: rgba(255,255,255,.05); border: 1px solid #ff2e9366;
  border-radius: 16px; padding: 14px 16px; backdrop-filter: blur(8px);
  box-shadow: 0 0 18px #ff2e9330; transition: transform .2s, box-shadow .2s; }
[data-testid="stMetric"]:hover { transform: translateY(-3px); box-shadow: 0 0 28px #ff2e9380; }
button[kind="primary"] { background: linear-gradient(90deg,#ff2e93,#9b5de5) !important; border: 0 !important;
  box-shadow: 0 0 16px #ff2e9399; }
.stTabs [data-baseweb="tab"] { font-weight: 700; }
.stTabs [aria-selected="true"] { color: #ff5fb0 !important; text-shadow: 0 0 10px #ff2e93; }
.hero { padding: 26px 30px; border-radius: 22px; margin-bottom: 14px;
  background: linear-gradient(120deg, #ff2e9333, #9b5de533, #00f5d422);
  border: 1px solid #ff2e9388; box-shadow: 0 0 40px #ff2e9340; }
.hero h1 { margin: 0; font-size: 2.2rem; color: #fff !important; text-shadow: 0 0 14px #ff2e93, 0 2px 4px #000; }
.hero p { margin: 6px 0 0; color: #ffe9f7 !important; font-size: 1.05rem; }

/* ---- 가독성: 흰 칸(입력/드롭다운/팝업)을 어두운 배경 + 밝은 글자로 ---- */
[data-baseweb="select"] > div, [data-baseweb="input"] > div, [data-baseweb="textarea"] > div,
.stNumberInput input, .stTextInput input {
  background: #0d0818 !important; color: #ffffff !important; border: 1px solid #ff5fb0 !important; border-radius: 12px; }
[data-baseweb="select"] *, [data-baseweb="input"] input { color: #ffffff !important; }
[data-baseweb="select"] svg { fill: #ff5fb0 !important; }
[data-baseweb="popover"], [data-baseweb="popover"] > div, [data-baseweb="menu"], ul[role="listbox"] {
  background: #150a26 !important; border: 1px solid #ff5fb0; border-radius: 12px; }
[data-baseweb="menu"] li, ul[role="listbox"] li, [role="option"] { background: #150a26 !important; color: #ffffff !important; }
[role="option"]:hover, [role="option"][aria-selected="true"], ul[role="listbox"] li:hover {
  background: #4a1566 !important; color: #ffffff !important; }
[data-testid="stTooltipContent"], [data-baseweb="tooltip"] > div { background: #150a26 !important; color: #fff !important; border: 1px solid #ff5fb0; }
[data-testid="stVerticalBlockBorderWrapper"] { background: #1a0f2e; border-color: #ff5fb066 !important; border-radius: 14px; }
[data-testid="stDataFrame"] { border: 1px solid #ff5fb0aa; border-radius: 12px; overflow: hidden; }
button[kind="secondary"], .stButton button, [data-testid="stFormSubmitButton"] button {
  background: #2a1346 !important; color: #ffffff !important; border: 1px solid #ff5fb0 !important; font-weight: 700; }
button[kind="secondary"]:hover, .stButton button:hover { background: #ff2e93 !important; box-shadow: 0 0 18px #ff2e93; }
[data-testid="stRadio"] label, [data-testid="stCheckbox"] label { color: #ffffff !important; }
[data-testid="stSlider"] [data-testid="stTickBar"], [data-testid="stSlider"] div[data-baseweb="slider"] div { color: #ffe9f7 !important; }
code { background: #2a1346 !important; color: #7af0ff !important; padding: 1px 6px; border-radius: 6px; }

/* ---- 모든 네모 박스: 배경을 어둡게 고정 + 글자 밝게 (테마가 안 먹어도 안전) ---- */
[data-testid="stExpander"] details, [data-testid="stExpander"] summary, [data-testid="stExpanderDetails"],
[data-testid="stForm"], [data-testid="stVerticalBlockBorderWrapper"], [data-testid="stMetric"],
[data-testid="stCodeBlock"], [data-testid="stCodeBlock"] pre, pre, [data-testid="stPopoverBody"],
[data-testid="stFileUploaderDropzone"], [data-testid="stTable"] {
  background: #1a0f2e !important; color: #ffffff !important; border-color: #ff5fb0aa !important; }
[data-testid="stExpander"] details { border: 1px solid #ff5fb0aa; border-radius: 14px; }
[data-testid="stExpander"] summary:hover { background: #2a1346 !important; }
[data-testid="stExpander"] *, [data-testid="stForm"] *, [data-testid="stVerticalBlockBorderWrapper"] *,
[data-testid="stMetric"] *, [data-testid="stCodeBlock"] *, pre *, [data-testid="stTable"] * { color: #ffffff; }
[data-testid="stMetricLabel"] *, [data-testid="stMetricLabel"] { color: #ffd6f0 !important; }
[data-testid="stMetricDelta"] * { color: inherit !important; }
[data-testid="stTable"] th { background: #2a1346 !important; color: #ffd6f0 !important; }
[data-testid="stTable"] td { background: #1a0f2e !important; border-color: #ff5fb033 !important; }
[data-testid="stProgress"] p { color: #ffffff !important; }

/* ---- 알림 박스(info/success/warning/error): 안쪽 컨테이너까지 어둡게 + 네온 테두리 ---- */
[data-testid="stAlert"] [data-testid="stAlertContainer"], .stAlertContainer {
  background: linear-gradient(120deg, #1e0a33 0%, #2b0f45 100%) !important;
  border: 1.5px solid #ff5fb0 !important; border-left: 6px solid #ff2e93 !important; border-radius: 14px !important;
  box-shadow: 0 0 16px #ff2e9355, inset 0 0 18px #ff2e9318; padding: 14px 18px !important; }
[data-testid="stAlertContainer"][role="alert"] { border-color: #ffb454 !important; border-left-color: #ff8a00 !important;
  box-shadow: 0 0 16px #ff8a0066, inset 0 0 18px #ff8a0018; }
[data-testid="stAlertContainer"], [data-testid="stAlertContainer"] *, [data-testid="stAlertContent"] * {
  color: #ffffff !important; font-size: 17px !important; line-height: 1.6; font-weight: 500; }
[data-testid="stAlertContainer"] strong, [data-testid="stAlertContainer"] b { color: #ffd6f0 !important; font-weight: 800; text-shadow: 0 0 8px #ff2e93; }
[data-testid="stAlertContainer"] code { background: #3a1458 !important; color: #7af0ff !important; }
[data-testid="stAlertContainer"] svg { fill: #ff7ac6 !important; filter: drop-shadow(0 0 4px #ff2e93); }
[data-testid="stToast"], [data-testid="stToastContainer"] > div { background: #1e0a33 !important; border: 1px solid #ff5fb0 !important; }
[data-testid="stToast"] * { color: #ffffff !important; }

/* 기본(파티 OFF): 차분하고 읽기 편한 상태 */
.hero { border: 2px solid #ff2e93; background: linear-gradient(120deg,#2a0b3dee,#1a0f2eee); position: relative; overflow: hidden; }
.eq { display: none; }
</style>
"""


_PARTY_CSS = """
<style>
/* ---- 나이트클럽: 움직이는 조명 (글자 뒤 배경에만 적용) ---- */
.stApp { background: radial-gradient(circle at 15% 0%, #4a0f5f 0%, #120c1f 45%, #0a0714 100%) fixed; }
.stApp::before { content: ""; position: fixed; inset: 0; pointer-events: none; z-index: 0; opacity: .35;
  background:
    conic-gradient(from 200deg at 12% -5%, transparent 0 20deg, #ff2e9366 25deg, transparent 32deg),
    conic-gradient(from 160deg at 88% -5%, transparent 0 20deg, #00f5d466 25deg, transparent 32deg),
    conic-gradient(from 180deg at 50% -8%, transparent 0 18deg, #9b5de566 24deg, transparent 31deg);
  animation: lasers 7s ease-in-out infinite alternate; }
@keyframes lasers { from { transform: rotate(-4deg) scale(1.05); } to { transform: rotate(4deg) scale(1.1); } }
[data-testid="stMain"], [data-testid="stSidebar"] { position: relative; z-index: 1; }
.hero { animation: strobe 2.4s ease-in-out infinite alternate; }
@keyframes strobe { from { box-shadow: 0 0 18px #ff2e93, inset 0 0 14px #ff2e9340; border-color: #ff2e93; }
  to { box-shadow: 0 0 34px #00f5d4, inset 0 0 14px #00f5d440; border-color: #00f5d4; } }
.eq { display: flex !important; position: absolute; right: 22px; bottom: 14px; display: flex; gap: 5px; align-items: flex-end; height: 56px; }
.eq i { width: 8px; border-radius: 3px; background: linear-gradient(#ff2e93,#00f5d4); animation: bounce 1s ease-in-out infinite; }
.eq i:nth-child(1){animation-delay:-.9s}.eq i:nth-child(2){animation-delay:-.7s}.eq i:nth-child(3){animation-delay:-.5s}
.eq i:nth-child(4){animation-delay:-.3s}.eq i:nth-child(5){animation-delay:-.1s}.eq i:nth-child(6){animation-delay:-.6s}
@keyframes bounce { 0%,100% { height: 10px; } 50% { height: 54px; } }
</style>
"""


def apply_theme() -> None:
    """CSS 주입 + matplotlib 다크 스타일."""
    st.markdown(_CSS, unsafe_allow_html=True)
    if st.session_state.get("party", False):  # 사이드바 파티 모드 토글(key="party")
        st.markdown(_PARTY_CSS, unsafe_allow_html=True)
    plt.rcParams.update(
        {
            "figure.facecolor": BG,
            "axes.facecolor": PANEL,
            "axes.edgecolor": "#ff2e93",
            "axes.labelcolor": TEXT,
            "text.color": TEXT,
            "xtick.color": TEXT,
            "ytick.color": TEXT,
            "grid.color": "#ffffff40", "font.size": 12, "axes.titlesize": 14,
            "legend.facecolor": PANEL,
            "legend.edgecolor": "#ff2e93",
        }
    )


def render_hero(title: str, subtitle: str) -> None:
    """상단 히어로 배너."""
    st.markdown(
        f'<div class="hero"><h1>🔥 {title}</h1><p>{subtitle}</p>'
        '<div class="eq"><i></i><i></i><i></i><i></i><i></i><i></i></div></div>',
        unsafe_allow_html=True,
    )


_BURST_CSS = """
<style>
.burst-flash {{ position: fixed; inset: 0; pointer-events: none; z-index: 9999;
  background: radial-gradient(circle, #ffffff88 0%, {c1}55 35%, transparent 70%);
  animation: flash 1.1s ease-out forwards; }}
@keyframes flash {{ 0% {{ opacity: 1; }} 100% {{ opacity: 0; }} }}
.burst-emoji {{ position: fixed; top: -60px; pointer-events: none; z-index: 9999;
  animation: fall 3s linear forwards; text-shadow: 0 0 12px #000; }}
@keyframes fall {{ to {{ transform: translateY(115vh) rotate(360deg); opacity: .9; }} }}
</style>
"""


def render_party_controls() -> None:
    """사이드바: 파티 모드 토글 + 클릭하면 터지는 폭죽 버튼."""
    st.toggle("🪩 파티 모드 (조명/이퀄라이저)", key="party", help="켜면 배경 레이저와 배너 조명이 움직여요. 끄면 차분한 읽기 모드!")
    if st.button("🎆 클럽 폭죽 터뜨리기", width="stretch"):
        _fire_burst()


def _fire_burst() -> None:
    """클릭 순간 화면 플래시 + 이모지 비 + 랜덤 스트림릿 효과."""
    palette = random.choice(["#ff2e93", "#00f5d4", "#9b5de5", "#ffd166"])
    emojis = random.sample(["🪩", "💃", "🕺", "🍸", "🥂", "✨", "💖", "🔥", "🎶", "🎧"], 6)
    drops = "".join(
        f'<div class="burst-emoji" style="left:{random.randint(2, 96)}%;font-size:{random.randint(26, 52)}px;'
        f'animation-delay:{random.random() * 1.2:.2f}s;animation-duration:{random.uniform(2.2, 3.6):.2f}s">'
        f"{random.choice(emojis)}</div>"
        for _ in range(28)
    )
    st.markdown(_BURST_CSS.format(c1=palette) + f'<div class="burst-flash"></div>{drops}', unsafe_allow_html=True)
    random.choice([st.balloons, st.snow])()
    st.toast(pick("party"))
