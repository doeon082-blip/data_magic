"""🥊 배틀 아레나: 같은 데이터에서 호환되는 모든 모델을 붙여본다."""

import matplotlib.pyplot as plt
import streamlit as st

from .config import MODEL_COMPATIBLE_DATASETS
from .evaluation import Experiment
from .game import add_xp
from .taunts import pick
from .pipeline import build_pipeline
from .plots import MINT, PINK, _show

_DEFAULTS: dict[str, dict] = {
    "Linear Regression": {"fit_intercept": True, "positive": False},
    "Lasso": {"alpha": 1.0},
    "Ridge": {"alpha": 1.0},
    "Polynomial": {"degree": 2, "poly_reg_type": "🧸 Ridge (L2 규제)", "alpha": 1.0},
    "Logistic": {"penalty": "l2", "C": 1.0},
    "Random Forest": {"n_estimators": 100, "max_depth": 5},
}


def _default_params(model_name: str) -> dict:
    for key, params in _DEFAULTS.items():
        if key in model_name:
            return dict(params)
    return {}


def render_arena(exp: Experiment) -> None:
    """호환 모델 전원을 기본 설정으로 대결시키고 순위를 매긴다."""
    st.subheader("🥊 배틀 아레나 — 누가 이 데이터를 사로잡을까?")
    contenders = [m for m, ds in MODEL_COMPATIBLE_DATASETS.items() if exp.dataset_name in ds]
    st.caption(f"출전 선수 {len(contenders)}명 · 같은 스케일러/분할 조건 · 각자 기본 파라미터")
    sig = f"{exp.dataset_name}|{exp.scaler_name}|{exp.test_size}"

    if st.button("🔥 대결 시작!", type="primary"):
        rows = []
        bar = st.progress(0.0, text="워밍업 중...")
        for i, name in enumerate(contenders):
            pipe = build_pipeline(name, exp.scaler_name, _default_params(name), exp.task_type)
            pipe.fit(exp.x_train, exp.y_train)
            rows.append(
                (name, float(pipe.score(exp.x_train, exp.y_train)), float(pipe.score(exp.x_test, exp.y_test)))
            )
            bar.progress((i + 1) / len(contenders), text=f"{name} 입장!")
        bar.empty()
        rows.sort(key=lambda r: r[2], reverse=True)
        if st.session_state.get("arena", {}).get("sig") != sig:
            add_xp(15)
            st.toast("🥊 아레나 참가 보너스 +15 XP")
        st.session_state["arena"] = {"sig": sig, "rows": rows}

    result = st.session_state.get("arena")
    if not result or result["sig"] != sig:
        st.info(pick("arena_idle"))
        return

    rows = result["rows"]
    medals = ["🥇", "🥈", "🥉"]
    fig, ax = plt.subplots(figsize=(10, max(3.5, len(rows) * 0.7)))
    labels = [f"{medals[i] if i < 3 else '  '} {r[0].split('(')[0].strip()}" for i, r in enumerate(rows)]
    ys = range(len(rows))
    ax.barh([y + 0.2 for y in ys], [r[1] for r in rows], height=0.38, color=MINT, label="연습")
    ax.barh([y - 0.2 for y in ys], [r[2] for r in rows], height=0.38, color=PINK, label="실전")
    ax.set_yticks(list(ys), labels=labels)
    ax.invert_yaxis()
    ax.set(title=f"🏟️ {exp.score_name} 순위전", xlabel=exp.score_name)
    ax.legend()
    ax.grid(True, axis="x", linestyle=":", alpha=0.5)
    _show(fig)

    champ = rows[0]
    st.success(f"👑 챔피언: **{champ[0]}** — 실전 {champ[2]:.3f}. {pick('arena_win')}")
