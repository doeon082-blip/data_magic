"""게임 요소: 실험 기록, XP/레벨, 뱃지, 리더보드."""

from dataclasses import dataclass
from typing import Any, Callable

import pandas as pd
import streamlit as st

from .config import MODEL_COMPATIBLE_DATASETS, SCALER_OPTIONS
from .evaluation import Experiment

XP_PER_EXPERIMENT = 10
XP_PER_BADGE = 30
XP_PER_LEVEL = 100

History = list[dict[str, Any]]


@dataclass(frozen=True)
class Badge:
    key: str
    label: str
    desc: str
    check: Callable[[History], bool]


BADGES: list[Badge] = [
    Badge("first", "🐣 첫 걸음", "첫 실험을 완료했어요", lambda h: len(h) >= 1),
    Badge("explorer", "🧭 탐험가", "서로 다른 실험 5개 달성", lambda h: len(h) >= 5),
    Badge("scientist", "🔬 연구광", "서로 다른 실험 15개 달성", lambda h: len(h) >= 15),
    Badge("wizard", "🧙 L1 마법사", "가중치를 0으로 만든 피처가 생겼어요", lambda h: any(e["zeros"] > 0 for e in h)),
    Badge("hunter", "🚨 과적합 사냥꾼", "과적합 상태를 직접 만들어 봤어요", lambda h: any(e["overfit"] for e in h)),
    Badge("scaler", "📐 스케일링 장인", "스케일러 3종을 모두 써봤어요", lambda h: len({e["scaler"] for e in h}) >= len(SCALER_OPTIONS)),
    Badge("collector", "🌈 모델 컬렉터", "모든 알고리즘을 써봤어요", lambda h: len({e["model"] for e in h}) >= len(MODEL_COMPATIBLE_DATASETS)),
    Badge("honor", "🏆 우등생", "실전 점수 우수 구간 도달 (분류 95%↑ / 회귀 R² 0.75↑)", lambda h: any(e["excellent"] for e in h)),
    Badge("quiz", "🧠 퀴즈 박사", "퀴즈 3문제 정답", lambda h: len(st.session_state.get("quiz_solved", set())) >= 3),
]


def init_state() -> None:
    """세션 상태 초기화."""
    st.session_state.setdefault("history", [])
    st.session_state.setdefault("history_keys", set())
    st.session_state.setdefault("xp", 0)
    st.session_state.setdefault("badges", set())


def add_xp(amount: int) -> None:
    st.session_state["xp"] += amount


def record_experiment(exp: Experiment, zeros: int, overfit: bool) -> bool:
    """처음 보는 설정이면 기록에 추가하고 True를 반환한다."""
    key = exp.signature()
    if key in st.session_state["history_keys"]:
        return False

    ev = exp.evaluation
    threshold = 0.95 if exp.task_type == "classification" else 0.75
    st.session_state["history_keys"].add(key)
    st.session_state["history"].append(
        {
            "model": exp.model_name,
            "dataset": exp.dataset_name,
            "scaler": exp.scaler_name,
            "params": ", ".join(f"{k}={v}" for k, v in sorted(exp.params.items())) or "-",
            "task": exp.score_name,
            "train": ev.train_score,
            "test": ev.test_score,
            "zeros": zeros,
            "overfit": overfit,
            "excellent": ev.test_score >= threshold,
        }
    )
    add_xp(XP_PER_EXPERIMENT)
    return True


def sync_badges() -> list[Badge]:
    """새로 달성한 뱃지를 반영하고 목록을 반환한다."""
    earned: set[str] = st.session_state["badges"]
    new = [b for b in BADGES if b.key not in earned and b.check(st.session_state["history"])]
    for badge in new:
        earned.add(badge.key)
        add_xp(XP_PER_BADGE)
    return new


def render_status(container: Any) -> None:
    """사이드바 하단에 레벨/XP/뱃지를 표시한다."""
    xp: int = st.session_state["xp"]
    level, into = divmod(xp, XP_PER_LEVEL)
    with container:
        st.divider()
        st.subheader(f"🎮 Lv.{level + 1} 연구원")
        st.progress(into / XP_PER_LEVEL, text=f"XP {xp}  (다음 레벨까지 {XP_PER_LEVEL - into})")
        earned = [b for b in BADGES if b.key in st.session_state["badges"]]
        st.caption(f"🏅 뱃지 {len(earned)}/{len(BADGES)}")
        if earned:
            st.write(" ".join(b.label.split()[0] for b in earned))
        st.divider()
        render_scorecard(compact=True)


def _grade(pct: float) -> str:
    return "S 🔥" if pct >= 90 else "A 😎" if pct >= 75 else "B 🙂" if pct >= 60 else "C 🌱"


def render_scorecard(compact: bool = False) -> None:
    """내 정확도 성적표: 퀴즈 정답률 + 내가 만든 모델의 성능."""
    attempts: int = st.session_state.get("quiz_attempts", 0)
    correct: int = st.session_state.get("quiz_correct", 0)
    history: History = st.session_state["history"]
    quiz_pct = correct / attempts * 100 if attempts else None
    best = max(history, key=lambda e: e["test"]) if history else None

    if compact:
        st.markdown("**📝 내 정확도**")
        st.write(f"🧠 퀴즈 정답률: **{quiz_pct:.0f}%** ({correct}/{attempts})" if attempts else "🧠 퀴즈 정답률: 아직 도전 전")
        st.write(f"🏆 내 최고 모델 실전: **{best['test']:.3f}**" if best else "🏆 내 최고 모델: 기록 없음")
        return

    st.subheader("📝 나의 정확도 성적표")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("🧠 퀴즈 정답률", f"{quiz_pct:.0f}%" if attempts else "-", help=f"{correct}/{attempts}문제 정답")
    c2.metric("🏆 최고 모델 실전 점수", f"{best['test']:.3f}" if best else "-")
    c3.metric("📈 평균 실전 점수", f"{sum(e['test'] for e in history) / len(history):.3f}" if history else "-")
    c4.metric("🎓 퀴즈 등급", _grade(quiz_pct) if quiz_pct is not None else "-")
    if attempts:
        st.progress(correct / attempts, text=f"정답률 {quiz_pct:.0f}% — 오답이 많을수록 복습할 보석이 많다는 뜻이에요 💎")


def render_badge_board() -> None:
    """뱃지 도감."""
    st.markdown("#### 🏅 뱃지 도감")
    cols = st.columns(3)
    for i, badge in enumerate(BADGES):
        got = badge.key in st.session_state["badges"]
        with cols[i % 3]:
            with st.container(border=True):
                st.markdown(f"**{badge.label if got else '🔒 ???'}**")
                st.caption(badge.desc)


def render_leaderboard() -> None:
    """내 실험 리더보드 + 뱃지 도감."""
    history: History = st.session_state["history"]
    render_scorecard()
    st.divider()
    st.subheader("🏁 나의 실험 리더보드")
    if not history:
        st.info("아직 기록이 없어요. 왼쪽에서 설정을 바꾸며 실험해 보세요!")
    else:
        df = pd.DataFrame(history)
        df.insert(0, "#", range(1, len(df) + 1))
        df["gap"] = df["train"] - df["test"]
        df = df.sort_values("test", ascending=False)
        st.dataframe(
            df[["#", "model", "dataset", "scaler", "params", "task", "train", "test", "gap"]],
            hide_index=True,
            width="stretch",
            column_config={
                "model": "모델",
                "dataset": "데이터셋",
                "scaler": "스케일러",
                "params": "파라미터",
                "task": "지표",
                "train": st.column_config.NumberColumn("연습", format="%.3f"),
                "test": st.column_config.ProgressColumn("실전", format="%.3f", min_value=0.0, max_value=1.0),
                "gap": st.column_config.NumberColumn("격차", format="%+.3f", help="연습 - 실전. 클수록 과적합!"),
            },
        )
        best = df.iloc[0]
        st.success(f"👑 현재 1위: **{best['model']}** · {best['dataset']} → 실전 {best['test']:.3f}")
        if st.button("🗑️ 기록 초기화"):
            for key in ("history", "history_keys", "xp", "badges", "quiz_solved", "quiz_attempts", "quiz_correct", "quiz_round", "quiz_feedback"):
                st.session_state.pop(key, None)
            st.rerun()
    st.divider()
    render_badge_board()
