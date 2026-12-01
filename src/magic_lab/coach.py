"""AI 코치 코멘트와 오늘의 한마디."""

import random

import streamlit as st

from .evaluation import Experiment

TIPS: list[str] = [
    "스케일러는 반드시 X_train에만 fit! 그래서 Pipeline에 넣는 거예요.",
    "R²가 음수라면? 평균값으로만 찍는 것보다 못하다는 뜻이에요 😱",
    "Lasso는 쓸모없는 피처를 0으로 만들어 '자동 변수 선택'을 해줘요.",
    "Ridge는 가중치를 줄이지만 0으로 만들지는 않아요.",
    "연습 점수 ↑ 실전 점수 ↓ = 과적합의 전형적인 신호!",
    "랜덤포레스트는 수백 그루 나무의 다수결로 결정해요 🌳",
    "정밀도는 '찍은 것 중 맞은 비율', 재현율은 '진짜 중 찾아낸 비율'이에요.",
    "다항 차수를 올리면 피처 수가 폭발적으로 늘어나요. 규제와 함께 쓰세요!",
]


def render_tip_of_the_day() -> None:
    """세션당 한 번 고정되는 랜덤 팁을 표시한다."""
    if "tip" not in st.session_state:
        st.session_state["tip"] = random.choice(TIPS)
    st.caption(f"💡 오늘의 ML 한마디: {st.session_state['tip']}")


def render_ai_coach_comment(exp: Experiment, zero_count: int) -> bool:
    """학습 결과를 진단해 코칭 메시지를 표시하고, 과적합 여부를 반환한다."""
    ev = exp.evaluation
    model_name = exp.model_name
    is_regularized = any(k in model_name for k in ("Lasso", "Ridge", "Logistic"))
    is_forest = "Random Forest" in model_name

    if "적용 안 함" in exp.scaler_name and is_regularized:
        st.warning(
            "🥊 **스케일링 체크:** 체급을 안 맞추고 규제를 적용했어요! "
            "단위가 큰 피처에 페널티가 편중되니 `StandardScaler`와 비교해 보세요."
        )

    gap = ev.train_score - ev.test_score
    overfit = gap > 0.15 or ev.test_score < 0
    if overfit:
        hint = (
            "`max_depth`를 줄여보세요!"
            if is_forest
            else "규제 강도를 높이거나 다항식 차수를 줄여보세요!"
        )
        st.error(
            f"😵 **너무 빠져들었어요, 과적합! 진정하세요 🥵** 연습(`{ev.train_score:.3f}`) 대비 실전(`{ev.test_score:.3f}`)이 "
            f"크게 떨어졌어요. {hint}"
        )
    elif ev.train_score < 0.30 and ev.test_score < 0.30:
        st.info(
            "😴 **과소적합 상태!** 모델이 패턴을 충분히 학습하지 못했어요. "
            "규제를 약하게 하거나 더 복잡한 모델을 써보세요."
        )
    else:
        st.success(
            f"🥳 **아주 좋아요, 딱 기분 좋은 밸런스예요 😘** 연습(`{ev.train_score:.3f}`)과 실전(`{ev.test_score:.3f}`) 격차가 작아요."
        )

    if zero_count > 0:
        st.toast(f"✂️ L1 변수 선택 작동! 피처 {zero_count}개가 0으로 소거됐어요.")
    return overfit
