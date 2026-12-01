"""🧸 뽀짝 머신러닝 실험실 — 실행: streamlit run src/data_magic.py"""

import streamlit as st
from sklearn.model_selection import train_test_split

from magic_lab.arena import render_arena
from magic_lab.taunts import pick
from magic_lab.theme import apply_theme, render_hero, render_party_controls
from magic_lab.coach import render_ai_coach_comment, render_tip_of_the_day
from magic_lab.datasets import load_selected_dataset
from magic_lab.evaluation import (
    Experiment,
    count_zero_features,
    evaluate,
    render_metrics,
)
from magic_lab.explore import render_fortune_teller, render_sweep
from magic_lab.game import (
    init_state,
    record_experiment,
    render_leaderboard,
    render_status,
    sync_badges,
)
from magic_lab.pipeline import build_pipeline
from magic_lab.plots import (
    configure_matplotlib_korean,
    plot_classification_results,
    plot_regression_results,
    render_coefficient_chart,
)
from magic_lab.quiz import render_quiz
from magic_lab.sidebar import render_sidebar


def run_experiment() -> Experiment:
    """사이드바 설정대로 데이터 분할 → 학습 → 평가를 수행한다."""
    model_name, dataset_name, scaler_name, test_size, params = render_sidebar()
    bundle = load_selected_dataset(dataset_name)

    is_cls = bundle.task_type == "classification"
    x_train, x_test, y_train, y_test = train_test_split(
        bundle.x,
        bundle.y,
        test_size=test_size,
        stratify=bundle.y if is_cls else None,
        random_state=42,
    )
    pipeline = build_pipeline(model_name, scaler_name, params, bundle.task_type)
    pipeline.fit(x_train, y_train)

    evaluation = evaluate(
        pipeline, x_train, x_test, y_train, y_test, bundle.task_type, len(bundle.class_names)
    )
    return Experiment(
        model_name, dataset_name, scaler_name, test_size, params,
        bundle, x_train, x_test, y_train, y_test, pipeline, evaluation,
    )


def main() -> None:
    st.set_page_config(page_title="🧸 뽀짝 머신러닝 실험실", page_icon="🧪", layout="wide")
    configure_matplotlib_korean()
    apply_theme()
    init_state()

    exp = run_experiment()
    with st.sidebar:
        st.divider()
        render_party_controls()
    status_slot = st.sidebar.container()  # 레벨/뱃지는 결과 계산 후 채움

    render_hero("뽀짝 ML 실험실 · 나이트 에디션", f"{st.session_state.setdefault('hero_text', pick('hero'))}  ·  오늘의 파트너: {exp.model_name}")
    st.caption(f"선택된 데이터셋: **{exp.dataset_name}**")
    render_tip_of_the_day()
    st.info(exp.bundle.description)

    zeros = count_zero_features(exp.pipeline)

    tab_result, tab_weights, tab_explore, tab_arena, tab_fortune, tab_board, tab_quiz = st.tabs(
        ["📊 결과", "🏋️ 가중치/중요도", "🗺️ 파라미터 탐험", "🥊 배틀 아레나", "🔮 점쟁이", "🏁 리더보드", "🧠 퀴즈"]
    )

    with tab_result:
        overfit = render_ai_coach_comment(exp, zeros)
        render_metrics(exp)
        st.divider()
        if exp.task_type == "regression":
            plot_regression_results(exp)
        else:
            plot_classification_results(exp)
        with st.expander("👀 원본 데이터셋 미리보기 (상위 10행)"):
            preview = exp.bundle.x.head(10).copy()
            preview["TARGET"] = exp.bundle.y[:10]
            st.dataframe(preview, width="stretch")

    # 새 설정일 때만 기록 + 축하/놀리기 이펙트
    if record_experiment(exp, zeros, overfit):
        st.toast(pick("experiment"))
        if exp.evaluation.test_score >= (0.95 if exp.task_type == "classification" else 0.75):
            st.balloons()
        elif overfit:
            st.snow()

    with tab_weights:
        render_coefficient_chart(exp)
    with tab_explore:
        render_sweep(exp)
    with tab_arena:
        render_arena(exp)
    with tab_fortune:
        render_fortune_teller(exp)
    with tab_quiz:
        render_quiz()
    with tab_board:
        render_leaderboard()

    for badge in sync_badges():
        st.toast(f"🏅 새 뱃지 획득: {badge.label} (+30 XP)")
    render_status(status_slot)


if __name__ == "__main__":
    main()
