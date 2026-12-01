"""탐험 도구: 파라미터 스윕, 점쟁이(예측 체험)."""

import random
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

from .config import ALPHA_GRID, C_GRID, DEPTH_GRID
from .evaluation import Experiment
from .pipeline import build_pipeline
from .plots import plot_sweep


def _sweep_spec(exp: Experiment) -> tuple[str, list[float], str, bool] | None:
    """(파라미터 키, 후보값, 라벨, 로그축 여부). 스윕 불가면 None."""
    name, params = exp.model_name, exp.params
    if "Random Forest" in name:
        return "max_depth", DEPTH_GRID, "최대 깊이 (max_depth)", False
    if "Lasso" in name or "Ridge" in name or ("Polynomial" in name and "alpha" in params):
        return "alpha", ALPHA_GRID, "규제 강도 (alpha)", True
    if "Logistic" in name and params.get("penalty") != "none":
        return "C", C_GRID, "규제 역수 (C)", True
    return None


def render_sweep(exp: Experiment) -> None:
    """파라미터를 쭉 훑으며 과적합 ↔ 과소적합 곡선을 보여준다."""
    st.subheader("🎛️ 파라미터 탐험 지도")
    spec = _sweep_spec(exp)
    if spec is None:
        st.info("이 모델/설정에는 훑어볼 규제 파라미터가 없어요. 규제 모델이나 랜덤포레스트를 골라보세요!")
        return

    key, grid, label, log_x = spec
    st.caption(f"`{label}` 값을 바꿔가며 연습/실전 점수가 어떻게 변하는지 한눈에 봅니다.")
    sig = exp.signature()

    if st.button("🗺️ 지도 그리기", type="primary"):
        xs, train, test, nonzero = [], [], [], []
        bar = st.progress(0.0, text="탐험 중...")
        for i, value in enumerate(grid):
            pipe = build_pipeline(
                exp.model_name, exp.scaler_name, {**exp.params, key: value}, exp.task_type
            )
            pipe.fit(exp.x_train, exp.y_train)
            xs.append(value)
            train.append(float(pipe.score(exp.x_train, exp.y_train)))
            test.append(float(pipe.score(exp.x_test, exp.y_test)))
            model = pipe.named_steps["model"]
            if hasattr(model, "coef_"):
                coef = np.atleast_2d(model.coef_)
                nonzero.append(int((~np.all(np.isclose(coef, 0.0, atol=1e-6), axis=0)).sum()))
            bar.progress((i + 1) / len(grid), text=f"{label} = {value}")
        bar.empty()
        st.session_state["sweep"] = {
            "sig": sig, "xs": xs, "train": train, "test": test,
            "nonzero": nonzero if len(nonzero) == len(xs) else None,
        }

    result = st.session_state.get("sweep")
    if result and result["sig"] == sig:
        current = float(exp.params.get(key, grid[0]))
        plot_sweep(result["xs"], result["train"], result["test"], result["nonzero"],
                   label, exp.score_name, current, log_x)
        best = int(np.argmax(result["test"]))
        st.success(f"👑 실전 최고점은 `{label} = {result['xs'][best]}` 일 때 **{result['test'][best]:.3f}** 예요!")
    elif result:
        st.caption("⚠️ 설정이 바뀌었어요. '지도 그리기'를 다시 눌러주세요.")


def render_fortune_teller(exp: Experiment) -> None:
    """테스트 샘플 하나를 뽑아 예측해보고, 피처를 흔들어보는 What-if 체험."""
    st.subheader("🔮 미래 점쟁이")
    n = len(exp.x_test)
    if "fortune_pos" not in st.session_state or st.button("🎲 랜덤 샘플 뽑기"):
        st.session_state["fortune_pos"] = random.randrange(n)
    pos = st.session_state["fortune_pos"] % n

    sample = exp.x_test.iloc[[pos]]
    actual = exp.y_test[pos]
    names = exp.bundle.class_names

    with st.expander("🧾 이 샘플의 피처 보기"):
        st.dataframe(sample.T.rename(columns={sample.index[0]: "값"}), width="stretch")

    feature = st.selectbox("🔧 흔들어볼 피처", list(sample.columns))
    std = float(exp.x_train[feature].std()) or 1.0
    shift = st.slider("표준편차 몇 배만큼 이동?", -3.0, 3.0, 0.0, step=0.5)
    tweaked = sample.copy()
    tweaked[feature] = float(sample[feature].iloc[0]) + shift * std

    if exp.task_type == "regression":
        base_pred = float(exp.pipeline.predict(sample)[0])
        new_pred = float(exp.pipeline.predict(tweaked)[0])
        c1, c2, c3 = st.columns(3)
        c1.metric("🎯 실제 정답", f"{actual:.3f}")
        c2.metric("🔮 원래 예측", f"{base_pred:.3f}", delta=f"오차 {base_pred - actual:+.3f}", delta_color="off")
        c3.metric("🌀 흔든 뒤 예측", f"{new_pred:.3f}", delta=f"{new_pred - base_pred:+.3f}")
    else:
        proba = exp.pipeline.predict_proba(sample)[0]
        new_proba = exp.pipeline.predict_proba(tweaked)[0]
        pred_name, new_name = names[int(np.argmax(proba))], names[int(np.argmax(new_proba))]
        c1, c2, c3 = st.columns(3)
        c1.metric("🎯 실제 정답", names[int(actual)])
        c2.metric("🔮 원래 예측", pred_name, delta="정답!" if pred_name == names[int(actual)] else "오답", delta_color="normal" if pred_name == names[int(actual)] else "inverse")
        c3.metric("🌀 흔든 뒤 예측", new_name, delta="바뀜!" if new_name != pred_name else "그대로", delta_color="off")
        st.bar_chart(pd.DataFrame({"원래": proba, "흔든 뒤": new_proba}, index=names))
