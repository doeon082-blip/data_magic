"""matplotlib 기반 시각화."""

import platform

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import confusion_matrix

from .evaluation import Experiment

PINK = "#FF6B8B"
MINT = "#4ECDC4"
RED = "#FF2E63"


def configure_matplotlib_korean() -> None:
    """OS에 맞는 한글 폰트를 지정하고 마이너스 기호 깨짐을 방지한다."""
    system_name: str = platform.system()
    if system_name == "Windows":
        plt.rcParams["font.family"] = "Malgun Gothic"
    elif system_name == "Darwin":
        plt.rcParams["font.family"] = "AppleGothic"
    else:
        plt.rcParams["font.family"] = "NanumGothic"
    plt.rcParams["axes.unicode_minus"] = False


def _show(fig: plt.Figure) -> None:
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def plot_regression_results(exp: Experiment) -> None:
    """실제 vs 예측 산점도와 잔차 분포도."""
    y_test, y_pred = exp.y_test, exp.evaluation.y_test_pred
    left, right = st.columns(2)

    with left:
        fig, ax = plt.subplots(figsize=(6, 4.5))
        ax.scatter(y_test, y_pred, alpha=0.65, color=PINK, edgecolors="white", linewidth=0.5)
        lo, hi = float(min(y_test.min(), y_pred.min())), float(max(y_test.max(), y_pred.max()))
        ax.plot([lo, hi], [lo, hi], "r--", linewidth=1.8, label="완벽 예측선 (y=x)")
        ax.set(title="🎯 실제 정답 vs 모델 예측값", xlabel="실제 정답", ylabel="모델 예측값")
        ax.legend()
        ax.grid(True, linestyle=":", alpha=0.5)
        _show(fig)

    with right:
        fig, ax = plt.subplots(figsize=(6, 4.5))
        ax.scatter(y_pred, y_test - y_pred, alpha=0.65, color=MINT, edgecolors="white", linewidth=0.5)
        ax.axhline(0, color=RED, linestyle="--", linewidth=1.8, label="오차 0 기준선")
        ax.set(
            title="🫧 잔차 분포도 (0 기준선 위아래로 고르면 이상적)",
            xlabel="모델 예측값",
            ylabel="잔차 (정답 - 예측)",
        )
        ax.legend()
        ax.grid(True, linestyle=":", alpha=0.5)
        _show(fig)


def plot_classification_results(exp: Experiment) -> None:
    """혼동 행렬과 예측 확률 분포."""
    y_test = exp.y_test
    y_pred = exp.evaluation.y_test_pred
    proba = exp.evaluation.y_test_proba
    class_names = exp.bundle.class_names
    left, right = st.columns(2)

    with left:
        cm = confusion_matrix(y_test, y_pred)
        fig, ax = plt.subplots(figsize=(6, 4.5))
        im = ax.imshow(cm, interpolation="nearest", cmap="Purples")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        ticks = np.arange(len(class_names))
        ax.set_xticks(ticks, labels=class_names, rotation=15, ha="right")
        ax.set_yticks(ticks, labels=class_names)
        thresh = cm.max() / 2.0
        for r in range(cm.shape[0]):
            for c in range(cm.shape[1]):
                ax.text(
                    c, r, f"{cm[r, c]}", ha="center", va="center",
                    color="white" if cm[r, c] > thresh else "black",
                    fontsize=12, fontweight="bold",
                )
        ax.set(title="🧩 혼동 행렬", xlabel="모델의 예측", ylabel="실제 정답")
        _show(fig)

    with right:
        fig, ax = plt.subplots(figsize=(6, 4.5))
        if len(class_names) == 2:
            ax.hist(proba[y_test == 0, 1], bins=20, alpha=0.65, color=MINT, label=class_names[0])
            ax.hist(proba[y_test == 1, 1], bins=20, alpha=0.65, color=PINK, label=class_names[1])
            ax.axvline(0.5, color=RED, linestyle="--", linewidth=1.8, label="분류 기준선 (0.5)")
            ax.set(title="💓 악성 예측 확률 분포", xlabel="악성(1) 예측 확률", ylabel="샘플 수")
            ax.legend()
        else:
            max_probs = proba.max(axis=1)
            groups = [max_probs[y_test == i] for i in range(len(class_names))]
            ax.boxplot(groups, tick_labels=class_names, patch_artist=True)
            ax.set(title="🌸 클래스별 모델 예측 확신도", ylabel="최종 선택 클래스 확률")
        ax.grid(True, linestyle=":", alpha=0.5)
        _show(fig)


def render_coefficient_chart(exp: Experiment) -> None:
    """선형 모델은 가중치, 랜덤포레스트는 피처 중요도를 막대그래프로 그린다."""
    pipeline = exp.pipeline
    model = pipeline.named_steps["model"]
    is_forest = hasattr(model, "feature_importances_")
    st.subheader("🌟 피처 중요도 (Feature Importance)" if is_forest else "🏋️ 피처별 학습 가중치 (Coefficients)")

    raw_names = list(exp.bundle.x.columns)
    names: list[str] = (
        list(pipeline.named_steps["poly"].get_feature_names_out(raw_names))
        if "poly" in pipeline.named_steps
        else raw_names
    )

    if is_forest:
        values = np.asarray(model.feature_importances_)
    else:
        coef = np.atleast_2d(model.coef_)
        if exp.task_type == "classification" and coef.shape[0] > 1:
            selected = st.selectbox("가중치를 확인할 타겟 클래스", options=exp.bundle.class_names)
            values = coef[exp.bundle.class_names.index(selected)]
        else:
            values = coef[0]

        zero_count = int(np.sum(np.isclose(values, 0.0, atol=1e-6)))
        c1, c2 = st.columns(2)
        c1.metric("🧩 입력 피처 수 (변환 후)", f"{len(values)}개")
        c2.metric("✂️ 가중치 0으로 소거된 피처 (L1)", f"{zero_count}개 ({zero_count / len(values) * 100:.1f}%)")

    df = pd.DataFrame({"Feature": names, "Weight": values})
    top = df.reindex(df["Weight"].abs().sort_values(ascending=False).index).head(20).sort_values("Weight")

    fig, ax = plt.subplots(figsize=(10, max(4.0, len(top) * 0.32)))
    ax.barh(top["Feature"], top["Weight"], color=[PINK if w >= 0 else MINT for w in top["Weight"]])
    ax.axvline(0, color="gray", linestyle="--", linewidth=1.0)
    ax.set_title("상위 피처 막대그래프" + ("" if is_forest else " (분홍: 양의 영향 / 민트: 음의 영향)"))
    ax.set_xlabel("중요도" if is_forest else "가중치 크기")
    ax.grid(True, axis="x", linestyle=":", alpha=0.5)
    _show(fig)


def plot_sweep(
    xs: list[float],
    train: list[float],
    test: list[float],
    nonzero: list[int] | None,
    param_label: str,
    score_name: str,
    current: float,
    log_x: bool,
) -> None:
    """파라미터 스윕 결과: 점수 곡선(+ 살아남은 피처 수)."""
    n_cols = 2 if nonzero is not None else 1
    fig, axes = plt.subplots(1, n_cols, figsize=(6 * n_cols, 4.5), squeeze=False)
    ax = axes[0][0]
    ax.plot(xs, train, "o-", color=PINK, label="연습 (Train)")
    ax.plot(xs, test, "o-", color=MINT, label="실전 (Test)")
    best = int(np.argmax(test))
    ax.plot(xs[best], test[best], "*", color="gold", markersize=20, markeredgecolor="black", label="👑 실전 최고점")
    ax.axvline(current, color=RED, linestyle="--", linewidth=1.5, label="현재 설정")
    if log_x:
        ax.set_xscale("log")
    ax.set(title=f"🎛️ {param_label}에 따른 {score_name}", xlabel=param_label, ylabel=score_name)
    ax.legend()
    ax.grid(True, linestyle=":", alpha=0.5)

    if nonzero is not None:
        ax2 = axes[0][1]
        ax2.plot(xs, nonzero, "s-", color="#9B5DE5")
        ax2.axvline(current, color=RED, linestyle="--", linewidth=1.5)
        if log_x:
            ax2.set_xscale("log")
        ax2.set(title="✂️ 살아남은 피처 수", xlabel=param_label, ylabel="가중치 ≠ 0 인 피처 수")
        ax2.grid(True, linestyle=":", alpha=0.5)
    _show(fig)
