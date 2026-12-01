"""학습 결과(Experiment)와 평가 지표 계산/표시."""

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)
from sklearn.pipeline import Pipeline

from .datasets import DatasetBundle


@dataclass
class Evaluation:
    """한 번의 학습 결과 요약."""

    train_score: float  # 회귀: R², 분류: 정확도
    test_score: float
    y_test_pred: np.ndarray
    y_test_proba: np.ndarray | None = None
    extra: dict[str, float] = field(default_factory=dict)


@dataclass
class Experiment:
    """사이드바 설정 + 학습된 파이프라인 + 평가 결과 묶음."""

    model_name: str
    dataset_name: str
    scaler_name: str
    test_size: float
    params: dict[str, Any]
    bundle: DatasetBundle
    x_train: pd.DataFrame
    x_test: pd.DataFrame
    y_train: np.ndarray
    y_test: np.ndarray
    pipeline: Pipeline
    evaluation: Evaluation

    @property
    def task_type(self) -> str:
        return self.bundle.task_type

    @property
    def score_name(self) -> str:
        return "R²" if self.task_type == "regression" else "정확도"

    def signature(self) -> str:
        """동일 설정 판별용 문자열 키."""
        items = sorted(self.params.items())
        return f"{self.model_name}|{self.dataset_name}|{self.scaler_name}|{self.test_size}|{items}"


def evaluate(
    pipeline: Pipeline,
    x_train: pd.DataFrame,
    x_test: pd.DataFrame,
    y_train: np.ndarray,
    y_test: np.ndarray,
    task_type: str,
    n_classes: int,
) -> Evaluation:
    """학습된 파이프라인을 평가해 Evaluation을 만든다."""
    train_pred = pipeline.predict(x_train)
    test_pred = pipeline.predict(x_test)

    if task_type == "regression":
        return Evaluation(
            train_score=float(r2_score(y_train, train_pred)),
            test_score=float(r2_score(y_test, test_pred)),
            y_test_pred=test_pred,
            extra={
                "rmse": float(np.sqrt(mean_squared_error(y_test, test_pred))),
                "mae": float(mean_absolute_error(y_test, test_pred)),
            },
        )

    avg = "binary" if n_classes == 2 else "weighted"
    return Evaluation(
        train_score=float(accuracy_score(y_train, train_pred)),
        test_score=float(accuracy_score(y_test, test_pred)),
        y_test_pred=test_pred,
        y_test_proba=pipeline.predict_proba(x_test),
        extra={
            "precision": float(precision_score(y_test, test_pred, average=avg, zero_division=0)),
            "recall": float(recall_score(y_test, test_pred, average=avg, zero_division=0)),
            "f1": float(f1_score(y_test, test_pred, average=avg, zero_division=0)),
        },
    )


def count_zero_features(pipeline: Pipeline) -> int:
    """모든 클래스에서 가중치가 0으로 소거된 피처 수 (선형 모델 전용)."""
    model = pipeline.named_steps["model"]
    if not hasattr(model, "coef_"):
        return 0
    coef = np.atleast_2d(model.coef_)
    return int(np.all(np.isclose(coef, 0.0, atol=1e-6), axis=0).sum())


def render_metrics(exp: Experiment) -> None:
    """평가 지표 카드를 그린다."""
    ev = exp.evaluation
    if exp.task_type == "regression":
        st.subheader("📊 모델 평가 지표 (Regression Metrics)")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("📖 연습 R² (Train)", f"{ev.train_score:.4f}")
        c2.metric(
            "📝 실전 R² (Test)",
            f"{ev.test_score:.4f}",
            delta=f"{ev.test_score - ev.train_score:+.4f} (vs Train)",
        )
        c3.metric("🎯 Test RMSE", f"{ev.extra['rmse']:.4f}")
        c4.metric("📏 Test MAE", f"{ev.extra['mae']:.4f}")
    else:
        st.subheader("📊 모델 평가 지표 (Classification Metrics)")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("📖 연습 정확도 (Train)", f"{ev.train_score * 100:.2f}%")
        c2.metric(
            "📝 실전 정확도 (Test)",
            f"{ev.test_score * 100:.2f}%",
            delta=f"{(ev.test_score - ev.train_score) * 100:+.2f}%p",
        )
        c3.metric("🔍 정밀도 / 재현율", f"{ev.extra['precision']:.3f} / {ev.extra['recall']:.3f}")
        c4.metric("🏆 종합 F1-Score", f"{ev.extra['f1']:.4f}")
