"""사이킷런 내장 데이터셋 로딩."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.datasets import (
    fetch_california_housing,
    load_breast_cancer,
    load_diabetes,
    load_iris,
    load_wine,
)


@dataclass(frozen=True)
class DatasetBundle:
    """데이터셋과 메타데이터 묶음."""

    x: pd.DataFrame
    y: np.ndarray
    task_type: str  # "regression" | "classification"
    class_names: list[str]
    description: str


@st.cache_data(show_spinner="📦 데이터 보따리를 불러오는 중...")
def load_selected_dataset(dataset_name: str) -> DatasetBundle:
    """선택된 데이터셋 이름에 맞는 DatasetBundle을 반환한다."""
    # Why: 캐싱해서 슬라이더를 움직일 때마다 재로딩되는 지연을 막기 위함
    if "Diabetes" in dataset_name:
        raw = load_diabetes()
        return DatasetBundle(
            pd.DataFrame(raw.data, columns=raw.feature_names),
            raw.target,
            "regression",
            ["1년 후 질병 진행도"],
            "🩺 **미션:** 442명 환자의 10가지 기저 생체 지표로 1년 뒤 당뇨병 진행 점수를 예측합니다.",
        )

    if "California Housing" in dataset_name:
        raw = fetch_california_housing()
        return DatasetBundle(
            pd.DataFrame(raw.data, columns=raw.feature_names),
            raw.target,
            "regression",
            ["중위 주택 가격($100,000)"],
            "🏘️ **미션:** 캘리포니아 20,640개 블록 그룹의 소득·연식·방 개수 등 8개 피처로 중위 주택 가격을 예측합니다.",
        )

    if "Breast Cancer" in dataset_name:
        raw = load_breast_cancer()
        # Why: 의학적 기준(질병 탐지=1)에 맞춰 악성을 1로 반전해 정밀도·재현율 해석 오류를 막기 위함
        return DatasetBundle(
            pd.DataFrame(raw.data, columns=raw.feature_names),
            (raw.target == 0).astype(int),
            "classification",
            ["양성/정상 (Benign, 0)", "악성/암 (Malignant, 1)"],
            "🔬 **미션:** 569명 종괴 세포핵의 30가지 형태학 지표로 악성 종양(1) 여부를 판별합니다.",
        )

    if "Wine" in dataset_name:
        raw = load_wine()
        return DatasetBundle(
            pd.DataFrame(raw.data, columns=raw.feature_names),
            raw.target,
            "classification",
            list(raw.target_names),
            "🍷 **미션:** 178병 와인의 13가지 화학 성분(알코올·색상·플라바노이드 등)으로 3개 품종을 맞혀보세요.",
        )

    raw = load_iris()
    return DatasetBundle(
        pd.DataFrame(raw.data, columns=raw.feature_names),
        raw.target,
        "classification",
        list(raw.target_names),
        "🐝 **미션:** 150송이 붓꽃의 꽃받침·꽃잎 길이와 너비(4개 피처)로 3가지 품종을 다중 분류합니다.",
    )
