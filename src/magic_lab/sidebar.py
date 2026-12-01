"""왼쪽 사이드바: 실험 설정 UI."""

from typing import Any

import streamlit as st

from .config import (
    ALPHA_GRID,
    MODEL_COMPATIBLE_DATASETS,
    SCALER_OPTIONS,
)


def render_sidebar() -> tuple[str, str, str, float, dict[str, Any]]:
    """사이드바 설정 위젯을 그리고 선택값을 반환한다."""
    with st.sidebar:
        st.title("🧸 뽀짝 ML 조종석")
        st.caption("옵션을 바꿀 때마다 오른쪽 결과가 바로 바뀌어요!")

        st.subheader("1️⃣ 모델 & 데이터셋")
        model_name: str = st.selectbox(
            "알고리즘 (Model)", options=list(MODEL_COMPATIBLE_DATASETS.keys())
        )
        # Why: 모델 유형과 맞지 않는 데이터셋을 UI 단계에서 차단하기 위함
        dataset_name: str = st.selectbox(
            "데이터셋 (호환 데이터만 표시)",
            options=MODEL_COMPATIBLE_DATASETS[model_name],
        )

        st.divider()
        st.subheader("2️⃣ 데이터 분할 & 스케일링")
        test_size: float = st.slider(
            "테스트 데이터 비율 (test_size)", 0.1, 0.4, 0.2, step=0.05
        )
        scaler_name: str = st.selectbox(
            "피처 스케일링 (체급 맞추기)",
            options=SCALER_OPTIONS,
            help="규제 모델(Lasso/Ridge/Logistic)은 스케일링 여부에 따라 가중치 페널티가 크게 달라집니다.",
        )
        if "Random Forest" in model_name:
            st.caption("🌳 트리 모델은 스케일링에 둔감해요. 직접 바꿔서 확인해 보세요!")

        st.divider()
        st.subheader("3️⃣ 모델 전용 파라미터")
        params = _render_model_params(model_name)

    return model_name, dataset_name, scaler_name, test_size, params


def _render_model_params(model_name: str) -> dict[str, Any]:
    """모델별 하이퍼파라미터 위젯을 그린다."""
    params: dict[str, Any] = {}

    if "Random Forest" in model_name:
        params["n_estimators"] = st.slider("🌲 나무 개수 (n_estimators)", 10, 300, 100, step=10)
        params["max_depth"] = st.slider(
            "📏 최대 깊이 (max_depth)",
            1,
            20,
            5,
            help="깊을수록 훈련 데이터를 달달 외워 과적합 위험이 커집니다.",
        )

    elif "Linear Regression" in model_name:
        params["fit_intercept"] = st.checkbox("절편 학습 (fit_intercept)", value=True)
        params["positive"] = st.checkbox(
            "양수 가중치만 허용 (positive)",
            value=False,
            help="체크하면 모든 회귀 계수를 0 이상으로 제한합니다.",
        )
        st.info("💡 일반 선형 회귀에는 규제 강도(`alpha`)가 없습니다.")

    elif "Lasso" in model_name or "Ridge" in model_name:
        params["alpha"] = st.select_slider(
            "🚨 규제 강도 (alpha)",
            options=ALPHA_GRID,
            value=1.0,
            help="값이 클수록 가중치 벌금이 강해져 모델이 단순해집니다.",
        )

    elif "Polynomial" in model_name:
        params["degree"] = st.slider(
            "🎢 다항식 차수 (degree)",
            2,
            4,
            2,
            help="차수가 높을수록 복잡한 곡선을 학습하지만 과적합 위험이 커집니다.",
        )
        params["poly_reg_type"] = st.radio(
            "고차항 과적합 방지 규제",
            options=["🙈 규제 없음 (OLS)", "🧸 Ridge (L2 규제)", "✂️ Lasso (L1 규제)"],
        )
        if "없음" not in params["poly_reg_type"]:
            params["alpha"] = st.select_slider(
                "🚨 규제 강도 (alpha)",
                options=[0.001, 0.01, 0.1, 1.0, 10.0, 100.0],
                value=1.0,
            )

    elif "Logistic" in model_name:
        params["penalty"] = st.selectbox(
            "🛡️ 규제 방식 (penalty)",
            options=["l2", "l1", "elasticnet", "none"],
            format_func=lambda x: {
                "l2": "🧸 L2 규제 (Ridge 방식, 기본값)",
                "l1": "✂️ L1 규제 (Lasso 방식, 변수 선택)",
                "elasticnet": "🧬 ElasticNet (L1 + L2 혼합)",
                "none": "🙈 규제 없음 (None)",
            }[x],
        )
        if params["penalty"] != "none":
            params["C"] = st.select_slider(
                "🎛️ 규제 역수 강도 (C = 1 / alpha)",
                options=[0.001, 0.01, 0.1, 0.5, 1.0, 5.0, 10.0, 50.0, 100.0],
                value=1.0,
                help="주의: alpha와 반대로 C가 작을수록 규제가 강해집니다!",
            )
        if params["penalty"] == "elasticnet":
            params["l1_ratio"] = st.slider("⚖️ L1 비율 (l1_ratio)", 0.0, 1.0, 0.5, step=0.1)

    return params
