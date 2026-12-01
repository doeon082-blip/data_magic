"""앱 전역 상수: 모델/데이터셋/스케일러 이름과 호환 매핑."""

DS_DIABETES = "🩸 당뇨병 데이터셋 (Diabetes)"
DS_CALIFORNIA = "🏡 캘리포니아 집값 (California Housing)"
DS_CANCER = "🎗️ 유방암 진단 (Breast Cancer)"
DS_IRIS = "🌸 붓꽃 품종 분류 (Iris)"
DS_WINE = "🍷 와인 감별사 (Wine)"

MODEL_LINEAR = "📏 반듯반듯 직선 회귀 (Linear Regression)"
MODEL_LASSO = "✂️ 싹둑싹둑 다이어트 회귀 (Lasso - L1)"
MODEL_RIDGE = "🧸 둥글둥글 순둥이 회귀 (Ridge - L2)"
MODEL_POLY = "🎢 롤러코스터 곡선 회귀 (Polynomial)"
MODEL_LOGISTIC = "🎯 예스/노 확률 분류기 (Logistic Regression)"
MODEL_FOREST = "🌳 숲속 투표왕 (Random Forest)"

_REGRESSION_DATASETS = [DS_DIABETES, DS_CALIFORNIA]
_CLASSIFICATION_DATASETS = [DS_CANCER, DS_IRIS, DS_WINE]

# 모델별 허용 데이터셋 매핑 (회귀 <-> 연속형 / 분류 <-> 범주형, 랜덤포레스트는 둘 다)
MODEL_COMPATIBLE_DATASETS: dict[str, list[str]] = {
    MODEL_LINEAR: _REGRESSION_DATASETS,
    MODEL_LASSO: _REGRESSION_DATASETS,
    MODEL_RIDGE: _REGRESSION_DATASETS,
    MODEL_POLY: _REGRESSION_DATASETS,
    MODEL_LOGISTIC: _CLASSIFICATION_DATASETS,
    MODEL_FOREST: _REGRESSION_DATASETS + _CLASSIFICATION_DATASETS,
}

SCALER_STANDARD = "📐 StandardScaler (평균 0, 표준편차 1)"
SCALER_MINMAX = "📏 MinMaxScaler (0 ~ 1 범위 압축)"
SCALER_NONE = "🙈 적용 안 함 (원본 스케일)"
SCALER_OPTIONS = [SCALER_STANDARD, SCALER_MINMAX, SCALER_NONE]

ALPHA_GRID = [0.0001, 0.001, 0.01, 0.1, 0.5, 1.0, 5.0, 10.0, 50.0, 100.0]
C_GRID = [0.001, 0.01, 0.1, 0.5, 1.0, 5.0, 10.0, 50.0, 100.0]
DEPTH_GRID = [1, 2, 3, 4, 6, 8, 12, 16]
