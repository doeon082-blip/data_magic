"""스케일러 + 모델을 묶은 sklearn Pipeline 생성."""

from typing import Any

import sklearn
from packaging.version import Version
from sklearn.base import BaseEstimator
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import Lasso, LinearRegression, LogisticRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, PolynomialFeatures, StandardScaler


def build_logistic_estimator(params: dict[str, Any]) -> LogisticRegression:
    """설치된 scikit-learn 버전에 호환되는 LogisticRegression을 생성한다."""
    # Why: scikit-learn 1.8+에서 penalty 인자가 deprecated되고 l1_ratio/C 방식으로 바뀐 것에 대응하기 위함
    is_sklearn_18_plus: bool = Version(sklearn.__version__) >= Version("1.8.0")
    penalty_choice: str = params["penalty"]

    if is_sklearn_18_plus:
        if penalty_choice == "none":
            return LogisticRegression(
                C=float("inf"), solver="saga", max_iter=3000, random_state=42
            )
        l1_ratio_val: float = (
            0.0
            if penalty_choice == "l2"
            else (1.0 if penalty_choice == "l1" else params["l1_ratio"])
        )
        return LogisticRegression(
            C=params["C"],
            l1_ratio=l1_ratio_val,
            solver="saga",
            max_iter=3000,
            random_state=42,
        )

    penalty_val: str | None = None if penalty_choice == "none" else penalty_choice
    kwargs: dict[str, Any] = {
        "penalty": penalty_val,
        "solver": "saga",
        "max_iter": 3000,
        "random_state": 42,
    }
    if penalty_val is not None:
        kwargs["C"] = params["C"]
    if penalty_val == "elasticnet":
        kwargs["l1_ratio"] = params["l1_ratio"]
    return LogisticRegression(**kwargs)


def build_pipeline(
    model_name: str,
    scaler_name: str,
    params: dict[str, Any],
    task_type: str,
) -> Pipeline:
    """전처리 + 모델을 하나로 묶어 데이터 누수를 방지하는 파이프라인을 만든다."""
    steps: list[tuple[str, BaseEstimator]] = []

    # Why: 고차항을 먼저 만든 뒤 스케일링해야 수치 폭발을 제어할 수 있음
    if "Polynomial" in model_name:
        steps.append(
            ("poly", PolynomialFeatures(degree=params["degree"], include_bias=False))
        )

    # Why: 스케일러를 파이프라인에 넣어야 X_train 기준으로만 fit되어 데이터 누수가 없음
    if "StandardScaler" in scaler_name:
        steps.append(("scaler", StandardScaler()))
    elif "MinMaxScaler" in scaler_name:
        steps.append(("scaler", MinMaxScaler()))

    if "Random Forest" in model_name:
        forest_kwargs: dict[str, Any] = {
            "n_estimators": params["n_estimators"],
            "max_depth": params["max_depth"],
            "random_state": 42,
            "n_jobs": -1,
        }
        estimator: BaseEstimator = (
            RandomForestRegressor(**forest_kwargs)
            if task_type == "regression"
            else RandomForestClassifier(**forest_kwargs)
        )
    elif "Linear Regression" in model_name:
        estimator = LinearRegression(
            fit_intercept=params["fit_intercept"], positive=params["positive"]
        )
    elif "Lasso" in model_name:
        estimator = Lasso(alpha=params["alpha"], max_iter=5000, random_state=42)
    elif "Ridge" in model_name:
        estimator = Ridge(alpha=params["alpha"], random_state=42)
    elif "Polynomial" in model_name:
        reg_type: str = params["poly_reg_type"]
        if "Lasso" in reg_type:
            estimator = Lasso(alpha=params["alpha"], max_iter=5000, random_state=42)
        elif "Ridge" in reg_type:
            estimator = Ridge(alpha=params["alpha"], random_state=42)
        else:
            estimator = LinearRegression()
    else:
        estimator = build_logistic_estimator(params)

    steps.append(("model", estimator))
    return Pipeline(steps=steps)
