"""ML 개념 퀴즈: 30문제 풀에서 라운드마다 10문제를 랜덤 출제(문제 순서·보기 순서 모두 셔플)."""

import random
from dataclasses import dataclass

import streamlit as st

from .game import add_xp
from .taunts import pick

XP_PER_QUIZ = 20  # 처음 맞힌 문제에 한해 지급
ROUND_SIZE = 10


@dataclass(frozen=True)
class Quiz:
    question: str
    correct: str  # 정답
    wrong: tuple[str, str, str]  # 오답 3개
    explanation: str


QUIZZES: list[Quiz] = [
    Quiz("Lasso(L1)가 Ridge(L2)와 다른 가장 큰 특징은?", "가중치를 정확히 0으로 만들 수 있다",
         ("항상 더 정확하다", "스케일링이 필요 없다", "분류에만 쓸 수 있다"),
         "L1 규제는 일부 가중치를 0으로 만들어 변수 선택 효과를 냅니다."),
    Quiz("Ridge(L2) 규제의 특징으로 맞는 것은?", "가중치를 줄이지만 보통 0으로 만들지는 않는다",
         ("가중치를 모두 0으로 만든다", "피처 수를 자동으로 늘린다", "트리 모델 전용이다"),
         "L2는 가중치를 작게 눌러주지만 정확히 0이 되는 경우는 드뭅니다."),
    Quiz("alpha를 아주 크게 키우면 일어나는 일은?", "과소적합이 된다",
         ("과적합이 심해진다", "학습이 더 빨라지지만 성능은 그대로다", "아무 변화 없다"),
         "규제가 너무 강하면 가중치가 0에 가까워져 패턴을 못 배웁니다."),
    Quiz("alpha를 0에 가깝게 줄이면 Ridge/Lasso는 어떤 모델에 가까워질까?", "일반 선형 회귀(OLS)",
         ("랜덤포레스트", "로지스틱 회귀", "K-평균 군집"),
         "규제가 사라지면 벌금 없는 일반 최소제곱 회귀와 같아집니다."),
    Quiz("LogisticRegression의 C와 alpha의 관계는?", "C가 작을수록 규제가 강하다",
         ("C가 클수록 규제가 강하다", "둘은 완전히 무관하다", "C는 학습률이다"),
         "C는 규제의 역수(1/alpha)처럼 동작해서 작을수록 규제가 셉니다."),
    Quiz("연습 점수 0.99 / 실전 점수 0.60. 이 상태는?", "과적합",
         ("과소적합", "완벽한 모델", "데이터가 너무 많은 상태"),
         "훈련 데이터만 외워버린 전형적인 과적합입니다."),
    Quiz("연습 점수도 실전 점수도 모두 0.2 이하라면?", "과소적합",
         ("과적합", "데이터 누수", "최적의 모델"),
         "모델이 패턴을 거의 학습하지 못한 과소적합 상태입니다."),
    Quiz("스케일러를 Pipeline 안에 넣는 가장 큰 이유는?", "데이터 누수를 막기 위해",
         ("속도를 높이려고", "메모리를 아끼려고", "정확도가 항상 오르기 때문에"),
         "X_train으로만 fit해야 테스트 정보가 학습에 새어 들어가지 않습니다."),
    Quiz("데이터 누수(Data Leakage)란?", "테스트 데이터의 정보가 학습 과정에 섞여 들어가는 것",
         ("학습 데이터가 너무 적은 것", "모델 파일이 유출되는 것", "결측치가 많은 것"),
         "누수가 있으면 실전 점수가 실제보다 부풀려져 보입니다."),
    Quiz("StandardScaler가 하는 일은?", "평균 0, 표준편차 1로 맞춘다",
         ("값을 0~1 범위로 압축한다", "결측치를 채운다", "범주를 숫자로 바꾼다"),
         "0~1 압축은 MinMaxScaler의 역할입니다."),
    Quiz("MinMaxScaler가 하는 일은?", "값을 0~1 범위로 압축한다",
         ("평균을 0으로 만든다", "이상치를 자동 제거한다", "피처를 삭제한다"),
         "최솟값은 0, 최댓값은 1이 되도록 선형 변환합니다."),
    Quiz("규제(Lasso/Ridge/Logistic) 모델에서 스케일링이 중요한 이유는?", "단위가 큰 피처에 페널티가 편중되기 때문",
         ("스케일링하면 항상 R²가 1이 되어서", "규제가 스케일링을 대신해서", "트리를 깊게 만들어서"),
         "피처 체급이 다르면 가중치 크기가 단위에 좌우되어 규제가 불공평해집니다."),
    Quiz("R²가 음수가 나왔다면?", "평균으로 찍는 것보다 못한 모델이다",
         ("완벽한 모델이다", "계산 불가능한 값이다", "스케일링이 필요 없다는 뜻이다"),
         "R² < 0 은 단순 평균 예측보다 나쁘다는 뜻입니다."),
    Quiz("RMSE와 MAE의 차이는?", "RMSE는 큰 오차에 더 큰 벌점을 준다",
         ("MAE는 큰 오차에 더 큰 벌점을 준다", "둘은 항상 같은 값이다", "RMSE는 분류 지표다"),
         "RMSE는 오차를 제곱하므로 이상치에 더 민감합니다."),
    Quiz("정밀도(Precision)의 정의는?", "양성이라고 예측한 것 중 진짜 양성의 비율",
         ("실제 양성 중 찾아낸 비율", "전체 중 맞힌 비율", "오차의 제곱 평균"),
         "찍은 것 중 맞은 비율이 정밀도입니다."),
    Quiz("재현율(Recall)의 정의는?", "실제 양성 중 모델이 찾아낸 비율",
         ("양성 예측 중 맞은 비율", "전체 정확도", "음성 예측의 비율"),
         "진짜 환자를 얼마나 놓치지 않았는지를 보여줍니다."),
    Quiz("암 진단에서 '진짜 환자를 놓치지 않는 것'이 중요하다면 어떤 지표를 볼까?", "재현율(Recall)",
         ("정밀도(Precision)", "RMSE", "R²"),
         "놓침(FN)을 줄이려면 재현율이 핵심입니다."),
    Quiz("F1-Score는 무엇의 조화평균일까?", "정밀도와 재현율",
         ("정확도와 R²", "RMSE와 MAE", "Train과 Test 점수"),
         "F1은 정밀도와 재현율의 균형을 한 숫자로 보여줍니다."),
    Quiz("혼동 행렬(Confusion Matrix)에서 대각선 값이 의미하는 것은?", "정확히 맞힌 예측의 개수",
         ("틀린 예측의 개수", "결측치의 개수", "학습 반복 횟수"),
         "대각선은 실제와 예측이 일치한 칸입니다."),
    Quiz("train_test_split에서 stratify=y를 쓰는 이유는?", "분할 후에도 클래스 비율을 비슷하게 유지하려고",
         ("데이터를 더 빠르게 섞으려고", "테스트 비율을 늘리려고", "결측치를 제거하려고"),
         "특히 클래스 불균형 데이터에서 중요합니다."),
    Quiz("random_state=42를 고정하는 이유는?", "실행할 때마다 같은 결과를 재현하기 위해",
         ("정확도를 올리기 위해", "42가 최적값이라서", "모델을 압축하기 위해"),
         "무작위 요소를 고정해야 실험 결과를 비교할 수 있습니다."),
    Quiz("PolynomialFeatures(degree=3)을 쓰면 일어나는 일은?", "거듭제곱·교차항이 생겨 피처 수가 크게 늘어난다",
         ("피처 수가 줄어든다", "스케일링이 자동으로 된다", "분류 모델로 바뀐다"),
         "차수가 높을수록 복잡한 곡선을 배우지만 과적합 위험도 커집니다."),
    Quiz("다항 회귀에서 차수가 높을수록 생기기 쉬운 문제는?", "과적합",
         ("과소적합", "데이터 부족 경고", "클래스 불균형"),
         "고차항은 훈련 데이터의 잡음까지 따라가기 쉽습니다."),
    Quiz("랜덤포레스트에서 max_depth를 매우 크게 하면?", "과적합 위험이 커진다",
         ("항상 성능이 좋아진다", "나무 수가 줄어든다", "예측이 불가능해진다"),
         "깊은 트리는 훈련 데이터를 세세하게 외워 과적합되기 쉽습니다."),
    Quiz("랜덤포레스트의 예측 방식은?", "여러 나무의 투표(분류)/평균(회귀)",
         ("가장 깊은 나무 하나만 사용", "가중치를 0으로 만들어 선택", "거리 기반 이웃 탐색"),
         "수많은 나무의 의견을 모아 안정적인 예측을 만듭니다."),
    Quiz("랜덤포레스트가 선형 모델과 달리 제공하는 것은?", "피처 중요도(feature_importances_)",
         ("회귀 계수(coef_)", "절편(intercept_)", "정규화 항"),
         "트리 모델은 가중치 대신 중요도를 계산합니다."),
    Quiz("이 앱에서 유방암 데이터의 악성을 1로 바꾼 이유는?", "질병 탐지=1이라는 의학 관례에 맞춰 정밀도·재현율 해석을 쉽게 하려고",
         ("악성 환자가 더 많아서", "정확도를 올리려고", "데이터 크기를 줄이려고"),
         "양성(Positive)을 '찾고 싶은 질병'으로 둬야 지표 해석이 자연스럽습니다."),
    Quiz("L1 규제 모델에서 '0이 된 가중치'가 알려주는 것은?", "그 피처가 모델에서 제외되었다",
         ("그 피처가 가장 중요하다", "학습이 실패했다", "데이터가 누수되었다"),
         "Lasso는 쓸모없다고 판단한 피처를 자동으로 걸러냅니다."),
    Quiz("Streamlit에서 @st.cache_data를 쓰는 이유는?", "같은 입력의 결과를 저장해 재실행 속도를 높이려고",
         ("화면을 어둡게 하려고", "모델을 더 정확하게 만들려고", "버튼을 비활성화하려고"),
         "슬라이더를 움직일 때마다 데이터를 다시 불러오는 낭비를 막습니다."),
    Quiz("Streamlit 앱에서 위젯을 조작하면 스크립트는 어떻게 동작할까?", "위에서 아래로 처음부터 다시 실행된다",
         ("바뀐 위젯만 부분 실행된다", "서버가 재부팅된다", "아무 일도 일어나지 않는다"),
         "그래서 st.session_state로 값을 유지하고 st.cache로 무거운 계산을 아낍니다."),
]


def _new_round() -> dict:
    """풀에서 10문제를 뽑고, 각 문제의 보기 순서를 섞은 라운드를 만든다."""
    picked = random.sample(range(len(QUIZZES)), ROUND_SIZE)  # random.sample 자체가 순서도 섞음
    items = []
    for idx in picked:
        q = QUIZZES[idx]
        options = [q.correct, *q.wrong]
        random.shuffle(options)
        items.append({"idx": idx, "options": options})
    return {"items": items, "pos": 0, "score": 0}


def render_quiz() -> None:
    """라운드 진행: 한 문제씩 출제 → 채점 → 다음 문제, 끝나면 결과 요약."""
    st.subheader("🧠 ML 퀴즈 타임")
    solved: set[int] = st.session_state.setdefault("quiz_solved", set())
    if "quiz_round" not in st.session_state:
        st.session_state["quiz_round"] = _new_round()
    rnd = st.session_state["quiz_round"]

    st.session_state.setdefault("quiz_intro_text", pick("quiz_intro"))
    st.markdown(f"### 😈 {st.session_state['quiz_intro_text']}")
    st.caption(f"전체 {len(QUIZZES)}문제 풀 중 {ROUND_SIZE}문제 랜덤 출제 · 지금까지 정복한 문제 {len(solved)}/{len(QUIZZES)}")

    feedback = st.session_state.pop("quiz_feedback", None)
    if feedback:
        (st.success if feedback[0] else st.error)(feedback[1])

    if rnd["pos"] >= ROUND_SIZE:
        score = rnd["score"]
        st.progress(score / ROUND_SIZE, text=f"이번 라운드 {score}/{ROUND_SIZE} 정답")
        if score == ROUND_SIZE:
            st.balloons()
            st.success(f"🏆 퍼펙트! {pick('round_perfect')}")
        elif score >= 7:
            st.success(f"😎 {score}문제 정답! {pick('round_good')}")
        else:
            st.info(f"🌱 {score}문제 정답. {pick('round_low')}")
        if st.button("🔄 새 라운드 시작 (문제·보기 다시 섞기)", type="primary"):
            st.session_state["quiz_round"] = _new_round()
            st.session_state["quiz_intro_text"] = pick("quiz_intro")
            st.rerun()
        return

    st.progress(rnd["pos"] / ROUND_SIZE, text=f"{rnd['pos'] + 1} / {ROUND_SIZE} 번째 문제")
    item = rnd["items"][rnd["pos"]]
    quiz = QUIZZES[item["idx"]]

    with st.form(f"quiz_form_{rnd['pos']}"):
        choice = st.radio(f"Q{rnd['pos'] + 1}. {quiz.question}", item["options"], index=None)
        submitted = st.form_submit_button("✅ 정답 제출")

    if not submitted:
        return
    if choice is None:
        st.warning("보기를 먼저 골라주세요!")
        return

    st.session_state["quiz_attempts"] = st.session_state.get("quiz_attempts", 0) + 1
    if choice == quiz.correct:
        st.session_state["quiz_correct"] = st.session_state.get("quiz_correct", 0) + 1
        rnd["score"] += 1
        first_time = item["idx"] not in solved
        solved.add(item["idx"])
        if first_time:
            add_xp(XP_PER_QUIZ)
        bonus = f" +{XP_PER_QUIZ} XP" if first_time else ""
        st.session_state["quiz_feedback"] = (True, f"🎉 정답!{bonus} {pick('right')}\n\n{quiz.explanation}")
    else:
        st.session_state["quiz_feedback"] = (
            False,
            f"🙈 {pick('wrong')}\n\n정답은 **{quiz.correct}**\n\n{quiz.explanation}",
        )
    rnd["pos"] += 1
    st.rerun()
