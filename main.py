import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

st.set_page_config(page_title="고2 수면 패턴과 학업 집중력 회귀 분석", page_icon="💤", layout="wide")

st.title("💤 고등학교 2학년 수면 패턴과 학업 집중력 상관관계 분석")
st.markdown("정보 수행평가 데이터 분석 프로젝트 | **분석 방법: 회귀(Regression)**")

RAW_RECORDS = [
    (5.0, "새벽 12시 ~ 새벽 1시", "피곤함", 2, "2교시", "15분 ~30분"),
    (5.0, "새벽 1시 ~ 새벽 2시", "매우 피곤함", 3, "0교시 (아예 안잠)", "1시간 이상"),
    (4.5, "새벽 1시 ~ 새벽 2시", "매우 피곤함", 2, "3교시", "30~1시간"),
    (8.0, "11시~12시", "피곤함", 5, "0교시 (아예 안잠)", "15분 이내"),
    (5.0, "새벽 1시 ~ 새벽 2시", "매우 피곤함", 2, "2교시", "1시간 이상"),
    (6.5, "새벽 12시 ~ 새벽 1시", "개운함", 4, "0교시 (아예 안잠)", "15분 이내"),
    (7.0, "11시~12시", "보통", 4, "0교시 (아예 안잠)", "15분 이내"),
    (6.0, "새벽 12시 ~ 새벽 1시", "피곤함", 3, "1교시", "15분 ~30분"),
    (4.5, "새벽 2시 이후", "매우 피곤함", 2, "3교시", "1시간 이상"),
    (7.5, "11시 이전", "매우 개운함", 5, "0교시 (아예 안잠)", "사용 안함"),
    (6.0, "새벽 12시 ~ 새벽 1시", "보통", 4, "0교시 (아예 안잠)", "15분 이내"),
    (4.0, "새벽 2시 이후", "매우 피곤함", 1, "4교시 이상", "1시간 이상"),
    (7.0, "11시~12시", "개운함", 5, "0교시 (아예 안잠)", "15분 이내"),
    (5.0, "새벽 1시 ~ 새벽 2시", "피곤함", 3, "1교시", "1시간 이상"),
    (25.0, "새벽 2시 이후", "매우 피곤함", 4, "0교시 (아예 안잠)", "1시간 이상"),
    (6.0, "새벽 12시 ~ 새벽 1시", "피곤함", 3, "1교시", "15분 ~30분"),
    (6.3, "새벽 12시 ~ 새벽 1시", "보통", 4, "0교시 (아예 안잠)", "15분 이내"),
    (4.5, "새벽 2시 이후", "매우 피곤함", 2, "4교시 이상", "1시간 이상"),
    (7.0, "11시~12시", "매우 개운함", 5, "0교시 (아예 안잠)", "사용 안함"),
    (5.0, "새벽 1시 ~ 새벽 2시", "피곤함", 3, "1교시", "15분 ~30분"),
    (2.0, "새벽 2시 이후", "매우 피곤함", 2, "4교시 이상", "1시간 이상"),
    (5.5, "새벽 12시 ~ 새벽 1시", "피곤함", 3, "1교시", "15분 ~30분"),
    (4.5, "새벽 2시 이후", "매우 피곤함", 2, "3교시", "1시간 이상"),
    (6.0, "새벽 12시 ~ 새벽 1시", "보통", 4, "0교시 (아예 안잠)", "15분 이내"),
    (7.0, "새벽 12시 ~ 새벽 1시", "피곤함", 4, "1교시", "15분 이내"),
    (6.0, "새벽 1시 ~ 새벽 2시", "피곤함", 4, "2교시", "30~1시간"),
    (8.0, "새벽 12시 ~ 새벽 1시", "매우 피곤함", 5, "3교시", "15분 이내"),
]

raw_df = pd.DataFrame(RAW_RECORDS, columns=["수면시간", "취침시각", "수면의질", "집중도_점수", "졸은교시", "스마트폰"])

quality_map = {"매우 피곤함": 1, "피곤함": 2, "보통": 3, "개운함": 4, "매우 개운함": 5}
bedtime_map = {"11시 이전": 0, "11시~12시": 1, "새벽 12시 ~ 새벽 1시": 2, "새벽 1시 ~ 새벽 2시": 3, "새벽 2시 이후": 4}
phone_map = {"사용 안함": 0, "15분 이내": 1, "15분 ~30분": 2, "30~1시간": 3, "1시간 이상": 4}

raw_df["수면의질_점수"] = raw_df["수면의질"].map(quality_map)
raw_df["취침시각_점수"] = raw_df["취침시각"].map(bedtime_map)
raw_df["스마트폰_점수"] = raw_df["스마트폰"].map(phone_map)

outliers = raw_df[(raw_df["수면시간"] < 1) | (raw_df["수면시간"] > 15)]
df = raw_df[(raw_df["수면시간"] >= 1) & (raw_df["수면시간"] <= 15)].copy()

st.warning(f"🧹 **데이터 전처리 알림:** 전체 원본 응답 {len(raw_df)}명 중 비현실적인 이상치(수면시간: 25.0시간) {len(outliers)}건을 제거하여 최종 **{len(df)}명**의 유효 데이터로 분석했습니다.")

st.sidebar.header("🔍 데이터 필터링")
bed_options = ["전체"] + list(df["취침시각"].unique())
selected_bed = st.sidebar.selectbox("취침 시각별 필터", bed_options)
filtered_df = df if selected_bed == "전체" else df[df["취침시각"] == selected_bed]

col1, col2, col3, col4 = st.columns(4)
corr_val = filtered_df["수면시간"].corr(filtered_df["집중도_점수"]) if len(filtered_df) > 1 else 0.0

col1.metric("최종 분석 표본 수", f"{len(filtered_df)}명")
col2.metric("평균 수면 시간", f"{filtered_df['수면시간'].mean():.2f}시간")
col3.metric("평균 집중도 (5점 만점)", f"{filtered_df['집중도_점수'].mean():.2f}점")
col4.metric("수면시간-집중도 상관계수(r)", f"{corr_val:.3f}")

st.divider()

tab1, tab2, tab3 = st.tabs(["📊 데이터 탐색 및 시각화", "🤖 10단계 회귀 분석 과정", "🎯 나만의 집중력 예측기"])

with tab1:
    st.subheader("1. 수면 시간과 집중도의 관계 (산점도 및 회귀 추세선)")
    fig_scatter = px.scatter(
        filtered_df, x="수면시간", y="집중도_점수", color="취침시각", size="수면의질_점수",
        hover_data=["수면의질", "스마트폰", "졸은교시"],
        labels={"수면시간": "평일 평균 수면 시간(시간)", "집중도_점수": "학업 집중도(1~5점)"},
        title="수면 시간 vs 학업 집중도 (점 크기: 수면의 질)"
    )
    if len(filtered_df) > 1 and filtered_df["수면시간"].nunique() > 1:
        m, b = np.polyfit(filtered_df["수면시간"], filtered_df["집중도_점수"], 1)
        x_range = np.linspace(filtered_df["수면시간"].min(), filtered_df["수면시간"].max(), 50)
        fig_scatter.add_trace(go.Scatter(x=x_range, y=m * x_range + b, mode="lines", name="전체 회귀 추세선", line=dict(color="red", width=2, dash="dash")))
    st.plotly_chart(fig_scatter, use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("2. 취침 시각별 평균 집중도")
        bed_order = ["11시 이전", "11시~12시", "새벽 12시 ~ 새벽 1시", "새벽 1시 ~ 새벽 2시", "새벽 2시 이후"]
        bed_grouped = filtered_df.groupby("취침시각", as_index=False)["집중도_점수"].mean()
        fig_bed = px.bar(bed_grouped, x="취침시각", y="집중도_점수", category_orders={"취침시각": bed_order}, labels={"집중도_점수": "평균 집중도(점)"}, color="집중도_점수", color_continuous_scale="Blues")
        st.plotly_chart(fig_bed, use_container_width=True)

    with c2:
        st.subheader("3. 취침 전 스마트폰 사용별 수면의 질")
        phone_order = ["사용 안함", "15분 이내", "15분 ~30분", "30~1시간", "1시간 이상"]
        phone_grouped = filtered_df.groupby("스마트폰", as_index=False)["수면의질_점수"].mean()
        fig_phone = px.bar(phone_grouped, x="스마트폰", y="수면의질_점수", category_orders={"스마트폰": phone_order}, labels={"수면의질_점수": "평균 수면의 질(점)"}, color="수면의질_점수", color_continuous_scale="Teal")
        st.plotly_chart(fig_phone, use_container_width=True)

    with st.expander("📋 수집 및 전처리 완료된 데이터 보기"):
        st.dataframe(filtered_df[["수면시간", "취침시각", "수면의질", "집중도_점수", "졸은교시", "스마트폰"]], use_container_width=True)

with tab2:
    st.subheader("🔬 10단계 머신러닝 회귀 분석 리포트")
    features = ["수면시간", "취침시각_점수", "수면의질_점수", "스마트폰_점수"]
    X = df[features]
    y = df["집중도_점수"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    models = {
        "기준선 (평균 예측 Dummy)": DummyRegressor(strategy="mean"),
        "다중 선형 회귀 (Linear Regression)": LinearRegression(),
        "릿지 회귀 (Ridge Regression)": Ridge(alpha=1.0),
        "랜덤 포레스트 (Random Forest)": RandomForestRegressor(n_estimators=100, random_state=42)
    }

    results = []
    trained_models = {}
    for name, model in models.items():
        model.fit(X_train_scaled, y_train)
        preds = model.predict(X_test_scaled)
        rmse = np.sqrt(mean_squared_error(y_test, preds))
        mae = mean_absolute_error(y_test, preds)
        r2 = r2_score(y_test, preds)
        results.append({"모델명": name, "RMSE (오차)": round(rmse, 4), "MAE (평균절대오차)": round(mae, 4), "R² (설명력)": round(r2, 4)})
        trained_models[name] = model

    st.markdown("#### ① 기준선 및 후보 모델 성능 비교 (단계 5 ~ 8)")
    st.dataframe(pd.DataFrame(results), use_container_width=True)
    st.caption("※ RMSE와 MAE는 낮을수록 예측이 정확함을 의미하며, 기준선 모델보다 오차가 낮아야 유의미한 학습이 이루어진 것입니다.")

    st.markdown("#### ② 변수별 영향력 해석 (단계 9: 표준화 회귀 계수)")
    lr_model = trained_models["다중 선형 회귀 (Linear Regression)"]
    coef_df = pd.DataFrame({
        "변수": ["수면 시간", "늦은 취침 시각", "수면의 질", "스마트폰 사용 시간"],
        "회귀 계수(영향력)": lr_model.coef_
    }).sort_values(by="회귀 계수(영향력)", ascending=True)

    fig_coef = px.bar(coef_df, x="회귀 계수(영향력)", y="변수", orientation="h", color="회귀 계수(영향력)", color_continuous_scale="RdBu", title="각 변수가 집중도 점수에 미치는 영향력 (+는 긍정적, -는 부정적 영향)")
    st.plotly_chart(fig_coef, use_container_width=True)

    st.markdown("#### ③ 연구의 한계점 및 꼬리질문 방어 요약 (단계 10)")
    st.info("- **이상치 전처리:** 수집된 27명 중 수면 시간을 '25시간'으로 기입한 비현실적 이상치 1건을 제거하여 26명의 유효 표본으로 분석했습니다.\n- **상관관계 vs 인과관계:** 본 연구는 설문 기반 관찰 연구이므로 변수 간 상관관계를 규명한 것이며, 통제 실험이 아니므로 명확한 인과관계로 단정할 수 없습니다.\n- **표본 크기 및 일반화 한계:** 고등학교 2학년 단일 집단(26명)을 대상으로 한 파일럿 연구이므로 전체 고등학생으로 일반화하기에는 한계가 있습니다.\n- **자기보고식 측정 한계:** 집중도를 주관적 점수로 측정했으므로, 추후 반응속도 테스트나 학업 성취도 같은 객관적 지표를 결합해 보완할 수 있습니다.")

with tab3:
    st.subheader("🎯 나의 수면 습관으로 예상 집중도 계산하기")
    st.write("학습된 **다중 선형 회귀 모델**을 바탕으로 예상 집중력 점수를 예측합니다.")

    final_scaler = StandardScaler()
    X_all_scaled = final_scaler.fit_transform(X)
    final_lr = LinearRegression().fit(X_all_scaled, y)

    col_a, col_b = st.columns(2)
    with col_a:
        in_sleep = st.slider("평일 평균 수면 시간 (시간)", 2.0, 11.0, 6.0, 0.5)
        in_quality = st.slider("기상 후 수면의 질 (1: 매우 피곤함 ~ 5: 매우 개운함)", 1, 5, 3)
    with col_b:
        in_bed = st.selectbox("평균 취침 시각", ["11시 이전", "11시~12시", "새벽 12시 ~ 새벽 1시", "새벽 1시 ~ 새벽 2시", "새벽 2시 이후"], index=2)
        in_phone = st.selectbox("취침 전 스마트폰 사용 시간", ["사용 안함", "15분 이내", "15분 ~30분", "30~1시간", "1시간 이상"], index=1)

    input_vec = np.array([[in_sleep, bedtime_map[in_bed], in_quality, phone_map[in_phone]]])
    input_scaled = final_scaler.transform(input_vec)
    pred_score = np.clip(final_lr.predict(input_scaled)[0], 1.0, 5.0)

    st.success(f"### 📊 예상 학업 집중도 점수: **{pred_score:.2f}점** / 5.0점")
