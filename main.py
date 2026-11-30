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

# 페이지 기본 설정
st.set_page_config(
    page_title="고2 수면 패턴과 학업 집중력 회귀 분석",
    page_icon="💤",
    layout="wide"
)

st.title("💤 고등학교 2학년 수면 패턴과 학업 집중력 상관관계 분석")
st.markdown("정보 수행평가 데이터 분석 프로젝트 | **분석 방법: 회귀(Regression)**")

# ---------------------------------------------------------
# 0. 데이터 로드 및 자동 열 매핑 함수
# ---------------------------------------------------------
def map_columns(df):
    """구글 폼/독스의 긴 질문 제목을 분석하기 쉬운 짧은 열 이름으로 자동 변환"""
    col_mapping = {}
    for col in df.columns:
        c = str(col).replace(" ", "")
        if "수면시간" in c or "실제수면" in c:
            col_mapping[col] = "수면시간"
        elif "취침" in c:
            col_mapping[col] = "취침시각"
        elif "수면의질" in c or "개운" in c:
            col_mapping[col] = "수면의질"
        elif "전반적인집중" in c or ("집중도" in c and "떨어지는" not in c):
            col_mapping[col] = "집중도"
        elif "졸거나" in c or "엎드려" in c:
            col_mapping[col] = "졸은교시"
        elif "카페인" in c:
            col_mapping[col] = "카페인"
        elif "스마트폰" in c:
            col_mapping[col] = "스마트폰"
        elif "떨어지는시간" in c or "시간대" in c:
            col_mapping[col] = "집중저하시간대"
    df = df.rename(columns=col_mapping)
    return df

def encode_features(df):
    """텍스트 범주형 데이터를 순서형 숫자로 전처리"""
    data = df.copy()
    
    # 숫자형 변환
    data["수면시간"] = pd.to_numeric(data["수면시간"], errors="coerce")
    data["수면의질"] = pd.to_numeric(data["수면의질"], errors="coerce")
    data["집중도"] = pd.to_numeric(data["집중도"], errors="coerce")
    
    # 취침시각 인코딩 (늦을수록 큰 값)
    bedtime_map = {
        "밤 11시 이전": 0,
        "밤 11시 ~ 자정(12시)": 1,
        "새벽 12시 ~ 1시": 2,
        "새벽 1시 ~ 2시": 3,
        "새벽 2시 이후": 4
    }
    if data["취침시각"].dtype == object:
        data["취침시각_점수"] = data["취침시각"].map(bedtime_map).fillna(2)
    else:
        data["취침시각_점수"] = data["취침시각"]

    # 카페인 인코딩
    caffeine_map = {
        "안 마심": 0,
        "주 1~2회": 1,
        "하루 1잔(캔)": 2,
        "하루 2잔(캔) 이상": 3
    }
    if data["카페인"].dtype == object:
        data["카페인_점수"] = data["카페인"].map(caffeine_map).fillna(0)
    else:
        data["카페인_점수"] = data["카페인"]

    # 스마트폰 인코딩
    phone_map = {
        "사용 안 함": 0,
        "15분 이내": 1,
        "15분 ~ 30분": 2,
        "30분 ~ 1시간": 3,
        "1시간 이상": 4
    }
    if data["스마트폰"].dtype == object:
        data["스마트폰_점수"] = data["스마트폰"].map(phone_map).fillna(2)
    else:
        data["스마트폰_점수"] = data["스마트폰"]

    # 이상치 및 결측치 제거 (수면시간 1~15시간 범위 외 제거)
    data = data.dropna(subset=["수면시간", "수면의질", "집중도"])
    data = data[(data["수면시간"] >= 1) & (data["수면시간"] <= 15)]
    return data

# 사이드바: CSV 파일 업로드 (기본 파일이 있으면 자동 로드)
st.sidebar.header("📂 데이터 설정")
uploaded_file = st.sidebar.file_uploader("설문 결과 CSV 파일 업로드", type=["csv"])

raw_df = None
if uploaded_file is not None:
    try:
        raw_df = pd.read_csv(uploaded_file, encoding="utf-8")
    except UnicodeDecodeError:
        uploaded_file.seek(0)
        raw_df = pd.read_csv(uploaded_file, encoding="cp949")
else:
    # 깃허브에 data.csv를 함께 올렸을 경우 자동 로드
    try:
        raw_df = pd.read_csv("data.csv", encoding="utf-8")
    except Exception:
        st.info("👈 왼쪽 사이드바에서 설문조사 CSV 파일을 업로드하거나, 깃허브에 `data.csv` 파일을 추가해 주세요!")
        st.stop()

df_mapped = map_columns(raw_df)
required_cols = ["수면시간", "취침시각", "수면의질", "집중도", "카페인", "스마트폰"]

if not all(col in df_mapped.columns for col in required_cols):
    st.error(f"CSV 파일의 열 이름을 확인해 주세요. 현재 인식된 열: {list(df_mapped.columns)}")
    st.stop()

df = encode_features(df_mapped)

# 사이드바 필터
st.sidebar.subheader("🔍 데이터 필터링")
caffeine_options = ["전체"] + list(df["카페인"].unique())
selected_caffeine = st.sidebar.selectbox("카페인 섭취량 필터", caffeine_options)

filtered_df = df if selected_caffeine == "전체" else df[df["카페인"] == selected_caffeine]

# ---------------------------------------------------------
# 상단 요약 지표 (KPI)
# ---------------------------------------------------------
col1, col2, col3, col4 = st.columns(4)
corr_val = filtered_df["수면시간"].corr(filtered_df["집중도"])

col1.metric("총 분석 표본 수", f"{len(filtered_df)}명")
col2.metric("평균 수면 시간", f"{filtered_df['수면시간'].mean():.2f}시간")
col3.metric("평균 집중도 (5점 만점)", f"{filtered_df['집중도'].mean():.2f}점")
col4.metric("수면시간-집중도 상관계수(r)", f"{corr_val:.3f}")

st.divider()

# ---------------------------------------------------------
# 메인 탭 구성 (시각화 / 10단계 회귀분석 / 집중력 예측기)
# ---------------------------------------------------------
tab1, tab2, tab3 = st.tabs(["📊 데이터 탐색 및 시각화", "🤖 10단계 회귀 분석 과정", "🎯 나만의 집중력 예측기"])

with tab1:
    st.subheader("1. 수면 시간과 집중도의 관계 (산점도 및 추세선)")
    fig_scatter = px.scatter(
        filtered_df,
        x="수면시간",
        y="집중도",
        color="카페인",
        size="수면의질",
        trendline="ols",
        hover_data=["취침시각", "스마트폰"],
        title="수면 시간 vs 학업 집중도 (점 크기: 수면의 질)"
    )
    st.plotly_chart(fig_scatter, use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("2. 취침 시각별 평균 집중도")
        bed_order = ["밤 11시 이전", "밤 11시 ~ 자정(12시)", "새벽 12시 ~ 1시", "새벽 1시 ~ 2시", "새벽 2시 이후"]
        bed_grouped = filtered_df.groupby("취침시각", as_index=False)["집중도"].mean()
        fig_bed = px.bar(
            bed_grouped, x="취침시각", y="집중도",
            category_orders={"취침시각": bed_order},
            color="집중도", color_continuous_scale="Blues"
        )
        st.plotly_chart(fig_bed, use_container_width=True)

    with c2:
        st.subheader("3. 취침 전 스마트폰 사용별 수면의 질")
        phone_order = ["사용 안 함", "15분 이내", "15분 ~ 30분", "30분 ~ 1시간", "1시간 이상"]
        phone_grouped = filtered_df.groupby("스마트폰", as_index=False)["수면의질"].mean()
        fig_phone = px.bar(
            phone_grouped, x="스마트폰", y="수면의질",
            category_orders={"스마트폰": phone_order},
            color="수면의질", color_continuous_scale="Teal"
        )
        st.plotly_chart(fig_phone, use_container_width=True)

    with st.expander("📋 수집 및 전처리 완료된 원본 데이터 보기"):
        st.dataframe(filtered_df, use_container_width=True)

with tab2:
    st.subheader("🔬 10단계 머신러닝 회귀 분석 리포트")
    
    # 2. 변수 선택
    features = ["수면시간", "취침시각_점수", "수면의질", "카페인_점수", "스마트폰_점수"]
    X = df[features]
    y = df["집중도"]

    # 4. 분할 (Train 80% / Test 20%)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # 스케일링
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # 5. 기준선 & 6. 후보 모델 학습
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

    res_df = pd.DataFrame(results)

    st.markdown("#### ① 기준선 및 후보 모델 성능 비교 (단계 5 ~ 8)")
    st.dataframe(res_df, use_container_width=True)
    st.caption("※ RMSE와 MAE는 낮을수록 예측이 정확함을 의미하며, 기준선 모델보다 오차가 낮아야 유의미한 학습이 이루어진 것입니다.")

    # 9. 해석: 다중 선형 회귀 계수 시각화
    st.markdown("#### ② 변수별 영향력 해석 (단계 9: 표준화 회귀 계수)")
    lr_model = trained_models["다중 선형 회귀 (Linear Regression)"]
    coef_df = pd.DataFrame({
        "변수": ["수면 시간", "늦은 취침 시각", "수면의 질", "카페인 섭취량", "스마트폰 사용 시간"],
        "회귀 계수(영향력)": lr_model.coef_
    }).sort_values(by="회귀 계수(영향력)", ascending=True)

    fig_coef = px.bar(
        coef_df, x="회귀 계수(영향력)", y="변수", orientation="h",
        color="회귀 계수(영향력)", color_continuous_scale="RdBu",
        title="각 변수가 집중도 점수에 미치는 영향력 (+는 긍정적, -는 부정적 영향)"
    )
    st.plotly_chart(fig_coef, use_container_width=True)

    # 10. 한계 점검
    st.markdown("#### ③ 연구의 한계점 및 꼬리질문 방어 요약 (단계 10)")
    st.info("""
    * **상관관계 vs 인과관계:** 본 연구는 설문 기반 관찰 연구이므로 변수 간 **상관관계**를 규명한 것이며, 통제 실험이 아니므로 명확한 인과관계로 단정할 수 없습니다.
    * **표본 크기 한계:** 고등학교 2학년 단일 집단(26명)을 대상으로 한 파일럿 연구이므로 전체 고등학생으로 일반화하기에는 한계가 있습니다.
    * **자기보고식 측정 한계:** 집중도를 주관적 점수로 측정했으므로, 추후 반응속도 테스트나 학업 성취도 같은 객관적 지표를 결합해 보완할 수 있습니다.
    """)

with tab3:
    st.subheader("🎯 나의 수면 습관으로 예상 집중도 계산하기")
    st.write("학습된 **다중 선형 회귀 모델**을 바탕으로 예상 집중력 점수를 예측합니다.")

    # 전체 데이터로 최종 예측용 모델 학습
    final_scaler = StandardScaler()
    X_all_scaled = final_scaler.fit_transform(X)
    final_lr = LinearRegression().fit(X_all_scaled, y)

    col_a, col_b = st.columns(2)
    with col_a:
        in_sleep = st.slider("평일 평균 수면 시간 (시간)", 3.0, 11.0, 6.5, 0.5)
        in_quality = st.slider("기상 후 수면의 질 (1~5점)", 1, 5, 3)
        in_bed = st.selectbox("평균 취침 시각", ["밤 11시 이전", "밤 11시 ~ 자정(12시)", "새벽 12시 ~ 1시", "새벽 1시 ~ 2시", "새벽 2시 이후"], index=2)
    with col_b:
        in_caffeine = st.selectbox("하루 평균 카페인 섭취량", ["안 마심", "주 1~2회", "하루 1잔(캔)", "하루 2잔(캔) 이상"])
        in_phone = st.selectbox("취침 전 스마트폰 사용 시간", ["사용 안 함", "15분 이내", "15분 ~ 30분", "30분 ~ 1시간", "1시간 이상"], index=2)

    bed_dict = {"밤 11시 이전": 0, "밤 11시 ~ 자정(12시)": 1, "새벽 12시 ~ 1시": 2, "새벽 1시 ~ 2시": 3, "새벽 2시 이후": 4}
    caf_dict = {"안 마심": 0, "주 1~2회": 1, "하루 1잔(캔)": 2, "하루 2잔(캔) 이상": 3}
    phn_dict = {"사용 안 함": 0, "15분 이내": 1, "15분 ~ 30분": 2, "30분 ~ 1시간": 3, "1시간 이상": 4}

    input_vec = np.array([[in_sleep, bed_dict[in_bed], in_quality, caf_dict[in_caffeine], phn_dict[in_phone]]])
    input_scaled = final_scaler.transform(input_vec)
    pred_score = np.clip(final_lr.predict(input_scaled)[0], 1.0, 5.0)

    st.success(f"### 📊 예상 학업 집중도 점수: **{pred_score:.2f}점** / 5.0점")
