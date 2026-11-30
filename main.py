import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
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
# 0. 데이터 로드 및 실제 설문지 맞춤 전처리 함수
# ---------------------------------------------------------
def map_columns(df):
    col_mapping = {}
    for col in df.columns:
        c = str(col).replace(" ", "")
        if "수면시간" in c:
            col_mapping[col] = "수면시간"
        elif "잠자리" in c or "취침" in c:
            col_mapping[col] = "취침시각"
        elif "수면의질" in c:
            col_mapping[col] = "수면의질"
        elif "집중도" in c:
            col_mapping[col] = "집중도"
        elif "졸은교시" in c:
            col_mapping[col] = "졸은교시"
        elif "스마트폰" in c:
            col_mapping[col] = "스마트폰"
    return df.rename(columns=col_mapping)

def encode_features(df):
    data = df.copy()
    
    # 1) 수면시간 숫자 변환
    data["수면시간"] = pd.to_numeric(data["수면시간"], errors="coerce")
    
    # 2) 수면의질 텍스트 -> 점수 변환 (1~5점)
    quality_map = {
        "매우 피곤함": 1,
        "피곤함": 2,
        "보통": 3,
        "개운함": 4,
        "매우 개운함": 5
    }
    if data["수면의질"].dtype == object:
        data["수면의질_점수"] = data["수면의질"].astype(str).str.strip().map(quality_map)
        # 혹시 숫자로 들어온 경우 대비
        data["수면의질_점수"] = data["수면의질_점수"].fillna(pd.to_numeric(data["수면의질"], errors="coerce"))
    else:
        data["수면의질_점수"] = data["수면의질"]

    # 3) 집중도 텍스트 -> 점수 변환 (예: "2점 (살짝 집중 못함)" -> 앞자리 숫자 2 추출)
    if data["집중도"].dtype == object:
        data["집중도_점수"] = data["집중도"].astype(str).str.extract(r"(\d+)").astype(float)
    else:
        data["집중도_점수"] = pd.to_numeric(data["집중도"], errors="coerce")

    # 4) 취침시각 인코딩 (늦을수록 큰 값: 0~4)
    bedtime_map = {
        "11시 이전": 0,
        "11시~12시": 1,
        "새벽 12시 ~ 새벽 1시": 2,
        "새벽 1시 ~ 새벽 2시": 3,
        "새벽 2시 이후": 4
    }
    data["취침시각"] = data["취침시각"].astype(str).str.strip()
    data["취침시각_점수"] = data["취침시각"].map(bedtime_map).fillna(2)

    # 5) 스마트폰 인코딩 (많이 쓸수록 큰 값: 0~4)
    phone_map = {
        "사용 안함": 0,
        "15분 이내": 1,
        "15분 ~30분": 2,
        "15분 ~ 30분": 2,
        "30~1시간": 3,
        "30분 ~ 1시간": 3,
        "1시간 이상": 4
    }
    data["스마트폰"] = data["스마트폰"].astype(str).str.strip()
    data["스마트폰_점수"] = data["스마트폰"].map(phone_map).fillna(2)

    # 6) 졸은교시 인코딩 (보조 시각화용)
    if "졸은교시" in data.columns:
        data["졸은교시_수"] = data["졸은교시"].astype(str).str.extract(r"(\d+)").astype(float).fillna(0)

    # 7) 이상치 제거 기록 (예: 수면시간 25시간 등 비현실적 응답)
    raw_count = len(data)
    data = data.dropna(subset=["수면시간", "수면의질_점수", "집중도_점수"])
    outliers = data[(data["수면시간"] < 1) | (data["수면시간"] > 15)]
    data = data[(data["수면시간"] >= 1) & (data["수면시간"] <= 15)]
    
    return data, raw_count, outliers

# 사이드바: CSV 파일 로드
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
    try:
        raw_df = pd.read_csv("data.csv", encoding="utf-8")
    except Exception:
        st.info("👈 왼쪽 사이드바에서 설문조사 CSV 파일을 업로드하거나, 깃허브에 `data.csv` 파일을 추가해 주세요!")
        st.stop()

df_mapped = map_columns(raw_df)
df, raw_count, outliers = encode_features(df_mapped)

# 사이드바 필터 (취침 시각별 필터링)
st.sidebar.subheader("🔍 데이터 필터링")
bed_options = ["전체"] + list(df["취침시각"].unique())
selected_bed = st.sidebar.selectbox("취침 시각별 필터", bed_options)

filtered_df = df if selected_bed == "전체" else df[df["취침시각"] == selected_bed]

# 전처리 안내 배너 (이상치 제거 내용 자동 표시!)
if len(outliers) > 0:
    outlier_vals = ", ".join([f"{v}시간" for v in outliers["수면시간"].tolist()])
    st.warning(f"🧹 **데이터 전처리 알림:** 전체 원본 응답 {raw_count}명 중 비현실적인 이상치(수면시간: {outlier_vals}) {len(outliers)}건을 제거하여 최종 **{len(df)}명**의 유효 데이터로 분석했습니다.")

# ---------------------------------------------------------
# 상단 요약 지표 (KPI)
# ---------------------------------------------------------
col1, col2, col3, col4 = st.columns(4)
corr_val = filtered_df["수면시간"].corr(filtered_df["집중도_점수"])

col1.metric("최종 분석 표본 수", f"{len(filtered_df)}명")
col2.metric("평균 수면 시간", f"{filtered_df['수면시간'].mean():.2f}시간")
col3.metric("평균 집중도 (5점 만점)", f"{filtered_df['집중도_점수'].mean():.2f}점")
col4.metric("수면시간-집중도 상관계수(r)", f"{corr_val:.3f}")

st.divider()

# ---------------------------------------------------------
# 메인 탭 구성
# ---------------------------------------------------------
tab1, tab2, tab3 = st.tabs(["📊 데이터 탐색 및 시각화", "🤖 10단계 회귀 분석 과정", "🎯 나만의 집중력 예측기"])

with tab1:
    st.subheader("1. 수면 시간과 집중도의 관계 (산점도 및 추세선)")
    fig_scatter = px.scatter(
        filtered_df,
        x="수면시간",
        y="집중도_점수",
        color="취침시각",
        size="수면의질_점수",
        trendline="ols",
        hover_data=["수면의질", "스마트폰", "졸은교시"],
        labels={"수면시간": "평일 평균 수면 시간(시간)", "집중도_점수": "학업 집중도(1~5점)"},
        title="수면 시간 vs 학업 집중도 (점 크기: 수면의 질)"
    )
    st.plotly_chart(fig_scatter, use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("2. 취침 시각별 평균 집중도")
        bed_order = ["11시 이전", "11시~12시", "새벽 12시 ~ 새벽 1시", "새벽 1시 ~ 새벽 2시", "새벽 2시 이후"]
        bed_grouped = filtered_df.groupby("취침시각", as_index=False)["집중도_점수"].mean()
        fig_bed = px.bar(
            bed_grouped, x="취침시각", y="집중도_점수",
            category_orders={"취침시각": bed_order},
            labels={"집중도_점수": "평균 집중도(점)"},
            color="집중도_점수", color_continuous_scale="Blues"
        )
        st.plotly_chart(fig_bed, use_container_width=True)

    with c2:
        st.subheader("3. 취침 전 스마트폰 사용별 수면의 질")
        phone_order = ["사용 안함", "15분 이내", "15분 ~30분", "30~1시간", "1시간 이상"]
        phone_grouped = filtered_df.groupby("스마트폰", as_index=False)["수면의질_점수"].mean()
        fig_phone = px.bar(
            phone_grouped, x="스마트폰", y="수면의질_점수",
            category_orders={"스마트폰": phone_order},
            labels={"수면의질_점수": "평균 수면의 질(점)"},
            color="수면의질_점수", color_continuous_scale="Teal"
        )
        st.plotly_chart(fig_phone, use_container_width=True)

    with st.expander("📋 수집 및 전처리 완료된 데이터 보기"):
        display_cols = ["수면시간", "취침시각", "수면의질", "집중도", "졸은교시", "스마트폰"]
        st.dataframe(filtered_df[display_cols], use_container_width=True)

with tab2:
    st.subheader("🔬 10단계 머신러닝 회귀 분석 리포트")
    
    # 2. 변수 선택 (카페인 제외, 4개 핵심 독립변수 사용)
    features = ["수면시간", "취침시각_점수", "수면의질_점수", "스마트폰_점수"]
    X = df[features]
    y = df["집중도_점수"]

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
        results.append({
            "모델명": name,
            "RMSE (오차)": round(rmse, 4),
            "MAE (평균절대오차)": round(mae, 4),
            "R² (설명력)": round(r2, 4)
        })
        trained_models[name] = model

    res_df = pd.DataFrame(results)

    st.markdown("#### ① 기준선 및 후보 모델 성능 비교 (단계 5 ~ 8)")
    st.dataframe(res_df, use_container_width=True)
    st.caption("※ RMSE와 MAE는 낮을수록 예측이 정확함을 의미하며, 기준선 모델보다 오차가 낮아야 유의미한 학습이 이루어진 것입니다.")

    # 9. 해석: 다중 선형 회귀 계수 시각화
    st.markdown("#### ② 변수별 영향력 해석 (단계 9: 표준화 회귀 계수)")
    lr_model = trained_models["다중 선형 회귀 (Linear Regression)"]
    coef_df = pd.DataFrame({
        "변수": ["수면 시간", "늦은 취침 시각", "수면의 질", "스마트폰 사용 시간"],
        "회귀 계수(영향력)": lr_model.coef_
    }).sort_values(by="회귀 계수(영향력)", ascending=True)

    fig_coef = px.bar(
        coef_df, x="회귀 계수(영향력)", y="변수", orientation="h",
        color="회귀 계수(영향력)", color_continuous_scale="RdBu",
        title="각 변수가 집중도 점수에 미치는 영향력 (+는 긍정적, -는 부정적 영향)"
    )
    st.plotly
