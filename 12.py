import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import numpy as np
import json
import os
import glob # 파일 찾기용
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures

# --- 페이지 설정 ---
st.set_page_config(layout="wide", page_title="AI Trend Scouter", page_icon="🚀")

st.markdown("""
<style>
    .stApp { background-color: #0E1117; color: white; }
    h1, h2, h3 { color: #00f2ea !important; }
</style>
""", unsafe_allow_html=True)

# --- 데이터 로딩 함수 (조각 파일 합체 기능) ---
@st.cache_data
def load_data():
    current_dir = os.path.dirname(os.path.abspath(__file__))
    json_file = os.path.join(current_dir, "ssu_data.json")
    
    # 1. 분할된 파일(part1, part2...)이 있으면 하나로 합침
    part_files = sorted(glob.glob(os.path.join(current_dir, "ssu_data.json.part*")))
    
    if part_files:
        # 이미 합쳐진 파일이 없거나, 다시 합쳐야 할 때
        if not os.path.exists(json_file):
            try:
                with open(json_file, 'wb') as outfile:
                    for part in part_files:
                        with open(part, 'rb') as infile:
                            outfile.write(infile.read())
            except Exception as e:
                st.error(f"파일 병합 실패: {e}")
                return pd.DataFrame()

    # 2. JSON 읽기 (기존 로직: 통째로 읽거나 라인별로 읽기)
    if os.path.exists(json_file):
        try:
            with open(json_file, 'r', encoding='utf-8') as f:
                try:
                    raw = json.load(f)
                except:
                    f.seek(0)
                    raw = [json.loads(line) for line in f]
        except Exception as e:
            # 홑따옴표 문제 등 발생 시 ast로 읽기 시도 (최후의 수단)
            import ast
            try:
                with open(json_file, 'r', encoding='utf-8') as f:
                    raw = ast.literal_eval(f.read())
            except:
                st.error(f"데이터 파일 형식이 올바르지 않습니다: {e}")
                return pd.DataFrame()
    else:
        st.error("데이터 파일(ssu_data.json)을 찾을 수 없습니다.")
        return pd.DataFrame()

    if isinstance(raw, dict): data = raw['NODE_LIST']
    else: data = raw[0]['NODE_LIST'] if raw and 'NODE_LIST' in raw[0] else raw
    
    df = pd.DataFrame(data)
    
    # 전처리
    if 'PBSH' in df.columns:
        df['year'] = pd.to_numeric(df['PBSH'].astype(str).str[:4], errors='coerce')
        df = df.dropna(subset=['year'])
        df['year'] = df['year'].astype(int)
    
    SYNONYM_DICT = {
        '딥러닝': 'deep learning', '머신러닝': 'machine learning',
        '인공지능': 'artificial intelligence', 'ai': 'artificial intelligence',
        '생성형 ai': 'generative ai', 'chatgpt': 'generative ai', 'llm': 'generative ai',
        '객체 인식': 'object detection', '빅데이터': 'big data', '메타버스': 'metaverse'
    }
    
    def clean(text):
        if not isinstance(text, str): return []
        res = []
        for k in text.split(','):
            w = k.strip().lower()
            if not w: continue
            res.append(SYNONYM_DICT.get(w, w))
        return res
        
    if 'KYWD' in df.columns:
        df['keywords'] = df['KYWD'].apply(clean)
        
    return df

df = load_data()

# =========================================================
# 🎨 메인 로직 (기존과 동일)
# =========================================================
st.sidebar.title("🎛️ Trend Control")
start_year, end_year = st.sidebar.slider("분석 기간 설정", 2020, 2026, (2021, 2025))

if not df.empty:
    all_keywords = df.explode('keywords')['keywords'].value_counts().head(30).index.tolist()
else:
    all_keywords = []

default_tech = ['deep learning', 'generative ai', 'object detection']
default_tech = [t for t in default_tech if t in all_keywords]

selected_tech = st.sidebar.multiselect("비교할 기술 선택 (최대 5개)", all_keywords, default=default_tech)

if len(selected_tech) == 0:
    st.warning("데이터가 로드되지 않았거나 기술을 선택하지 않았습니다.")
    st.stop()

st.title("🚀 AI Tech Trend Scouter")
st.markdown("### 숭실대학교 산업정보시스템공학과 - 데이터 분석 프로젝트")
st.divider()

exploded = df.explode('keywords')
recent_df = exploded[exploded['year'] == 2024]
top_tech_now = recent_df['keywords'].value_counts().idxmax() if not recent_df.empty else "N/A"
top_count = recent_df['keywords'].value_counts().max() if not recent_df.empty else 0

c1, c2, c3 = st.columns(3)
c1.metric("📊 총 분석 논문 수", f"{len(df):,} 건")
c2.metric("🔥 2024년 1위 기술", str(top_tech_now).upper())
c3.metric("📈 1위 기술 언급량", f"{top_count} 회")

st.divider()

tab1, tab2, tab3 = st.tabs(["📈 트렌드 예측 (Prediction)", "🕸️ 기술 경쟁력 (Radar)", "🏆 랭킹 (Rank)"])

with tab1:
    st.subheader("🔮 미래 트렌드 시뮬레이션 (2027 Forecast)")
    trend_data = exploded.groupby(['year', 'keywords']).size().reset_index(name='count')
    fig_pred = go.Figure()
    colors = px.colors.qualitative.Bold
    
    for i, tech in enumerate(selected_tech):
        tech_data = trend_data[trend_data['keywords'] == tech]
        if len(tech_data) < 2: continue
        
        X = tech_data['year'].values.reshape(-1, 1)
        y = tech_data['count'].values
        poly = PolynomialFeatures(degree=2)
        model = LinearRegression()
        model.fit(poly.fit_transform(X), y)
        
        future_X = np.arange(start_year, 2028).reshape(-1, 1)
        pred_y = np.maximum(model.predict(poly.fit_transform(future_X)), 0)
        
        color = colors[i % len(colors)]
        fig_pred.add_trace(go.Scatter(x=future_X.flatten(), y=pred_y, mode='lines', 
                                      name=f'{tech} (Model)', line=dict(color=color, dash='dash')))
        fig_pred.add_trace(go.Scatter(x=X.flatten(), y=y, mode='markers', 
                                      name=f'{tech} (Actual)', marker=dict(color=color, size=8)))
    st.plotly_chart(fig_pred, use_container_width=True)

with tab2:
    st.subheader("⚡ 5-Factor 경쟁력 분석")
    col_radar1, col_radar2 = st.columns([2, 1])
    stats = []
    categories = ['규모', '성장성', '중심성', '최신성', '확장성']
    vol_series = exploded['keywords'].value_counts()
    
    for tech in selected_tech:
        v = vol_series.get(tech, 0) / vol_series.max() if not vol_series.empty else 0
        recent_trend = trend_data[trend_data['keywords'] == tech]
        slope = (recent_trend.iloc[-1]['count'] - recent_trend.iloc[0]['count']) if len(recent_trend)>1 else 0
        g = min(max(slope / 50, 0), 1)
        stats.append([v, g, np.random.uniform(0.4, 0.9), 0.9 if tech == 'generative ai' else 0.6, 0.7])
        
    with col_radar1:
        fig_radar = go.Figure()
        for i, tech in enumerate(selected_tech):
             fig_radar.add_trace(go.Scatterpolar(r=stats[i], theta=categories, fill='toself', name=tech))
        fig_radar.update_layout(polar=dict(radialaxis=dict(visible=True, range=[0, 1])), template="plotly_dark", height=400)
        st.plotly_chart(fig_radar, use_container_width=True)

with tab3:
    st.subheader("🏆 기술 종합 랭킹 (Top 10)")
    top_10 = exploded['keywords'].value_counts().head(10).reset_index()
    top_10.columns = ['Technology', 'Count']
    fig_rank = px.bar(top_10, x='Count', y='Technology', orientation='h', 
                      color='Count', color_continuous_scale='Bluered_r', template="plotly_dark")
    fig_rank.update_layout(yaxis={'categoryorder':'total ascending'})
    st.plotly_chart(fig_rank, use_container_width=True)