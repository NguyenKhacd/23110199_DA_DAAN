import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import os
from sklearn.ensemble import RandomForestClassifier
from sklearn.cluster import KMeans

# 1. CẤU HÌNH TRANG & THEME
st.set_page_config(page_title="Steam Analysis Pro", layout="wide", page_icon="🎮")

# Dark Theme cho Plotly để đồng bộ với Streamlit Dark Mode
import plotly.io as pio
pio.templates.default = "plotly_dark"

# Màu sắc tùy chỉnh để WOW user
COLOR_SUCCESS = "#00FF7F" # Spring Green
COLOR_FAIL = "#FF4500" # Orange Red
COLOR_NEUTRAL = "#1E90FF" # Dodger Blue
COLOR_DISCRETE_SUCCESS = {1: COLOR_SUCCESS, 0: COLOR_FAIL}

@st.cache_data
def load_data():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    possible_paths = [
        os.path.join(base_dir, "../Data/Data_Preprocessing_ver02.csv"),
        os.path.join(base_dir, "Data/Data_Preprocessing_ver02.csv"),
        os.path.join(base_dir, "Data_Preprocessing_ver02.csv"),
    ]
    for path in possible_paths:
        if os.path.exists(path):
            df = pd.read_csv(path)
            # Feature Engineering nhanh cho Dashboard
            df["type"] = df["price"].apply(lambda x: "Free" if x == 0 else "Paid")
            df["publish_type"] = np.where(df["developer"] == df["publisher"], "Indie", "Backed")
            # Tạo discount tier
            bins = [-1, 0, 25, 50, 75, 100]
            labels = ["No Discount", "1-25%", "26-50%", "51-75%", "76-100%"]
            df['discount_tier'] = pd.cut(df['discount'], bins=bins, labels=labels)
            return df
    raise FileNotFoundError("Không tìm thấy file dữ liệu.")

try:
    df = load_data()
except Exception as e:
    st.error(f"❌ Lỗi: {e}")
    st.stop()

# 3. SIDEBAR
st.sidebar.image("https://upload.wikimedia.org/wikipedia/commons/8/83/Steam_icon_logo.svg", width=150)
st.sidebar.title("🎮 Lọc Dữ Liệu")
genre_list = ["Tất cả"] + sorted(df["primary_genre"].dropna().unique().tolist())
selected_genre = st.sidebar.selectbox("Lọc theo Thể loại chính:", genre_list)

df_plot = df if selected_genre == "Tất cả" else df[df["primary_genre"] == selected_genre]

# 4. THÂN TRANG
st.markdown("<h1 style='text-align: center; color: #00FF7F;'>🚀 STEAM STRATEGIC INSIGHTS DASHBOARD</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align: center; color: #95a5a6;'>Phân tích chuyên sâu thị trường Game toàn cầu để đưa ra quyết định kinh doanh đột phá.</p>", unsafe_allow_html=True)

# KPI nhanh
st.markdown("### 🏆 **Global Metrics**")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Tổng số Game", f"{len(df_plot):,}")
c2.metric("Tỷ lệ Thành công", f"{(df_plot['is_success'].mean() * 100):.1f}%")
c3.metric("Doanh thu TB", f"${df_plot['estimated_revenue'].mean():,.0f}")
c4.metric("Người chơi TB (CCU)", f"{int(df_plot['ccu'].mean()):,}")

st.divider()

tab_market, tab_finance, tab_dev, tab_player, tab_ai = st.tabs([
    "📈 Thị trường & Thể loại", 
    "💰 Tài chính & Giá", 
    "🏢 Nhà phát hành & Studio", 
    "🕹️ Hành vi & Hài lòng", 
    "🤖 AI & Dự đoán"
])

with tab_market:
    st.markdown("### Phân tích Tổng quan Thị trường Game")
    
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Phân bổ Game Thành công")
        fig1 = px.pie(df_plot, names="is_success", color="is_success", color_discrete_map=COLOR_DISCRETE_SUCCESS, hole=0.5)
        fig1.update_traces(textposition='inside', textinfo='percent+label')
        st.plotly_chart(fig1, use_container_width=True)
        st.info("💡 **Insight:** Trực quan hóa tỷ lệ sống sót của các con game trên nền tảng Steam cạnh tranh khốc liệt.")
        
    with col2:
        st.subheader("Top 10 Thể loại Thành công Nhất")
        top_genre = df.groupby("primary_genre")["is_success"].mean().sort_values(ascending=False).head(10).reset_index()
        fig2 = px.bar(top_genre, x="is_success", y="primary_genre", orientation="h", color="is_success", color_continuous_scale="Greens")
        fig2.update_layout(yaxis={'categoryorder':'total ascending'})
        st.plotly_chart(fig2, use_container_width=True)
        
    st.divider()
    col3, col4 = st.columns([1.5, 1])
    with col3:
        st.subheader("Ma trận Tương quan (Correlation Heatmap)")
        cols_for_corr = ['price', 'discount', 'ccu', 'owners_num', 'is_success', 'positive_ratio', 'estimated_revenue', 'num_languages', 'num_tags']
        corr = df_plot[cols_for_corr].corr()
        fig_corr = px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r", aspect="auto")
        st.plotly_chart(fig_corr, use_container_width=True)
    with col4:
        st.subheader("Bao phủ Đa Ngôn Ngữ")
        fig_lang = px.histogram(df_plot, x="num_languages", color="is_success", nbins=30, barmode="overlay", color_discrete_map=COLOR_DISCRETE_SUCCESS, opacity=0.7)
        st.plotly_chart(fig_lang, use_container_width=True)
        st.info("💡 **Insight:** Top các tựa game thành công thường hỗ trợ rất đa dạng ngôn ngữ, từ đó lôi kéo tệp khách hàng quốc tế.")


with tab_finance:
    st.markdown("### Phân tích Chiến lược Giá & Doanh thu")
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Mô hình Kinh doanh: Free vs Paid (Theo CCU)")
        fig3 = px.box(df_plot, x="type", y="ccu", log_y=True, color="type", color_discrete_map={"Free": COLOR_NEUTRAL, "Paid": COLOR_FAIL})
        st.plotly_chart(fig3, use_container_width=True)
        
    with c2:
        st.subheader("Tương quan Giá bán và Doanh thu")
        fig4 = px.scatter(df_plot[df_plot["price"]<100], x="price", y="estimated_revenue", color="is_success", log_y=True, color_discrete_map=COLOR_DISCRETE_SUCCESS)
        st.plotly_chart(fig4, use_container_width=True)
        
    st.divider()
    st.subheader("Hiệu quả của Chiến dịch Giảm giá (Discount)")
    col_d1, col_d2 = st.columns(2)
    with col_d1:
        fig_d1 = px.box(df_plot.dropna(subset=['discount_tier']), x="discount_tier", y="ccu", log_y=True, color="discount_tier", color_discrete_sequence=px.colors.sequential.Plasma)
        fig_d1.update_layout(title="Lượng người chơi (CCU) theo Mức Giảm")
        st.plotly_chart(fig_d1, use_container_width=True)
    with col_d2:
        fig_d2 = px.box(df_plot.dropna(subset=['discount_tier']), x="discount_tier", y="estimated_revenue", log_y=True, color="discount_tier", color_discrete_sequence=px.colors.sequential.Plasma)
        fig_d2.update_layout(title="Doanh thu mang lại theo Mức Giảm")
        st.plotly_chart(fig_d2, use_container_width=True)


with tab_dev:
    st.markdown("### Sức mạnh & Quyền lực của NPH (Publisher monopoly)")

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("📊 Tỷ lệ Thành công: Indie vs Có Nhà phát hành")
        success_by_type = df_plot.groupby("publish_type")["is_success"].mean().reset_index()
        success_by_type["Tỷ lệ Thành công (%)"] = (success_by_type["is_success"] * 100).round(2)
        success_by_type["Nhóm"] = success_by_type["publish_type"].map({"Indie": "Tự phát hành (Indie)", "Backed": "Có Nhà phát hành"})
        fig_bar_pub = px.bar(
            success_by_type,
            x="Nhóm", y="Tỷ lệ Thành công (%)",
            color="Nhóm",
            color_discrete_map={"Tự phát hành (Indie)": "#e67e73", "Có Nhà phát hành": "#6abf88"},
            text="Tỷ lệ Thành công (%)",
        )
        fig_bar_pub.update_traces(texttemplate='%{text:.1f}%', textposition='outside')
        fig_bar_pub.update_layout(showlegend=False, yaxis_title="Tỷ lệ Thành công (%)", xaxis_title="")
        st.plotly_chart(fig_bar_pub, use_container_width=True)
        st.info("💡 Game có Nhà phát hành riêng lẻ (Backed) có tỷ lệ thành công cao hơn nhờ sức mạnh marketing và phân phối.")

    with col2:
        st.subheader("📦 Phân phối Doanh thu: Indie vs Có Nhà phát hành")
        df_pub_box = df_plot[df_plot["estimated_revenue"] > 0].copy()
        df_pub_box["Nhóm"] = df_pub_box["publish_type"].map({"Indie": "Tự phát hành (Indie)", "Backed": "Có Nhà phát hành"})
        fig_box_pub = px.box(
            df_pub_box, x="Nhóm", y="estimated_revenue",
            color="Nhóm",
            log_y=True,
            color_discrete_map={"Tự phát hành (Indie)": "#e67e73", "Có Nhà phát hành": "#6abf88"},
            points=False,
        )
        fig_box_pub.update_layout(showlegend=False, yaxis_title="Doanh thu ước tính ($, Log Scale)", xaxis_title="")
        st.plotly_chart(fig_box_pub, use_container_width=True)
        st.info("💡 Phân phối doanh thu của Backed studio trải rộng hơn nhiều — dễ tạo ra các Mega-hit, nhưng cũng có thể thất bại nặng.")

    st.divider()
    st.subheader("🏆 Top 15 NPH Tối cao (Đánh đổi Chất lượng & Số lượng)")
    top_pub = df_plot.groupby("publisher").agg(
        Total_Revenue=('estimated_revenue', 'sum'),
        Game_Count=('name', 'count')
    ).sort_values(by='Total_Revenue', ascending=False).head(15).reset_index()

    fig6 = go.Figure()
    fig6.add_trace(go.Bar(x=top_pub["publisher"], y=top_pub["Total_Revenue"], name="Doanh thu ($)", marker_color="#3498db", yaxis="y1"))
    fig6.add_trace(go.Scatter(x=top_pub["publisher"], y=top_pub["Game_Count"], name="Số lượng Game", mode='lines+markers', line=dict(color=COLOR_SUCCESS, width=3), marker=dict(size=10), yaxis="y2"))
    
    fig6.update_layout(
        yaxis=dict(title="Doanh thu ($)"),
        yaxis2=dict(title="Số lượng Game", overlaying="y", side="right"),
        legend=dict(x=0.01, y=1.05, orientation="h")
    )
    st.plotly_chart(fig6, use_container_width=True)


with tab_player:
    st.markdown("### Hành vi người chơi & Sự gắn kết")
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Độ hài lòng (Positive Ratio) vs Thành công")
        fig8 = px.violin(df_plot, x="is_success", y="positive_ratio", color="is_success", box=True, color_discrete_map=COLOR_DISCRETE_SUCCESS)
        st.plotly_chart(fig8, use_container_width=True)
    with col2:
        st.subheader("Hành vi Cày cuốc: 2 Tuần qua vs Trọn đời")
        # Lấy mẫu để biểu đồ đỡ giật lag
        df_filtered = df_plot[(df_plot["median_forever"] > 0) & (df_plot["median_2weeks"] > 0)]
        df_sample = df_filtered.sample(min(2000, len(df_filtered)), random_state=42)
        fig7 = px.scatter(df_sample, x="median_2weeks", y="median_forever", color="is_success", log_x=True, log_y=True, opacity=0.6, color_discrete_map=COLOR_DISCRETE_SUCCESS)
        st.plotly_chart(fig7, use_container_width=True)


with tab_ai:
    st.markdown("### 🤖 Trí tuệ Nhân tạo & Dự đoán")
    
    c_a, c_b = st.columns([1, 1.5])
    
    with c_a:
        st.subheader("Trọng số Quyết định (Feature Importance)")
        st.markdown("Trích xuất trực tiếp từ `Random Forest Classifier` đã huấn luyện trên dữ liệu thật.")
        # Placeholder — sẽ được render sau khi model train xong bên dưới
        feat_imp_placeholder = st.empty()
        
    with c_b:
        st.subheader("Phân Cụm Thị Trường K-Means (Live Cluster Map)")
        st.markdown("Chạy K-Means K=3 để nhóm các Game theo **Giá bán** và **Số lượng Ngôn ngữ** phân phối.")
        with st.spinner("Đang chạy K-Means K=3..."):
            features_for_kmeans = df_plot[['price', 'num_languages']].dropna()
            if len(features_for_kmeans) > 3000:
                sample_df = features_for_kmeans.sample(n=3000, random_state=42)
            else:
                sample_df = features_for_kmeans.copy()
                
            if len(sample_df) > 3:
                kmeans_model = KMeans(n_clusters=3, random_state=42, n_init=10)
                sample_df['Vùng Định vị'] = kmeans_model.fit_predict(sample_df).astype(str)
                
                # Cập nhật tên label
                cluster_names = {'0': "Tầm Trung", '1': "AAA Cao Cấp", '2': "Indie Giá Rẻ"}
                sample_df['Vùng Định vị'] = sample_df['Vùng Định vị'].map(lambda x: cluster_names.get(x, x))
                
                fig_km = px.scatter(sample_df, x="price", y="num_languages", color="Vùng Định vị", opacity=0.8, color_discrete_sequence=px.colors.qualitative.Pastel)
                fig_km.update_layout(xaxis_title="Giá bán ($)", yaxis_title="Số ngôn ngữ hỗ trợ")
                st.plotly_chart(fig_km, use_container_width=True)
            else:
                st.warning("Không đủ dữ liệu để mô hình hóa!")

    # ========================
    # PHẦN DEMO DỰ ĐOÁN MỚI
    # ========================
    st.divider()
    st.markdown("## 🎮 Demo: Dự đoán Khả năng Thành công của Game")
    st.markdown("> Nhập thông tin game **trước khi phát hành** để mô hình AI dự đoán xác suất thành công (>= 200k owners).")



    # --- Huấn luyện nhanh model (cache để không train lại mỗi lần) ---
    @st.cache_resource
    def train_prediction_model(data_hash):
        from sklearn.model_selection import train_test_split
        from sklearn.preprocessing import StandardScaler, OneHotEncoder
        from sklearn.compose import ColumnTransformer

        clf_features_num = ['price', 'discount', 'num_languages', 'num_tags', 'name_length', 'dev_experience']
        clf_features_cat = ['primary_genre', 'publish_type', 'price_category']

        _df = df.copy()
        _df['publish_type'] = np.where(_df['developer'] == _df['publisher'], 'Indie', 'Backed')
        dev_counts = _df['developer'].value_counts().to_dict()
        _df['dev_experience'] = _df['developer'].map(dev_counts)

        def categorize_price(p):
            if p == 0: return 'Free'
            elif p < 10: return 'Cheap'
            elif p <= 30: return 'Mid-range'
            else: return 'AAA_Price'

        _df['price_category'] = _df['price'].apply(categorize_price)
        _df['name_length'] = _df['name'].astype(str).apply(len)

        _df = _df.dropna(subset=clf_features_num + clf_features_cat + ['is_success'])

        X = _df[clf_features_num + clf_features_cat]
        y = _df['is_success']

        preprocessor = ColumnTransformer(transformers=[
            ('num', StandardScaler(), clf_features_num),
            ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), clf_features_cat)
        ])

        X_train, _, y_train, _ = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

        X_train_proc = preprocessor.fit_transform(X_train)
        model = RandomForestClassifier(n_estimators=100, max_depth=15, random_state=42, class_weight='balanced', n_jobs=-1)
        model.fit(X_train_proc, y_train)

        genres = sorted(_df['primary_genre'].dropna().unique().tolist())
        return model, preprocessor, genres

    with st.spinner("⚙️ Đang chuẩn bị mô hình dự đoán..."):
        try:
            _model, _preprocessor, _genres = train_prediction_model(len(df))
            model_ready = True

            # ── Lấy Feature Importance thật từ model ──────────────────────────
            num_features = _preprocessor.named_transformers_['num'].feature_names_in_.tolist()
            cat_features = _preprocessor.named_transformers_['cat'].get_feature_names_out().tolist()
            all_feature_names = num_features + cat_features

            feat_imp_real = pd.DataFrame({
                "Feature": all_feature_names,
                "Importance": _model.feature_importances_
            })
            feat_imp_top10 = feat_imp_real.nlargest(10, "Importance").sort_values("Importance", ascending=True)

            fig_imp = px.bar(
                feat_imp_top10, x="Importance", y="Feature",
                orientation='h',
                color="Importance",
                color_continuous_scale="magma"
            )
            fig_imp.update_layout(yaxis_title="", coloraxis_showscale=False)

            # Render vào placeholder đã tạo sẵn bên trên
            with feat_imp_placeholder.container():
                st.plotly_chart(fig_imp, use_container_width=True)
                top1 = feat_imp_top10.iloc[-1]["Feature"]
                st.info(f"💡 **Insight AI:** Theo model Random Forest thực tế, **{top1}** là yếu tố quan trọng nhất dự đoán khả năng thành công của game.")
            # ─────────────────────────────────────────────────────────────────

        except Exception as e:
            st.error(f"❌ Không thể huấn luyện mô hình: {e}")
            model_ready = False

    if model_ready:
        col_form1, col_form2, col_result = st.columns([1, 1, 1])

        with col_form1:
            st.markdown("#### 📋 Thông tin cơ bản")
            game_name = st.text_input("Tên Game", value="My Awesome Game", key="pred_name")
            game_price = st.number_input("Giá bán ($)", min_value=0.0, max_value=200.0, value=9.99, step=0.01, key="pred_price")
            game_discount = st.slider("Giảm giá ra mắt (%)", 0, 100, 0, key="pred_discount")
            game_languages = st.number_input("Số lượng ngôn ngữ hỗ trợ", min_value=1, max_value=50, value=5, key="pred_lang")

        with col_form2:
            st.markdown("#### 🏷️ Phân loại & Studio")
            game_genre = st.selectbox("Thể loại chính", options=_genres, key="pred_genre")
            game_tags = st.number_input("Số lượng tags trên Steam", min_value=1, max_value=50, value=15, key="pred_tags")
            studio_type = st.radio("Loại Studio", ["Indie (tự phát hành)", "Backed (có publisher lớn)"], key="pred_studio")
            dev_exp = st.number_input("Số game trước đây của nhà phát triển", min_value=1, max_value=200, value=1, key="pred_exp")

        publish_type_val = "Indie" if "Indie" in studio_type else "Backed"

        def get_price_category(p):
            if p == 0: return 'Free'
            elif p < 10: return 'Cheap'
            elif p <= 30: return 'Mid-range'
            else: return 'AAA_Price'

        name_length_val = len(game_name)
        price_cat_val = get_price_category(game_price)

        input_data = {
            'price': [float(game_price)],
            'discount': [float(game_discount)],
            'num_languages': [int(game_languages)],
            'num_tags': [int(game_tags)],
            'name_length': [name_length_val],
            'dev_experience': [int(dev_exp)],
            'primary_genre': [game_genre],
            'publish_type': [publish_type_val],
            'price_category': [price_cat_val],
        }
        input_df = pd.DataFrame(input_data)

        X_input = _preprocessor.transform(input_df)
        prob = _model.predict_proba(X_input)[0][1]
        pred_label = "✅ THÀNH CÔNG" if prob >= 0.35 else "❌ CHƯA ĐỦ TIỀM NĂNG"
        pred_color = "#00FF7F" if prob >= 0.35 else "#FF4500"

        with col_result:
            st.markdown("#### 🔮 Kết quả Dự đoán")
            st.markdown(f"""
<div style="background: linear-gradient(135deg, #1a1a2e, #16213e); border-radius: 16px; padding: 24px; text-align: center; border: 2px solid {pred_color}; box-shadow: 0 0 20px {pred_color}44;">
    <div style="font-size: 2em; font-weight: bold; color: {pred_color};">{pred_label}</div>
    <div style="font-size: 1em; color: #aaa; margin-top: 8px;">Xác suất thành công</div>
    <div style="font-size: 3em; font-weight: bold; color: white; margin-top: 4px;">{prob*100:.1f}%</div>
    <div style="background: #0d0d1a; border-radius: 10px; overflow: hidden; margin-top: 16px; height: 14px;">
        <div style="width: {prob*100:.1f}%; height: 100%; background: {pred_color}; border-radius: 10px;"></div>
    </div>
    <div style="color: #888; margin-top: 12px; font-size: 0.85em;">Ngưỡng thành công: 35% xác suất | >= 200,000 owners</div>
</div>
            """, unsafe_allow_html=True)

            st.markdown("")
            if prob >= 0.5:
                st.success("🚀 Game của bạn có tiềm năng cao! Hãy tự tin phát hành.")
            elif prob >= 0.35:
                st.warning("⚠️ Có tiềm năng nhưng còn rủi ro. Tối ưu thêm trước khi ra mắt.")
            else:
                st.error("💡 Cần cải thiện nhiều hơn. Thử thêm ngôn ngữ, điều chỉnh giá hoặc tags.")

        st.markdown("---")
        st.markdown("#### 💡 Gợi ý cải thiện")
        tips = []
        if game_languages < 8:
            tips.append(f"🌍 Hỗ trợ thêm ngôn ngữ (hiện: {game_languages}, nên có >=8 để tăng độ phủ quốc tế)")
        if game_tags < 12:
            tips.append(f"🏷️ Thêm Steam tags (hiện: {game_tags}, nên có >=12 để tăng khả năng khám phá)")
        if game_price > 30:
            tips.append(f"💰 Cân nhắc giảm giá (hiện: ${game_price:.2f}, game >$30 đòi hỏi chất lượng AAA)")
        if dev_exp == 1:
            tips.append("🎯 Studio mới (1 game). Tập trung vào chất lượng để tạo uy tín lâu dài.")
        if not tips:
            tips.append("✅ Cấu hình game của bạn đã khá tốt! Tiếp tục duy trì chất lượng.")
        for tip in tips:
            st.markdown(f"- {tip}")

st.caption("🚀 Dashboard thiết kế chuyên nghiệp - Báo cáo Data Analysis Final Project 2026")
