import streamlit as st
import pandas as pd
import plotly.express as px

from data_provider import download_market_data
from engine import (
    prepare_features,
    walk_forward_test,
    calculate_correlations,
    latest_signal,
)

st.set_page_config(
    page_title="EGX Global Intelligence Lab",
    page_icon="📊",
    layout="wide",
)

st.title("EGX Global Intelligence Lab")
st.caption("محرك مستقل لتحليل تأثير الأسواق العالمية على البورصة المصرية")

st.warning(
    "النظام تجريبي للبحث والتحليل، وليس توصية شراء أو بيع."
)

with st.sidebar:
    st.header("الإعدادات")

    period = st.selectbox(
        "الفترة التاريخية",
        ["1y", "2y", "5y", "10y"],
        index=2,
    )

    min_train = st.number_input(
        "الحد الأدنى لفترة التدريب",
        min_value=60,
        max_value=500,
        value=120,
        step=10,
    )

    uploaded_file = st.file_uploader(
        "أو ارفع ملف CSV للأسعار",
        type=["csv"],
    )

    run = st.button(
        "تحميل البيانات وتشغيل التحليل",
        type="primary",
        use_container_width=True,
    )

if run:
    with st.spinner("جاري تحميل البيانات وتحليل الأسواق..."):
        if uploaded_file:
            prices = pd.read_csv(
                uploaded_file,
                index_col=0,
                parse_dates=True,
            )
        else:
            prices = download_market_data(period)

        if prices.empty:
            st.error("لم يتم العثور على بيانات.")
            st.stop()

        if "EGX30" not in prices.columns:
            st.error(
                "بيانات EGX30 غير متاحة. تأكد من رمز المؤشر "
                "أو ارفع ملف CSV يحتوي على عمود EGX30."
            )
            st.stop()

        prices = prices.apply(pd.to_numeric, errors="coerce")
        prices = prices.sort_index()

        dataset = prepare_features(prices)

        if len(dataset) <= min_train:
            st.error(
                f"البيانات غير كافية. المتاح {len(dataset)} صف، "
                f"والمطلوب أكثر من {min_train}."
            )
            st.stop()

        results, metrics = walk_forward_test(
            dataset,
            min_train=int(min_train),
        )

        signal = latest_signal(
            dataset,
            min_train=int(min_train),
        )

        correlations = calculate_correlations(prices)

    st.success("تم تشغيل التحليل.")

    st.subheader("التوقع الحالي")

    if signal:
        c1, c2, c3 = st.columns(3)

        c1.metric(
            "احتمال الصعود",
            f"{signal['probability_up']:.1%}",
        )

        c2.metric(
            "احتمال الهبوط",
            f"{signal['probability_down']:.1%}",
        )

        c3.metric(
            "الإشارة",
            signal["signal"],
        )

    st.subheader("اختبار النموذج التاريخي")

    if metrics:
        c1, c2, c3, c4 = st.columns(4)

        c1.metric("Accuracy", f"{metrics['Accuracy']:.1%}")
        c2.metric(
            "Balanced Accuracy",
            f"{metrics['Balanced Accuracy']:.1%}",
        )
        c3.metric("Brier Score", f"{metrics['Brier Score']:.3f}")
        c4.metric("عدد الاختبارات", metrics["Samples"])

        st.caption(
            "النتائج تاريخية وليست ضماناً لدقة التوقعات المستقبلية."
        )

    st.subheader("ارتباط الأسواق العالمية بالبورصة المصرية")

    st.dataframe(
        correlations.style.format("{:.2f}"),
        use_container_width=True,
    )

    st.subheader("الأسعار التاريخية")

    selected = st.multiselect(
        "اختار المؤشرات",
        list(prices.columns),
        default=[
            col for col in ["EGX30", "S&P 500", "VIX", "Gold"]
            if col in prices.columns
        ],
    )

    if selected:
        chart = px.line(
            prices[selected],
            title="الأسعار التاريخية",
        )
        st.plotly_chart(chart, use_container_width=True)

    st.subheader("نتائج الاختبار")

    st.dataframe(results, use_container_width=True)

    st.download_button(
        "تحميل نتائج الاختبار CSV",
        results.to_csv(index=False).encode("utf-8-sig"),
        file_name="egx_global_backtest.csv",
        mime="text/csv",
    )

    st.download_button(
        "تحميل الأسعار CSV",
        prices.to_csv().encode("utf-8-sig"),
        file_name="market_prices.csv",
        mime="text/csv",
    )

else:
    st.info(
        "اضغط على زر تحميل البيانات وتشغيل التحليل لبدء التجربة."
    )

    st.markdown("""
    **المؤشرات التي يستهدفها المشروع:**

    - EGX30
    - S&P 500
    - Nasdaq 100 Futures
    - VIX
    - DXY
    - Brent Oil
    - Gold
    - USD/EGP
    - Saudi Tadawul
    - Bitcoin
    - Ethereum
    - US 10Y Yield
    """)
