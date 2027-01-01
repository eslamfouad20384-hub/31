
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


# ==========================================
# PAGE CONFIG
# ==========================================

st.set_page_config(
    page_title="EGX Global Intelligence Lab",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ==========================================
# STYLE
# ==========================================

st.title("EGX GLOBAL INTELLIGENCE LAB")

st.markdown(
    """
    **محرك مستقل لتحليل تأثير الأسواق العالمية على البورصة المصرية**

    تحليل ارتباط الأسواق العالمية، وقياس تأثيرها المحتمل
    على اتجاه جلسات EGX القادمة.
    """
)

st.warning(
    "النظام بحثي وتجريبي، ولا يمثل توصية استثمارية."
)


# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:

    st.header("إعدادات التحليل")

    data_source = st.radio(
        "مصدر البيانات",
        ["Yahoo Finance", "CSV"],
    )

    period = st.selectbox(
        "الفترة التاريخية",
        ["1y", "2y", "5y", "10y"],
        index=2,
    )

    min_train = st.number_input(
        "عدد جلسات التدريب الأولية",
        min_value=60,
        max_value=500,
        value=120,
        step=10,
    )

    st.divider()

    uploaded_file = None

    if data_source == "CSV":
        uploaded_file = st.file_uploader(
            "ارفع ملف الأسعار",
            type=["csv"],
        )

    run_button = st.button(
        "تشغيل التحليل",
        type="primary",
        use_container_width=True,
    )


# ==========================================
# SESSION STATE
# ==========================================

if "analysis_data" not in st.session_state:
    st.session_state.analysis_data = None

if "download_errors" not in st.session_state:
    st.session_state.download_errors = {}

if "analysis_error" not in st.session_state:
    st.session_state.analysis_error = None


# ==========================================
# DATA LOADING
# ==========================================

if run_button:

    st.session_state.analysis_data = None
    st.session_state.download_errors = {}
    st.session_state.analysis_error = None

    try:

        with st.spinner("جاري تحميل البيانات..."):

            if data_source == "Yahoo Finance":

                prices, download_errors = download_market_data(
                    period=period
                )

                st.session_state.download_errors = download_errors

            else:

                if uploaded_file is None:
                    st.error("ارفع ملف CSV أولاً.")
                    st.stop()

                prices = pd.read_csv(
                    uploaded_file,
                    index_col=0,
                    parse_dates=True,
                )

            if prices is None or prices.empty:
                st.error("لم يتم تحميل أي بيانات.")
                st.stop()

            prices.index = pd.to_datetime(prices.index)

            prices = prices.sort_index()

            prices = prices.apply(
                pd.to_numeric,
                errors="coerce",
            )

            prices = prices.replace(
                [float("inf"), float("-inf")],
                pd.NA,
            )

            prices = prices.dropna(
                axis=1,
                how="all",
            )

            if "EGX30" not in prices.columns:
                st.error(
                    "بيانات EGX30 غير موجودة.\n\n"
                    "تأكد أن ملف CSV يحتوي على عمود باسم EGX30، "
                    "أو أن Yahoo Finance أعاد بيانات المؤشر."
                )

                st.write("الأعمدة المتاحة:")
                st.write(list(prices.columns))

                st.stop()

            prices = prices.dropna(
                subset=["EGX30"]
            )

            if len(prices) < 30:
                st.error(
                    f"بيانات EGX30 غير كافية: {len(prices)} صف."
                )
                st.stop()

        # ==================================
        # DATA QUALITY
        # ==================================

        with st.spinner("فحص جودة البيانات..."):

            quality = pd.DataFrame({
                "عدد الأسعار": prices.notna().sum(),
                "أول تاريخ": [
                    prices[col].first_valid_index()
                    for col in prices.columns
                ],
                "آخر تاريخ": [
                    prices[col].last_valid_index()
                    for col in prices.columns
                ],
                "نسبة التغطية %": (
                    prices.notna().mean() * 100
                ).round(2),
            }, index=prices.columns)

        # ==================================
        # FEATURE ENGINEERING
        # ==================================

        with st.spinner("تجهيز المؤشرات والميزات..."):

            dataset = prepare_features(
                prices,
                target_name="EGX30",
            )

        if dataset.empty:
            st.error(
                "لم يتم إنشاء بيانات التحليل. "
                "راجع جودة البيانات وتواريخها."
            )
            st.stop()

        feature_columns = [
            col for col in dataset.columns
            if col != "Target"
        ]

        valid_targets = dataset["Target"].notna().sum()

        if valid_targets < int(min_train):
            st.error(
                f"عينات التدريب والاختبار غير كافية. "
                f"عدد النتائج المعروفة: {valid_targets}."
            )
            st.stop()

        # ==================================
        # WALK FORWARD
        # ==================================

        with st.spinner("تنفيذ الاختبار التاريخي..."):

            results, metrics = walk_forward_test(
                dataset,
                min_train=int(min_train),
            )

        # ==================================
        # LATEST SIGNAL
        # ==================================

        with st.spinner("حساب توقع الجلسة القادمة..."):

            signal = latest_signal(
                dataset,
                min_train=int(min_train),
            )

        # ==================================
        # CORRELATIONS
        # ==================================

        correlations = calculate_correlations(
            prices,
            target_name="EGX30",
        )

        st.session_state.analysis_data = {
            "prices": prices,
            "dataset": dataset,
            "quality": quality,
            "results": results,
            "metrics": metrics,
            "signal": signal,
            "correlations": correlations,
            "feature_columns": feature_columns,
        }

    except Exception as e:

        st.session_state.analysis_error = str(e)


# ==========================================
# DISPLAY ERRORS
# ==========================================

if st.session_state.analysis_error:

    st.error("حدث خطأ أثناء التحليل")

    st.code(
        st.session_state.analysis_error
    )


# ==========================================
# DISPLAY RESULTS
# ==========================================

data = st.session_state.analysis_data

if data is not None:

    prices = data["prices"]
    dataset = data["dataset"]
    quality = data["quality"]
    results = data["results"]
    metrics = data["metrics"]
    signal = data["signal"]
    correlations = data["correlations"]

    st.success("اكتمل التحليل.")

    # ======================================
    # TABS
    # ======================================

    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "التوقع الحالي",
        "الاختبار التاريخي",
        "الارتباطات",
        "جودة البيانات",
        "البيانات والأسعار",
    ])

    # ======================================
    # TAB 1
    # ======================================

    with tab1:

        st.subheader("توقع اتجاه جلسة EGX القادمة")

        if signal is None:

            st.warning(
                "لا توجد بيانات تدريب كافية لإنتاج توقع."
            )

        else:

            c1, c2, c3 = st.columns(3)

            c1.metric(
                "احتمال الصعود",
                f"{signal['probability_up']:.2%}",
            )

            c2.metric(
                "احتمال الهبوط",
                f"{signal['probability_down']:.2%}",
            )

            c3.metric(
                "إشارة النموذج",
                signal["signal"],
            )

            st.caption(
                "الاحتمالات ناتجة عن نموذج إحصائي، "
                "وليست ضماناً لاتجاه الجلسة."
            )

        st.divider()

        st.subheader("ملخص البيانات")

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "عدد جلسات EGX30",
            len(prices),
        )

        c2.metric(
            "عدد المؤشرات المحملة",
            len(prices.columns),
        )

        c3.metric(
            "عدد الميزات",
            len(data["feature_columns"]),
        )

        st.write(
            f"آخر تاريخ متاح في البيانات: "
            f"{prices.index.max().date()}"
        )

    # ======================================
    # TAB 2
    # ======================================

    with tab2:

        st.subheader("اختبار Walk Forward")

        if not metrics or results.empty:

            st.warning(
                "لا توجد نتائج اختبار كافية."
            )

        else:

            c1, c2, c3, c4 = st.columns(4)

            c1.metric(
                "Accuracy",
                f"{metrics['Accuracy']:.2%}",
            )

            c2.metric(
                "Balanced Accuracy",
                f"{metrics['Balanced Accuracy']:.2%}",
            )

            c3.metric(
                "Brier Score",
                f"{metrics['Brier Score']:.4f}",
            )

            c4.metric(
                "عدد الاختبارات",
                metrics["Samples"],
            )

            st.caption(
                "Accuracy: نسبة التوقعات الصحيحة. "
                "Balanced Accuracy: متوسط أداء تصنيف الصعود والهبوط. "
                "Brier Score: كلما قل كان أفضل."
            )

            st.subheader("نتائج التوقعات التاريخية")

            st.dataframe(
                results.tail(100),
                use_container_width=True,
                hide_index=True,
            )

            st.download_button(
                "تحميل نتائج الاختبار CSV",
                data=results.to_csv(
                    index=False
                ).encode("utf-8-sig"),
                file_name="egx_walk_forward_results.csv",
                mime="text/csv",
            )

    # ======================================
    # TAB 3
    # ======================================

    with tab3:

        st.subheader(
            "ارتباط الأسواق العالمية بالبورصة المصرية"
        )

        st.caption(
            "القيم تتراوح بين -1 و+1. "
            "القيمة الموجبة تعني ارتباطاً طردياً، "
            "والسالبة تعني ارتباطاً عكسياً."
        )

        if correlations.empty:

            st.warning("لا توجد بيانات ارتباط متاحة.")

        else:

            st.dataframe(
                correlations.style.format("{:.3f}"),
                use_container_width=True,
            )

            if 60 in correlations.columns:

                chart_data = correlations[60].dropna()

                if not chart_data.empty:

                    chart = px.bar(
                        x=chart_data.index,
                        y=chart_data.values,
                        labels={
                            "x": "المؤشر",
                            "y": "معامل الارتباط",
                        },
                        title="ارتباط 60 جلسة",
                    )

                    st.plotly_chart(
                        chart,
                        use_container_width=True,
                    )

        st.info(
            "الارتباط لا يعني السببية، وقد يتغير مع ظروف السوق."
        )

    # ======================================
    # TAB 4
    # ======================================

    with tab4:

        st.subheader("فحص جودة البيانات")

        st.dataframe(
            quality,
            use_container_width=True,
        )

        st.write(
            "عدد صفوف مجموعة التحليل:",
            len(dataset),
        )

        st.write(
            "عدد أهداف الجلسة التالية المعروفة:",
            int(dataset["Target"].notna().sum()),
        )

        st.write(
            "عدد صفوف التوقع بدون نتيجة مستقبلية:",
            int(dataset["Target"].isna().sum()),
        )

        st.subheader("المؤشرات التي لم يتم تحميلها")

        errors = st.session_state.download_errors

        if errors:

            for name, error in errors.items():

                st.error(
                    f"{name}: {error}"
                )

        else:

            st.success(
                "لم يتم تسجيل أخطاء تحميل."
            )

    # ======================================
    # TAB 5
    # ======================================

    with tab5:

        st.subheader("الأسعار التاريخية")

        selected = st.multiselect(
            "اختر المؤشرات لعرضها",
            options=list(prices.columns),
            default=[
                col for col in [
                    "EGX30",
                    "S&P 500",
                    "VIX",
                    "Gold",
                    "Brent Oil",
                ]
                if col in prices.columns
            ],
        )

        if selected:

            chart = px.line(
                prices[selected],
                title="الأسعار التاريخية",
            )

            st.plotly_chart(
                chart,
                use_container_width=True,
            )

        st.subheader("جدول الأسعار")

        st.dataframe(
            prices.tail(100),
            use_container_width=True,
        )

        st.download_button(
            "تحميل الأسعار CSV",
            data=prices.to_csv().encode("utf-8-sig"),
            file_name="egx_global_market_prices.csv",
            mime="text/csv",
        )

else:

    st.info(
        "اضغط على تشغيل التحليل لبدء تحميل البيانات."
    )

    st.markdown("""
    ### المؤشرات المستهدفة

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

st.divider()

st.caption(
    "EGX GLOBAL INTELLIGENCE LAB | "
    "Independent Research Engine"
)
