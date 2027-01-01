
import streamlit as st
import pandas as pd
import numpy as np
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
)

st.title("EGX GLOBAL INTELLIGENCE LAB")

st.caption(
    "تحليل العلاقة بين البورصة المصرية والأسواق العالمية"
)

st.warning(
    "النظام بحثي وتجريبي، وليس توصية استثمارية."
)


# ==========================================
# INVESTING CSV READER
# ==========================================

def read_investing_csv(uploaded_file):

    uploaded_file.seek(0)

    try:
        df = pd.read_csv(uploaded_file)

    except Exception:
        uploaded_file.seek(0)

        df = pd.read_csv(
            uploaded_file,
            encoding="latin1"
        )

    if df.empty:
        raise ValueError("ملف Investing.com فارغ.")

    original_columns = list(df.columns)

    normalized = {
        str(col).strip().lower().replace("\ufeff", ""): col
        for col in df.columns
    }

    date_candidates = [
        "date",
        "time",
        "التاريخ",
        "تاريخ",
    ]

    price_candidates = [
        "price",
        "close",
        "last",
        "السعر",
        "الإغلاق",
        "اغلاق",
        "آخر",
    ]

    date_col = None
    price_col = None

    for candidate in date_candidates:

        if candidate in normalized:
            date_col = normalized[candidate]
            break

    for candidate in price_candidates:

        if candidate in normalized:
            price_col = normalized[candidate]
            break

    if date_col is None:
        date_col = df.columns[0]

    if price_col is None:

        raise ValueError(
            "لم يتم العثور على عمود السعر.\n"
            f"الأعمدة الموجودة: {original_columns}"
        )

    result = pd.DataFrame()

    # ----------------------------------
    # DATE PARSING
    # ----------------------------------

    date_text = (
        df[date_col]
        .astype(str)
        .str.strip()
    )

    parsed_dates = pd.to_datetime(
        date_text,
        errors="coerce",
        dayfirst=False
    )

    missing_dates = parsed_dates.isna()

    if missing_dates.any():

        parsed_dates.loc[missing_dates] = pd.to_datetime(
            date_text.loc[missing_dates],
            errors="coerce",
            dayfirst=True
        )

    result["Date"] = parsed_dates

    # ----------------------------------
    # PRICE PARSING
    # ----------------------------------

    price_text = (
        df[price_col]
        .astype(str)
        .str.strip()
        .str.replace(",", "", regex=False)
        .str.replace(" ", "", regex=False)
        .str.replace("%", "", regex=False)
    )

    result["EGX30"] = pd.to_numeric(
        price_text,
        errors="coerce"
    )

    # ----------------------------------
    # CLEAN DATA
    # ----------------------------------

    result = result.dropna(
        subset=["Date", "EGX30"]
    )

    result = result[
        result["EGX30"] > 0
    ]

    result["Date"] = (
        result["Date"].dt.normalize()
    )

    result = result.drop_duplicates(
        subset=["Date"],
        keep="last"
    )

    result = result.sort_values("Date")

    result = result.set_index("Date")

    if len(result) < 30:

        raise ValueError(
            f"ملف EGX30 يحتوي على {len(result)} جلسة فقط.\n"
            f"الأعمدة الموجودة: {original_columns}\n"
            "مطلوب 30 جلسة على الأقل للفحص الأولي."
        )

    return result["EGX30"]


# ==========================================
# GLOBAL DATA NORMALIZATION
# ==========================================

def normalize_global_data(global_prices):

    if global_prices is None:

        raise ValueError(
            "مصدر البيانات العالمية لم يرجع أي بيانات."
        )

    if not isinstance(global_prices, pd.DataFrame):

        raise ValueError(
            "صيغة بيانات الأسواق العالمية غير صحيحة."
        )

    if global_prices.empty:

        raise ValueError(
            "بيانات الأسواق العالمية فارغة."
        )

    prices = global_prices.copy()

    prices.index = pd.to_datetime(
        prices.index,
        errors="coerce"
    )

    if prices.index.tz is not None:

        prices.index = (
            prices.index.tz_localize(None)
        )

    prices = prices[
        ~prices.index.isna()
    ]

    prices.index = prices.index.normalize()

    prices = prices[
        ~prices.index.duplicated(keep="last")
    ]

    prices = prices.sort_index()

    for col in prices.columns:

        prices[col] = pd.to_numeric(
            prices[col],
            errors="coerce"
        )

    prices = prices.replace(
        [np.inf, -np.inf],
        np.nan
    )

    return prices


# ==========================================
# MERGE EGX30 WITH GLOBAL MARKETS
# ==========================================

def merge_market_data(egx30, global_prices):

    egx = egx30.copy()

    egx.index = pd.to_datetime(
        egx.index,
        errors="coerce"
    )

    if egx.index.tz is not None:

        egx.index = (
            egx.index.tz_localize(None)
        )

    egx = egx[
        ~egx.index.isna()
    ]

    egx.index = egx.index.normalize()

    egx = pd.to_numeric(
        egx,
        errors="coerce"
    )

    egx = egx.replace(
        [np.inf, -np.inf],
        np.nan
    )

    egx = egx[
        egx > 0
    ]

    egx = egx[
        ~egx.index.duplicated(keep="last")
    ].sort_index()

    if egx.empty:

        raise ValueError(
            "لم يتم العثور على جلسات EGX30 صالحة بعد تنظيف البيانات."
        )

    global_clean = normalize_global_data(
        global_prices
    )

    prices = pd.concat(
        [
            global_clean,
            egx.rename("EGX30")
        ],
        axis=1,
        join="outer"
    )

    prices = prices.sort_index()

    prices = prices.replace(
        [np.inf, -np.inf],
        np.nan
    )

    prices = prices.dropna(
        subset=["EGX30"]
    )

    prices = prices[
        ~prices.index.duplicated(keep="last")
    ]

    return prices, egx, global_clean


# ==========================================
# CORRELATION DISPLAY HELPERS
# ==========================================

def get_correlation_sample_counts(correlations):

    if correlations is None or correlations.empty:
        return pd.DataFrame()

    sample_counts = correlations.attrs.get(
        "sample_counts",
        None
    )

    if isinstance(sample_counts, pd.DataFrame):
        return sample_counts

    return pd.DataFrame()


def format_correlation_table(correlations):

    if correlations is None or correlations.empty:
        return pd.DataFrame()

    display_data = correlations.copy()

    display_data = display_data.replace(
        [np.inf, -np.inf],
        np.nan
    )

    return display_data.style.format(
        "{:.3f}",
        na_rep="بيانات غير كافية"
    )


# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:

    st.header("إعدادات التحليل")

    period = st.selectbox(
        "الفترة التاريخية للأسواق العالمية",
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

    investing_file = st.file_uploader(
        "ارفع ملف EGX30 من Investing.com",
        type=["csv"],
        help="ارفع ملف CSV التاريخي الذي تم تنزيله من Investing.com.",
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

if "analysis_error" not in st.session_state:
    st.session_state.analysis_error = None


# ==========================================
# RUN ANALYSIS
# ==========================================

if run_button:

    st.session_state.analysis_data = None
    st.session_state.analysis_error = None

    if investing_file is None:

        st.error(
            "ارفع ملف EGX30 من Investing.com أولاً."
        )

        st.stop()

    try:

        # ----------------------------------
        # STEP 1: LOAD EGX30
        # ----------------------------------

        with st.spinner(
            "جاري قراءة بيانات EGX30 من Investing.com..."
        ):

            egx30 = read_investing_csv(
                investing_file
            )

        if egx30.empty:

            raise ValueError(
                "بيانات EGX30 غير متاحة."
            )

        # ----------------------------------
        # STEP 2: LOAD GLOBAL MARKETS
        # ----------------------------------

        with st.spinner(
            "جاري تحميل الأسواق العالمية من Yahoo Finance..."
        ):

            global_prices, download_errors = (
                download_market_data(period)
            )

        # ----------------------------------
        # STEP 3: MERGE DATA
        # ----------------------------------

        with st.spinner(
            "جاري توحيد التواريخ ودمج البيانات..."
        ):

            prices, egx_clean, global_clean = (
                merge_market_data(
                    egx30,
                    global_prices
                )
            )

        egx_valid_after_merge = int(
            prices["EGX30"].notna().sum()
        )

        st.subheader("تقرير دمج البيانات")

        d1, d2, d3, d4 = st.columns(4)

        d1.metric(
            "جلسات EGX30 الأصلية",
            len(egx30)
        )

        d2.metric(
            "جلسات EGX30 الصالحة",
            len(egx_clean)
        )

        d3.metric(
            "جلسات EGX30 بعد الدمج",
            egx_valid_after_merge
        )

        d4.metric(
            "المؤشرات العالمية",
            len(global_clean.columns)
        )

        st.write(
            "أول جلسة EGX30:",
            egx_clean.index.min().date()
        )

        st.write(
            "آخر جلسة EGX30:",
            egx_clean.index.max().date()
        )

        st.write(
            "أول جلسة بعد الدمج:",
            prices.index.min().date()
        )

        st.write(
            "آخر جلسة بعد الدمج:",
            prices.index.max().date()
        )

        if egx_valid_after_merge < 30:

            raise ValueError(
                f"عدد جلسات EGX30 بعد الدمج غير كافٍ: "
                f"{egx_valid_after_merge}.\n"
                f"عدد الجلسات الأصلية: {len(egx_clean)}"
            )

        # ----------------------------------
        # STEP 4: DATA QUALITY
        # ----------------------------------

        with st.spinner("فحص جودة البيانات..."):

            quality = pd.DataFrame({

                "عدد الأسعار": prices.notna().sum(),

                "نسبة التغطية %": (
                    prices.notna().mean() * 100
                ).round(2),

                "أول تاريخ": [
                    prices[col].first_valid_index()
                    for col in prices.columns
                ],

                "آخر تاريخ": [
                    prices[col].last_valid_index()
                    for col in prices.columns
                ],

            }, index=prices.columns)

        # ----------------------------------
        # STEP 5: FEATURES
        # ----------------------------------

        with st.spinner(
            "تجهيز بيانات النموذج..."
        ):

            dataset = prepare_features(
                prices,
                target_name="EGX30"
            )

        if dataset is None or dataset.empty:

            raise ValueError(
                "لم يتم إنشاء بيانات كافية للنموذج."
            )

        if "Target" not in dataset.columns:

            raise ValueError(
                "عمود Target غير موجود في بيانات النموذج."
            )

        valid_targets = int(
            dataset["Target"].notna().sum()
        )

        if valid_targets < int(min_train):

            raise ValueError(
                f"عدد النتائج التاريخية المعروفة {valid_targets}، "
                f"بينما الحد الأدنى للتدريب {min_train}.\n"
                "ارفع ملف EGX30 بفترة تاريخية أطول أو قلل عدد جلسات التدريب."
            )

        # ----------------------------------
        # STEP 6: WALK FORWARD
        # ----------------------------------

        with st.spinner(
            "تنفيذ الاختبار التاريخي..."
        ):

            results, metrics = walk_forward_test(
                dataset,
                min_train=int(min_train)
            )

        # ----------------------------------
        # STEP 7: LATEST SIGNAL
        # ----------------------------------

        with st.spinner(
            "حساب توقع الجلسة القادمة..."
        ):

            signal = latest_signal(
                dataset,
                min_train=int(min_train)
            )

        # ----------------------------------
        # STEP 8: CORRELATIONS
        # ----------------------------------

        with st.spinner(
            "حساب ارتباط الأسواق العالمية..."
        ):

            correlations = calculate_correlations(
                prices,
                target_name="EGX30"
            )

        # ----------------------------------
        # STEP 9: CORRELATION SAMPLE COUNTS
        # ----------------------------------

        correlation_samples = (
            get_correlation_sample_counts(
                correlations
            )
        )

        # ----------------------------------
        # SAVE RESULTS
        # ----------------------------------

        st.session_state.analysis_data = {

            "prices": prices,

            "dataset": dataset,

            "quality": quality,

            "results": results,

            "metrics": metrics,

            "signal": signal,

            "correlations": correlations,

            "correlation_samples": correlation_samples,

            "download_errors": download_errors,

            "egx_rows": len(egx_clean),

            "global_rows": len(global_clean),

        }

    except Exception as e:

        st.session_state.analysis_error = str(e)


# ==========================================
# ERROR DISPLAY
# ==========================================

if st.session_state.analysis_error:

    st.error(
        "تعذر إكمال التحليل"
    )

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

    correlation_samples = data.get(
        "correlation_samples",
        pd.DataFrame()
    )

    download_errors = data["download_errors"]

    st.success(
        "اكتمل تحميل البيانات والتحليل."
    )

    st.caption(
        "مصدر EGX30: Investing.com CSV | "
        "مصدر الأسواق العالمية: Yahoo Finance"
    )

    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "التوقع الحالي",
        "الاختبار التاريخي",
        "الارتباطات",
        "جودة البيانات",
        "الأسعار",
    ])

    # ======================================
    # TAB 1: CURRENT SIGNAL
    # ======================================

    with tab1:

        st.subheader(
            "توقع اتجاه جلسة EGX القادمة"
        )

        if signal is None:

            st.warning(
                "لا توجد بيانات تدريب كافية لإنتاج توقع."
            )

        else:

            c1, c2, c3 = st.columns(3)

            c1.metric(
                "احتمال الصعود",
                f"{signal['probability_up']:.2%}"
            )

            c2.metric(
                "احتمال الهبوط",
                f"{signal['probability_down']:.2%}"
            )

            c3.metric(
                "الإشارة",
                signal["signal"]
            )

        st.divider()

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "جلسات EGX30",
            data["egx_rows"]
        )

        c2.metric(
            "المؤشرات المتاحة",
            len(prices.columns)
        )

        c3.metric(
            "صفوف التحليل",
            len(dataset)
        )

        st.write(
            "آخر تاريخ EGX30:",
            prices.index.max().date()
        )

        st.info(
            "الاحتمالات ناتجة عن نموذج إحصائي تاريخي، "
            "ولا تمثل ضماناً لاتجاه الجلسة القادمة."
        )

    # ======================================
    # TAB 2: WALK FORWARD TEST
    # ======================================

    with tab2:

        st.subheader(
            "اختبار Walk Forward"
        )

        if (
            metrics is None
            or results is None
            or results.empty
        ):

            st.warning(
                "لا توجد نتائج اختبار كافية."
            )

        else:

            c1, c2, c3, c4 = st.columns(4)

            c1.metric(
                "Accuracy",
                f"{metrics['Accuracy']:.2%}"
            )

            c2.metric(
                "Balanced Accuracy",
                f"{metrics['Balanced Accuracy']:.2%}"
            )

            c3.metric(
                "Brier Score",
                f"{metrics['Brier Score']:.4f}"
            )

            c4.metric(
                "عدد الاختبارات",
                metrics["Samples"]
            )

            st.dataframe(
                results.tail(100),
                use_container_width=True,
                hide_index=True
            )

            st.download_button(
                "تحميل نتائج الاختبار CSV",

                results.to_csv(
                    index=False
                ).encode("utf-8-sig"),

                file_name="egx_walk_forward.csv",

                mime="text/csv"
            )

            st.caption(
                "Accuracy وBalanced Accuracy لقياس التصنيف، "
                "وBrier Score لقياس جودة الاحتمالات. "
                "كلما انخفض Brier Score كان أفضل."
            )

    # ======================================
    # TAB 3: CORRELATIONS
    # ======================================

    with tab3:

        st.subheader(
            "ارتباط الأسواق العالمية بـ EGX30"
        )

        st.caption(
            "الفترات المستخدمة: 20 و60 و120 جلسة EGX."
        )

        if correlations is None or correlations.empty:

            st.warning(
                "لا توجد بيانات ارتباط."
            )

        else:

            # ----------------------------------
            # CORRELATION TABLE
            # ----------------------------------

            st.markdown(
                "**معاملات الارتباط**"
            )

            st.dataframe(
                format_correlation_table(
                    correlations
                ),
                use_container_width=True
            )

            # ----------------------------------
            # SAMPLE COUNTS
            # ----------------------------------

            st.markdown(
                "**عدد المشاهدات المستخدمة في كل ارتباط**"
            )

            if (
                correlation_samples is not None
                and not correlation_samples.empty
            ):

                st.dataframe(
                    correlation_samples,
                    use_container_width=True
                )

            else:

                st.warning(
                    "عدد المشاهدات غير متاح. "
                    "تأكد أن engine.py يحتوي على "
                    "result.attrs['sample_counts']."
                )

            # ----------------------------------
            # CORRELATION INTERPRETATION
            # ----------------------------------

            st.markdown(
                "**قراءة معامل الارتباط**"
            )

            st.write(
                "القيمة الموجبة تعني تحركاً في نفس الاتجاه إحصائياً، "
                "والقيمة السالبة تعني تحركاً في اتجاهين متعاكسين."
            )

            st.write(
                "القيمة القريبة من الصفر تعني ضعف العلاقة الخطية "
                "في العينة المستخدمة."
            )

            st.write(
                "القيمة غير المتاحة تعني عدم استيفاء الحد الأدنى "
                "لعدد المشاهدات أو عدم وجود تباين كافٍ."
            )

            # ----------------------------------
            # 60 SESSION CHART
            # ----------------------------------

            st.divider()

            st.markdown(
                "**رسم الارتباط خلال 60 جلسة**"
            )

            if 60 in correlations.columns:

                chart_data = (
                    correlations[60]
                    .dropna()
                    .sort_values()
                )

                if not chart_data.empty:

                    chart_df = pd.DataFrame({

                        "المؤشر": chart_data.index,

                        "معامل الارتباط": chart_data.values,

                    })

                    fig = px.bar(
                        chart_df,

                        x="المؤشر",

                        y="معامل الارتباط",

                        title="الارتباط بين EGX30 والأسواق العالمية - 60 جلسة",

                        range_y=[-1, 1],

                    )

                    fig.add_hline(
                        y=0,
                        line_dash="dash",
                        annotation_text="صفر"
                    )

                    st.plotly_chart(
                        fig,
                        use_container_width=True
                    )

                else:

                    st.warning(
                        "لا توجد معاملات ارتباط صالحة للرسم خلال 60 جلسة."
                    )

            else:

                st.warning(
                    "عمود 60 جلسة غير موجود في نتائج الارتباط."
                )

            # ----------------------------------
            # DOWNLOAD CORRELATIONS
            # ----------------------------------

            st.download_button(
                "تحميل جدول الارتباطات CSV",

                correlations.to_csv().encode("utf-8-sig"),

                file_name="egx_global_correlations.csv",

                mime="text/csv"
            )

        st.info(
            "الارتباط لا يثبت السببية، وقد يتغير بمرور الوقت. "
            "كما أن محاذاة التواريخ لا تعني تطابق توقيت إغلاق الأسواق."
        )

    # ======================================
    # TAB 4: DATA QUALITY
    # ======================================

    with tab4:

        st.subheader(
            "جودة البيانات"
        )

        st.dataframe(
            quality,
            use_container_width=True
        )

        st.divider()

        st.write(
            "عدد أهداف الجلسة التالية المعروفة:",
            int(dataset["Target"].notna().sum())
        )

        st.write(
            "عدد صفوف التوقع بدون نتيجة مستقبلية:",
            int(dataset["Target"].isna().sum())
        )

        st.write(
            "عدد جلسات EGX30:",
            data["egx_rows"]
        )

        st.write(
            "عدد صفوف الأسواق العالمية:",
            data["global_rows"]
        )

        st.subheader(
            "أخطاء تحميل الأسواق العالمية"
        )

        if download_errors:

            for name, error in download_errors.items():

                st.error(
                    f"{name}: {error}"
                )

        else:

            st.success(
                "تم تحميل كل المؤشرات العالمية المطلوبة."
            )

        st.subheader(
            "تغطية المؤشرات"
        )

        coverage = quality[
            ["عدد الأسعار", "نسبة التغطية %"]
        ].copy()

        st.dataframe(
            coverage.sort_values(
                "نسبة التغطية %",
                ascending=True
            ),
            use_container_width=True
        )

    # ======================================
    # TAB 5: HISTORICAL PRICES
    # ======================================

    with tab5:

        st.subheader(
            "الأسعار التاريخية"
        )

        selected = st.multiselect(
            "اختار المؤشرات",

            list(prices.columns),

            default=[
                col for col in [
                    "EGX30",
                    "S&P 500",
                    "VIX",
                    "Gold",
                    "Brent Oil"
                ]
                if col in prices.columns
            ]
        )

        if selected:

            fig = px.line(
                prices[selected],
                title="الأسعار التاريخية"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        else:

            st.info(
                "اختار مؤشر واحد على الأقل لعرض الرسم."
            )

        st.dataframe(
            prices.tail(100),
            use_container_width=True
        )

        st.download_button(
            "تحميل جدول الأسعار CSV",

            prices.to_csv().encode("utf-8-sig"),

            file_name="egx_global_prices.csv",

            mime="text/csv"
        )

else:

    st.info(
        "ارفع ملف EGX30 التاريخي من Investing.com "
        "ثم اضغط تشغيل التحليل."
    )

    st.markdown("""
    ### مصادر البيانات

    - EGX30: Investing.com CSV
    - S&P 500: Yahoo Finance
    - Nasdaq 100 Futures: Yahoo Finance
    - VIX: Yahoo Finance
    - DXY: Yahoo Finance
    - Brent Oil: Yahoo Finance
    - Gold: Yahoo Finance
    - USD/EGP: Yahoo Finance
    - Bitcoin: Yahoo Finance
    - Ethereum: Yahoo Finance
    - US 10Y Yield: Yahoo Finance
    """)


# ==========================================
# FOOTER
# ==========================================

st.divider()

st.caption(
    "EGX GLOBAL INTELLIGENCE LAB | Independent Research Engine"
)
