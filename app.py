import streamlit as st
import plotly.express as px
import pandas as pd
from training import run_dss_analysis
from google import genai

# ======================================================
# PAGE CONFIG
# ======================================================
st.set_page_config(
    page_title="Fashion Attribute Decision Support System",
    layout="wide"
)

st.title("👗 Fashion Attribute Decision Support System")
st.caption("Data-Driven Decision Making for Color, Material, and Pattern Selection")

# ======================================================
# RUN ANALYSIS
# ======================================================
result = run_dss_analysis(top_n=3)

# ======================================================
# HELPER FUNCTIONS (VISUALIZATION)
# ======================================================

def ranking_chart(df, x_col, y_col, title, y_label):
    fig = px.bar(
        df,
        x=x_col,
        y=y_col,
        text=y_col,
        title=title
    )
    fig.update_traces(texttemplate="%{text:.3f}", textposition="outside")
    fig.update_layout(yaxis_title=y_label)
    st.plotly_chart(fig, use_container_width=True)


def distribution_chart(df, category):
    fig = px.box(
        df,
        x=category,
        y="customer_interest_metric",
        points="outliers",
        title=f"Distribution of CIM Values per {category.capitalize()}"
    )
    st.plotly_chart(fig, use_container_width=True)


def stacked_cim_chart(df, category):
    fig = px.bar(
        df,
        x=category,
        y=["sales_score", "rating_score", "wishlist_score"],
        title=f"CIM Component Contribution – {category.capitalize()}",
        labels={"value": "Score", "variable": "CIM Component"},
        text_auto=True
    )
    st.plotly_chart(fig, use_container_width=True)


# ======================================================
# AI – BUSINESS EXPLANATION (TRANSLATOR ROLE)
# ======================================================
def generate_business_summary(color, material, pattern):
    client = genai.Client(api_key=st.secrets["API_KEYS"]["google_genai"])

    prompt = f"""
    You are a business consultant AI for small fashion brands.

    Your task:
    Convert the following data-driven recommendations into
    simple, friendly, non-technical business advice.

    RULES:
    - DO NOT mention numbers, metrics, Z-score, CIM, or analytics terms
    - Use plain business language
    - Explain benefits and practical actions
    - Audience: fashion business owners with no analytics background

    Recommendations:
    Color: {color}
    Material: {material}
    Pattern: {pattern}

    Provide:
    1. One short paragraph per attribute
    2. One final summary recommendation
    """

    response = client.models.generate_content(
        model="gemini-flash-lite-latest",
        contents=prompt
    )

    return response.text


# ======================================================
# TABS
# ======================================================
tab_user, tab_analyst = st.tabs(["🧑‍💼 Business Recommendation", "📊 Analyst View"])

# ======================================================
# TAB 1 — USER AWAM (DECISION OUTPUT)
# ======================================================
with tab_user:
    st.header("🎯 Final Design Recommendation")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            label="🎨 Recommended Color",
            value=result["recommendations"]["color"][0]["color"],
            help="Most consistently attractive to customers"
        )

    with col2:
        st.metric(
            label="🧵 Recommended Material",
            value=result["recommendations"]["material"][0]["material"],
            help="Preferred material with stable customer interest"
        )

    with col3:
        st.metric(
            label="🧩 Recommended Pattern",
            value=result["recommendations"]["pattern"][0]["pattern"],
            help="Pattern that aligns with current customer trends"
        )

    st.divider()

    st.subheader("📌 Why this works (Simple Explanation)")

    if st.button("Generate Business Explanation"):
        explanation = generate_business_summary(
            result["recommendations"]["color"],
            result["recommendations"]["material"],
            result["recommendations"]["pattern"]
        )
        st.write(explanation)

    st.info(
        "💡 This recommendation is based on real customer behavior patterns, "
        "helping you reduce design risk and focus on what customers are more likely to buy."
    )

# ======================================================
# TAB 2 — ANALYST VIEW (VALIDATION & THEORY)
# ======================================================
with tab_analyst:
    st.header("📊 Data Analysis & Decision Validation")

    # -----------------------------
    # A. ATTRIBUTE RANKING
    # -----------------------------
    st.subheader("1️⃣ Attribute Ranking (Average Customer Interest)")
    st.write("The following charts show the ranking of design attributes based on average Customer Interest Metric (CIM). Higher CIM values indicate greater customer interest in those attributes.")

    ranking_chart(
        result["analysis_results"]["color"],
        "color",
        "average_CIM",
        "Color Ranking by Average Customer Interest",
        "Average CIM"
    )
    st.write("Color with highest average CIM indicates the most appealing colors to customers based on their interest metrics.")

    ranking_chart(
        result["analysis_results"]["material"],
        "material",
        "average_CIM",
        "Material Ranking by Average Customer Interest",
        "Average CIM"
    )
    st.write("Material with highest average CIM indicates the most preferred materials to customers based on their interest metrics.")

    ranking_chart(
        result["analysis_results"]["pattern"],
        "pattern",
        "average_CIM",
        "Pattern Ranking by Average Customer Interest",
        "Average CIM"
    )
    st.write("Pattern with highest average CIM indicates the most trending patterns to customers based on their interest metrics.")

    # -----------------------------
    # B. Z-SCORE RANKING
    # -----------------------------
    st.subheader("2️⃣ Relative Importance (Z-Score Analysis)")
    st.write("The following charts show the Z-Score ranking of design attributes based on Customer Interest Metric (CIM). A higher Z-Score indicates that the attribute's CIM is significantly above the average, highlighting its importance.")
    st.write("Z > +1 : Significantly above average interest")
    st.write("0 ≤ Z ≤ +1 : Moderately above average interest")
    st.write("Z < 0 : Below average interest")

    ranking_chart(
        result["analysis_results"]["color"],
        "color",
        "CIM_Z_Score",
        "Color Z-Score Ranking",
        "Z-Score"
    )

    ranking_chart(
        result["analysis_results"]["material"],
        "material",
        "CIM_Z_Score",
        "Material Z-Score Ranking",
        "Z-Score"
    )

    ranking_chart(
        result["analysis_results"]["pattern"],
        "pattern",
        "CIM_Z_Score",
        "Pattern Z-Score Ranking",
        "Z-Score"
    )

    st.caption("Z-Score highlights attributes that significantly outperform the market average.")

    # -----------------------------
    # C. DISTRIBUTION ANALYSIS
    # -----------------------------
    st.subheader("3️⃣ CIM Distribution (Stability Analysis)")

    raw_data = result.get("raw_data")
    if raw_data is None or (hasattr(raw_data, "empty") and raw_data.empty):
        st.warning(
            "Raw dataset not available — skipping CIM distribution charts. "
            "Ensure run_dss_analysis returns 'raw_data' as a DataFrame or dict."
        )
    else:
        distribution_chart(raw_data, "color")
        distribution_chart(raw_data, "material")
        distribution_chart(raw_data, "pattern")

    st.caption(
        "Distribution analysis helps assess risk: "
        "stable attributes are safer for mass production, "
        "while volatile ones are better for experimentation."
    )

    # -----------------------------
    # D. CIM EXPLAINABILITY
    # -----------------------------
    st.subheader("4️⃣ CIM Component Contribution (Explainability)")

    if result.get("cim_components") is None:
        st.warning(
            "CIM component data not available — skipping component contribution charts. "
            "Ensure run_dss_analysis returns 'cim_components' as a DataFrame or dict."
        )
    else:
        stacked_cim_chart(result["cim_components"]["color"], "color")
        stacked_cim_chart(result["cim_components"]["material"], "material")
        stacked_cim_chart(result["cim_components"]["pattern"], "pattern")

    st.caption(
        "This breakdown explains WHY an attribute scores high—"
        "whether driven by sales, ratings, or wishlist interest."
    )

    # -----------------------------
    # FULL DATA (OPTIONAL)
    # -----------------------------
    with st.expander("🔍 Show Full Analysis Data"):
        st.json(result)

