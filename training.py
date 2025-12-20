import pandas as pd
from preprocess import preprocess_data

# ======================================================
# ANALYSIS
# ======================================================
def analyze_attributes(df):
    design_attributes = ['color', 'material', 'pattern']
    results = {}

    for attr in design_attributes:
        analysis = df.groupby(attr).agg(
            average_CIM=('customer_interest_metric', 'mean'),
            total_sales=('sales_count', 'sum'),
            count=('customer_interest_metric', 'count')
        ).reset_index()

        analysis = analysis.sort_values(by='average_CIM', ascending=False)

        mean_cim = analysis['average_CIM'].mean()
        std_cim = analysis['average_CIM'].std()
        analysis['CIM_Z_Score'] = (analysis['average_CIM'] - mean_cim) / std_cim

        results[attr] = analysis

    return results


# ======================================================
# EXPLAINABILITY (CIM COMPONENTS)
# ======================================================
def calculate_cim_components(df):
    components = {}

    for attr in ['color', 'material', 'pattern']:
        comp = (
            df.groupby(attr)[['sales_score', 'rating_score', 'wishlist_score']]
            .mean()
            .reset_index()
        )
        components[attr] = comp

    return components


# ======================================================
# RECOMMENDATION
# ======================================================
def get_design_strategy_recommendation(analysis_results, top_n=3):
    recommendations = {}

    for attr, df_res in analysis_results.items():
        top = df_res[df_res['CIM_Z_Score'] > 0].head(top_n)
        if top.empty:
            top = df_res.head(top_n)

        recommendations[attr] = top.to_dict(orient='records')

    return recommendations


# ======================================================
# DSS PIPELINE (FINAL)
# ======================================================
def run_dss_analysis(top_n=3):
    df = preprocess_data()
    if df is None:
        return {"error": "Preprocessing failed"}

    analysis_results = analyze_attributes(df)
    recommendations = get_design_strategy_recommendation(analysis_results, top_n)
    cim_components = calculate_cim_components(df)

    # RAW DATA for distribution analysis
    raw_data = df[[
        'color',
        'material',
        'pattern',
        'customer_interest_metric',
        'sales_score',
        'rating_score',
        'wishlist_score'
    ]]

    return {
        "analysis_results": {
            k: v.to_dict(orient="records") for k, v in analysis_results.items()
        },
        "recommendations": recommendations,
        "raw_data": raw_data.to_dict(orient="records"),
        "cim_components": {
            k: v.to_dict(orient="records") for k, v in cim_components.items()
        }
    }
     