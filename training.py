import pandas as pd
# Asumsikan kita menggunakan output dari preprocess.py, 
# tapi kita akan memanggil fungsinya langsung untuk kemudahan.
from preprocess import preprocess_data 

def analyze_attributes(df):
    """
    Menganalisis atribut kategorikal (warna, bahan, pola) berdasarkan 
    Customer Interest Metric (CIM) yang telah dihitung.
    """
    if df is None:
        print("Data tidak tersedia untuk analisis.")
        return None

    # Daftar atribut desain yang ingin dianalisis
    design_attributes = ['color', 'material', 'pattern']
    
    # Dictionary untuk menyimpan hasil analisis
    results = {}
    
    for attr in design_attributes:
        # Hitung CIM rata-rata untuk setiap nilai atribut (contoh: untuk setiap Warna)
        analysis = df.groupby(attr).agg(
            average_CIM=('customer_interest_metric', 'mean'),
            total_sales=('sales_count', 'sum'),
            count=('customer_interest_metric', 'count') # Jumlah produk
        ).reset_index()
        
        # Urutkan berdasarkan CIM rata-rata (tertinggi = paling diminati)
        analysis = analysis.sort_values(by='average_CIM', ascending=False)
        
        # Hitung skor Z untuk CIM Rata-rata untuk melihat signifikansi
        mean_cim = analysis['average_CIM'].mean()
        std_cim = analysis['average_CIM'].std()
        analysis['CIM_Z_Score'] = (analysis['average_CIM'] - mean_cim) / std_cim
        
        results[attr] = analysis
        
    print("Analisis Atribut Selesai. Hasil disimpan dalam dictionary.")
    return results

def get_design_strategy_recommendation(analysis_results, top_n=5):
    """
    Menghasilkan rekomendasi strategi desain berdasarkan atribut dengan CIM tertinggi.
    """
    recommendations = {}
    
    print(f"\n--- REKOMENDASI STRATEGI DESAIN (TOP {top_n} ATRIBUT BERDASARKAN MINAT PELANGGAN) ---")
    
    for attr, df_res in analysis_results.items():
        # Filter atribut yang memiliki Z-Score CIM > 0 (di atas rata-rata keseluruhan)
        top_attributes = df_res[df_res['CIM_Z_Score'] > 0].head(top_n)
        
        if top_attributes.empty:
             # Jika tidak ada yang > 0, ambil saja yang tertinggi.
             top_attributes = df_res.head(top_n)

        # Format output
        recommendations[attr] = top_attributes[[attr, 'average_CIM', 'CIM_Z_Score']].rename(columns={'average_CIM': 'Avg_Interest', 'CIM_Z_Score': 'Interest_Z_Score'})
        
        print(f"\n## 🎨 Prioritas Atribut: {attr.upper()}")
        print(recommendations[attr].to_markdown(index=False, floatfmt=".2f"))
        
    return recommendations

if __name__ == '__main__':
    # 1. Preprocessing Data
    processed_df = preprocess_data()
    
    if processed_df is not None:
        # 2. Analisis Atribut
        analysis_results = analyze_attributes(processed_df)
        
        # 3. Output DSS / Rekomendasi
        if analysis_results is not None:
            recommendations = get_design_strategy_recommendation(analysis_results, top_n=3)