import pandas as pd
import numpy as np
# Dalam lingkungan nyata, Anda akan menggunakan 'import streamlit as st' 
# atau 'from flask import Flask, render_template'

# --- 1. PREPROCESSING DAN MODELING LOGIC (ditingkatkan dari preprocess.py & training.py) ---

def load_and_preprocess(file_path="dataset-fashion.csv"):
    """
    Memuat, membersihkan, dan menghitung Customer Interest Metric (CIM).
    """
    try:
        df = pd.read_csv(file_path)
        
        # Pembersihan dan Konversi Data (Mengatasi format koma)
        df['price'] = df['price'].astype(str).str.replace(',', '.', regex=True).astype(float)
        df['average_rating'] = df['average_rating'].astype(str).str.replace(',', '.', regex=True).astype(float)

        # Normalisasi (Z-Score)
        df['sales_score'] = (df['sales_count'] - df['sales_count'].mean()) / df['sales_count'].std()
        df['rating_score'] = (df['average_rating'] - df['average_rating'].mean()) / df['average_rating'].std()
        df['wishlist_score'] = (df['wish_list_count'] - df['wish_list_count'].mean()) / df['wish_list_count'].std()

        # Feature Engineering: Customer Interest Metric (CIM)
        # Bobot: Sales 40%, Rating 30%, Wish List 30%
        df['customer_interest_metric'] = (
            0.4 * df['sales_score'] + 
            0.3 * df['rating_score'] + 
            0.3 * df['wishlist_score']
        )
        
        return df
        
    except FileNotFoundError:
        return None
    except Exception as e:
        print(f"Error: {e}")
        return None

def analyze_design_attributes(df):
    """
    Menganalisis atribut desain (color, material, pattern) terhadap CIM.
    """
    design_attributes = ['color', 'material', 'pattern']
    results = {}
    
    for attr in design_attributes:
        # Hitung CIM rata-rata untuk setiap atribut
        analysis = df.groupby(attr).agg(
            average_CIM=('customer_interest_metric', 'mean'),
            total_sales=('sales_count', 'sum'),
            product_count=('product_id', 'count')
        ).reset_index()
        
        # Hitung Z-Score (seberapa jauh di atas/bawah rata-rata CIM secara keseluruhan)
        mean_cim = analysis['average_CIM'].mean()
        std_cim = analysis['average_CIM'].std()
        analysis['CIM_Z_Score'] = (analysis['average_CIM'] - mean_cim) / std_cim
        
        # Urutkan dan saring atribut di atas rata-rata (Z-Score > 0)
        results[attr] = analysis.sort_values(by='average_CIM', ascending=False)
        
    return results

# --- 2. APLIKASI WEB UTAMA (SIMULASI TAMPILAN DASHBOARD) ---

def run_dss_dashboard():
    # Simulasi memuat data
    data = load_and_preprocess()
    
    if data is None:
        print("Aplikasi Gagal: File data tidak ditemukan.")
        return

    # Menjalankan analisis
    analysis_results = analyze_design_attributes(data)

    # --- SIMULASI TAMPILAN DASHBOARD UNTUK KEPALA DESAIN ---
    
    print("# 🚀 DSS FASHION: ARAH STRATEGI DESAIN")
    print("Selamat datang, Kepala Desain dan Tim Kreatif.")
    print("Dashboard ini membantu memvalidasi atribut desain yang paling diminati pelanggan (berdasarkan Sales, Rating, & Wishlist).")
    
    print("\n" + "="*80)
    print("### 📊 ANALISIS PRIORITAS ATRIBUT DESAIN")
    print("Metrik: Customer Interest Metric (CIM). Semakin tinggi CIM, semakin diminati atribut tersebut.")
    
    for attr, df_res in analysis_results.items():
        # Menampilkan 5 atribut teratas dengan CIM positif (di atas rata-rata)
        df_top = df_res[df_res['CIM_Z_Score'] > 0].head(5)
        
        print(f"\n#### 🎨 Prioritas Atribut: {attr.upper()}")
        
        if df_top.empty:
            print("Tidak ada atribut yang secara signifikan di atas rata-rata.")
            continue
            
        print(df_top[[attr, 'average_CIM', 'CIM_Z_Score', 'total_sales', 'product_count']].rename(columns={
            'average_CIM': 'Avg_CIM (Minat)', 
            'CIM_Z_Score': 'Z_Score',
            'total_sales': 'Total Penjualan',
            'product_count': 'Jumlah Produk'
        }).to_markdown(index=False, floatfmt=('.2f', '.2f', '.0f', '.0f')))
        
if __name__ == '__main__':
    run_dss_dashboard()