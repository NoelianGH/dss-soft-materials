import pandas as pd
import numpy as np

def preprocess_data(file_path="dataset-fashion.csv"):
    """
    Memuat, membersihkan, dan menyiapkan data untuk analisis.
    """
    try:
        # 1. Muat Data
        df = pd.read_csv(file_path)

        # 2. Pembersihan & Konversi Data
        # Kolom 'price' menggunakan koma sebagai desimal, perlu diubah ke float.
        df['price'] = df['price'].astype(str).str.replace(',', '.', regex=True).astype(float)
        
        # Kolom 'average_rating' juga perlu diubah.
        df['average_rating'] = df['average_rating'].astype(str).str.replace(',', '.', regex=True).astype(float)

        # 3. Rekayasa Fitur Kinerja
        # Buat metrik kinerja gabungan yang mencerminkan "Minat Pelanggan"
        # Kombinasi dari sales_count (volume), average_rating (kepuasan), 
        # dan wish_list_count (minat awal).
        
        # Normalisasi untuk skala yang sebanding (min-max normalization untuk robust)
        # Atau, kita bisa menggunakan z-score/rank, tapi untuk DSS sederhana, 
        # bobot langsung pada nilai terukur yang sudah dinormalisasi cukup membantu.

        # Menggunakan z-score untuk menstandarisasi sebelum menggabungkan
        df['sales_score'] = (df['sales_count'] - df['sales_count'].mean()) / df['sales_count'].std()
        df['rating_score'] = (df['average_rating'] - df['average_rating'].mean()) / df['average_rating'].std()
        df['wishlist_score'] = (df['wish_list_count'] - df['wish_list_count'].mean()) / df['wish_list_count'].std()

        # Metrik Gabungan Minat Pelanggan (Customer Interest Metric - CIM)
        # Beri bobot: Sales 40%, Rating 30%, Wish List 30%
        df['customer_interest_metric'] = (
            0.4 * df['sales_score'] + 
            0.3 * df['rating_score'] + 
            0.3 * df['wishlist_score']
        )
        
        # Pilih kolom yang relevan untuk analisis atribut
        # df_processed = df[['color', 'material', 'pattern', 'category', 'gender', 'age_group', 'customer_interest_metric', 'sales_count', 'average_rating']]
        df_processed = df[
            [
                'color',
                'material',
                'pattern',
                'category',
                'gender',
                'age_group',
                'sales_count',
                'average_rating',
                'wish_list_count',
                'sales_score',
                'rating_score',
                'wishlist_score',
                'customer_interest_metric'
            ]
        ]
        
        print("Preprocessing selesai. Data siap untuk analisis.")
        return df_processed
        
    except FileNotFoundError:
        print(f"Error: File '{file_path}' tidak ditemukan.")
        return None
    except Exception as e:
        print(f"Terjadi error saat preprocessing: {e}")
        return None

if __name__ == '__main__':
    processed_df = preprocess_data()
    if processed_df is not None:
        # Simpan data yang telah diproses untuk langkah selanjutnya (opsional)
        # processed_df.to_csv("data_processed.csv", index=False)
        print("\nContoh 5 baris data yang telah diproses:")
        print(processed_df.head())