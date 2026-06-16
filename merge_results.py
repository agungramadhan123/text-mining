import pandas as pd
from pathlib import Path
import glob
import time

def merge_csvs():
    results_dir = Path("results")
    if not results_dir.exists():
        print("Folder 'results' tidak ditemukan.")
        return

    # Cari semua file preprocessed_*.csv di dalam folder results
    csv_files = list(results_dir.glob("preprocessed_*.csv"))
    
    if not csv_files:
        print("Tidak ada file yang dimulai dengan 'preprocessed_' di folder results.")
        return

    print(f"Menemukan {len(csv_files)} file untuk digabungkan:")
    for f in csv_files:
        print(f" - {f.name}")
        
    print("-" * 50)
    print("Mulai menggabungkan data (mungkin butuh waktu beberapa saat karena ukurannya besar)...")
    
    t0 = time.time()
    
    dataframes = []
    total_rows = 0
    for file_path in csv_files:
        try:
            df = pd.read_csv(file_path)
            dataframes.append(df)
            total_rows += len(df)
            print(f"  ✓ {file_path.name} dimuat ({len(df):,} baris).")
        except Exception as e:
            print(f"  Gagal memuat {file_path.name}: {e}")

    if not dataframes:
        print("Gagal memuat semua file.")
        return
        
    # Gabungkan semua data
    final_df = pd.concat(dataframes, ignore_index=True)
    
    # Hapus file yang ada di memori agar lebih ringan
    del dataframes
    
    # Hapus baris yang kosong (kalau ada)
    final_df.dropna(subset=['text_clean'], inplace=True)
    
    output_path = results_dir / "final_preprocessed_dataset.csv"
    
    print("-" * 50)
    print(f"Menyimpan ke {output_path}...")
    final_df.to_csv(output_path, index=False)
    
    elapsed = time.time() - t0
    
    print("\n" + "=" * 50)
    print("Penggabungan Selesai!")
    print(f"Total baris akhir: {len(final_df):,}")
    print(f"Waktu proses: {elapsed/60:.1f} menit")
    print(f"File disimpan di: {output_path}")
    print("=" * 50)

if __name__ == "__main__":
    merge_csvs()
