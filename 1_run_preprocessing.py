"""
1_run_preprocessing.py
Tahap 1: Bersihkan teks mentah dan simpan hasilnya ke disk.

Cara menjalankan:
    D:\\Env\\env\\Scripts\\python.exe 1_run_preprocessing.py

Output:
    results/preprocessed_data.csv
"""

import os
import time
import argparse
import multiprocessing as mp
from functools import partial
from pathlib import Path
import glob

import nltk
import pandas as pd

from preprocessing_helper import preprocess, init_worker

def process_file(input_path, output_path, sample_mode, sample_size):
    print(f"\nMemproses file: {input_path}")
    
    if output_path.exists():
        print(f"[SKIP] Cache ditemukan: {output_path}")
        return

    df = pd.read_csv(input_path)
    if sample_mode:
        print(f"  [SAMPLE MODE] Menggunakan {sample_size:,} baris pertama.")
        df = df.head(sample_size).copy()

    df['text_combined'] = df['Judul'].fillna('') + ' ' + df['Content'].fillna('')

    n_workers = os.cpu_count()
    print(f"  Dataset: {len(df):,} baris | Workers: {n_workers} threads")

    t0 = time.time()
    with mp.Pool(processes=n_workers, initializer=init_worker) as pool:
        df['text_clean'] = pool.map(
            partial(preprocess, use_stemming=True),
            df['text_combined'].tolist(),
            chunksize=200,
        )

    df = df[df['text_clean'].str.strip() != ''].reset_index(drop=True)
    elapsed = time.time() - t0

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)

    print(f"  Selesai: {len(df):,} baris dalam {elapsed/60:.1f} menit.")
    print(f"  Output : {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Tahap 1: Preprocessing teks")
    parser.add_argument('--input_file', type=str, help='Path ke satu file CSV spesifik')
    parser.add_argument('--input_dir', type=str, help='Path ke folder yang berisi file-file CSV')
    parser.add_argument('--output_dir', type=str, default='results', help='Folder output')
    parser.add_argument('--no_sample', action='store_true', help='Matikan mode sample (proses semua data)')
    parser.add_argument('--sample_size', type=int, default=2000, help='Jumlah baris untuk sample')
    
    args = parser.parse_args()

    nltk.download('stopwords', quiet=True)
    print('=' * 60)
    print('Tahap 1: Preprocessing')
    print('=' * 60)

    sample_mode = not args.no_sample
    out_dir = Path(args.output_dir)
    out_dir.mkdir(exist_ok=True)

    # Menentukan file apa saja yang akan diproses
    files_to_process = []
    
    if args.input_file:
        files_to_process.append(Path(args.input_file))
    elif args.input_dir:
        input_dir_path = Path(args.input_dir)
        if input_dir_path.exists() and input_dir_path.is_dir():
            files_to_process = list(input_dir_path.glob('*.csv'))
        else:
            print(f"Error: Folder {args.input_dir} tidak ditemukan.")
            return
    else:
        # Fallback ke default script awal
        default_file = Path(__file__).parent / 'final_merge_dataset.csv'
        if default_file.exists():
            files_to_process.append(default_file)
        else:
            print("Tidak ada argumen input yang diberikan dan file final_merge_dataset.csv tidak ditemukan.")
            return

    if not files_to_process:
        print("Tidak ada file CSV yang ditemukan untuk diproses.")
        return

    for file_path in files_to_process:
        # Buat nama output: preprocessed_namafileasli.csv
        out_filename = f"preprocessed_{file_path.name}"
        out_path = out_dir / out_filename
        
        process_file(file_path, out_path, sample_mode, args.sample_size)

    print('=' * 60)
    print("Semua proses selesai.")

if __name__ == '__main__':
    main()
