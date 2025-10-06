#!/usr/bin/env python3
"""
Sea Surface Temperature (SST) Data Okuma ve Analiz Scripti
OSTIA GHRSST L4 SST verilerini okumak için örnek kod

Bu script, dataset klasöründeki NetCDF formatındaki SST verilerini okur,
temel analizler yapar ve görselleştirir.
"""

import xarray as xr
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path
import glob

def list_nc_files(data_dir="dataset"):
    """Dataset klasöründeki NetCDF dosyalarını listele"""
    nc_files = glob.glob(f"{data_dir}/*.nc")
    return sorted(nc_files)

def read_single_sst_file(file_path):
    """Tek bir NetCDF dosyasını oku"""
    try:
        ds = xr.open_dataset(file_path)
        print(f"Dosya başarıyla okundu: {file_path}")
        print(f"Veri boyutları: {ds.dims}")
        print(f"Değişkenler: {list(ds.data_vars)}")
        return ds
    except Exception as e:
        print(f"Dosya okuma hatası: {e}")
        return None

def explore_dataset(ds):
    """Dataset hakkında bilgi göster"""
    print("\n=== DATASET BİLGİLERİ ===")
    print(f"Boyutlar: {ds.dims}")
    print(f"Koordinatlar: {list(ds.coords)}")
    print(f"Değişkenler: {list(ds.data_vars)}")
    
    # SST değişkenini bul
    sst_var = None
    for var in ds.data_vars:
        if 'sst' in var.lower() or 'temperature' in var.lower():
            sst_var = var
            break
    
    if sst_var:
        print(f"\nSST değişkeni: {sst_var}")
        print(f"SST boyutları: {ds[sst_var].dims}")
        print(f"SST shape: {ds[sst_var].shape}")
        
        # İstatistikler
        sst_data = ds[sst_var]
        print(f"\nSST İstatistikleri:")
        print(f"Min: {float(sst_data.min()):.2f}")
        print(f"Max: {float(sst_data.max()):.2f}")
        print(f"Ortalama: {float(sst_data.mean()):.2f}")
    
    return sst_var

def plot_sst_map(ds, sst_var):
    """SST verilerini harita üzerinde göster"""
    plt.figure(figsize=(12, 8))
    
    # SST verisini al
    sst_data = ds[sst_var]
    
    # Eğer 3D ise (time, lat, lon), ilk zaman dilimini al
    if len(sst_data.dims) == 3:
        sst_data = sst_data.isel(time=0)
    
    # Harita çiz
    im = plt.imshow(sst_data, cmap='RdYlBu_r', origin='lower')
    plt.colorbar(im, label='Sea Surface Temperature (°C)')
    plt.title(f'Sea Surface Temperature - {ds.attrs.get("title", "OSTIA SST")}')
    plt.xlabel('Longitude Index')
    plt.ylabel('Latitude Index')
    
    plt.tight_layout()
    plt.show()

def read_multiple_files(data_dir="dataset"):
    """Birden fazla NetCDF dosyasını oku ve birleştir"""
    nc_files = list_nc_files(data_dir)
    
    if not nc_files:
        print("NetCDF dosyası bulunamadı!")
        return None
    
    print(f"\nBulunan dosyalar ({len(nc_files)} adet):")
    for file in nc_files:
        print(f"  - {file}")
    
    try:
        # Tüm dosyaları birleştir
        ds = xr.open_mfdataset(nc_files, concat_dim='time', combine='nested')
        print(f"\nTüm dosyalar birleştirildi!")
        print(f"Toplam zaman dilimi: {ds.dims.get('time', 'Zaman boyutu bulunamadı')}")
        return ds
    except Exception as e:
        print(f"Dosyaları birleştirme hatası: {e}")
        return None

def analyze_time_series(ds, sst_var, lat_idx=None, lon_idx=None):
    """Belirli bir nokta için zaman serisi analizi"""
    if 'time' not in ds.dims:
        print("Zaman boyutu bulunamadı!")
        return
    
    sst_data = ds[sst_var]
    
    # Eğer koordinat belirtilmemişse, ortadaki noktayı al
    if lat_idx is None:
        lat_idx = sst_data.shape[-2] // 2
    if lon_idx is None:
        lon_idx = sst_data.shape[-1] // 2
    
    # Zaman serisini çıkar
    if len(sst_data.dims) == 3:  # (time, lat, lon)
        time_series = sst_data[:, lat_idx, lon_idx]
    else:
        print("Beklenmedik veri boyutu!")
        return
    
    # Grafik çiz
    plt.figure(figsize=(10, 6))
    plt.plot(time_series.time, time_series)
    plt.title(f'SST Zaman Serisi (Lat index: {lat_idx}, Lon index: {lon_idx})')
    plt.xlabel('Zaman')
    plt.ylabel('Sea Surface Temperature (°C)')
    plt.grid(True)
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()

def main():
    """Ana fonksiyon"""
    print("OSTIA SST Veri Okuma Scripti")
    print("=" * 40)
    
    # 1. Dosyaları listele
    nc_files = list_nc_files()
    if not nc_files:
        print("Dataset klasöründe NetCDF dosyası bulunamadı!")
        return
    
    # 2. Tek dosya örneği
    print("\n1. TEK DOSYA ÖRNEĞİ:")
    ds_single = read_single_sst_file(nc_files[0])
    if ds_single:
        sst_var = explore_dataset(ds_single)
        if sst_var:
            plot_sst_map(ds_single, sst_var)
        ds_single.close()
    
    # 3. Çoklu dosya örneği
    print("\n2. ÇOKLU DOSYA ÖRNEĞİ:")
    ds_multi = read_multiple_files()
    if ds_multi:
        sst_var = explore_dataset(ds_multi)
        if sst_var and 'time' in ds_multi.dims:
            analyze_time_series(ds_multi, sst_var)
        ds_multi.close()

if __name__ == "__main__":
    main()