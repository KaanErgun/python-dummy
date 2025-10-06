#!/usr/bin/env python3
"""
Test Script - Dataset'teki dosyaları listele ve basit okuma testi
"""

import xarray as xr
import os
import glob

print("SST Dataset Okuma Testi")
print("=" * 30)

# Dataset klasörünü kontrol et
if not os.path.exists("dataset"):
    print("HATA: 'dataset' klasörü bulunamadı!")
    exit(1)

# NetCDF dosyalarını listele
nc_files = glob.glob("dataset/*.nc")
print(f"Bulunan NetCDF dosyaları: {len(nc_files)} adet")

for i, file in enumerate(nc_files):
    print(f"{i+1}. {os.path.basename(file)}")

if not nc_files:
    print("HATA: Dataset klasöründe NetCDF dosyası bulunamadı!")
    exit(1)

# İlk dosyayı aç ve incele
print(f"\nİlk dosyayı açıyorum: {nc_files[0]}")
try:
    ds = xr.open_dataset(nc_files[0])
    print("✅ Dosya başarıyla açıldı!")
    
    print(f"\nDataset boyutları: {ds.dims}")
    print(f"Koordinatlar: {list(ds.coords)}")
    print(f"Değişkenler: {list(ds.data_vars)}")
    
    # SST değişkenini bul ve göster
    if 'analysed_sst' in ds.data_vars:
        sst = ds['analysed_sst']
        print(f"\nSST verisi bulundu!")
        print(f"Shape: {sst.shape}")
        print(f"Min: {float(sst.min()):.2f}°C")
        print(f"Max: {float(sst.max()):.2f}°C")
        print(f"Ortalama: {float(sst.mean()):.2f}°C")
    
    ds.close()
    print("\n✅ Test başarılı! Veriler okunabilir durumda.")
    
except Exception as e:
    print(f"❌ Dosya okuma hatası: {e}")