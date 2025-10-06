#!/usr/bin/env python3
"""
Basit SST Veri Okuma Örneği
NetCDF dosyalarını okumak için en basit yöntemler
"""

import xarray as xr
import matplotlib.pyplot as plt

# Yöntem 1: xarray ile tek dosya okuma (EN KOLAY)
print("Yöntem 1: xarray ile tek dosya okuma")
ds = xr.open_dataset("dataset/20250803120000-UKMO-L4_GHRSST-SSTfnd-OSTIA-GLOB-v02.0-fv02.0.nc")
print("Dataset yüklendi!")
print(f"Boyutlar: {ds.dims}")
print(f"Değişkenler: {list(ds.data_vars)}")

# SST verisini al
sst = ds['analysed_sst']  # OSTIA dosyalarında SST değişkeni genelde bu isimde
print(f"SST shape: {sst.shape}")

# Basit görselleştirme
plt.figure(figsize=(10, 6))
sst[0].plot()  # İlk zaman dilimi
plt.title('Sea Surface Temperature')
plt.show()

# Yöntem 2: Tüm dosyaları birden okuma
print("\nYöntem 2: Tüm dosyaları birleştirme")
import glob

# Tüm .nc dosyalarını bul
nc_files = glob.glob("dataset/*.nc")
print(f"Bulunan dosyalar: {len(nc_files)} adet")

# Hepsini birleştir
ds_all = xr.open_mfdataset(nc_files, concat_dim='time')
print(f"Birleştirilmiş dataset boyutları: {ds_all.dims}")

# Zaman serisine bak
sst_all = ds_all['analysed_sst']
print(f"Toplam zaman dilimi: {sst_all.shape[0]}")

# Ortalama SST hesapla
mean_sst = sst_all.mean(dim='time')
plt.figure(figsize=(10, 6))
mean_sst.plot()
plt.title('Ortalama Sea Surface Temperature')
plt.show()

# Temizlik
ds.close()
ds_all.close()