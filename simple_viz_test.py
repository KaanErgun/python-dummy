#!/usr/bin/env python3
"""
Basit SST Görselleştirme Testi
Minimum kütüphane ile hızlı test
"""

import xarray as xr
import matplotlib.pyplot as plt
import numpy as np
import glob

print("🌊 SST Görselleştirme Testi Başlıyor...")

# Verileri yükle
nc_files = sorted(glob.glob("dataset/*.nc"))
print(f"📁 {len(nc_files)} dosya bulundu")

# İlk dosyayı aç
ds = xr.open_dataset(nc_files[0])
sst_kelvin = ds['analysed_sst']
sst_celsius = sst_kelvin - 273.15  # Kelvin'den Celsius'a

print(f"📊 Veri boyutu: {sst_celsius.shape}")
print(f"🌡️  Sıcaklık aralığı: {float(sst_celsius.min()):.1f}°C - {float(sst_celsius.max()):.1f}°C")

# Basit dünya haritası
plt.figure(figsize=(12, 6))

# İlk zaman dilimini al
sst_map = sst_celsius.isel(time=0)

# Harita çiz
plt.imshow(sst_map, cmap='RdYlBu_r', origin='lower')
plt.colorbar(label='Deniz Sıcaklığı (°C)')
plt.title('🌍 Dünya Deniz Sıcaklık Haritası\n' + 
          f"Tarih: {ds.time[0].dt.strftime('%d %B %Y').values}")
plt.xlabel('Boylam Indeksi')
plt.ylabel('Enlem Indeksi')

print("📊 Grafik hazırlandı!")
plt.tight_layout()
plt.show()

# Türkiye bölgesi odaklı
print("🇹🇷 Türkiye bölgesi haritası hazırlanıyor...")

# Türkiye çevresi (yaklaşık koordinatlar)
turkey_sst = sst_celsius.sel(
    lat=slice(35, 46),
    lon=slice(25, 45)
)

plt.figure(figsize=(10, 8))
turkey_map = turkey_sst.isel(time=0)

plt.imshow(turkey_map, 
          extent=[25, 45, 35, 46],
          cmap='RdYlBu_r', 
          origin='lower')

plt.colorbar(label='Deniz Sıcaklığı (°C)')
plt.title('🇹🇷 Türkiye Çevresi Deniz Sıcaklıkları')
plt.xlabel('Boylam (°)')
plt.ylabel('Enlem (°)')

# Deniz isimlerini ekle
plt.text(35, 41, 'KARADENİZ', fontsize=12, fontweight='bold', 
         bbox=dict(boxstyle="round", facecolor="lightblue"))
plt.text(32, 36, 'AKDENİZ', fontsize=12, fontweight='bold',
         bbox=dict(boxstyle="round", facecolor="lightyellow"))
plt.text(26, 38, 'EGE', fontsize=10, fontweight='bold',
         bbox=dict(boxstyle="round", facecolor="lightgreen"))

plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# Basit istatistikler
plt.figure(figsize=(12, 4))

# Sol: Histogram
plt.subplot(1, 2, 1)
all_temps = sst_celsius.values.flatten()
all_temps = all_temps[~np.isnan(all_temps)]

plt.hist(all_temps, bins=50, alpha=0.7, color='skyblue', edgecolor='black')
plt.title('🌡️ Sıcaklık Dağılımı')
plt.xlabel('Sıcaklık (°C)')
plt.ylabel('Frekans')
plt.grid(True, alpha=0.3)

# Sağ: İstatistikler
plt.subplot(1, 2, 2)
stats_text = f"""
📊 İSTATİSTİKLER

🌡️ En Soğuk: {all_temps.min():.1f}°C
🔥 En Sıcak: {all_temps.max():.1f}°C
📈 Ortalama: {all_temps.mean():.1f}°C
📊 Medyan: {np.median(all_temps):.1f}°C

🌍 Veri Boyutu: {sst_celsius.shape[1]} x {sst_celsius.shape[2]}
📅 Tarih: {ds.time[0].dt.strftime('%d %B %Y').values}
🗂️ Toplam Nokta: {len(all_temps):,}
"""

plt.text(0.1, 0.5, stats_text, fontsize=12, verticalalignment='center',
         bbox=dict(boxstyle="round,pad=0.5", facecolor="lightyellow"))
plt.axis('off')

plt.tight_layout()
plt.show()

ds.close()
print("✅ Test tamamlandı!")