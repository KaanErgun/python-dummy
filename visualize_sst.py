#!/usr/bin/env python3
"""
SST Verilerini Basit Görselleştirme
Herkesin anlayabileceği şekilde deniz sıcaklıkları
"""

import xarray as xr
import matplotlib.pyplot as plt
import numpy as np
import glob
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Türkçe karakter desteği için
plt.rcParams['font.family'] = 'DejaVu Sans'

def kelvin_to_celsius(temp_k):
    """Kelvin'i Celsius'a çevir"""
    return temp_k - 273.15

def load_all_data():
    """Tüm SST verilerini yükle"""
    print("📊 Verileri yüklüyorum...")
    nc_files = sorted(glob.glob("dataset/*.nc"))
    
    if not nc_files:
        print("❌ Dataset klasöründe NetCDF dosyası bulunamadı!")
        return None
    
    print(f"📁 {len(nc_files)} dosya bulundu")
    
    # Tüm dosyaları birleştir
    ds = xr.open_mfdataset(nc_files, concat_dim='time')
    
    # SST verisini al ve Celsius'a çevir
    sst_celsius = kelvin_to_celsius(ds['analysed_sst'])
    
    print(f"✅ Veriler yüklendi: {sst_celsius.shape}")
    return ds, sst_celsius

def plot_world_temperature_map(sst_data, time_index=0):
    """Dünya deniz sıcaklığı haritası"""
    plt.figure(figsize=(15, 8))
    
    # Belirli bir zamanı seç
    sst_slice = sst_data.isel(time=time_index)
    
    # Koordinatlar
    lons = sst_data.lon
    lats = sst_data.lat
    
    # Harita çiz
    plt.subplot(1, 1, 1)
    im = plt.imshow(sst_slice, 
                   extent=[lons.min(), lons.max(), lats.min(), lats.max()],
                   cmap='RdYlBu_r', 
                   origin='lower',
                   aspect='auto')
    
    plt.colorbar(im, label='Deniz Sıcaklığı (°C)', shrink=0.7)
    plt.title(f'Dünya Deniz Sıcaklık Haritası\n{sst_data.time[time_index].dt.strftime("%d %B %Y").values}', 
              fontsize=16, fontweight='bold')
    plt.xlabel('Boylam (°)', fontsize=12)
    plt.ylabel('Enlem (°)', fontsize=12)
    
    # Kıtaların konturlarını göster
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()

def plot_temperature_histogram(sst_data):
    """Sıcaklık dağılımı histogramı"""
    plt.figure(figsize=(12, 8))
    
    # Tüm zamanlar için sıcaklık değerleri
    all_temps = sst_data.values.flatten()
    all_temps = all_temps[~np.isnan(all_temps)]  # NaN değerleri çıkar
    
    plt.subplot(2, 2, 1)
    plt.hist(all_temps, bins=50, alpha=0.7, color='skyblue', edgecolor='black')
    plt.title('Deniz Sıcaklık Dağılımı', fontsize=14, fontweight='bold')
    plt.xlabel('Sıcaklık (°C)')
    plt.ylabel('Frekans')
    plt.grid(True, alpha=0.3)
    
    # İstatistikler
    plt.subplot(2, 2, 2)
    stats_text = f"""
    📊 İSTATİSTİKLER
    
    🌡️  En Soğuk: {all_temps.min():.1f}°C
    🔥  En Sıcak: {all_temps.max():.1f}°C
    📈  Ortalama: {all_temps.mean():.1f}°C
    📊  Medyan: {np.median(all_temps):.1f}°C
    
    🌍  Min Boylam: {float(sst_data.lon.min()):.1f}°
    🌍  Max Boylam: {float(sst_data.lon.max()):.1f}°
    🌍  Min Enlem: {float(sst_data.lat.min()):.1f}°
    🌍  Max Enlem: {float(sst_data.lat.max()):.1f}°
    """
    plt.text(0.1, 0.5, stats_text, fontsize=12, verticalalignment='center',
             bbox=dict(boxstyle="round,pad=0.3", facecolor="lightblue", alpha=0.8))
    plt.axis('off')
    
    # Sıcaklık aralıkları
    plt.subplot(2, 2, 3)
    temp_ranges = ['Çok Soğuk\n(<5°C)', 'Soğuk\n(5-15°C)', 'Ilık\n(15-25°C)', 'Sıcak\n(>25°C)']
    temp_counts = [
        np.sum(all_temps < 5),
        np.sum((all_temps >= 5) & (all_temps < 15)),
        np.sum((all_temps >= 15) & (all_temps < 25)),
        np.sum(all_temps >= 25)
    ]
    
    colors = ['lightblue', 'lightgreen', 'orange', 'red']
    plt.bar(temp_ranges, temp_counts, color=colors, alpha=0.7)
    plt.title('Sıcaklık Kategorileri', fontsize=14, fontweight='bold')
    plt.ylabel('Nokta Sayısı')
    plt.xticks(rotation=45)
    
    # Günlük ortalamalar
    plt.subplot(2, 2, 4)
    daily_means = []
    dates = []
    for i in range(sst_data.shape[0]):
        daily_mean = sst_data.isel(time=i).mean().values
        daily_means.append(daily_mean)
        date_str = sst_data.time[i].dt.strftime("%m/%d").values
        dates.append(date_str)
    
    plt.plot(dates, daily_means, 'o-', linewidth=2, markersize=8, color='red')
    plt.title('Günlük Ortalama Sıcaklık', fontsize=14, fontweight='bold')
    plt.xlabel('Tarih')
    plt.ylabel('Ortalama Sıcaklık (°C)')
    plt.grid(True, alpha=0.3)
    plt.xticks(rotation=45)
    
    plt.tight_layout()
    plt.show()

def plot_regional_focus(sst_data, region="mediterranean"):
    """Belirli bölgelere odaklanmış haritalar"""
    
    if region == "mediterranean":
        # Akdeniz ve çevresi
        lat_min, lat_max = 30, 48
        lon_min, lon_max = -10, 42
        title = "Akdeniz ve Çevresi - Deniz Sıcaklıkları"
    elif region == "turkey":
        # Türkiye çevresi
        lat_min, lat_max = 35, 45
        lon_min, lon_max = 25, 45
        title = "Türkiye Çevresi - Deniz Sıcaklıkları"
    else:
        # Varsayılan: Tüm dünya
        lat_min, lat_max = -90, 90
        lon_min, lon_max = -180, 180
        title = "Dünya Deniz Sıcaklıkları"
    
    # Bölgeyi seç
    sst_region = sst_data.sel(
        lat=slice(lat_min, lat_max),
        lon=slice(lon_min, lon_max)
    )
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle(title, fontsize=16, fontweight='bold')
    
    for i in range(min(4, sst_region.shape[0])):
        row = i // 2
        col = i % 2
        
        sst_slice = sst_region.isel(time=i)
        date_str = sst_region.time[i].dt.strftime("%d %B %Y").values
        
        im = axes[row, col].imshow(sst_slice, 
                                  extent=[sst_region.lon.min(), sst_region.lon.max(),
                                         sst_region.lat.min(), sst_region.lat.max()],
                                  cmap='RdYlBu_r', 
                                  origin='lower',
                                  aspect='auto')
        
        axes[row, col].set_title(f'{date_str}', fontsize=12)
        axes[row, col].set_xlabel('Boylam (°)')
        axes[row, col].set_ylabel('Enlem (°)')
        axes[row, col].grid(True, alpha=0.3)
        
        # Renk çubuğu
        plt.colorbar(im, ax=axes[row, col], label='°C', shrink=0.8)
    
    plt.tight_layout()
    plt.show()

def create_temperature_timeline(sst_data):
    """Zaman çizelgesi analizi"""
    plt.figure(figsize=(15, 10))
    
    # Farklı bölgeler için ortalama sıcaklıklar
    regions = {
        'Kuzey Atlantik': {'lat': slice(40, 60), 'lon': slice(-50, -10)},
        'Akdeniz': {'lat': slice(30, 45), 'lon': slice(0, 40)},
        'Hint Okyanusu': {'lat': slice(-30, 30), 'lon': slice(40, 100)},
        'Pasifik': {'lat': slice(-30, 30), 'lon': slice(120, 180)}
    }
    
    plt.subplot(3, 1, 1)
    dates = [sst_data.time[i].dt.strftime("%d %B").values for i in range(sst_data.shape[0])]
    
    colors = ['blue', 'red', 'green', 'orange']
    for i, (region_name, coords) in enumerate(regions.items()):
        try:
            region_data = sst_data.sel(**coords)
            region_means = [region_data.isel(time=t).mean().values for t in range(sst_data.shape[0])]
            plt.plot(dates, region_means, 'o-', label=region_name, 
                    linewidth=2, markersize=6, color=colors[i])
        except:
            continue  # Bölge bulunamazsa atla
    
    plt.title('Farklı Bölgelerdeki Deniz Sıcaklık Değişimi', fontsize=14, fontweight='bold')
    plt.xlabel('Tarih')
    plt.ylabel('Ortalama Sıcaklık (°C)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.xticks(rotation=45)
    
    # Global ortalama
    plt.subplot(3, 1, 2)
    global_means = [sst_data.isel(time=i).mean().values for i in range(sst_data.shape[0])]
    plt.plot(dates, global_means, 'ro-', linewidth=3, markersize=8)
    plt.title('Dünya Denizlerinin Ortalama Sıcaklığı', fontsize=14, fontweight='bold')
    plt.xlabel('Tarih')
    plt.ylabel('Ortalama Sıcaklık (°C)')
    plt.grid(True, alpha=0.3)
    plt.xticks(rotation=45)
    
    # Sıcaklık değişimi
    plt.subplot(3, 1, 3)
    if len(global_means) > 1:
        temp_changes = [global_means[i] - global_means[i-1] for i in range(1, len(global_means))]
        change_dates = dates[1:]
        
        colors_change = ['red' if x > 0 else 'blue' for x in temp_changes]
        plt.bar(change_dates, temp_changes, color=colors_change, alpha=0.7)
        plt.title('Günlük Sıcaklık Değişimi', fontsize=14, fontweight='bold')
        plt.xlabel('Tarih')
        plt.ylabel('Sıcaklık Değişimi (°C)')
        plt.grid(True, alpha=0.3)
        plt.xticks(rotation=45)
        plt.axhline(y=0, color='black', linestyle='-', alpha=0.3)
    
    plt.tight_layout()
    plt.show()

def main():
    """Ana fonksiyon"""
    print("🌊 SST Verilerini Görselleştirme Başlıyor!")
    print("=" * 50)
    
    # Verileri yükle
    ds, sst_celsius = load_all_data()
    if ds is None:
        return
    
    print("\n📊 GRAFİKLER ÇİZİLİYOR...")
    
    # 1. Dünya haritası
    print("🗺️  Dünya sıcaklık haritası...")
    plot_world_temperature_map(sst_celsius, time_index=0)
    
    # 2. İstatistikler ve histogramlar
    print("📈 Sıcaklık dağılımı ve istatistikler...")
    plot_temperature_histogram(sst_celsius)
    
    # 3. Akdeniz odaklı
    print("🏖️  Akdeniz bölgesi...")
    plot_regional_focus(sst_celsius, "mediterranean")
    
    # 4. Zaman serisi
    print("⏰ Zaman çizelgesi analizi...")
    create_temperature_timeline(sst_celsius)
    
    # Veri seti bilgileri
    print("\n" + "="*50)
    print("📋 VERİ SETİ ÖZETİ")
    print("="*50)
    print(f"📅 Tarih aralığı: {sst_celsius.time[0].dt.strftime('%d %B %Y').values} - {sst_celsius.time[-1].dt.strftime('%d %B %Y').values}")
    print(f"🌍 Kapsama alanı: Global ({sst_celsius.shape[1]} x {sst_celsius.shape[2]} nokta)")
    print(f"⏱️  Zaman adımları: {sst_celsius.shape[0]} gün")
    print(f"🌡️  Sıcaklık aralığı: {float(sst_celsius.min()):.1f}°C - {float(sst_celsius.max()):.1f}°C")
    
    ds.close()
    print("\n✅ Tüm grafikler hazırlandı!")

if __name__ == "__main__":
    main()