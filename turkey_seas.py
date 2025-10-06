#!/usr/bin/env python3
"""
Türkiye Çevresi Deniz Sıcaklıkları
Akdeniz, Karadeniz, Ege ve Marmara denizlerinin sıcaklık haritaları
"""

import xarray as xr
import matplotlib.pyplot as plt
import numpy as np
import glob
import warnings
warnings.filterwarnings('ignore')

plt.rcParams['font.family'] = 'DejaVu Sans'

def kelvin_to_celsius(temp_k):
    """Kelvin'i Celsius'a çevir"""
    return temp_k - 273.15

def plot_turkey_seas():
    """Türkiye çevresindeki denizlerin sıcaklık haritası"""
    print("🇹🇷 Türkiye çevresindeki denizleri analiz ediyorum...")
    
    # Verileri yükle
    nc_files = sorted(glob.glob("dataset/*.nc"))
    ds = xr.open_mfdataset(nc_files, concat_dim='time')
    sst_celsius = kelvin_to_celsius(ds['analysed_sst'])
    
    # Türkiye çevresi koordinatları
    turkey_region = sst_celsius.sel(
        lat=slice(35, 46),    # 35°K - 46°K enlem
        lon=slice(25, 45)     # 25°D - 45°D boylam
    )
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle('🇹🇷 Türkiye Çevresindeki Denizlerin Sıcaklıkları', fontsize=18, fontweight='bold')
    
    # Her gün için harita
    for i in range(min(4, turkey_region.shape[0])):
        row = i // 2
        col = i % 2
        
        sst_day = turkey_region.isel(time=i)
        date_str = turkey_region.time[i].dt.strftime("%d %B %Y").values
        
        # Harita çiz
        im = axes[row, col].imshow(sst_day, 
                                  extent=[25, 45, 35, 46],
                                  cmap='RdYlBu_r', 
                                  origin='lower',
                                  aspect='auto')
        
        axes[row, col].set_title(f'📅 {date_str}', fontsize=12, fontweight='bold')
        axes[row, col].set_xlabel('Boylam (°D)', fontsize=10)
        axes[row, col].set_ylabel('Enlem (°K)', fontsize=10)
        
        # Deniz isimlerini ekle
        axes[row, col].text(27, 41, '🌊 KARADENİZ', fontsize=10, fontweight='bold', 
                           bbox=dict(boxstyle="round,pad=0.3", facecolor="lightblue", alpha=0.8))
        axes[row, col].text(35, 36, '🏖️ AKDENİZ', fontsize=10, fontweight='bold',
                           bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow", alpha=0.8))
        axes[row, col].text(26, 38, '⛵ EGE', fontsize=8, fontweight='bold',
                           bbox=dict(boxstyle="round,pad=0.2", facecolor="lightgreen", alpha=0.8))
        
        # Grid ve estetik
        axes[row, col].grid(True, alpha=0.3)
        axes[row, col].tick_params(labelsize=8)
        
        # Renk çubuğu
        cbar = plt.colorbar(im, ax=axes[row, col], shrink=0.8)
        cbar.set_label('Sıcaklık (°C)', fontsize=10)
    
    plt.tight_layout()
    plt.show()
    
    # İstatistikler
    plot_turkey_stats(turkey_region)
    
    ds.close()

def plot_turkey_stats(turkey_data):
    """Türkiye çevresindeki denizlerin istatistikleri"""
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle('🇹🇷 Türkiye Denizleri - Detaylı Analiz', fontsize=16, fontweight='bold')
    
    # 1. Günlük ortalama sıcaklıklar
    axes[0, 0].set_title('📊 Günlük Ortalama Sıcaklıklar', fontweight='bold')
    dates = [turkey_data.time[i].dt.strftime("%d %B").values for i in range(turkey_data.shape[0])]
    daily_temps = [turkey_data.isel(time=i).mean().values for i in range(turkey_data.shape[0])]
    
    axes[0, 0].plot(dates, daily_temps, 'ro-', linewidth=3, markersize=8)
    axes[0, 0].set_ylabel('Ortalama Sıcaklık (°C)')
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].tick_params(axis='x', rotation=45)
    
    # 2. Sıcaklık dağılımı
    axes[0, 1].set_title('🌡️ Sıcaklık Dağılım Histogramı', fontweight='bold')
    all_temps = turkey_data.values.flatten()
    all_temps = all_temps[~np.isnan(all_temps)]
    
    axes[0, 1].hist(all_temps, bins=30, alpha=0.7, color='skyblue', edgecolor='black')
    axes[0, 1].set_xlabel('Sıcaklık (°C)')
    axes[0, 1].set_ylabel('Frekans')
    axes[0, 1].grid(True, alpha=0.3)
    
    # 3. En sıcak ve soğuk noktalar
    axes[0, 2].set_title('🔥❄️ Ekstrem Değerler', fontweight='bold')
    
    # Her gün için min/max
    daily_mins = [turkey_data.isel(time=i).min().values for i in range(turkey_data.shape[0])]
    daily_maxs = [turkey_data.isel(time=i).max().values for i in range(turkey_data.shape[0])]
    
    axes[0, 2].plot(dates, daily_maxs, 'r-', label='En Sıcak', linewidth=2, marker='o')
    axes[0, 2].plot(dates, daily_mins, 'b-', label='En Soğuk', linewidth=2, marker='o')
    axes[0, 2].fill_between(dates, daily_mins, daily_maxs, alpha=0.3, color='gray')
    axes[0, 2].set_ylabel('Sıcaklık (°C)')
    axes[0, 2].legend()
    axes[0, 2].grid(True, alpha=0.3)
    axes[0, 2].tick_params(axis='x', rotation=45)
    
    # 4. Bölgesel karşılaştırma (Kuzey vs Güney)
    axes[1, 0].set_title('🧭 Kuzey vs Güney Karşılaştırması', fontweight='bold')
    
    # Kuzey (Karadeniz): lat > 41
    # Güney (Akdeniz): lat < 40
    north_data = turkey_data.sel(lat=slice(41, 46))
    south_data = turkey_data.sel(lat=slice(35, 40))
    
    north_temps = [north_data.isel(time=i).mean().values for i in range(turkey_data.shape[0])]
    south_temps = [south_data.isel(time=i).mean().values for i in range(turkey_data.shape[0])]
    
    axes[1, 0].plot(dates, north_temps, 'b-o', label='🌊 Karadeniz (Kuzey)', linewidth=2)
    axes[1, 0].plot(dates, south_temps, 'r-o', label='🏖️ Akdeniz (Güney)', linewidth=2)
    axes[1, 0].set_ylabel('Ortalama Sıcaklık (°C)')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].tick_params(axis='x', rotation=45)
    
    # 5. Sıcaklık değişim hızı
    axes[1, 1].set_title('📈 Günlük Sıcaklık Değişimi', fontweight='bold')
    
    if len(daily_temps) > 1:
        temp_changes = [daily_temps[i] - daily_temps[i-1] for i in range(1, len(daily_temps))]
        change_dates = dates[1:]
        
        colors = ['red' if x > 0 else 'blue' for x in temp_changes]
        bars = axes[1, 1].bar(change_dates, temp_changes, color=colors, alpha=0.7)
        axes[1, 1].set_ylabel('Sıcaklık Değişimi (°C)')
        axes[1, 1].axhline(y=0, color='black', linestyle='-', alpha=0.5)
        axes[1, 1].grid(True, alpha=0.3)
        axes[1, 1].tick_params(axis='x', rotation=45)
        
        # Pozitif/negatif değişim sayıları
        pos_changes = sum(1 for x in temp_changes if x > 0)
        neg_changes = sum(1 for x in temp_changes if x < 0)
        axes[1, 1].text(0.02, 0.98, f'🔺 Artış: {pos_changes} gün\n🔻 Azalış: {neg_changes} gün', 
                       transform=axes[1, 1].transAxes, verticalalignment='top',
                       bbox=dict(boxstyle="round,pad=0.3", facecolor="lightblue", alpha=0.8))
    
    # 6. Özet istatistikler
    axes[1, 2].set_title('📋 Özet İstatistikler', fontweight='bold')
    
    stats_text = f"""
🌡️ SICAKLIK İSTATİSTİKLERİ

📊 Genel:
   • En Soğuk: {all_temps.min():.1f}°C
   • En Sıcak: {all_temps.max():.1f}°C
   • Ortalama: {all_temps.mean():.1f}°C
   • Medyan: {np.median(all_temps):.1f}°C

🌊 Karadeniz Ort: {np.nanmean(north_temps):.1f}°C
🏖️ Akdeniz Ort: {np.nanmean(south_temps):.1f}°C

📈 Değişim:
   • Maks Artış: {max(temp_changes) if len(daily_temps) > 1 else 0:.2f}°C
   • Maks Azalış: {min(temp_changes) if len(daily_temps) > 1 else 0:.2f}°C

📅 Veri Periyodu: {turkey_data.shape[0]} gün
🗺️ Alan: {turkey_data.shape[1]}×{turkey_data.shape[2]} nokta
    """
    
    axes[1, 2].text(0.05, 0.95, stats_text, transform=axes[1, 2].transAxes, 
                   verticalalignment='top', fontfamily='monospace', fontsize=10,
                   bbox=dict(boxstyle="round,pad=0.5", facecolor="lightyellow", alpha=0.9))
    axes[1, 2].axis('off')
    
    plt.tight_layout()
    plt.show()

def main():
    """Ana fonksiyon"""
    print("🇹🇷 Türkiye Çevresindeki Denizlerin Sıcaklık Analizi")
    print("=" * 60)
    
    plot_turkey_seas()
    
    print("\n✅ Türkiye odaklı analiz tamamlandı!")
    print("🌊 Karadeniz, Akdeniz, Ege ve Marmara denizlerinin")
    print("📊 sıcaklık verileri görselleştirildi.")

if __name__ == "__main__":
    main()