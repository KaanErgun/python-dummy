#!/usr/bin/env python3
"""
SST Verileri - Herkesin Anlayabileceği Görselleştirme
Deniz Sıcaklıklarını Basit ve Anlaşılır Şekilde Göster
"""

import xarray as xr
import matplotlib.pyplot as plt
import numpy as np
import glob
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

def load_sst_data():
    """SST verilerini yükle ve işle"""
    print("Veri yukleniyor...")
    
    nc_files = sorted(glob.glob("dataset/*.nc"))
    if not nc_files:
        print("HATA: Dataset klasoründe NetCDF dosyasi bulunamadi!")
        return None, None
    
    print(f"{len(nc_files)} dosya bulundu")
    
    # Dosyaları tek tek aç ve birleştir
    datasets = []
    for file in nc_files:
        ds_single = xr.open_dataset(file)
        datasets.append(ds_single)
    
    # Manuel birleştirme
    ds = xr.concat(datasets, dim='time')
    
    # SST verisini al ve Celsius'a çevir
    sst_celsius = ds['analysed_sst'] - 273.15
    
    print(f"Veri boyutu: {sst_celsius.shape}")
    print(f"Tarih araligi: {sst_celsius.time[0].dt.strftime('%d %B %Y').values} - {sst_celsius.time[-1].dt.strftime('%d %B %Y').values}")
    
    return ds, sst_celsius

def plot_world_maps(sst_data):
    """Dünya haritaları - 4 günlük süreç"""
    print("\n=== DUNYA DENIZ SICAKLIKLARI ===")
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    fig.suptitle('DUNYA DENİZ SICAKLIKLARI - 4 GUNLUK SURECIN TAKIBI', 
                 fontsize=16, fontweight='bold')
    
    for i in range(min(4, sst_data.shape[0])):
        row = i // 2
        col = i % 2
        
        sst_day = sst_data.isel(time=i)
        date_str = sst_data.time[i].dt.strftime("%d %B %Y - %A").values
        
        im = axes[row, col].imshow(sst_day, cmap='RdYlBu_r', origin='lower')
        axes[row, col].set_title(f'{date_str}', fontsize=12, fontweight='bold')
        axes[row, col].set_xlabel('Boylam')
        axes[row, col].set_ylabel('Enlem')
        
        # Renk çubuğu
        cbar = plt.colorbar(im, ax=axes[row, col], shrink=0.8)
        cbar.set_label('Sicaklik (°C)', fontsize=10)
        
        # Sıcaklık istatistikleri
        min_temp = float(sst_day.min())
        max_temp = float(sst_day.max())
        avg_temp = float(sst_day.mean())
        
        stats_text = f'Min: {min_temp:.1f}°C\nMax: {max_temp:.1f}°C\nOrt: {avg_temp:.1f}°C'
        axes[row, col].text(0.02, 0.98, stats_text, transform=axes[row, col].transAxes,
                           verticalalignment='top', fontsize=9, fontweight='bold',
                           bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))
    
    plt.tight_layout()
    plt.show()

def plot_turkey_region(sst_data):
    """Türkiye çevresi detaylı analiz"""
    print("\n=== TURKIYE CEVRESI DENIZLER ===")
    
    # Türkiye bölgesi
    turkey_sst = sst_data.sel(lat=slice(35, 46), lon=slice(25, 45))
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    fig.suptitle('TURKIYE CEVRESI - KARADENIZ, AKDENIZ, EGE DENIZI', 
                 fontsize=16, fontweight='bold')
    
    for i in range(min(4, turkey_sst.shape[0])):
        row = i // 2
        col = i % 2
        
        turkey_day = turkey_sst.isel(time=i)
        date_str = turkey_sst.time[i].dt.strftime("%d %B %Y").values
        
        im = axes[row, col].imshow(turkey_day, 
                                  extent=[25, 45, 35, 46],
                                  cmap='RdYlBu_r', 
                                  origin='lower')
        
        axes[row, col].set_title(f'{date_str}', fontsize=12, fontweight='bold')
        axes[row, col].set_xlabel('Boylam (Derece)')
        axes[row, col].set_ylabel('Enlem (Derece)')
        
        # Deniz isimlerini ekle
        axes[row, col].text(30, 42, 'KARADENIZ', fontsize=11, fontweight='bold',
                           bbox=dict(boxstyle="round,pad=0.3", facecolor="lightblue", alpha=0.9))
        axes[row, col].text(32, 36.5, 'AKDENIZ', fontsize=11, fontweight='bold',
                           bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow", alpha=0.9))
        axes[row, col].text(26, 38, 'EGE', fontsize=9, fontweight='bold',
                           bbox=dict(boxstyle="round,pad=0.2", facecolor="lightgreen", alpha=0.9))
        
        # Grid
        axes[row, col].grid(True, alpha=0.3)
        
        # Renk çubuğu
        cbar = plt.colorbar(im, ax=axes[row, col], shrink=0.8)
        cbar.set_label('Sicaklik (°C)', fontsize=10)
        
        # İstatistikler
        min_temp = float(turkey_day.min())
        max_temp = float(turkey_day.max())
        avg_temp = float(turkey_day.mean())
        
        stats_text = f'Min: {min_temp:.1f}°C\nMax: {max_temp:.1f}°C\nOrt: {avg_temp:.1f}°C'
        axes[row, col].text(0.02, 0.02, stats_text, transform=axes[row, col].transAxes,
                           verticalalignment='bottom', fontsize=9, fontweight='bold',
                           bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))
    
    plt.tight_layout()
    plt.show()

def plot_statistics_and_trends(sst_data):
    """İstatistikler ve eğilimler"""
    print("\n=== SICAKLIK ANALIZI VE ISTATISTIKLER ===")
    
    fig = plt.figure(figsize=(16, 12))
    
    # 1. Günlük ortalama sıcaklıklar
    ax1 = plt.subplot(3, 2, 1)
    dates = [sst_data.time[i].dt.strftime("%d %B").values for i in range(sst_data.shape[0])]
    global_temps = [sst_data.isel(time=i).mean().values for i in range(sst_data.shape[0])]
    
    plt.plot(dates, global_temps, 'ro-', linewidth=3, markersize=8)
    plt.title('GUNLUK ORTALAMA DENIZ SICAKLIKLARI', fontweight='bold')
    plt.xlabel('Tarih')
    plt.ylabel('Ortalama Sicaklik (°C)')
    plt.grid(True, alpha=0.3)
    plt.xticks(rotation=45)
    
    # Değerleri grafik üzerine yaz
    for i, (date, temp) in enumerate(zip(dates, global_temps)):
        plt.text(i, temp + 0.1, f'{temp:.2f}°C', ha='center', fontweight='bold')
    
    # 2. Sıcaklık dağılımı
    ax2 = plt.subplot(3, 2, 2)
    all_temps = sst_data.values.flatten()
    all_temps = all_temps[~np.isnan(all_temps)]
    
    plt.hist(all_temps, bins=40, alpha=0.7, color='skyblue', edgecolor='black')
    plt.title('SICAKLIK DAGILIMI', fontweight='bold')
    plt.xlabel('Sicaklik (°C)')
    plt.ylabel('Nokta Sayisi')
    plt.grid(True, alpha=0.3)
    
    # 3. Türkiye bölgesi karşılaştırması
    ax3 = plt.subplot(3, 2, 3)
    
    # Farklı denizler
    karadeniz = sst_data.sel(lat=slice(41, 46), lon=slice(27, 42))
    akdeniz = sst_data.sel(lat=slice(35, 40), lon=slice(25, 37))
    
    karadeniz_temps = [karadeniz.isel(time=i).mean().values for i in range(sst_data.shape[0])]
    akdeniz_temps = [akdeniz.isel(time=i).mean().values for i in range(sst_data.shape[0])]
    
    plt.plot(dates, karadeniz_temps, 'b-o', label='KARADENIZ', linewidth=2, markersize=6)
    plt.plot(dates, akdeniz_temps, 'r-o', label='AKDENIZ', linewidth=2, markersize=6)
    
    plt.title('KARADENIZ vs AKDENIZ', fontweight='bold')
    plt.xlabel('Tarih')
    plt.ylabel('Ortalama Sicaklik (°C)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.xticks(rotation=45)
    
    # 4. Günlük değişimler
    ax4 = plt.subplot(3, 2, 4)
    
    if len(global_temps) > 1:
        changes = [global_temps[i] - global_temps[i-1] for i in range(1, len(global_temps))]
        change_dates = dates[1:]
        
        colors = ['red' if x > 0 else 'blue' for x in changes]
        bars = plt.bar(change_dates, changes, color=colors, alpha=0.7)
        
        plt.title('GUNLUK SICAKLIK DEGISIMI', fontweight='bold')
        plt.xlabel('Tarih')
        plt.ylabel('Degisim (°C)')
        plt.axhline(y=0, color='black', linestyle='-', alpha=0.5)
        plt.grid(True, alpha=0.3)
        plt.xticks(rotation=45)
        
        # Değişim değerlerini bar üzerine yaz
        for bar, change in zip(bars, changes):
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2., 
                    height + 0.001 if height > 0 else height - 0.002,
                    f'{change:.3f}', ha='center', va='bottom' if height > 0 else 'top',
                    fontsize=8, fontweight='bold')
    
    # 5. Sıcaklık kategorileri
    ax5 = plt.subplot(3, 2, 5)
    
    temp_ranges = ['Cok Soguk\n(<5°C)', 'Soguk\n(5-15°C)', 'Ilik\n(15-25°C)', 'Sicak\n(>25°C)']
    temp_counts = [
        np.sum(all_temps < 5),
        np.sum((all_temps >= 5) & (all_temps < 15)),
        np.sum((all_temps >= 15) & (all_temps < 25)),
        np.sum(all_temps >= 25)
    ]
    
    colors_cat = ['lightblue', 'lightgreen', 'orange', 'red']
    bars = plt.bar(temp_ranges, temp_counts, color=colors_cat, alpha=0.8)
    
    plt.title('SICAKLIK KATEGORILERI', fontweight='bold')
    plt.ylabel('Nokta Sayisi')
    
    # Yüzdelik oranları ekle
    total_points = len(all_temps)
    for bar, count in zip(bars, temp_counts):
        percentage = (count / total_points) * 100
        plt.text(bar.get_x() + bar.get_width()/2., bar.get_height() + total_points * 0.01,
                f'{count:,}\n({percentage:.1f}%)', ha='center', va='bottom',
                fontsize=9, fontweight='bold')
    
    # 6. Özet tablo
    ax6 = plt.subplot(3, 2, 6)
    
    summary_text = f"""
DENIZ SICAKLIGI ANALIZ OZETI

GENEL ISTATISTIKLER:
• En Soguk: {all_temps.min():.1f}°C
• En Sicak: {all_temps.max():.1f}°C  
• Ortalama: {all_temps.mean():.1f}°C
• Medyan: {np.median(all_temps):.1f}°C

BOLGESEL ORTALAMALAR:
• Karadeniz: {np.mean(karadeniz_temps):.1f}°C
• Akdeniz: {np.mean(akdeniz_temps):.1f}°C
• Fark: {np.mean(akdeniz_temps) - np.mean(karadeniz_temps):.1f}°C

ZAMAN SERISI:
• Toplam Gun: {sst_data.shape[0]}
• Baslangic: {dates[0]}
• Bitis: {dates[-1]}
"""
    
    if len(global_temps) > 1:
        total_change = global_temps[-1] - global_temps[0]
        max_daily_change = max(np.abs(changes))
        summary_text += f"""
DEGISIM ANALIZI:
• Toplam Degisim: {total_change:.3f}°C
• Max Gunluk Degisim: {max_daily_change:.3f}°C
        """
    
    plt.text(0.05, 0.95, summary_text, transform=plt.gca().transAxes,
             verticalalignment='top', fontfamily='monospace', fontsize=10,
             bbox=dict(boxstyle="round,pad=0.5", facecolor="lightyellow", alpha=0.9))
    plt.axis('off')
    
    plt.tight_layout()
    plt.show()

def main():
    """Ana program"""
    print("=" * 60)
    print("DENIZ SICAKLIK VERILERI GORSELLESTIRME PROGRAMI")
    print("Sea Surface Temperature (SST) Analizi")
    print("=" * 60)
    
    # Verileri yükle
    ds, sst_celsius = load_sst_data()
    if ds is None:
        return
    
    print("\nGrafikler hazirlaniyor...")
    
    # 1. Dünya haritaları
    plot_world_maps(sst_celsius)
    
    # 2. Türkiye bölgesi
    plot_turkey_region(sst_celsius)
    
    # 3. İstatistikler
    plot_statistics_and_trends(sst_celsius)
    
    print("\n" + "=" * 60)
    print("ANALIZ TAMAMLANDI!")
    print("=" * 60)
    print("Olusturulan Gorseller:")
    print("1. Dunya deniz sicaklik haritalari (4 gun)")
    print("2. Turkiye cevresi detay haritalari")
    print("3. Istatistiksel analizler ve trendler")
    print("\nVeriler basariyla gorsellestirildi!")
    
    ds.close()

if __name__ == "__main__":
    main()