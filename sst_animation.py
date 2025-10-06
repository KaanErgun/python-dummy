#!/usr/bin/env python3
"""
İnteraktif SST Animasyonu
4 günlük süreçte sıcaklık değişimini animasyon olarak göster
"""

import xarray as xr
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import numpy as np
import glob
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

plt.rcParams['font.family'] = 'DejaVu Sans'

def kelvin_to_celsius(temp_k):
    """Kelvin'i Celsius'a çevir"""
    return temp_k - 273.15

def create_sst_animation():
    """SST değişimi animasyonu oluştur"""
    print("🎬 SST animasyonu hazırlanıyor...")
    
    # Verileri yükle
    nc_files = sorted(glob.glob("dataset/*.nc"))
    ds = xr.open_mfdataset(nc_files, concat_dim='time')
    sst_celsius = kelvin_to_celsius(ds['analysed_sst'])
    
    # Global görünüm için alt örnekleme (animasyon hızı için)
    sst_downsampled = sst_celsius.isel(lat=slice(None, None, 10), lon=slice(None, None, 10))
    
    print(f"📊 {sst_downsampled.shape[0]} günlük animasyon hazırlanıyor...")
    
    # Animasyon setup
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    
    # Renk skalası limitleri
    vmin, vmax = float(sst_celsius.min()), float(sst_celsius.max())
    
    # İlk frame
    lons = sst_downsampled.lon
    lats = sst_downsampled.lat
    
    im1 = ax1.imshow(sst_downsampled[0], 
                     extent=[lons.min(), lons.max(), lats.min(), lats.max()],
                     cmap='RdYlBu_r', 
                     origin='lower',
                     aspect='auto',
                     vmin=vmin, vmax=vmax)
    
    ax1.set_title('🌍 Dünya Deniz Sıcaklıkları')
    ax1.set_xlabel('Boylam (°)')
    ax1.set_ylabel('Enlem (°)')
    
    # Türkiye bölgesi
    turkey_sst = sst_celsius.sel(lat=slice(35, 46), lon=slice(25, 45))
    
    im2 = ax2.imshow(turkey_sst[0], 
                     extent=[25, 45, 35, 46],
                     cmap='RdYlBu_r', 
                     origin='lower',
                     aspect='auto',
                     vmin=vmin, vmax=vmax)
    
    ax2.set_title('🇹🇷 Türkiye Çevresi')
    ax2.set_xlabel('Boylam (°)')
    ax2.set_ylabel('Enlem (°)')
    
    # Renk çubukları
    cbar1 = plt.colorbar(im1, ax=ax1, label='Sıcaklık (°C)')
    cbar2 = plt.colorbar(im2, ax=ax2, label='Sıcaklık (°C)')
    
    # Tarih metni
    date_text = fig.suptitle('', fontsize=16, fontweight='bold')
    
    def animate(frame):
        # Global görünüm güncelle
        im1.set_array(sst_downsampled[frame])
        
        # Türkiye bölgesi güncelle
        im2.set_array(turkey_sst[frame])
        
        # Tarih güncelle
        date_str = sst_celsius.time[frame].dt.strftime("%d %B %Y - %A").values
        date_text.set_text(f'📅 {date_str}')
        
        return [im1, im2, date_text]
    
    # Animasyon oluştur
    anim = animation.FuncAnimation(fig, animate, frames=sst_celsius.shape[0], 
                                   interval=1500, blit=False, repeat=True)
    
    # Animasyonu göster
    plt.tight_layout()
    plt.show()
    
    # GIF olarak kaydet (isteğe bağlı)
    try:
        print("💾 Animasyon GIF olarak kaydediliyor...")
        anim.save('sst_animation.gif', writer='pillow', fps=0.5)
        print("✅ GIF kaydedildi: sst_animation.gif")
    except:
        print("⚠️ GIF kaydedilemedi (pillow eksik olabilir)")
    
    ds.close()
    
    return anim

def plot_temperature_evolution():
    """Sıcaklık evrimini statik grafiklerle göster"""
    print("📈 Sıcaklık evrimi analizi...")
    
    # Verileri yükle
    nc_files = sorted(glob.glob("dataset/*.nc"))
    ds = xr.open_mfdataset(nc_files, concat_dim='time')
    sst_celsius = kelvin_to_celsius(ds['analysed_sst'])
    
    # Farklı bölgeler tanımla
    regions = {
        '🌍 Küresel Ortalama': sst_celsius,
        '🇹🇷 Türkiye Çevresi': sst_celsius.sel(lat=slice(35, 46), lon=slice(25, 45)),
        '🌊 Karadeniz': sst_celsius.sel(lat=slice(41, 46), lon=slice(27, 42)),
        '🏖️ Akdeniz': sst_celsius.sel(lat=slice(35, 40), lon=slice(25, 37)),
        '⛵ Ege Denizi': sst_celsius.sel(lat=slice(36, 40), lon=slice(24, 28))
    }
    
    fig = plt.figure(figsize=(16, 12))
    
    # 1. Zaman serisi karşılaştırması
    ax1 = plt.subplot(3, 2, 1)
    dates = [sst_celsius.time[i].dt.strftime("%d %B").values for i in range(sst_celsius.shape[0])]
    colors = ['black', 'red', 'blue', 'orange', 'green']
    
    for i, (region_name, region_data) in enumerate(regions.items()):
        temps = [region_data.isel(time=t).mean().values for t in range(sst_celsius.shape[0])]
        plt.plot(dates, temps, 'o-', label=region_name, 
                linewidth=2, markersize=6, color=colors[i])
    
    plt.title('📊 Bölgesel Sıcaklık Karşılaştırması', fontweight='bold')
    plt.xlabel('Tarih')
    plt.ylabel('Ortalama Sıcaklık (°C)')
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.grid(True, alpha=0.3)
    plt.xticks(rotation=45)
    
    # 2. Günlük değişim hızları
    ax2 = plt.subplot(3, 2, 2)
    global_temps = [sst_celsius.isel(time=i).mean().values for i in range(sst_celsius.shape[0])]
    
    if len(global_temps) > 1:
        changes = [global_temps[i] - global_temps[i-1] for i in range(1, len(global_temps))]
        change_dates = dates[1:]
        
        colors_change = ['red' if x > 0 else 'blue' for x in changes]
        bars = plt.bar(change_dates, changes, color=colors_change, alpha=0.7)
        
        # Değişim büyüklüğüne göre bar yüksekliği ayarla
        for bar, change in zip(bars, changes):
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2., height + 0.001 if height > 0 else height - 0.003,
                    f'{change:.3f}°C', ha='center', va='bottom' if height > 0 else 'top', 
                    fontsize=8, fontweight='bold')
    
    plt.title('📈 Günlük Sıcaklık Değişimi', fontweight='bold')
    plt.xlabel('Tarih')
    plt.ylabel('Değişim (°C)')
    plt.axhline(y=0, color='black', linestyle='-', alpha=0.5)
    plt.grid(True, alpha=0.3)
    plt.xticks(rotation=45)
    
    # 3. Isı haritası - günler arası karşılaştırma
    ax3 = plt.subplot(3, 2, (3, 4))
    
    # Her bölge için günlük ortalamalar matrisi
    temp_matrix = []
    region_names = []
    for region_name, region_data in regions.items():
        region_temps = [region_data.isel(time=t).mean().values for t in range(sst_celsius.shape[0])]
        temp_matrix.append(region_temps)
        region_names.append(region_name)
    
    temp_matrix = np.array(temp_matrix)
    
    im = plt.imshow(temp_matrix, aspect='auto', cmap='RdYlBu_r')
    plt.colorbar(im, label='Sıcaklık (°C)')
    
    plt.title('🗓️ Bölge-Zaman Isı Haritası', fontweight='bold')
    plt.xlabel('Gün')
    plt.ylabel('Bölge')
    plt.yticks(range(len(region_names)), region_names)
    plt.xticks(range(len(dates)), dates, rotation=45)
    
    # Değerleri hücrelere yaz
    for i in range(len(region_names)):
        for j in range(len(dates)):
            plt.text(j, i, f'{temp_matrix[i, j]:.1f}', 
                    ha="center", va="center", fontweight='bold', fontsize=10)
    
    # 4. En büyük değişimlerin haritası
    ax4 = plt.subplot(3, 2, 5)
    
    # İlk ve son günün farkı
    if sst_celsius.shape[0] > 1:
        temp_diff = sst_celsius.isel(time=-1) - sst_celsius.isel(time=0)
        turkey_diff = temp_diff.sel(lat=slice(35, 46), lon=slice(25, 45))
        
        im_diff = plt.imshow(turkey_diff, 
                           extent=[25, 45, 35, 46],
                           cmap='RdBu_r', 
                           origin='lower',
                           aspect='auto')
        
        plt.colorbar(im_diff, label='Sıcaklık Değişimi (°C)')
        plt.title(f'🔄 Toplam Değişim Haritası\n({dates[0]} → {dates[-1]})', fontweight='bold')
        plt.xlabel('Boylam (°)')
        plt.ylabel('Enlem (°)')
        
        # Değişim istatistikleri
        max_increase = float(temp_diff.max())
        max_decrease = float(temp_diff.min())
        avg_change = float(temp_diff.mean())
        
        plt.text(0.02, 0.98, f'🔺 Max Artış: {max_increase:.2f}°C\n🔻 Max Azalış: {max_decrease:.2f}°C\n📊 Ort Değişim: {avg_change:.3f}°C', 
                transform=plt.gca().transAxes, verticalalignment='top',
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))
    
    # 5. Özet tablo
    ax5 = plt.subplot(3, 2, 6)
    
    summary_text = f"""
📋 4 GÜNLÜK SST ANALİZ ÖZETİ

📅 Dönem: {dates[0]} - {dates[-1]}

🌡️ SICAKLIK ARALIKLARI:
• Küresel: {float(sst_celsius.min()):.1f}°C - {float(sst_celsius.max()):.1f}°C
• Türkiye: {float(regions['🇹🇷 Türkiye Çevresi'].min()):.1f}°C - {float(regions['🇹🇷 Türkiye Çevresi'].max()):.1f}°C
• Karadeniz: {float(regions['🌊 Karadeniz'].min()):.1f}°C - {float(regions['🌊 Karadeniz'].max()):.1f}°C
• Akdeniz: {float(regions['🏖️ Akdeniz'].min()):.1f}°C - {float(regions['🏖️ Akdeniz'].max()):.1f}°C

📈 GÜNLÜK ORTALAMALAR:
"""
    
    # Her bölge için ortalama sıcaklıkları ekle
    for region_name, region_data in regions.items():
        avg_temp = float(region_data.mean())
        summary_text += f"• {region_name}: {avg_temp:.1f}°C\n"
    
    if len(global_temps) > 1:
        total_change = global_temps[-1] - global_temps[0]
        avg_daily_change = np.mean(np.abs(changes))
        summary_text += f"""
🔄 DEĞİŞİM ANALİZİ:
• Toplam Küresel Değişim: {total_change:.3f}°C
• Ortalama Günlük Değişim: {avg_daily_change:.3f}°C
• En Büyük Günlük Artış: {max(changes):.3f}°C
• En Büyük Günlük Azalış: {min(changes):.3f}°C
        """
    
    plt.text(0.05, 0.95, summary_text, transform=plt.gca().transAxes, 
             verticalalignment='top', fontfamily='monospace', fontsize=9,
             bbox=dict(boxstyle="round,pad=0.5", facecolor="lightyellow", alpha=0.9))
    plt.axis('off')
    
    plt.tight_layout()
    plt.show()
    
    ds.close()

def main():
    """Ana fonksiyon"""
    print("🎬 SST Animasyon ve Zaman Serisi Analizi")
    print("=" * 50)
    
    # Statik analiz
    plot_temperature_evolution()
    
    # Animasyon
    print("\n🎬 İnteraktif animasyon başlatılıyor...")
    print("💡 Animasyonu kapatmak için pencereyi kapatın.")
    
    anim = create_sst_animation()
    
    print("\n✅ Analiz tamamlandı!")

if __name__ == "__main__":
    main()