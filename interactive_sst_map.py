#!/usr/bin/env python3
"""
İnteraktif SST Heatmap Harita Uygulaması
Folium kullanarak web tabanlı interaktif deniz sıcaklığı haritası
"""

import xarray as xr
import folium
from folium import plugins
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.cm as cm
import matplotlib.colors as mcolors
from PIL import Image
import glob
from datetime import datetime
import json
import warnings
warnings.filterwarnings('ignore')

def kelvin_to_celsius(temp_k):
    """Kelvin'i Celsius'a çevir"""
    return temp_k - 273.15

def load_sst_data():
    """SST verilerini yükle"""
    print("🌊 SST verileri yükleniyor...")
    
    nc_files = sorted(glob.glob("dataset/*.nc"))
    if not nc_files:
        print("❌ Dataset klasöründe NetCDF dosyası bulunamadı!")
        return None
    
    print(f"📁 {len(nc_files)} dosya bulundu")
    
    # Dosyaları tek tek aç ve birleştir
    datasets = []
    for file in nc_files:
        print(f"   📄 {file.split('/')[-1]} yükleniyor...")
        ds_single = xr.open_dataset(file)
        datasets.append(ds_single)
    
    # Manuel birleştirme
    ds = xr.concat(datasets, dim='time')
    
    # SST verisini al ve Celsius'a çevir
    sst_celsius = kelvin_to_celsius(ds['analysed_sst'])
    
    print(f"✅ Veri yüklendi: {sst_celsius.shape}")
    return ds, sst_celsius

def prepare_heatmap_data(sst_data, time_index=0, downsample_factor=10):
    """Heatmap için veri hazırla"""
    print(f"🗺️ Heatmap verisi hazırlanıyor (zaman: {time_index}, örnekleme: 1/{downsample_factor})...")
    
    # Belirli bir zaman dilimini seç
    sst_slice = sst_data.isel(time=time_index)
    
    # Performans için alt örnekleme
    sst_downsampled = sst_slice.isel(
        lat=slice(None, None, downsample_factor),
        lon=slice(None, None, downsample_factor)
    )
    
    # Koordinatları al
    lats = sst_downsampled.lat.values
    lons = sst_downsampled.lon.values
    temps = sst_downsampled.values
    
    # Heatmap için veri listesi oluştur
    heat_data = []
    for i, lat in enumerate(lats):
        for j, lon in enumerate(lons):
            temp = temps[i, j]
            if not np.isnan(temp):
                # Folium heatmap formatı: [lat, lon, weight]
                heat_data.append([float(lat), float(lon), float(temp)])
    
    print(f"✅ {len(heat_data)} nokta hazırlandı")
    return heat_data, lats, lons, temps

def _region_bounds(region: str):
    """Return (lat_min, lat_max, lon_min, lon_max) for known regions."""
    if region == "world":
        return -90, 90, -180, 180
    if region == "turkey":
        return 35, 46, 25, 45
    if region == "mediterranean":
        return 30, 48, -10, 42
    return -90, 90, -180, 180

def _to_rgba_image(array2d: np.ndarray, vmin: float, vmax: float, cmap_name: str = "turbo", nodata=np.nan) -> np.ndarray:
    """Map 2D float array to RGBA uint8 image using a matplotlib colormap.

    Returns HxWx4 uint8 array suitable for folium ImageOverlay.
    """
    # Normalize
    norm = mcolors.Normalize(vmin=vmin, vmax=vmax, clip=True)
    cmap = cm.get_cmap(cmap_name)
    rgba = cmap(norm(array2d))  # returns float RGBA in [0,1]
    # Set nodata transparent
    if np.isnan(nodata):
        mask = np.isnan(array2d)
        rgba[mask, 3] = 0.0
    else:
        rgba[array2d == nodata, 3] = 0.0
    # Convert to uint8
    return (rgba * 255).astype(np.uint8)

def add_continuous_overlay(m: folium.Map, sst_data: xr.DataArray, time_index: int, region: str, max_size: int = 800, opacity: float = 0.85, cmap_name: str = "turbo"):
    """Add an interpolated continuous raster (ImageOverlay) to the map.

    - max_size controls the maximum width/height of the generated PNG to keep it light-weight.
    """
    # Select time slice
    da = sst_data.isel(time=time_index)
    lat_min, lat_max, lon_min, lon_max = _region_bounds(region)
    # Clip to region
    da_reg = da.sel(lat=slice(lat_min, lat_max), lon=slice(lon_min, lon_max))
    if da_reg.size == 0:
        return
    # Determine target grid size maintaining aspect ratio
    nlat = da_reg.sizes.get('lat')
    nlon = da_reg.sizes.get('lon')
    if nlat is None or nlon is None:
        return
    aspect = nlon / max(nlat, 1)
    if aspect >= 1:
        out_w = max_size
        out_h = max(1, int(round(max_size / aspect)))
    else:
        out_h = max_size
        out_w = max(1, int(round(max_size * aspect)))
    # Prepare data for interpolation using PIL (bilinear)
    arr = da_reg.values  # shape (nlat, nlon)
    finite_mask = np.isfinite(arr)
    # Compute robust vmin/vmax from finite values only
    vmin = float(np.nanpercentile(arr, 1))
    vmax = float(np.nanpercentile(arr, 99))
    if not np.isfinite(vmin) or not np.isfinite(vmax) or vmin == vmax:
        vmin, vmax = float(np.nanmin(arr)), float(np.nanmax(arr))
    # Normalize to 0-255 for image
    norm = np.clip((arr - vmin) / (vmax - vmin + 1e-12), 0, 1)
    norm = np.where(finite_mask, norm, 0.0)
    gray8 = (norm * 255).astype(np.uint8)
    # Resize data (bilinear)
    img_gray = Image.fromarray(gray8, mode='L').resize((out_w, out_h), resample=Image.BILINEAR)
    gray_resized = np.asarray(img_gray).astype(np.float32) / 255.0
    # Resize mask (nearest) to preserve NaN regions
    mask_img = Image.fromarray((~finite_mask).astype(np.uint8) * 255, mode='L').resize((out_w, out_h), resample=Image.NEAREST)
    mask_resized = (np.asarray(mask_img) > 127)
    # Map to RGBA using colormap
    cmap = cm.get_cmap(cmap_name)
    rgba = cmap(gray_resized)  # HxWx4 float
    rgba[mask_resized, 3] = 0.0  # transparent where no data
    img = (rgba * 255).astype(np.uint8)
    # Bounds for overlay
    bounds = [[float(da_reg.lat.min()), float(da_reg.lon.min())],
              [float(da_reg.lat.max()), float(da_reg.lon.max())]]
    folium.raster_layers.ImageOverlay(
        name=f"Continuous raster ({region})",
        image=img,
        bounds=bounds,
        opacity=opacity,
        interactive=False,
        cross_origin=False
    ).add_to(m)
    # Add matching legend
    colors_hex = [matplotlib.colors.rgb2hex(cm.get_cmap(cmap_name)(x)) for x in np.linspace(0, 1, 6)]
    colormap = folium.LinearColormap(colors=colors_hex, vmin=vmin, vmax=vmax, caption='Deniz Sıcaklığı (°C) — Continuous')
    colormap.add_to(m)

def create_interactive_sst_map(ds, sst_data, time_index=0, region="world", include_continuous=True):
    """İnteraktif SST haritası oluştur"""
    print(f"🌍 İnteraktif harita oluşturuluyor ({region})...")
    
    # Bölge ayarları
    if region == "world":
        center_lat, center_lon = 0, 0
        zoom_start = 2
        downsample = 15
    elif region == "turkey":
        center_lat, center_lon = 39, 35
        zoom_start = 6
        downsample = 5
    elif region == "mediterranean":
        center_lat, center_lon = 36, 20
        zoom_start = 5
        downsample = 8
    else:
        center_lat, center_lon = 0, 0
        zoom_start = 2
        downsample = 15
    
    # Tarih bilgisi
    date_str = sst_data.time[time_index].dt.strftime("%d %B %Y").values
    
    # Temel harita oluştur
    m = folium.Map(
        location=[center_lat, center_lon],
        zoom_start=zoom_start,
        tiles='OpenStreetMap'
    )
    
    # Heatmap verisi hazırla
    heat_data, lats, lons, temps = prepare_heatmap_data(sst_data, time_index, downsample)
    
    # Heatmap katmanı ekle
    heat_map = plugins.HeatMap(
        heat_data,
        min_opacity=0.2,
        max_zoom=18,
        radius=15,
        blur=10,
        gradient={
            0.0: 'blue',
            0.2: 'cyan',
            0.4: 'lime',
            0.6: 'yellow',
            0.8: 'orange',
            1.0: 'red'
        }
    )
    
    heat_map.add_to(m)
    
    # Başlık ekle
    title_html = f'''
    <h3 align="center" style="font-size:20px"><b>Deniz Sıcaklığı Haritası</b></h3>
    <h4 align="center" style="font-size:16px">{date_str}</h4>
    <p align="center">Sıcaklık Aralığı: {np.nanmin(temps):.1f}°C - {np.nanmax(temps):.1f}°C</p>
    '''
    m.get_root().html.add_child(folium.Element(title_html))
    
    # Renk ölçeği legend ekle
    colormap = folium.LinearColormap(
        colors=['blue', 'cyan', 'lime', 'yellow', 'orange', 'red'],
        vmin=np.nanmin(temps),
        vmax=np.nanmax(temps),
        caption='Deniz Sıcaklığı (°C)'
    )
    colormap.add_to(m)

    # Continuous interpolated overlay (optional)
    if include_continuous:
        add_continuous_overlay(m, sst_data, time_index=time_index, region=region, max_size=900, opacity=0.75, cmap_name="turbo")
    
    # Farklı harita katmanları ekle (geçerli attribution ile)
    folium.TileLayer(
        tiles='https://stamen-tiles.a.ssl.fastly.net/terrain/{z}/{x}/{y}.png',
        name='Stamen Terrain',
        attr='Map tiles by Stamen Design, CC BY 3.0 — Map data © OpenStreetMap contributors'
    ).add_to(m)
    folium.TileLayer(
        tiles='https://{s}.basemaps.cartocdn.com/light_all/{z}/{x}/{y}{r}.png',
        name='CartoDB Positron',
        attr='© OpenStreetMap contributors © CARTO'
    ).add_to(m)
    folium.TileLayer(
        tiles='https://{s}.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}{r}.png',
        name='CartoDB Dark Matter',
        attr='© OpenStreetMap contributors © CARTO'
    ).add_to(m)
    
    # Katman kontrolü ekle
    folium.LayerControl().add_to(m)
    
    # Tam ekran butonu
    plugins.Fullscreen().add_to(m)
    
    # Ölçüm aracı
    plugins.MeasureControl().add_to(m)
    
    return m

def create_multi_date_map(ds, sst_data):
    """Tüm tarihleri içeren animasyonlu harita"""
    print("🎬 Çoklu tarih haritası oluşturuluyor...")
    
    # Temel harita
    m = folium.Map(
        location=[39, 35],  # Türkiye merkezi
        zoom_start=4,
        tiles='OpenStreetMap'
    )
    
    # Her tarih için heatmap verisi hazırla
    heat_data_list = []
    dates = []
    
    for i in range(sst_data.shape[0]):
        print(f"   📅 {i+1}/{sst_data.shape[0]} tarih işleniyor...")
        heat_data, _, _, _ = prepare_heatmap_data(sst_data, time_index=i, downsample_factor=20)
        heat_data_list.append(heat_data)
        
        date_str = sst_data.time[i].dt.strftime("%Y-%m-%d").values
        dates.append(date_str)
    
    # Zaman serisi heatmap plugin
    heatmap_with_time = plugins.HeatMapWithTime(
        heat_data_list,
        index=dates,
        auto_play=True,
        max_opacity=0.8,
        radius=20,
        blur=15,
        gradient={
            0.0: 'blue',
            0.2: 'cyan', 
            0.4: 'lime',
            0.6: 'yellow',
            0.8: 'orange',
            1.0: 'red'
        }
    )
    
    heatmap_with_time.add_to(m)
    
    # Başlık
    title_html = '''
    <h3 align="center" style="font-size:20px"><b>Deniz Sıcaklığı Zaman Serisi</b></h3>
    <p align="center">Animasyon kontrollerini kullanarak farklı tarihleri görüntüleyin</p>
    '''
    m.get_root().html.add_child(folium.Element(title_html))
    
    # Tam ekran ve ölçüm araçları
    plugins.Fullscreen().add_to(m)
    plugins.MeasureControl().add_to(m)
    
    return m

def create_regional_comparison_map(ds, sst_data, time_index=0):
    """Bölgesel karşılaştırma haritası"""
    print("🗺️ Bölgesel karşılaştırma haritası oluşturuluyor...")
    
    # Ana harita
    m = folium.Map(
        location=[39, 35],
        zoom_start=6,
        tiles='OpenStreetMap'
    )
    
    # Farklı bölgeler tanımla
    regions = {
        'Karadeniz': {
            'bounds': [[40.5, 27], [46.5, 42]],
            'color': 'blue',
            'data': sst_data.sel(lat=slice(40.5, 46.5), lon=slice(27, 42))
        },
        'Akdeniz': {
            'bounds': [[35, 25], [40, 37]],
            'color': 'red', 
            'data': sst_data.sel(lat=slice(35, 40), lon=slice(25, 37))
        },
        'Ege Denizi': {
            'bounds': [[36, 24], [40, 28]],
            'color': 'green',
            'data': sst_data.sel(lat=slice(36, 40), lon=slice(24, 28))
        }
    }
    
    # Her bölge için heatmap ve istatistikler
    for region_name, region_info in regions.items():
        region_data = region_info['data'].isel(time=time_index)
        
        # Bölge ortalama sıcaklığı
        avg_temp = float(region_data.mean())
        min_temp = float(region_data.min())
        max_temp = float(region_data.max())
        
        # Bölge çerçevesi
        bounds = region_info['bounds']
        folium.Rectangle(
            bounds=bounds,
            color=region_info['color'],
            fill=False,
            weight=3,
            popup=f"""
            <b>{region_name}</b><br>
            Ortalama: {avg_temp:.1f}°C<br>
            Min: {min_temp:.1f}°C<br>
            Max: {max_temp:.1f}°C
            """
        ).add_to(m)
        
        # Bölge merkezi marker
        center_lat = (bounds[0][0] + bounds[1][0]) / 2
        center_lon = (bounds[0][1] + bounds[1][1]) / 2
        
        folium.Marker(
            [center_lat, center_lon],
            popup=f"""
            <h4>{region_name}</h4>
            <p><b>Ortalama Sıcaklık:</b> {avg_temp:.1f}°C</p>
            <p><b>Min:</b> {min_temp:.1f}°C</p>
            <p><b>Max:</b> {max_temp:.1f}°C</p>
            """,
            icon=folium.Icon(color=region_info['color'].replace('blue', 'darkblue'))
        ).add_to(m)
    
    # Ana heatmap
    heat_data, _, _, _ = prepare_heatmap_data(sst_data, time_index, downsample_factor=8)
    
    heat_map = plugins.HeatMap(
        heat_data,
        min_opacity=0.3,
        radius=12,
        blur=8,
        gradient={0.0: 'blue', 0.5: 'yellow', 1.0: 'red'}
    )
    heat_map.add_to(m)
    
    # Başlık
    date_str = sst_data.time[time_index].dt.strftime("%d %B %Y").values
    title_html = f'''
    <h3 align="center" style="font-size:18px"><b>Türkiye Denizleri Karşılaştırması</b></h3>
    <h4 align="center" style="font-size:14px">{date_str}</h4>
    <p align="center">Bölgelere tıklayarak detaylı bilgi alın</p>
    '''
    m.get_root().html.add_child(folium.Element(title_html))
    
    plugins.Fullscreen().add_to(m)
    
    return m

def main():
    """Ana program"""
    print("🌊 İnteraktif SST Heatmap Harita Uygulaması")
    print("=" * 60)
    
    # Veri yükle
    ds, sst_data = load_sst_data()
    if ds is None:
        return
    
    print(f"\n📊 Veri özeti:")
    print(f"   • Zaman aralığı: {sst_data.shape[0]} gün")
    print(f"   • Spatial çözünürlük: {sst_data.shape[1]} x {sst_data.shape[2]}")
    print(f"   • Sıcaklık aralığı: {float(sst_data.min()):.1f}°C - {float(sst_data.max()):.1f}°C")
    
    # Farklı haritalar oluştur
    maps_to_create = [
        ("world", "Dünya Görünümü"),
        ("turkey", "Türkiye Odaklı"), 
        ("mediterranean", "Akdeniz Bölgesi")
    ]
    
    # Her bölge için harita oluştur
    for i, (region, description) in enumerate(maps_to_create):
        print(f"\n🗺️ {description} haritası oluşturuluyor...")
        
        # İlk gün için harita
        map_obj = create_interactive_sst_map(ds, sst_data, time_index=0, region=region)
        filename = f"sst_heatmap_{region}_day1.html"
        map_obj.save(filename)
        print(f"   ✅ {filename} kaydedildi")
        
        # Son gün için harita (karşılaştırma)
        if sst_data.shape[0] > 1:
            map_obj2 = create_interactive_sst_map(ds, sst_data, time_index=-1, region=region)
            filename2 = f"sst_heatmap_{region}_last_day.html"
            map_obj2.save(filename2)
            print(f"   ✅ {filename2} kaydedildi")
    
    # Animasyonlu zaman serisi haritası
    print(f"\n🎬 Animasyonlu zaman serisi haritası oluşturuluyor...")
    time_series_map = create_multi_date_map(ds, sst_data)
    time_series_map.save("sst_time_series_animation.html")
    print(f"   ✅ sst_time_series_animation.html kaydedildi")
    
    # Bölgesel karşılaştırma haritası
    print(f"\n🔍 Bölgesel karşılaştırma haritası oluşturuluyor...")
    regional_map = create_regional_comparison_map(ds, sst_data, time_index=0)
    regional_map.save("sst_regional_comparison.html")
    print(f"   ✅ sst_regional_comparison.html kaydedildi")
    
    # Özet
    print("\n" + "=" * 60)
    print("🎉 İNTERAKTİF HARİTALAR HAZIR!")
    print("=" * 60)
    print("Oluşturulan dosyalar:")
    print("📄 sst_heatmap_world_day1.html - Dünya görünümü (1. gün)")
    print("📄 sst_heatmap_world_last_day.html - Dünya görünümü (son gün)")
    print("📄 sst_heatmap_turkey_day1.html - Türkiye odaklı (1. gün)")
    print("📄 sst_heatmap_turkey_last_day.html - Türkiye odaklı (son gün)")
    print("📄 sst_heatmap_mediterranean_day1.html - Akdeniz bölgesi (1. gün)")
    print("📄 sst_heatmap_mediterranean_last_day.html - Akdeniz bölgesi (son gün)")
    print("📄 sst_time_series_animation.html - Animasyonlu zaman serisi")
    print("📄 sst_regional_comparison.html - Bölgesel karşılaştırma")
    print("\n💡 HTML dosyalarını web tarayıcınızda açarak interaktif haritaları görüntüleyebilirsiniz!")
    print("🔍 Haritalar üzerinde zoom, pan, katman değiştirme ve ölçüm yapabilirsiniz.")
    
    ds.close()

if __name__ == "__main__":
    main()