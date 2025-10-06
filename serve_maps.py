#!/usr/bin/env python3
"""
Basit yerel sunucu: Üretilen HTML harita dosyalarını listeleyip servis eder.
Kullanım:
  /Users/kaanergun/python-dummy/.venv/bin/python serve_maps.py --open --port 8000
"""

from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler
import socket
import os
import sys
import glob
import argparse
import webbrowser
from urllib.parse import unquote

ROOT = os.path.abspath(os.path.dirname(__file__))

HTML_PATTERNS = [
    "sst_*.html",
    "*visualization*.html",
    "*comparison*.html",
    "*animation*.html",
]

INDEX_STYLE = """
<style>
body { font-family: -apple-system, BlinkMacSystemFont, Segoe UI, Roboto, Arial, sans-serif; margin: 24px; }
h1 { margin-bottom: 8px; }
.grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(320px, 1fr)); gap: 16px; }
.card { border: 1px solid #e5e7eb; border-radius: 10px; padding: 14px; box-shadow: 0 1px 2px rgba(0,0,0,0.04); }
.card h3 { margin: 0 0 6px 0; font-size: 16px; }
.card p { margin: 6px 0; color: #555; font-size: 13px; }
.card a { display: inline-block; margin-top: 8px; text-decoration: none; background: #2563eb; color: white; padding: 8px 10px; border-radius: 6px; }
.small { color: #6b7280; font-size: 12px; }
header { display:flex; align-items:center; justify-content:space-between; }
.search { padding:8px 10px; border:1px solid #e5e7eb; border-radius:8px; width:260px; }
footer { margin-top: 24px; color:#6b7280; font-size:12px; }
</style>
<script>
function filterCards() {
  const q = document.getElementById('q').value.toLowerCase();
  document.querySelectorAll('.card').forEach(c => {
    const t = c.getAttribute('data-name').toLowerCase();
    c.style.display = t.includes(q) ? 'block' : 'none';
  });
}
</script>
"""


def find_maps():
    files = set()
    for pat in HTML_PATTERNS:
        for p in glob.glob(os.path.join(ROOT, pat)):
            files.add(os.path.basename(p))
    # Ayrıca kökteki diğer html dosyalarını da ekle (ancak gizli dosyalar hariç)
    for p in glob.glob(os.path.join(ROOT, "*.html")):
        files.add(os.path.basename(p))
    return sorted(files)


def build_index(host, port):
    files = find_maps()
    if not files:
        body = "<p>Henüz oluşturulmuş harita bulunamadı. Önce interactive_sst_map.py scriptini çalıştırın.</p>"
    else:
        cards = []
        for f in files:
            name = f.replace("_", " ")
            cards.append(f"""
            <div class="card" data-name="{f}">
              <h3>{name}</h3>
              <p class="small">/ {f}</p>
              <a href="/{f}" target="_blank">Haritayı Aç</a>
            </div>
            """)
        body = f"<div class=grid>{''.join(cards)}</div>"

    return f"""
<!doctype html>
<html lang="tr">
  <head>
    <meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>SST Harita Sunucusu</title>
    {INDEX_STYLE}
  </head>
  <body>
    <header>
      <div>
        <h1>SST Harita Sunucusu</h1>
        <div class="small">http://{host}:{port}</div>
      </div>
      <input id="q" class="search" type="search" placeholder="Ara (ör. turkey, world, mediterranean)" oninput="filterCards()" />
    </header>
    <hr>
    {body}
    <footer>
      <p>Bu sayfa yerel dizindeki HTML dosyalarını listeler. Yeni dosya ürettikten sonra sayfayı yenileyin.</p>
    </footer>
  </body>
</html>
"""


class MapsHandler(SimpleHTTPRequestHandler):
    def do_GET(self):
        # Kök path için özel index üret
        if self.path in ("/", "" , "/index.html"):
            host, port = self.server.server_address
            html = build_index(host if host not in ("0.0.0.0", "::") else "localhost", port)
            data = html.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        # Diğer tüm istekler için standart statik servis
        return super().do_GET()


def pick_port(preferred: int) -> int:
    # Tercih edilen port meşgulse bir sonraki 10 porta bak
    for p in [preferred] + list(range(preferred + 1, preferred + 11)):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("", p))
                return p
            except OSError:
                continue
    return preferred


def main():
    parser = argparse.ArgumentParser(description="SST HTML haritaları için basit yerel sunucu")
    parser.add_argument("--port", type=int, default=8000, help="Dinlenecek port (varsayılan: 8000)")
    parser.add_argument("--open", action="store_true", help="Sunucu başladıktan sonra tarayıcıyı aç")
    args = parser.parse_args()

    os.chdir(ROOT)

    port = pick_port(args.port)
    server_address = ("0.0.0.0", port)
    httpd = ThreadingHTTPServer(server_address, MapsHandler)
    sa = httpd.socket.getsockname()
    url = f"http://localhost:{sa[1]}"  # local erişim linki

    print("=" * 60)
    print(f"SST Harita Sunucusu çalışıyor: {url}")
    print("CTRL+C ile durdurabilirsiniz.")
    print("=" * 60)

    if args.open:
        try:
            webbrowser.open(url)
        except Exception as e:
            print(f"Tarayıcı açılamadı: {e}")

    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nSunucu durduruluyor...")
    finally:
        httpd.server_close()


if __name__ == "__main__":
    main()
