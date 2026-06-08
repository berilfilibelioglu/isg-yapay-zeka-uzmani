"""
Basit HTTP sunucusu - Frontend'i localhost:3000 da sunmak için
"""
from http.server import HTTPServer, SimpleHTTPRequestHandler
import os

class MyHTTPRequestHandler(SimpleHTTPRequestHandler):
    def do_GET(self):
        if self.path == '/':
            self.path = '/index.html'
        return SimpleHTTPRequestHandler.do_GET(self)

    def end_headers(self):
        self.send_header('Access-Control-Allow-Origin', '*')
        self.send_header('Access-Control-Allow-Methods', 'GET, POST, OPTIONS')
        self.send_header('Access-Control-Allow-Headers', 'Content-Type')
        super().end_headers()

if __name__ == '__main__':
    # Frontend klasörüne geç
    frontend_path = os.path.join(os.path.dirname(__file__), '.')
    os.chdir(frontend_path)
    
    server_address = ('', 3000)
    httpd = HTTPServer(server_address, MyHTTPRequestHandler)
    
    print("=" * 60)
    print("🌐 Frontend Sunucusu Başlatıldı!")
    print("=" * 60)
    print("📍 Adres: http://localhost:3000")
    print("🔴 Durdurmak için: Ctrl + C")
    print("=" * 60)
    
    httpd.serve_forever()
