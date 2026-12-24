"""A small page for drawing golden rectangles on the photos by hand.   python trainer/trainer.py

Runs only on this computer. Everything drawn is saved in trainer/my_eye.json.
"""
import json
import os
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote

HERE, PORT = Path(__file__).parent, 8765
IMAGES, SAVED = HERE.parent / 'images', HERE / 'my_eye.json'
FOLDERS = {'straightened': 'Buildings', 'paintings': 'Paintings', 'statues': 'Statues', 'nature': 'Nature'}
FIRST = 'Taj_Mahal', 'Parthenon', 'Persian_Mosque', 'Santa_Maria_Novella', 'Palazzo_Rucellai_engraving'


def photos():
    out = []
    for folder, group in FOLDERS.items():
        files = sorted((IMAGES / folder).glob('*.jpg'), key=lambda f: (f.stem not in FIRST, FIRST.index(f.stem) if f.stem in FIRST else 0, f.stem))
        out += [dict(id=f'{folder}/{f.name}', group=group, name=f.stem.lstrip('0123456789_').replace('_', ' ') or f.stem) for f in files]
    return out


class Page(BaseHTTPRequestHandler):
    def reply(self, body, kind='application/json', code=200):
        self.send_response(code)
        self.send_header('Content-Type', kind); self.send_header('Content-Length', str(len(body))); self.send_header('Cache-Control', 'no-cache')
        self.end_headers(); self.wfile.write(body)

    def do_GET(self):
        path = unquote(self.path.split('?')[0])
        if path == '/':
            self.reply((HERE / 'trainer.html').read_bytes(), 'text/html; charset=utf-8')
        elif path == '/photos':
            self.reply(json.dumps(photos()).encode())
        elif path == '/saved':
            self.reply(SAVED.read_bytes() if SAVED.exists() else b'{}')
        elif path.startswith('/image/') and path[7:] in {p['id'] for p in photos()}:
            self.reply((IMAGES / path[7:]).read_bytes(), 'image/jpeg')
        else:
            self.reply(b'{}', code=404)

    def do_POST(self):
        here = self.headers.get('Origin') in (f'http://127.0.0.1:{PORT}', f'http://localhost:{PORT}')      # only this page may save
        if self.path != '/save' or not here:
            return self.reply(b'{}', code=403)
        data = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        new = SAVED.with_suffix('.tmp')
        new.write_text(json.dumps(data, indent=1), encoding='utf8'); os.replace(new, SAVED)      # never leaves half a file
        self.reply(b'{"ok": true}')

    def log_message(self, *_):
        pass


if __name__ == '__main__':
    print(f'Open http://127.0.0.1:{PORT}   (Ctrl+C to stop)')
    if not os.environ.get('NO_BROWSER'):
        webbrowser.open(f'http://127.0.0.1:{PORT}')
    ThreadingHTTPServer(('127.0.0.1', PORT), Page).serve_forever()
