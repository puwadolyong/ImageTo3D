"""Local web server: python app/server.py [--port 8765] [--lan] [--no-browser]"""
import argparse
import base64
import binascii
import io
import json
import os
import sys
import threading
import uuid
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, quote, urlparse

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)  # the embedded Python ignores the script folder

from app.setup import RESTART, InputError, Setup, absent_modules, load_config  # noqa: E402

WEB = os.path.join(ROOT, 'app', 'web')
STATIC = {'/': ('index.html', 'text/html; charset=utf-8'), '/setup': ('setup.html', 'text/html; charset=utf-8'),
          '/setup.js': ('setup.js', 'text/javascript; charset=utf-8'), '/app.js': ('app.js', 'text/javascript; charset=utf-8'),
          '/viewer.js': ('viewer.js', 'text/javascript; charset=utf-8'), '/rig.js': ('rig.js', 'text/javascript; charset=utf-8'), '/style.css': ('style.css', 'text/css; charset=utf-8')}
MAX_BODY = 60 * 2**20
MAX_MODEL = 600 * 2**20
LOOPBACK = ('127.0.0.1', '::1', '::ffff:127.0.0.1')


def load_studio():
    """The program itself. Its libraries may not be installed yet, so they are only imported here."""
    global Image, fbx, FILES, ID, SIDE_NAMES
    from PIL import Image
    from app import fbx
    from app.studio import FILES, ID, SIDE_NAMES, Studio
    return Studio(load_config())


class Handler(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'
    studio = None  # None while libraries are missing: then only the setup page works
    installer = None
    lan = False

    def log_message(self, *args):
        pass

    def reply(self, status, body=b'', kind='application/json; charset=utf-8', headers=()):
        if not isinstance(body, bytes):
            body = json.dumps(body, ensure_ascii=False).encode()
        self.send_response(status)
        for key, value in (('Content-Type', kind), ('Content-Length', str(len(body))), ('Cache-Control', 'no-store'),
                           ('X-Content-Type-Options', 'nosniff'), *headers):
            self.send_header(key, value)
        self.end_headers()
        self.wfile.write(body)

    def allowed(self):
        """Refuse other web sites that try to reach this server through the user's browser."""
        host = (self.headers.get('Host') or '').lower()
        if not self.lan and host.rsplit(':', 1)[0] not in ('127.0.0.1', 'localhost'):
            return False
        origin = self.headers.get('Origin')
        return origin is None or urlparse(origin).netloc.lower() == host

    def do_GET(self):
        if not self.allowed():
            return self.reply(403, dict(error='forbidden'))
        url = urlparse(self.path)
        if url.path == '/' and not self.studio:
            return self.reply(302, headers=[('Location', '/setup')])
        if url.path == '/api/setup':
            return self.reply(200, dict(self.installer.status(), local=self.client_address[0] in LOOPBACK, can_enter=bool(self.studio)))
        if url.path in STATIC:
            name, kind = STATIC[url.path]
            with open(os.path.join(WEB, name), 'rb') as f:
                return self.reply(200, f.read(), kind)
        if not self.studio:
            return self.reply(503, dict(error='ยังติดตั้งโปรแกรมไม่ครบ'))
        if url.path == '/api/state':
            return self.reply(200, dict(self.studio.state(), local=self.client_address[0] in LOOPBACK))
        parts = url.path.strip('/').split('/')
        if len(parts) == 3 and parts[0] == 'files' and ID.match(parts[1]) and parts[2] == 'unity.zip':
            try:
                asset = self.studio.get(parts[1])
                body = fbx.unity_package(self.studio.folder(parts[1]), parts[1], asset['name'], asset.get('look'))
            except (OSError, InputError):
                return self.reply(404, dict(error='ไม่พบไฟล์'))
            return self.reply(200, body, 'application/zip', [('Content-Disposition', "attachment; filename*=UTF-8''" + quote(asset['name'] + '_unity.zip'))])
        if len(parts) == 3 and parts[0] == 'files' and ID.match(parts[1]) and parts[2] in FILES:
            try:
                asset = self.studio.get(parts[1])
                with open(os.path.join(self.studio.folder(parts[1]), parts[2]), 'rb') as f:
                    body = f.read()
            except (OSError, InputError):
                return self.reply(404, dict(error='ไม่พบไฟล์'))
            kind, suffix = FILES[parts[2]]
            if parts[2] == 'material.png' and asset.get('look') and 'download' in parse_qs(url.query, keep_blank_values=True):
                body = fbx.material(body, asset['look'])
            headers = []
            if suffix and 'download' in parse_qs(url.query, keep_blank_values=True):
                headers = [('Content-Disposition', "attachment; filename*=UTF-8''" + quote(asset['name'] + suffix))]
            return self.reply(200, body, kind, headers)
        self.reply(404, dict(error='not found'))

    def do_POST(self):
        length = int(self.headers.get('Content-Length') or 0)
        if urlparse(self.path).path == '/api/import':
            return self.receive(length)
        if not self.allowed() or not (self.headers.get('Content-Type') or '').startswith('application/json') or length > MAX_BODY:
            self.close_connection = True
            return self.reply(413 if length > MAX_BODY else 403, dict(error='ไฟล์ใหญ่เกินไป' if length > MAX_BODY else 'forbidden'))
        try:
            data = json.loads(self.rfile.read(length) or b'{}')
            if not isinstance(data, dict):
                raise InputError('คำขอไม่ถูกต้อง')
            self.reply(200, self.act(urlparse(self.path).path, data) or dict(ok=True))
        except InputError as e:
            self.reply(400, dict(error=str(e)))
        except ValueError:
            self.reply(400, dict(error='คำขอไม่ถูกต้อง'))
        except OSError as e:
            self.reply(500, dict(error=f'เขียนไฟล์ไม่สำเร็จ: {e}'))

    def receive(self, length):
        """A GLB file as the body of the request; the settings are in the address."""
        self.close_connection = True  # a refused file is not read to its end
        if not self.allowed() or self.headers.get('Content-Type') != 'model/gltf-binary' or not 0 < length <= MAX_MODEL:
            return self.reply(413 if length > MAX_MODEL else 403, dict(error=f'ไฟล์ใหญ่เกินไป รับได้ไม่เกิน {MAX_MODEL >> 20} MB' if length > MAX_MODEL else 'forbidden'))
        if not self.studio:
            return self.reply(400, dict(error='ยังติดตั้งโปรแกรมไม่ครบ'))
        path = os.path.join(self.studio.root, f'_upload_{uuid.uuid4().hex}.tmp')
        try:
            with open(path, 'wb') as f:
                while length:
                    part = self.rfile.read(min(length, 2**20))
                    if not part:
                        raise InputError('ส่งไฟล์มาไม่ครบ ลองใหม่อีกครั้ง')
                    f.write(part)
                    length -= len(part)
            self.reply(200, self.studio.bring(path, {k: v[0] for k, v in parse_qs(urlparse(self.path).query).items()}))
        except InputError as e:
            self.reply(400, dict(error=str(e)))
        except OSError as e:
            self.reply(500, dict(error=f'เขียนไฟล์ไม่สำเร็จ: {e}'))
        finally:
            if os.path.exists(path):
                os.remove(path)

    @staticmethod
    def picture(text):
        try:
            image = Image.open(io.BytesIO(base64.b64decode(text or '', validate=True)))
            if image.width * image.height > 80_000_000:
                raise InputError('ภาพใหญ่เกินไป')
            image.load()
        except (TypeError, binascii.Error, OSError, SyntaxError, Image.DecompressionBombError):
            raise InputError('เปิดไฟล์ภาพไม่ได้ รองรับ PNG, JPG และ WebP')
        return image if image.mode in ('RGB', 'RGBA') else image.convert('RGBA')

    def sides(self, data):
        """Pictures of other sides: {side: picture}, or None when the request does not mention them."""
        given = data.get('sides')
        if given is None:
            return None
        if not isinstance(given, dict) or not set(given) <= set(SIDE_NAMES):
            raise InputError('คำขอไม่ถูกต้อง')
        return {side: self.picture(text) for side, text in given.items()}

    def act_setup(self, action, data):
        if self.client_address[0] not in LOOPBACK:
            raise InputError('ติดตั้งได้จากเครื่องที่เปิดโปรแกรมเท่านั้น')
        if action == 'install':
            return self.installer.install(data.get('items'))
        if action == 'cancel':
            return self.installer.cancel()
        if action == 'seen':
            return self.installer.seen()
        if action == 'restart':
            if not self.installer.restart:
                raise InputError('ยังไม่มีอะไรที่ต้องเปิดโปรแกรมใหม่')
            if self.installer.job or (self.studio and self.studio.job):
                raise InputError('รองานที่ทำอยู่ให้เสร็จก่อน')
            return threading.Timer(.5, os._exit, (RESTART,)).start()
        raise InputError('ไม่รู้จักคำสั่งนี้')

    def act(self, path, data):
        if path.startswith('/api/setup/'):
            return self.act_setup(path[len('/api/setup/'):], data)
        if not self.studio:
            raise InputError('ยังติดตั้งโปรแกรมไม่ครบ')
        if path == '/api/generate':
            return self.studio.create(self.picture(data.get('image')), data, self.picture(data['face']) if data.get('face') else None, self.sides(data))
        parts = path.strip('/').split('/')
        if len(parts) == 4 and parts[:2] == ['api', 'assets'] and ID.match(parts[2]):
            asset_id, action = parts[2], parts[3]
            if action == 'remesh':
                return self.studio.remesh(asset_id, data)
            if action == 'face':
                return self.studio.set_face(asset_id, self.picture(data['image']) if data.get('image') else None, data)
            if action == 'paint':
                return self.studio.repaint(asset_id, data, self.sides(data))
            if action == 'rig':
                return self.studio.rig(asset_id, data)
            if action == 'look':
                return self.studio.look(asset_id, data)
            if action == 'turn':
                return self.studio.turn(asset_id, data)
            if action == 'unrig':
                return self.studio.unrig(asset_id)
            if action == 'rename':
                return self.studio.rename(asset_id, data.get('name'))
            if action == 'cancel':
                return self.studio.cancel(asset_id)
            if action == 'delete':
                return self.studio.delete(asset_id)
            if action == 'open' and self.client_address[0] in LOOPBACK:
                self.studio.get(asset_id)
                return os.startfile(self.studio.folder(asset_id))
        raise InputError('ไม่รู้จักคำสั่งนี้')


class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = False  # on Windows, reuse would let two copies share the port


def main():
    args = argparse.ArgumentParser()
    args.add_argument('--port', type=int, default=8765)
    args.add_argument('--lan', action='store_true', help='let other computers on the network use this one')
    args.add_argument('--no-browser', action='store_true')
    args = args.parse_args()
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding='utf8', errors='replace')
    address = f'http://127.0.0.1:{args.port}'
    try:
        server = Server(('0.0.0.0' if args.lan else '127.0.0.1', args.port), Handler)
    except OSError:
        print(f'พอร์ต {args.port} ถูกใช้อยู่ โปรแกรมอาจเปิดอยู่แล้วที่ {address}')
        if not args.no_browser:
            webbrowser.open(address)
        return 1
    Handler.lan = args.lan
    Handler.installer = Setup(on_change=lambda: Handler.studio and Handler.studio.use(load_config()))
    if not absent_modules():
        try:
            Handler.studio = load_studio()
        except (ImportError, AttributeError) as e:
            Handler.installer.broken = str(e)[:200]
    first = '/setup' if Handler.installer.should_show() else '/'
    print(f'ImageTo3D เปิดอยู่ที่ {address}{first}\nปิดหน้าต่างนี้เพื่อปิดโปรแกรม', flush=True)
    if not args.no_browser:
        threading.Timer(.5, webbrowser.open, (address + first,)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == '__main__':
    sys.exit(main())
