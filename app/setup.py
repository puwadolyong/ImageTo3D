"""What the program needs, whether it is there, and downloading what is missing.

Only the standard library is used here: this has to work before anything else is installed.
"""
import glob
import hashlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import zipfile
from collections import deque

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.join(ROOT, 'downloads')  # unfinished files; they are continued next time
RUNTIME = os.path.join(ROOT, 'runtime')
SEEN = os.path.join(CACHE, 'setup-seen')
RESTART = 42  # exit code that makes start.bat start the program again
HIDE = getattr(subprocess, 'CREATE_NO_WINDOW', 0)
MODULES = ('torch', 'numpy', 'scipy', 'cv2', 'open3d', 'trimesh', 'xatlas', 'numba', 'PIL', 'skimage', 'safetensors', 'onnxruntime')
CUDA = 13.0  # what the pinned torch was built for

TRELLIS = 'https://huggingface.co/Comfy-Org/TRELLIS.2/resolve/430a9d09b2416687018c8fe8edced2ad4858a439/'
PYTHON = dict(url='https://www.python.org/ftp/python/3.12.9/python-3.12.9-embeddable-amd64.zip', size=11093319,
              sha256='c177527b425022999aa36c993887255dd67a14ae93a74e4f6366ea9e75602287')

# key in config.json -> files inside it ('' when the entry is a single file)
PARTS = {
    'trellis': [dict(name='trellis_2_bf16.safetensors', url=TRELLIS + 'diffusion_models/trellis_2_bf16.safetensors', size=10338297616,
                     sha256='bf8ebe29f2d73722ca8a17b7aa65ef07650eb26d04799ae600482058f96921b5'),
                dict(name='dino_v3_vit_l.safetensors', url=TRELLIS + 'clip_vision/dino_v3_vit_l.safetensors', size=1212559776,
                     sha256='5cb785e458de7c460579082418af81f5c62380c181599344bdc60898c63468ee'),
                dict(name='trellis_2_shape_vae_bf16.safetensors', url=TRELLIS + 'vae/trellis_2_shape_vae_bf16.safetensors', size=1095844024,
                     sha256='de0cb4949a76c59ee5c091a995a69bcc8c51d5aeda939f0c641a50d2a72341f4'),
                dict(name='trellis_2_texture_vae_bf16.safetensors', url=TRELLIS + 'vae/trellis_2_texture_vae_bf16.safetensors', size=948461364,
                     sha256='714e5ebf094a610e12a8e3b5175c18a62f37f6ea4218acb6073644456b73ab0e')],
    'u2net': [dict(name='', url='https://github.com/danielgatis/rembg/releases/download/v0.0.0/u2net.onnx', size=175997641,
                   sha256='8d10d2f3bb75ae3b6d527c77944fc5e7dcd94b29809d47a739a7a728a912b491')],
}
ITEMS = {  # in the order they are shown
    'python': dict(title='Python และ library', required=True, parts=(), what='ส่วนที่ใช้รัน AI และจัด mesh', source='python.org, pypi.org, pytorch.org'),
    'trellis': dict(title='TRELLIS.2 (รูปทรงและสี)', required=True, parts=('trellis',), what='โมเดล AI ที่เปลี่ยนภาพเป็นรูปทรง 3D พร้อมสี', source='huggingface.co/Comfy-Org/TRELLIS.2',
                    license=dict(text='TRELLIS.2 ของ Microsoft ใช้สัญญา MIT ส่วนที่อ่านภาพคือ DINOv3 ของ Meta ใช้สัญญาของ Meta', link='https://ai.meta.com/resources/models-and-libraries/dinov3-license/')),
    'cutout': dict(title='โมเดลตัดพื้นหลัง', required=False, parts=('u2net',), what='U²-Net ถ้าไม่มีจะใช้ได้เฉพาะภาพพื้นหลังสีเดียวหรือ PNG โปร่งใส', source='github.com/danielgatis/rembg'),
}


class InputError(Exception):
    """Bad request from the page."""


class SetupError(Exception):
    """A problem worth showing to the user as is."""


class Stopped(Exception):
    pass


# ---------------------------------------------------------------- what is there

def full(path):
    return os.path.normpath(os.path.join(ROOT, os.path.expandvars(os.path.expanduser(path))))


def read_config():
    with open(os.path.join(ROOT, 'config.json'), encoding='utf8') as f:
        return json.load(f)


def damaged(path, files):
    """Files of a model that are missing or cut short."""
    out = []
    for f in files:
        try:
            if os.path.getsize(os.path.join(path, f['name']) if f['name'] else path) >= f['size']:
                continue
        except OSError:
            pass
        out.append(f)
    return out


def locate(key, raw=None):
    """(path, state) of an entry of config.json; state: ok, damaged or missing. * is allowed in paths."""
    paths = [full(p) for p in (raw or read_config())[key]]
    there = [hit for p in paths for hit in ([p] if os.path.exists(p) else sorted(glob.glob(p)))]
    for path in there:
        if not damaged(path, PARTS[key]):
            return path, 'ok'
    return (there[0], 'damaged') if there else (paths[0], 'missing')


def load_config():
    raw = read_config()
    return dict(library=full(raw['library']), **{key: locate(key, raw)[0] for key in PARTS})


def packages():
    with open(os.path.join(ROOT, 'app', 'packages.json'), encoding='utf8') as f:
        return [dict(f, name=urllib.request.unquote(f['url'].rsplit('/', 1)[1])) for f in json.load(f)]


def absent_modules():
    if sys.version_info[:2] != (3, 12):  # the bundled Instant Meshes is built for this version
        return list(MODULES)
    importlib.invalidate_caches()
    return [m for m in MODULES if importlib.util.find_spec(m) is None]


def gpu():
    """The graphics card, as told by its driver."""
    try:
        ask = subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total,driver_version', '--format=csv,noheader,nounits'],
                             capture_output=True, text=True, timeout=20, creationflags=HIDE)
        name, memory, driver = [x.strip() for x in ask.stdout.strip().splitlines()[0].split(',')]
        about = subprocess.run(['nvidia-smi'], capture_output=True, text=True, timeout=20, creationflags=HIDE).stdout
    except (OSError, IndexError, ValueError, subprocess.SubprocessError):
        return dict(state='missing', detail='ไม่พบการ์ดจอ NVIDIA หรือยังไม่ได้ลงไดรเวอร์ สร้างโมเดลใหม่ไม่ได้จนกว่าจะมี')
    size = round(int(memory) / 1024) if memory.isdigit() else 0
    detail = f'{name} VRAM {size} GB ไดรเวอร์ {driver}'
    cuda = re.search(r'CUDA[^:|]*Version\s*:\s*([\d.]+)', about)
    if cuda and float('.'.join(cuda[1].split('.')[:2])) < CUDA:
        return dict(state='warn', detail=detail + ' เก่าเกินไปสำหรับ library ที่โปรแกรมนี้ติดตั้ง ต้องอัปเดตก่อน', link='https://www.nvidia.com/Download/index.aspx')
    if size < 8:
        return dict(state='warn', detail=detail + ' น้อยเกินไป โปรแกรมต้องใช้อย่างน้อย 8 GB')
    if size < 12:
        return dict(state='ok', detail=detail + ' ใช้ได้ แต่ควรปิดเกมและโปรแกรมอื่นที่ใช้การ์ดจอก่อนสร้างโมเดล')
    return dict(state='ok', detail=detail)


# ---------------------------------------------------------------- installing

class Setup:
    """Checks, and one background worker that downloads what the user asks for."""

    def __init__(self, on_change=lambda: None):
        self.on_change = on_change  # called after a model was added
        self.lock = threading.RLock()
        self.queue, self.job, self.error, self.restart = deque(), None, None, False
        self.stop = threading.Event()
        self.child = None
        self.card, self.card_time = None, 0
        self.broken = ''  # why the libraries do not work although they are there
        self.speed = deque()

    # ------------------------------------------------------------ status

    def files(self, key):
        """Everything still to be fetched for an item: [(file, final path)]."""
        if key == 'python':
            wheels = [(f, os.path.join(CACHE, 'wheels', f['name'])) for f in packages()]
            return wheels if self.in_place else [(PYTHON, os.path.join(CACHE, 'python.zip')), *wheels]
        raw, out = read_config(), []
        for part in ITEMS[key]['parts']:
            if locate(part, raw)[1] != 'ok':
                home = full(raw[part][0])
                out += [(f, os.path.join(home, f['name']) if f['name'] else home) for f in damaged(home, PARTS[part])]
        return out

    @property
    def in_place(self):
        """Is the program already running on its own Python?"""
        return os.path.normcase(os.path.dirname(os.path.abspath(sys.executable))) == os.path.normcase(RUNTIME)

    @staticmethod
    def partial(f):
        return os.path.join(CACHE, (f['sha256'] or hashlib.sha256(f['url'].encode()).hexdigest())[:24] + '.part')

    def _left(self, key):
        left = 0
        for f, path in self.files(key):
            done = max((os.path.getsize(p) for p in (path, self.partial(f)) if os.path.exists(p)), default=0)
            left += max(0, f['size'] - done)
        return left

    def item(self, key):
        spec, link = ITEMS[key], None
        if key == 'python':
            absent = absent_modules()
            state = 'missing' if absent else 'ok'
            where = os.path.dirname(os.path.abspath(sys.executable))
            detail = 'ยังขาด ' + ', '.join(absent) if absent else where
            if self.broken and not absent:
                state, detail = 'damaged', 'library เปิดไม่ได้: ' + self.broken
            size = sum(f['size'] for f, _ in self.files(key))
            home = RUNTIME
            if self.restart:
                state, detail = 'restart', 'ติดตั้งแล้ว เหลือเปิดโปรแกรมใหม่'
        else:
            raw = read_config()
            found = [locate(part, raw) for part in spec['parts']]
            state = next((s for s in ('damaged', 'missing') if any(f[1] == s for f in found)), 'ok')
            detail = ' และ '.join(path for path, _ in found) if state == 'ok' else ('ไฟล์ไม่ครบหรือโหลดมาไม่จบ' if state == 'damaged' else 'ยังไม่มีในเครื่อง')
            size = sum(f['size'] for part in spec['parts'] for f in PARTS[part])
            home = ' และ '.join(full(raw[part][0]) for part in spec['parts'])
        return dict(key=key, title=spec['title'], what=spec['what'], required=spec['required'], source=spec['source'], license=spec.get('license'), state=state, detail=detail,
                    size=size, left=0 if state in ('ok', 'restart') else self._left(key), home=home, link=link)

    def status(self):
        if not self.card or time.time() - self.card_time > 30:
            self.card_time = time.time()
            self.card = gpu()
        with self.lock:
            items = [self.item(key) for key in ITEMS]
            job = None
            if self.job:
                job = dict(self.job, waiting=list(self.queue))
                if len(self.speed) > 1:
                    (t0, b0), (t1, b1) = self.speed[0], self.speed[-1]
                    job['speed'] = max(0, (b1 - b0) / max(t1 - t0, .1))
            return dict(card=dict(self.card, title='การ์ดจอ'), items=items, job=job, error=self.error, restart=self.restart, free=shutil.disk_usage(ROOT).free,
                        ready=all(i['state'] == 'ok' for i in items if i['required']), complete=all(i['state'] == 'ok' for i in items))

    def should_show(self):
        """Is this page worth showing when the program starts?"""
        states = [(i['required'], i['state']) for i in map(self.item, ITEMS)]
        return any(s != 'ok' and (required or not os.path.exists(SEEN)) for required, s in states)

    def seen(self):
        os.makedirs(CACHE, exist_ok=True)
        with open(SEEN, 'w'):
            pass

    # ------------------------------------------------------------ actions

    def install(self, keys):
        if not isinstance(keys, list) or not keys or any(k not in ITEMS for k in keys):
            raise InputError('ไม่รู้จักรายการนี้')
        with self.lock:
            busy = {*self.queue, *([self.job['key']] if self.job else [])}
            new = [k for k in ITEMS if k in keys and k not in busy and self.item(k)['state'] in ('missing', 'damaged')]
            need = sum(self._left(k) * (4 if k == 'python' else 1) for k in {*new, *busy})  # libraries are unpacked
            free = shutil.disk_usage(ROOT).free
            if new and need + 2**30 > free:
                raise InputError(f'พื้นที่ไม่พอ ต้องใช้ราว {need / 1e9 + 1:.0f} GB แต่ไดรฟ์ {os.path.splitdrive(ROOT)[0]} เหลือ {free / 1e9:.0f} GB')
            self.queue.extend(new)
            self.error = None
            if self.queue and not self.job:
                self.stop.clear()
                self.job = dict(key=self.queue.popleft(), text='เริ่ม', done=0, total=0)
                threading.Thread(target=self._work, daemon=True).start()

    def cancel(self):
        with self.lock:
            self.queue.clear()
            self.stop.set()
            if self.child:
                self.child.kill()
        for _ in range(30):  # so that the page sees it stopped
            if not self.job:
                break
            time.sleep(.1)

    def _work(self):
        while True:
            key = self.job['key']
            try:
                self.speed.clear()
                (self._install_python if key == 'python' else self._install_model)(key)
                if key != 'python':
                    self.on_change()
            except Stopped:
                pass
            except SetupError as e:
                self.error = dict(key=key, text=str(e))
            except OSError as e:
                self.error = dict(key=key, text=f'เขียนไฟล์ไม่สำเร็จ: {e}')
            except Exception as e:  # keep the page alive whatever happens
                self.error = dict(key=key, text=f'ติดตั้งไม่สำเร็จ: {e}')
            with self.lock:
                if self.error:
                    self.queue.clear()
                if not self.queue:
                    self.job = None
                    return
                self.job = dict(key=self.queue.popleft(), text='เริ่ม', done=0, total=0)

    def _say(self, text, **more):
        with self.lock:
            self.job.update(text=text, **more)

    def _check_stop(self):
        if self.stop.is_set():
            raise Stopped

    # ------------------------------------------------------------ download

    def _fetch_all(self, wanted):
        """Download every file to its .part name, checked. They are moved into place by the caller."""
        os.makedirs(CACHE, exist_ok=True)
        ready = lambda f, path: os.path.exists(path) and os.path.getsize(path) == f['size']
        wanted = [(f, path) for f, path in wanted if not ready(f, path)]
        total, before = sum(f['size'] for f, _ in wanted), 0
        self._say('ดาวน์โหลด', done=0, total=total)
        for f, _ in wanted:
            part = self.partial(f)
            for attempt in range(2):
                self._fetch(f, part, before)
                if self._intact(f, part):
                    break
                os.remove(part)
            else:
                raise SetupError(f'ไฟล์ที่โหลดมาไม่ตรงกับต้นฉบับ ({f["url"].rsplit("/", 1)[1]}) ลองใหม่ หรือเปลี่ยนเครือข่าย')
            before += f['size']
        return wanted

    def _fetch(self, f, part, before):
        fails = 0
        while True:
            self._check_stop()
            have = os.path.getsize(part) if os.path.exists(part) else 0
            if have > f['size']:
                os.remove(part)
                have = 0
            self._say('ดาวน์โหลด', done=before + have)
            if have == f['size']:
                return
            start = have
            try:
                ask = urllib.request.Request(f['url'], headers={'Range': f'bytes={have}-'} if have else {})
                with urllib.request.urlopen(ask, timeout=30) as reply:
                    if have and reply.status != 206:  # this server cannot continue a file
                        have = 0
                    with open(part, 'ab' if have else 'wb') as out:
                        while chunk := reply.read(2**20):
                            self._check_stop()
                            out.write(chunk)
                            have += len(chunk)
                            if have > f['size']:
                                raise SetupError('ไฟล์ที่ต้นทางไม่ตรงกับที่โปรแกรมรู้จัก')
                            self._progress(before + have)
                if have == f['size']:
                    continue
            except urllib.error.HTTPError as e:
                if e.code == 416:
                    os.remove(part)
                elif e.code in (401, 403, 404, 410):
                    raise SetupError(f'ต้นทางไม่ให้ดาวน์โหลดไฟล์นี้ (รหัส {e.code}) {f["url"]}')
            except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:
                if getattr(e, 'errno', None) == 28:
                    raise SetupError('พื้นที่ในไดรฟ์เต็ม')
            except Exception as e:
                if isinstance(e, (Stopped, SetupError)):
                    raise
            # the connection was lost: go on from where it stopped
            fails = 0 if have > start else fails + 1
            if fails >= 6:
                raise SetupError('ติดต่ออินเทอร์เน็ตไม่ได้ ไฟล์ที่โหลดไปแล้วยังอยู่ กดดาวน์โหลดอีกครั้งเพื่อโหลดต่อ')
            self._say('เน็ตหลุด กำลังต่อใหม่')
            self.speed.clear()
            self.stop.wait(min(2 ** fails, 15))

    def _progress(self, done):
        now = time.time()
        if not self.speed or now - self.speed[-1][0] > .5:
            self.speed.append((now, done))
            while now - self.speed[0][0] > 10:
                self.speed.popleft()
            self._say('ดาวน์โหลด', done=done)

    def _intact(self, f, part):
        if not f['sha256']:
            return True
        if f['size'] > 2**28:
            self._say('ตรวจไฟล์')
        digest = hashlib.sha256()
        with open(part, 'rb') as data:
            while chunk := data.read(2**22):
                self._check_stop()
                digest.update(chunk)
        return digest.hexdigest() == f['sha256']

    def _place(self, done):
        for f, path in done:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            os.replace(self.partial(f), path)

    def _install_model(self, key):
        self._place(self._fetch_all(self.files(key)))  # only once all files of the model are complete

    # ------------------------------------------------------------ Python

    def _run(self, command, **more):
        self._check_stop()
        env = {k: v for k, v in os.environ.items() if not k.upper().startswith(('PYTHON', 'PIP_'))}
        self.child = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, creationflags=HIDE, env=env, **more)
        try:
            text = self.child.communicate()[0].decode('utf8', 'replace')
            code = self.child.returncode
        finally:
            self.child = None
        self._check_stop()
        return code, text

    def _install_python(self, key):
        """Set up the program's own Python in runtime/. A borrowed Python, such as ComfyUI's, is never changed."""
        home = RUNTIME if self.in_place else RUNTIME + '.new'
        if not self.in_place and os.path.exists(os.path.join(RUNTIME, 'python.exe')):
            raise SetupError('มีโฟลเดอร์ runtime อยู่แล้ว ปิดโปรแกรมแล้วเปิดใหม่ด้วย start.bat')
        self._place(self._fetch_all(self.files(key)))
        self._say('แตกไฟล์', done=0, total=0)
        if not self.in_place:
            shutil.rmtree(home, ignore_errors=True)
            with zipfile.ZipFile(os.path.join(CACHE, 'python.zip')) as z:
                z.extractall(home)
        with open(os.path.join(home, 'python312._pth'), 'w', encoding='ascii') as f:
            f.write('python312.zip\n.\nLib\\site-packages\nimport site\n')
        wheels, python = os.path.join(CACHE, 'wheels'), os.path.join(home, 'python.exe')
        names = [f['name'].split('-') for f in packages()]
        for f in packages():
            if f['name'].startswith('msvc_runtime'):  # C++ libraries that a fresh Windows does not have
                with zipfile.ZipFile(os.path.join(wheels, f['name'])) as z:
                    for entry in z.namelist():
                        to = os.path.join(home, os.path.basename(entry))
                        if entry.lower().endswith('.dll') and not os.path.exists(to):
                            with open(to, 'wb') as out:
                                out.write(z.read(entry))
        listed = os.path.join(CACHE, 'packages.txt')
        with open(listed, 'w', encoding='utf8') as f:
            f.write('\n'.join(f'{n[0]}=={n[1]}' for n in names if n[0] not in ('msvc_runtime', 'pip')))  # pip only does the installing
        pip = next(f['name'] for f in packages() if f['name'].startswith('pip-'))
        self._say('ติดตั้ง library (หลายนาที)')
        code, text = self._run([python, '-X', 'utf8', os.path.join(wheels, pip, 'pip'), 'install', '--no-index', '--no-deps', '--no-input', '--no-warn-script-location',
                                '--disable-pip-version-check', *(['--force-reinstall'] if self.in_place else []), '--find-links', wheels, '-r', listed])
        if code:
            lines = text.strip().splitlines() or ['ไม่ทราบสาเหตุ']
            raise SetupError('ติดตั้ง library ไม่สำเร็จ: ' + next((x for x in lines if x.startswith('ERROR')), lines[-1])[:300])
        self._say('ทดลองเปิด library')
        code, text = self._run([python, '-X', 'utf8', '-c', 'import ' + ', '.join(MODULES)])
        if code:
            raise SetupError('library ที่ติดตั้งเปิดไม่ได้: ' + (text.strip().splitlines() or ['ไม่ทราบสาเหตุ'])[-1][:300])
        if not self.in_place:
            for attempt in range(10):  # a virus scanner may still be reading the new files
                try:
                    os.rename(home, RUNTIME)
                    break
                except OSError:
                    if attempt == 9 or os.path.exists(RUNTIME):
                        raise
                    time.sleep(1)
        shutil.rmtree(wheels, ignore_errors=True)
        for name in ('python.zip', 'packages.txt'):
            if os.path.exists(os.path.join(CACHE, name)):
                os.remove(os.path.join(CACHE, name))
        self.restart = True
