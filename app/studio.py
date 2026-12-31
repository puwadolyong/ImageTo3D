"""Model library on disk and the single background worker that processes jobs."""
import json
import os
import re
import shutil
import threading
import time
import traceback
import uuid
from collections import deque

from PIL import Image

from app import background, glb, importer, meshing, paint, rig, shell, trellis
from app.setup import InputError

FILES = {  # name on disk -> (content type, download suffix or None)
    'thumb.png': ('image/png', None),
    'normal.png': ('image/png', '_normal.png'),
    'albedo.png': ('image/png', '_color.png'),
    'material.png': ('image/png', '_material.png'),
    'face.png': ('image/png', None),
    'dense.view': ('application/octet-stream', None),
    'result.view': ('application/octet-stream', None),
    'result.glb': ('model/gltf-binary', '.glb'),
    'rigged.glb': ('model/gltf-binary', '.glb'),
    'rig.view': ('application/octet-stream', None),
    'rig.json': ('application/json', None),
    'result.obj': ('text/plain; charset=utf-8', '.obj'),
}
ID = re.compile(r'^[0-9a-f]{12}$')
MODES = ('quad', 'tri', 'keep')  # keep: the mesh of an imported file as it came
SIDE_NAMES = {'front': 'หน้า', 'right': 'ขวา', 'back': 'หลัง', 'left': 'ซ้าย', 'top': 'บน'}


class Cancelled(Exception):
    pass


def settings(data):
    """Validate the mesh settings sent by the page."""
    try:
        mode, target, height = data.get('mode', 'quad'), int(data.get('target', 15000)), float(data.get('height', 1.7))
    except (TypeError, ValueError):
        raise InputError('ค่าที่กรอกไม่ถูกต้อง')
    if mode not in MODES or not 500 <= target <= 100000 or not 0.01 <= height <= 100:
        raise InputError('จำนวนสามเหลี่ยมต้องอยู่ระหว่าง 500–100,000 และความสูง 0.01–100 เมตร')
    return dict(mode=mode, target=target, height=height)


def clean_name(name):
    name = re.sub(r'[\x00-\x1f<>:"/\\|?*]', '', str(name or '')).strip(' .')[:60]
    return name or 'โมเดลใหม่'


def coloured(data):
    way = data.get('paint', 'trellis')
    if way not in ('none', 'trellis'):
        raise InputError('ไม่รู้จักแบบลงสีนี้')
    return way


def seed_of(data):
    try:
        return int(data.get('seed', 0)) % 2**32
    except (TypeError, ValueError, OverflowError):
        raise InputError('seed ต้องเป็นตัวเลข')


class Studio:
    def __init__(self, config):
        self.config = config
        self.root = config['library']
        self.trash = os.path.join(self.root, '_trash')
        os.makedirs(self.root, exist_ok=True)
        self.trellis = trellis.TrellisModel(config['trellis'])
        self.lock = threading.RLock()
        self.wake = threading.Condition(self.lock)
        self.queue = deque()
        self.job = None
        self.cancel_flag = threading.Event()
        self.assets = {}
        for name in os.listdir(self.root):
            meta = os.path.join(self.root, name, 'meta.json')
            if ID.match(name) and os.path.exists(meta):
                try:
                    with open(meta, encoding='utf8') as f:
                        asset = json.load(f)
                except (OSError, ValueError):
                    continue
                if asset['status'] in ('queued', 'working'):  # the program was closed mid-job
                    asset.update(status='ready' if asset.get('stats') else 'error', message='งานถูกหยุดเพราะปิดโปรแกรม')
                self.assets[name] = asset
        threading.Thread(target=self._work, daemon=True).start()

    def use(self, config):
        """Take over the places of models that were added while the program runs."""
        with self.lock:
            self.config = config
            self.trellis.folder = config['trellis']

    # ---------------------------------------------------------- library

    def folder(self, asset_id):
        return os.path.join(self.root, asset_id)

    def get(self, asset_id):
        with self.lock:
            if asset_id not in self.assets:
                raise InputError('ไม่พบโมเดลนี้')
            return self.assets[asset_id]

    def save(self, asset):
        path = os.path.join(self.folder(asset['id']), 'meta.json')
        with self.lock:
            with open(path + '.tmp', 'w', encoding='utf8') as f:
                json.dump(asset, f, ensure_ascii=False, indent=1)
            os.replace(path + '.tmp', path)

    def state(self):
        with self.lock:
            return dict(assets=sorted((dict(a) for a in self.assets.values()), key=lambda a: -a['created']),
                        job=dict(self.job) if self.job else None, ready=self.trellis.available)

    # ---------------------------------------------------------- actions

    def create(self, image, data, face=None, sides=None):
        quality = data.get('quality', 'standard')
        if quality not in trellis.FINE:
            raise InputError('ระดับคุณภาพไม่ถูกต้อง')
        if not self.trellis.available:
            raise InputError('ยังไม่มีไฟล์ TRELLIS.2 กด "ตรวจความพร้อมของโปรแกรม" เพื่อดาวน์โหลด')
        seed, level = seed_of(data), coloured(data)
        if data.get('mode') == 'keep':
            raise InputError('"คงเดิม" ใช้ได้เฉพาะโมเดลที่นำเข้า')
        asset = dict(id=uuid.uuid4().hex[:12], name=clean_name(data.get('name')), created=time.time(), version=0, status='queued', message='',
                     engine='trellis', quality=quality, seed=seed, paint=level, painted=False, has_dense=False, stats=None, face='waiting' if face else 'none',
                     sides=dict.fromkeys(sides or {}, 'waiting'), **settings(data))
        folder = self.folder(asset['id'])
        os.makedirs(folder)
        image.save(os.path.join(folder, 'input.png'))
        if face:
            face.save(os.path.join(folder, 'face.png'))
        self._keep_sides(folder, sides or {})
        thumb = image.convert('RGBA')
        thumb.thumbnail((320, 320), Image.LANCZOS)
        thumb.save(os.path.join(folder, 'thumb.png'))
        with self.lock:
            self.assets[asset['id']] = asset
            self.save(asset)
            self._enqueue(asset, 'generate', settings(data))
        return asset

    def bring(self, path, data):
        """Add a GLB file made by another program. The file is moved into the library."""
        wanted = settings(data)
        with open(path, 'rb') as f:
            if f.read(4) != b'glTF':
                raise InputError('ไฟล์นี้ไม่ใช่ GLB ถ้าเป็นไฟล์ชนิดอื่น ให้เปิดใน Blender แล้วส่งออกเป็น glTF Binary (.glb)')
        asset = dict(id=uuid.uuid4().hex[:12], name=clean_name(data.get('name')), created=time.time(), version=0, status='queued', message='',
                     engine='import', paint='none', painted=False, has_dense=False, stats=None, face='none', sides={}, turn=None, **wanted)
        folder = self.folder(asset['id'])
        os.makedirs(folder)
        os.replace(path, os.path.join(folder, 'source.glb'))
        Image.new('RGBA', (8, 8)).save(os.path.join(folder, 'thumb.png'))
        with self.lock:
            self.assets[asset['id']] = asset
            self.save(asset)
            self._enqueue(asset, 'import', dict(wanted, mode='auto'))
        return asset

    def turn(self, asset_id, data):
        """Turn an imported model by a quarter, around the vertical ('yaw') or over ('tip')."""
        ways = dict(yaw=importer.YAW, tip=importer.TIP)
        with self.lock:
            asset = self.get(asset_id)
            if asset['status'] in ('queued', 'working'):
                raise InputError('โมเดลนี้กำลังทำงานอยู่')
            if asset.get('engine') != 'import' or not asset.get('turn') or data.get('way') not in ways:
                raise InputError('หมุนได้เฉพาะโมเดลที่นำเข้า')
            turn = (ways[data['way']] @ asset['turn']).round().tolist()
            self._enqueue(asset, 'import', dict(mode=asset['mode'], target=asset['target'], height=asset['height'], turn=turn))
            return asset

    def remesh(self, asset_id, data):
        wanted = settings(data)
        with self.lock:
            asset = self.get(asset_id)
            if asset['status'] in ('queued', 'working'):
                raise InputError('โมเดลนี้กำลังทำงานอยู่')
            foreign = asset.get('engine') == 'import'
            if wanted['mode'] == 'keep' and not foreign:
                raise InputError('"คงเดิม" ใช้ได้เฉพาะโมเดลที่นำเข้า')
            self._enqueue(asset, 'remesh' if asset['has_dense'] else 'import' if foreign else 'generate', wanted)
            return asset

    @staticmethod
    def _keep_sides(folder, sides):
        for side, picture in sides.items():
            path = os.path.join(folder, f'side_{side}.png')
            picture.save(path + '.tmp', 'PNG')
            os.replace(path + '.tmp', path)

    def repaint(self, asset_id, data, sides=None):
        """sides: pictures of other sides to add or replace; an empty dict takes them all away; None leaves them as they are."""
        wanted, seed = settings(data), seed_of(data)
        with self.lock:
            asset = self.get(asset_id)
            if asset['status'] in ('queued', 'working'):
                raise InputError('โมเดลนี้กำลังทำงานอยู่')
            if not asset['has_dense']:
                raise InputError('โมเดลนี้ยังไม่มีรูปทรงให้ลงสี')
            own = asset.get('engine') == 'trellis'
            if asset.get('engine') == 'import':
                raise InputError('โมเดลที่นำเข้าใช้สีจากไฟล์เดิม ให้ AI ลงสีใหม่ไม่ได้')
            if not own and (sides is None or not asset.get('painted')):  # pictures of other sides are only projected
                raise InputError('โมเดลนี้ทำจากโมเดล AI ตัวเก่า ลงสีใหม่ไม่ได้ ต้องสร้างใหม่จากภาพ')
            if sides is not None:
                folder, kept = self.folder(asset_id), asset.get('sides') or {}
                if not sides:
                    for side in kept:
                        if os.path.exists(path := os.path.join(folder, f'side_{side}.png')):
                            os.remove(path)
                    kept = {}
                self._keep_sides(folder, sides)
                asset['sides'] = {**kept, **dict.fromkeys(sides, 'waiting')}
            self._enqueue(asset, 'paint' if own else 'remesh', dict(wanted, paint_seed=seed))
            return asset

    def set_face(self, asset_id, face, data):
        """Add, replace or (with None) take away the close-up of the face. Only the texture is made again."""
        wanted = settings(data)
        with self.lock:
            asset = self.get(asset_id)
            if asset['status'] in ('queued', 'working'):
                raise InputError('โมเดลนี้กำลังทำงานอยู่')
            if not asset.get('painted'):
                raise InputError('ลงสีให้โมเดลนี้ก่อน แล้วค่อยใส่ภาพใบหน้า')
            path = os.path.join(self.folder(asset_id), 'face.png')
            if face:
                face.save(path + '.tmp', 'PNG')
                os.replace(path + '.tmp', path)
            elif os.path.exists(path):
                os.remove(path)
            asset['face'] = 'waiting' if face else 'none'
            self._enqueue(asset, 'remesh', wanted)
            return asset

    def rig(self, asset_id, data):
        """Give the game mesh a skeleton. data['joints']: places the user moved joints to, or missing to find them all from the shape."""
        with self.lock:
            asset = self.get(asset_id)
            if asset['status'] in ('queued', 'working'):
                raise InputError('โมเดลนี้กำลังทำงานอยู่')
            if not asset['has_dense'] or not asset.get('stats'):
                raise InputError('โมเดลนี้ยังไม่มีรูปทรงให้ใส่กระดูก')
            joints = None
            if data.get('joints') is not None:
                joints = rig.load(self.folder(asset_id))
                if not joints:
                    raise InputError('ใส่กระดูกให้โมเดลนี้ก่อน แล้วค่อยแก้ข้อต่อ')
                try:
                    joints = rig.check(data['joints'], joints)
                except rig.RigError as e:
                    raise InputError(str(e))
            self._enqueue(asset, 'rig', dict(joints=joints))
            return asset

    def look(self, asset_id, data):
        """How much of the roughness and of the metal of the material is left, from 0 to 1. The pictures stay as they are."""
        try:
            wanted = [round(float(data[k]), 3) for k in ('rough', 'metal')]
        except (KeyError, TypeError, ValueError):
            raise InputError('ค่าความมันวาวไม่ถูกต้อง')
        if not all(0 <= x <= 1 for x in wanted):
            raise InputError('ค่าความมันวาวไม่ถูกต้อง')
        with self.lock:
            asset = self.get(asset_id)
            if asset['status'] in ('queued', 'working'):
                raise InputError('โมเดลนี้กำลังทำงานอยู่')
            if not asset.get('has_colour') or not asset.get('stats'):
                raise InputError('โมเดลนี้ยังไม่มีสี จึงปรับความมันวาวไม่ได้')
            for name in ('result.glb', 'rigged.glb'):
                if os.path.exists(path := os.path.join(self.folder(asset_id), name)):
                    meshing.set_look(path, *wanted)
            asset['look'] = None if wanted == [1, 1] else wanted
            self.save(asset)
            return asset

    def unrig(self, asset_id):
        with self.lock:
            asset = self.get(asset_id)
            if asset['status'] in ('queued', 'working'):
                raise InputError('โมเดลนี้กำลังทำงานอยู่')
            for name in rig.FILES:
                path = os.path.join(self.folder(asset_id), name)
                if os.path.exists(path):
                    os.remove(path)
            asset.update(rig=None, version=asset['version'] + 1)
            self.save(asset)
            return asset

    def _enqueue(self, asset, kind, wanted):
        asset.update(status='queued', message='')
        self.save(asset)
        self.queue.append((asset['id'], kind, wanted))
        self.wake.notify()

    def cancel(self, asset_id):
        with self.lock:
            asset = self.get(asset_id)
            for item in [q for q in self.queue if q[0] == asset_id]:
                self.queue.remove(item)
                self._stopped(asset, 'ยกเลิกแล้ว')
            if self.job and self.job['asset'] == asset_id:
                self.cancel_flag.set()

    def rename(self, asset_id, name):
        with self.lock:
            asset = self.get(asset_id)
            asset['name'] = clean_name(name)
            self.save(asset)
            return asset

    def delete(self, asset_id):
        """Move to library/_trash; nothing is erased."""
        with self.lock:
            if self.get(asset_id)['status'] in ('queued', 'working'):
                raise InputError('ยกเลิกงานก่อน แล้วค่อยลบ')
            os.makedirs(self.trash, exist_ok=True)
            shutil.move(self.folder(asset_id), os.path.join(self.trash, f'{asset_id}_{int(time.time())}'))
            del self.assets[asset_id]

    # ---------------------------------------------------------- worker

    def _stopped(self, asset, message):
        """Back to the last good result if there is one."""
        asset.update(status='ready' if asset.get('stats') else 'error', message=message)
        self.save(asset)

    def _progress(self, text, share):
        if self.cancel_flag.is_set():
            raise Cancelled
        with self.lock:
            self.job.update(text=text, progress=round(share, 3))

    def _work(self):
        while True:
            with self.lock:
                while not self.queue:
                    self.wake.wait()
                asset_id, kind, wanted = self.queue.popleft()
                asset = self.assets[asset_id]
                asset['status'] = 'working'
                self.cancel_flag.clear()
                self.job = dict(asset=asset_id, text='เริ่มงาน', progress=0., started=time.time())
            try:
                note = self._run(asset, kind, wanted)
                with self.lock:
                    asset.update(status='ready', message=note or '', version=asset['version'] + 1)
                    self.save(asset)
            except Cancelled:
                self._stopped(asset, 'ยกเลิกแล้ว')
            except (background.BackgroundError, glb.GlbError, trellis.TrellisError, meshing.MeshError, paint.PaintError, rig.RigError) as e:
                self._stopped(asset, str(e))
            except Exception as e:
                traceback.print_exc()
                self._stopped(asset, f'เกิดข้อผิดพลาด: {type(e).__name__}: {e}')
            finally:
                self.trellis.free()  # an error may have left part of the model behind
                with self.lock:
                    self.job = None

    def _run(self, asset, kind, wanted):
        """Do one job. Returns a note for the user when it finished with something missing."""
        import numpy as np
        folder, note = self.folder(asset['id']), ''
        at = lambda n: os.path.join(folder, n)
        if kind == 'rig':
            with np.load(at('dense.npz')) as z:
                v, t = z['v'].astype('f8'), z['t'].astype('i8')
            return self._rig(asset, v, t, wanted['joints'], asset['height'])
        if asset.get('engine') == 'import':
            return self._foreign(asset, at, kind, wanted)
        done = {'generate': .8, 'paint': .5, 'remesh': 0.}[kind]  # share of the progress bar for the AI
        ai = lambda text, share: self._progress(text, done * share)
        if kind == 'generate':
            v, t = self._shape(asset, at, ai)
        else:
            with np.load(at('dense.npz')) as z:
                v, t = z['v'].astype('f8'), z['t'].astype('i8')
        sides = {}  # cut-out pictures of other sides
        for side in asset.get('sides') or {}:
            try:
                with Image.open(at(f'side_{side}.png')) as image:
                    sides[side], _ = background.cutout(image, self.config['u2net'])
            except (background.BackgroundError, OSError):
                pass
        if kind == 'paint':
            self._colour(asset, at, v, t, wanted['paint_seed'], ai)
        colour, coats = None, []
        if asset.get('painted'):
            own = asset.get('paint') == 'trellis'
            if own:
                with np.load(at('cells.npz')) as z:
                    cells = paint.Cells(z['at'], z['values'], z['side'], z['turn'], z['shift'])
            else:
                with np.load(at('views.npz')) as z:
                    albedo, material = z['albedo'], z['material']
            with Image.open(at('cutout.png')) as cut:
                cut.load()
            face = None
            if os.path.exists(at('face.png')):
                try:
                    with Image.open(at('face.png')) as image:
                        face, _ = background.cutout(image, self.config['u2net'], close=True)
                except background.BackgroundError:
                    note = 'หาใบหน้าในภาพใบหน้าไม่เจอ จึงยังไม่ได้ใช้'

            def colour(surface):
                coats.append(paint.CellCoat(surface, cells, cut, face, sides) if own else paint.Coat(surface, albedo, material, cut, face, sides))
                return coats[0]
        started = time.time()
        stats = self._replace(asset, v, t, wanted['height'], lambda new: meshing.build(
            v, t, new, asset['name'], wanted['mode'], wanted['target'], wanted['height'], lambda text, share: self._progress(text, done + (1 - done) * share), colour))
        if face_given := os.path.exists(at('face.png')) and bool(coats):
            if not coats[0].face and not note:
                note = 'ภาพใบหน้าทาบกับโมเดลไม่ตรง จึงใช้สีเดิม ลองภาพหน้าตรงของตัวเดียวกัน ท่าและสีหน้าเหมือนภาพเต็มตัว'
        if coats and asset.get('sides'):
            fits = {side: 'used' if coats[0].sides.get(side) else 'unused' for side in asset['sides']}
            with self.lock:
                asset['sides'] = fits
            if 'unused' in fits.values() and not note:
                note = 'ภาพมุมอื่นทาบกับโมเดลไม่ตรง: ' + ', '.join(SIDE_NAMES[s] for s, f in fits.items() if f == 'unused') + ' ตรวจว่าใส่ถูกช่อง'
        with self.lock:
            asset['face'] = ('used' if coats[0].face else 'unused') if face_given else asset.get('face', 'none')
            asset.update(stats=stats, mesh_seconds=round(time.time() - started, 1), has_colour=colour is not None,
                         mode=wanted['mode'], target=wanted['target'], height=wanted['height'])
        return note

    def _replace(self, asset, v, t, height, build):
        """Build next to the old result and swap at the end, so a failure keeps the last good files. build(folder) returns the statistics."""
        folder = self.folder(asset['id'])
        new = os.path.join(folder, 'new')
        shutil.rmtree(new, ignore_errors=True)
        os.makedirs(new)
        try:
            stats = build(new)
            if asset.get('look') and os.path.exists(os.path.join(new, 'material.png')):
                meshing.set_look(os.path.join(new, 'result.glb'), *asset['look'])
            if bones := rig.load(folder):  # the bones stay where they are; the new mesh needs new weights
                rig.build(v, t, new, new, height, bones, lambda text, share: self._progress(text, .95))
            for name in os.listdir(new):
                os.replace(os.path.join(new, name), os.path.join(folder, name))
        finally:
            shutil.rmtree(new, ignore_errors=True)
        return stats

    def _foreign(self, asset, at, kind, wanted):
        """An imported file: read it, turn it to the front, and make the game mesh."""
        import numpy as np
        started, height = time.time(), wanted['height']
        self._progress('อ่านไฟล์', .02)
        model = glb.read(at('source.glb'))
        if kind == 'import':
            v, t = importer.dense(model)
            self._progress('หาด้านหน้า', .15)
            turn = np.array(wanted.get('turn') or asset.get('turn') or importer.facing(v, t).round())
            v = v @ turn.T
        else:
            turn = np.array(asset['turn'])
            with np.load(at('dense.npz')) as z:
                v, t = z['v'].astype('f8'), z['t'].astype('i8')
        self._progress('อ่านสีจากไฟล์', .2)
        source = importer.Source(importer.turned(model, turn))
        mode, note = wanted['mode'], ''
        if mode == 'auto':  # a mesh that is small enough for a game stays as its maker left it
            mode = 'keep' if len(model.tri) <= 100_000 else 'quad'
        if kind == 'import':
            surface = meshing.Surface(v, t)
            thumb = importer.portrait(surface, source)
            for name in rig.FILES:  # bones of the model as it stood before
                if os.path.exists(at(name)):
                    os.remove(at(name))
            np.savez(at('dense.npz'), v=v.astype('f4'), t=t.astype('u4'))
            meshing.write_view(at('dense.view'), pos=v, nrm=surface.n, tri=t, linePos=v, line=meshing.edges(t))
            thumb.save(at('thumb.png'))
            with self.lock:
                asset.update(has_dense=True, turn=turn.tolist(), rig=None, dense_triangles=len(model.tri), generate_seconds=round(time.time() - started, 1), mode=mode)
                self.save(asset)
        started = time.time()
        words = {'ทาบภาพกับโมเดล': 'เตรียมย้ายสีจากไฟล์เดิม', 'ฉายสีลงโมเดล': 'ย้ายสีจากไฟล์เดิม'}  # nothing is painted here
        ahead = lambda text, share: self._progress(words.get(text, text), .25 + .7 * share)
        if mode == 'keep':
            stats = self._replace(asset, v, t, height, lambda new: importer.build_as_is(v, t, source, new, asset['name'], height, ahead))
        else:
            shape = v, t
            if importer.untidy(t):
                self._progress('รวมชิ้นส่วนเป็นผิวเดียว', .25)
                shape = importer.one_piece(v, t)
            stats = self._replace(asset, v, t, height, lambda new: meshing.build(
                *shape, new, asset['name'], mode, wanted['target'], height, ahead, lambda surface: importer.Coat(surface, source), v))
        if any(m.clear for m in model.materials):
            note = 'โมเดลนี้มีส่วนโปร่งใส โปรแกรมแสดงและส่งออกเป็นผิวทึบ'
        with self.lock:
            asset.update(stats=stats, mesh_seconds=round(time.time() - started, 1), has_colour=source.coloured, mode=mode, target=wanted['target'], height=height)
        return note

    def _rig(self, asset, v, t, joints, height):
        folder = self.folder(asset['id'])
        new = os.path.join(folder, 'new')
        shutil.rmtree(new, ignore_errors=True)
        os.makedirs(new)
        try:
            stats = rig.build(v, t, folder, new, height, joints, self._progress)
            for name in os.listdir(new):
                os.replace(os.path.join(new, name), os.path.join(folder, name))
        finally:
            shutil.rmtree(new, ignore_errors=True)
        with self.lock:
            asset['rig'] = stats
        return ''

    def _cut(self, at):
        """Free the subject from its background."""
        with Image.open(at('input.png')) as image:
            cut, _ = background.cutout(image, self.config['u2net'])
        cut.save(at('cutout.png'))
        thumb = cut.crop(cut.getbbox())
        thumb.thumbnail((320, 320), Image.LANCZOS)
        thumb.save(at('thumb.png'))
        return cut

    def _shape(self, asset, at, progress):
        """Shape and colours from TRELLIS.2. The colours are needed in any case, to tell which side is the front."""
        import numpy as np
        started = time.time()
        progress('ตัดพื้นหลัง', .01)
        cut = self._cut(at)
        v, t, latent = self.trellis.generate(cut, asset['quality'], asset['seed'], lambda text, share: progress(text, .02 + .43 * share))
        progress('ปิดผิวและตัดส่วนที่มองไม่เห็น', .46)
        v, t = shell.close(v, t, lambda share: progress('ปิดผิวและตัดส่วนที่มองไม่เห็น', .46 + .14 * share))
        colours = self.trellis.colour(cut, latent, asset['seed'], lambda text, share: progress(text, .6 + .35 * share))
        progress('หาด้านหน้า', .96)
        turn, shift = paint.upright(meshing.Surface(v, t), paint.Cells(*colours, np.eye(3), np.zeros(3)), cut)
        np.savez(at('latent.npz'), **latent, turn=turn, shift=shift)
        self._keep_cells(at, colours, v, turn, shift, asset['seed'])
        v = (v - shift) @ np.linalg.inv(turn)
        np.savez(at('dense.npz'), v=v.astype('f4'), t=t.astype('u4'))
        meshing.write_view(at('dense.view'), pos=v, nrm=meshing.vertex_normals(v, t), tri=t, linePos=v, line=meshing.edges(t))
        with self.lock:
            asset.update(engine='trellis', has_dense=True, painted=asset.get('paint') != 'none', dense_triangles=len(t), generate_seconds=round(time.time() - started, 1))
            if asset['painted']:
                asset['paint'] = 'trellis'
            self.save(asset)  # if the program is closed now, the shape is still usable
        return v, t

    @staticmethod
    def _keep_cells(at, colours, v, turn, shift, seed):
        """Only the cells by the surface; the rest is hidden inside. v: the surface as TRELLIS.2 placed it."""
        import numpy as np
        cells, values, side = colours
        near = paint.beside(cells, side, v)
        np.savez(at('cells.tmp.npz'), at=cells[near], values=values[near, :5], side=side, turn=turn, shift=shift, seed=seed)
        os.replace(at('cells.tmp.npz'), at('cells.npz'))

    def _colour(self, asset, at, v, t, seed, progress):
        """The colours of TRELLIS.2. Those of the same seed are kept."""
        import numpy as np
        started, old = time.time(), None
        if os.path.exists(at('cells.npz')):
            with np.load(at('cells.npz')) as z:
                old = int(z['seed'])
        if old != seed:
            if not os.path.exists(at('latent.npz')):
                raise trellis.TrellisError('โมเดลนี้ไม่มีข้อมูลให้ TRELLIS.2 ลงสี สร้างโมเดลใหม่อีกครั้ง')
            with np.load(at('latent.npz')) as z:
                latent, turn, shift = {k: z[k] for k in ('x', 'at', 'fine')}, z['turn'], z['shift']
            with Image.open(at('cutout.png')) as cut:
                colours = self.trellis.colour(cut, latent, seed, progress)
            self._keep_cells(at, colours, v @ turn + shift, turn, shift, seed)
        with self.lock:
            asset.update(painted=True, paint='trellis', paint_seconds=round(time.time() - started, 1))
            self.save(asset)
