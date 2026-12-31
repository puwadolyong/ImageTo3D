"""Read GLB files made by other programs: every mesh of the scene as one list of triangles, with its materials.

Compressed files are common (gltfpack, used by Tripo among others), so EXT_meshopt_compression is unpacked here. Draco is not.
"""
import base64
import io
import json
import struct
from dataclasses import dataclass, field

import numba
import numpy as np
from PIL import Image

KNOWN = {'KHR_mesh_quantization', 'EXT_meshopt_compression', 'KHR_texture_transform', 'EXT_texture_webp', 'EXT_texture_avif'}
LOOKS = ('KHR_materials_', 'KHR_lights_')  # these only change how light plays on a surface
TYPES = {5120: 'i1', 5121: 'u1', 5122: '<i2', 5123: '<u2', 5125: '<u4', 5126: '<f4'}
WIDTH = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4, 'MAT2': 4, 'MAT3': 9, 'MAT4': 16}
MOST = 6_000_000  # triangles
BROKEN = 'อ่านไฟล์ GLB นี้ไม่ได้ ไฟล์อาจเสียหรือโหลดมาไม่ครบ'


class GlbError(Exception):
    """A problem worth showing to the user as is."""


@dataclass
class Material:
    """Pictures are RGB and in the layout of glTF: green roughness, blue metallic; None when there is only a plain value."""
    colour: tuple = (1., 1., 1.)  # linear
    metal: float = 1.
    rough: float = 1.
    albedo: Image.Image = None
    orm: Image.Image = None
    normal: Image.Image = None
    bump: float = 1.
    clear: bool = False  # has see-through parts


@dataclass
class Model:
    pos: np.ndarray
    tri: np.ndarray
    nrm: np.ndarray
    uv: np.ndarray
    tint: np.ndarray  # colours of the vertices, linear, or None
    mat: np.ndarray  # number of the material of each triangle
    materials: list = field(default_factory=list)


# ---------------------------------------------------------------- meshopt

@numba.njit(cache=True)
def _vertices(data, count, stride):
    """Mode ATTRIBUTES, version 0 of the format. Returns None-like empty array when the data ends too early."""
    out = np.zeros((count, stride), np.uint8)
    size = min(256, (8192 // stride) & ~15)
    last = data[len(data) - stride:].copy()
    at, end = 1, len(data) - stride
    column = np.zeros(256 + 16, np.uint8)
    for first in range(0, count, size):
        n = min(size, count - first)
        groups = (n + 15) // 16
        for k in range(stride):
            head = at
            at += (groups + 3) // 4
            if at > end:
                return out[:0]
            for g in range(groups):
                bits = (data[head + g // 4] >> (g % 4 * 2)) & 3
                if bits == 0:
                    column[g * 16:g * 16 + 16] = 0
                    continue
                if at + 16 > len(data):
                    return out[:0]
                if bits == 3:
                    column[g * 16:g * 16 + 16] = data[at:at + 16]
                    at += 16
                    continue
                wide = 2 if bits == 1 else 4
                each, full = 8 // wide, (1 << wide) - 1
                more = at + 16 // each
                for i in range(16):
                    x = (data[at + i // each] >> (8 - wide * (i % each + 1))) & full
                    if x == full:
                        if more >= len(data):
                            return out[:0]
                        x = data[more]
                        more += 1
                    column[g * 16 + i] = x
                at = more
            p = int(last[k])
            for i in range(n):
                x = int(column[i])
                p = (p + ((x >> 1) ^ -(x & 1))) & 255
                out[first + i, k] = p
            last[k] = p
    return out


@numba.njit(cache=True)
def _varint(data, at):
    x = shift = 0
    while at < len(data) and shift < 35:
        b = int(data[at])
        at += 1
        x |= (b & 127) << shift
        shift += 7
        if b < 128:
            break
    return x, at


@numba.njit(cache=True)
def _triangles(data, count):
    """Mode TRIANGLES."""
    out = np.zeros(count, np.int64)
    limit = 13 if data[0] & 15 else 15
    edge, vertex = np.zeros((16, 2), np.int64), np.zeros(16, np.int64)
    e = q = new = last = 0
    at, table = 1 + count // 3, data[len(data) - 16:]
    for i in range(count // 3):
        code = int(data[1 + i])
        if code < 0xf0:
            a, b = edge[(e - 1 - (code >> 4)) & 15]
            f = code & 15
            if f < limit:
                if f == 0:
                    c = new
                    new += 1
                else:
                    c = vertex[(q - 1 - f) & 15]
            else:
                if f != 15:
                    c = last + (f - (f ^ 3))
                else:
                    x, at = _varint(data, at)
                    c = last + ((x >> 1) ^ -(x & 1))
                last = c
            if f == 0 or f >= limit:
                vertex[q & 15] = c
                q += 1
        else:
            if code < 0xfe:
                aux, fa = int(table[code & 15]), 0
            else:
                aux, fa = int(data[at]), 0 if code == 0xfe else 15
                at += 1
                if aux == 0:
                    new = 0
            fb, fc = aux >> 4, aux & 15
            a = b = c = 0
            if fa == 0:
                a = new
                new += 1
            if fb == 0:
                b = new
                new += 1
            else:
                b = vertex[(q - fb) & 15]
            if fc == 0:
                c = new
                new += 1
            else:
                c = vertex[(q - fc) & 15]
            if code >= 0xfe:  # only this kind has numbers written out in full
                if fa == 15:
                    x, at = _varint(data, at)
                    a = last = last + ((x >> 1) ^ -(x & 1))
                if fb == 15:
                    x, at = _varint(data, at)
                    b = last = last + ((x >> 1) ^ -(x & 1))
                if fc == 15:
                    x, at = _varint(data, at)
                    c = last = last + ((x >> 1) ^ -(x & 1))
            vertex[q & 15] = a
            q += 1
            if fb == 0 or (fb == 15 and code >= 0xfe):
                vertex[q & 15] = b
                q += 1
            if fc == 0 or (fc == 15 and code >= 0xfe):
                vertex[q & 15] = c
                q += 1
            edge[e & 15, 0], edge[e & 15, 1] = b, a
            e += 1
        edge[e & 15, 0], edge[e & 15, 1] = c, b
        edge[(e + 1) & 15, 0], edge[(e + 1) & 15, 1] = a, c
        e += 2
        out[3 * i], out[3 * i + 1], out[3 * i + 2] = a, b, c
    return out


@numba.njit(cache=True)
def _sequence(data, count):
    """Mode INDICES."""
    out, last, at = np.zeros(count, np.int64), np.zeros(2, np.int64), 1
    for i in range(count):
        x, at = _varint(data, at)
        k = x & 1
        x >>= 1
        last[k] += (x >> 1) ^ -(x & 1)
        out[i] = last[k]
    return out


def _unpack(data, info):
    """Bytes of a buffer view that was packed with meshopt."""
    count, stride, mode = info['count'], info['byteStride'], info.get('mode', 'ATTRIBUTES')
    data = np.frombuffer(data, 'u1')
    want = {'ATTRIBUTES': 0xa0, 'TRIANGLES': 0xe0, 'INDICES': 0xd0}.get(mode)
    if want is None or len(data) < 17 or not 0 < stride <= 256 or not 0 <= count <= 3 * MOST:
        raise GlbError(BROKEN)
    if data[0] & 0xf0 != want or data[0] & 15 > (0 if mode == 'ATTRIBUTES' else 1):
        raise GlbError('ไฟล์นี้บีบอัดด้วย meshopt รุ่นที่ยังไม่รองรับ ลองส่งออก GLB แบบไม่บีบอัด')
    if mode != 'ATTRIBUTES':
        if mode == 'TRIANGLES' and (count % 3 or len(data) < 1 + count // 3 + 16):
            raise GlbError(BROKEN)
        return (_triangles if mode == 'TRIANGLES' else _sequence)(data, count).astype({2: '<u2', 4: '<u4'}[stride]).tobytes()
    out = _vertices(data, count, stride)
    if len(out) != count:
        raise GlbError(BROKEN)
    way = info.get('filter', 'NONE')
    if way == 'OCTAHEDRAL':
        kind, top = ('i1', 127) if stride == 4 else ('<i2', 32767)
        a = out.reshape(-1).view(kind).reshape(count, 4)
        one = np.maximum(a[:, 2].astype('f8'), 1)
        x, y = a[:, 0] / one, a[:, 1] / one
        z = 1 - abs(x) - abs(y)
        fold = np.minimum(z, 0)
        n = np.stack([x + np.where(x >= 0, fold, -fold), y + np.where(y >= 0, fold, -fold), z], 1)
        a = a.copy()
        a[:, :3] = np.round(n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9) * top)
        return a.tobytes()
    if way == 'EXPONENTIAL':
        a = out.reshape(-1).view('<i4')
        return ((a << 8 >> 8) * 2. ** (a >> 24)).astype('<f4').tobytes()
    if way != 'NONE':
        raise GlbError('ไฟล์นี้บีบอัดแบบที่ยังไม่รองรับ ลองส่งออก GLB แบบไม่บีบอัด')
    return out.tobytes()


# ---------------------------------------------------------------- file

class _File:
    def __init__(self, path):
        with open(path, 'rb') as f:
            data = f.read()
        if data[:4] != b'glTF':
            raise GlbError('ไฟล์นี้ไม่ใช่ GLB ถ้าเป็นไฟล์ชนิดอื่น ให้เปิดใน Blender แล้วส่งออกเป็น glTF Binary (.glb)')
        if struct.unpack_from('<I', data, 4)[0] != 2:
            raise GlbError('ไฟล์นี้เป็น GLB รุ่นเก่า ต้องเป็น glTF 2.0')
        self.doc, self.binary, at = None, b'', 12
        while at + 8 <= len(data):
            size, kind = struct.unpack_from('<II', data, at)
            if at + 8 + size > len(data):
                raise GlbError(BROKEN)
            if kind == 0x4E4F534A and self.doc is None:
                self.doc = json.loads(data[at + 8:at + 8 + size])
            elif kind == 0x004E4942 and not self.binary:
                self.binary = data[at + 8:at + 8 + size]
            at += 8 + size
        needed = {e for e in self.doc.get('extensionsRequired', ()) if e not in KNOWN and not e.startswith(LOOKS)}
        if 'KHR_draco_mesh_compression' in needed:
            raise GlbError('ไฟล์นี้บีบอัดด้วย Draco ซึ่งยังไม่รองรับ ลองส่งออก GLB ใหม่โดยปิด Draco/Compression')
        if 'KHR_texture_basisu' in needed:
            raise GlbError('ภาพสีในไฟล์นี้เป็นแบบ KTX2 ซึ่งยังไม่รองรับ ลองส่งออก GLB ใหม่โดยใช้ภาพ PNG หรือ JPG')
        if needed:
            raise GlbError(f'ไฟล์นี้ใช้ส่วนเสริมที่ยังไม่รองรับ ({", ".join(sorted(needed))})')
        self.views = {}

    def buffer(self, i):
        uri = self.doc['buffers'][i].get('uri')
        if uri is None:
            return self.binary
        return self._link(uri)

    @staticmethod
    def _link(uri):
        if not uri.startswith('data:'):
            raise GlbError('ไฟล์นี้อ้างถึงไฟล์อื่นที่ไม่ได้อยู่ข้างใน ต้องส่งออกแบบรวมเป็นไฟล์เดียว (.glb)')
        return base64.b64decode(uri.split(',', 1)[1])

    def view(self, i):
        """(bytes, stride) of a buffer view."""
        if i not in self.views:
            view = self.doc['bufferViews'][i]
            more = view.get('extensions', {})
            packed = more.get('EXT_meshopt_compression') or more.get('KHR_meshopt_compression')
            source = packed or view
            start = source.get('byteOffset', 0)
            data = self.buffer(source['buffer'])[start:start + source['byteLength']]
            if len(data) != source['byteLength']:
                raise GlbError(BROKEN)
            self.views[i] = (_unpack(data, packed), packed['byteStride']) if packed else (data, view.get('byteStride'))
        return self.views[i]

    def _rows(self, view, offset, kind, width, count, tight=False):
        data, stride = self.view(view)
        size = np.dtype(kind).itemsize * width
        stride = size if tight or not stride else stride
        if not count:
            return np.zeros((0, width), kind)
        if offset + (count - 1) * stride + size > len(data) or stride < size:
            raise GlbError(BROKEN)
        raw = np.lib.stride_tricks.as_strided(np.frombuffer(data, 'u1', offset=offset), (count, size), (stride, 1), writeable=False)
        return np.ascontiguousarray(raw).view(kind).reshape(count, width)

    def array(self, i):
        """An accessor as floats, or as whole numbers when it holds plain ones."""
        a = self.doc['accessors'][i]
        kind, width, count = TYPES[a['componentType']], WIDTH[a['type']], a['count']
        if not 0 <= count <= 3 * MOST:
            raise GlbError(f'โมเดลนี้ใหญ่เกินไป รับได้ไม่เกิน {MOST:,} สามเหลี่ยม')
        out = self._rows(a['bufferView'], a.get('byteOffset', 0), kind, width, count) if 'bufferView' in a else np.zeros((count, width), kind)
        if sparse := a.get('sparse'):
            out, n = out.copy(), sparse['count']
            where, what = sparse['indices'], sparse['values']
            rows = self._rows(where['bufferView'], where.get('byteOffset', 0), TYPES[where['componentType']], 1, n, True)[:, 0]
            out[rows] = self._rows(what['bufferView'], what.get('byteOffset', 0), kind, width, n, True)
        if a.get('normalized') and out.dtype.kind in 'iu':
            out = np.maximum(out / np.iinfo(out.dtype).max, -1)
        return out

    def picture(self, use):
        """The image that a material refers to, or None when it cannot be read."""
        if use is None:
            return None
        texture = self.doc['textures'][use['index']]
        more = texture.get('extensions', {})
        source = next((more[e]['source'] for e in ('EXT_texture_webp', 'EXT_texture_avif') if 'source' in more.get(e, {})), texture.get('source'))
        if source is None:
            return None
        if source not in self.pictures:
            image = self.doc['images'][source]
            data = self.view(image['bufferView'])[0] if 'bufferView' in image else self._link(image['uri'])
            try:
                picture = Image.open(io.BytesIO(data))
                if picture.width * picture.height > 16384 ** 2:
                    raise GlbError('ภาพสีในไฟล์นี้ใหญ่เกินไป')
                picture.load()
                if max(picture.size) > 4096:
                    picture = picture.convert('RGBA' if 'A' in picture.getbands() else 'RGB')
                    picture.thumbnail((4096, 4096), Image.LANCZOS)
            except (OSError, SyntaxError, Image.DecompressionBombError):
                picture = None
            self.pictures[source] = picture
        return self.pictures[source]

    pictures = property(lambda self: self.__dict__.setdefault('_pictures', {}))

    def material(self, i):
        if i is None:
            return Material(metal=0., rough=.7)
        m = self.doc['materials'][i]
        pbr, more = m.get('pbrMetallicRoughness', {}), m.get('extensions', {})
        old = more.get('KHR_materials_pbrSpecularGlossiness')
        if old and not pbr:
            picture = self.picture(old.get('diffuseTexture'))
            out = Material(tuple(old.get('diffuseFactor', (1, 1, 1))[:3]), 0., 1 - old.get('glossinessFactor', 1), picture)
        else:
            out = Material(tuple(pbr.get('baseColorFactor', (1, 1, 1))[:3]), pbr.get('metallicFactor', 1.), pbr.get('roughnessFactor', 1.),
                           self.picture(pbr.get('baseColorTexture')), self.picture(pbr.get('metallicRoughnessTexture')))
        bump = m.get('normalTexture')
        out.normal, out.bump = self.picture(bump), (bump or {}).get('scale', 1.)
        if m.get('alphaMode', 'OPAQUE') != 'OPAQUE' and out.albedo is not None and 'A' in out.albedo.getbands():
            out.clear = float((np.asarray(out.albedo.getchannel('A')) < 128).mean()) > .002
        out.albedo, out.orm, out.normal = (x and x.convert('RGB') for x in (out.albedo, out.orm, out.normal))
        return out

    def slot(self, i):
        """Which set of UV the colours of a material use, and how it is moved: (set, scale, turn, offset)."""
        m = self.doc['materials'][i] if i is not None else {}
        use = m.get('pbrMetallicRoughness', {}).get('baseColorTexture') or m.get('extensions', {}).get('KHR_materials_pbrSpecularGlossiness', {}).get('diffuseTexture') or m.get('normalTexture') or {}
        move = use.get('extensions', {}).get('KHR_texture_transform', {})
        return move.get('texCoord', use.get('texCoord', 0)), np.array(move.get('scale', (1, 1))), move.get('rotation', 0.), np.array(move.get('offset', (0, 0)))


def _matrix(node):
    if 'matrix' in node:
        return np.array(node['matrix'], 'f8').reshape(4, 4).T
    out = np.eye(4)
    x, y, z, w = np.array(node.get('rotation', (0, 0, 0, 1)), 'f8')
    out[:3, :3] = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]) * np.array(node.get('scale', (1, 1, 1)), 'f8')
    out[:3, 3] = node.get('translation', (0, 0, 0))
    return out


def _corners(tri):
    """Smooth normals are not worth much on a list of loose corners, but it is what the format asks for when none are given."""
    return tri.reshape(-1), np.arange(tri.size).reshape(-1, 3)


def _parts(file):
    """(positions, normals, uv, tint, triangles, material number) of every piece in the scene, in its place."""
    doc = file.doc
    nodes = doc.get('nodes', [])
    world, order = {}, []
    roots = doc['scenes'][doc.get('scene', 0)].get('nodes', []) if doc.get('scenes') else sorted(set(range(len(nodes))) - {c for n in nodes for c in n.get('children', ())})
    stack = [(i, np.eye(4)) for i in roots]
    while stack:
        i, above = stack.pop()
        if i in world:
            raise GlbError(BROKEN)
        world[i] = above @ _matrix(nodes[i])
        order.append(i)
        stack += [(c, world[i]) for c in nodes[i].get('children', ())]
    total = 0
    for i in sorted(order):
        node = nodes[i]
        if 'mesh' not in node:
            continue
        bones = None
        if 'skin' in node:  # the pose in which it was saved
            skin = doc['skins'][node['skin']]
            back = file.array(skin['inverseBindMatrices']).reshape(-1, 4, 4).transpose(0, 2, 1) if 'inverseBindMatrices' in skin else np.tile(np.eye(4), (len(skin['joints']), 1, 1))
            bones = np.array([world.get(j, np.eye(4)) @ b for j, b in zip(skin['joints'], back)])
        for part in doc['meshes'][node['mesh']]['primitives']:
            way, has = part.get('mode', 4), part['attributes']
            if way not in (4, 5, 6) or 'POSITION' not in has:
                continue
            if 'KHR_draco_mesh_compression' in part.get('extensions', {}) and 'bufferView' not in doc['accessors'][has['POSITION']]:
                raise GlbError('ไฟล์นี้บีบอัดด้วย Draco ซึ่งยังไม่รองรับ ลองส่งออก GLB ใหม่โดยปิด Draco/Compression')
            p = file.array(has['POSITION']).astype('f8')
            index = file.array(part['indices'])[:, 0].astype('i8') if 'indices' in part else np.arange(len(p))
            if way == 4:
                tri = index[:len(index) // 3 * 3].reshape(-1, 3)
            elif way == 5:
                tri = np.stack([index[:-2], index[1:-1], index[2:]], 1)
                tri[1::2] = tri[1::2][:, [1, 0, 2]]
            else:
                tri = np.stack([np.full(max(len(index) - 2, 0), index[0] if len(index) else 0), index[1:-1], index[2:]], 1)
            if len(tri) and (tri.min() < 0 or tri.max() >= len(p)):
                raise GlbError(BROKEN)
            total += len(tri)
            if total > MOST:
                raise GlbError(f'โมเดลนี้ใหญ่เกินไป รับได้ไม่เกิน {MOST:,} สามเหลี่ยม')
            n = file.array(has['NORMAL']).astype('f8')[:, :3] if 'NORMAL' in has else None
            tint = file.array(has['COLOR_0'])[:, :3].astype('f8') if 'COLOR_0' in has else None
            if tint is not None and (tint > .996).all():
                tint = None
            number = part.get('material')
            channel, scale, turn, offset = file.slot(number)
            uv = None
            if f'TEXCOORD_{channel}' in has:
                c, s = np.cos(turn), np.sin(turn)
                uv = file.array(has[f'TEXCOORD_{channel}']).astype('f8') * scale @ np.array([[c, -s], [s, c]]) + offset
            if bones is not None and 'JOINTS_0' in has:
                w = file.array(has['WEIGHTS_0']).astype('f8')
                move = np.einsum('ij,ijkl->ikl', w / np.maximum(w.sum(1, keepdims=True), 1e-9), bones[file.array(has['JOINTS_0']).astype('i8')])
            else:
                move = world[i][None]
            p = np.einsum('ikl,il->ik', np.broadcast_to(move[:, :3, :3], (len(p), 3, 3)), p) + move[:, :3, 3]
            flip = np.linalg.det(move[0, :3, :3]) < 0
            if n is None:  # flat faces: every corner its own
                at, tri = _corners(tri)
                q = p[at].reshape(-1, 3, 3)
                n = np.repeat(np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]) * (-1 if flip else 1), 3, 0)
                p, uv, tint = p[at], uv if uv is None else uv[at], tint if tint is None else tint[at]
            else:
                n = np.einsum('ikl,il->ik', np.broadcast_to(np.linalg.pinv(move[:, :3, :3]).transpose(0, 2, 1), (len(n), 3, 3)), n)
            if flip:
                tri = tri[:, ::-1]
            yield p, n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12), uv, tint, tri, number


def read(path):
    """The whole scene of a file as one Model, Y up."""
    try:
        file = _File(path)
        parts = [p for p in _parts(file) if len(p[4])]
        if not parts:
            raise GlbError('ไฟล์นี้ไม่มี mesh ข้างใน')
        numbers = list(dict.fromkeys(p[5] for p in parts))
        materials = [file.material(i) for i in numbers]
    except (KeyError, IndexError, ValueError, TypeError, AttributeError, struct.error, RecursionError, np.linalg.LinAlgError) as e:
        raise GlbError(BROKEN) from e
    start = np.cumsum([0] + [len(p[0]) for p in parts])
    join = lambda k, empty: None if all(p[k] is None for p in parts) else np.concatenate([empty(len(p[0])) if p[k] is None else p[k] for p in parts])
    out = Model(np.concatenate([p[0] for p in parts]), np.concatenate([p[4] + s for p, s in zip(parts, start)]), np.concatenate([p[1] for p in parts]),
                join(2, lambda n: np.zeros((n, 2))), join(3, lambda n: np.ones((n, 3))), np.concatenate([np.full(len(p[4]), numbers.index(p[5])) for p in parts]), materials)
    for part, m in zip(parts, (materials[numbers.index(p[5])] for p in parts)):
        if part[2] is None:
            m.albedo = m.orm = m.normal = None
    if not np.isfinite(out.pos).all() or np.ptp(out.pos, axis=0).max() <= 0:
        raise GlbError(BROKEN)
    return out
