"""Models from other programs: turn them to the front, and move their colours and fine detail to a game mesh."""
import numpy as np
import open3d as o3d
from PIL import Image

from app import glb, meshing, paint, rig, shell

DENSE = 500_000  # triangles kept of a larger model for the shape; colours always come from the file itself
SHELL = 420  # cells along the longest side when a mesh in pieces is made one
KEEP = 300_000  # most triangles of a game mesh that is used as it came
YAW = np.array([[0., 0, 1], [0, 1, 0], [-1, 0, 0]])  # a quarter turn to the left, for columns
TIP = np.array([[1., 0, 0], [0, 0, -1], [0, 1, 0]])  # a quarter turn that lays a standing model on its back

_line = lambda c: np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4)  # sRGB -> linear
_shown = lambda c: np.where(c <= .0031308, c * 12.92, 1.055 * np.maximum(c, 1e-9) ** (1 / 2.4) - .055)


def weld(pos, tri):
    """One vertex for each place, without triangles that have no area: vertices, triangles, which triangles were kept, and
    the new number of each old vertex."""
    size = max(np.ptp(pos, axis=0).max(), 1e-12)
    _, first, new = np.unique(np.round(pos / size * 1e6).astype('i8'), axis=0, return_index=True, return_inverse=True)
    new = new.reshape(-1)
    t = new[tri]
    kept = (t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 2] != t[:, 0])
    if not kept.any():
        raise glb.GlbError('ไฟล์นี้ไม่มี mesh ข้างใน')
    used, t = np.unique(t[kept], return_inverse=True)
    number = np.full(len(first), -1)
    number[used] = np.arange(len(used))
    return pos[first][used], t.reshape(-1, 3), kept, number[new]


def dense(model):
    """The shape alone: vertices and triangles, thinned out if there are very many."""
    v, t = weld(model.pos, model.tri)[:2]
    if len(t) > DENSE * 1.2:
        m = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(v), o3d.utility.Vector3iVector(t.astype('i4'))).simplify_quadric_decimation(DENSE)
        v, t = weld(np.asarray(m.vertices), np.asarray(m.triangles).astype('i8'))[:2]
    return v, t


def untidy(t):
    """Whether a mesh is of many open or overlapping pieces, which neither way of reducing copes with."""
    return sum(meshing.bad_edges(t)) > .002 * len(t)


def one_piece(v, t, progress=lambda share: None):
    """The outside of a mesh in pieces as one closed surface."""
    middle, size = (v.min(0) + v.max(0)) / 2, np.ptp(v, axis=0).max()
    fine, tri = (v - middle) / size, t
    longest = lambda: np.linalg.norm(fine[tri] - fine[np.roll(tri, 1, 1)], axis=2).max(1)
    while (big := longest() > 1 / SHELL).any():  # shell.close looks at corners and centres only
        a, b, c = tri[big].T
        n = len(fine)
        ab, bc, ca = (n + k * len(a) + np.arange(len(a)) for k in range(3))
        fine = np.concatenate([fine, (fine[a] + fine[b]) / 2, (fine[b] + fine[c]) / 2, (fine[c] + fine[a]) / 2])
        tri = np.concatenate([tri[~big]] + [np.stack(x, 1) for x in ((a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca))])
        if len(tri) > 12_000_000:
            raise meshing.MeshError('โมเดลนี้มีแผ่นซ้อนกันมากเกินไป ลดจำนวนสามเหลี่ยมไม่ได้ ใช้ "คงเดิม" แทน')
    v, t = shell.close(fine, tri, progress, SHELL)
    return v * size + middle, t


def facing(v, t):
    """The turn, for columns, that makes a figure look towards +Z. Files do not say which way that is, and some programs
    use +X, or leave Z up. Anything that is not a figure stays as it is."""
    wide = np.ptp(v, axis=0)
    ways = [np.eye(3), YAW]
    if wide[2] > 1.15 * wide[0]:  # the arms go along Z
        ways.reverse()
    ways += [w @ TIP.T for w in ways]  # lying on its back: Z is up in Blender and others
    for way in ways:
        p = v @ way.T
        try:
            joints = rig.find_joints(p, t)
        except (rig.RigError, IndexError, ValueError):
            continue
        # the toes are further from the shin than the heel
        low, tall = p[:, 1].min(), np.ptp(p[:, 1])
        ahead = 0.
        for side, sign in rig.SIDES:
            mine = sign * (p[:, 0] - joints['Hips'][0]) > 0
            foot, shin = (p[mine & (p[:, 1] > low + a * tall) & (p[:, 1] < low + b * tall)][:, 2] for a, b in ((0, .04), (.12, .17)))
            if len(foot) and len(shin):
                middle = (shin.min() + shin.max()) / 2
                ahead += (foot.max() - middle) - (middle - foot.min())
        return np.diag([-1., 1, -1]) @ way if ahead < -.01 * tall else way
    return np.eye(3)


def turned(model, way):
    model.pos, model.nrm = model.pos @ way.T, model.nrm @ way.T
    return model


class Source:
    """Colours and fine detail of a file, at any point near its surface."""

    def __init__(self, model):
        self.model = m = model
        self.scene = o3d.t.geometry.RaycastingScene()
        self.scene.add_triangles(o3d.core.Tensor(m.pos.astype('f4')), o3d.core.Tensor(m.tri.astype('u4')))
        self.coloured = m.tint is not None or any(x.albedo or x.orm or min(x.colour) < .99 for x in m.materials)
        self.pictures = [{k: self._read(getattr(x, k)) for k in ('albedo', 'orm', 'normal')} for x in m.materials]
        self.tan = meshing.tangents(m.pos, m.nrm, m.uv, m.tri) if m.uv is not None and any(x.normal for x in m.materials) else None

    @staticmethod
    def _read(picture):
        if picture is None:
            return None
        while max(picture.size) > 2560:  # the textures that are made have 2048 pixels; finer ones would flicker
            picture = picture.reduce(2)
        return np.asarray(picture)

    def _find(self, p):
        r = self.scene.compute_closest_points(o3d.core.Tensor(p.astype('f4')))
        tri, uv = r['primitive_ids'].numpy().astype('i8'), r['primitive_uvs'].numpy().astype('f8')
        return tri, np.stack([1 - uv.sum(1), uv[:, 0], uv[:, 1]], 1)

    def _mix(self, values, tri, w):
        return np.einsum('ij,ijk->ik', w, values[self.model.tri[tri]])

    @staticmethod
    def _look(picture, uv):
        """Softly between the pixels; the picture repeats."""
        h, w = picture.shape[:2]
        x, y = uv[:, 0] * w - .5, uv[:, 1] * h - .5
        i, j = np.floor(x).astype('i8'), np.floor(y).astype('i8')
        a, b = (x - i)[:, None].astype('f4'), (y - j)[:, None].astype('f4')
        at = lambda dy, dx: picture[(j + dy) % h, (i + dx) % w].astype('f4')
        return (at(0, 0) * (1 - a) + at(0, 1) * a) * (1 - b) + (at(1, 0) * (1 - a) + at(1, 1) * a) * b

    def colours(self, p):
        """(red, green, blue, metal, roughness, 0) from 0 to 255 at points near the surface."""
        out = np.zeros((len(p), 6), 'f4')
        for start in range(0, len(p), 1_000_000):
            part = slice(start, start + 1_000_000)
            tri, w = self._find(p[part])
            uv = self._mix(self.model.uv, tri, w) if self.model.uv is not None else None
            tint = self._mix(self.model.tint, tri, w) if self.model.tint is not None else 1.
            here = np.zeros((len(tri), 6), 'f4')
            for k, (m, pictures) in enumerate(zip(self.model.materials, self.pictures)):
                on = np.flatnonzero(self.model.mat[tri] == k)
                if not len(on):
                    continue
                factor = np.array(m.colour, 'f8') * (tint[on] if self.model.tint is not None else 1.)
                rgb = self._look(pictures['albedo'], uv[on]) / 255 if pictures['albedo'] is not None else np.ones((len(on), 3))
                here[on, :3] = rgb * 255 if np.all(factor == 1) else _shown((_line(rgb) * factor).clip(0, 1)) * 255
                orm = self._look(pictures['orm'], uv[on]) if pictures['orm'] is not None else np.full((len(on), 3), 255.)
                here[on, 3], here[on, 4] = orm[:, 2] * m.metal, orm[:, 1] * m.rough
            out[part] = here
        return out

    def normals(self, p, about):
        """Directions of the surface with its fine detail. about: the plain directions there, which settle what is outside."""
        out = np.zeros_like(p)
        for start in range(0, len(p), 1_000_000):
            part = slice(start, start + 1_000_000)
            tri, w = self._find(p[part])
            n = meshing._unit(self._mix(self.model.nrm, tri, w))
            if self.tan is not None:
                uv, t = self._mix(self.model.uv, tri, w), self._mix(self.tan[:, :3], tri, w)
                b = np.cross(n, t) * self.tan[self.model.tri[tri, 0], 3:]
                for k, (m, pictures) in enumerate(zip(self.model.materials, self.pictures)):
                    on = np.flatnonzero(self.model.mat[tri] == k) if pictures['normal'] is not None else []
                    if len(on):
                        x = self._look(pictures['normal'], uv[on]) / 127.5 - 1
                        n[on] = meshing._unit(x[:, :1] * m.bump * t[on] + x[:, 1:2] * m.bump * b[on] + x[:, 2:] * n[on])
            side = (n * about[part]).sum(1, keepdims=True)
            out[part] = np.where(side > .2, n, np.where(side < -.2, -n, about[part]))  # some files have faces inside out
        return out


class Relief:
    """The shape for the normal map: rays meet the dense mesh, and the file tells the direction of the surface there."""

    def __init__(self, surface, source):
        self.surface, self.source = surface, source
        self.ray, self.closest = surface.ray, surface.closest

    def normal(self, tri, uv):
        if not len(tri):
            return np.zeros((0, 3))
        s = self.surface
        g = s.t[tri]
        return self.source.normals(s.v[g[:, 0]] * (1 - uv.sum(1))[:, None] + s.v[g[:, 1]] * uv[:, :1] + s.v[g[:, 2]] * uv[:, 1:], s.normal(tri, uv))


class Coat:
    """What meshing.build needs to paint a new game mesh in the colours of the file."""

    def __init__(self, surface, source):
        self.surface, self.source, self.relief = surface, source, Relief(surface, source)
        self.plain = not source.coloured

    def focus(self, v, tris):
        return None, 1.

    def bake(self, mesh):
        return paint.bake(mesh, self.surface, None, None, base=self.source.colours)


def build_as_is(v, t, source, folder, name, height, progress=lambda text, share: None):
    """result.glb and the other files with the mesh of the file itself. v, t: the dense shape, which sets the size."""
    m = source.model
    if len(m.tri) > KEEP:
        raise meshing.MeshError(f'โมเดลนี้มี {len(m.tri):,} สามเหลี่ยม เก็บ mesh เดิมได้ไม่เกิน {KEEP:,} เลือก "ตัวละคร" หรือ "ของประกอบฉาก" เพื่อลดจำนวน')
    low, faces, kept, number = weld(m.pos, m.tri)
    if len(m.materials) == 1 and m.uv is not None and m.tint is None:
        progress('อ่านสีจากไฟล์', .3)
        x = m.materials[0]
        used, tri = np.unique(m.tri[kept], return_inverse=True)
        mesh = meshing.GameMesh(m.pos[used], m.nrm[used], meshing.tangents(m.pos, m.nrm, m.uv, m.tri)[used], m.uv[used], tri.reshape(-1, 3).astype('i8'), number[used])
        size = (x.albedo or x.orm or x.normal or Image.new('RGB', (16, 16))).size
        maps = dict(normal=np.asarray(x.normal) if x.normal else np.full((16, 16, 3), (128, 128, 255), 'u1'))
        if x.normal and x.bump != 1:
            n = maps['normal'] / 127.5 - 1
            n[..., :2] *= x.bump
            maps['normal'] = ((n / np.maximum(np.linalg.norm(n, axis=2, keepdims=True), 1e-6) + 1) * 127.5 + .5).clip(0, 255).astype('u1')
        if source.coloured:
            rgb = np.asarray(x.albedo) if x.albedo else np.full((size[1], size[0], 3), 255, 'u1')
            if min(x.colour) < .999:
                table = _shown((_line(np.arange(256) / 255)[:, None] * np.array(x.colour)).clip(0, 1)) * 255
                rgb = np.stack([(table[:, c] + .5).astype('u1')[rgb[..., c]] for c in range(3)], 2)
            orm = np.asarray(x.orm) if x.orm else np.full((16, 16, 3), 255, 'u1')
            maps['albedo'], maps['material'] = rgb, np.dstack([np.full(orm.shape[:2], 255, 'u1'), (orm[..., 1] * x.rough + .5).astype('u1'), (orm[..., 2] * x.metal + .5).astype('u1')])
        progress('บันทึกไฟล์', .7)
    else:  # one texture for all the materials
        progress('กาง UV', .2)
        mesh = meshing.unwrap(low, faces)
        surface = meshing.Surface(low, faces)
        coat = Coat(surface, source)
        progress('เก็บรายละเอียดลง normal map', .5)
        maps = dict(normal=meshing.bake_normals(mesh, coat.relief))
        if source.coloured:
            progress('ฉายสีลงโมเดล', .65)
            maps['albedo'], maps['material'] = coat.bake(mesh)
        progress('บันทึกไฟล์', .9)
    return meshing.finish(v, height, folder, name, mesh, {k: meshing.to_png(x) for k, x in maps.items()}, low, faces, np.arange(len(faces)))


def portrait(surface, source, size=320):
    """A small picture of the model from the front, see-through around it."""
    side = size * 2
    pos, nrm, _, hit = paint._render(surface, paint.VIEWS[0], side)
    out = np.zeros((side, side, 4), 'u1')
    if hit.any():
        rgb = source.colours(pos[hit])[:, :3] if source.coloured else np.full((hit.sum(), 3), 170.)
        light = np.array([-.35, .5, .8]) / np.linalg.norm([-.35, .5, .8])
        out[hit] = np.hstack([(rgb * (.6 + .45 * np.clip(nrm[hit] @ light, 0, 1))[:, None]).clip(0, 255), np.full((hit.sum(), 1), 255.)]).astype('u1')
    image = Image.fromarray(out, 'RGBA')
    image = image.crop(image.getbbox())
    image.thumbnail((size, size), Image.LANCZOS)
    return image
