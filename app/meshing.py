"""Dense mesh -> game mesh: clean, retopology, UV, normal map, GLB/OBJ export.

No Blender and no ComfyUI. All meshes are Y-up with the front facing +Z (glTF convention).
"""
import io
import json
import os
import struct
import subprocess
import sys
import tempfile
from collections import defaultdict
from dataclasses import dataclass

import numba
import numpy as np
import open3d as o3d
import trimesh
import xatlas
from PIL import Image
from scipy import ndimage, sparse
from scipy.sparse import csgraph, linalg

HERE = os.path.dirname(os.path.abspath(__file__))


class MeshError(Exception):
    """A problem worth showing to the user as is."""


def _unit(a):
    return a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)


# ---------------------------------------------------------------- clean

def clean(vertices, faces, min_share=0.002):
    """Merge duplicate vertices and drop tiny floating pieces."""
    mesh = trimesh.Trimesh(vertices, faces, process=False)
    mesh.merge_vertices()
    mesh.update_faces(mesh.nondegenerate_faces())
    pieces = trimesh.graph.connected_components(mesh.face_adjacency, nodes=np.arange(len(mesh.faces)))
    if not len(pieces):
        raise MeshError('โมเดลที่ได้ว่างเปล่า ลองเปลี่ยนภาพหรือ seed')
    smallest = max(map(len, pieces)) * min_share
    keep = np.sort(np.concatenate([p for p in pieces if len(p) >= smallest]))
    mesh.update_faces(keep)
    mesh.remove_unreferenced_vertices()
    return np.asarray(mesh.vertices, 'f8'), np.asarray(mesh.faces, 'i8')


def vertex_normals(v, t):
    """Angle-weighted vertex normals."""
    p = v[t]
    n = _unit(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]))
    out = np.zeros_like(v)
    for k in range(3):
        a, b = _unit(p[:, (k + 1) % 3] - p[:, k]), _unit(p[:, (k + 2) % 3] - p[:, k])
        np.add.at(out, t[:, k], n * np.arccos(np.clip((a * b).sum(1), -1, 1))[:, None])
    return _unit(out)


class Surface:
    """Ray and closest-point queries against the dense mesh."""

    def __init__(self, v, t):
        self.v, self.t, self.n = v, t, vertex_normals(v, t)
        self.scene = o3d.t.geometry.RaycastingScene()
        self.scene.add_triangles(o3d.core.Tensor(v.astype('f4')), o3d.core.Tensor(t.astype('u4')))

    def closest(self, p):
        r = self.scene.compute_closest_points(o3d.core.Tensor(p.astype('f4')))
        return r['points'].numpy().astype('f8'), r['primitive_ids'].numpy().astype('i8'), r['primitive_uvs'].numpy().astype('f8')

    def ray(self, p, d):
        r = self.scene.cast_rays(o3d.core.Tensor(np.hstack([p, d]).astype('f4')))
        return r['t_hit'].numpy(), r['primitive_ids'].numpy().astype('i8'), r['primitive_uvs'].numpy().astype('f8')

    def normal(self, tri, uv):
        g = self.t[tri]
        return _unit(self.n[g[:, 0]] * (1 - uv.sum(1))[:, None] + self.n[g[:, 1]] * uv[:, :1] + self.n[g[:, 2]] * uv[:, 1:])


# ---------------------------------------------------------------- retopology

def decimate(v, t, target):
    mesh = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(v), o3d.utility.Vector3iVector(t.astype('i4')))
    mesh = mesh.simplify_quadric_decimation(int(target))
    mesh.remove_degenerate_triangles()
    mesh.remove_unreferenced_vertices()
    return np.asarray(mesh.vertices).copy(), [list(map(int, f)) for f in np.asarray(mesh.triangles)]


def _instant_meshes(v, t, vertex_count):
    """Run in a child process: a crash in the native code must not take the program down."""
    with tempfile.TemporaryDirectory() as tmp:
        src, dst = os.path.join(tmp, 'in.npz'), os.path.join(tmp, 'out.npz')
        np.savez(src, v=v.astype('f4'), t=t.astype('u4'), n=vertex_count)
        try:
            run = subprocess.run([sys.executable, os.path.join(HERE, 'remesh_worker.py'), src, dst],
                                 capture_output=True, timeout=180,
                                 creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        except subprocess.TimeoutExpired:
            raise MeshError('จัด mesh แบบสี่เหลี่ยมนานเกินไป ลองลดจำนวน polygon หรือใช้แบบของประกอบฉาก')
        if run.returncode or not os.path.exists(dst):
            raise MeshError('จัด mesh แบบสี่เหลี่ยมไม่สำเร็จกับโมเดลนี้ ลองเปลี่ยนจำนวน polygon หรือใช้แบบของประกอบฉาก')
        with np.load(dst) as z:
            return z['v'].astype('f8'), z['q'].astype('i8')


def _two_groups(count, a, b):
    """Colour the ends of every link differently. None when that is impossible."""
    # Every point twice, once in each colour, and every link joins opposite colours. A point whose two copies
    # hang together would need both colours.
    ends = np.r_[a, a + count], np.r_[b + count, b]
    label = csgraph.connected_components(sparse.coo_matrix((np.ones(2 * len(a)), ends), (2 * count,) * 2), directed=False)[1]
    first, second = label[:count], label[count:]
    return None if (first == second).any() else (first > second).astype('i8')


def _unsplit(v, q):
    """Undo the last step of Instant Meshes, which splits every face in four.

    Asking for four times as many faces and merging them again gives the same number of polygons,
    but the pattern is laid out twice as finely, so fingers and thin tips survive.
    """
    count = len(v)
    side = _two_groups(count, q.ravel(), np.roll(q, -1, 1).ravel())
    if side is None:
        return None
    valence = np.bincount(np.unique(np.sort(np.stack([q.ravel(), np.roll(q, -1, 1).ravel()], 1), 1), axis=0).ravel(), minlength=count)
    middle = max((0, 1), key=lambda k: (valence[side == k] == 4).mean())  # new points on the old edges
    q = np.where((side[q[:, 0]] == middle)[:, None], np.roll(q, -1, 1), q)
    end = _two_groups(count, q[:, 0], q[:, 2])
    if end is None:
        return None
    best = None
    for centre in (0, 1):  # both choices are a good mesh: take the one with more quads
        r = np.where((end[q[:, 0]] == centre)[:, None], np.roll(q, -2, 1), q)  # corner, middle, centre, middle
        around = defaultdict(dict)
        for corner, out, c, into in r.tolist():
            around[c][into] = corner, out
        faces = []
        for steps in around.values():
            while steps:
                into, (corner, out) = steps.popitem()
                loop, first = [corner], into
                while out != first and out in steps:
                    corner, out = steps.pop(out)
                    loop.append(corner)
                if len(loop) > 2 and len(set(loop)) == len(loop):
                    faces.append(loop)
        odd = sum(len(f) != 4 for f in faces)
        if best is None or odd < best[0]:
            best = odd, faces
    return [[f[0], *f[i:i + 3]] for f in best[1] for i in range(1, len(f) - 1, 2)]


def _open_edges(faces):
    half = {(f[i], f[(i + 1) % len(f)]) for f in faces for i in range(len(f))}
    return [(a, b) for a, b in half if (b, a) not in half]


def _fill_holes(v, faces):
    following = defaultdict(list)
    for a, b in sorted(_open_edges(faces)):
        following[b].append(a)  # reversed, so the new face winds like its neighbours
    v = list(v)
    for start in list(following):
        while following[start]:
            path, at = [start], {start: 0}
            while following[path[-1]]:
                n = following[path[-1]].pop()
                if n not in at:
                    at[n] = len(path)
                    path.append(n)
                    continue
                loop = path[at[n]:]
                for x in loop[1:]:
                    at.pop(x, None)
                path = path[:at[n] + 1]
                if len(loop) in (3, 4):
                    faces.append(loop)
                elif len(loop) > 4:
                    v.append(np.mean([v[i] for i in loop], 0))
                    faces += [[loop[i], loop[(i + 1) % len(loop)], len(v) - 1] for i in range(len(loop))]
    return np.array(v), faces


def _close(v, faces, rounds=8):
    """Make every edge belong to exactly two faces that agree on inside and outside."""
    for k in range(rounds):
        seen, keep = set(), []
        for f in faces:
            half = {(f[i], f[(i + 1) % len(f)]) for i in range(len(f))}
            if len(half) == len(f) and not half & seen:
                seen |= half
                keep.append(f)
        loose = {x for edge in _open_edges(keep) for x in edge} if k > 1 else set()
        # A hole that cannot be closed as it is: widen it by one ring of faces and try again.
        faces = [f for f in keep if not loose.intersection(f)]
        v, faces = _fill_holes(v, faces)
        tris, _ = triangulate(v, faces)
        if not any(bad_edges(tris)):
            break
    return v, faces


class _Enlarger:
    """The mesh with thin and strongly curved parts blown up, such as fingers and faces.

    Instant Meshes makes every quad the same size. On this version that size suits all parts,
    and moving the result back to the real shape leaves small quads where the detail is.
    """

    def __init__(self, v, t, surface):
        self.v, self.height = v, np.linalg.norm(np.ptp(v, axis=0))
        random = np.random.default_rng(0)
        depth = []
        for k in range(9):  # thickness below each vertex: median of a few rays into the body
            inward = _unit(-surface.n + (.45 if k else 0) * _unit(random.normal(size=v.shape)))
            dist = surface.ray(v - surface.n * self.height * 1e-4, inward)[0]
            depth.append(np.where(np.isfinite(dist), dist, self.height))
        self.depth = np.maximum(np.median(depth, 0), 1e-9)
        self.i, self.j = edges(t).T
        self.piece = csgraph.connected_components(sparse.coo_matrix((np.ones(len(self.i)), (self.i, self.j)), (len(v),) * 2), directed=False)[1]
        length = np.linalg.norm(v[self.i] - v[self.j], axis=1)
        self.step = length.mean()
        self.plain = self._laplacian(np.ones(len(self.i)))
        smooth = self._smoother(.008)
        mean = np.stack([smooth(surface.n[:, c]) for c in range(3)], 1)
        self.curved = np.maximum(np.sqrt(np.clip(1 - (mean ** 2).sum(1), 0, 1)) - .12, 0)
        self.even = self._smoother(.012)
        self.weight = 1 / np.maximum(length / self.step, .05)
        self.solve = linalg.factorized((self._laplacian(self.weight) + 1e-9 * sparse.eye(len(v))).tocsc())

    def _laplacian(self, w):
        a = sparse.coo_matrix((w, (self.i, self.j)), (len(self.v),) * 2).tocsr()
        a = a + a.T
        return sparse.diags(np.asarray(a.sum(1)).ravel()) - a

    def _smoother(self, radius):
        return linalg.factorized((sparse.eye(len(self.v)) + (radius * self.height / self.step) ** 2 / 6 * self.plain).tocsc())

    def __call__(self, thin, bend, most):
        v, i, j, n = self.v, self.i, self.j, len(self.i)
        scale = np.maximum(thin * self.height / self.depth, 1 + bend * 4 * self.curved)
        scale = np.exp(self.even(np.log(np.clip(scale, 1, most))))
        # the shape whose edges are as close as possible to the scaled edges
        pull = (v[i] - v[j]) * ((scale[i] + scale[j]) / 2 * self.weight)[:, None]
        row = np.r_[i, j], np.r_[:n, :n]
        pull = sparse.coo_matrix((np.r_[np.ones(n), -np.ones(n)], row), (len(v), n)).tocsr() @ pull
        big = np.stack([self.solve(pull[:, c]) for c in range(3)], 1)
        # Edges say nothing about where separate pieces lie, so all of them end up around the origin, inside each other.
        # Put them side by side; a point of one would otherwise be taken for a point of another.
        count = self.piece.max() + 1
        if count > 1:
            low, high = np.full((count, 3), np.inf), np.full((count, 3), -np.inf)
            np.minimum.at(low, self.piece, big)
            np.maximum.at(high, self.piece, big)
            wide = (high - low)[:, 0] + .05 * (high - low).max()
            start = np.stack([np.cumsum(wide) - wide, np.zeros(count), np.zeros(count)], 1)
            big += (start - low)[self.piece]
        return big


def _flipped(v, tris, surface):
    """Triangles that face away from the surface they stand for."""
    p = v[tris]
    _, near, uv = surface.closest(p.mean(1))
    return (np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]) * surface.normal(near, uv)).sum(1) < 0


def _untangle(v, faces, surface, rounds=12):
    """Even out the vertices around flipped triangles."""
    tris, _ = triangulate(v, faces)
    bad = _flipped(v, tris, surface)
    best, least = v, bad.sum()
    link = edges(faces)
    link = np.concatenate([link, link[:, ::-1]])
    degree = np.maximum(np.bincount(link[:, 0], minlength=len(v)), 1)[:, None]
    for _ in range(rounds):
        if not bad.any():
            break
        move = np.zeros(len(v), bool)
        move[tris[bad]] = True
        move[link[move[link[:, 0]], 1]] = True  # and their neighbours
        mean = np.zeros_like(v)
        np.add.at(mean, link[:, 0], v[link[:, 1]])
        v = v.copy()
        v[move] = surface.closest((mean / degree)[move])[0]
        bad = _flipped(v, tris, surface)
        if bad.sum() < least:
            best, least = v, bad.sum()
    return best, int(least)


def _fit(v, faces, surface, rounds=6):
    """Move the vertices so that the faces, not only the corners, follow the real shape."""
    tris, _ = triangulate(v, faces)
    count, share = len(v), len(surface.v) / len(v)
    reach = .03 * np.linalg.norm(np.ptp(surface.v, axis=0))
    i, j = edges(faces).T
    near = sparse.coo_matrix((np.ones(len(i)), (i, j)), (count, count)).tocsr()
    near = near + near.T
    bend = sparse.eye(count) - sparse.diags(1 / np.maximum(np.asarray(near.sum(1)).ravel(), 1)) @ near
    bend, stiff = bend.T @ bend, .3
    for k in range(rounds):
        low = Surface(v, tris)
        place, tri, uv = low.closest(surface.v)
        flat = _unit(np.cross(v[tris[:, 1]] - v[tris[:, 0]], v[tris[:, 2]] - v[tris[:, 0]]))
        use = ((flat[tri] * surface.n).sum(1) > (-.2 if k < 3 else .2)) & (np.linalg.norm(place - surface.v, axis=1) < reach)
        weight = np.stack([1 - uv.sum(1), uv[:, 0], uv[:, 1]], 1)[use]
        to = sparse.coo_matrix((weight.ravel(), (np.repeat(np.arange(len(weight)), 3), tris[tri[use]].ravel())), (len(weight), count)).tocsr()
        solve = linalg.factorized((to.T @ to / share + stiff * bend + .02 * sparse.eye(count)).tocsc())
        right = to.T @ surface.v[use] / share + stiff * (bend @ v) + .02 * v
        v = np.stack([solve(right[:, c]) for c in range(3)], 1)
        stiff *= .7
    return v


def _pieces(count, faces):
    """Number of separate pieces and of handles (a bridge between two fingers is a handle)."""
    link = edges(faces)
    graph = sparse.coo_matrix((np.ones(len(link)), (link[:, 0], link[:, 1])), (count, count))
    used = np.unique(link)
    pieces = csgraph.connected_components(graph, directed=False)[0] - (count - len(used))
    return pieces, pieces - (len(used) - len(link) + len(faces)) / 2


def quads(v, t, target, surface):
    """Quad-dominant retopology with Instant Meshes, denser on small parts. Tries a few settings and keeps the best."""
    height, best = np.linalg.norm(np.ptp(v, axis=0)), None
    points, real = o3d.core.Tensor(v.astype('f4')), _pieces(len(v), t)
    enlarge = _Enlarger(v, t, surface)
    for setting in ((.08, 2., 3.5), (.1, 1., 3.), (.08, 1.5, 3.)):
        try:
            qv, faces = _quads(v, t, target, surface, enlarge(*setting))
        except MeshError as e:
            failure = e
            continue
        qv, _ = _untangle(qv, faces, surface)
        qv, flipped = _untangle(_fit(qv, faces, surface), faces, surface)
        tris, _ = triangulate(qv, faces)
        p = qv[tris]
        error = Surface(qv, tris).scene.compute_distance(points).numpy() / height  # missing parts
        extra = surface.scene.compute_distance(o3d.core.Tensor(np.concatenate(
            [p.mean(1), (p[:, 0] + p[:, 1]) / 2, (p[:, 1] + p[:, 2]) / 2, (p[:, 2] + p[:, 0]) / 2]).astype('f4'))).numpy() / height  # webs
        cost = sum(e.mean() + np.percentile(e, 99) / 4 + e.max() / 20 for e in (error, extra)) + flipped / len(tris) / 20
        pieces, handles = _pieces(len(qv), faces)
        cost += (abs(pieces - real[0]) + abs(handles - real[1])) * 2e-5
        cost += sum(bad_edges(tris)) * 2e-3
        if best is None or cost < best[0]:
            best = cost, qv, faces
    if best is None:
        raise failure
    return best[1:]


def _quads(v, t, target, surface, big):
    # Four times as many faces as wanted, see _unsplit, and a quad is two triangles.
    # It often returns fewer faces than asked on thin or detailed shapes, so correct and retry.
    ask, best = int(target) / 2, None
    for _ in range(3):
        qv, q = _instant_meshes(big, t, max(30, int(ask)))
        faces = []
        for row in _unsplit(qv, q) or []:
            f = [x for i, x in enumerate(row) if x != row[i - 1]]
            if len(f) >= 3 and len(set(f)) == len(f):
                faces.append(f)
        got = 2 * len(faces)
        if best is None or abs(got - target) < abs(best[2] - target):
            best = qv, faces, got
        if 0.85 * target <= got <= 1.1 * target:
            break
        ask *= min(4., max(.25, target / max(got, 1)))
    qv, faces, _ = best
    if len(faces) < 20:
        raise MeshError('จำนวน polygon น้อยเกินไปสำหรับโมเดลนี้ ลองเพิ่มจำนวน')
    # the same place on the real shape
    _, near, uv = Surface(big, t).closest(qv)
    p = v[t[near]]
    there = qv
    qv = p[:, 0] * (1 - uv.sum(1))[:, None] + p[:, 1] * uv[:, :1] + p[:, 2] * uv[:, 1:]
    # Enlarged parts can run into each other. Nothing was made smaller, so an edge that is much longer on the real shape
    # joins two places that only met there.
    apart = lambda f: any(np.linalg.norm(qv[a] - qv[b]) > 3 * np.linalg.norm(there[a] - there[b]) + 1e-9 for a, b in zip(f, f[1:] + f[:1]))
    faces = [f for f in faces if not apart(f)]
    qv, faces = _close(qv, faces)
    used = np.unique(np.concatenate([np.array(f) for f in faces]))
    remap = np.full(len(qv), -1)
    remap[used] = np.arange(len(used))
    return qv[used], [[int(remap[i]) for i in f] for f in faces]


def triangulate(v, faces):
    """Split quads along the short diagonal, but never along one that is already an edge."""
    key = lambda a, b: (a, b) if a < b else (b, a)
    used = {key(f[i], f[(i + 1) % len(f)]) for f in faces for i in range(len(f))}
    tris, owner = [], []
    for n, f in enumerate(faces):
        if len(f) == 3:
            tris.append(f)
            owner.append(n)
            continue
        a, b, c, d = f
        ac = np.linalg.norm(v[a] - v[c]) <= np.linalg.norm(v[b] - v[d])
        if key(*((a, c) if ac else (b, d))) in used:
            ac = not ac
        used.add(key(*((a, c) if ac else (b, d))))
        tris += [[a, b, c], [a, c, d]] if ac else [[b, c, d], [b, d, a]]
        owner += [n, n]
    return np.array(tris, 'i8'), np.array(owner, 'i8')


# ---------------------------------------------------------------- UV and normal map

@numba.njit(cache=True)
def _raster(uv, tri, size):
    face = np.full((size, size), -1, numba.int64)
    bary = np.zeros((size, size, 3), numba.float32)
    for f in range(len(tri)):
        a, b, c = uv[tri[f, 0]] * size - .5, uv[tri[f, 1]] * size - .5, uv[tri[f, 2]] * size - .5
        d = (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])
        if abs(d) < 1e-12:
            continue
        for y in range(max(0, int(np.floor(min(a[1], b[1], c[1])))), min(size - 1, int(np.ceil(max(a[1], b[1], c[1])))) + 1):
            for x in range(max(0, int(np.floor(min(a[0], b[0], c[0])))), min(size - 1, int(np.ceil(max(a[0], b[0], c[0])))) + 1):
                w1 = ((x - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (y - a[1])) / d
                w2 = ((b[0] - a[0]) * (y - a[1]) - (x - a[0]) * (b[1] - a[1])) / d
                w0 = 1 - w1 - w2
                if w0 >= -1e-9 and w1 >= -1e-9 and w2 >= -1e-9:
                    face[y, x] = f
                    bary[y, x, 0], bary[y, x, 1], bary[y, x, 2] = w0, w1, w2
    return face, bary


@dataclass
class GameMesh:
    """Vertices are split along UV seams; `source` maps them back to the unsplit mesh."""
    pos: np.ndarray
    nrm: np.ndarray
    tan: np.ndarray
    uv: np.ndarray
    tri: np.ndarray
    source: np.ndarray


def tangents(p, n, uv, tri):
    """Direction of the U axis of the texture at each vertex, and on which side of it V goes."""
    e1, e2 = p[tri[:, 1]] - p[tri[:, 0]], p[tri[:, 2]] - p[tri[:, 0]]
    d1, d2 = uv[tri[:, 1]] - uv[tri[:, 0]], uv[tri[:, 2]] - uv[tri[:, 0]]
    det = d1[:, 0] * d2[:, 1] - d2[:, 0] * d1[:, 1]
    det = np.where(abs(det) < 1e-14, 1e-14, det)[:, None]
    area = np.linalg.norm(np.cross(e1, e2), axis=1, keepdims=True)
    ft, fb = _unit((e1 * d2[:, 1:] - e2 * d1[:, 1:]) / det) * area, _unit((e2 * d1[:, :1] - e1 * d2[:, :1]) / det) * area
    tan, bit = np.zeros_like(p), np.zeros_like(p)
    for k in range(3):
        np.add.at(tan, tri[:, k], ft)
        np.add.at(bit, tri[:, k], fb)
    tan -= n * (tan * n).sum(1, keepdims=True)
    # a vertex whose tangents cancel out still needs a valid direction
    weak = np.linalg.norm(tan, axis=1) < 1e-12
    tan[weak] = np.cross(n[weak], np.where(abs(n[weak][:, :1]) < .9, [[1., 0, 0]], [[0, 1., 0]]))
    tan = _unit(tan)
    sign = np.where((np.cross(n, tan) * bit).sum(1) < 0, -1., 1.)
    return np.hstack([tan, sign[:, None]])


def unwrap(v, t, chosen=None, zoom=1.):
    """UV layout. The chosen triangles get `zoom` times more texture length."""
    n = vertex_normals(v, t)
    if chosen is None:
        source, tri, uv = xatlas.parametrize(v.astype('f4'), t.astype('u4'), n.astype('f4'))
    else:
        # texture space follows size, so lay out an enlarged, separate copy of the chosen part
        inside = np.unique(t[chosen])
        copy = np.full(len(v), -1)
        copy[inside] = len(v) + np.arange(len(inside))
        split = np.where(chosen[:, None], copy[t], t)
        source, tri, uv = xatlas.parametrize(np.vstack([v, v[inside] * zoom]).astype('f4'), split.astype('u4'), np.vstack([n, n[inside]]).astype('f4'))
        source = np.r_[np.arange(len(v)), inside][source]
    source, tri, uv = source.astype('i8'), tri.astype('i8'), uv.astype('f8')
    p, n = v[source], n[source]
    return GameMesh(p, n, tangents(p, n, uv, tri), uv, tri, source)


def bake_normals(mesh, surface, size=2048):
    """Tangent-space normal map (glTF/OpenGL, +Y up) of the dense surface."""
    face, bary = _raster(mesh.uv, mesh.tri, size)
    hit = face >= 0
    corner, w = mesh.tri[face[hit]], bary[hit][:, :, None].astype('f8')
    p, n = (mesh.pos[corner] * w).sum(1), _unit((mesh.nrm[corner] * w).sum(1))
    t = (mesh.tan[corner][:, :, :3] * w).sum(1)
    b = np.cross(n, t) * mesh.tan[corner[:, 0], 3:]
    # nearest dense surface along the normal, either way, that faces the same side
    reach = 0.02 * np.linalg.norm(np.ptp(mesh.pos, axis=0))
    best = np.full(len(p), np.inf)
    dense = np.zeros_like(p)
    for side in (1., -1.):
        dist, tri, uv = surface.ray(p - side * n * 1e-5, side * n)
        ok = np.flatnonzero((dist < reach) & (dist < best))
        m = surface.normal(tri[ok], uv[ok])
        front = (m * n[ok]).sum(1) > 0.05
        best[ok[front]], dense[ok[front]] = dist[ok[front]], m[front]
    miss = ~np.isfinite(best)
    if miss.any():
        _, tri, uv = surface.closest(p[miss])
        m = surface.normal(tri, uv)
        dense[miss] = np.where((m * n[miss]).sum(1, keepdims=True) > 0.05, m, n[miss])
    # invert exactly what a glTF renderer does: normalize(x*T + y*B + z*N)
    det = (t * np.cross(b, n)).sum(1)
    det = np.where(abs(det) < 1e-9, 1e-9, det)
    local = np.stack([(dense * np.cross(b, n)).sum(1), (dense * np.cross(n, t)).sum(1), (dense * np.cross(t, b)).sum(1)], 1) / det[:, None]
    local[:, 2] = np.maximum(local[:, 2], 0.02)
    img = np.full((size, size, 3), (.5, .5, 1.), 'f4')
    img[hit] = _unit(local) * .5 + .5
    idx = ndimage.distance_transform_edt(~hit, return_distances=False, return_indices=True)
    img = img[idx[0], idx[1]]  # extend past UV borders so mip maps do not bleed
    return (img * 255 + .5).clip(0, 255).astype('u1')


def to_png(pixels):
    out = io.BytesIO()
    Image.fromarray(pixels).save(out, 'PNG')
    return out.getvalue()


# ---------------------------------------------------------------- files

def placement(v, height):
    """Scale and offset that stand the model on the floor, centred, at the given height."""
    lo, hi = v.min(0), v.max(0)
    return height / max(hi[1] - lo[1], 1e-9), -np.array([(lo[0] + hi[0]) / 2, lo[1], (lo[2] + hi[2]) / 2])


def write_glb(path, mesh, maps, scale, offset, name):
    """maps: PNG bytes under 'normal' and, for a painted model, 'albedo' and 'material'."""
    parts = [((mesh.pos + offset) * scale, 'VEC3', 5126, 34962), (mesh.nrm, 'VEC3', 5126, 34962), (mesh.tan, 'VEC4', 5126, 34962),
             (mesh.uv, 'VEC2', 5126, 34962), (mesh.tri.reshape(-1), 'SCALAR', 5125, 34963)]
    blob, views, accessors = b'', [], []
    for data, kind, comp, target in parts:
        data = data.astype('<u4' if comp == 5125 else '<f4')
        views.append(dict(buffer=0, byteOffset=len(blob), byteLength=data.nbytes, target=target))
        accessors.append(dict(bufferView=len(views) - 1, componentType=comp, count=len(data), type=kind))
        if len(accessors) == 1:
            accessors[0].update(min=data.min(0).tolist(), max=data.max(0).tolist())
        blob += data.tobytes()
    images = []
    for kind, png in maps.items():
        images.append(dict(bufferView=len(views), mimeType='image/png', name=f'{name}_{kind}'))
        views.append(dict(buffer=0, byteOffset=len(blob), byteLength=len(png)))
        blob += png + b'\0' * (-len(png) % 4)
    use = {kind: dict(index=i) for i, kind in enumerate(maps)}
    if 'albedo' in use:
        pbr = dict(baseColorTexture=use['albedo'], metallicRoughnessTexture=use['material'])
    else:
        pbr = dict(baseColorFactor=[.6, .6, .6, 1], metallicFactor=0, roughnessFactor=.7)
    doc = dict(
        asset=dict(version='2.0', generator='ImageTo3D'), scene=0, scenes=[dict(nodes=[0])], nodes=[dict(mesh=0, name=name)],
        meshes=[dict(name=name, primitives=[dict(attributes=dict(POSITION=0, NORMAL=1, TANGENT=2, TEXCOORD_0=3), indices=4, material=0)])],
        materials=[dict(name=name, pbrMetallicRoughness=pbr, normalTexture=use['normal'])],
        textures=[dict(source=i, sampler=0) for i in range(len(images))], samplers=[dict(magFilter=9729, minFilter=9987)],
        images=images,
        bufferViews=views, accessors=accessors, buffers=[dict(byteLength=len(blob))])
    text = json.dumps(doc, ensure_ascii=False).encode()
    text += b' ' * (-len(text) % 4)
    with open(path, 'wb') as f:
        f.write(struct.pack('<III', 0x46546C67, 2, 28 + len(text) + len(blob)))
        f.write(struct.pack('<II', len(text), 0x4E4F534A) + text + struct.pack('<II', len(blob), 0x004E4942) + blob)


def set_look(path, rough, metal):
    """Change how a coloured GLB written by write_glb shines: both numbers multiply what its material picture says."""
    with open(path, 'rb') as f:
        data = f.read()
    size = struct.unpack_from('<I', data, 12)[0]
    doc, rest = json.loads(data[20:20 + size]), data[20 + size:]
    doc['materials'][0]['pbrMetallicRoughness'].update(roughnessFactor=rough, metallicFactor=metal)
    text = json.dumps(doc, ensure_ascii=False).encode()
    text += b' ' * (-len(text) % 4)
    with open(path + '.tmp', 'wb') as f:
        f.write(struct.pack('<III', 0x46546C67, 2, 20 + len(text) + len(rest)) + struct.pack('<II', len(text), 0x4E4F534A) + text + rest)
    os.replace(path + '.tmp', path)


def write_obj(path, v, faces, owner, mesh, scale, offset):
    """OBJ that keeps the quads; a quad cut by a UV seam is written as two triangles."""
    corners = defaultdict(list)
    for tri, n in zip(mesh.tri.tolist(), owner.tolist()):
        corners[n].append(tri)
    with open(path, 'w', encoding='utf8') as f:
        f.writelines('v %.6f %.6f %.6f\n' % tuple(p) for p in (v + offset) * scale)
        f.writelines('vt %.6f %.6f\n' % (a, 1 - b) for a, b in mesh.uv)
        for n, face in enumerate(faces):
            uv, whole = {}, True
            for i in (i for tri in corners[n] for i in tri):
                whole &= uv.setdefault(int(mesh.source[i]), i) == i
            rows = [[uv[i] for i in face]] if whole else corners[n]
            f.writelines('f ' + ' '.join(f'{mesh.source[i] + 1}/{i + 1}' for i in row) + '\n' for row in rows)


def edges(faces):
    """Unique polygon edges, as line indices."""
    if isinstance(faces, np.ndarray):
        e = np.concatenate([faces[:, [i, (i + 1) % faces.shape[1]]] for i in range(faces.shape[1])])
    else:
        e = np.array([(f[i], f[(i + 1) % len(f)]) for f in faces for i in range(len(f))])
    return np.unique(np.sort(e, 1), axis=0)


def write_view(path, **arrays):
    """Simple container for the viewer: uint32 header size, JSON header, then raw little-endian arrays."""
    head, blob = {}, b''
    for name, a in arrays.items():
        a = np.ascontiguousarray(a).astype('<u4' if a.dtype.kind in 'iu' else '<f4')
        head[name] = dict(offset=len(blob), length=a.size, type='u32' if a.dtype.kind == 'u' else 'f32')
        blob += a.tobytes()
    text = json.dumps(head).encode()
    text += b' ' * (-(len(text) + 4) % 4)
    with open(path, 'wb') as f:
        f.write(struct.pack('<I', len(text)) + text + blob)


# ---------------------------------------------------------------- whole step

def bad_edges(tri):
    _, count = np.unique(np.sort(np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]), 1), axis=0, return_counts=True)
    return int((count == 1).sum()), int((count > 2).sum())


def finish(v, height, folder, name, mesh, maps, low, faces, owner):
    """Write the files of a game mesh and return its statistics."""
    scale, offset = placement(v, height)
    at = lambda n: os.path.join(folder, n)
    write_glb(at('result.glb'), mesh, maps, scale, offset, name)
    write_obj(at('result.obj'), low, faces, owner, mesh, scale, offset)
    for kind, png in maps.items():
        with open(at(kind + '.png'), 'wb') as f:
            f.write(png)
    write_view(at('result.view'), pos=mesh.pos, nrm=mesh.nrm, tan=mesh.tan, uv=mesh.uv, tri=mesh.tri, linePos=low, line=edges(faces))
    tris = mesh.source[mesh.tri]
    low_surface = o3d.t.geometry.RaycastingScene()
    low_surface.add_triangles(o3d.core.Tensor(low.astype('f4')), o3d.core.Tensor(tris.astype('u4')))
    error = low_surface.compute_distance(o3d.core.Tensor(v.astype('f4'))).numpy() / np.ptp(v[:, 1])
    holes, overlaps = bad_edges(tris)
    return dict(triangles=len(tris), quads=sum(len(f) == 4 for f in faces), vertices=len(low), error=round(float(error.mean()) * 100, 3),
                holes=holes, overlaps=overlaps, size_m=[round(float(x), 3) for x in np.ptp(low, axis=0) * scale])


def build(v, t, folder, name, mode, target, height, progress=lambda text, share: None, colour=None, whole=None):
    """Turn the dense mesh into result.glb / result.obj / result.view and the texture maps. Returns statistics.

    colour(surface) returns the paint.Coat of a painted model, or an importer.Coat.
    whole: the points that set the size instead of v.
    """
    surface = Surface(v, t)
    progress('จัด mesh', .1)
    target = min(int(target), len(t))
    if mode == 'quad':
        low, faces = quads(v, t, target, surface)
    else:
        low, faces = decimate(v, t, target)
    tris, owner = triangulate(low, faces)
    progress('กาง UV', .35)
    chosen, zoom, coat = None, 1., None
    if colour:
        progress('ทาบภาพกับโมเดล', .3)
        coat = colour(surface)
        chosen, zoom = coat.focus(low, tris)
        if chosen is not None:
            chosen = np.bincount(owner, chosen)[owner] > 0  # keep the two halves of a quad together
    mesh = unwrap(low, tris, chosen, zoom)
    progress('เก็บรายละเอียดลง normal map', .5)
    maps = dict(normal=to_png(bake_normals(mesh, getattr(coat, 'relief', surface))))
    if coat and not getattr(coat, 'plain', False):
        progress('ฉายสีลงโมเดล', .65)
        maps['albedo'], maps['material'] = map(to_png, coat.bake(mesh))
    progress('บันทึกไฟล์', .9)
    return finish(v if whole is None else whole, height, folder, name, mesh, maps, low, faces, owner)
