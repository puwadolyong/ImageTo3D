"""A skeleton and skin weights for a standing figure with two arms and two legs, found from its shape.

Joints are found on a voxel copy of the dense mesh. The figure faces +Z with Y up, as everywhere in this
program, so its left is +X. Bone names are those of Unity's Humanoid.
"""
import json
import os
import struct
import traceback

import numba
import numpy as np
import open3d as o3d
from scipy import ndimage, sparse
from scipy.sparse import linalg

from app import fbx, meshing

SIDES = (('Left', 1), ('Right', -1))
FINGERS = ('Thumb', 'Index', 'Middle', 'Ring', 'Little')
PARTS = ('Proximal', 'Intermediate', 'Distal')
TALL = 220  # voxels in the height of the figure


def _bones():
    """Name -> parent, parents first."""
    out = dict(Hips=None, Spine='Hips', Chest='Spine', Neck='Chest', Head='Neck')
    for side, _ in SIDES:
        for chain, start in (('Shoulder UpperArm LowerArm Hand', 'Chest'), ('UpperLeg LowerLeg Foot Toes', 'Hips')):
            for name in chain.split():
                out[side + name], start = start, side + name
        for finger in FINGERS:
            start = side + 'Hand'
            for part in PARTS:
                out[side + finger + part], start = start, side + finger + part
    return out


BONES = _bones()
BODY = [b for b in BONES if not any(f in b for f in FINGERS)]


LEGS = 'หาขาสองข้างไม่เจอ ใส่กระดูกได้เฉพาะตัวละครยืนที่มีสองขาแยกกัน'
ARMS = 'หาแขนสองข้างไม่เจอ ใส่กระดูกได้เฉพาะตัวละครที่กางแขนแบบ T-pose หรือ A-pose'


class RigError(Exception):
    """A problem worth showing to the user as is."""


# ---------------------------------------------------------------- voxels

def _open(t):
    """Whether a mesh has more loose edges than a few flaws."""
    e = np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), 1)
    count = np.unique(e[:, 0] * (int(t.max()) + 1) + e[:, 1], return_counts=True)[1]
    return (count == 1).sum() > .001 * len(t)


def _enclosed(scene, points):
    """Inside for a mesh with holes, as imported ones often have: the points from where a wall is seen almost all around.
    Counting the walls along one line would leave streaks behind every hole, and hollows between double walls."""
    k = np.arange(26) + .5
    around, up = k * np.pi * (3 - 5 ** .5), 1 - k / 13
    ways = np.stack([np.cos(around) * np.sqrt(1 - up * up), up, np.sin(around) * np.sqrt(1 - up * up)], 1).astype('f4')
    ways = ways[np.random.default_rng(0).permutation(26)]  # most of the room outside is ruled out after a few

    def look(p):
        left, missed = np.arange(len(p)), np.zeros(len(p), 'u1')
        for way in ways:
            missed[left] += ~scene.test_occlusions(o3d.core.Tensor(np.hstack([p[left], np.broadcast_to(way, (len(left), 3))]))).numpy()
            left = left[missed[left] < 5]
        return np.isin(np.arange(len(p)), left)

    # every third point first; the others only where those around them do not agree
    some = points[1::3, 1::3, 1::3]
    if min(some.shape[:3]) < 2:
        return look(points.reshape(-1, 3)).reshape(points.shape[:-1])
    rough = look(some.reshape(-1, 3)).reshape(some.shape[:-1]).astype('u1')
    grow = lambda a: a[np.ix_(*[np.minimum(np.arange(n) // 3, k - 1) for n, k in zip(points.shape, a.shape)])]
    inside, unsure = grow(rough) > 0, grow(ndimage.maximum_filter(rough, 3) != ndimage.minimum_filter(rough, 3))
    wall = scene.compute_distance(o3d.core.Tensor(points)).numpy() < 6 * np.linalg.norm(points[1, 0, 0] - points[0, 0, 0])
    unsure |= wall & ~inside  # thin parts can lie between the points
    inside[unsure] = look(points[unsure])
    return inside


class Voxels:
    """The solid inside of a mesh. Arrays are indexed [x, y, z]."""

    def __init__(self, v, t, pitch, lo=None, hi=None):
        scene = o3d.t.geometry.RaycastingScene()
        scene.add_triangles(o3d.core.Tensor(v.astype('f4')), o3d.core.Tensor(t.astype('u4')))
        lo, hi = (v.min(0) if lo is None else lo), (v.max(0) if hi is None else hi)
        self.pitch, self.origin = pitch, lo - 2 * pitch
        shape = np.ceil((hi - lo) / pitch).astype(int) + 4
        axes = [self.origin[k] + (np.arange(shape[k]) + .5) * pitch for k in range(3)]
        points = np.stack(np.meshgrid(*axes, indexing='ij'), -1).astype('f4')
        if _open(t):
            inside = _enclosed(scene, points)
        else:
            inside = scene.compute_occupancy(o3d.core.Tensor(points), nsamples=3).numpy() > .5
        self.solid = ndimage.binary_fill_holes(inside)
        self.depth = ndimage.distance_transform_edt(self.solid) * pitch  # to the surface

    def index(self, p):
        return np.floor((np.asarray(p) - self.origin) / self.pitch).astype(int).clip(0, np.array(self.solid.shape) - 1)

    def point(self, i):
        return self.origin + (np.asarray(i) + .5) * self.pitch


def _largest(solid):
    label, count = ndimage.label(solid, np.ones((3, 3, 3)))
    if not count:
        raise RigError('รูปทรงนี้ไม่มีเนื้อใน จึงใส่กระดูกไม่ได้')
    return label == np.bincount(label.ravel())[1:].argmax() + 1


STEPS = np.array([(x, y, z) for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (-1, 0, 1) if (x, y, z) != (0, 0, 0)])


@numba.njit(cache=True)
def _walk(solid, cost, starts, begin, steps):
    """Distances through the solid from the starting voxels (Dijkstra with a binary heap), and where each came from."""
    nx, ny, nz = solid.shape
    total = nx * ny * nz
    dist, came = np.full(total, np.inf, np.float32), np.full(total, -1, np.int32)
    heap_d, heap_i, count = np.empty(total * 2 + len(starts), np.float32), np.empty(total * 2 + len(starts), np.int32), 0
    lengths = np.sqrt((steps ** 2).sum(1))
    flat_solid, flat_cost = solid.ravel(), cost.ravel()

    def push(d, i, count):
        k = count
        while k > 0:
            up = (k - 1) >> 1
            if heap_d[up] <= d:
                break
            heap_d[k], heap_i[k] = heap_d[up], heap_i[up]
            k = up
        heap_d[k], heap_i[k] = d, i
        return count + 1

    for s in range(len(starts)):
        if begin[s] < dist[starts[s]]:
            dist[starts[s]] = begin[s]
            count = push(begin[s], starts[s], count)
    while count:
        d, i = heap_d[0], heap_i[0]
        count -= 1
        last_d, last_i, k = heap_d[count], heap_i[count], 0
        while True:
            c = 2 * k + 1
            if c >= count:
                break
            if c + 1 < count and heap_d[c + 1] < heap_d[c]:
                c += 1
            if heap_d[c] >= last_d:
                break
            heap_d[k], heap_i[k] = heap_d[c], heap_i[c]
            k = c
        heap_d[k], heap_i[k] = last_d, last_i
        if d > dist[i]:
            continue
        x, y, z = i // (ny * nz), (i // nz) % ny, i % nz
        for s in range(len(steps)):
            a, b, c = x + steps[s, 0], y + steps[s, 1], z + steps[s, 2]
            if a < 0 or b < 0 or c < 0 or a >= nx or b >= ny or c >= nz:
                continue
            j = (a * ny + b) * nz + c
            if not flat_solid[j]:
                continue
            e = np.float32(d + lengths[s] * flat_cost[j])  # rounded as it is stored, or the same way would be walked again and again
            if e < dist[j] and count < len(heap_d) - 1:
                dist[j], came[j] = e, i
                count = push(e, j, count)
    return dist, came


def _far(solid, cost, starts, begin=None):
    starts = np.atleast_2d(starts)
    flat = np.ravel_multi_index(starts.T, solid.shape).astype('i8')
    dist, came = _walk(solid, cost.astype('f4'), flat, np.zeros(len(flat), 'f4') if begin is None else begin.astype('f4'), STEPS)
    return dist.reshape(solid.shape), came


def _trace(came, shape, end):
    out, i = [], int(np.ravel_multi_index(tuple(end), shape))
    while i >= 0:
        out.append(i)
        i = came[i]
    return np.stack(np.unravel_index(out, shape), 1)


# ---------------------------------------------------------------- joints

def _smooth(line, width):
    return np.stack([ndimage.gaussian_filter1d(line[:, k], width, mode='nearest') for k in range(3)], 1)


def _middle(solid):
    """The x index the figure is most symmetric about."""
    front = solid.any(2).astype('f4')
    n = len(front)
    score = {}
    for c2 in range(int(n * .7), int(n * 1.3)):  # twice the centre
        i = np.arange(n)
        j = c2 - i
        ok = (j >= 0) & (j < n)
        score[c2] = (front[i[ok]] * front[j[ok]]).sum()
    return max(score, key=score.get) / 2


def find_joints(v, t):
    """Joint positions by bone name (in the space of v), without fingers. The keys ending in End are the ends of the last bones."""
    lo, hi = v.min(0), v.max(0)
    tall = hi[1] - lo[1]
    if max(hi - lo) > 3 * tall:  # lying down or a flat thing; its voxels would also fill the memory
        raise RigError(LEGS)
    box = Voxels(v, t, tall / TALL)
    solid = _largest(box.solid)
    mid = _middle(solid)
    p = box.pitch
    floor = np.flatnonzero(solid.any((0, 2)))[0]
    top = np.flatnonzero(solid.any((0, 2)))[-1]
    size = top - floor + 1

    # where the legs part
    strip = solid[int(mid) - 1:int(mid) + 3].any((0, 2))
    rows = np.flatnonzero(strip[floor + int(.08 * size):]) + floor + int(.08 * size)
    # the first run of rows that stays filled; a belt end or a bag between the legs is short
    crotch = next((y for y in rows if strip[y:y + int(.06 * size)].all()), None)
    if crotch is None or not .12 < (crotch - floor) / size < .62:
        raise RigError(LEGS)

    # the middle line of each leg
    legs = {}
    for side, sign in SIDES:
        line, near = [], None
        for y in range(crotch - 2, floor - 1, -1):
            part, n = ndimage.label(solid[:, y], np.ones((3, 3)))
            best = None
            for k in range(1, n + 1):
                x, z = np.nonzero(part == k)
                if sign * (x.mean() - mid) <= 0 or len(x) < 12:
                    continue
                gap = abs(x.mean() - mid) if near is None else np.hypot(x.mean() - near[0], z.mean() - near[1])
                if best is None or gap < best[0]:
                    best = gap, x.mean(), z.mean(), z.max()
            if best is None:
                continue
            near = best[1:3]
            line.append((best[1], y, best[2], best[3]))
        if len(line) < .08 * size:
            raise RigError(LEGS)
        legs[side] = np.array(line)

    joints = {}
    at = lambda x, y, z: box.origin + (np.array([x, y, z]) + .5) * p
    hip_row = crotch + .045 * size
    for side, sign in SIDES:
        line = legs[side]
        smooth = np.stack([ndimage.gaussian_filter1d(line[:, k], .015 * size, mode='nearest') for k in (0, 2)], 1)
        y = line[:, 1]
        pick = lambda r: np.array([np.interp(-r, -y, smooth[:, 0]), r, np.interp(-r, -y, smooth[:, 1])])
        ankle_row = floor + .065 * size
        shin = pick(floor + .14 * size)
        ankle = pick(ankle_row)
        # the foot sticks out to the front, so the ankle goes below the shin and not in the middle of the foot
        ankle[0], ankle[2] = .5 * ankle[0] + .5 * shin[0], .75 * shin[2] + .25 * ankle[2]
        thigh = pick(crotch - .03 * size)
        hip = np.array([thigh[0], hip_row, thigh[2]])
        knee_row = ankle_row + .52 * (hip_row - ankle_row)
        knee = pick(knee_row)
        foot = line[y < floor + .05 * size]
        front = foot[:, 3].max()
        low = foot[foot[:, 3] > front - .02 * size]
        ball = np.array([low[:, 0].mean(), floor + .02 * size, ankle[2] + .62 * (front - ankle[2])])
        joints.update({side + 'UpperLeg': at(*hip), side + 'LowerLeg': at(*knee), side + 'Foot': at(*ankle), side + 'Toes': at(*ball)})
        joints[side + 'ToesEnd'] = at(low[:, 0].mean(), floor + .015 * size, front)

    # arms: the fingertips are the points furthest out, and a path through the middle of the solid leads to the chest
    x = np.arange(len(solid))
    cost = 1 / (box.depth / p + .3) ** 1.5
    arms = {}
    for side, sign in SIDES:
        reach = np.where(solid[:, crotch - int(.12 * size):].any((1, 2)), sign * (x - mid), -np.inf)
        tip_x = int(reach.argmax())
        if reach.max() < .12 * size:
            raise RigError(ARMS)
        arms[side] = tip_x
    column = solid[int(round(mid)), :, :]
    seat = np.array([int(round(mid)), int(crotch + .5 * (top - crotch)), 0])
    seat[2] = int(np.round(np.average(np.arange(solid.shape[2]), weights=column[seat[1]] + 1e-9)))
    if not solid[tuple(seat)]:
        inside = np.argwhere(solid)
        seat = inside[((inside - seat) ** 2).sum(1).argmin()]
    far, came = _far(solid, cost, seat)
    plain, _ = _far(solid, np.ones(solid.shape), seat)

    paths = {}
    for side, sign in SIDES:
        band = np.argwhere(solid[arms[side] - 2:arms[side] + 3] & np.isfinite(plain[arms[side] - 2:arms[side] + 3]))
        band[:, 0] += arms[side] - 2
        tip = band[plain[tuple(band.T)].argmax()]
        path = _trace(came, solid.shape, tip)
        paths[side] = _smooth(box.point(path), 3), path

    # armpits: of the air below an arm and beside the body, the place that is highest and furthest in
    outline = solid.any(2)
    for side, sign in SIDES:
        line, cells = paths[side]
        far, _ = _far(solid, np.ones(solid.shape), cells[0])  # from the fingertip, through the solid
        half = lambda a: a[int(np.ceil(mid)):] if sign > 0 else a[:int(np.floor(mid)) + 1][::-1]
        out, limb = half(outline), half((far < .9 * far[tuple(seat)]).any(2))
        rows = np.arange(out.shape[1])
        inside = np.logical_or.accumulate(out, 0)
        above = np.where(out, rows, 10 ** 6)
        above = np.minimum.accumulate(above[:, ::-1], 1)[:, ::-1]  # the first solid row above every cell
        under = np.take_along_axis(limb, np.minimum(above, out.shape[1] - 1), 1) & (above < 10 ** 6)
        # below the middle line of the arm; the space under a big head is above it
        away = abs(cells[:, 0] - mid)
        course = np.array([cells[abs(away - k).argmin(), 1] for k in range(len(out))])
        beside = np.argwhere(~out & inside & under & (rows > crotch) & (rows < course[:, None]))
        if not len(beside):
            raise RigError(ARMS)
        pit = beside[(beside[:, 1] - beside[:, 0]).argmax()]
        column = np.flatnonzero(~out[pit[0], above[tuple(pit)]:])  # the arm ends at the first air above it
        over = above[tuple(pit)] + (column[0] if len(column) else 0) - 1
        x = mid + sign * (pit[0] - .005 * size)
        y = .45 * pit[1] + .55 * over
        near = np.abs(cells[:, 0] - x).argmin()
        shoulder = at(x, y, 0)
        shoulder[2] = line[near][2]

        # thickness along the arm
        whole = far[tuple(cells[near])]
        if whole < .12 * size:
            raise RigError(ARMS)
        inside = np.argwhere(far < whole)
        d = far[tuple(inside.T)]
        n = int(np.ceil(whole)) + 1
        slot = np.rint(d).astype(int)
        number = np.bincount(slot, minlength=n).astype('f8')
        thick = ndimage.gaussian_filter1d(number, .01 * size)
        middle = np.stack([ndimage.gaussian_filter1d(np.bincount(slot, inside[:, k], n), 2) / np.maximum(ndimage.gaussian_filter1d(number, 2), 1e-9) for k in range(3)], 1)
        middle = box.point(middle)
        share = np.arange(n) / whole
        # the wrist is a place thinner than both the hand and the arm next to it
        thin = (thick <= np.roll(thick, 1)) & (thick <= np.roll(thick, -1)) & (share > .2) & (share < .6)
        score = np.where(thin, thick * (1 + .5 * ((share - .35) / .25) ** 2), np.inf)
        wrist = int(score.argmin()) if thin.any() else int(.3 * whole)
        rest = np.linalg.norm(middle[wrist] - shoulder) / p
        elbow = int(min(wrist + .47 * rest, n - 1))
        joints.update({side + 'UpperArm': shoulder, side + 'LowerArm': middle[elbow], side + 'Hand': middle[wrist]})
        joints[side + 'HandEnd'] = middle[int(.35 * wrist)]

    # neck: the thinnest place between the shoulders and the middle of the head
    row_of = lambda name: (joints[name][1] - box.origin[1]) / p - .5
    line_row = (row_of('LeftUpperArm') + row_of('RightUpperArm')) / 2
    area, centre = np.full(solid.shape[1], np.inf), np.zeros((solid.shape[1], 2))
    for y in range(crotch, top + 1):
        part, _ = ndimage.label(solid[:, y])
        names = np.unique(part[int(mid) - 1:int(mid) + 3])
        x, z = np.nonzero(np.isin(part, names[names > 0]))
        keep = np.abs(x - mid) < abs(joints['LeftUpperArm'][0] - joints['RightUpperArm'][0]) / p / 2
        if keep.any():
            area[y], centre[y] = keep.sum(), (x[keep].mean(), z[keep].mean())
    full = np.flatnonzero(np.isfinite(area))
    area = ndimage.gaussian_filter1d(np.interp(np.arange(len(area)), full, area[full]), .006 * size)
    depth_at = ndimage.gaussian_filter1d(np.interp(np.arange(len(area)), full, centre[full, 1]), .02 * size)
    first, last = int(line_row), int(line_row + .6 * (top - line_row))
    thin = first + int(area[first:last].argmin())
    spot = lambda y: at(mid, y, np.interp(y, np.arange(len(area)), depth_at))
    hips = hip_row + .02 * size
    neck = line_row + .5 * max(thin - line_row, .02 * size)
    joints.update(Hips=spot(hips), Spine=spot(hips + .2 * (neck - hips)), Chest=spot(hips + .5 * (neck - hips)), Neck=spot(neck), Head=spot(thin + .012 * size))
    joints['HeadEnd'] = joints['Head'] + [0, (top - thin - .012 * size) * p, 0]
    for side, sign in SIDES:
        arm = joints[side + 'UpperArm']
        start = joints['Neck'] * [1, 0, 1] + [0, arm[1] + .01 * tall, 0]
        joints[side + 'Shoulder'] = start + (arm - start) * [.3, 0, .5]
    # better no skeleton than a wrong one
    left, right = joints['LeftUpperArm'], joints['RightUpperArm']
    if abs(left[1] - right[1]) > .1 * tall or not left[0] - box.origin[0] > (mid + .02 * size) * p > right[0] - box.origin[0] + .02 * tall or joints['Neck'][1] < joints['Chest'][1]:
        raise RigError(ARMS)
    return joints


# ---------------------------------------------------------------- fingers

def _branches(solid, far, least):
    """Ends that stick out of a solid, seen from where `far` is 0: [(end voxel, distance at the end, distance where it joins)]."""
    cells = np.argwhere(np.isfinite(far) & solid)
    d = far[tuple(cells.T)]
    order = np.argsort(-d)
    number = np.full(solid.shape, -1, 'i4')
    root, peak, out = {}, {}, []

    def find(i):
        while root[i] != i:
            root[i] = root[root[i]]
            i = root[i]
        return i

    for i in order:
        c = cells[i]
        around = number[max(c[0] - 1, 0):c[0] + 2, max(c[1] - 1, 0):c[1] + 2, max(c[2] - 1, 0):c[2] + 2]
        near = {find(k) for k in set(around[around >= 0].tolist())}
        root[i] = peak[i] = i
        number[tuple(c)] = i
        if near:
            best = max(near, key=lambda k: d[peak[k]])
            for k in near:
                if k != best:
                    if d[peak[k]] - d[i] > least:
                        out.append((cells[peak[k]], d[peak[k]], d[i]))
                    root[k] = best
            root[i] = best
    top = order[0]
    # the longest one has no place where it joins a longer one; it ends where the last of the others joined it
    joined = [b for _, _, b in out]
    out.append((cells[top], d[top], max(joined) if joined else 0.))
    return out


class HandBox:
    """A finer voxel copy of one hand, cut off at the wrist, with distances from the wrist."""

    def __init__(self, v, t, joints, side):
        wrist, elbow = joints[side + 'Hand'], joints[side + 'LowerArm']
        out = (wrist - elbow) / np.linalg.norm(wrist - elbow)
        reach = np.linalg.norm(joints[side + 'HandEnd'] - wrist) * 2.2
        centre = wrist + out * reach * .5
        self.box = box = Voxels(v, t, reach / 90, np.maximum(centre - reach * .75, v.min(0)), np.minimum(centre + reach * .75, v.max(0)))
        place = box.point(np.stack(np.meshgrid(*[np.arange(n) for n in box.solid.shape], indexing='ij'), -1))
        beyond = (place - wrist) @ out
        self.solid = box.solid & (beyond > -2 * box.pitch)
        start = np.argwhere(self.solid & (abs(beyond) < 1.5 * box.pitch) & (np.linalg.norm(place - wrist, axis=-1) < reach * .3))
        self.far = None
        if len(start):
            self.far, _ = _far(self.solid, np.ones(self.solid.shape), start)
            self.solid &= np.isfinite(self.far)
            self.start = start
        self.out = out


def find_fingers(v, t, joints, side):
    """Finger joints of one hand; empty when no two fingers stand apart."""
    if np.linalg.norm(joints[side + 'HandEnd'] - joints[side + 'Hand']) < 1e-6 * np.ptp(v[:, 1]):
        return {}
    hand = HandBox(v, t, joints, side)
    if hand.far is None:
        return {}
    box, far = hand.box, hand.far
    most = far[hand.solid].max()
    ends = sorted(_branches(hand.solid, far, .1 * most), key=lambda e: e[2] - e[1])
    ends = [e for e in ends if e[1] > .5 * most][:5]
    if len(ends) < 2:
        return {}
    ends.sort(key=lambda e: e[2])
    short = min(ends, key=lambda e: e[1])
    if len(ends) == 2 and short[1] < .8 * most:  # a mitten: the thumb, and fingers that are one piece
        thumb = short
        ends = [e for e in ends if e is not short]
    else:
        thumb = ends.pop(0) if len(ends) == 5 or ends[1][2] - ends[0][2] > .12 * most else None
    # the others from the thumb's side to the far side; without a thumb from the front and top
    tips = np.array([box.point(e[0]) for e in ends])
    if len(ends) > 1:
        flat = tips - tips.mean(0)
        flat -= np.outer(flat @ hand.out, hand.out)
        across = np.linalg.svd(flat)[2][0]
        toward = box.point(thumb[0]) - tips.mean(0) if thumb else np.array([0, 1, 1.])
        order = np.argsort(-(tips @ across) * (np.sign(across @ toward) or 1))
        ends = [ends[i] for i in order]
    names = {1: ['Middle'], 2: ['Index', 'Little'], 3: ['Index', 'Middle', 'Ring']}.get(len(ends), list(FINGERS[1:]))
    if thumb:
        ends, names = [thumb] + ends, ['Thumb'] + names
    _, came = _far(hand.solid, 1 / (ndimage.distance_transform_edt(hand.solid) + .3) ** 1.5, hand.start)
    out = {}
    for name, (tip, end, join) in zip(names, ends):
        path = _trace(came, hand.solid.shape, tip)[::-1]
        line, d = _smooth(box.point(path), 2), np.maximum.accumulate(far[tuple(path.T)])
        base = max(join - .3 * (end - join), .25 * most)  # the knuckle lies deeper than the skin between the fingers
        for part, share in zip((*PARTS, 'DistalEnd'), (0, .45, .72, 1)):
            where = base + share * (end - base)
            out[side + name + part] = np.array([np.interp(where, d, line[:, k]) for k in range(3)])
    return out


def skeleton(v, t):
    """All joints of the figure: bone name -> position, and the ends of the last bones."""
    try:
        joints = find_joints(v, t)
    except (IndexError, ValueError) as e:  # a shape unlike any figure
        traceback.print_exc()
        raise RigError(LEGS) from e
    for side, _ in SIDES:
        joints.update(find_fingers(v, t, joints, side))
    return joints


# ---------------------------------------------------------------- weights

def segments(joints):
    """The line pieces each bone holds: name -> [(start, end)]."""
    out = {b: [] for b in BONES if b in joints}
    for bone in out:
        for child, parent in BONES.items():
            if parent == bone and child in joints:
                end = joints[child]
                if bone in ('Hips', 'Chest') and child.endswith(('UpperLeg', 'Shoulder')):
                    end = joints[bone] + (end - joints[bone]) * .5  # the leg and the arm start before their joint
                out[bone].append((joints[bone], end))
        if bone + 'End' in joints:
            out[bone].append((joints[bone], joints[bone + 'End']))
        elif not out[bone]:
            out[bone].append((joints[bone], joints[bone]))
    return out


def _nearest(box, solid, pieces, points):
    """Distance through the solid from every bone to every point: [bones, points]."""
    out = np.full((len(pieces), len(points)), np.inf)
    # a point on the surface may lie in an empty voxel, and a loose leaf away from the body: take the nearest solid one
    away, at = ndimage.distance_transform_edt(~solid, return_indices=True)
    cell = box.index(points)
    cell = at[:, cell[:, 0], cell[:, 1], cell[:, 2]]
    for i, lines in enumerate(pieces):
        starts = []
        for a, b in lines:
            n = int(np.linalg.norm(b - a) / box.pitch * 2) + 2
            q = np.floor((a + (b - a) * np.linspace(0, 1, n)[:, None] - box.origin) / box.pitch).astype(int)
            q = q[((q >= 0) & (q < solid.shape)).all(1)]
            starts.append(q[solid[tuple(q.T)]])
        starts = np.unique(np.concatenate(starts), axis=0)
        if not len(starts):  # the whole bone lies outside; use the closest solid voxel
            q = box.index([lines[0][0]])[0]
            starts = at[:, q[0], q[1], q[2]][None]
        out[i] = _far(solid, np.ones(solid.shape), starts)[0][tuple(cell)] * box.pitch
    return out


HOLD = 6.  # how firmly the surface follows its own bone; 1 is the value of the paper, more keeps the bends shorter


def weights(v, t, joints, progress=lambda share: None):
    """Skin weights of the dense mesh: bone names and an array [vertices, bones].

    Every point belongs to the bone it is closest to on a way through the solid; heat flowing over the surface
    then blends the borders (Baran and Popovic 2007).
    """
    pieces = segments(joints)
    names = list(pieces)
    main = [n for n in names if n in BODY]
    tall = np.ptp(v[:, 1])
    box = Voxels(v, t, tall / 300)
    near = np.full((len(names), len(v)), np.inf)
    near[[names.index(n) for n in main]] = _nearest(box, _largest(box.solid), [pieces[n] for n in main], v)
    progress(.4)
    for side, _ in SIDES:
        fingers = [n for n in names if n.startswith(side) and n not in BODY]
        if not fingers:
            continue
        hand = HandBox(v, t, joints, side)
        mine = np.flatnonzero(near.argmin(0) == names.index(side + 'Hand'))
        cell = hand.box.index(v[mine])
        close = ndimage.binary_dilation(hand.solid, iterations=2)[tuple(cell.T)]
        mine = mine[close]
        group = [side + 'Hand'] + fingers
        near[np.ix_([names.index(n) for n in group], mine)] = _nearest(hand.box, hand.solid, [pieces[n] for n in group], v[mine])
    progress(.6)
    first, distance = near.argmin(0), near.min(0)
    p = v[t]
    stiff, mass = sparse.coo_matrix((len(v), len(v))), np.zeros(len(v))
    area = np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1) / 2
    for k in range(3):
        i, j = t[:, (k + 1) % 3], t[:, (k + 2) % 3]
        a, b = p[:, (k + 1) % 3] - p[:, k], p[:, (k + 2) % 3] - p[:, k]
        c = np.clip((a * b).sum(1) / np.maximum(4 * area, 1e-14), 0, 20)  # half the cotangent; never negative, so weights stay between 0 and 1
        stiff = stiff + sparse.coo_matrix((np.r_[c, c, -c, -c], (np.r_[i, j, i, j], np.r_[i, j, j, i])), (len(v), len(v)))
        np.add.at(mass, t[:, k], area / 3)
    pull = HOLD * mass / np.maximum(distance, .004 * tall) ** 2
    solve = linalg.splu((stiff + sparse.diags(pull)).tocsc(), permc_spec='MMD_AT_PLUS_A', options=dict(SymmetricMode=True), diag_pivot_thresh=0.)
    progress(.8)
    used = np.zeros((len(v), len(names)))
    used[np.arange(len(v)), first] = pull
    out = np.clip(solve.solve(used), 0, None)
    return names, out / out.sum(1, keepdims=True)


def skin(v, t, joints, points, progress=lambda share: None):
    """At most four bones for each of the points: bone names, indices [n, 4] and weights [n, 4] that add up to 1."""
    names, full = weights(v, t, joints, progress)
    _, tri, uv = meshing.Surface(v, t).closest(points)
    w = np.stack([1 - uv.sum(1), uv[:, 0], uv[:, 1]], 1)
    here = np.einsum('ij,ijk->ik', w, full[t[tri]])
    index = np.argsort(-here, axis=1)[:, :4]
    value = np.take_along_axis(here, index, 1)
    value[value < .01] = 0
    return names, index.astype('i4'), value / value.sum(1, keepdims=True)


# ---------------------------------------------------------------- files

FILES = ('rig.json', 'rig.view', 'rigged.glb')


def check(sent, joints):
    """The joints with the places the user moved them to."""
    out = dict(joints)
    size = max(np.ptp(np.array(list(joints.values())), axis=0).max(), 1e-9)
    if not isinstance(sent, dict) or not set(sent) <= set(joints):
        raise RigError('ตำแหน่งข้อต่อไม่ถูกต้อง')
    for name, place in sent.items():
        try:
            place = np.array([float(x) for x in place])
        except (TypeError, ValueError):
            raise RigError('ตำแหน่งข้อต่อไม่ถูกต้อง')
        if place.shape != (3,) or not np.isfinite(place).all() or abs(place - joints[name]).max() > 2 * size:
            raise RigError('ตำแหน่งข้อต่อไม่ถูกต้อง')
        out[name] = place
    return out


def load(folder):
    """Joints saved by build, or None."""
    path = os.path.join(folder, 'rig.json')
    if not os.path.exists(path):
        return None
    with open(path, encoding='utf8') as f:
        return {k: np.array(p) for k, p in json.load(f)['joints'].items()}


def _write_glb(source, path, names, places, index, weight):
    """A copy of result.glb with a skeleton. places: joint positions in metres."""
    with open(source, 'rb') as f:
        data = f.read()
    size = struct.unpack_from('<I', data, 12)[0]
    doc, blob = json.loads(data[20:20 + size]), data[28 + size:]
    back = np.tile(np.eye(4, dtype='f4'), (len(names), 1, 1))
    back[:, 3, :3] = -places  # stored by columns
    attributes = doc['meshes'][0]['primitives'][0]['attributes']
    for key, a, kind, comp, target in (('JOINTS_0', index.astype('<u2'), 'VEC4', 5123, 34962), ('WEIGHTS_0', weight.astype('<f4'), 'VEC4', 5126, 34962), (None, back, 'MAT4', 5126, None)):
        doc['bufferViews'].append(dict(buffer=0, byteOffset=len(blob), byteLength=a.nbytes, **(dict(target=target) if target else {})))
        doc['accessors'].append(dict(bufferView=len(doc['bufferViews']) - 1, componentType=comp, count=len(a), type=kind))
        if key:
            attributes[key] = len(doc['accessors']) - 1
        blob += a.tobytes()
    first = len(doc['nodes'])
    for i, name in enumerate(names):
        parent = BONES[name]
        node = dict(name=name, translation=[float(x) for x in places[i] - (places[names.index(parent)] if parent else 0)])
        children = [first + k for k, n in enumerate(names) if BONES[n] == name]
        doc['nodes'].append(dict(node, children=children) if children else node)
    doc['nodes'][0]['skin'] = 0
    doc['scenes'][0]['nodes'].append(first)
    doc['skins'] = [dict(joints=list(range(first, first + len(names))), skeleton=first, inverseBindMatrices=len(doc['accessors']) - 1)]
    doc['buffers'][0]['byteLength'] = len(blob)
    text = json.dumps(doc, ensure_ascii=False).encode()
    text += b' ' * (-len(text) % 4)
    with open(path, 'wb') as f:
        f.write(struct.pack('<III', 0x46546C67, 2, 28 + len(text) + len(blob)))
        f.write(struct.pack('<II', len(text), 0x4E4F534A) + text + struct.pack('<II', len(blob), 0x004E4942) + blob)


def build(v, t, folder, target, height, joints=None, progress=lambda text, share: None):
    """Give the game mesh in the folder a skeleton: writes the files in FILES to the target folder. Returns statistics.

    joints: places in the space of v; found from the shape when missing.
    """
    if joints is None:
        progress('หาตำแหน่งข้อต่อ', .05)
        joints = skeleton(v, t)
    scale, offset = meshing.placement(v, height)
    source = os.path.join(folder, 'result.glb')
    points = fbx.read_glb(source)['pos'].astype('f8') / scale - offset
    names, index, weight = skin(v, t, joints, points, lambda share: progress('คำนวณน้ำหนักผิว', .3 + .65 * share))
    progress('บันทึกไฟล์', .97)
    at = lambda n: os.path.join(target, n)
    _write_glb(source, at('rigged.glb'), names, (np.array([joints[n] for n in names]) + offset) * scale, index, weight)
    meshing.write_view(at('rig.view'), index=index.astype('u4'), weight=weight)
    with open(at('rig.json'), 'w', encoding='utf8') as f:
        json.dump(dict(bones=names, parents=[names.index(BONES[n]) if BONES[n] else -1 for n in names],
                       joints={k: [round(float(x), 6) for x in p] for k, p in joints.items()}), f)
    fingers = [sum(f'{side}{f}Proximal' in joints for f in FINGERS) for side, _ in SIDES]
    return dict(bones=len(names), fingers=fingers)
