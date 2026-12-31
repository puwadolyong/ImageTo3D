"""Projection of colours onto game meshes: those of TRELLIS.2, the user's picture, and the close-up of the face.

The colours are kept with the asset, so a new retopology only needs `bake` and not another run of the model.
Models made before 31 Dec 2026 have six painted pictures instead (`Coat`); they can still be remeshed.
"""
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import open3d as o3d
from PIL import Image
from scipy import ndimage
from scipy.spatial import cKDTree

from app import meshing

VIEWS = ((0, 0, 1.), (90, 0, .1), (180, 0, .5), (270, 0, .1), (0, 90, .05), (180, -90, .05))  # azimuth, elevation, weight
SPAN = 1.2 / 1.15  # width of a picture, in diameters of the model
LAYER = .05  # hair this close to the face, in diameters, counts as lying on it
STEEP = .7  # shadows of the picture are ignored where the surface faces the camera less than this (cosine)


class PaintError(Exception):
    """A problem worth showing to the user as is."""


# ---------------------------------------------------------------- cameras

def _camera(azimuth, elevation):
    """Unit vectors (right, up, towards the camera) of an orthographic view; Y up, front +Z."""
    a, e = np.radians(azimuth), np.radians(elevation)
    back = np.array([np.sin(a) * np.cos(e), np.sin(e), np.cos(a) * np.cos(e)])
    right = np.array([np.cos(a), 0, -np.sin(a)])
    return right, np.cross(back, right), back


def _eye(surface, view):
    """Where the camera stands. A fourth number in a view is the perspective: diameters of the model per distance."""
    centre, diameter = _frame(surface)
    return centre + _camera(*view[:2])[2] * diameter / view[3] if len(view) > 3 and view[3] > 0 else None


def _spot(surface, view, p):
    """Row and column of points in space on a picture, in shares of the view."""
    centre, diameter = _frame(surface)
    right, up, back = _camera(*view[:2])
    q = (p - centre) / (diameter * SPAN)
    if len(view) > 3:
        q = q / (1 - (p - centre) @ back / diameter * view[3])[:, None]
    return np.stack([.5 - q @ up, q @ right + .5])


def _towards(surface, view, p):
    """Unit vectors from points in space towards the camera, and how far away it is."""
    eye = _eye(surface, view)
    if eye is None:
        return np.broadcast_to(_camera(*view[:2])[2], p.shape), np.full(len(p), np.inf)
    d = eye - p
    far = np.linalg.norm(d, axis=1)
    return d / far[:, None], far


def _frame(surface):
    """Centre and diameter that the model was trained to expect."""
    if not hasattr(surface, 'frame'):
        v = surface.v
        centre = (v.min(0) + v.max(0)) / 2
        surface.frame = centre, 2 * np.linalg.norm(v - centre, axis=1).max()
    return surface.frame


def _render(surface, view, size, window=(0., 0., 1.)):
    """Position, normal, depth and hit mask of the dense mesh from one view.
    window: left, top and width of the square to show, in shares of the whole view."""
    centre, diameter = _frame(surface)
    right, up, back = _camera(*view[:2])
    x, y = np.meshgrid(window[0] + (np.arange(size) + .5) / size * window[2] - .5, .5 - window[1] - (np.arange(size) + .5) / size * window[2])
    start = centre + diameter * (SPAN * (x.reshape(-1, 1) * right + y.reshape(-1, 1) * up) + back)
    eye = _eye(surface, view)
    if eye is None:
        way = np.broadcast_to(-back, start.shape)
    else:
        way = start - back * diameter - eye
        way = way / np.linalg.norm(way, axis=1, keepdims=True)
        start = np.broadcast_to(eye, way.shape)
    dist, tri, uv = surface.ray(start, way)
    hit = np.isfinite(dist)
    pos, nrm = np.zeros((size * size, 3)), np.zeros((size * size, 3))
    pos[hit] = start[hit] + way[hit] * dist[hit, None]
    nrm[hit] = surface.normal(tri[hit], uv[hit])
    shape = (size, size, 3)
    return pos.reshape(shape), nrm.reshape(shape), np.where(hit, dist, np.inf).reshape(size, size), hit.reshape(size, size)


def _hits(surface, view, size, window):
    """Like _render, but only the triangles and the places on them."""
    centre, diameter = _frame(surface)
    right, up, back = _camera(*view[:2])
    x, y = np.meshgrid(window[0] + (np.arange(size) + .5) / size * window[2] - .5, .5 - window[1] - (np.arange(size) + .5) / size * window[2])
    plane = centre + diameter * SPAN * (x.reshape(-1, 1) * right + y.reshape(-1, 1) * up)
    way, far = _towards(surface, view, plane)
    start = plane + way * np.minimum(far, diameter * 2)[:, None]
    dist, tri, uv = surface.ray(start, -way)
    hit = np.isfinite(dist)
    return tri[hit], uv[hit], hit


# ---------------------------------------------------------------- the user's picture

def _fill(picture, inside):
    idx = ndimage.distance_transform_edt(~inside, return_distances=False, return_indices=True)
    return picture[idx[0], idx[1]]


def _blur(x, s):
    return cv2.GaussianBlur(x, (0, 0), s)


def _look(source, x, y):
    return cv2.remap(source, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def _covers(solid, x, y):
    return cv2.remap(solid, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT) > 127


def _align(target, seen, picture, alpha, start, outlines=((.8, 24), (.5, 16), (.2, 10), (0., 7)), frame=False):
    """Where each target pixel lies in the picture (x and y maps). start: 2x3 matrix from target to picture.
    The outline is matched first, then details. frame: the picture need not show everything the target shows."""
    gx, gy = np.meshgrid(np.arange(target.shape[1], dtype='f4'), np.arange(target.shape[0], dtype='f4'))
    finder = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    even = cv2.createCLAHE(2., (4, 4))

    def grey(image, mask, outline):
        """Brightness inside the outline on a flat background, so that nothing outside attracts the match."""
        inner = even.apply(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)).astype('f4') * .75 + 64
        return (_blur(np.where(mask, outline * 255 + (1 - outline) * inner, 0).astype('f4'), 1 + 3 * outline) + .5).astype('u1')

    fx, fy = gx.copy(), gy.copy()
    place = lambda: tuple((m[0] * fx + m[1] * fy + m[2]).astype('f4') for m in start)
    solid, whole = alpha.astype('u1') * 255, np.full(alpha.shape, 255, 'u1')
    for outline, soft in outlines:
        mx, my = place()
        known = _covers(whole, mx, my) if frame else True
        a, b = grey(target, seen & known, outline), grey(_look(picture, mx, my), _covers(solid, mx, my), outline)
        flow, back = finder.calc(a, b, None), finder.calc(b, a, None)
        away = np.linalg.norm(flow + cv2.remap(back, gx + flow[..., 0], gy + flow[..., 1], cv2.INTER_LINEAR), axis=2)
        sure = (np.exp(-(away / 3) ** 2) * (seen & known) + 1e-4).astype('f4')
        total = _blur(sure, soft)
        step = [_blur(flow[..., c] * sure, soft) / total for c in range(2)]
        fx, fy = (cv2.remap(m, gx + step[0], gy + step[1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) for m in (fx, fy))
    return place()


RAISED = .02  # parts narrower than twice this can hang in front of another part, in shares of the front view


def _tidy(surface, picture, trust, window):
    """The shape never matches the picture exactly: a lock of hair may hang where the picture shows the forehead,
    which would then be painted onto the hair. Find narrow raised parts over the face that got the colour of its skin,
    and give them the colour of the same part next to it. picture and trust: the close-up on a square window of the front view.
    Returns the new picture and, where it changed, the depth of those parts (elsewhere -9): the new colours are
    not for anything behind them. Last, how near (0 to 1) each pixel is to a change."""
    size, full = 1024, len(picture)
    pixel = window[2] / size  # share of the view
    _, _, depth, hit = _render(surface, VIEWS[0], size, window)
    depth = np.where(hit, depth / (_frame(surface)[1] * SPAN), 9).astype('f4')  # in shares of the view too
    low, high = ndimage.minimum_filter(depth, 3), ndimage.maximum_filter(depth, 3)
    step = (high - low > max(4 * pixel, .003)) & (high < 8)
    front, behind = step & (depth < (low + high) / 2), step & (depth >= (low + high) / 2)
    none = picture, np.full((size, size), -9, 'f4'), np.zeros((size, size), 'f4')
    if not front.any():
        return none
    to_front, to_behind = (ndimage.distance_transform_edt(~m) * pixel for m in (front, behind))
    disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * round(RAISED / pixel / 4) + 1,) * 2)  # at a quarter of the size
    ground = cv2.morphologyEx(cv2.resize(np.where(hit, depth, 0), (size // 4,) * 2, interpolation=cv2.INTER_NEAREST), cv2.MORPH_CLOSE, disc)
    height = cv2.resize(ground, (size, size), interpolation=cv2.INTER_LINEAR) - depth
    raised = hit & (height > .004) & (to_front < RAISED) & (to_front <= to_behind)
    small = cv2.resize(picture, (size, size), interpolation=cv2.INTER_AREA)
    soft = _blur(small.astype('f4'), max(.6, .0006 / pixel))
    # the skin, brighter or darker
    y, x = np.mgrid[:size, :size]
    middle = hit & (np.hypot(x / size - .5, y / size - .62) < .13)
    if not middle.any():
        return none
    skin = np.median(soft[middle], axis=0)
    shade = (soft @ skin / max(skin @ skin, 1)).clip(.55, 1.2)
    alike = np.linalg.norm(soft - shade[..., None] * skin, axis=2) < 32
    if alike[middle].mean() < .5:
        return none
    label, _ = ndimage.label(ndimage.binary_opening(alike & hit, iterations=2))  # only what goes on to the middle of the face
    face = np.isin(label, np.unique(label[middle & (label > 0)]))
    alike &= ndimage.binary_dilation(face, iterations=4)
    known = cv2.resize(trust.astype('f4'), (size, size), interpolation=cv2.INTER_AREA) > .3
    beside = known & (ndimage.distance_transform_edt(~(behind & alike)) * pixel < RAISED)  # hangs over skin
    label, count = ndimage.label(raised)
    share = ndimage.mean(alike, label, np.arange(count + 1))  # a nose is skin itself
    bad = ndimage.binary_opening(raised & beside & alike & (share[label] < .5), iterations=1)
    bad = ndimage.binary_dilation(bad, iterations=max(1, round(.001 / pixel))) & raised & beside
    label, count = ndimage.label(bad)
    bad &= (ndimage.sum_labels(bad, label, np.arange(count + 1)) > (.004 / pixel) ** 2)[label]
    good = raised & ~bad & ~alike
    far = ndimage.distance_transform_edt(~bad) * pixel if bad.any() else np.full(bad.shape, 9.)
    if (good & (far < RAISED / 2)).any():  # hair, but not the goggles next to it
        usual = np.median(soft[good & (far < RAISED / 2)], axis=0)
        good &= np.linalg.norm(soft - usual, axis=2) < 35
    if not bad.any() or not good.any():
        return none
    # mirror what lies beyond the nearest good pixel, which keeps the texture of the hair
    off, (ny, nx) = ndimage.distance_transform_edt(~good, return_indices=True)
    my, mx = (2 * ny - y).clip(0, size - 1), (2 * nx - x).clip(0, size - 1)
    usable = good[my, mx]
    my, mx = np.where(usable, my, ny), np.where(usable, mx, nx)
    bad &= off * pixel < 2 * RAISED
    patch = np.where(bad[..., None], small[my, mx], small)
    patch = np.where(bad[..., None], _blur(patch.astype('f4'), 1), patch)
    grow = lambda m: cv2.resize(m.astype('f4'), (full, full), interpolation=cv2.INTER_LINEAR)
    k = grow(bad)[..., None]
    return (picture * (1 - k) + grow(patch) * k + .5).astype('u1'), ndimage.maximum_filter(np.where(bad, depth, -9), max(3, 2 * round(.0008 / pixel) + 1)), np.clip(2 - far / RAISED, 0, 1).astype('f4')


def _sample(surface, p, n, views, use=(0, 1, 2, 3)):
    """Colour of points in space according to some of the six views, and how well they are seen."""
    _, diameter = _frame(surface)
    total, weight = np.zeros((len(p), 3), 'f4'), np.zeros(len(p), 'f4')
    for i in use:
        view, picture = VIEWS[i], views[i]
        back = _camera(*view[:2])[2]
        ok = np.flatnonzero(n @ back > np.cos(np.radians(75)))
        far, _, _ = surface.ray(p[ok] + n[ok] * diameter * 1e-3, np.broadcast_to(back, (len(ok), 3)))
        ok = ok[~np.isfinite(far)]
        spot = (_spot(surface, view, p[ok]) * len(picture)).astype(int).clip(0, len(picture) - 1)
        k = (view[2] * (n[ok] @ back) ** 4).astype('f4')
        total[ok] += k[:, None] * picture[spot[0], spot[1]]
        weight[ok] += k
    return total / np.maximum(weight, 1e-9)[:, None], weight


TILTED = .3  # how much better another direction must fit before the picture counts as taken from there


def find_camera(surface, albedo, cut, anywhere=False, colours=None):
    """The direction the user's picture was taken from, as (azimuth, elevation, 0, perspective), when it is clearly not
    straight from the front, and the square of that view that holds the model. None for a picture from the front.
    anywhere: the front is not known yet, so look from all around and return the most similar direction in any case.
    colours: of the points of the surface, when they are known already."""
    cut = np.asarray(cut.convert('RGBA'))
    alpha = cut[..., 3] > 200
    if not alpha.any():
        return None
    small = 160
    if colours is None:
        colours, _ = _sample(surface, surface.v, surface.n, albedo, range(6))

    def square(image, mask):
        """The subject, filling a small square."""
        rows, columns = np.flatnonzero(mask.any(1)), np.flatnonzero(mask.any(0))
        side = max(np.ptp(rows), np.ptp(columns)) * 1.05 + 1
        m = np.array([[side / small, 0, (columns[0] + columns[-1] + 1 - side) / 2], [0, side / small, (rows[0] + rows[-1] + 1 - side) / 2]])
        turn = lambda x: cv2.warpAffine(x, m, (small, small), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
        image = turn(_blur(image.astype('f4'), max(.01, side / small / 2)))
        return _blur(image, 1.2) - _blur(image, 8), turn(mask.astype('f4')) > .5

    goal, solid = square(_fill(cut[..., :3], alpha), alpha)
    room = 1.5  # perspective makes near parts larger than the usual view

    def test(azimuth, elevation, perspective):
        view = azimuth, elevation, 0., perspective
        tri, uv, hit = _hits(surface, view, small, (.5 - room / 2, .5 - room / 2, room))
        corner = surface.t[tri]
        image = np.zeros((small * small, 3), 'f4')
        image[hit] = colours[corner[:, 0]] * (1 - uv.sum(1))[:, None] + colours[corner[:, 1]] * uv[:, :1] + colours[corner[:, 2]] * uv[:, 1:]
        hit = hit.reshape(small, small)
        image, mask = square(_fill(image.reshape(small, small, 3), hit), hit)
        both = mask & solid
        if both.sum() < 100:
            return 0.
        a, b = image[both] - image[both].mean(0), goal[both] - goal[both].mean(0)
        return both.sum() / (mask | solid).sum() + float(((a * b).sum(0) / np.sqrt((a * a).sum(0) * (b * b).sum(0) + 1e-9)).mean())

    straight = test(0, 0, 0)
    best = max((test(a, e, p), a, e, p) for a in (range(-180, 180, 10) if anywhere else range(-60, 61, 10)) for e in ((0, 16) if anywhere else (-8, 0, 8, 16, 24, 34)) for p in (0, .4))
    for step in (5, 2.5, 1.2, .6):
        for _ in range(4):
            tries = [(best[1] + a * step, best[2] + e * step, float(np.clip(best[3] + p * step * .04, 0, .9)))
                     for a, e, p in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))]
            new = max((test(*x), *x) for x in tries)
            if new[0] <= best[0]:
                break
            best = new
    if not anywhere and (best[0] < straight + TILTED or np.hypot(best[1], best[2]) < 8):
        return None
    view = best[1], best[2], 0., best[3]
    hit = _render(surface, view, 512, (.5 - room / 2, .5 - room / 2, room))[3]
    rows, columns = np.flatnonzero(hit.any(1)), np.flatnonzero(hit.any(0))
    side = (max(np.ptp(rows), np.ptp(columns)) + 1) * 1.08
    corner = [((x[0] + x[-1] + 1 - side) / 2) / 512 * room + .5 - room / 2 for x in (columns, rows)]
    return view, (*corner, side / 512 * room)


def _backdrop(cut, alpha):
    """Background that shows through between posts is not part of the subject. None when the background is unknown."""
    away = ndimage.distance_transform_edt(cut[..., 3] < 8) > len(cut) / 80
    if not away.any():
        return None
    usual = np.median(cut[away][:, :3], axis=0)
    hole = np.abs(_blur(cut[..., :3].astype('f4'), 1) - usual).max(2) < 10
    return ndimage.binary_dilation(ndimage.binary_opening(hole & alpha, iterations=3), iterations=5) & alpha


def use_picture(surface, albedo, cut, size=2048, camera=None, tools=None):
    """Put the user's own picture on the front, where it is far sharper than the painted one,
    and match the colours of the other views to it. Returns the six colour pictures, or the
    painted ones when the model does not line up with the picture.
    camera: what find_camera returned. The picture then becomes a view of its own: (view, window, picture, trust).
    tools: a dict that receives `match`, which turns painted colours into those of the picture, and `front`, the picture
    itself as such a view."""
    work = 1024
    view, window = camera or (VIEWS[0], (0., 0., 1.))
    place, normal, _, seen = _render(surface, view, work, window)
    cut = np.asarray(cut.convert('RGBA'))
    alpha = cut[..., 3] > 200
    if not alpha.any() or not seen.any():
        return list(albedo) if not camera else (list(albedo), None)
    box = lambda m: [f(np.flatnonzero(m.any(a))) for a in (0, 1) for f in (np.min, np.max)]
    (x0, x1, y0, y1), (u0, u1, w0, w1) = box(seen), box(alpha)
    sx, sy = (u1 - u0 + 1) / (x1 - x0 + 1), (w1 - w0 + 1) / (y1 - y0 + 1)
    if not .85 < sx / sy < 1.18:
        return list(albedo) if not camera else (list(albedo), None)
    hole = _backdrop(cut, alpha) if camera else None
    clean = _fill(cut[..., :3], ndimage.binary_erosion(alpha, iterations=2))  # no background colour along the outline
    if camera:
        front = np.zeros((work, work, 3), 'f4')
        front[seen], known = _sample(surface, place[seen], normal[seen], albedo, range(6))
        sure = np.zeros_like(seen)
        sure[seen] = known > .004
        front = (_fill(front, sure) + .5).astype('u1')
    else:
        front = cv2.resize(albedo[0], (work, work), interpolation=cv2.INTER_CUBIC)
    painted = _fill(front, ndimage.binary_erosion(seen, iterations=3))
    # shift the picture onto the painted view, which follows the 3D shape exactly
    mx, my = _align(painted, seen, clean, alpha, np.array([[sx, 0, u0 - (x0 - .5) * sx - .5], [0, sy, w0 - (y0 - .5) * sy - .5]]))
    solid = alpha.astype('u1') * 255
    real = _look(clean, mx, my)
    inside = _covers(solid, mx, my)
    if (inside & seen).sum() < .9 * (inside | seen).sum():
        return list(albedo) if not camera else (list(albedo), None)
    # colours: painted -> picture, fitted without the pixels that disagree most
    core = ndimage.binary_erosion(seen & inside, iterations=6)
    if hole is not None:
        hole = _look(hole.astype('f4'), mx, my)
        core &= hole < .1
    p, q = _blur(painted.astype('f4'), 3)[core][::7] / 255, _blur(real.astype('f4'), 3)[core][::7] / 255
    terms = lambda x: np.concatenate([x, x ** 2, np.ones_like(x[..., :1])], -1)
    keep = np.ones(len(p), bool)
    for _ in range(4):
        x = terms(p[keep])
        fit = np.linalg.solve(x.T @ x + 1e-3 * len(x) * np.eye(7), x.T @ q[keep] + 1e-3 * len(x) * np.eye(7)[:, :3])
        gap = np.abs(terms(p) @ fit - q).max(1)
        keep = gap <= np.percentile(gap, 80)
    # one formula cannot turn brown hair black and leave a brown belt alone, so correct each group of colours too
    p, q = p[keep], q[keep]
    cv2.setRNGSeed(0)
    _, group, middle = cv2.kmeans(p.astype('f4'), min(48, len(p)), None, (3, 20, 1e-3), 1, cv2.KMEANS_PP_CENTERS)
    group = group.ravel()
    size_of = np.bincount(group, minlength=len(middle)).astype('f8')
    rest = np.stack([np.bincount(group, (q - terms(p) @ fit)[:, c], len(middle)) for c in range(3)], 1) / np.maximum(size_of, 1)[:, None]
    level = np.linspace(0, 1, 33)  # as a colour table, because the pictures have millions of pixels
    cube = np.stack(np.meshgrid(level, level, level, indexing='ij'), -1).reshape(-1, 3)
    near = np.exp(-((cube[:, None] - middle[None]) ** 2).sum(2) / (2 * .05 ** 2)) * np.sqrt(size_of)
    table = (terms(cube) @ fit + near @ rest / (near.sum(1, keepdims=True) + .5)).clip(0, 1).reshape(33, 33, 33, 3)

    def match(x):
        at = x.reshape(-1, 3).T / 255 * 32
        return (np.stack([ndimage.map_coordinates(table[..., c], at, order=1, mode='nearest') for c in range(3)], 1) * 255 + .5).astype('u1').reshape(x.shape)

    views = [match(x) for x in albedo]
    plain = match(painted)
    # Shadows in the picture on parts that turn away from the camera, such as the inside of a hand, are a
    # thin line there but would be stretched into a broad stain. The painted view has no shadows: use it.
    dim = lambda x: _blur(cv2.cvtColor(x, cv2.COLOR_RGB2GRAY).astype('f4'), 1.5)
    turned = ndimage.minimum_filter(np.where(seen, normal @ _camera(*view[:2])[2], 0), 5)
    stain = np.clip((STEEP - turned) / .2, 0, 1) * np.clip((dim(plain) - dim(real) - 8) / 20, 0, 1)
    stain = np.clip(_blur(ndimage.maximum_filter(stain, 5).astype('f4'), 1.5), 0, 1)
    differ = np.abs(_blur(plain.astype('f4'), 4) - _blur(real.astype('f4'), 4)).max(2)
    trust = _blur((ndimage.binary_erosion(inside, iterations=2) * np.clip((110 - differ) / 50, 0, 1)).astype('f4'), 2)
    if trust[core].mean() < .6:
        return list(albedo) if not camera else (list(albedo), None)
    grow = lambda x: cv2.resize(x, (size, size), interpolation=cv2.INTER_LINEAR)
    real = cv2.remap(clean, grow(mx), grow(my), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    if tools is not None:
        tools.update(match=match, front=None if camera else (VIEWS[0], (0., 0., 1.), real, trust * (1 - stain)))
    if camera:
        if hole is not None:
            trust = trust * (1 - hole)
        return views, (view, window, real, trust * (1 - stain))
    k = grow(trust * (1 - stain))[..., None]
    views[0] = (real * k + grow(plain) * (1 - k) + .5).astype('u1')
    return views


FIT = 1.3  # overlap plus likeness that a picture of a side must reach
SIDES = {'front': (0, 0), 'right': (90, 0), 'back': (180, 0), 'left': (270, 0), 'top': (0, 90)}  # azimuth, elevation


def _lay(target, sure, seen, picture, alpha, work):
    """Where each target pixel lies in a drawing whose proportions differ a little from the model: a scale and a shift,
    then rows and columns move closer or apart. Straight lines stay straight, unlike with _align. Returns maps and score."""
    part = 4
    w = work // part
    small = lambda x: cv2.resize(x.astype('f4'), (w, w), interpolation=cv2.INTER_AREA)
    wide = lambda x: cv2.resize(_blur(cv2.resize(x, (w // 4, w // 4), interpolation=cv2.INTER_AREA), 6), (w, w), interpolation=cv2.INTER_LINEAR)
    band = lambda x: _blur(x, 2) - wide(x)
    goal, solid, known = band(small(target)), small(seen) > .5, small(sure) > .5
    box = lambda m: [np.flatnonzero(m.any(a))[[0, -1]] + (0, 1) for a in (0, 1)]
    (tx, ty), (px, py) = box(solid), box(alpha)
    soft, mask = _blur(picture.astype('f4'), np.ptp(px) / np.ptp(tx) / 2), alpha.astype('f4')
    knots = 7
    at = np.linspace(0, 1, knots)

    def maps(p, n):
        """p: for x and for y the size, the shift and the bends at the knots."""
        out = []
        for k, (t, q) in enumerate(((tx, px), (ty, py))):
            size, shift, bend = p[k * (knots + 2)], p[k * (knots + 2) + 1], p[k * (knots + 2) + 2:(k + 1) * (knots + 2)]
            x = ((np.arange(n) + .5) * w / n - t[0]) / np.ptp(t)
            y = (x - .5) * size + .5 + shift + np.interp(x, at, bend)
            out.append((q[0] + y * np.ptp(q) - .5).astype('f4'))
        return np.broadcast_to(out[0][None], (n, n)).copy(), np.broadcast_to(out[1][:, None], (n, n)).copy()

    def test(p):
        mx, my = maps(p, w)
        image, inside = cv2.remap(soft, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE), cv2.remap(mask, mx, my, cv2.INTER_LINEAR) > .5
        both = inside & known
        if both.sum() < 100:
            return -9.
        a, b = band(image)[both], goal[both]
        a, b = a - a.mean(0), b - b.mean(0)
        alike = ((a * b).sum(0) / np.sqrt((a * a).sum(0) * (b * b).sum(0) + 1e-9)).mean()
        bends = p.reshape(2, -1)[:, 2:]
        return float((inside & solid).sum() / (inside | solid).sum() + 1.5 * alike - 12 * (np.diff(bends, axis=1) ** 2).sum())

    best = np.array(([1., 0.] + [0.] * knots) * 2)
    value = test(best)
    unit = np.eye(len(best))
    whole = [0, 1, knots + 2, knots + 3]
    moves = [unit[i] for i in whole] + [unit[whole[0]] + unit[whole[2]]] + [unit[whole[i]] + k * unit[whole[i] + 1] for i in (0, 2) for k in (.5, -.5)]
    for steps, tries in (((.06, .03, .015, .007), moves), ((.03, .015, .007), [unit[i] for i in range(len(best)) if i not in whole] + moves[:4]), ((.004,), list(unit))):
        for step in steps:
            for _ in range(8):
                before = value
                for m in tries:
                    for sign in (1, -1):
                        while (new := test(best + sign * step * m)) > value + 1e-5:
                            best, value = best + sign * step * m, new
                if value < before + 1e-3:
                    break
    return *maps(best, work), value


NEARBY = .035  # how far an edge of a drawing may lie from the same edge of the model, in shares of the picture


def _additions(real, painted, valid):
    """Where a drawing of a side should be used (0 to 1): on parts that are plain on the model, such as a wall, when the
    drawing has something there, such as windows. Elsewhere the painted views fit the shape better than any drawing.
    What the model has close by was only drawn in a slightly other place, for example the edge of a roof, and is left out."""
    size = 512
    part = lambda x, soft=1.: cv2.resize(_blur(x.astype('f4'), soft), (size, size), interpolation=cv2.INTER_AREA)
    apart = lambda x, y: np.abs(x - y).max(2)
    a, b, ok = part(real), part(painted), part(valid) > .9
    lively = np.sqrt(np.maximum(_blur(b * b, 5) - _blur(b, 5) ** 2, 0)).max(2)
    disc = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    core = cv2.morphologyEx(((lively < 7) & ok).astype('u1'), cv2.MORPH_OPEN, disc(round(.018 * size)))
    label, count = ndimage.label(core)
    use = np.zeros((size, size), bool)
    reach, close = round(NEARBY * size), np.full((size, size), 255, 'f4')
    for y in range(-reach, reach + 1, 2):
        for x in range(-reach, reach + 1, 2):
            if x * x + y * y <= reach * reach:
                close = np.minimum(close, apart(a, cv2.warpAffine(b, np.float32([[1, 0, x], [0, 1, y]]), (size, size), borderMode=cv2.BORDER_REPLICATE)))
    for k in range(1, count + 1):
        plain = np.median(b[label == k], axis=0)
        near, _ = ndimage.label((apart(b, plain) < 45) & ok)  # up to the beams around it
        wall = np.isin(near, np.unique(near[(label == k) & (near > 0)]))
        wall = ndimage.binary_fill_holes(wall & (cv2.dilate((label == k).astype('u1'), disc(round(.03 * size))) > 0))
        same = wall & (apart(a, plain) < 60)
        if same.sum() < .15 * wall.sum() or not same.any():
            continue
        new = wall & (apart(a, np.median(a[same], axis=0)) > 40)  # what is drawn on the wall
        if not .01 < new.sum() / wall.sum() < .7:  # nothing new, or something else than a wall
            continue
        spots, number = ndimage.label(new, np.ones((3, 3)))
        every = np.arange(number + 1)
        away = ndimage.mean(close > 32, spots, every)  # share that the model has nowhere near
        fine = (away > .3) & (ndimage.sum_labels(new, spots, every) > (.012 * size) ** 2)
        fine[0] = False
        use |= wall & ~ndimage.binary_dilation(new & ~fine[spots], iterations=2) if fine.any() else False
    return cv2.resize(_blur(use.astype('f4'), .8), real.shape[1::-1], interpolation=cv2.INTER_LINEAR)


def use_side(surface, views, cut, side, size=2048):
    """Line the user's picture of one side up with that side of the model. views: the six colour pictures after
    use_picture. Returns (view, window, picture, trust), or None when the outlines are too different."""
    work = 1024
    view = *SIDES[side], 0.
    hit = _render(surface, view, 512)[3]
    rows, columns = np.flatnonzero(hit.any(1)), np.flatnonzero(hit.any(0))
    share = (max(np.ptp(rows), np.ptp(columns)) + 1) * 1.08
    window = (*(((x[0] + x[-1] + 1 - share) / 2) / 512 for x in (columns, rows)), share / 512)
    place, normal, _, seen = _render(surface, view, work, window)
    cut = np.asarray(cut.convert('RGBA'))
    alpha = cut[..., 3] > 200
    if not alpha.any() or not seen.any():
        return None
    clean = _fill(cut[..., :3], ndimage.binary_erosion(alpha, iterations=2))
    shown = np.zeros((work, work, 3), 'f4')
    shown[seen], known = _sample(surface, place[seen], normal[seen], views)
    sure = np.zeros_like(seen)
    sure[seen] = known > .004
    painted = _fill((_fill(shown, sure) + .5).astype('u1'), ndimage.binary_erosion(seen, iterations=3))
    mx, my, score = _lay(painted, sure, seen, clean, alpha, work)
    real, inside = _look(clean, mx, my), _covers(alpha.astype('u1') * 255, mx, my)
    if score < FIT:
        return None
    # the colours of the other pictures, one group of colours at a time; new things have no counterpart and count little
    core = ndimage.binary_erosion(seen & inside & sure, iterations=4)
    p, q = _blur(real.astype('f4'), 3), _blur(painted.astype('f4'), 3)
    cv2.setRNGSeed(0)
    _, _, middle = cv2.kmeans(p[inside & seen][::11], 8, None, (3, 20, 1e-3), 1, cv2.KMEANS_PP_CENTERS)
    change = np.zeros_like(middle)
    for g, m in enumerate(middle):
        mine = core & (np.linalg.norm(p - m, axis=2) < 40) & (np.linalg.norm(q - m, axis=2) < 75)
        if mine.sum() > 200:
            change[g] = np.median(q[mine] - p[mine], axis=0).clip(-45, 45)

    def match(x):
        near = np.exp(-((x[..., None, :].astype('f4') - middle) ** 2).sum(-1) / (2 * 30. ** 2)) + 1e-9
        return (x + (near / near.sum(-1, keepdims=True)) @ change).clip(0, 255)

    tint = match(_blur(real, 4)) - _blur(real.astype('f4'), 4)
    real = (real + tint).clip(0, 255)
    hole = _backdrop(cut, alpha)
    if hole is not None:
        inside &= _look(hole.astype('f4'), mx, my) < .1
    trust = _blur((ndimage.binary_erosion(inside, iterations=2) * _additions(real, painted, inside & seen & sure)).astype('f4'), 1.5)
    grow = lambda x: cv2.resize(x, (size, size), interpolation=cv2.INTER_LINEAR)
    picture = cv2.remap(clean, grow(mx), grow(my), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return view, window, (picture + grow(tint) + .5).clip(0, 255).astype('u1'), trust


def _find(page, seen, face, alpha):
    """Similarity (2x3, page -> face picture) that puts the close-up on the front view.
    page and seen: front view and outline at 512 pixels."""
    rows, columns = np.flatnonzero(seen.any(1)), np.flatnonzero(seen.any(0))
    tall, wide = np.ptp(rows) + 1, np.ptp(columns) + 1
    v0, v1 = np.flatnonzero(alpha.any(1))[[0, -1]]
    h0, h1 = np.flatnonzero(alpha.any(0))[[0, -1]]
    high, broad = v1 - v0 + 1, h1 - h0 + 1
    shrink = min(1., 320 / max(high, broad))  # plenty for a page of 512 pixels
    face = cv2.resize(face, None, fx=shrink, fy=shrink, interpolation=cv2.INTER_AREA)
    alpha = cv2.resize(alpha.astype('f4'), (face.shape[1], face.shape[0]), interpolation=cv2.INTER_AREA)
    v0, v1, h0, h1, high, broad = (x * shrink for x in (v0, v1, h0, h1, high, broad))
    pad = 64
    corner = np.array([columns[0], rows[0]]) - pad  # only search around the subject

    def prepare(x):  # colours, and brightness details with extra weight
        x = _blur(x.astype('f4'), .8)
        grey = cv2.cvtColor(x, cv2.COLOR_RGB2GRAY)
        return np.dstack([x, 5 * (grey - _blur(grey, 6))])

    page = np.where(seen[..., None], page, 128).astype('u1')[rows[0]:rows[-1] + 1, columns[0]:columns[-1] + 1]
    page = cv2.copyMakeBorder(page, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(128, 128, 128))
    pages = {1: prepare(page), 2: prepare(cv2.resize(page, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA))}

    def test(scale, angle, part=1, around=None):
        """scale: page pixels per pixel of the close-up; part 2 works at half size; around: expected centre on the page."""
        s = scale / part
        size = max(8, round(broad * s) + 4), max(8, round(high * s) + 4)
        if size[0] >= pages[part].shape[1] or size[1] >= pages[part].shape[0]:
            return -2., scale, angle, None, None
        field, begin = pages[part], np.zeros(2, int)
        if around is not None:
            begin = np.maximum(np.array(around) - np.array(size) / 2 - 14, 0).astype(int)
            end = begin + np.array(size) + 28
            field = field[begin[1]:end[1], begin[0]:end[0]]
            if field.shape[1] < size[0] or field.shape[0] < size[1]:
                return -2., scale, angle, None, None
        c, d = s * np.cos(np.radians(angle)), s * np.sin(np.radians(angle))
        m = np.array([[c, -d, 0], [d, c, 0]])
        m[:, 2] = np.array(size) / 2 - m[:, :2] @ ((h0 + h1) / 2, (v0 + v1) / 2)
        soft = _blur(face, .35 / s) if s < .7 else face
        small = cv2.warpAffine(soft, m, size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        mask = (cv2.warpAffine(alpha, m, size, flags=cv2.INTER_LINEAR) > .6).astype('f4')
        if mask.sum() < 40:
            return -2., scale, angle, None, None
        score = cv2.matchTemplate(np.ascontiguousarray(field), prepare(small), cv2.TM_CCOEFF_NORMED, mask=np.dstack([mask] * 4))
        score[~np.isfinite(score) | (score > 1.001)] = -1
        _, value, _, spot = cv2.minMaxLoc(score)
        spot = np.array(spot) + begin
        m[:, 2] += spot + corner / part
        return value, scale, angle, m, (spot + np.array(size) / 2) * part

    # a close-up shows between a twelfth and two thirds of the height
    scales = np.geomspace(tall * .08 / high, min(tall * .66 / high, 1.6 * wide / broad), 24)
    rough = sorted((test(scale, angle, 2) for angle in (0, -7, 7, -14, 14) for scale in scales), key=lambda x: -x[0])
    best = (-2.,)
    for here in rough[:1] + [next(r for r in rough if abs(np.log(r[1] / rough[0][1])) > .2)]:
        if here[4] is None:
            continue
        for spread, turn in ((.06, 3), (.03, 1.5), (.012, .7)):
            here = max((test(here[1] * (1 + k * spread), here[2] + r * turn, 1, here[4]) for k in (-1, 0, 1) for r in (-1, 0, 1)), key=lambda x: x[0])
        best = max(best, here, key=lambda x: x[0])
    if best[0] < 0:
        return None
    back = cv2.invertAffineTransform(best[3])
    return back / shrink


FACE_FIT = .6  # how alike the close-up and the front view must be


def _through(cut, seen, face, alpha):
    """Like _find, but by way of the user's full picture: the same drawing as the close-up, so it is found there even when the
    face of the model came out different. The picture is laid over the outline of the front view."""
    cut = np.asarray(cut.convert('RGBA'))
    solid = cut[..., 3] > 200
    box = lambda x: [np.flatnonzero(x.any(k))[[0, -1]] + (0, 1) for k in (0, 1)]
    (a0, a1), (b0, b1) = box(solid)
    (x0, x1), (y0, y1) = box(seen)
    scale = (y1 - y0) / (b1 - b0)
    m = np.array([[scale, 0, (x0 + x1) / 2 - scale * (a0 + a1) / 2], [0, scale, y0 - scale * b0]])
    page = cv2.warpAffine(_blur(cut[..., :3].astype('f4'), .35 / scale) if scale < .7 else cut[..., :3].astype('f4'), m, seen.shape[::-1])
    there = cv2.warpAffine(solid.astype('f4'), m, seen.shape[::-1]) > .5
    return _find((page + .5).astype('u1'), there, face, alpha) if there.any() else None


def use_face(surface, front, face, cut=None, size=2048):
    """Line a close-up of the face up with the front view. Returns None when it does not match, else the result of _lay_face."""
    face = np.asarray(face.convert('RGBA'))
    alpha = face[..., 3] > 200
    clean = _fill(face[..., :3], ndimage.binary_erosion(alpha, iterations=2))
    _, _, _, seen = _render(surface, VIEWS[0], 512)
    for start in (lambda: _find(cv2.resize(front, (512, 512), interpolation=cv2.INTER_AREA), seen, clean, alpha),
                  lambda: _through(cut, seen, clean, alpha) if cut is not None else None):
        if (place := start()) is not None and (found := _lay_face(surface, front, clean, alpha, place, size)):
            return found
    return None


def _lay_face(surface, front, clean, alpha, start, size):
    """start: roughly where the close-up belongs, see _find. Returns None when it does not match, else
    its colours and trust on a
    square part of the front view: (picture, trust, left, top, width, pixels, as_seen, level, near). The square is in shares of
    that view; pixels is how many pixels of the close-up span it; as_seen is the picture before _tidy, level and near come from it."""
    # the part of the front view that the close-up covers
    rows, columns = np.flatnonzero(alpha.any(1))[[0, -1]], np.flatnonzero(alpha.any(0))[[0, -1]]
    corners = cv2.transform(np.array([[(x, y) for x in columns for y in rows]], 'f8'), cv2.invertAffineTransform(start))[0] / 512
    width = min(1., np.ptp(corners, axis=0).max() * 1.15)
    left, top = corners.mean(0) - width / 2
    work = 768
    window = np.array([[width / work, 0, left + width / work / 2], [0, width / work, top + width / work / 2]])  # work pixel -> share

    def crop(image, share):
        n = image.shape[0]
        m = np.array([[share[0, 0] * n, 0, share[0, 2] * n - .5], [0, share[1, 1] * n, share[1, 2] * n - .5]])
        return cv2.warpAffine(image, m, (work, work), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)

    _, _, _, seen = _render(surface, VIEWS[0], 2048)
    seen = crop(seen.astype('u1') * 255, window) > 127
    target = crop(front, window)
    whole = np.vstack([start, [0, 0, 1]]) @ np.array([[512, 0, -.5], [0, 512, -.5], [0, 0, 1]]) @ np.vstack([window, [0, 0, 1]])
    mx, my = _align(target, seen, clean, alpha, whole[:2], ((.3, 40), (.1, 24), (0., 14)), frame=True)
    real, inside = _look(clean, mx, my), _covers(alpha.astype('u1') * 255, mx, my)
    # trust fades towards the edges of the close-up, but not where the subject itself ends
    h, w = alpha.shape
    edge = np.minimum(np.minimum(mx, w - 1 - mx) / w, np.minimum(my, h - 1 - my) / h)
    core = ndimage.binary_erosion(seen & inside & (edge > .03), iterations=8)
    if core.sum() < 2000:
        return None
    # brightness and tint of the full picture, so that the face does not stand out from the neck
    soft = 10
    p, q = _blur(real.astype('f4'), soft)[core][::5], _blur(target.astype('f4'), soft)[core][::5]
    terms = lambda x: np.concatenate([x / 255, np.ones_like(x[..., :1])], -1)
    keep = np.ones(len(p), bool)
    for _ in range(4):
        x = terms(p[keep])
        fit = np.linalg.solve(x.T @ x + 3e-3 * len(x) * np.eye(4), x.T @ (q[keep] / 255) + 3e-3 * len(x) * np.eye(4)[:, :3])
        gap = np.abs(terms(p) @ fit * 255 - q).max(1)
        keep = gap <= np.percentile(gap, 80)
    match = lambda x: (terms(x.astype('f4')) @ fit * 255).clip(0, 255)
    # the same details in the same places?
    band = lambda x: _blur(x, 4) - _blur(x, 24)
    a, b = (band(cv2.cvtColor(x.astype('f4'), cv2.COLOR_RGB2GRAY))[core] for x in (match(real), target))
    fit_now = float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum() + 1e-9))
    if fit_now < FACE_FIT:
        return None
    differ = np.abs(_blur(match(real).astype('f4'), 6) - _blur(target.astype('f4'), 6)).max(2)
    trust = np.clip(edge / .08, 0, 1) * np.clip((90 - differ) / 45, 0, 1) * ndimage.binary_erosion(inside, iterations=3)
    trust = _blur(trust.astype('f4'), 4)
    grow = lambda x: cv2.resize(x, (size, size), interpolation=cv2.INTER_LINEAR)
    picture = cv2.remap(clean, grow(mx), grow(my), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    pixels = np.sqrt(abs(np.linalg.det(whole[:2, :2]))) * work
    as_seen = (match(picture) + .5).astype('u1')
    picture, level, near = _tidy(surface, as_seen, trust, (left, top, width))
    trust = np.maximum(grow(trust), grow((level > 0).astype('f4')) * (grow(trust) > .3))
    return picture, trust, left, top, width, float(pixels), as_seen, level, near


# ---------------------------------------------------------------- projection

class Coat:
    """The colours of an older model: six views, the user's picture and, if there is one, the close-up of the face."""

    def __init__(self, surface, albedo, material, cut, face=None, sides=None):
        self.surface, self.material = surface, material
        camera = find_camera(surface, albedo, cut)
        self.extra = []
        if camera:
            self.views, extra = use_picture(surface, albedo, cut, camera=camera)
            self.extra = [extra] if extra else []
        else:
            self.views = use_picture(surface, albedo, cut)
        self._sides(sides)
        self.doubt = {i: doubtful(surface, self.views, i) for i in (4, 5)}
        self.face = self._face(face, cut)

    def _sides(self, sides):
        self.sides = {}  # which pictures of other sides could be used
        with ThreadPoolExecutor(5) as pool:
            placed = list(pool.map(lambda one: use_side(self.surface, self.views, one[1], one[0]), (sides or {}).items()))
        for side, found in zip(sides or {}, placed):
            self.sides[side] = found is not None
            if found:
                self.extra.append(found)

    def _face(self, face, cut):
        if not face:
            return None
        front = self.views[0]
        return use_face(self.surface, front if len(front) == 2048 else cv2.resize(front, (2048, 2048), interpolation=cv2.INTER_CUBIC), face, cut)

    def _trust(self, p):
        """How far the close-up is to be believed at points in space, and where they lie on it."""
        _, trust, left, top, width, *_ = self.face
        centre, diameter = _frame(self.surface)
        right, up, _ = _camera(*VIEWS[0][:2])
        q = (p - centre) / (diameter * SPAN)
        spot = (np.stack([.5 - q @ up, q @ right + .5]) - np.array([[top], [left]])) / width
        k = ndimage.map_coordinates(trust, spot * len(trust) - .5, order=1, mode='constant')
        return k, spot

    def focus(self, v, tris, size=2048):
        """Triangles that deserve more room in the texture, and how much larger (in length) to make them."""
        if self.face is None:
            return None, 1.
        p = v[tris]
        n = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
        area = np.linalg.norm(n, axis=1) / 2
        chosen = (self._trust(p.mean(1))[0] > .3) & (n[:, 2] > .15 * 2 * area)
        share = area[chosen].sum() / area.sum()
        if not 0 < share < .5:
            return None, 1.
        # as fine as the close-up itself, within a third of the texture
        fine = self.detail / (np.sqrt(.6 / area.sum()) * size)
        return chosen, float(np.clip(min(fine, np.sqrt(.35 / .65 * (1 - share) / share)), 1, 6))

    @property
    def detail(self):
        """Pixels of the close-up per unit of length."""
        _, diameter = _frame(self.surface)
        return self.face[5] / (self.face[4] * diameter * SPAN)

    def bake(self, mesh):
        return bake(mesh, self.surface, self.views, self.material, self._trust if self.face else None, self.face, extra=self.extra, doubt=self.doubt)


class Cells:
    """Colours that TRELLIS.2 gave to small cells along the surface."""

    def __init__(self, at, values, side, turn, shift):
        """turn, shift: p @ turn + shift is the place, from -0.5 to 0.5, of the point p of the model."""
        self.side, self.turn, self.shift = int(side), np.asarray(turn, 'f8'), np.asarray(shift, 'f8')
        key = self._key(at.astype('i8'))
        order = np.argsort(key)
        self.key, self.values = key[order], values[order].astype('f4')
        reach = range(-4, 5)
        self.steps = sorted(((x, y, z) for x in reach for y in reach for z in reach if x * x + y * y + z * z <= 17), key=lambda d: sum(k * k for k in d))

    def _key(self, i):
        return (i[:, 0] * self.side + i[:, 1]) * self.side + i[:, 2]

    def __call__(self, p):
        """(red, green, blue, metal, roughness) at points of the model: the nearest cells, softly mixed."""
        g = ((p @ self.turn + self.shift + .5) * self.side - .5).astype('f4')
        i = np.round(g).astype('i8')
        total, weight = np.zeros((len(p), self.values.shape[1]), 'f4'), np.zeros(len(p), 'f4')
        open_, shell = np.arange(len(p)), 0
        for d in self.steps:
            far = sum(k * k for k in d)
            if far > shell + 2:  # go further only where nothing was found yet
                open_, shell = open_[weight[open_] == 0], far
                if not len(open_):
                    break
            j = i[open_] + d
            key = self._key(j)
            at = np.searchsorted(self.key, key).clip(0, len(self.key) - 1)
            ok = self.key[at] == key
            k = np.exp(-((j[ok] - g[open_[ok]]) ** 2).sum(1))
            total[open_[ok]] += k[:, None] * self.values[at[ok]]
            weight[open_[ok]] += k
        good = weight > 0
        total[good] /= weight[good, None]
        if good.any() and not good.all():
            total[~good] = total[good][cKDTree(p[good]).query(p[~good], workers=-1)[1]]
        return total


def upright(surface, cells, cut):
    """TRELLIS.2 does not say which side of a model is the front: the quarter turn with which it looks most like the picture.
    Returns (turn, shift) for Cells; (p - shift) @ inverse(turn) is then 2 across, with the front towards +Z."""
    view, _ = find_camera(surface, None, cut, True, cells(surface.v)[:, :3])
    a = np.radians(round(view[0] / 90) * 90)
    return np.round([[np.cos(a), 0, -np.sin(a)], [0, 1, 0], [np.sin(a), 0, np.cos(a)]]) / 2, (surface.v.min(0) + surface.v.max(0)) / 2


def beside(cells, side, v):
    """Which cells of TRELLIS.2 lie within a few cells of the surface with these points."""
    near = np.zeros((side // 4 + 3,) * 3, bool)  # blocks of four cells
    i = np.floor((v + .5) * side / 4).astype(int).clip(-1, side // 4 + 1) + 1
    near[i[:, 0], i[:, 1], i[:, 2]] = True
    near = ndimage.binary_dilation(near, np.ones((3, 3, 3)), iterations=2)
    j = cells.astype(int) // 4 + 1
    return near[j[:, 0], j[:, 1], j[:, 2]]


class CellCoat(Coat):
    """The colours of TRELLIS.2, in the tones of the user's picture. What the picture shows straight from the front, and the
    close-up of the face, are laid over them."""

    def __init__(self, surface, cells, cut, face=None, sides=None, size=768):
        self.surface, self.cells = surface, cells
        pictures = []
        for view in VIEWS:
            place, _, _, seen = _render(surface, view, size)
            picture = np.full((size, size, 6), 128, 'f4')
            if seen.any():
                picture[seen, :5] = cells(place[seen])[:, :5]
            pictures.append((picture + .5).astype('u1'))
        views, tools = [x[..., :3].copy() for x in pictures], {}
        camera = find_camera(surface, views, cut)
        found = use_picture(surface, views, cut, camera=camera, tools=tools)
        self.views = found[0] if camera else found
        self.match = tools.get('match')
        # seen from an angle the picture and the shape differ too much in places, and the cells are sharp enough there
        self.extra = [tools['front']] if tools.get('front') else []
        self._sides(sides)
        self.face = self._face(face, cut)

    def bake(self, mesh):
        def base(p):
            c = self.cells(p)[:, :5]
            if self.match:
                c[:, :3] = self.match(c[:, :3])
            return np.hstack([c, np.zeros((len(p), 1), 'f4')])
        return bake(mesh, self.surface, None, None, self._trust if self.face else None, self.face, extra=self.extra, base=base)


def doubtful(surface, views, index, size=96):
    """The model sometimes gives a roof another colour from above than from all sides. How far (0 to 1) each part of
    picture `index` contradicts the side views. Parts that no side shows are judged by parts of the same colour near them."""
    place, normal, _, seen = _render(surface, VIEWS[index], size)
    result = np.zeros((size, size), 'f4')
    if seen.sum() < 50:
        return result
    own = _blur(cv2.resize(views[index], (size, size), interpolation=cv2.INTER_AREA).astype('f4'), .7)[seen]
    other, weight = _sample(surface, place[seen], normal[seen], [_blur(x.astype('f4'), len(x) / size / 2) for x in views])
    known = weight > .002
    if known.sum() < 50:
        return result
    shade = lambda x: x / np.maximum(x.max(1, keepdims=True), 60) * 160  # the same colour in the shade is fine
    wrong = np.clip((np.abs(shade(own) - shade(other)).max(1) - 35) / 25, 0, 1)
    spot = np.argwhere(seen) / size
    trait = np.hstack([own / 22, spot / .12]).astype('f4')
    base = trait[known]
    near = np.exp(-.5 * ((trait ** 2).sum(1)[:, None] + (base ** 2).sum(1)[None] - 2 * trait @ base.T).clip(0))
    share = (near @ wrong[known] + .05 * wrong[known].mean()) / (near.sum(1) + .05)
    result[seen] = np.clip((share - .35) / .2, 0, 1)
    return _fill(result, seen)


def _shown(surface, view, window, picture, trust, p, n):
    """How far a picture taken from another direction decides the colour of points in space, and that colour."""
    _, diameter = _frame(surface)
    way, far = _towards(surface, view, p)
    facing = (n * way).sum(1)
    k, colour = np.zeros(len(p), 'f4'), np.zeros((len(p), 3), 'f4')
    ok = np.flatnonzero(facing > .2)
    away, _, _ = surface.ray(p[ok] + n[ok] * diameter * 1e-3, way[ok])
    ok = ok[~(away < far[ok])]
    size = len(trust)
    _, _, depth, seen = _render(surface, view, size, window)
    depth = np.where(seen, depth, diameter * 9)
    drop = ndimage.maximum_filter(depth, 3) - ndimage.minimum_filter(depth, 3)
    apart = np.clip(ndimage.distance_transform_edt(drop <= diameter * .02) / 4 - .25, 0, 1) * trust
    spot = (_spot(surface, view, p[ok]) - np.array([[window[1]], [window[0]]])) / window[2]
    x = np.clip((facing[ok] - .2) / .25, 0, 1)
    k[ok] = ndimage.map_coordinates(apart, spot * size - .5, order=1, mode='constant') * x * x * (3 - 2 * x)
    colour[ok] = np.stack([ndimage.map_coordinates(picture[..., c].astype('f4'), spot * len(picture) - .5, order=1, mode='nearest') for c in range(3)], 1)
    return k, colour


def bake(mesh, surface, albedo, material, trust_at=None, close=None, size=2048, extra=(), doubt=None, base=None):
    """Project the pictures onto the UV layout of a game mesh. Returns colour and glTF material
    (green roughness, blue metallic) as uint8 images. base: a function that knows the colour and material of any point
    of the surface; then albedo and material are not needed."""
    face, bary = meshing._raster(mesh.uv, mesh.tri, size)
    hit = face >= 0
    w = bary[hit][:, :, None].astype('f8')
    # look the colour up on the dense surface, where the pictures were painted
    p, tri, uv = surface.closest((mesh.pos[mesh.tri[face[hit]]] * w).sum(1))
    n = surface.normal(tri, uv)
    centre, diameter = _frame(surface)
    total, weight = np.zeros((len(p), 6), 'f4'), np.zeros(len(p), 'f4')
    lost = np.zeros(len(p), 'f4')

    def look(picture, spot):
        return np.stack([ndimage.map_coordinates(picture[..., c].astype('f4'), spot * len(picture) - .5, order=1, mode='nearest') for c in range(3)], 1)

    def closely(points, on):
        """The close-up at these points: hair that hangs over the face has its own colours."""
        depth = (diameter - (points - centre) @ _camera(*VIEWS[0][:2])[2]) / (diameter * SPAN)
        spot = (on * len(close[7])).astype(int).clip(0, len(close[7]) - 1)
        level = close[7][spot[0], spot[1]]
        return np.where(((level > 0) & (depth < level + .003))[:, None], look(close[0], on), look(close[6], on))

    around = lambda on: ndimage.map_coordinates(close[8], on * len(close[8]) - .5, order=1)
    for index, (view, *pictures) in enumerate(zip(VIEWS, albedo, material) if base is None else ()):
        right, up, back = _camera(*view[:2])
        facing = n @ back
        ok = np.flatnonzero(facing > np.cos(np.radians(75)))
        far, _, _ = surface.ray(p[ok] + n[ok] * diameter * 1e-3, np.broadcast_to(back, (len(ok), 3)))
        covered, gap = ok[np.isfinite(far)], far[np.isfinite(far)]
        ok = ok[~np.isfinite(far)]
        near = close and view is VIEWS[0]
        # pixels next to a silhouette or a depth step may hold the colour of something else
        res = material.shape[1]
        _, _, depth, seen = _render(surface, view, res)
        depth = np.where(seen, depth, diameter * 3)
        drop = ndimage.maximum_filter(depth, 3) - ndimage.minimum_filter(depth, 3)
        apart = lambda least: np.clip(ndimage.distance_transform_edt(drop <= diameter * least) / 4 - .25, 0, 1)
        trust = apart(.02)
        q = (p[ok] - centre) / (diameter * SPAN)
        spot = np.stack([.5 - q @ up, q @ right + .5])
        at = spot * res - .5
        k = ndimage.map_coordinates(trust, at, order=1, mode='nearest')
        if near:  # the close-up was tidied along the edges of hair that lies on the face, so it holds there too
            sure, on = trust_at(p[ok])
            k += (ndimage.map_coordinates(apart(LAYER), at, order=1, mode='nearest') - k) * sure * around(on)
        k *= view[2] * facing[ok] ** 4
        if doubt and index in doubt and doubt[index].any():
            wrong = ndimage.map_coordinates(doubt[index], spot * len(doubt[index]) - .5, order=1, mode='nearest')
            lost[ok] += k * wrong
            k = k * (1 - wrong)
        for i, picture in enumerate(pictures):
            seen_there = look(picture, spot)
            if near and i == 0:
                seen_there += (closely(p[ok], on) - seen_there) * sure[:, None]
            total[ok, 3 * i:3 * i + 3] += k[:, None] * seen_there
        weight[ok] += k
        if near:  # just behind hair and the like, go on with what the close-up shows around it
            ok = covered[gap < diameter * LAYER]
            sure, on = trust_at(p[ok])
            q = (p[ok] - centre) / (diameter * SPAN)
            k = .3 * view[2] * facing[ok] ** 4 * sure * around(on)
            total[ok, :3] += k[:, None] * closely(p[ok], on)
            total[ok, 3:] += k[:, None] * look(pictures[1], np.stack([.5 - q @ up, q @ right + .5]))
            weight[ok] += k
    if base:
        total, weight[:] = base(p).astype('f4'), 1
    good = weight > .004  # a point seen only edge-on often shows the colour of its neighbour
    if not good.any():
        raise PaintError('ฉายสีลงโมเดลไม่ได้')
    colour = np.zeros_like(total)
    colour[good] = total[good] / weight[good, None]
    pictured = np.zeros(len(p), 'f4')
    for view, window, picture, trust in extra:  # the first one, from which the shape was made, comes first
        k, seen_there = _shown(surface, view, window, picture, trust, p, n)
        k = k * (1 - pictured)
        colour[:, :3] = np.where(good[:, None], colour[:, :3] * (1 - k[:, None]) + seen_there * k[:, None],
                                 (colour[:, :3] * pictured[:, None] + seen_there * k[:, None]) / np.maximum(pictured + k, 1e-6)[:, None])
        pictured += k
    if base and close:
        sure, on = trust_at(p)
        k, _ = _shown(surface, VIEWS[0], (0., 0., 1.), np.zeros((8, 8, 3), 'u1'), np.ones((1024, 1024), 'f4'), p, n)
        k = k * sure
        there = k > .01
        colour[there, :3] += (closely(p[there], on[:, there]) - colour[there, :3]) * k[there, None]
    painted, good = good, good | (pictured > .3)
    if not good.all():  # never seen: blend the nearest painted points in space
        refused = ~good & (lost > .004)  # the only view of it was wrong: go by surfaces that face the same way
        some = np.flatnonzero(good)[::4]
        for part, turn in ((~good & ~refused, 0), (refused, diameter * .25)):
            if part.any():
                dist, near = cKDTree(np.hstack([p[some], n[some] * turn])).query(np.hstack([p[part], n[part] * turn]), k=8 if not turn else 48, workers=-1)
                k = 1 / (dist + diameter * (1e-4 if not turn else 1e-2)) ** (1 if not turn else 2)
                colour[part] = (colour[some][near] * (k / k.sum(1, keepdims=True))[..., None]).sum(1)
    bare = good & ~painted  # the user's picture has no material
    if bare.any() and painted.any():
        some = np.flatnonzero(painted)[::4]
        colour[bare, 3:] = colour[some[cKDTree(p[some]).query(p[bare], workers=-1)[1]], 3:]
    out = np.zeros((size, size, 6), 'f4')
    out[hit] = colour
    idx = ndimage.distance_transform_edt(~hit, return_distances=False, return_indices=True)
    out = (out[idx[0], idx[1]] + .5).clip(0, 255).astype('u1')
    orm = np.dstack([np.full((size, size), 255, 'u1'), out[..., 4], out[..., 3]])
    return out[..., :3], orm
