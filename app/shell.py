"""TRELLIS.2's loose sheets -> one closed surface that faces outwards.

Its houses are thin walls around empty rooms and its clothes hang around a body. A game needs only what
can be seen, and the retopology trips over the rest, so everything that the sky hardly reaches becomes solid.
"""
import numpy as np
import open3d as o3d
from scipy import ndimage

from app import meshing

SKIN = .8  # thickness given to the sheets, in cells
GAP = 1 / 64  # gaps up to twice this wide are sealed, in shares of the longest side
DEEP = .0075  # this far behind the open, a narrow place may stay open
MOST = 6e6  # triangles that can still be thinned out in good time
DIRECTIONS = 96
PIN = 150  # the sheets are full of pinholes; narrow places of fewer cells than this are closed, longer ones are creases


def _cells(v, t, grid, pad):
    """The cells that the sheets go through, the place of the first cell, and the size of one."""
    cell = np.ptp(v, axis=0).max() / grid
    start = v.min(0) - pad * cell
    near = np.zeros(np.ceil(np.ptp(v, axis=0) / cell).astype(int) + 2 * pad + 1, bool)
    for p in (v, v[t].mean(1)):
        i = np.round((p - start) / cell).astype(int)
        near[i[:, 0], i[:, 1], i[:, 2]] = True
    return near, start, cell


def _distances(scene, near, start, cell):
    """Distance to the sheets, only near them."""
    near = ndimage.binary_dilation(near, np.ones((3, 3, 3)), iterations=2)
    out, at = np.full(near.shape, 3 * cell, 'f4'), np.argwhere(near)
    for k in range(0, len(at), 4_000_000):
        a = at[k:k + 4_000_000]
        out[a[:, 0], a[:, 1], a[:, 2]] = scene.compute_distance(o3d.core.Tensor((start + a * cell).astype('f4'))).numpy()
    return out


def _sky(scene, points):
    """Share of directions in which nothing is in the way."""
    k = np.arange(DIRECTIONS) + .5
    y = 1 - 2 * k / DIRECTIONS
    turn, wide = np.pi * (1 + 5 ** .5) * k, np.sqrt(1 - y * y)
    open_ = np.zeros(len(points), 'f4')
    for d in np.stack([np.cos(turn) * wide, y, np.sin(turn) * wide], 1):
        open_ += ~scene.test_occlusions(o3d.core.Tensor(np.hstack([points, np.broadcast_to(d, points.shape)]).astype('f4'))).numpy()
    return open_ / DIRECTIONS


def _ball(r):
    import torch
    x = torch.arange(-r, r + 1, device='cuda') ** 2
    return (x[:, None, None] + x[:, None] + x <= r * r + .5).half()[None, None]


def _outside(scene, far, start, cell, seal, ground, grid):
    """Which free cells belong to the open. far: cells further from the sheets than their skin."""
    import torch
    import torch.nn.functional as F
    grow = lambda x, r=1: F.max_pool3d(x[None, None].half(), 2 * r + 1, 1, r)[0, 0] > 0

    def reachable(mask):
        """The parts of a mask that touch the edge of the grid."""
        label, count = ndimage.label(mask.cpu().numpy())
        keep = np.zeros(count + 1, bool)
        for side in (label[0], label[-1], label[:, 0], label[:, -1], label[:, :, 0], label[:, :, -1]):
            keep[np.unique(side)] = True
        keep[0] = False
        return torch.from_numpy(keep[label]).cuda()

    with torch.inference_mode():
        free = torch.from_numpy(far).cuda()
        wide = ~grow(~free, seal)
        wide[:, ground:ground + 2] = False  # a house without a floor still stands on the ground
        out = reachable(wide)
        rooms = wide & ~out
        clear = grow(out, seal + 1)
        free[:, ground:ground + 2] &= out[:, ground + 2:ground + 3]
        free[:, :ground] = out[:, :ground] = True
        for _ in range(8 * seal):  # both sides spread into the narrow places until they meet
            out |= grow(out) & free & ~rooms
            rooms |= grow(rooms) & free & ~out
        # places by the surface that hardly see the sky are solid as well: under a jacket, or in a room with a leak
        beside = out & grow(~free, seal)
        beside[:, :ground] = False
        seen = out & ~beside
        # finer where it is narrow; elsewhere only rooms are looked for, into which almost no light falls
        for part, step, least in ((beside & ~clear, 2, .25), (beside & clear, 4, .06)):
            small = F.max_pool3d(part[None, None].half(), step)[0, 0] > 0
            at = small.nonzero().cpu().numpy()
            light = torch.zeros(tuple(small.shape), device='cuda')
            light[tuple(torch.from_numpy(at.T).cuda())] = torch.from_numpy(_sky(scene, start + (at * step + (step - 1) / 2) * cell)).cuda()
            mean = lambda x: F.avg_pool3d(x[None, None].float(), 5, 1, 2)[0, 0]  # one place alone says little, and leaves a ragged edge
            small &= mean(light) >= least * mean(small)
            small = F.interpolate(small[None, None].half(), scale_factor=step)[0, 0] > 0
            seen |= part & F.pad(small, [x for k in (2, 1, 0) for x in (0, out.shape[k] - small.shape[k])])
        del small, part, light, wide, rooms, clear
        for _ in range(max(2, round(DEEP * grid))):
            seen |= grow(seen) & out
        ball = lambda x, r: F.conv3d(F.pad(x[None, None].half(), (r,) * 6), _ball(r))[0, 0] > .5
        seen = ~ball(~seen, 1) | (ball(seen, 1) & out)  # single cells
        shut = seen & ~ball(~ball(~seen, 1), 1)
        label, count = ndimage.label(shut.cpu().numpy(), np.ones((3, 3, 3)))
        tiny = np.bincount(label.ravel(), minlength=count + 1) < PIN
        tiny[0] = False
        seen = reachable(seen & ~torch.from_numpy(tiny[label]).cuda())
        seen[:, ground:ground + 2] = seen[:, ground + 2:ground + 3]  # flat underneath, but only below the model itself
        seen[:, :ground] = True
        out = seen.cpu().numpy()
    torch.cuda.empty_cache()
    return out


def _unfold(v, t, field, start, cell, rounds=30):
    """Thinning out leaves a few triangles that lie the wrong way round, which show as dark spots. Even them out."""
    from scipy import sparse
    pairs = np.unique(np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), 1), axis=0)
    near = sparse.coo_matrix((np.ones(2 * len(pairs)), (np.r_[pairs[:, 0], pairs[:, 1]], np.r_[pairs[:, 1], pairs[:, 0]])), (len(v),) * 2).tocsr()
    count = np.asarray(near.sum(1)).ravel()[:, None]

    def slope(p):
        at = lambda d: ndimage.map_coordinates(field, ((p - start) / cell + d).T, order=1, mode='nearest')
        n = np.stack([at(d) - at(-d) for d in np.eye(3)], 1)
        return n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-20)

    v = v.copy()
    for _ in range(rounds):
        p = v[t]
        n = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
        n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-20
        wrong = (n * slope(p.mean(1))).sum(1) < .3
        if not wrong.any():
            break
        move = np.unique(t[wrong])
        v[move] = near[move] @ v / count[move]
    return v


def close(v, t, progress=lambda share: None, grid=800):
    """(vertices, triangles) of the outer surface. The sheets come from trellis.py: about 1 across, Y up."""
    from skimage import measure
    v = v.astype('f8')
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(v.astype('f4')), o3d.core.Tensor(t.astype('u4')))
    touched = int(_cells(v, t, grid, 0)[0].sum()) * 1.5  # about as many triangles as will come out
    if touched > MOST:
        grid = max(min(480, grid), int(grid * (MOST / touched) ** .5))
    seal = round(grid * GAP)
    pad = seal + 3
    near, start, cell = _cells(v, t, grid, pad)
    far = _distances(scene, near, start, cell)
    progress(.3)
    ground = pad - 1
    try:
        out = _outside(scene, far > SKIN * cell, start, cell, seal, ground, grid)
    except RuntimeError as e:
        raise meshing.MeshError('VRAM ไม่พอสำหรับปิดผิว ปิดโปรแกรมอื่นที่ใช้การ์ดจอแล้วลองใหม่') if 'out of memory' in str(e) else e
    progress(.5)
    field = far - SKIN * cell
    filled = (field > 0) & ~out
    border = filled & ndimage.binary_dilation(out)
    # where a filled place ends in the open its border is made smooth; the detail of the sheets stays
    front = ndimage.binary_dilation(border & (field > 1.2 * cell), np.ones((3, 3, 3)), iterations=5)
    smooth = np.minimum(field, (ndimage.gaussian_filter(out.astype('f4'), 2.5) - .5) * 6.3 * cell)[front]
    field[filled] = -cell
    field[border] = -.1 * cell
    field[front] = smooth
    label, _ = ndimage.label(field > 0)
    field[(label > 0) & (label != label[0, 0, 0])] = -cell  # bubbles inside
    low = field[:, ground:ground + 2]
    open_ = out[:, ground:ground + 2] & (low > -cell)
    low[open_] = np.maximum(low[open_], 0) + cell * .1
    field[:, :ground] = np.maximum(field[:, :ground], cell * .5)
    p, f, _, _ = measure.marching_cubes(field, 0., method='lewiner', allow_degenerate=False)
    progress(.6)
    goal = int(np.clip(len(f) * .25, 400_000, 1_500_000))
    m = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(p * cell + start), o3d.utility.Vector3iVector(f.astype('i4')))
    if len(f) > goal:
        m = m.simplify_quadric_decimation(goal)
    m = m.filter_smooth_taubin(10)  # the steps of the grid
    v, t = meshing.clean(np.asarray(m.vertices), np.asarray(m.triangles))
    v = _unfold(v, t, field, start, cell)
    if np.einsum('ij,ij->', v[t[:, 0]], np.cross(v[t[:, 1]], v[t[:, 2]])) < 0:
        t = t[:, ::-1].copy()
    return v, t
