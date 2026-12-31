"""The decoders of vae.py for a small graphics card: the same sums in small pieces, a little slower.

Two steps need most of the memory: the layers that blow every cell up to four times its numbers, and the ones that
split a cell in eight and then throw away those that are empty. Here both are done for a few cells at a time.
"""
from contextlib import contextmanager

import torch
import torch.nn.functional as F

from . import flexgemm, kit, vae

LARGE = 2**30  # bytes
ROOM = 192 * 2**20  # bytes for the numbers of one piece


def _neighbours(conv, x, keep):
    """The 27 cells around each cell, and for `keep` they stay with x for the next layers: call(start, end)."""
    _, d, h, w, _ = conv.weight.shape
    key = f'SubMConv3d_neighbor_cache_{w}x{h}x{d}_dilation{conv.dilation}'
    there = x.get_spatial_cache(key)
    if there is not None:
        return lambda a, b: there[a:b]
    c, (wide, high, deep) = x.coords, x.spatial_shape
    keys = ((c[:, 0].long() * wide + c[:, 1]) * high + c[:, 2]) * deep + c[:, 3]
    table = flexgemm.TorchHashMap(keys, torch.arange(len(c), dtype=torch.int32, device=c.device))
    find = lambda a, b: flexgemm.build_submanifold_neighbor_map(table, c[a:b], wide, high, deep, d, h, w, *conv.dilation)
    if not keep:
        return find
    del keys
    there = find(0, len(c))
    x.register_spatial_cache(key, there)
    return lambda a, b: there[a:b]


def _pieces(conv, feats, near):
    """The convolution, piece by piece: (start, end, values)."""
    out, *_, into = conv.weight.shape
    size = conv.weight[0, ..., 0].numel()
    weight = kit.ops.cast_to(conv.weight, feats.dtype, feats.device).view(out, size * into).T
    bias = kit.ops.cast_to(conv.bias, feats.dtype, feats.device)
    step = max(1, ROOM // (size * into * feats.element_size()))
    for a in range(0, len(feats), step):
        b = min(a + step, len(feats))
        at = near(a, b)
        got = feats[at.clamp_min(0)].masked_fill_(at[:, :, None] < 0, 0).view(b - a, size * into)
        yield a, b, torch.matmul(got, weight).add_(bias)


def _block(self, x):
    out = torch.empty_like(x.feats)
    for a, b, h in _pieces(self.conv, x.feats, _neighbours(self.conv, x, True)):
        out[a:b] = self.mlp(self.norm(h)).add_(x.feats[a:b])
    return x.replace(out)


def _finer(self, x, subdiv=None):
    if self.pred_subdiv:
        subdiv = self.to_subdiv(x)
    coords, flat, known = self.updown._subdivision_plan(x, subdiv.replace(subdiv.feats > 0) if subdiv is not None else None)
    assert not known  # flat is in order when it comes from the subdivision
    h = torch.empty(len(flat), self.out_channels, dtype=x.feats.dtype, device=x.feats.device)
    ready = x.feats.new_empty(x.feats.shape)
    for a in range(0, len(ready), 2**18):
        ready[a:a + 2**18] = F.silu(self.norm1(x.feats[a:a + 2**18]))
    for a, b, wide in _pieces(self.conv1, ready, _neighbours(self.conv1, x, True)):
        first, last = torch.searchsorted(flat, torch.tensor([a * 8, b * 8], device=flat.device)).tolist()
        h[first:last] = F.silu(self.norm2(wide.view((b - a) * 8, -1)[flat[first:last] - a * 8]))
    del ready
    fine = vae.SparseTensor(h, coords, None if x._shape is None else torch.Size([x._shape[0], self.out_channels]))
    fine._scale = tuple(s / 2 for s in x._scale)
    for kept in x._spatial_cache.values():  # the neighbours of the coarse cells are not needed again
        for key in [k for k in kept if k.startswith('SubMConv3d')]:
            del kept[key]
    times = self.out_channels // (self.channels // 8)
    out = torch.empty_like(h, device='cpu' if h.nbytes > LARGE else h.device)  # there is no room for the old and the new numbers together
    old = x.feats.view(len(x.feats) * 8, -1)
    for a, b, v in _pieces(self.conv2, h, _neighbours(self.conv2, fine, self.conv2.cache_neighbor_map)):
        v.view(b - a, -1, times).add_(old[flat[a:b]].unsqueeze(-1))
        out[a:b] = v
    coords, scale, size, near = fine.coords, fine._scale, fine._shape, fine._spatial_cache
    del h, fine
    fine = vae.SparseTensor(feats=out.to(coords.device), coords=coords, shape=size, scale=scale, spatial_cache=near)
    return (fine, subdiv) if self.pred_subdiv else fine


@contextmanager
def frugal():
    """Inside, the decoders take little memory."""
    kinds = ((vae.SparseConvNeXtBlock3d, _block), (vae.SparseResBlockC2S3d, _finer))
    old = [kind.forward for kind, _ in kinds]
    try:
        for kind, new in kinds:
            kind.forward = new
        yield
    finally:
        for (kind, _), forward in zip(kinds, old):
            kind.forward = forward
