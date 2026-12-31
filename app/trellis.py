"""Picture -> surface and colours with TRELLIS.2.

The model is 10 GB in four parts and every step needs only one of them, so each part goes from
the file to the graphics card when its turn comes and makes room afterwards.
"""
import gc
import os

import numpy as np
from PIL import Image

FILES = dict(net='trellis_2_bf16.safetensors', shape='trellis_2_shape_vae_bf16.safetensors', colour='trellis_2_texture_vae_bf16.safetensors', eye='dino_v3_vit_l.safetensors')
FINE = {'fast': 1024, 'standard': 1536, 'high': 1536}  # cells along the longest side
SMALL = 11 * 2**30  # with less free memory than this on the graphics card, everything is done in small pieces
CROWD = 20000  # places on the coarse grid from which finer cells no longer fit: a house and not a figure
EYE = dict(model_type='dinov3', hidden_size=1024, intermediate_size=4096, layer_norm_eps=1e-5, num_attention_heads=16, num_channels=3, num_hidden_layers=24,
           num_register_tokens=4, patch_size=16, rope_theta=100., use_gated_mlp=False)
# average and spread of the numbers that the model was trained on
SHAPE_MEAN = (0.781296, 0.018091, -0.495192, -0.558457, 1.060530, 0.093252, 1.518149, -0.933218, -0.732996, 2.604095, -0.118341, -2.143904, 0.495076, -2.179512, -2.130751, -0.996944,
              0.261421, -2.217463, 1.260067, -0.150213, 3.790713, 1.481266, -1.046058, -1.523667, -0.059621, 2.220780, 1.621212, 0.877230, 0.567247, -3.175944, -3.186688, 1.578665)
SHAPE_STD = (5.972266, 4.706852, 5.445010, 5.209927, 5.320220, 4.547237, 5.020802, 5.444004, 5.226681, 5.683095, 4.831436, 5.286469, 5.652043, 5.367606, 5.525084, 4.730578,
             4.805265, 5.124013, 5.530808, 5.619001, 5.103930, 5.417670, 5.269677, 5.547194, 5.634698, 5.235274, 6.110351, 5.511298, 6.237273, 4.879207, 5.347008, 5.405691)
COLOUR_MEAN = (3.501659, 2.212398, 2.226094, 0.251093, -0.026248, -0.687364, 0.439898, -0.928075, 0.029398, -0.339596, -0.869527, 1.038479, -0.972385, 0.126042, -1.129303, 0.455149,
               -1.209521, 2.069067, 0.544735, 2.569128, -0.323407, 2.293000, -1.925608, -1.217717, 1.213905, 0.971588, -0.023631, 0.106750, 2.021786, 0.250524, -0.662387, -0.768862)
COLOUR_STD = (2.665652, 2.743913, 2.765121, 2.595319, 3.037293, 2.291316, 2.144656, 2.911822, 2.969419, 2.501689, 2.154811, 3.163343, 2.621215, 2.381943, 3.186697, 3.021588,
              2.295916, 3.234985, 3.233086, 2.260140, 2.874801, 2.810596, 3.292720, 2.674999, 2.680878, 2.372054, 2.451546, 2.353556, 2.995195, 2.379849, 2.786195, 2.775190)


class TrellisError(Exception):
    """A problem worth showing to the user as is."""


def _square(cut, size=1024):
    """The subject in the middle of a black square, as the model saw them in training."""
    a = np.asarray(cut.convert('RGBA')).astype('f4') / 255
    rows, columns = (np.flatnonzero((a[..., 3] > .8).any(k)) for k in (1, 0))
    if not len(rows):
        raise TrellisError('หาตัววัตถุในภาพไม่เจอ ลองใช้ภาพที่เห็นวัตถุชัดและพื้นหลังเรียบ')
    y, x = (rows[0] + rows[-1]) / 2, (columns[0] + columns[-1]) / 2
    half = int(np.ceil(int(max(np.ptp(rows), np.ptp(columns)) * 1.1 + 1.1) / 2))
    flat = Image.fromarray((a[..., :3] * a[..., 3:] * 255 + .5).astype('u1'))
    left, top = int(x - half), int(y - half)
    return flat.crop((left, top, left + 2 * half, top + 2 * half)).resize((size, size), Image.LANCZOS)


class TrellisModel:
    def __init__(self, folder):
        self.folder = folder

    @property
    def available(self):
        return all(os.path.isfile(os.path.join(self.folder, f)) for f in FILES.values())

    # ------------------------------------------------------------ parts of the model

    def _weights(self, name, prefix='', dtype=None):
        from safetensors import safe_open
        with safe_open(os.path.join(self.folder, FILES[name]), 'pt', device='cuda') as f:
            return {k[len(prefix):]: f.get_tensor(k).to(dtype=dtype) for k in f.keys() if k.startswith(prefix)}

    def _part(self, kind):
        """One of the four networks, ready to be asked."""
        import torch
        from torch import nn
        from app.trellis2 import kit, model
        half = dict(dtype=torch.bfloat16, device='cuda')
        shared = dict(out_channels=32, num_blocks=30, cond_channels=1024, model_channels=1536, num_heads=12, mlp_ratio=5.3334, share_mod=True,
                      qk_rms_norm=True, qk_rms_norm_cross=True, operations=kit.layers, image_attn_mode='global', proj_in_channels=None, **half)
        if kind == 'structure_model':
            net = model.SparseStructureFlowModel(resolution=16, in_channels=8, **{**shared, 'out_channels': 8})
        else:
            size, inputs = {'img2shape_512': (32, 32), 'img2shape': (64, 32), 'shape2txt': (64, 64)}[kind]
            net = model.SLatFlowModel(resolution=size, in_channels=inputs, **shared)
        net.load_state_dict(self._weights('net', f'model.{kind}.'), strict=True, assign=True)
        whole = model.Trellis2.__new__(model.Trellis2)  # only passes things on to the part that it has
        nn.Module.__init__(whole)
        whole.dtype = torch.bfloat16
        whole.image_attn_mode_structure = whole.image_attn_mode_shape = whole.image_attn_mode_texture = 'global'
        for k in ('structure_model', 'img2shape_512', 'img2shape', 'shape2txt'):
            setattr(whole, k, net if k == kind else None)
        return whole.eval()

    def _decoder(self, name):
        import torch
        from app.trellis2 import vae
        with torch.device('cuda'):
            net = (vae.ShapeVae if name == 'shape' else vae.TextureVae)()
        net.load_state_dict(self._weights(name, dtype=torch.float16), strict=True, assign=True)
        return net.eval()

    @staticmethod
    def free():
        gc.collect()
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _within(self, work):
        """Do the work in the memory that the graphics card has left. On a small card Windows would otherwise quietly move
        what does not fit to the much slower main memory, although most of it is only kept for later use."""
        import torch
        from app.trellis2.frugal import frugal
        with torch.inference_mode():
            self.free()  # what earlier steps have kept for themselves counts as taken
            room = torch.cuda.mem_get_info()[0]
            if room >= SMALL:
                try:
                    return work(torch)
                except torch.cuda.OutOfMemoryError:
                    pass  # again below, out of the exception that still holds the memory
            for share in ((room - 2**28) / torch.cuda.get_device_properties(0).total_memory, 1.):
                self.free()
                torch.cuda.set_per_process_memory_fraction(max(.05, share))
                try:
                    with frugal():
                        return work(torch)
                except torch.cuda.OutOfMemoryError:
                    if share == 1:
                        raise
                finally:
                    torch.cuda.set_per_process_memory_fraction(1.)

    # ------------------------------------------------------------ steps

    def _look(self, cut):
        """The picture as the model reads it, coarse and fine."""
        import torch
        from app.trellis2 import dino3, kit
        eye = dino3.DINOv3ViTModel(EYE, torch.float32, 'cuda', kit.layers)
        eye.load_state_dict(self._weights('eye'), strict=False, assign=True)
        picture, out = _square(cut), []
        for size in (512, 1024):
            x = torch.from_numpy(np.asarray(picture.resize((size, size), Image.LANCZOS) if size != 1024 else picture).copy()).cuda().permute(2, 0, 1)[None].float() / 255
            x = (x - x.new_tensor((.485, .456, .406)).view(1, 3, 1, 1)) / x.new_tensor((.229, .224, .225)).view(1, 3, 1, 1)
            out.append(eye(x, skip_norm_elementwise=True)[0].to(torch.bfloat16))
        return out

    @staticmethod
    def _sample(net, size, seed, steps, seen, on_step, guidance=7.5, plain_from=.769, rescale=.5, shift=3., even=False, **more):
        """Start from noise and follow the network. plain_from: share of the way after which the picture alone guides."""
        import torch
        bend = lambda t, s: s * t / (1 + (s - 1) * t)
        if even:
            table = bend(torch.arange(1, 1001) / 1000, shift)
            times = [float(table[-(1 + int(k * 1000 / steps))]) for k in range(steps)] + [0.]
        else:
            times = [float(bend(t, shift)) for t in torch.linspace(1, float(bend(torch.tensor(.001), shift)), steps)] + [0.]
        x = torch.randn(size, generator=torch.manual_seed(int(seed) % 2**63)).cuda()
        blank = [torch.zeros_like(s) for s in seen]

        def ask(x, t, s):
            """What the finished numbers would be, going by the noisy ones."""
            at = torch.full((1,), t * 1000, device='cuda')
            return x - t * net(x.to(torch.bfloat16), at, s[0], embeds=s[1], **more).float()

        for k, (t, after) in enumerate(zip(times, times[1:])):
            on_step(k, steps)
            end = ask(x, t, seen)
            if guidance != 1 and t > bend(1 - plain_from, 3.):
                other = ask(x, t, blank)
                strong = other + guidance * (end - other)
                end = rescale * strong * (end.std() / strong.std().clamp(min=1e-8)) + (1 - rescale) * strong
            x = x + (x - end) / t * (after - t)
        on_step(steps, steps)
        return x

    def generate(self, cut, quality, seed, on_step=lambda text, share: None):
        """Loose sheets of the surface (vertices from -0.5 to 0.5, Y up), what `colour` needs, and the cells along the longest side."""
        import torch
        try:
            return self._within(lambda torch: self._generate(torch, cut, FINE[quality], seed, on_step))
        except torch.cuda.OutOfMemoryError:
            raise TrellisError('VRAM ไม่พอสำหรับ TRELLIS.2 ปิดโปรแกรมอื่นที่ใช้การ์ดจอ หรือเลือกคุณภาพรูปทรงต่ำลง')
        finally:
            self.free()

    def _generate(self, torch, cut, fine, seed, on_step):
        from app.trellis2.vae import SparseTensor
        count = lambda text, a, b: lambda i, n: on_step(f'{text} {i}/{n}', a + (b - a) * i / n)
        on_step('อ่านภาพ', 0)
        seen = self._look(cut)
        self.free()
        on_step('โหลดโมเดล', .04)
        net = self._part('structure_model')
        x = self._sample(net, (1, 32, 16, 16, 16), seed, 12, seen, count('วางโครง', .08, .16), plain_from=.667, rescale=.7, shift=5.)
        del net
        self.free()
        decoder = self._decoder('shape')
        full = decoder.decode_structure(x[:, :8].half()) > 0
        full = torch.nn.functional.max_pool3d(full.float(), full.shape[2] // 32) > .5
        at = torch.argwhere(full)[:, [0, 2, 3, 4]].int()
        if not len(at):
            raise TrellisError('สร้างรูปทรงจากภาพนี้ไม่ได้ ลองเปลี่ยน seed หรือใช้ภาพอื่น')
        places = lambda at, kind: dict(trellis2_generation_mode=kind, trellis2_coords=at, trellis2_coord_counts=torch.tensor([len(at)], device='cuda'))
        spread = lambda x: x[0, :, :, 0].T * x.new_tensor(SHAPE_STD) + x.new_tensor(SHAPE_MEAN)
        del decoder
        self.free()
        net = self._part('img2shape_512')
        x = self._sample(net, (1, 32, len(at), 1), seed, 20, seen, count('ปั้นรูปทรงหยาบ', .2, .4), **places(at, 'shape_generation_512'))
        del net
        self.free()
        decoder = self._decoder('shape')
        many = decoder.upsample_shape(SparseTensor(feats=spread(x).half(), coords=at), upsample_times=4)
        if fine > 1024 and self._cells(many, 1024).shape[0] > CROWD:
            fine = 1024
        at = self._cells(many, fine)
        del decoder, many
        self.free()
        net = self._part('img2shape')
        x = self._sample(net, (1, 32, len(at), 1), seed, 12, seen, count('ปั้นรายละเอียด', .42, .85), even=True, **places(at, 'shape_generation'))
        del net
        self.free()
        on_step('แปลงเป็นผิว', .87)
        latent = dict(x=x[0, :, :, 0].T.cpu().numpy(), at=at.cpu().numpy(), fine=fine)
        v, t, _ = self._surface(torch, latent)
        return v, t, latent

    @staticmethod
    def _cells(many, fine):
        import torch
        return torch.cat([many[:, :1], ((many[:, 1:].float() + .5) * (fine // 16 / 512)).int()], 1).unique(dim=0)

    def _surface(self, torch, latent):
        from app.trellis2.vae import SparseTensor
        decoder, x = self._decoder('shape'), torch.from_numpy(latent['x']).cuda()
        x = x * x.new_tensor(SHAPE_STD) + x.new_tensor(SHAPE_MEAN)
        mesh, halves = decoder.decode_shape_slat(SparseTensor(feats=x.half(), coords=torch.from_numpy(latent['at']).cuda()), int(latent['fine']))
        v, t = mesh[0]
        v = torch.stack([v[:, 0], v[:, 2], -v[:, 1]], 1).float().cpu().numpy()
        return v, t.int().cpu().numpy(), halves

    def colour(self, cut, latent, seed, on_step=lambda text, share: None):
        """Colour of every cell of the surface: (cells, values from 0 to 255, cells along a side).
        The six values: red, green, blue, metal, roughness, how solid it is."""
        import torch
        try:
            return self._within(lambda torch: self._colour(torch, cut, latent, seed, on_step))
        except torch.cuda.OutOfMemoryError:
            raise TrellisError('VRAM ไม่พอสำหรับลงสีด้วย TRELLIS.2 ปิดโปรแกรมอื่นที่ใช้การ์ดจอแล้วลองใหม่')
        finally:
            self.free()

    def _colour(self, torch, cut, latent, seed, on_step):
        from app.trellis2.vae import SparseTensor
        on_step('อ่านภาพ', 0)
        seen = self._look(cut)
        self.free()
        _, _, halves = self._surface(torch, latent)
        halves = [SparseTensor(feats=h.feats.cpu(), coords=h.coords.cpu(), shape=h.shape, scale=h._scale) for h in halves]
        self.free()
        on_step('โหลดโมเดลลงสี', .12)
        net, at = self._part('shape2txt'), torch.from_numpy(latent['at']).cuda()
        x = self._sample(net, (1, 32, len(at), 1), seed, 12, seen, lambda i, n: on_step(f'ลงสี {i}/{n}', .2 + .7 * i / n), guidance=1, trellis2_generation_mode='texture_generation',
                         trellis2_coords=at, trellis2_coord_counts=torch.tensor([len(at)], device='cuda'), trellis2_shape_slat=torch.from_numpy(latent['x']).cuda().to(torch.bfloat16))
        del net
        self.free()
        decoder = self._decoder('colour')
        x = x[0, :, :, 0].T
        x = x * x.new_tensor(COLOUR_STD) + x.new_tensor(COLOUR_MEAN)
        halves = [SparseTensor(feats=h.feats.cuda(), coords=h.coords.cuda(), shape=h.shape, scale=h._scale) for h in halves]
        out = decoder.decode_tex_slat(SparseTensor(feats=x.half(), coords=at), halves)
        side = int(latent['fine'])
        c = out.coords[:, -3:]
        c = torch.stack([c[:, 0], c[:, 2], side - 1 - c[:, 1]], 1)
        return c.cpu().numpy().astype('u2'), (out.feats.float().clamp(0, 1) * 255 + .5).to(torch.uint8).cpu().numpy(), side
