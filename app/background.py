"""Cut the subject out of a picture: existing transparency, a plain backdrop, or the U2-Net model."""
import os

import numpy as np
from PIL import Image, ImageOps
from scipy import ndimage

MAX_SIDE = 1536


class BackgroundError(Exception):
    """A problem worth showing to the user as is."""


def _plain_backdrop(rgb, close=False):
    """Mask of the subject when the picture border is one colour, else None. In a close-up the subject leaves through the bottom."""
    side = rgb[:len(rgb) // 2] if close else rgb
    strips = [rgb[:3], side[:, :3], side[:, -3:]] + ([] if close else [rgb[-3:]])
    border = np.concatenate([x.reshape(-1, 3) for x in strips]).astype('f4')
    colour = np.median(border, 0)
    if (np.linalg.norm(border - colour, axis=1) < 40).mean() < 0.9:
        return None
    similar = np.linalg.norm(rgb.astype('f4') - colour, axis=2) < 40
    if colour.max() - colour.min() > 90:
        # green or blue screen: also clear pockets such as the gap between arm and body
        background = similar
    else:
        # white or grey: the same colour may belong to the subject, so only clear what touches the border
        label, _ = ndimage.label(similar)
        edge = np.unique(np.concatenate([label[0], label[-1], label[:, 0], label[:, -1]]))
        background = np.isin(label, edge[edge > 0])
    return ~background


def _u2net(rgb, model_path):
    import onnxruntime
    session = onnxruntime.InferenceSession(model_path, providers=['CPUExecutionProvider'])
    small = np.asarray(Image.fromarray(rgb).resize((320, 320), Image.LANCZOS), 'f4')
    small = (small / max(small.max(), 1e-6) - (.485, .456, .406)) / (.229, .224, .225)
    out = session.run(None, {session.get_inputs()[0].name: small.transpose(2, 0, 1)[None].astype('f4')})[0][0, 0]
    out = (out - out.min()) / max(float(out.max() - out.min()), 1e-6)
    alpha = Image.fromarray((out * 255).astype('u1')).resize((rgb.shape[1], rgb.shape[0]), Image.LANCZOS)
    return np.asarray(alpha)


def cutout(image, u2net_path=None, close=False):
    """Return (RGBA picture, how it was cut out). close: a picture of the head that need not show the whole subject."""
    image = ImageOps.exif_transpose(image).convert('RGBA')
    image.thumbnail((MAX_SIDE, MAX_SIDE), Image.LANCZOS)
    data = np.array(image)
    rgb, alpha, how = data[..., :3], data[..., 3], 'alpha'
    if (alpha < 128).mean() < 0.01:
        mask, how = _plain_backdrop(rgb, close), 'plain'
        if mask is not None:
            mask = ndimage.binary_erosion(ndimage.binary_opening(mask, iterations=1), iterations=1)
            alpha = (ndimage.gaussian_filter(mask.astype('f4'), .7) * 255).astype('u1')
        elif u2net_path and os.path.exists(u2net_path):
            alpha, how = _u2net(rgb, u2net_path), 'u2net'
        elif close:
            alpha, how = np.full(rgb.shape[:2], 255, 'u1'), 'whole'
        else:
            raise BackgroundError('ภาพนี้พื้นหลังไม่เรียบ และไม่พบโมเดลตัดพื้นหลัง (u2net.onnx) ลองใช้ภาพพื้นหลังสีเดียวหรือ PNG โปร่งใส')
    # drop specks, keep every real part
    label, count = ndimage.label(alpha > 40)
    if count:
        area = ndimage.sum_labels(np.ones_like(label), label, np.arange(1, count + 1))
        small = np.flatnonzero(area < area.max() * 0.01) + 1
        alpha = np.where(np.isin(label, small), 0, alpha)
    alpha = np.where(alpha > 40, alpha, 0).astype('u1')
    if (alpha > 128).mean() < 0.005:
        raise BackgroundError('หาตัววัตถุในภาพไม่เจอ ลองใช้ภาพที่เห็นวัตถุชัดและพื้นหลังเรียบ')
    return Image.fromarray(np.dstack([rgb, alpha]), 'RGBA'), how
