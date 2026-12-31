"""Child process that runs Instant Meshes once: remesh_worker.py input.npz output.npz"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'vendor'))
import pynanoinstantmeshes  # noqa: E402

with np.load(sys.argv[1]) as z:
    v, t, n = np.ascontiguousarray(z['v']), np.ascontiguousarray(z['t']), int(z['n'])
verts, faces = pynanoinstantmeshes.remesh(v, t, n, creaseAngle=35.0, smooth_iter=2, deterministic=True)
verts, faces = np.array(verts), np.array(faces)
if not len(faces) or not np.isfinite(verts).all():
    sys.exit(2)
np.savez(sys.argv[2], v=verts, q=faces)
