import locale
import os
import struct
import tempfile
import zlib

import numpy as np
import pybullet as p

def c_numbers():
    for loc in ("C", "C.UTF-8", "en_US.UTF-8"):
        try:
            locale.setlocale(locale.LC_NUMERIC, loc)
            return
        except locale.Error:
            continue


BLACK = "0.04 0.04 0.04 1"
MARK = "0.25 0.25 0.25 1"


def _write_png(path, img):
    h, w, _ = img.shape
    raw = b"".join(b"\x00" + img[r].tobytes() for r in range(h))

    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
                + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


def checker_texture():
    path = os.path.join(tempfile.gettempdir(), "ground_checker.png")
    img = np.zeros((128, 128, 3), np.uint8)
    c = (np.add.outer(np.arange(128) // 64, np.arange(128) // 64) % 2).astype(bool)
    img[c], img[~c] = (168, 174, 158), (122, 128, 112)
    _write_png(path, img)
    try:
        return p.loadTexture(path)
    except Exception:
        return -1


def floor_mesh(xs, ys, H, tex, stride=2, lift=0.0015):
    ii = np.arange(0, len(xs), stride)
    jj = np.arange(0, len(ys), stride)
    dx = float(xs[1] - xs[0]) * stride
    Hs = H[np.ix_(ii, jj)] + lift
    X, Y = np.meshgrid(np.asarray(xs)[ii], np.asarray(ys)[jj], indexing="ij")
    gx, gy = np.gradient(Hs, dx, dx)
    nrm = np.stack([-gx, -gy, np.ones_like(gx)], -1)
    nrm /= np.linalg.norm(nrm, axis=-1, keepdims=True)
    nr, nc = Hs.shape
    verts = np.stack([X, Y, Hs], -1).reshape(-1, 3)
    uvs = np.stack([X, Y], -1).reshape(-1, 2)
    idx = np.arange(nr * nc).reshape(nr, nc)
    a, b, c, d = idx[:-1, :-1].ravel(), idx[1:, :-1].ravel(), idx[:-1, 1:].ravel(), idx[1:, 1:].ravel()
    tris = np.concatenate([np.stack([a, b, c], -1), np.stack([b, d, c], -1)]).ravel()
    shape = p.createVisualShape(p.GEOM_MESH, vertices=verts.tolist(), indices=tris.tolist(),
                                normals=nrm.reshape(-1, 3).tolist(), uvs=uvs.tolist(),
                                rgbaColor=[1, 1, 1, 1], specularColor=[0.05, 0.05, 0.05])
    body = p.createMultiBody(0, -1, shape)
    if tex >= 0:
        p.changeVisualShape(body, -1, textureUniqueId=tex)
    return body
