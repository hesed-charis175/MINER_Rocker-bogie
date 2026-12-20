from dataclasses import dataclass

import numpy as np
import pybullet as p

G, CELL = 40, 0.4
HALF = G * CELL / 2
RES = 0.1
STEP = 0.5
ROCK = (0.42, 0.37, 0.32)


@dataclass
class CaveParams:
    mine: bool = False
    seed: int = 1
    density: float = 0.52
    tunnel_w: float = 2.0
    ceiling: float = 2.6
    branches: int = 12


def _noise(seed, X, Y, lo, hi, k=6):
    r = np.random.default_rng(seed)
    out = np.zeros_like(X, dtype=float)
    for _ in range(k):
        f, th, ph = r.uniform(lo, hi), r.uniform(0, 2 * np.pi), r.uniform(0, 2 * np.pi)
        out += np.sin(f * (X * np.cos(th) + Y * np.sin(th)) + ph)
    return out / np.sqrt(k / 2)


def _network(cp):
    rng = np.random.default_rng(cp.seed)
    w, lim = cp.tunnel_w, HALF - 1.2
    turn = 0.02 if cp.mine else 0.28
    segs = [(0.0, 0.0, 0.0, 0.0, 1.3 * w, 1.3 * w)]
    n = max(1, cp.branches)
    todo = []
    for i in range(n):
        h = rng.integers(4) * np.pi / 2 if cp.mine else 2 * np.pi * i / n + rng.uniform(-0.4, 0.4)
        todo.append((0.0, 0.0, float(h), int(rng.integers(7, 16))))
    while todo and len(segs) < 400:
        x, y, h, life = todo.pop()
        r = rng.uniform(0.45, 0.6) * w
        for _ in range(life):
            h += rng.normal(0, turn)
            nx, ny = x + STEP * np.cos(h), y + STEP * np.sin(h)
            if max(abs(nx), abs(ny)) > lim:
                break
            r2 = float(np.clip(r + rng.normal(0, 0.04 * w), 0.42 * w, 0.7 * w))
            segs.append((x, y, nx, ny, r, r2))
            x, y, r = nx, ny, r2
            if rng.random() < 0.07:
                side = rng.choice([-1, 1]) * (np.pi / 2 if cp.mine else rng.uniform(0.6, 1.3))
                todo.append((x, y, h + side, int(rng.integers(5, 12))))
        if rng.random() < (0.2 if cp.mine else 0.4):
            rc = rng.uniform(0.7, 1.1) * w
            segs.append((x, y, x, y, rc, rc))
    return np.array(segs, float)


def _field(net, seed, X, Y, blur=False):
    c = np.full(X.shape, -9.0)
    for ax, ay, bx, by, ra, rb in net:
        dx, dy = bx - ax, by - ay
        l2 = dx * dx + dy * dy
        t = np.clip(((X - ax) * dx + (Y - ay) * dy) / l2, 0, 1) if l2 > 0 else 0.0
        d = np.hypot(X - ax - t * dx, Y - ay - t * dy)
        c = np.maximum(c, ra + (rb - ra) * t - d)
    c = c + 0.18 * _noise(seed + 1, X, Y, 1.0, 3.0)
    if blur:
        for _ in range(2):
            q = np.pad(c, 1, mode="edge")
            c = (q[:-2, 1:-1] + q[2:, 1:-1] + q[1:-1, :-2] + q[1:-1, 2:] + 4 * q[1:-1, 1:-1]) / 8
    return np.minimum(c, HALF - 0.2 - np.maximum(abs(X), abs(Y)))


def _wall(net, seed):
    xc = -HALF + (np.arange(G) + 0.5) * CELL
    X, Y = np.meshgrid(xc, xc)
    return _field(net, seed, X, Y) < 0.45


def generate(cp):
    return _wall(_network(cp), cp.seed)


class Cave:
    def __init__(self):
        self.bodies = []
        self.wall = None

    @property
    def body(self):
        return self.bodies[0] if self.bodies else None

    def remove(self):
        for b in self.bodies:
            p.removeBody(b)
        self.bodies = []
        self.wall = None

    @staticmethod
    def paint(terrain):
        p.changeVisualShape(terrain.vis, -1, rgbaColor=list(ROCK) + [1.0], textureUniqueId=-1)

    def build(self, cp, terrain=None):
        self.remove()
        net = _network(cp)
        self.wall = _wall(net, cp.seed)

        n = int(round(2 * HALF / RES)) + 1
        xs = np.linspace(-HALF, HALF, n)
        X, Y = np.meshgrid(xs, xs, indexing="ij")
        c = _field(net, cp.seed, X, Y, blur=True)

        Rw = 0.35 * cp.tunnel_w
        t = np.clip(c / Rw, 0, 1)
        e = np.sqrt(1 - (1 - t) ** 2)
        H = cp.ceiling
        zm = 0.4 * H
        g = 0.0
        if terrain is not None:
            ix = np.clip(np.rint(X / terrain.CELL + (terrain.N - 1) / 2), 0, terrain.N - 1).astype(int)
            iy = np.clip(np.rint(Y / terrain.CELL + (terrain.N - 1) / 2), 0, terrain.N - 1).astype(int)
            g = terrain.Z[iy, ix]
        floor = g + zm * (1 - e)
        roof = g + zm + (H - zm) * e + 0.15 * _noise(cp.seed + 2, X, Y, 0.8, 2.5) * e

        def normals(z, sign):
            gx, gy = np.gradient(z, RES, RES)
            nrm = np.stack([-sign * gx, -sign * gy, sign * np.ones_like(gx)], -1)
            return (nrm / np.linalg.norm(nrm, axis=-1, keepdims=True)).reshape(-1, 3)

        V = np.concatenate([np.stack([X, Y, floor], -1).reshape(-1, 3),
                            np.stack([X, Y, roof], -1).reshape(-1, 3)])
        N = np.concatenate([normals(floor, 1), normals(roof, -1)])

        keep = (c[:-1, :-1] > 0) | (c[1:, :-1] > 0) | (c[:-1, 1:] > 0) | (c[1:, 1:] > 0)
        idx = np.arange(n * n).reshape(n, n)
        a, b, cc, d = (idx[:-1, :-1][keep], idx[1:, :-1][keep],
                       idx[:-1, 1:][keep], idx[1:, 1:][keep])
        off = n * n
        tris = np.concatenate([np.stack([a, b, cc], -1), np.stack([b, d, cc], -1),
                               np.stack([a + off, cc + off, b + off], -1),
                               np.stack([b + off, cc + off, d + off], -1)]).ravel()

        col = p.createCollisionShape(p.GEOM_MESH, vertices=V.tolist(), indices=tris.tolist(),
                                     flags=p.GEOM_FORCE_CONCAVE_TRIMESH)
        vis = p.createVisualShape(p.GEOM_MESH, vertices=V.tolist(), indices=tris.tolist(),
                                  normals=N.tolist(), rgbaColor=list(ROCK) + [1.0],
                                  specularColor=[0.05, 0.05, 0.05])
        body = p.createMultiBody(0, col, vis, [0, 0, 0])
        p.changeDynamics(body, -1, lateralFriction=0.8)
        self.bodies.append(body)
        if terrain is not None:
            self.paint(terrain)
