from dataclasses import dataclass

import numpy as np
import pybullet as p

from ground import checker_texture, floor_mesh


@dataclass
class TerrainParams:
    pitch_deg: float = 0.0
    roll_deg: float = 0.0
    roughness: float = 0.0
    bump_height: float = 0.0
    bump_radius: float = 0.25
    bump_density: float = 0.6
    seed: int = 1


class Terrain:
    N, CELL = 201, 0.08

    def __init__(self, params):
        self.body = None
        self.vis = None
        self.tex = None
        self.build(params)

    def build(self, tp):
        for b in (self.body, self.vis):
            if b is not None:
                p.removeBody(b)
        n, c = self.N, self.CELL
        rng = np.random.default_rng(tp.seed)
        axis = (np.arange(n) - (n - 1) / 2) * c
        X, Y = np.meshgrid(axis, axis)
        Z = X * np.tan(np.radians(tp.pitch_deg)) + Y * np.tan(np.radians(tp.roll_deg))
        detail = np.zeros_like(Z)
        if tp.roughness > 0:
            noise = rng.standard_normal(Z.shape)
            for ax in (0, 1):
                noise = (noise + np.roll(noise, 1, ax) + np.roll(noise, -1, ax)) / 3
            detail += tp.roughness * noise / noise.std()
        if tp.bump_height > 0:
            half = axis[-1]
            for bx, by in rng.uniform(-half, half, (int(tp.bump_density * (2 * half) ** 2), 2)):
                d = np.hypot(X - bx, Y - by) / tp.bump_radius
                m = d < 1
                detail[m] = np.maximum(detail[m], tp.bump_height * 0.5 * (1 + np.cos(np.pi * d[m])))
        detail *= np.clip((np.hypot(X, Y) - 0.6) / 0.6, 0, 1)
        self.Z = Z + detail
        shape = p.createCollisionShape(p.GEOM_HEIGHTFIELD, meshScale=[c, c, 1],
                                       heightfieldData=self.Z.ravel().tolist(),
                                       numHeightfieldRows=n, numHeightfieldColumns=n)
        mid = 0.5 * (self.Z.min() + self.Z.max())
        self.body = p.createMultiBody(0, shape, basePosition=[0, 0, mid])
        p.changeDynamics(self.body, -1, lateralFriction=1.0)
        p.changeVisualShape(self.body, -1, rgbaColor=[0, 0, 0, 0])
        if self.tex is None:
            self.tex = checker_texture()
        self.vis = floor_mesh(axis, axis, self.Z.T, self.tex)

    def height(self, x, y):
        half = (self.N - 1) / 2
        ix = int(np.clip(round(x / self.CELL + half), 0, self.N - 1))
        iy = int(np.clip(round(y / self.CELL + half), 0, self.N - 1))
        return float(self.Z[iy, ix])
