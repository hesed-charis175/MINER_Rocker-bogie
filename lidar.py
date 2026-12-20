import numpy as np
import pybullet as p


class Lidar:
    MIN_R, MAX_R, NOISE, CHUNK = 0.15, 12.0, 0.01, 256

    def __init__(self, body, joints):
        self.body = body
        self.pan = joints["lidar_pan"]
        self.head = joints["lidar_head"]
        self.rng = np.random.default_rng(0)
        self.reset()

    def reset(self):
        self.prev = None
        self.acc = 0.0

    def command(self, spin_hz, pan_dps):
        p.setJointMotorControl2(self.body, self.head, p.VELOCITY_CONTROL,
                                targetVelocity=2 * np.pi * spin_hz, force=5.0)
        p.setJointMotorControl2(self.body, self.pan, p.VELOCITY_CONTROL,
                                targetVelocity=np.radians(pan_dps), force=5.0)

    def _state(self):
        pan = p.getLinkState(self.body, self.pan, computeForwardKinematics=1)
        head = p.getLinkState(self.body, self.head, computeForwardKinematics=1)
        return np.array(head[4]), np.array(pan[5]), p.getJointState(self.body, self.head)[0]

    def scan(self, dt, rate):
        empty = np.zeros((0, 3), np.float32)
        now = self._state()
        if self.prev is None:
            self.prev = now
            return empty
        (o0, q0, f0), (o1, q1, f1) = self.prev, now
        self.prev = now
        self.acc += rate * dt
        n = int(self.acc)
        self.acc -= n
        if n == 0:
            return empty
        if q0 @ q1 < 0:
            q1 = -q1
        df = (f1 - f0 + np.pi) % (2 * np.pi) - np.pi
        u = (np.arange(n) + 1) / n
        phi = f0 + df * u
        out = []
        for idx in np.array_split(np.arange(n), 4):
            if len(idx) == 0:
                continue
            uc = float(u[idx].mean())
            o = o0 + (o1 - o0) * uc
            q = q0 * (1 - uc) + q1 * uc
            q = q / np.linalg.norm(q)
            R = np.array(p.getMatrixFromQuaternion(q.tolist())).reshape(3, 3)
            local = np.stack([np.cos(phi[idx]), np.zeros(len(idx)), -np.sin(phi[idx])])
            d = (R @ local).T
            starts, ends = o + d * self.MIN_R, o + d * self.MAX_R
            hits = []
            for a in range(0, len(idx), self.CHUNK):
                hits += p.rayTestBatch(starts[a:a + self.CHUNK].tolist(), ends[a:a + self.CHUNK].tolist())
            for h, di in zip(hits, d):
                if h[0] >= 0 and h[0] != self.body:
                    rng = self.MIN_R + h[2] * (self.MAX_R - self.MIN_R) + self.rng.normal(0, self.NOISE)
                    out.append(o + di * rng)
        return np.array(out, np.float32).reshape(-1, 3)
