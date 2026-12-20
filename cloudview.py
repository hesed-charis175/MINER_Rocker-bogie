import os
import queue
import time

import numpy as np
import pygame

CAP, SHOW, W, H = 2_000_000, 300_000, 960, 720
BG = (18, 20, 26)


def _lut():
    t = np.linspace(0, 1, 256)
    stops = np.array([0, 0.25, 0.5, 0.75, 1.0])
    cols = np.array([(46, 60, 210), (30, 170, 220), (60, 200, 90), (235, 210, 60), (235, 70, 50)], float)
    return np.stack([np.interp(t, stops, cols[:, i]) for i in range(3)], 1)


class Viewer:
    def __init__(self, save_dir):
        pygame.init()
        self.screen = pygame.display.set_mode((W, H))
        pygame.display.set_caption("Lidar point cloud")
        self.font = pygame.font.SysFont("dejavusans,arial,helvetica", 15)
        self.save_dir = save_dir
        self.cloud = np.zeros((CAP, 3), np.float32)
        self.n, self.head = 0, 0
        self.default_view()
        self.pose = None
        self.follow = True
        self.msg = "drag: orbit | right-drag: pan | wheel: zoom"
        self.alive = True
        self.drag = None
        self.buf = np.zeros((W, H, 3), np.uint8)
        self.lut = _lut()
        labels = [("save", "Save cloud (S)"), ("clear", "Clear (C)"), ("view", "Reset view (V)"), ("follow", "Follow rover (F)")]
        bw = (W - 50) // len(labels)
        self.buttons = [(k, t, pygame.Rect(10 + i * (bw + 10), H - 46, bw, 36)) for i, (k, t) in enumerate(labels)]

    def default_view(self):
        self.az, self.el, self.dist = np.radians(-60), np.radians(35), 12.0
        self.target = np.array([0.0, 0.0, 0.8])

    def add(self, pts):
        m = len(pts)
        if m >= CAP:
            pts, m = pts[-CAP:], CAP
        idx = (self.head + np.arange(m)) % CAP
        self.cloud[idx] = pts
        self.head = (self.head + m) % CAP
        self.n = min(self.n + m, CAP)

    def data(self):
        return self.cloud[:self.n] if self.n < CAP else self.cloud

    def handle(self, msg):
        if msg[0] == "pts":
            self.add(msg[1])
        elif msg[0] == "pose":
            self.pose = np.array(msg[1:4], float)
            self.yaw = msg[4]
        elif msg[0] == "clear":
            self.clear()

    def clear(self):
        self.n = self.head = 0
        self.msg = "cleared"

    def save(self):
        pts = self.data()
        if len(pts) == 0:
            self.msg = "nothing to save yet"
            return
        os.makedirs(self.save_dir, exist_ok=True)
        base = os.path.join(self.save_dir, "cloud_" + time.strftime("%Y%m%d_%H%M%S"))
        with open(base + ".ply", "w") as f:
            f.write("ply\nformat ascii 1.0\nelement vertex %d\nproperty float x\nproperty float y\n"
                    "property float z\nend_header\n" % len(pts))
            np.savetxt(f, pts, fmt="%.4f")
        np.savetxt(base + ".csv", pts, delimiter=",", header="x,y,z", comments="", fmt="%.4f")
        self.msg = "saved %d points: %s (.ply, .csv)" % (len(pts), os.path.basename(base))

    def camera(self):
        ce, se = np.cos(self.el), np.sin(self.el)
        eye = np.array([ce * np.cos(self.az), ce * np.sin(self.az), se])
        fwd = -eye
        right = np.cross(fwd, [0, 0, 1.0])
        right /= np.linalg.norm(right)
        return self.target + self.dist * eye, fwd, right, np.cross(right, fwd)

    def project(self, pts, cam, fwd, right, up):
        v = pts - cam
        zc = v @ fwd
        f = 0.9 * H
        z = np.maximum(zc, 1e-3)
        return W / 2 + f * (v @ right) / z, H / 2 - f * (v @ up) / z, zc

    def events(self):
        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                self.alive = False
            elif e.type == pygame.KEYDOWN:
                {pygame.K_s: self.save, pygame.K_c: self.clear, pygame.K_v: self.default_view,
                 pygame.K_f: self.toggle_follow}.get(e.key, lambda: None)()
            elif e.type == pygame.MOUSEBUTTONDOWN:
                if e.button in (1, 3):
                    hit = [k for k, _, r in self.buttons if r.collidepoint(e.pos)]
                    if hit and e.button == 1:
                        {"save": self.save, "clear": self.clear, "view": self.default_view,
                         "follow": self.toggle_follow}[hit[0]]()
                    else:
                        self.drag = e.button
                elif e.button == 4:
                    self.dist = max(1.0, self.dist * 0.9)
                elif e.button == 5:
                    self.dist = min(60.0, self.dist * 1.1)
            elif e.type == pygame.MOUSEWHEEL:
                self.dist = float(np.clip(self.dist * (0.9 if e.y > 0 else 1.1), 1.0, 60.0))
            elif e.type == pygame.MOUSEBUTTONUP:
                self.drag = None
            elif e.type == pygame.MOUSEMOTION and self.drag:
                dx, dy = e.rel
                if self.drag == 1:
                    self.az -= dx * 0.008
                    self.el = float(np.clip(self.el + dy * 0.008, -1.5, 1.5))
                else:
                    _, _, right, up = self.camera()
                    k = self.dist / (0.9 * H)
                    self.target = self.target - right * dx * k + up * dy * k
                    self.follow = False

    def toggle_follow(self):
        self.follow = not self.follow

    def render(self):
        if self.follow and self.pose is not None:
            self.target = self.pose + np.array([0, 0, 0.5])
        cam, fwd, right, up = self.camera()
        self.buf[:] = BG
        pts = self.data()
        pts = pts[::max(1, len(pts) // SHOW)]
        if len(pts):
            sx, sy, zc = self.project(pts, cam, fwd, right, up)
            ok = (zc > 0.2) & (sx > 0) & (sx < W - 2) & (sy > 0) & (sy < H - 2)
            pts, sx, sy, zc = pts[ok], sx[ok].astype(int), sy[ok].astype(int), zc[ok]
            order = np.argsort(-zc)
            pts, sx, sy, zc = pts[order], sx[order], sy[order], zc[order]
            col = self.lut[np.clip(((pts[:, 2] + 0.3) / 3.3 * 255).astype(int), 0, 255)]
            col = (col * np.clip(1.25 - zc / (self.dist * 3), 0.45, 1.0)[:, None]).astype(np.uint8)
            ox, oy = np.array([0, 1, 0, 1]), np.array([0, 0, 1, 1])
            self.buf[(sx[:, None] + ox).ravel(), (sy[:, None] + oy).ravel()] = np.repeat(col, 4, axis=0)
        pygame.surfarray.blit_array(self.screen, self.buf)
        o = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1.0]])
        sx, sy, zc = self.project(o, cam, fwd, right, up)
        for i, c in ((1, (230, 70, 70)), (2, (70, 220, 90)), (3, (80, 140, 255))):
            if zc[0] > 0.2 and zc[i] > 0.2:
                pygame.draw.line(self.screen, c, (sx[0], sy[0]), (sx[i], sy[i]), 2)
        if self.pose is not None:
            tip = self.pose + 0.7 * np.array([np.cos(self.yaw), np.sin(self.yaw), 0])
            sx, sy, zc = self.project(np.array([self.pose, tip]), cam, fwd, right, up)
            if zc.min() > 0.2:
                pygame.draw.line(self.screen, (255, 255, 255), (sx[0], sy[0]), (sx[1], sy[1]), 3)
                pygame.draw.circle(self.screen, (255, 255, 255), (int(sx[0]), int(sy[0])), 6, 2)
        top = "points: %d" % self.n + ("   follow: on" if self.follow else "   follow: off")
        self.screen.blit(self.font.render(top, True, (230, 232, 238)), (10, 8))
        self.screen.blit(self.font.render(self.msg, True, (216, 178, 74)), (10, 28))
        for k, t, r in self.buttons:
            on = k == "follow" and self.follow
            hot = r.collidepoint(pygame.mouse.get_pos())
            pygame.draw.rect(self.screen, (216, 178, 74) if on else (74, 80, 94) if hot else (52, 56, 66), r, border_radius=6)
            s = self.font.render(t, True, (20, 20, 24) if on else (230, 232, 238))
            self.screen.blit(s, (r.centerx - s.get_width() // 2, r.centery - s.get_height() // 2))
        pygame.display.flip()


def run(q, save_dir):
    v = Viewer(save_dir)
    clock = pygame.time.Clock()
    while v.alive:
        try:
            while True:
                v.handle(q.get_nowait())
        except queue.Empty:
            pass
        v.events()
        v.render()
        clock.tick(30)
    pygame.quit()
