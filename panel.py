import pygame


def S(key, label, lo, hi, init, step=0.0):
    return ("s", key, label, lo, hi, init, step)


def T(key, label, init):
    return ("t", key, label, bool(init))


def H(text):
    return ("h", text)


class Panel:
    COL_W, ROW_H, PAD, TOP = 360, 46, 14, 66
    BG, FG, DIM, TRACK, ACC = (24, 26, 31), (230, 232, 238), (140, 146, 160), (58, 62, 72), (216, 178, 74)

    def __init__(self, title, columns, buttons=(), help="", col_w=None):
        if col_w:
            self.COL_W = col_w
        pygame.init()
        pygame.font.init()
        self.font = pygame.font.SysFont("dejavusans,arial,helvetica", 15)
        self.small = pygame.font.SysFont("dejavusans,arial,helvetica", 13)
        self.buttons, self.help = list(buttons), help
        self.values, self.items, self.brects = {}, [], []
        self.clicked, self.closed, self.drag = set(), False, None
        rows = max(len(c) for c in columns)
        self.w = len(columns) * self.COL_W + self.PAD
        body = self.TOP + rows * self.ROW_H
        self.h = body + (46 if self.buttons else 0) + (26 if help else 0) + 10
        for ci, col in enumerate(columns):
            for ri, it in enumerate(col):
                x, y, w = self.PAD + ci * self.COL_W, self.TOP + ri * self.ROW_H, self.COL_W - self.PAD
                if it[0] == "s":
                    _, key, label, lo, hi, init, step = it
                    self.values[key] = min(max(init, lo), hi)
                    self.items.append(dict(kind="s", key=key, label=label, lo=lo, hi=hi, step=step,
                                           x=x, y=y, w=w, track=pygame.Rect(x, y + 26, w, 8),
                                           hit=pygame.Rect(x - 6, y + 18, w + 12, 24)))
                elif it[0] == "h":
                    self.items.append(dict(kind="h", label=it[1], x=x, y=y, w=w))
                else:
                    _, key, label, init = it
                    self.values[key] = init
                    self.items.append(dict(kind="t", key=key, label=label, x=x, y=y, w=w,
                                           rect=pygame.Rect(x, y + 4, w, 26)))
        if self.buttons:
            bw = (self.w - 2 * self.PAD - 8 * (len(self.buttons) - 1)) // len(self.buttons)
            for i, (key, label) in enumerate(self.buttons):
                self.brects.append((key, label, pygame.Rect(self.PAD + i * (bw + 8), body + 4, bw, 34)))
        self.screen = pygame.display.set_mode((self.w, self.h))
        pygame.display.set_caption(title)

    def _set(self, it, mx):
        t = min(max((mx - it["track"].x) / it["track"].w, 0.0), 1.0)
        v = it["lo"] + t * (it["hi"] - it["lo"])
        if it["step"]:
            v = round(v / it["step"]) * it["step"]
        self.values[it["key"]] = min(max(v, it["lo"]), it["hi"])

    def update(self, status=""):
        self.clicked = set()
        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                self.closed = True
            elif e.type == pygame.MOUSEBUTTONDOWN and e.button == 1:
                for it in self.items:
                    if it["kind"] == "t" and it["rect"].collidepoint(e.pos):
                        self.values[it["key"]] = not self.values[it["key"]]
                    elif it["kind"] == "s" and it["hit"].collidepoint(e.pos):
                        self.drag = it
                        self._set(it, e.pos[0])
                for key, _, rect in self.brects:
                    if rect.collidepoint(e.pos):
                        self.clicked.add(key)
            elif e.type == pygame.MOUSEBUTTONUP and e.button == 1:
                self.drag = None
            elif e.type == pygame.MOUSEMOTION and self.drag is not None:
                self._set(self.drag, e.pos[0])
        self._draw(status)
        return self.values

    def _fmt(self, it):
        v = self.values[it["key"]]
        return f"{v:.0f}" if it["step"] >= 1 else f"{v:.3g}"

    def _draw(self, status):
        s = self.screen
        s.fill(self.BG)
        lines, cur = [], ""
        for part in [q.strip() for q in status.split("|") if q.strip()]:
            trial = part if not cur else cur + "  |  " + part
            if cur and self.small.size(trial)[0] > self.w - 2 * self.PAD:
                lines.append(cur)
                cur = part
            else:
                cur = trial
        if cur:
            lines.append(cur)
        for i, ln in enumerate(lines[:3]):
            s.blit(self.small.render(ln, True, self.ACC), (self.PAD, 8 + 18 * i))
        for it in self.items:
            if it["kind"] == "s":
                s.blit(self.font.render(it["label"], True, self.FG), (it["x"], it["y"]))
                val = self.font.render(self._fmt(it), True, self.ACC)
                s.blit(val, (it["x"] + it["w"] - val.get_width(), it["y"]))
                tr = it["track"]
                pygame.draw.rect(s, self.TRACK, tr, border_radius=4)
                t = (self.values[it["key"]] - it["lo"]) / (it["hi"] - it["lo"])
                pygame.draw.rect(s, self.ACC, (tr.x, tr.y, int(tr.w * t), tr.h), border_radius=4)
                pygame.draw.circle(s, self.FG, (tr.x + int(tr.w * t), tr.y + 4), 8)
            elif it["kind"] == "h":
                s.blit(self.font.render(it["label"].upper(), True, self.ACC), (it["x"], it["y"] + 6))
                pygame.draw.line(s, self.TRACK, (it["x"], it["y"] + 30), (it["x"] + it["w"], it["y"] + 30))
            else:
                r = it["rect"]
                box = pygame.Rect(r.x, r.y + 3, 20, 20)
                pygame.draw.rect(s, self.TRACK, box, border_radius=4)
                if self.values[it["key"]]:
                    pygame.draw.rect(s, self.ACC, box.inflate(-8, -8), border_radius=3)
                s.blit(self.font.render(it["label"], True, self.FG), (r.x + 30, r.y + 3))
        for _, label, rect in self.brects:
            hot = rect.collidepoint(pygame.mouse.get_pos())
            pygame.draw.rect(s, (74, 80, 94) if hot else (52, 56, 66), rect, border_radius=6)
            t = self.font.render(label, True, self.FG)
            s.blit(t, (rect.centerx - t.get_width() // 2, rect.centery - t.get_height() // 2))
        if self.help:
            s.blit(self.small.render(self.help, True, self.DIM), (self.PAD, self.h - 24))
        pygame.display.flip()
