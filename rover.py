import argparse
import multiprocessing as mp
import os
import queue
import tempfile
import time

import numpy as np
import pybullet as p

import cloudview
from cave import Cave, CaveParams
from ground import BLACK, MARK, c_numbers
from lidar import Lidar
from panel import H, Panel, S, T
from terrain import Terrain, TerrainParams

DT = 0.002
V_MAX, TURN_MAX = 0.6, 0.8
R_WHEEL = 0.15
WHEEL_Z = -0.17
TRACK = 0.36
ARM_Y = 0.28
X_FRONT, X_MID, X_REAR, X_BOGIE, Z_BOGIE = 0.40, 0.0, -0.40, -0.20, -0.06
SIDES = (("l", 1), ("r", -1))
WHEELS = {f"{pos}{s}": (x, sign * TRACK)
          for s, sign in SIDES for pos, x in (("f", X_FRONT), ("m", X_MID), ("r", X_REAR))}
STEERED = [k for k in WHEELS if k[0] != "m"]


def urdf():
    def inertial(m, size, origin=(0, 0, 0)):
        x, y, z = size
        return (f'<inertial><origin xyz="{origin[0]} {origin[1]} {origin[2]}"/><mass value="{m}"/>'
                f'<inertia ixx="{m*(y*y+z*z)/12}" iyy="{m*(x*x+z*z)/12}" izz="{m*(x*x+y*y)/12}" '
                f'ixy="0" ixz="0" iyz="0"/></inertial>')

    def shape(tag, geo, xyz=(0, 0, 0), rpy=(0, 0, 0), colour=None):
        mat = (f'<material name="c{colour.replace(" ", "")}"><color rgba="{colour}"/></material>'
               if colour and tag == "visual" else "")
        return (f'<{tag}><origin xyz="{xyz[0]} {xyz[1]} {xyz[2]}" rpy="{rpy[0]} {rpy[1]} {rpy[2]}"/>'
                f'<geometry>{geo}</geometry>{mat}</{tag}>')

    def arm(a, b):
        dx, dz = b[0] - a[0], b[1] - a[1]
        return shape("visual", f'<box size="{np.hypot(dx, dz)} 0.03 0.03"/>',
                     ((a[0] + b[0]) / 2, 0, (a[1] + b[1]) / 2), (0, -np.arctan2(dz, dx), 0),
                     BLACK)

    def joint(name, parent, child, xyz, axis, lo=None, hi=None):
        kind = "continuous" if lo is None else "revolute"
        lim = "" if lo is None else f'<limit lower="{lo}" upper="{hi}" effort="100" velocity="20"/>'
        return (f'<joint name="{name}" type="{kind}"><parent link="{parent}"/><child link="{child}"/>'
                f'<origin xyz="{xyz[0]} {xyz[1]} {xyz[2]}"/><axis xyz="{axis}"/>{lim}</joint>')

    box = '<box size="0.50 0.40 0.14"/>'
    s = ('<robot name="rover"><link name="base">' + inertial(8.0, (0.50, 0.40, 0.14), (0, 0, 0.05))
         + shape("visual", box, (0, 0, 0.05), colour=BLACK)
         + shape("collision", box, (0, 0, 0.05)) + "</link>")

    s += ('<link name="lidar_pan">' + inertial(0.3, (0.08, 0.08, 0.08), (0, 0, 0.04))
          + shape("visual", '<cylinder radius="0.04" length="0.08"/>', (0, 0, 0.04), colour=BLACK) + "</link>")
    s += joint("lidar_pan", "base", "lidar_pan", (0, 0, 0.12), "0 0 1")
    s += ('<link name="lidar_head">' + inertial(0.15, (0.08, 0.05, 0.08))
          + shape("visual", '<cylinder radius="0.035" length="0.05"/>', rpy=(1.5708, 0, 0), colour=BLACK)
          + shape("visual", '<box size="0.03 0.052 0.02"/>', (0.04, 0, 0), colour=MARK) + "</link>")
    s += joint("lidar_head", "lidar_pan", "lidar_head", (0, 0, 0.10), "0 1 0")

    def wheel(key, parent, xyz):
        geo = f'<cylinder radius="{R_WHEEL}" length="0.08"/>'
        out = (f'<link name="wheel_{key}">' + inertial(0.6, (0.17, 0.08, 0.17))
               + shape("visual", geo, rpy=(1.5708, 0, 0), colour=BLACK)
               + shape("visual", '<box size="0.17 0.085 0.02"/>', colour=MARK)
               + shape("collision", geo, rpy=(1.5708, 0, 0)) + "</link>")
        if key in STEERED:
            out += (f'<link name="knuckle_{key}">' + inertial(0.2, (0.04, 0.04, 0.12))
                    + shape("visual", '<box size="0.04 0.04 0.06"/>', (0, 0, 0.13), colour=BLACK)
                    + "</link>")
            out += joint(f"steer_{key}", parent, f"knuckle_{key}", xyz, "0 0 1", -1.6, 1.6)
            out += joint(f"drive_{key}", f"knuckle_{key}", f"wheel_{key}", (0, 0, 0), "0 1 0")
        else:
            out += joint(f"drive_{key}", parent, f"wheel_{key}", xyz, "0 1 0")
        return out

    for side, sign in SIDES:
        dy = sign * (TRACK - ARM_Y)
        s += (f'<link name="rocker_{side}">' + inertial(0.8, (0.6, 0.03, 0.06))
              + arm((0, 0), (X_FRONT, WHEEL_Z + 0.16)) + arm((0, 0), (X_BOGIE, Z_BOGIE)) + "</link>")
        s += joint(f"rocker_{side}", "base", f"rocker_{side}", (0, sign * ARM_Y, 0), "0 1 0", -0.7, 0.7)
        s += (f'<link name="bogie_{side}">' + inertial(0.5, (0.4, 0.03, 0.05))
              + arm((0, 0), (X_MID - X_BOGIE, -0.03)) + arm((0, 0), (X_REAR - X_BOGIE, -0.01)) + "</link>")
        s += joint(f"bogie_{side}", f"rocker_{side}", f"bogie_{side}", (X_BOGIE, 0, Z_BOGIE), "0 1 0", -0.8, 0.8)
        s += wheel(f"f{side}", f"rocker_{side}", (X_FRONT, dy, WHEEL_Z))
        s += wheel(f"m{side}", f"bogie_{side}", (X_MID - X_BOGIE, dy, WHEEL_Z - Z_BOGIE))
        s += wheel(f"r{side}", f"bogie_{side}", (X_REAR - X_BOGIE, dy, WHEEL_Z - Z_BOGIE))
    return ('<?xml version="1.0"?>' + s + "</robot>").replace("><", ">\n<")


class Rover:
    def __init__(self):
        fd, path = tempfile.mkstemp(suffix=".urdf")
        with os.fdopen(fd, "w") as f:
            f.write(urdf())
        c_numbers()
        try:
            self.id = p.loadURDF(path, [0, 0, 1], flags=p.URDF_USE_INERTIA_FROM_FILE)
        except p.error as e:
            raise RuntimeError(f"PyBullet could not load the rover URDF ({e}); file kept at {path}") from e
        os.remove(path)
        self.j = {p.getJointInfo(self.id, i)[1].decode(): i for i in range(p.getNumJoints(self.id))}
        for name, i in self.j.items():
            if name.startswith(("rocker", "bogie")):
                p.setJointMotorControl2(self.id, i, p.VELOCITY_CONTROL, force=0.05)
            if name.startswith("drive"):
                p.changeDynamics(self.id, i, lateralFriction=1.3, rollingFriction=0.002)

    def reset(self, ground):
        p.resetBasePositionAndOrientation(self.id, [0, 0, ground + R_WHEEL - WHEEL_Z + 0.02], [0, 0, 0, 1])
        p.resetBaseVelocity(self.id, [0, 0, 0], [0, 0, 0])
        for i in self.j.values():
            p.resetJointState(self.id, i, 0, 0)

    def differential(self):
        l, r = (p.getJointState(self.id, self.j[f"rocker_{s}"]) for s in "lr")
        torque = -300 * (l[0] + r[0]) - 6 * (l[1] + r[1])
        for s in "lr":
            p.setJointMotorControl2(self.id, self.j[f"rocker_{s}"], p.TORQUE_CONTROL, force=torque)

    def steer_angle(self, key):
        return p.getJointState(self.id, self.j[f"steer_{key}"])[0]

    def command(self, targets):
        for key, (angle, speed) in targets.items():
            if key in STEERED:
                p.setJointMotorControl2(self.id, self.j[f"steer_{key}"], p.POSITION_CONTROL,
                                        targetPosition=angle, force=8.0, maxVelocity=2.5)
            p.setJointMotorControl2(self.id, self.j[f"drive_{key}"], p.VELOCITY_CONTROL,
                                    targetVelocity=speed / R_WHEEL, force=8.0)


class Controller:

    def __init__(self, heading_hold=True):
        self.heading_hold = heading_hold
        self.reset()

    def reset(self):
        self.v = self.w = 0.0
        self.heading_error = 0.0
        self.angles = {k: 0.0 for k in WHEELS}

    def step(self, v_cmd, w_cmd, gyro_z, measured_angles):
        self.v += np.clip(v_cmd - self.v, -0.8 * DT, 0.8 * DT)
        self.w += np.clip(w_cmd - self.w, -1.6 * DT, 1.6 * DT)
        w = self.w
        if self.heading_hold and w_cmd == 0 and abs(self.v) > 0.05 and abs(w) < 1e-3:
            self.heading_error = float(np.clip(self.heading_error - gyro_z * DT, -0.3, 0.3))
            w = 1.5 * self.heading_error * np.sign(abs(self.v))
        else:
            self.heading_error = 0.0

        targets, misalignment = {}, 0.0
        for key, (x, y) in WHEELS.items():
            vx, vy = self.v - w * y, w * x
            speed = np.hypot(vx, vy)
            if key in STEERED:
                if speed > 0.01:
                    angle = np.arctan2(vy, vx)
                    if abs(angle) > np.pi / 2:
                        angle -= np.sign(angle) * np.pi
                        speed = -speed
                    self.angles[key] = angle
                else:
                    speed = 0.0
                misalignment = max(misalignment, abs(self.angles[key] - measured_angles[key]))
            else:
                speed = vx
            targets[key] = (self.angles[key], speed)
        scale = float(np.clip(1.0 - (misalignment - 0.08) / 0.4, 0.0, 1.0))
        return {k: (a, s * scale) for k, (a, s) in targets.items()}


class Sim:
    def __init__(self, tp, gui=False, heading_hold=True):
        p.connect(p.GUI if gui else p.DIRECT)
        p.setGravity(0, 0, -9.81)
        p.setTimeStep(DT)
        self.terrain = Terrain(tp)
        self.rover = Rover()
        self.ctrl = Controller(heading_hold)
        self.rng = np.random.default_rng(0)
        self.reset()

    def reset(self):
        self.rover.reset(max(self.terrain.height(x, y) for x, y in WHEELS.values()))
        self.ctrl.reset()

    def step(self, v_cmd, w_cmd):
        quat = p.getBasePositionAndOrientation(self.rover.id)[1]
        R = np.array(p.getMatrixFromQuaternion(quat)).reshape(3, 3)
        gyro_z = float(R[:, 2] @ p.getBaseVelocity(self.rover.id)[1]) + 0.005 * self.rng.standard_normal()
        angles = {k: self.rover.steer_angle(k) for k in STEERED}
        self.rover.command(self.ctrl.step(v_cmd, w_cmd, gyro_z, angles))
        self.rover.differential()
        p.stepSimulation()

    def truth(self):
        pos, quat = p.getBasePositionAndOrientation(self.rover.id)
        roll, pitch, yaw = p.getEulerFromQuaternion(quat)
        vel = p.getBaseVelocity(self.rover.id)[0]
        return np.array(pos), pitch, roll, yaw, vel[0] * np.cos(yaw) + vel[1] * np.sin(yaw)

    def wheels_touching(self):
        links = {self.rover.j[f"drive_{k}"] for k in WHEELS}
        return len({c[3] for c in p.getContactPoints(self.rover.id, self.terrain.body)} & links)


SCAN_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "scans")
TERRAIN_KEYS = ("pitch_deg", "roll_deg", "roughness", "bump_height", "bump_radius", "bump_density", "seed")


def run_gui(tp):
    sim = Sim(tp, gui=True)
    for flag in (p.COV_ENABLE_GUI, p.COV_ENABLE_RGB_BUFFER_PREVIEW, p.COV_ENABLE_DEPTH_BUFFER_PREVIEW,
                 p.COV_ENABLE_SEGMENTATION_MARK_PREVIEW):
        p.configureDebugVisualizer(flag, 0)
    p.configureDebugVisualizer(p.COV_ENABLE_SHADOWS, 1)
    p.configureDebugVisualizer(p.COV_ENABLE_KEYBOARD_SHORTCUTS, 0)
    p.resetDebugVisualizerCamera(2.6, 250, -22, [0.0, 0.0, 0.45])
    cave = Cave()
    cave_cp = [None]
    lidar = Lidar(sim.rover.id, sim.rover.j)
    ctx = mp.get_context("spawn")
    cloud_q = ctx.Queue(maxsize=400)
    viewer = ctx.Process(target=cloudview.run, args=(cloud_q, SCAN_DIR), daemon=True)
    viewer.start()
    panel = Panel("Rocker-bogie: terrain, cave, lidar", [
        [H("Floor terrain"),
         S("pitch_deg", "incline pitch [deg]", -25, 25, tp.pitch_deg, 0.5),
         S("roll_deg", "incline roll [deg]", -25, 25, tp.roll_deg, 0.5),
         S("roughness", "roughness RMS [m]", 0, 0.05, tp.roughness, 0.001),
         S("bump_height", "bump height [m]", 0, 0.18, tp.bump_height, 0.005),
         S("bump_radius", "bump radius [m]", 0.1, 0.8, tp.bump_radius, 0.05),
         S("bump_density", "bumps per m^2", 0, 2.0, tp.bump_density, 0.05),
         S("seed", "terrain seed", 0, 50, tp.seed, 1)],
        [H("Cave / mine generator"),
         T("cave_on", "cave enabled (flattens incline)", True),
         T("mine", "straight mine tunnels instead of cave", False),
         S("cave_seed", "layout seed", 0, 99, 1, 1),
         S("tunnel_w", "tunnel width [m]", 1.6, 3.2, 2.0, 0.2),
         S("branches", "tunnel branches", 4, 30, 12, 1),
         S("ceiling", "ceiling height [m]", 1.5, 4.0, 2.6, 0.1)],
        [H("2D lidar on stepper"),
         T("lidar_on", "lidar scanning", True),
         S("spin", "scan spin rate [Hz]", 1, 20, 10, 0.5),
         S("pan", "stepper pan rate [deg/s]", -180, 180, 20, 1),
         S("rate", "sample rate [pts/s]", 1000, 20000, 8000, 500)],
    ], buttons=[("build", "Rebuild terrain"), ("cave", "Generate cave / mine"),
                ("reset", "Reset rover"), ("clear", "Clear cloud")],
        help="3D view:  W/S drive   A/D turn   Space stop   R reset", col_w=330)
    total = 0

    def send(msg):
        if viewer.is_alive():
            try:
                cloud_q.put_nowait(msg)
            except queue.Full:
                pass

    def rebuild(world):
        v = panel.values
        args = {k: v[k] for k in TERRAIN_KEYS}
        args["seed"] = int(args["seed"])
        if (v["cave_on"] if world else cave.body is not None):
            args["pitch_deg"] = args["roll_deg"] = 0.0
        sim.terrain.build(TerrainParams(**args))
        if world:
            if v["cave_on"]:
                cave_cp[0] = CaveParams(mine=bool(v["mine"]), seed=int(v["cave_seed"]),
                                        tunnel_w=v["tunnel_w"], ceiling=v["ceiling"], branches=int(v["branches"]))
            else:
                cave_cp[0] = None
                cave.remove()
        if cave_cp[0] is not None:
            cave.build(cave_cp[0], sim.terrain)
        sim.reset()
        lidar.reset()
        send(("clear",))

    rebuild(True)
    msg = ""

    def down(keys, ch):
        return bool(keys.get(ord(ch), 0) & p.KEY_IS_DOWN)

    while p.isConnected() and not panel.closed:
        start = time.time()
        v = panel.update(msg)
        keys = p.getKeyboardEvents()
        v_cmd = V_MAX * (down(keys, "w") - down(keys, "s"))
        w_cmd = TURN_MAX * (down(keys, "a") - down(keys, "d"))
        if down(keys, " "):
            v_cmd = w_cmd = 0.0
        if "build" in panel.clicked:
            rebuild(False)
            total = 0
        if "cave" in panel.clicked:
            rebuild(True)
            total = 0
        if "clear" in panel.clicked:
            send(("clear",))
            total = 0
        if "reset" in panel.clicked or keys.get(ord("r"), 0) & p.KEY_WAS_TRIGGERED:
            sim.reset()
            lidar.reset()
        if v["lidar_on"]:
            lidar.command(v["spin"], v["pan"])
        else:
            lidar.command(0.0, 0.0)
            lidar.reset()
        for _ in range(10):
            sim.step(v_cmd, w_cmd)
        pos, pitch, roll, yaw, speed = sim.truth()
        if np.max(np.abs(pos[:2])) > 7.3 or max(abs(pitch), abs(roll)) > 1.2:
            sim.reset()
            lidar.reset()
        if v["lidar_on"]:
            pts = lidar.scan(10 * DT, v["rate"])
            if len(pts):
                total += len(pts)
                send(("pts", pts))
        send(("pose", pos[0], pos[1], pos[2], yaw))
        cam = p.getDebugVisualizerCamera()
        p.resetDebugVisualizerCamera(cam[10], cam[8], cam[9], pos.tolist())
        msg = (f"v {speed:+.2f} m/s | pitch {np.degrees(pitch):+.1f} deg | roll {np.degrees(roll):+.1f} deg | "
               f"wheels on ground {sim.wheels_touching()}/6 | scanned {total} pts")
        time.sleep(max(0.0, 0.02 - (time.time() - start)))
    if viewer.is_alive():
        viewer.terminate()


def measure(tp, v=0.4, w=0.0, seconds=10.0, step_height=0.0, heading_hold=True):
    sim = Sim(tp, heading_hold=heading_hold)
    if step_height:
        shape = p.createCollisionShape(p.GEOM_BOX, halfExtents=[1.5, 2, step_height / 2])
        p.createMultiBody(0, shape, basePosition=[2.5, 0, step_height / 2])
    log, tipped = [], False
    start = sim.truth()[0]
    for k in range(int(seconds / DT)):
        sim.step(v, w)
        if k % 25 == 0:
            pos, pitch, roll, yaw, speed = sim.truth()
            tipped |= max(abs(pitch), abs(roll)) > 1.0
            if k * DT > 2:
                contacts = {c[3] for c in p.getContactPoints(sim.rover.id)}
                n = len(contacts & {sim.rover.j[f"drive_{key}"] for key in WHEELS})
                log.append((speed, p.getBaseVelocity(sim.rover.id)[1][2], n, np.degrees(pitch), np.degrees(roll)))
    pos, _, _, yaw, _ = sim.truth()
    diff = sum(p.getJointState(sim.rover.id, sim.rover.j[f"rocker_{s}"])[0] for s in "lr")
    p.disconnect()
    a = np.array(log)
    return (f"speed {a[:,0].mean():+.2f} | turn {a[:,1].mean():+.2f} | wheels down {a[:,2].mean():.1f} | "
            f"max tilt p {np.abs(a[:,3]).max():4.1f} r {np.abs(a[:,4]).max():4.1f} | "
            f"x {pos[0]-start[0]:+.2f} y {pos[1]-start[1]:+.2f} heading {np.degrees(yaw):+6.1f} deg | "
            f"diff err {np.degrees(diff):+.2f}" + (" | TIPPED" if tipped else ""))


def test():
    flat = TerrainParams()
    rough = TerrainParams(10, 6, 0.01, 0.08)
    cross = TerrainParams(0, 12, 0.01, 0.06)
    cases = [("flat, forward", flat, {}), ("flat, reverse", flat, {"v": -0.4}),
             ("flat, turn on spot", flat, {"v": 0, "w": 0.6}), ("flat, arc right", flat, {"w": -0.5}),
             ("slope + 8 cm bumps", rough, {}), ("slope + 8 cm bumps, turn", rough, {"v": 0.2, "w": 0.6}),
             ("cross slope, gyro hold", cross, {}), ("cross slope, no gyro", cross, {"heading_hold": False}),
             ("20 deg climb", TerrainParams(20), {}), ("parked on 20 deg", TerrainParams(20), {"v": 0}),
             *[(f"ledge {int(h*100)} cm", flat, {"step_height": h, "seconds": 16.0}) for h in (0.06, 0.10, 0.12)]]
    for name, tp, kw in cases:
        print(f"{name:26s} {measure(tp, **kw)}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true")
    if ap.parse_args().test:
        test()
    else:
        run_gui(TerrainParams(0, 0, 0.0, 0.08))
