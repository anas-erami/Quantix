"""Software 3D renderer (numba rasterizer) for the 'Two boys drifted' reel.
Usage: render.py OUT.mp4            -> full render 1080x1920 @30fps (video only)
       render.py --frame T OUT.png  -> single still at time T seconds (for QA)
"""
import json, math, sys, subprocess, re
import numpy as np, numba as nb
from PIL import Image, ImageDraw, ImageFont
import arabic_reshaper
from bidi.algorithm import get_display
import imageio_ffmpeg

W, H = 1080, 1920
FPS = 30
FOVY = math.radians(55)
ASPECT = W / H
TH = math.tan(FOVY / 2)
SKY_DS = 4  # sky computed at 1/4 resolution then upscaled
FOG = 230.0
PLAN = json.load(open("video/build/plan.json"))
TOTAL = PLAN["total"]


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# ---------------------------------------------------------------- moods
MOODS = {
    "N": dict(amb=(0.11, 0.14, 0.23), L=(-0.5, 0.7, 0.4), Lc=(0.42, 0.5, 0.7), top=(0.01, 0.02, 0.07), hor=(0.07, 0.10, 0.20), sun=0.0, moon=1.0),
    "D": dict(amb=(0.42, 0.48, 0.55), L=(-0.3, 0.9, 0.4), Lc=(1.0, 0.96, 0.88), top=(0.20, 0.46, 0.9), hor=(0.70, 0.85, 0.97), sun=1.0, moon=0.0),
    "S": dict(amb=(0.42, 0.30, 0.34), L=(-0.85, 0.22, 0.45), Lc=(1.0, 0.52, 0.27), top=(0.18, 0.16, 0.38), hor=(0.98, 0.52, 0.30), sun=0.6, moon=0.0),
    "A": dict(amb=(0.28, 0.26, 0.38), L=(0.7, 0.2, 0.6), Lc=(0.95, 0.62, 0.5), top=(0.16, 0.22, 0.44), hor=(0.92, 0.6, 0.5), sun=0.3, moon=0.2),
}
KEY = [(0, "N"), (6, "N"), (8, "D"), (40, "D"), (86, "D"), (92, "S"), (100, "S"), (112, "N"),
       (232, "N"), (240, "A"), (256, "D"), (290, "D"), (300, "N")]
FIELDS = ["amb", "L", "Lc", "top", "hor", "sun", "moon"]


def mood(t):
    for i in range(len(KEY) - 1):
        t0, m0 = KEY[i]
        t1, m1 = KEY[i + 1]
        if t0 <= t <= t1:
            a = (t - t0) / (t1 - t0)
            a = a * a * (3 - 2 * a)
            out = {}
            for f in FIELDS:
                v0 = np.array(MOODS[m0][f], float) if f not in ("sun", "moon") else np.array([MOODS[m0][f]])
                v1 = np.array(MOODS[m1][f], float) if f not in ("sun", "moon") else np.array([MOODS[m1][f]])
                out[f] = v0 + (v1 - v0) * a
            out["L"] = unit(out["L"])
            return out
    m = MOODS[KEY[-1][1]]
    return {k: np.array(v, float) if isinstance(v, tuple) else np.array([v], float) for k, v in m.items()}


# ---------------------------------------------------------------- geometry helpers
def box(c, s):
    c = np.array(c, float); s = np.array(s, float) / 2
    v = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float) * s + c
    # indices: 0..7 with bit pattern x,y,z
    f = [(0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5), (0, 4, 5), (0, 5, 1),
         (2, 3, 7), (2, 7, 6), (0, 2, 6), (0, 6, 4), (1, 5, 7), (1, 7, 3)]
    return v, np.array(f)


def icosphere(r=1.0, sub=1):
    t = (1 + 5 ** 0.5) / 2
    v = [(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t), (0, -1, -t), (0, 1, -t), (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)]
    f = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8),
         (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)]
    v = [np.array(x, float) / np.linalg.norm(x) for x in v]
    for _ in range(sub):
        cache = {}; nv = list(v); nf = []

        def mid(a, b):
            k = (min(a, b), max(a, b))
            if k not in cache:
                p = (nv[a] + nv[b]) / 2
                nv.append(p / np.linalg.norm(p)); cache[k] = len(nv) - 1
            return cache[k]
        for a, b, c in f:
            ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
            nf += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
        v, f = nv, nf
    return np.array(v) * r, np.array(f)


def merge(parts):
    """parts: list of (verts, faces, color) -> (verts, faces, facecolors)"""
    V, F, C, off = [], [], [], 0
    for v, f, c in parts:
        V.append(v); F.append(np.asarray(f) + off)
        C.append(np.tile(np.array(c, float), (len(f), 1)))
        off += len(v)
    return np.vstack(V), np.vstack(F), np.vstack(C)


def skiff_mesh():
    A = np.array([-0.9, 0.5, -2.5]); B = np.array([0.9, 0.5, -2.5]); C = np.array([0.9, 0.5, 1.6])
    D = np.array([0, 0.5, 2.7]); E = np.array([-0.9, 0.5, 1.6])
    a = np.array([-0.4, 0, -2.3]); b = np.array([0.4, 0, -2.3]); c = np.array([0.4, 0, 1.5])
    d = np.array([0, 0, 2.3]); e = np.array([-0.4, 0, 1.5])
    hv = np.array([A, B, C, D, E, a, b, c, d, e])
    hf = [(0, 1, 2), (0, 2, 3), (0, 3, 4), (0, 6, 1), (0, 5, 6), (1, 6, 7), (1, 7, 2), (2, 7, 8), (2, 8, 3),
          (3, 8, 9), (3, 9, 4), (4, 9, 5), (4, 5, 0), (5, 6, 7), (5, 7, 8), (5, 8, 9)]
    hf = np.array(hf)
    parts = [(hv, hf, (0.92, 0.42, 0.12))]
    # seats (dark), outboard motor, anchor line, boys
    sv_, sf_ = box((0, 0.42, -0.9), (1.5, 0.08, 0.5))
    parts.append((sv_, sf_, (0.25, 0.2, 0.15)))
    parts.append((box((0, 0.2, -2.8), (0.35, 1.0, 0.35))[0], box((0, 0.2, -2.8), (0.35, 1.0, 0.35))[1], (0.15, 0.15, 0.17)))
    parts.append((box((0.3, 1.0, 2.1), (0.05, 1.6, 0.05))[0], box((0.3, 1.0, 2.1), (0.05, 1.6, 0.05))[1], (0.85, 0.85, 0.85)))
    # boys sitting
    for pos, shirt in [((-0.35, 0.95, 0.0), (0.95, 0.25, 0.2)), ((0.35, 0.95, -0.9), (0.95, 0.95, 0.9))]:
        bv, bf = box(pos, (0.42, 0.55, 0.3))
        parts.append((bv, bf, shirt))
        hv2, hf2 = icosphere(0.15, 1)
        parts.append((hv2 + np.array(pos) + np.array([0, 0.42, 0]), hf2, (0.62, 0.42, 0.3)))
    return merge(parts)


def sail_mesh():
    parts = []
    hv = np.array([[-0.9, 0.3, -1.4], [0.9, 0.3, -1.4], [0.9, 0.3, 1.2], [0, 0.3, 2.0], [-0.9, 0.3, 1.2],
                   [-0.5, -0.2, -1.1], [0.5, -0.2, -1.1], [0.5, -0.2, 0.9], [0, -0.2, 1.5], [-0.5, -0.2, 0.9]])
    hf = np.array([(0, 1, 2), (0, 2, 3), (0, 3, 4), (0, 6, 1), (0, 5, 6), (1, 6, 7), (1, 7, 2), (2, 7, 8), (2, 8, 3),
                   (3, 8, 9), (3, 9, 4), (4, 9, 5), (4, 5, 0), (5, 6, 7), (5, 7, 8), (5, 8, 9)])
    parts.append((hv, hf, (0.95, 0.95, 0.9)))
    parts.append((box((0, 1.6, 0.0), (0.12, 3.4, 0.12))[0], box((0, 1.6, 0.0), (0.12, 3.4, 0.12))[1], (0.5, 0.45, 0.4)))
    sv = np.array([[0, 3.2, 0.1], [0, 0.6, 0.1], [0, 1.9, 1.7]], float)
    parts.append((sv, np.array([(0, 1, 2)]), (1.0, 0.98, 0.92)))
    parts.append((box((0, 0.45, -1.2), (0.3, 0.3, 0.3))[0], box((0, 0.45, -1.2), (0.3, 0.3, 0.3))[1], (0.2, 0.25, 0.4)))
    for pos, shirt in [((-0.3, 0.6, 0.0), (0.2, 0.3, 0.8)), ((0.3, 0.6, 0.2), (1.0, 0.85, 0.2))]:
        bv, bf = box(pos, (0.35, 0.5, 0.28))
        parts.append((bv, bf, shirt))
        hv2, hf2 = icosphere(0.13, 1)
        parts.append((hv2 + np.array(pos) + np.array([0, 0.37, 0]), hf2, (0.55, 0.38, 0.28)))
    return merge(parts)


def cargo_mesh():
    parts = [box((0, 3.0, 0), (60, 6, 12))]
    parts.append(box((0, 8.5, -20), (9, 6, 9)))
    parts.append(box((0, 14, -20), (5, 3, 5)))
    v = [parts[0][0], parts[1][0], parts[2][0]]
    mv, mf, mc = merge([(parts[0][0], parts[0][1], (0.12, 0.13, 0.16)), (parts[1][0], parts[1][1], (0.85, 0.85, 0.82)),
                        (parts[2][0], parts[2][1], (0.85, 0.85, 0.82))])
    # window lights: emissive small boxes along side
    lights = []
    for i in range(-5, 6):
        lv, lf = box((i * 5.0, 5.5, -6.05), (1.8, 0.8, 0.1))
        lights.append((lv, lf, (1.0, 0.85, 0.5)))
    lv, lf, lc = merge(lights)
    o = len(mv)
    return np.vstack([mv, lv]), np.vstack([mf, lf + o]), np.vstack([mc, lc]), np.concatenate([np.zeros(len(mf)), np.ones(len(lf))])


def cg_mesh():
    hv = np.array([[-1.6, 0.6, -3.5], [1.6, 0.6, -3.5], [1.6, 0.6, 2.2], [0, 0.6, 3.9], [-1.6, 0.6, 2.2],
                   [-1.1, 0, -3.2], [1.1, 0, -3.2], [1.1, 0, 1.9], [0, 0, 2.9], [-1.1, 0, 1.9]])
    hf = np.array([(0, 1, 2), (0, 2, 3), (0, 3, 4), (0, 6, 1), (0, 5, 6), (1, 6, 7), (1, 7, 2), (2, 7, 8), (2, 8, 3),
                   (3, 8, 9), (3, 9, 4), (4, 9, 5), (4, 5, 0), (5, 6, 7), (5, 7, 8), (5, 8, 9)])
    parts = [(hv, hf, (0.96, 0.96, 0.95))]
    parts.append(box((0, 1.5, -0.4), (2.0, 1.5, 2.2)) + ((0.92, 0.93, 0.95),))
    parts.append(box((0, 0.9, -1.5), (1.7, 0.2, 0.1)) + ((0.9, 0.2, 0.15),))
    parts.append(box((0, 2.6, -0.4), (0.12, 2.0, 0.12)) + ((0.6, 0.6, 0.6),))
    light = box((0, 3.7, -0.4), (0.5, 0.3, 0.3)) + ((1.0, 0.5, 0.2),)
    v, f, c = merge(parts)
    return v, f, c, light


def wave_h(x, z, t):
    h = 0.0
    for A, dx, dz, k, w in WAVES:
        h = h + A * np.sin(k * (dx * x + dz * z) - w * t)
    return h


def wave_grad(x, z, t):
    gx = 0.0; gz = 0.0
    for A, dx, dz, k, w in WAVES:
        c = np.cos(k * (dx * x + dz * z) - w * t)
        gx = gx + A * k * dx * c; gz = gz + A * k * dz * c
    return gx, gz


WAVES = []
for A, dx, dz, k, w in [(0.20, 1.0, 0.3, 0.35, 1.1), (0.13, -0.4, 1.0, 0.5, 1.6), (0.05, 0.7, 0.7, 1.3, 2.8)]:
    n = math.hypot(dx, dz)
    WAVES.append((A, dx / n, dz / n, k, w))

# ---------------------------------------------------------------- scene objects
SKIFF = skiff_mesh()
SAIL = sail_mesh()
CARGO = cargo_mesh()
CG = cg_mesh()
SWIM = icosphere(0.2, 1)
ANCH = None


def rot_apply(v, yaw, roll, pitch=0.0):
    c, s = math.cos(yaw), math.sin(yaw)
    x = c * v[:, 0] + s * v[:, 2]
    z = -s * v[:, 0] + c * v[:, 2]
    y = v[:, 1]
    cr, sr = math.cos(roll), math.sin(roll)
    x2 = cr * x - sr * y
    y2 = sr * x + cr * y
    return np.stack([x2, y2, z], 1)


def boat_state(t):
    """skiff position/yaw/roll, time in seconds"""
    b = PLAN["windows"][1][0]
    if t < b:
        p = np.array([0.0, 0.3, 0.6]); yaw = 0.0
    else:
        dt = t - b
        p = np.array([2.5 * math.sin(0.08 * dt) * min(1, dt / 6), 0.0, 0.6 + 0.9 * dt])
        yaw = 0.05 * math.sin(0.08 * dt)
    # surface height bobbing
    y = wave_h(p[0], p[2], t) * 0.8 + 0.1 if t >= b else p[1]
    roll = 0.06 * math.sin(1.3 * t) if t >= b else 0.0
    p = np.array([p[0], y, p[2]])
    return p, yaw, roll


def sail_state(t):
    c = PLAN["windows"][2][0]
    bp, _, _ = boat_state(t)
    if t < c:
        pos = np.array([-70.0, 0.0, bp[2] + 60.0]); yaw = 0.0
    elif t < c + 18:
        a = (t - c) / 18.0; a = a * a * (3 - 2 * a)
        start = np.array([-70.0, 0, bp[2] + 60.0]); end = np.array([bp[0] - 5.0, 0, bp[2] + 8.0])
        pos = start + (end - start) * a; yaw = -0.6 * (1 - a) + math.pi * 0 + 0.0
    elif t < c + 30:
        pos = np.array([bp[0] - 5.0, 0, bp[2] + 8.0]); yaw = 0.0
    else:
        d = (t - c - 30)
        pos = np.array([bp[0] - 5.0 + 6 * d, 0, bp[2] + 8.0 + 4 * d]); yaw = 0.3
    pos[1] = wave_h(pos[0], pos[2], t) * 0.8 + 0.1
    return pos, yaw, 0.05 * math.sin(1.5 * t + 1)


def cargo_state(t):
    m = PLAN["windows"][3][0]
    bp, _, _ = boat_state(t)
    x = -260 + (t - m) * 7.5
    return np.array([x, 0.0, bp[2] + 75.0]), 0.0, 0.0


def cg_state(t):
    a0 = PLAN["segments"][5]["start"] + 6
    bp, _, _ = boat_state(t)
    if t < a0:
        pos = np.array([bp[0] + 80, 0, bp[2] + 70.0])
    else:
        a = min(1.0, (t - a0) / 22.0); a = a * a * (3 - 2 * a)
        start = np.array([bp[0] + 80, 0, bp[2] + 70.0]); end = np.array([bp[0] + 6, 0, bp[2] + 9.0])
        pos = start + (end - start) * a
    pos = np.array(pos, float)
    pos[1] = wave_h(pos[0], pos[2], t) * 0.8 + 0.1
    return pos, math.pi + 0.2, 0.04 * math.sin(1.7 * t)


def swim_state(t):
    e0 = PLAN["windows"][4][0] + 10
    bp, _, _ = boat_state(t)
    p = np.array([bp[0] + 5.0, 0, bp[2] + 9.0])
    p[1] = wave_h(p[0], p[2], t) * 0.8 - 0.25
    return p, 0.0, 0.0


def camera(t):
    """returns pos, target"""
    bp, _, _ = boat_state(t)
    if t < 6.0:
        return np.array([-14.0, 5.0, 60.0]), np.array([0.0, 14.0, 200.0])
    if t < 52.2:
        k = min(1.0, (t - 6) / 40)
        return np.array([-4.5 + 0.5 * k, 2.4, -7.0]), np.array([0.5, 2.0, 4.0 + 6 * k])
    if t < 99.9:
        return bp + np.array([-7.0, 3.6, -11.0]), bp + np.array([0.0, 1.2, 14.0])
    if t < 145.2:
        return bp + np.array([-9.0, 3.0, -13.0]), bp + np.array([-3.0, 2.0, 22.0])
    if t < 192.6:
        return bp + np.array([-4.0, 1.5, -14.0]), bp + np.array([0.0, 6.0, 300.0])
    if t < 243.1:
        return bp + np.array([-1.5, 3.4, -10.0]), bp + np.array([1.0, 1.2, 12.0])
    if t < 286.0:
        k = (t - 243.1) / 43
        return bp + np.array([-10 + 6 * k, 5 + 4 * k, -20 + 8 * k]), bp + np.array([8.0, 1.5, 15.0])
    k = min(1.0, (t - 286) / 14)
    return bp + np.array([-2 + 4 * k, 2.0 + 25 * k, -26 - 40 * k]), bp + np.array([0, 12 - 6 * k, 200])


# ---------------------------------------------------------------- water & sand grids
OFF_Z = 0.4 * (1.035 ** np.arange(0, 400)) - 0.4
OFF_Z = OFF_Z[OFF_Z <= 330]
XS_REL = np.linspace(-170, 170, 341)


def grid_faces(nr, nc):
    idx = np.arange(nr * nc).reshape(nr, nc)
    a = idx[:-1, :-1].ravel(); b = idx[:-1, 1:].ravel(); c = idx[1:, 1:].ravel(); d = idx[1:, :-1].ravel()
    return np.concatenate([np.stack([a, b, c], 1), np.stack([a, c, d], 1)])


WATER_F = grid_faces(len(OFF_Z), len(XS_REL))


def water_mesh(cam, t):
    zs = round(cam[2]) + 1.0
    xs = round(cam[0]) + XS_REL
    Z = zs + OFF_Z
    X, Zg = np.meshgrid(xs, Z)
    Y = wave_h(X, Zg, t)
    V = np.stack([X.ravel(), Y.ravel(), Zg.ravel()], 1)
    gx, gz = wave_grad(X, Zg, t)
    N = np.stack([-gx.ravel(), np.ones(gx.size), -gz.ravel()], 1)
    N /= np.linalg.norm(N, axis=1, keepdims=True)
    return V, WATER_F, N


def sand_mesh(cam):
    if cam[2] + 1 > -1:
        return None
    zs = round(cam[2]) + 1.0
    Z = np.linspace(zs, 0.0, max(3, int((0 - zs) / 1.0) + 2))
    xs = round(cam[0]) + XS_REL
    X, Zg = np.meshgrid(xs, Z)
    V = np.stack([X.ravel(), np.full(X.size, 0.32), Zg.ravel()], 1)
    F = grid_faces(len(Z), len(xs))
    return V, F


# ---------------------------------------------------------------- shading
def shade(N, C, Cen, m, cam, base_flag, spec_pow=0.0, spec_k=0.0, emi=None):
    L = m["L"]; Lc = m["Lc"]; amb = m["amb"]
    ndl = np.clip(N @ L, 0, 1)
    col = C * (amb[None, :] + ndl[:, None] * Lc[None, :] * 0.85)
    if spec_pow > 0:
        V = unit(cam) - Cen
        Vn = V / np.linalg.norm(V, axis=1, keepdims=True)
        R = 2 * (N @ L)[:, None] * N - L[None, :]
        sp = np.clip(np.sum(R * Vn, 1), 0, 1) ** spec_pow
        col += (spec_k * sp)[:, None] * Lc[None, :]
        fres = (1 - np.clip(np.sum(N * Vn, 1), 0, 1)) ** 4
        col = col * (1 - 0.5 * fres[:, None]) + 0.5 * fres[:, None] * m["hor"][None, :]
    if emi is not None:
        col = np.where(emi[:, None] > 0, C * 1.6, col)
    d = np.linalg.norm(Cen - cam, axis=1)
    f = np.exp(-(d / FOG) ** 2)[:, None]
    col = f * col + (1 - f) * m["hor"][None, :]
    return np.clip(col, 0, 1.5)


def xform_obj(v, pos, yaw, roll):
    return rot_apply(v, yaw, roll) + pos


# ---------------------------------------------------------------- sky
SKY_H, SKY_W = H // SKY_DS, W // SKY_DS
rng = np.random.default_rng(3)
STAR = rng.random((SKY_H, SKY_W)) > 0.9975
MOON_DIR = unit((-0.45, 0.45, 0.8))
SUN_DIR = unit((-0.3, 0.35, 0.9))
POLICE_DIR = unit((-0.85, 0.08, 0.5))
FW_TIMES = {0.8: 1, 2.2: 1, 3.6: 1, 4.9: 1, 5.5: 1, 146: 1, 149: 1, 152.5: 1, 156: 1, 160: 1, 164: 1, 171: 1, 178: 1, 186: 1}
rs = np.random.default_rng(11)
FW = []
for ft in FW_TIMES:
    az = rs.uniform(-0.8, 0.8); el = rs.uniform(0.10, 0.42)
    FW.append((ft, unit((math.sin(az), el, math.cos(az))), rs.uniform(0.9, 1.2)))


def sky_image(cam_f, cam_r, cam_u, t, m):
    ys = (0.5 - (np.arange(SKY_H) + 0.5) / SKY_H) * 2 * TH
    xs = ((np.arange(SKY_W) + 0.5) / SKY_W - 0.5) * 2 * TH * ASPECT
    XX, YY = np.meshgrid(xs, ys)
    D = cam_f[None, None, :] + XX[..., None] * cam_r[None, None, :] + YY[..., None] * cam_u[None, None, :]
    D /= np.linalg.norm(D, axis=2, keepdims=True)
    dy = D[..., 1]
    k = np.clip(dy * 1.6 + 0.2, 0, 1) ** 0.7
    top = m["top"]; hor = m["hor"]
    col = hor[None, None, :] * (1 - k[..., None]) + top[None, None, :] * k[..., None]
    # moon
    md = D @ MOON_DIR
    mn = float(m["moon"][0])
    if mn > 0.01:
        col += mn * (np.exp(-((1 - md) / 0.0009)) * 3.0)[..., None] * np.array([0.95, 0.97, 1.0])
        col += mn * (np.exp(-((1 - md) / 0.03)) * 0.18)[..., None] * np.array([0.5, 0.6, 0.85])
        col += mn * STAR[..., None] * (np.clip(dy, 0, 1)[..., None] * 1.2)
    # sun glow
    sn = float(m["sun"][0])
    if sn > 0.01:
        sd = D @ SUN_DIR
        col += sn * (np.exp(-((1 - sd) / 0.02)) * 0.9)[..., None] * np.array([1.0, 0.9, 0.7])
    # horizon warm glow on sunset/dawn
    col += (np.exp(-(dy / 0.06) ** 2) * 0.18 * sn)[..., None] * np.array([1.0, 0.5, 0.2])
    # fireworks rings
    for ft, c, sc in FW:
        age = t - ft
        if 0 <= age < 1.8:
            cosang = np.clip(D @ c, -1, 1)
            ang = np.arccos(cosang)
            R = 0.02 + 0.13 * sc * (1 - math.exp(-age * 3.0))
            wdt = 0.004 + 0.006 * age
            az = np.arctan2(D[..., 0], D[..., 2])
            ring = np.exp(-((ang - R) / wdt) ** 2) * (0.6 + 0.4 * np.cos(14 * az))
            fade = max(0.0, 1 - age / 1.8)
            colr = np.array([1.0, 0.75, 0.35]) if int(ft * 10) % 3 == 0 else (np.array([0.5, 0.8, 1.0]) if int(ft * 10) % 3 == 1 else np.array([1.0, 0.45, 0.45]))
            col += (ring * fade * 2.2)[..., None] * colr
            flash = max(0.0, 1 - age / 0.25) * np.exp(-((ang) / 0.25) ** 2)
            col += (flash * 0.8)[..., None] * np.array([1.0, 0.95, 0.85])
    # police lights on the horizon (left side), only during W4
    if 145.2 <= t < 192.6:
        pd = np.clip(D @ POLICE_DIR, -1, 1)
        g = np.exp(-((1 - pd) / 0.0012)) * (1 if int(t * 4) % 2 == 0 else 0)
        g2 = np.exp(-((1 - pd) / 0.0012)) * (1 if int(t * 4) % 2 == 1 else 0)
        col += (g * 3.0)[..., None] * np.array([1.0, 0.1, 0.1]) + (g2 * 3.0)[..., None] * np.array([0.1, 0.3, 1.0])
    return np.clip(col, 0, 1)


# ---------------------------------------------------------------- numba kernels
@nb.njit(cache=True, fastmath=True)
def raster(sx, sy, sz, tri, col, fb, zb):
    Hh = zb.shape[0]; Ww = zb.shape[1]
    for m in range(tri.shape[0]):
        i0 = tri[m, 0]; i1 = tri[m, 1]; i2 = tri[m, 2]
        x0 = sx[i0]; y0 = sy[i0]; z0 = sz[i0]
        x1 = sx[i1]; y1 = sy[i1]; z1 = sz[i1]
        x2 = sx[i2]; y2 = sy[i2]; z2 = sz[i2]
        den = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        if abs(den) < 1e-12:
            continue
        mnx = max(0, int(math.floor(min(x0, min(x1, x2)))))
        mxx = min(Ww - 1, int(math.ceil(max(x0, max(x1, x2)))))
        mny = max(0, int(math.floor(min(y0, min(y1, y2)))))
        mxy = min(Hh - 1, int(math.ceil(max(y0, max(y1, y2)))))
        if mnx > mxx or mny > mxy:
            continue
        r = col[m, 0]; g = col[m, 1]; b = col[m, 2]
        for py in range(mny, mxy + 1):
            cy = py + 0.5
            for px in range(mnx, mxx + 1):
                cx = px + 0.5
                w0 = ((y1 - y2) * (cx - x2) + (x2 - x1) * (cy - y2)) / den
                if w0 < 0:
                    continue
                w1 = ((y2 - y0) * (cx - x2) + (x0 - x2) * (cy - y2)) / den
                if w1 < 0:
                    continue
                w2 = 1.0 - w0 - w1
                if w2 < 0:
                    continue
                z = w0 * z0 + w1 * z1 + w2 * z2
                if z < zb[py, px]:
                    zb[py, px] = z
                    fb[py, px, 0] = r; fb[py, px, 1] = g; fb[py, px, 2] = b


@nb.njit(cache=True, fastmath=True)
def blob(fb, cx, cy, rad, r, g, b, amp):
    Hh = fb.shape[0]; Ww = fb.shape[1]
    R = int(rad * 3) + 1
    x0 = max(0, int(cx) - R); x1 = min(Ww - 1, int(cx) + R)
    y0 = max(0, int(cy) - R); y1 = min(Hh - 1, int(cy) + R)
    for py in range(y0, y1 + 1):
        for px in range(x0, x1 + 1):
            d2 = ((px + 0.5 - cx) ** 2 + (py + 0.5 - cy) ** 2) / (rad * rad)
            v = amp * math.exp(-d2)
            fb[py, px, 0] += v * r; fb[py, px, 1] += v * g; fb[py, px, 2] += v * b


# ---------------------------------------------------------------- projection
def project(P, cam, f, r, u):
    d = P - cam
    vz = d @ f; vx = d @ r; vy = d @ u
    vz = np.maximum(vz, 1e-3)
    sx = (vx / (vz * TH * ASPECT) * 0.5 + 0.5) * W
    sy = (0.5 - vy / (vz * TH) * 0.5) * H
    return sx, sy, vz


def lights_for(t, boat, sail, cg):
    """(world pos, rgb, radius_px, amp)"""
    out = []
    # sailboat masthead light (blinking)
    if 99.9 <= t < 160:
        on = int(t * 1.2) % 2 == 0
        out.append((sail[0] + np.array([0, 4.2, 0]), (0.9, 0.95, 1.0), 28, 1.2 if on else 0.0))
    # whistle / sos light on boys
    if 192.6 <= t < 215:
        on = int(t * 3.0) % 2 == 0
        out.append((boat[0] + np.array([0.3, 1.3, 0.0]), (1.0, 0.15, 0.1), 30, 1.6 if on else 0.2))
    # coast guard lights
    if cg is not None:
        on = int(t * 4) % 2 == 0
        out.append((cg[0] + np.array([0, 2.4, 0]), (1.0, 0.1, 0.1) if on else (0.1, 0.3, 1.0), 26, 1.5))
        if t > 262:
            out.append((cg[0] + np.array([0, 3.7, 0]), (1.0, 0.85, 0.6), 130, 0.9))
    return out


# ---------------------------------------------------------------- overlays
FONT_BOLD = "/tmp/fonts/NotoAr-Bold.ttf"
FONT_BLACK = "/tmp/fonts/NotoAr-Black.ttf"


def ar(s):
    s = s.replace("S.O.S", "إس.أو.إس").replace("Reddit", "ريديت").replace(".", "\u06d4")
    return get_display(arabic_reshaper.reshape(s))


def wrap(text, font, maxw):
    words = text.split(" ")
    lines, cur = [], ""
    d = ImageDraw.Draw(Image.new("L", (10, 10)))
    for w_ in words:
        test = (cur + " " + w_).strip()
        if d.textlength(ar(test), font=font) <= maxw or not cur:
            cur = test
        else:
            lines.append(cur); cur = w_
    if cur:
        lines.append(cur)
    return lines


def caption_img(text):
    font = ImageFont.truetype(FONT_BOLD, 66)
    lines = wrap(text, font, 880)
    lh = 84
    hgt = lh * len(lines) + 50
    img = Image.new("RGBA", (W, hgt), (0, 0, 0, 0))
    bg = Image.new("RGBA", (W, hgt), (0, 0, 0, 0))
    dbg = ImageDraw.Draw(bg)
    maxw = max(ImageDraw.Draw(Image.new("L", (10, 10))).textlength(ar(l), font=font) for l in lines)
    x0 = (W - maxw) / 2 - 36; x1 = (W + maxw) / 2 + 36
    dbg.rounded_rectangle([x0, 0, x1, hgt], radius=30, fill=(8, 10, 18, 170))
    d = ImageDraw.Draw(bg)
    for i, l in enumerate(lines):
        tw = d.textlength(ar(l), font=font)
        d.text(((W + tw) / 2, 22 + i * lh + 66), ar(l), font=font, fill=(255, 255, 255, 255), anchor="rs")
    return Image.alpha_composite(img, bg)


def title_img(text):
    font = ImageFont.truetype(FONT_BLACK, 96)
    img = Image.new("RGBA", (W, 200), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    tw = d.textlength(ar(text), font=font)
    x = (W + tw) / 2
    d.text((x + 4, 130 + 4), ar(text), font=font, fill=(0, 0, 0, 200), anchor="rs")
    d.text((x, 130), ar(text), font=font, fill=(255, 196, 70, 255), anchor="rs")
    return img


def build_overlays():
    ov = []  # (t0, t1, img, y, kind)
    for seg in PLAN["segments"]:
        for s in seg["sentences"]:
            ov.append((s["start"] + 0.05, s["end"] - 0.05, caption_img(s["text"]), 1290, "cap"))
    for (a, b), seg in zip(PLAN["windows"], PLAN["segments"] + [None]):
        pass
    for i, seg in enumerate(PLAN["segments"]):
        a, b = PLAN["windows"][i]
        ov.append((a + 0.3, b - 0.2, title_img(seg["title"]), 260, "title"))
    return ov


def overlay_at(t, ov):
    layers = []
    for t0, t1, img, y, kind in ov:
        if t0 <= t <= t1:
            fi = min(1.0, (t - t0) / 0.3, (t1 - t) / 0.3)
            layers.append((img, y, max(0.0, fi)))
    return layers


def composite(out, img, y, alpha):
    a = np.asarray(img)[..., 3:4].astype(np.float32) / 255 * alpha
    h = img.size[1]
    h2 = min(h, H - y)
    if h2 <= 0:
        return
    rgb = np.asarray(img)[:h2, :, :3].astype(np.float32)
    region = out[y:y + h2].astype(np.float32)
    out[y:y + h2] = (region * (1 - a[:h2]) + rgb * a[:h2]).astype(np.uint8)


# ---------------------------------------------------------------- frame
OVERLAYS = None


def render_frame(t, fb_buf=None):
    global OVERLAYS
    if OVERLAYS is None:
        OVERLAYS = build_overlays()
    m = mood(t)
    cam, tgt = camera(t)
    f = unit(tgt - cam)
    r = unit(np.cross(f, [0, 1, 0]))
    u = np.cross(r, f)
    fb = np.zeros((H, W, 3), np.float32)
    sky = sky_image(f, r, u, t, m)
    fb[:] = np.asarray(Image.fromarray((sky * 255).astype(np.uint8)).resize((W, H), Image.BILINEAR), np.float32) / 255
    zb = np.full((H, W), 1e9, np.float32)

    boat = boat_state(t); sail = sail_state(t); cg = cg_state(t); car = cargo_state(t); sw = swim_state(t)
    parts_v, parts_f, parts_c, parts_e = [], [], [], []
    off = 0

    def add(V, F, C, E=None):
        nonlocal off
        Cen = V[F].mean(1)
        N = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
        nn = np.linalg.norm(N, axis=1, keepdims=True) + 1e-9
        N = N / nn
        # orient outward for closed meshes
        ref = Cen - V.mean(0)
        flip = np.sum(N * ref, 1) < 0
        N[flip] *= -1
        emi = E if E is not None else np.zeros(len(F))
        col = shade(N, C, Cen, m, cam, True, spec_pow=0, emi=emi)
        parts_v.append(V); parts_f.append(F + off); parts_c.append(col)
        off += len(V)

    # water
    WV, WF, WN = water_mesh(cam, t)
    Cen = WV[WF].mean(1)
    Nface = np.cross(WV[WF[:, 1]] - WV[WF[:, 0]], WV[WF[:, 2]] - WV[WF[:, 0]])
    Nface /= (np.linalg.norm(Nface, axis=1, keepdims=True) + 1e-9)
    Nface[Nface[:, 1] < 0] *= -1
    wc = np.tile(np.array([0.02, 0.10, 0.16]), (len(WF), 1))
    wc = wc * (0.6 + 0.4 * m["sun"][0]) + 0.0
    wcol = shade(Nface, wc, Cen, m, cam, True, spec_pow=90, spec_k=1.6)
    parts_v.append(WV); parts_f.append(WF + off); parts_c.append(wcol)
    off += len(WV)
    sand = sand_mesh(cam)
    if sand is not None:
        SV, SF = sand
        add(SV, SF, np.tile([0.80, 0.70, 0.52], (len(SF), 1)))

    # objects
    pos, yaw, roll = boat[0], boat[1], boat[2]
    SV, SF, SC = SKIFF
    add(xform_obj(SV, pos, yaw, roll), SF, SC)
    pos, yaw, roll = sail[0], sail[1], sail[2]
    SV, SF, SC = SAIL
    add(xform_obj(SV, pos, yaw, roll), SF, SC)
    pos, yaw, roll = cg[0], cg[1], cg[2]
    CV, CF, CC, CL = CG
    add(xform_obj(CV, pos, yaw, roll), CF, CC)
    pos = car[0]
    CV, CF, CC, CE = CARGO
    add(CV + pos, CF, CC, CE)
    pos = sw[0]
    add(SWIM[0] + pos, SWIM[1], np.tile([0.2, 0.2, 0.24], (len(SWIM[1]), 1)))

    V = np.vstack(parts_v); F = np.vstack(parts_f).astype(np.int64); C = np.vstack(parts_c).astype(np.float32)
    sx, sy, sz = project(V, cam, f, r, u)
    # cull triangles with any vertex behind camera
    keep = (sz[F].min(1) > 0.05)
    F = F[keep]; C = C[keep]
    raster(sx, sy, sz, F.astype(np.int32), C, fb, zb)

    # lights (additive glows)
    for p, c, rad, amp in lights_for(t, boat[0], sail[0], cg[0]):
        x, y, z = project(p[None, :], cam, f, r, u)
        if z[0] > 0.5 and amp > 0:
            blob(fb, float(x[0]), float(y[0]), float(rad), c[0], c[1], c[2], float(amp))
    # tonemap + vignette
    fb = fb / (1 + 0.25 * fb)
    fb = np.clip(fb, 0, 1) ** (1 / 1.05)
    yy = (np.arange(H)[:, None] - H / 2) / H; xx = (np.arange(W)[None, :] - W / 2) / W
    vig = 1 - 0.35 * (xx * xx * 2.2 + yy * yy * 1.4)
    out = np.clip(fb * vig[..., None] * 255, 0, 255).astype(np.uint8)
    for img, y, alpha in overlay_at(t, OVERLAYS):
        composite(out, img, y, alpha)
    return out


def main():
    if sys.argv[1] == "--frame":
        t = float(sys.argv[2]); path = sys.argv[3]
        Image.fromarray(render_frame(t)).save(path)
        print("saved", path)
        return
    out_path = sys.argv[1]
    start = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    end = int(sys.argv[3]) if len(sys.argv) > 3 else int(TOTAL * FPS)
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [ff, "-y", "-hide_banner", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
           "-r", str(FPS), "-i", "-", "-an", "-c:v", "libx264", "-preset", "medium", "-profile:v", "high",
           "-pix_fmt", "yuv420p", "-b:v", "8M", "-maxrate", "10M", "-bufsize", "16M", "-r", str(FPS), out_path]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    import time
    t0 = time.time()
    for i in range(start, end):
        fr = render_frame(i / FPS)
        p.stdin.write(fr.tobytes())
        if i % 300 == 0:
            print(i, round(time.time() - t0, 1), flush=True)
    p.stdin.close(); p.wait()
    print("done", time.time() - t0, flush=True)


if __name__ == "__main__":
    main()
