import math
import os
import subprocess
from typing import Dict, List, Tuple

import moderngl
import numpy as np
from PIL import Image, ImageDraw


def mat4_perspective(fovy_deg: float, aspect: float, near: float, far: float) -> np.ndarray:
    f = 1.0 / math.tan(math.radians(fovy_deg) / 2.0)
    m = np.zeros((4, 4), dtype=np.float32)
    m[0, 0] = f / aspect
    m[1, 1] = f
    m[2, 2] = (far + near) / (near - far)
    m[2, 3] = (2.0 * far * near) / (near - far)
    m[3, 2] = -1.0
    return m


def mat4_look_at(eye: Tuple[float, float, float], target: Tuple[float, float, float], up=(0.0, 1.0, 0.0)) -> np.ndarray:
    e = np.array(eye, dtype=np.float32)
    t = np.array(target, dtype=np.float32)
    u = np.array(up, dtype=np.float32)
    f = t - e
    fn = np.linalg.norm(f)
    f = np.array([0.0, 0.0, -1.0], dtype=np.float32) if fn < 1e-6 else f / fn
    s = np.cross(f, u)
    sn = np.linalg.norm(s)
    s = np.array([1.0, 0.0, 0.0], dtype=np.float32) if sn < 1e-6 else s / sn
    u2 = np.cross(s, f)
    m = np.eye(4, dtype=np.float32)
    m[0, :3], m[1, :3], m[2, :3] = s, u2, -f
    m[0, 3], m[1, 3], m[2, 3] = -np.dot(s, e), -np.dot(u2, e), np.dot(f, e)
    return m


def mat4_translate(x: float, y: float, z: float) -> np.ndarray:
    m = np.eye(4, dtype=np.float32)
    m[0, 3], m[1, 3], m[2, 3] = x, y, z
    return m


def mat4_scale(sx: float, sy: float, sz: float) -> np.ndarray:
    m = np.eye(4, dtype=np.float32)
    m[0, 0], m[1, 1], m[2, 2] = sx, sy, sz
    return m


def mat4_rot_x(deg: float) -> np.ndarray:
    r = math.radians(deg)
    c, s = math.cos(r), math.sin(r)
    m = np.eye(4, dtype=np.float32)
    m[1, 1], m[1, 2], m[2, 1], m[2, 2] = c, -s, s, c
    return m


def mat4_rot_y(deg: float) -> np.ndarray:
    r = math.radians(deg)
    c, s = math.cos(r), math.sin(r)
    m = np.eye(4, dtype=np.float32)
    m[0, 0], m[0, 2], m[2, 0], m[2, 2] = c, s, -s, c
    return m


def mat4_rot_z(deg: float) -> np.ndarray:
    r = math.radians(deg)
    c, s = math.cos(r), math.sin(r)
    m = np.eye(4, dtype=np.float32)
    m[0, 0], m[0, 1], m[1, 0], m[1, 1] = c, -s, s, c
    return m


def make_box_mesh() -> np.ndarray:
    faces = [
        ((0, 0, 1), [(-0.5, -0.5, 0.5, 0, 0), (0.5, -0.5, 0.5, 1, 0), (0.5, 0.5, 0.5, 1, 1), (-0.5, 0.5, 0.5, 0, 1)]),
        ((0, 0, -1), [(0.5, -0.5, -0.5, 0, 0), (-0.5, -0.5, -0.5, 1, 0), (-0.5, 0.5, -0.5, 1, 1), (0.5, 0.5, -0.5, 0, 1)]),
        ((1, 0, 0), [(0.5, -0.5, 0.5, 0, 0), (0.5, -0.5, -0.5, 1, 0), (0.5, 0.5, -0.5, 1, 1), (0.5, 0.5, 0.5, 0, 1)]),
        ((-1, 0, 0), [(-0.5, -0.5, -0.5, 0, 0), (-0.5, -0.5, 0.5, 1, 0), (-0.5, 0.5, 0.5, 1, 1), (-0.5, 0.5, -0.5, 0, 1)]),
        ((0, 1, 0), [(-0.5, 0.5, 0.5, 0, 0), (0.5, 0.5, 0.5, 1, 0), (0.5, 0.5, -0.5, 1, 1), (-0.5, 0.5, -0.5, 0, 1)]),
        ((0, -1, 0), [(-0.5, -0.5, -0.5, 0, 0), (0.5, -0.5, -0.5, 1, 0), (0.5, -0.5, 0.5, 1, 1), (-0.5, -0.5, 0.5, 0, 1)]),
    ]
    verts = []
    for n, quad in faces:
        for idx in (0, 1, 2, 0, 2, 3):
            x, y, z, u, v = quad[idx]
            verts.extend([x, y, z, n[0], n[1], n[2], u, v])
    return np.array(verts, dtype=np.float32)


def make_roblox_head_mesh(segs: int = 28) -> np.ndarray:
    profile = [
        (-0.50, 0.00), (-0.50, 0.36), (-0.42, 0.48), (-0.32, 0.50),
        (0.32, 0.50), (0.42, 0.48), (0.50, 0.36), (0.50, 0.00),
    ]
    verts = []
    for i in range(len(profile) - 1):
        y0, r0 = profile[i]
        y1, r1 = profile[i + 1]
        dy, dr = y1 - y0, r1 - r0
        for s in range(segs):
            a0 = (s / segs) * 2.0 * math.pi
            a1 = ((s + 1) / segs) * 2.0 * math.pi
            c0, s0 = math.sin(a0), math.cos(a0)
            c1, s1 = math.sin(a1), math.cos(a1)

            def pt(c, sn, r, y, a):
                nx, ny, nz = c * dy, -dr, sn * dy
                nl = math.hypot(nx, ny, nz) or 1.0
                ang = (a + math.pi) % (2.0 * math.pi) - math.pi
                u = 0.5 + (ang / (math.pi * 0.65)) * 0.5
                v = y + 0.5
                return (c * r, y, sn * r, nx / nl, ny / nl, nz / nl, u, v)

            p00, p10 = pt(c0, s0, r0, y0, a0), pt(c1, s1, r0, y0, a1)
            p11, p01 = pt(c1, s1, r1, y1, a1), pt(c0, s0, r1, y1, a0)
            for p in (p00, p10, p11, p00, p11, p01):
                verts.extend(p)
    return np.array(verts, dtype=np.float32)


def make_cylinder_mesh(segs: int = 24) -> np.ndarray:
    verts = []
    for s in range(segs):
        a0 = (s / segs) * 2.0 * math.pi
        a1 = ((s + 1) / segs) * 2.0 * math.pi
        x0, z0 = 0.5 * math.cos(a0), 0.5 * math.sin(a0)
        x1, z1 = 0.5 * math.cos(a1), 0.5 * math.sin(a1)
        nx0, nz0 = math.cos(a0), math.sin(a0)
        nx1, nz1 = math.cos(a1), math.sin(a1)
        u0, u1 = s / segs, (s + 1) / segs
        p00 = (x0, -0.5, z0, nx0, 0, nz0, u0, 0)
        p10 = (x1, -0.5, z1, nx1, 0, nz1, u1, 0)
        p11 = (x1, 0.5, z1, nx1, 0, nz1, u1, 1)
        p01 = (x0, 0.5, z0, nx0, 0, nz0, u0, 1)
        for p in (p00, p11, p10, p00, p01, p11):
            verts.extend(p)
        for p in ((0, 0.5, 0, 0, 1, 0, 0.5, 0.5), (x0, 0.5, z0, 0, 1, 0, 0.5 + x0, 0.5 + z0), (x1, 0.5, z1, 0, 1, 0, 0.5 + x1, 0.5 + z1)):
            verts.extend(p)
        for p in ((0, -0.5, 0, 0, -1, 0, 0.5, 0.5), (x1, -0.5, z1, 0, -1, 0, 0.5 + x1, 0.5 + z1), (x0, -0.5, z0, 0, -1, 0, 0.5 + x0, 0.5 + z0)):
            verts.extend(p)
    return np.array(verts, dtype=np.float32)


def tex_solid(rgb: Tuple[int, int, int], noise_amt: int = 8) -> Image.Image:
    rng = np.random.default_rng(sum(rgb) + 42)
    arr = np.zeros((256, 256, 3), dtype=np.int16)
    arr[:, :] = rgb
    arr += rng.integers(-noise_amt, noise_amt + 1, size=(256, 256, 3))
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB")


def tex_studs(rgb: Tuple[int, int, int], grid: int = 4) -> Image.Image:
    img = tex_solid(rgb, 5)
    d = ImageDraw.Draw(img)
    step = 256 // grid
    hi = tuple(min(255, int(c * 1.18)) for c in rgb)
    lo = tuple(max(0, int(c * 0.78)) for c in rgb)
    for gx in range(grid):
        for gy in range(grid):
            cx, cy = gx * step + step // 2, gy * step + step // 2
            r = step // 3
            d.ellipse([cx - r, cy - r + 2, cx + r, cy + r + 2], fill=lo)
            d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=hi, outline=lo, width=2)
    return img


def tex_fabric(rgb: Tuple[int, int, int], weave: int = 10) -> Image.Image:
    arr = np.zeros((256, 256, 3), dtype=np.float32)
    arr[:, :] = rgb
    y = np.arange(256)[:, None]
    x = np.arange(256)[None, :]
    pattern = ((x // 4 + y // 4) % 2) * weave - weave * 0.5
    pattern += np.sin(y * 0.8) * 4.0 + np.sin(x * 0.8) * 3.0
    rng = np.random.default_rng(sum(rgb) + 19)
    noise = rng.normal(0, 4.5, (256, 256))
    for c in range(3):
        arr[:, :, c] += pattern + noise
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB")


def tex_denim(rgb=(32, 82, 175)) -> Image.Image:
    arr = np.zeros((256, 256, 3), dtype=np.float32)
    arr[:, :] = rgb
    y = np.arange(256)[:, None]
    x = np.arange(256)[None, :]
    twill = (((x + y) % 6) < 2).astype(np.float32) * 14.0 - 7.0
    rng = np.random.default_rng(303)
    noise = rng.normal(0, 6.0, (256, 256))
    for c in range(3):
        arr[:, :, c] += twill + noise
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB")
    d = ImageDraw.Draw(img)
    d.rectangle([16, 16, 92, 92], outline=(215, 175, 85), width=3)
    d.rectangle([164, 16, 240, 92], outline=(215, 175, 85), width=3)
    d.line([(128, 0), (128, 256)], fill=(18, 46, 105), width=4)
    return img


def tex_hair(base_rgb=(150, 28, 20)) -> Image.Image:
    arr = np.zeros((256, 256, 3), dtype=np.float32)
    arr[:, :] = base_rgb
    x = np.linspace(0, 22 * math.pi, 256)[None, :]
    y = np.linspace(0, 2 * math.pi, 256)[:, None]
    streaks = np.sin(x + 0.5 * np.sin(y)) * 24.0 + np.sin(x * 2.3) * 12.0
    grad = np.linspace(-20.0, 26.0, 256)[:, None]
    for c in range(3):
        arr[:, :, c] += streaks + grad
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB")


def tex_wood(base_rgb=(145, 80, 34), plank_lines=7) -> Image.Image:
    rng = np.random.default_rng(sum(base_rgb) + 7)
    arr = np.zeros((256, 256, 3), dtype=np.float32)
    arr[:, :] = base_rgb
    y = np.linspace(0, 16 * math.pi, 256)[:, None]
    x = np.linspace(0, 4 * math.pi, 256)[None, :]
    grain = np.sin(y + 1.1 * np.sin(x)) * 15.0 + np.sin(y * 2.7) * 6.0 + rng.normal(0, 4.5, (256, 256))
    for c in range(3):
        arr[:, :, c] += grain
    step = 256 // plank_lines
    for i in range(plank_lines):
        row = i * step
        arr[row:row + 4, :, :] *= 0.45
        if i % 2 == 1:
            arr[row:row + step, :, :] *= 0.90
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB")


def tex_brick(base_rgb=(168, 158, 146), mortar_rgb=(122, 118, 114)) -> Image.Image:
    img = Image.new("RGB", (256, 256), mortar_rgb)
    d = ImageDraw.Draw(img)
    rng = np.random.default_rng(sum(base_rgb) + 99)
    bh, bw = 32, 64
    for row in range(8):
        off = (bw // 2) if (row % 2 == 1) else 0
        for col in range(-1, 5):
            x0, y0 = col * bw + off + 3, row * bh + 3
            shade = int(rng.integers(-14, 15))
            c = tuple(max(0, min(255, ch + shade)) for ch in base_rgb)
            d.rectangle([x0, y0, x0 + bw - 6, y0 + bh - 6], fill=c)
    return img


def tex_concrete(rgb=(186, 192, 198)) -> Image.Image:
    img = tex_solid(rgb, 14)
    d = ImageDraw.Draw(img)
    for pos in (64, 128, 192):
        d.line([(0, pos), (256, pos)], fill=(135, 140, 146), width=3)
        d.line([(pos, 0), (pos, 256)], fill=(135, 140, 146), width=3)
    return img


def tex_stripes(c1=(244, 186, 32), c2=(245, 240, 224), bands=10) -> Image.Image:
    img = Image.new("RGB", (256, 256), c1)
    d = ImageDraw.Draw(img)
    h = 256 // bands
    for i in range(bands):
        d.rectangle([0, i * h, 256, (i + 1) * h], fill=c1 if i % 2 == 0 else c2)
    arr = np.array(img, dtype=np.float32)
    y = np.arange(256)[:, None]
    x = np.arange(256)[None, :]
    weave = ((x // 3 + y // 3) % 2) * 10.0 - 5.0
    rng = np.random.default_rng(101)
    noise = rng.normal(0, 4.0, (256, 256))
    for c in range(3):
        arr[:, :, c] += weave + noise
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB")


def tex_jacket(base_rgb=(26, 28, 34), shirt_rgb=(40, 168, 238)) -> Image.Image:
    img = tex_fabric(base_rgb, 8)
    d = ImageDraw.Draw(img)
    d.rectangle([88, 0, 168, 256], fill=shirt_rgb)
    d.polygon([(136, 56), (112, 128), (132, 128), (118, 196), (150, 114), (130, 114)], fill=(252, 186, 36))
    d.polygon([(64, 0), (92, 0), (92, 124), (56, 72)], fill=(48, 54, 64))
    d.polygon([(192, 0), (164, 0), (164, 124), (200, 72)], fill=(48, 54, 64))
    d.line([(91, 0), (91, 256)], fill=(195, 200, 210), width=4)
    d.line([(165, 0), (165, 256)], fill=(195, 200, 210), width=4)
    return img


def tex_roblox_grass() -> Image.Image:
    rng = np.random.default_rng(77)
    arr = np.zeros((256, 256, 3), dtype=np.int16)
    arr[:, :] = (76, 148, 58)
    arr += rng.integers(-22, 23, size=(256, 256, 3))
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB")
    d = ImageDraw.Draw(img)
    for _ in range(180):
        x, y = int(rng.integers(0, 256)), int(rng.integers(0, 256))
        d.line([(x, y), (x + 2, y - 8)], fill=(54, 116, 42), width=2)
    return img


def tex_clock_face() -> Image.Image:
    img = tex_solid((215, 248, 224), 6)
    d = ImageDraw.Draw(img)
    cx, cy, r = 128, 128, 112
    d.ellipse([cx - r, cy - r, cx + r, cy + r], outline=(35, 55, 45), width=8)
    for h in range(12):
        ang = math.radians(h * 30.0 - 90.0)
        r0 = 86 if h % 3 == 0 else 96
        w = 7 if h % 3 == 0 else 4
        x0, y0 = cx + math.cos(ang) * r0, cy + math.sin(ang) * r0
        x1, y1 = cx + math.cos(ang) * 108, cy + math.sin(ang) * 108
        d.line([(x0, y0), (x1, y1)], fill=(25, 35, 30), width=w)
    return img


def tex_roblox_face(skin_rgb=(248, 204, 108), expr: str = "smile") -> Image.Image:
    img = Image.new("RGB", (256, 256), skin_rgb)
    d = ImageDraw.Draw(img)
    lx, rx, ey = 92, 164, 112

    if expr == "shocked":
        d.ellipse([lx - 13, ey - 18, lx + 13, ey + 18], fill=(20, 20, 20))
        d.ellipse([rx - 13, ey - 18, rx + 13, ey + 18], fill=(20, 20, 20))
        d.ellipse([lx - 5, ey - 10, lx + 2, ey - 2], fill=(255, 255, 255))
        d.ellipse([rx - 5, ey - 10, rx + 2, ey - 2], fill=(255, 255, 255))
    elif expr == "creepy":
        d.ellipse([lx - 9, ey - 14, lx + 9, ey + 14], fill=(15, 15, 15))
        d.ellipse([rx - 9, ey - 14, rx + 9, ey + 14], fill=(15, 15, 15))
    else:
        d.ellipse([lx - 10, ey - 16, lx + 10, ey + 16], fill=(20, 20, 20))
        d.ellipse([rx - 10, ey - 16, rx + 10, ey + 16], fill=(20, 20, 20))
        d.ellipse([lx - 4, ey - 9, lx + 2, ey - 2], fill=(255, 255, 255))
        d.ellipse([rx - 4, ey - 9, rx + 2, ey - 2], fill=(255, 255, 255))

    if expr == "angry":
        d.line([(lx - 20, ey - 28), (lx + 16, ey - 16)], fill=(25, 20, 15), width=8)
        d.line([(rx + 20, ey - 28), (rx - 16, ey - 16)], fill=(25, 20, 15), width=8)
    elif expr in ("worried", "sad"):
        d.line([(lx - 18, ey - 16), (lx + 14, ey - 28)], fill=(25, 20, 15), width=7)
        d.line([(rx + 18, ey - 16), (rx - 14, ey - 28)], fill=(25, 20, 15), width=7)
    elif expr == "shocked":
        d.arc([lx - 18, ey - 38, lx + 18, ey - 18], 190, 350, fill=(25, 20, 15), width=6)
        d.arc([rx - 18, ey - 38, rx + 18, ey - 18], 190, 350, fill=(25, 20, 15), width=6)

    if expr == "smile":
        d.arc([86, 132, 170, 192], 15, 165, fill=(20, 20, 20), width=9)
    elif expr == "talking":
        d.chord([96, 145, 160, 196], 0, 180, fill=(35, 15, 15), outline=(15, 15, 15), width=6)
        d.rectangle([108, 168, 148, 178], fill=(255, 255, 255))
    elif expr == "angry":
        d.arc([94, 162, 162, 204], 200, 340, fill=(20, 20, 20), width=9)
    elif expr == "shocked":
        d.ellipse([104, 152, 152, 198], fill=(20, 20, 20))
        d.ellipse([114, 160, 142, 172], fill=(255, 255, 255))
    elif expr == "worried":
        pts = [(92, 174), (108, 164), (124, 176), (140, 164), (156, 176), (168, 168)]
        d.line(pts, fill=(20, 20, 20), width=8, joint="curve")
    elif expr == "sad":
        d.arc([94, 164, 162, 206], 195, 345, fill=(20, 20, 20), width=8)
    elif expr == "creepy":
        d.arc([76, 128, 180, 196], 10, 170, fill=(15, 15, 15), width=10)
        d.line([(78, 156), (86, 168)], fill=(15, 15, 15), width=7)
        d.line([(178, 156), (170, 168)], fill=(15, 15, 15), width=7)

    return img


VERT_SHADER = """
#version 330 core
in vec3 in_pos;
in vec3 in_norm;
in vec2 in_uv;

uniform mat4 u_model;
uniform mat4 u_vp;

out vec3 v_world_pos;
out vec3 v_norm;
out vec2 v_uv;

void main() {
    vec4 wp = u_model * vec4(in_pos, 1.0);
    v_world_pos = wp.xyz;
    v_norm = normalize(mat3(u_model) * in_norm);
    v_uv = in_uv;
    gl_Position = u_vp * wp;
}
"""

FRAG_SHADER = """
#version 330 core
in vec3 v_world_pos;
in vec3 v_norm;
in vec2 v_uv;

uniform sampler2D u_tex;
uniform vec3 u_tint;
uniform vec3 u_light_dir;
uniform vec3 u_light_color;
uniform vec3 u_ambient_color;
uniform vec3 u_point_pos;
uniform vec3 u_point_color;
uniform float u_point_strength;
uniform float u_emissive;
uniform float u_edge_ao;
uniform vec3 u_fog_color;
uniform float u_fog_density;
uniform vec3 u_cam_pos;

out vec4 frag_color;

void main() {
    vec3 tex_col = texture(u_tex, v_uv).rgb * u_tint;
    if (u_emissive > 0.5) {
        frag_color = vec4(tex_col, 1.0);
        return;
    }

    vec3 N = normalize(v_norm);
    vec3 L = normalize(u_light_dir);
    vec3 V = normalize(u_cam_pos - v_world_pos);

    float ndl = max(dot(N, L), 0.0);
    vec3 H = normalize(L + V);
    float spec = pow(max(dot(N, H), 0.0), 28.0) * 0.14;

    float hemi = N.y * 0.5 + 0.5;
    vec3 amb = mix(u_ambient_color * 0.62, u_ambient_color * 1.12, hemi);

    float edge_factor = 1.0;
    if (u_edge_ao > 0.5) {
        vec2 ed = min(v_uv, 1.0 - v_uv);
        float d = min(ed.x, ed.y);
        edge_factor = mix(0.84, 1.0, smoothstep(0.0, 0.045, d));
    }

    vec3 color = tex_col * edge_factor * (amb + u_light_color * ndl) + vec3(spec) * u_light_color;

    if (u_point_strength > 0.001) {
        vec3 to_p = u_point_pos - v_world_pos;
        float dist = length(to_p);
        float atten = u_point_strength / (1.0 + 0.09 * dist + 0.032 * dist * dist);
        float p_ndl = max(dot(N, normalize(to_p)), 0.0);
        color += tex_col * u_point_color * p_ndl * atten;
    }

    if (u_fog_density > 0.0001) {
        float cam_d = length(u_cam_pos - v_world_pos);
        float fog_f = 1.0 - exp(-cam_d * u_fog_density);
        color = mix(color, u_fog_color, clamp(fog_f, 0.0, 0.85));
    }

    frag_color = vec4(clamp(color, 0.0, 1.0), 1.0);
}
"""


class RobloxRenderer:
    def __init__(self, width: int = 720, height: int = 1280):
        self.width = width
        self.height = height
        os.environ.setdefault("LIBGL_ALWAYS_SOFTWARE", "1")
        os.environ.setdefault("EGL_PLATFORM", "surfaceless")

        try:
            self.ctx = moderngl.create_standalone_context(backend="egl")
        except Exception:
            self.ctx = moderngl.create_standalone_context()

        self.ctx.enable(moderngl.DEPTH_TEST)
        self.prog = self.ctx.program(vertex_shader=VERT_SHADER, fragment_shader=FRAG_SHADER)

        self.fbo_color = self.ctx.texture((width, height), 3)
        self.fbo_depth = self.ctx.depth_renderbuffer((width, height))
        self.fbo = self.ctx.framebuffer(color_attachments=[self.fbo_color], depth_attachment=self.fbo_depth)

        self.box_vao = self._make_vao(make_box_mesh())
        self.head_vao = self._make_vao(make_roblox_head_mesh())
        self.cyl_vao = self._make_vao(make_cylinder_mesh())

        self.textures: Dict[str, moderngl.Texture] = {}
        self._init_textures()

    def _make_vao(self, verts: np.ndarray) -> moderngl.VertexArray:
        vbo = self.ctx.buffer(verts.tobytes())
        return self.ctx.vertex_array(self.prog, [(vbo, "3f 3f 2f", "in_pos", "in_norm", "in_uv")])

    def _upload_tex(self, name: str, img: Image.Image) -> None:
        img = img.convert("RGB").transpose(Image.FLIP_TOP_BOTTOM)
        tex = self.ctx.texture(img.size, 3, img.tobytes())
        tex.build_mipmaps()
        tex.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
        self.textures[name] = tex

    def _init_textures(self) -> None:
        self._upload_tex("white", tex_solid((245, 245, 245), 4))
        self._upload_tex("wood_floor", tex_wood((156, 82, 32), 7))
        self._upload_tex("wood_dark", tex_wood((92, 46, 20), 6))
        self._upload_tex("wood_blue", tex_wood((24, 76, 146), 6))
        self._upload_tex("grass", tex_roblox_grass())
        self._upload_tex("concrete", tex_concrete((186, 192, 198)))
        self._upload_tex("asphalt", tex_solid((44, 48, 54), 14))
        self._upload_tex("brick_cream", tex_brick((216, 208, 192), (168, 160, 148)))
        self._upload_tex("brick_dark", tex_brick((66, 70, 86), (42, 45, 56)))
        self._upload_tex("wall_green", tex_fabric((88, 192, 118), 8))
        self._upload_tex("wall_blue", tex_fabric((116, 168, 190), 8))
        self._upload_tex("wall_cream", tex_fabric((212, 204, 184), 8))
        self._upload_tex("blanket_red", tex_fabric((214, 40, 40), 14))
        self._upload_tex("rug_green", tex_studs((72, 162, 82), 6))
        self._upload_tex("clock_face", tex_clock_face())

        self._upload_tex("mc_shirt", tex_stripes((242, 182, 28), (242, 236, 218), 10))
        self._upload_tex("mc_pants", tex_denim((28, 80, 178)))
        self._upload_tex("friend_jacket", tex_jacket((26, 28, 34), (40, 168, 238)))
        self._upload_tex("friend_sleeve", tex_fabric((28, 32, 38), 10))
        self._upload_tex("elder_shirt", tex_fabric((38, 188, 168), 12))
        self._upload_tex("guard_coat", tex_stripes((38, 42, 48), (54, 58, 66), 12))
        self._upload_tex("hair_red", tex_hair((148, 28, 18)))
        self._upload_tex("hair_brown", tex_hair((132, 64, 24)))
        self._upload_tex("hair_silver", tex_hair((214, 224, 232)))
        self._upload_tex("hat_tan", tex_fabric((142, 116, 86), 10))

        for expr in ("smile", "talking", "angry", "shocked", "worried", "sad", "creepy"):
            self._upload_tex(f"face_yellow_{expr}", tex_roblox_face((248, 204, 108), expr))
            self._upload_tex(f"face_peach_{expr}", tex_roblox_face((244, 200, 162), expr))
            self._upload_tex(f"face_orange_{expr}", tex_roblox_face((242, 160, 54), expr))

    def _draw(self, vao: moderngl.VertexArray, model: np.ndarray, tex_name: str = "white",
              tint=(1.0, 1.0, 1.0), emissive: float = 0.0, edge_ao: float = 1.0) -> None:
        self.textures[tex_name].use(0)
        self.prog["u_tex"].value = 0
        self.prog["u_model"].write(model.T.tobytes())
        self.prog["u_tint"].value = tint
        self.prog["u_emissive"].value = emissive
        self.prog["u_edge_ao"].value = edge_ao
        vao.render()

    def _box(self, pos, size, rot=(0, 0, 0), tex="white", tint=(1, 1, 1), emissive=0.0, edge_ao=1.0):
        m = mat4_translate(*pos)
        if rot[1]:
            m = m @ mat4_rot_y(rot[1])
        if rot[0]:
            m = m @ mat4_rot_x(rot[0])
        if rot[2]:
            m = m @ mat4_rot_z(rot[2])
        m = m @ mat4_scale(*size)
        self._draw(self.box_vao, m, tex, tint, emissive, edge_ao)

    def _cyl(self, pos, radius, height, rot=(0, 0, 0), tex="white", tint=(1, 1, 1), emissive=0.0, edge_ao=0.0):
        m = mat4_translate(*pos)
        if rot[1]:
            m = m @ mat4_rot_y(rot[1])
        if rot[0]:
            m = m @ mat4_rot_x(rot[0])
        if rot[2]:
            m = m @ mat4_rot_z(rot[2])
        m = m @ mat4_scale(radius * 2.0, height, radius * 2.0)
        self._draw(self.cyl_vao, m, tex, tint, emissive, edge_ao)

    @staticmethod
    def sanitize_characters(characters: List[dict], set_name: str) -> List[dict]:
        out = []
        for ch in characters:
            c = dict(ch)
            pos = list(c.get("pos", [0.0, 0.0, 0.0]))
            if len(pos) < 3:
                pos = [0.0, 0.0, 0.0]
            if set_name == "bedroom" and c.get("action") == "sit":
                pos[1] = 1.65
                pos[2] = -2.1
            else:
                pos[1] = max(0.0, float(pos[1]))
            c["pos"] = [float(pos[0]), float(pos[1]), float(pos[2])]
            out.append(c)

        for _ in range(3):
            for i in range(len(out)):
                for j in range(i + 1, len(out)):
                    pi, pj = out[i]["pos"], out[j]["pos"]
                    dz = abs(pi[2] - pj[2])
                    dx = pj[0] - pi[0]
                    if dz < 2.2 and abs(dx) < 3.8:
                        push = (3.8 - abs(dx)) * 0.52
                        if dx >= 0:
                            pi[0] -= push
                            pj[0] += push
                        else:
                            pi[0] += push
                            pj[0] -= push
        return out

    def draw_r6_character(self, char_cfg: dict, t: float, speaking: bool = False) -> None:
        role = char_cfg.get("role", "mc")
        x, y, z = char_cfg.get("pos", [0.0, 0.0, 0.0])
        yaw = float(char_cfg.get("yaw", 0.0))
        action = char_cfg.get("action", "idle")
        expr = char_cfg.get("face", "smile")

        presets = {
            "mc": {
                "skin": "yellow", "skin_rgb": (0.97, 0.80, 0.42),
                "shirt_tex": "mc_shirt", "arm_tex": "mc_shirt", "pants_tex": "mc_pants",
                "hair_style": "spiky", "hair_tex": "hair_red",
            },
            "friend": {
                "skin": "peach", "skin_rgb": (0.95, 0.78, 0.63),
                "shirt_tex": "friend_jacket", "arm_tex": "friend_sleeve", "pants_tex": "friend_sleeve",
                "hair_style": "bacon", "hair_tex": "hair_brown",
            },
            "elder": {
                "skin": "peach", "skin_rgb": (0.95, 0.80, 0.68),
                "shirt_tex": "elder_shirt", "arm_tex": "elder_shirt", "pants_tex": "friend_sleeve",
                "hair_style": "bun", "hair_tex": "hair_silver",
            },
            "guard": {
                "skin": "orange", "skin_rgb": (0.95, 0.63, 0.21),
                "shirt_tex": "guard_coat", "arm_tex": "guard_coat", "pants_tex": "friend_sleeve",
                "hair_style": "hat", "hair_tex": "hat_tan",
            },
        }
        p = presets.get(role, presets["mc"])

        if speaking and expr not in ("shocked", "creepy"):
            if int(t * 7.5) % 2 == 0:
                expr = "talking"

        l_leg_x = r_leg_x = l_arm_x = r_arm_x = l_arm_z = r_arm_z = 0.0
        head_yaw = head_pitch = bob_y = move_z = 0.0

        if action == "walk":
            phase = t * 7.0
            l_leg_x = math.sin(phase) * 30.0
            r_leg_x = -math.sin(phase) * 30.0
            l_arm_x = -math.sin(phase) * 24.0
            r_arm_x = math.sin(phase) * 24.0
            bob_y = abs(math.sin(phase)) * 0.12
            move_z = min(t * 0.65, 2.2)
        elif action == "talk":
            bob_y = math.sin(t * 4.0) * 0.04
            r_arm_x = -32.0 + math.sin(t * 6.0) * 14.0
            l_arm_x = -14.0 + math.cos(t * 4.8) * 10.0
            head_yaw = math.sin(t * 3.0) * 7.0
            head_pitch = math.sin(t * 5.0) * 4.0
        elif action == "shock":
            l_arm_x = -72.0 + math.sin(t * 12.0) * 5.0
            r_arm_x = -72.0 - math.sin(t * 12.0) * 5.0
            l_arm_z, r_arm_z, head_pitch = 38.0, -38.0, -6.0
        elif action == "wave":
            r_arm_x = -145.0
            r_arm_z = -24.0 + math.sin(t * 9.0) * 18.0
            head_yaw = math.sin(t * 4.0) * 7.0
        elif action == "knock":
            r_arm_x = -85.0 + abs(math.sin(t * 8.0)) * 22.0
            head_pitch = 4.0
        elif action == "sit":
            l_leg_x = r_leg_x = -88.0
            l_arm_x = -20.0 + math.sin(t * 2.5) * 4.0
            r_arm_x = -20.0 - math.sin(t * 2.5) * 4.0
        elif action == "lantern":
            r_arm_x = -78.0 + math.sin(t * 2.5) * 4.0
            l_leg_x = math.sin(t * 5.5) * 22.0
            r_leg_x = -math.sin(t * 5.5) * 22.0
            bob_y = abs(math.sin(t * 5.5)) * 0.09
            move_z = min(t * 0.55, 1.8)
        else:
            bob_y = math.sin(t * 2.4) * 0.03
            l_arm_z = 5.0 + math.sin(t * 2.0) * 2.0
            r_arm_z = -5.0 - math.sin(t * 2.0) * 2.0
            head_yaw = math.sin(t * 1.4) * 5.0

        rad = math.radians(yaw)
        wx = x + math.sin(rad) * move_z
        wz = z + math.cos(rad) * move_z
        root = mat4_translate(wx, y + bob_y, wz) @ mat4_rot_y(yaw)

        self._draw(self.box_vao, root @ mat4_translate(0.0, 3.0, 0.0) @ mat4_scale(2.0, 2.0, 1.0), p["shirt_tex"])

        for sx, ang in [(-0.5, l_leg_x), (0.5, r_leg_x)]:
            m_leg = root @ mat4_translate(sx, 2.0, 0.0) @ mat4_rot_x(ang) @ mat4_translate(0.0, -0.82, 0.0) @ mat4_scale(0.95, 1.64, 0.98)
            self._draw(self.box_vao, m_leg, p["pants_tex"])
            m_shoe = root @ mat4_translate(sx, 2.0, 0.0) @ mat4_rot_x(ang) @ mat4_translate(0.0, -1.82, 0.04) @ mat4_scale(0.99, 0.36, 1.08)
            shoe_col = (0.82, 0.16, 0.16) if role == "mc" else (0.16, 0.16, 0.20)
            self._draw(self.box_vao, m_shoe, "white", shoe_col)

        for sx, ax, az, is_right in [(-1.5, l_arm_x, l_arm_z, False), (1.5, r_arm_x, r_arm_z, True)]:
            arm_pivot = root @ mat4_translate(sx, 3.85, 0.0) @ mat4_rot_x(ax) @ mat4_rot_z(az)
            self._draw(self.box_vao, arm_pivot @ mat4_translate(0.0, -0.78, 0.0) @ mat4_scale(0.96, 1.60, 0.96), p["arm_tex"])
            self._draw(self.box_vao, arm_pivot @ mat4_translate(0.0, -1.75, 0.0) @ mat4_scale(0.97, 0.36, 0.97), "white", p["skin_rgb"])
            if is_right and (role == "guard" or action == "lantern"):
                self._draw(self.box_vao, arm_pivot @ mat4_translate(0.0, -2.08, 0.45) @ mat4_scale(0.45, 0.65, 0.45), "white", (1.0, 0.78, 0.25), emissive=1.0, edge_ao=0.0)
                self._draw(self.box_vao, arm_pivot @ mat4_translate(0.0, -1.70, 0.45) @ mat4_scale(0.55, 0.12, 0.55), "white", (0.12, 0.12, 0.14))

        head_root = root @ mat4_translate(0.0, 4.62, 0.0) @ mat4_rot_y(head_yaw) @ mat4_rot_x(head_pitch)
        face_tex = f"face_{p['skin']}_{expr}"
        if face_tex not in self.textures:
            face_tex = f"face_{p['skin']}_smile"
        self._draw(self.head_vao, head_root @ mat4_scale(1.22, 1.24, 1.22), face_tex, edge_ao=0.0)

        hs, ht = p["hair_style"], p["hair_tex"]
        if hs == "spiky":
            self._draw(self.box_vao, head_root @ mat4_translate(0, 0.62, -0.05) @ mat4_scale(1.28, 0.34, 1.28), ht)
            for sx, rz in [(-0.35, 18), (0.0, 4), (0.35, -18)]:
                self._draw(self.box_vao, head_root @ mat4_translate(sx, 0.84, 0.12) @ mat4_rot_z(rz) @ mat4_scale(0.32, 0.36, 0.35), ht)
        elif hs == "bacon":
            self._draw(self.box_vao, head_root @ mat4_translate(0, 0.60, -0.08) @ mat4_scale(1.36, 0.38, 1.36), ht)
            for sx in (-0.42, -0.14, 0.14, 0.42):
                self._draw(self.box_vao, head_root @ mat4_translate(sx, 0.42, 0.52) @ mat4_rot_x(18) @ mat4_scale(0.24, 0.52, 0.22), ht)
            self._draw(self.box_vao, head_root @ mat4_translate(0, 0.20, -0.58) @ mat4_scale(1.26, 0.72, 0.26), ht)
        elif hs == "bun":
            self._draw(self.box_vao, head_root @ mat4_translate(0, 0.58, -0.05) @ mat4_scale(1.38, 0.42, 1.36), ht)
            self._draw(self.box_vao, head_root @ mat4_translate(0, 0.96, -0.10) @ mat4_scale(0.68, 0.52, 0.68), ht)
            self._draw(self.box_vao, head_root @ mat4_translate(-0.62, 0.15, 0.0) @ mat4_scale(0.28, 0.85, 0.85), ht)
            self._draw(self.box_vao, head_root @ mat4_translate(0.62, 0.15, 0.0) @ mat4_scale(0.28, 0.85, 0.85), ht)
        elif hs == "hat":
            self._draw(self.cyl_vao, head_root @ mat4_translate(0, 0.54, 0) @ mat4_scale(1.95, 0.12, 1.95), ht, edge_ao=0.0)
            self._draw(self.cyl_vao, head_root @ mat4_translate(0, 0.82, 0) @ mat4_scale(1.32, 0.55, 1.32), ht, edge_ao=0.0)

    def draw_set(self, set_name: str, t: float, door_open: float = 0.0) -> None:
        if set_name == "bedroom":
            self._box((0, -0.25, 0), (18, 0.5, 18), tex="wood_floor")
            self._box((0, 5.0, -5.5), (18, 10, 0.5), tex="wall_green")
            self._box((0, 0.35, -5.18), (18, 0.7, 0.16), tex="wood_dark")
            self._box((-7.5, 5.0, 0), (0.5, 10, 18), tex="wall_blue")
            self._box((7.5, 5.0, 0), (0.5, 10, 18), tex="wall_green")
            self._box((3.2, 6.0, -5.15), (2.2, 2.8, 0.14), tex="wood_blue")
            self._box((3.2, 6.0, -5.05), (1.6, 2.1, 0.10), tex="mc_shirt")
            self._box((0, 0.65, -3.2), (5.6, 1.3, 3.8), tex="wood_dark")
            self._box((0, 1.48, -3.1), (5.2, 0.45, 3.5), tex="blanket_red")
            self._box((0, 1.92, -4.3), (2.8, 0.48, 1.1), tex="wall_cream")
            self._box((0, 0.04, 1.5), (6.8, 0.08, 3.6), tex="rug_green")
            self._box((-3.8, 5.8, -5.15), (3.2, 3.4, 0.18), tex="white", tint=(0.05, 0.08, 0.18), emissive=1.0)
            self._box((-3.8, 6.8, -5.00), (3.4, 1.2, 0.15), tex="wall_blue")

        elif set_name == "living_room_door":
            self._box((0, -0.25, 0), (20, 0.5, 20), tex="wood_floor")
            self._box((-5.8, 5.0, -4.0), (8.0, 10, 0.5), tex="wall_cream")
            self._box((5.8, 5.0, -4.0), (8.0, 10, 0.5), tex="wall_cream")
            self._box((0, 8.2, -4.0), (3.8, 3.6, 0.5), tex="wall_cream")
            self._box((-5.8, 0.35, -3.7), (8.0, 0.7, 0.15), tex="wood_dark")
            self._box((5.8, 0.35, -3.7), (8.0, 0.7, 0.15), tex="wood_dark")
            self._box((-1.95, 3.2, -3.95), (0.34, 6.6, 0.65), tex="wood_floor")
            self._box((1.95, 3.2, -3.95), (0.34, 6.6, 0.65), tex="wood_floor")
            self._box((0.0, 6.45, -3.95), (4.2, 0.36, 0.65), tex="wood_floor")
            swing = door_open * 82.0
            m_door = mat4_translate(-1.8, 3.2, -4.0) @ mat4_rot_y(swing) @ mat4_translate(1.8, 0.0, 0.0) @ mat4_scale(3.6, 6.4, 0.22)
            self._draw(self.box_vao, m_door, "wood_blue")
            m_knob = mat4_translate(-1.8, 3.0, -4.0) @ mat4_rot_y(swing) @ mat4_translate(3.15, 0.0, 0.18) @ mat4_scale(0.24, 0.24, 0.24)
            self._draw(self.box_vao, m_knob, "white", (0.95, 0.78, 0.22))
            self._box((0, -0.25, -18), (40, 0.5, 24), tex="asphalt")
            self._box((-5.0, 4.5, -16), (7, 9, 6), tex="brick_dark", tint=(1.2, 0.9, 0.65))
            self._box((-5.0, 5.0, -12.9), (1.8, 2.0, 0.15), tex="white", tint=(1.0, 0.85, 0.25), emissive=1.0, edge_ao=0.0)
            self._box((5.5, 4.0, -17), (7, 8, 6), tex="brick_dark")
            self._box((5.5, 4.8, -13.9), (1.8, 2.0, 0.15), tex="white", tint=(1.0, 0.82, 0.20), emissive=1.0, edge_ao=0.0)
            for step in range(6):
                self._box((-5.5, 0.4 + step * 0.65, -2.5 + step * 0.6), (2.4, 0.6, 0.7), tex="wood_dark")

        elif set_name == "street_day":
            self._box((0, -0.25, -8), (60, 0.5, 30), tex="grass")
            self._box((0, 0.02, 1.5), (60, 0.25, 5.2), tex="concrete")
            self._box((0, -0.05, 8.5), (60, 0.15, 9.0), tex="asphalt")
            self._box((-8.0, 5.0, -7.5), (12, 10, 8), tex="brick_cream")
            self._box((-8.0, 4.0, -3.4), (7.5, 5.5, 0.2), tex="wall_blue", tint=(0.68, 0.90, 1.0))
            self._box((8.5, 4.8, -7.5), (11, 9.6, 8), tex="brick_cream", tint=(0.92, 0.96, 0.94))
            self._box((8.5, 9.8, -7.5), (11.6, 0.8, 8.6), tex="rug_green")
            colors = [(0.95, 0.2, 0.2), (0.98, 0.82, 0.15), (0.18, 0.72, 0.95), (0.2, 0.85, 0.35)]
            for i in range(-12, 13, 2):
                self._box((i * 0.9, 6.8 + math.sin(i * 0.4) * 0.2, -2.5), (0.55, 0.9, 0.08),
                          rot=(0, 0, 12 if i % 2 else -12), tex="white", tint=colors[i % len(colors)])

        elif set_name == "street_night":
            self._box((0, -0.25, -10), (60, 0.5, 40), tex="grass", tint=(0.35, 0.45, 0.38))
            self._box((0, 0.02, 1.0), (60, 0.25, 5.0), tex="concrete", tint=(0.68, 0.58, 0.45))
            self._box((0, -0.05, 8.0), (60, 0.15, 9.0), tex="asphalt")
            for hx in (-14, -4, 6, 16):
                self._box((hx, 4.5, -8.5), (8.0, 9.0, 7.0), tex="brick_dark")
                self._box((hx - 1.8, 5.2, -4.9), (1.8, 2.0, 0.15), tex="white", tint=(1.0, 0.85, 0.28), emissive=1.0, edge_ao=0.0)
                self._box((hx + 1.8, 5.2, -4.9), (1.8, 2.0, 0.15), tex="white", tint=(0.25, 0.42, 0.68), emissive=1.0, edge_ao=0.0)
                self._box((hx, 1.0, -3.5), (7.5, 1.8, 0.25), tex="wood_floor")
            for lx in (-8.5, 1.5, 11.5):
                self._cyl((lx, 4.2, -1.8), 0.14, 8.4, tex="white", tint=(0.18, 0.20, 0.24))
                self._box((lx, 8.5, -1.8), (0.7, 0.8, 0.7), tex="white", tint=(1.0, 0.72, 0.22), emissive=1.0, edge_ao=0.0)
            self._cyl((6.0, 16.0, -28.0), 2.4, 0.3, rot=(90, 0, 0), tex="white", tint=(0.92, 0.96, 1.0), emissive=1.0)
            for sx, sy in [(-12, 15), (-7, 18), (-2, 14), (2, 19), (11, 16), (-10, 12), (14, 13)]:
                self._box((sx, sy, -30), (0.22, 0.22, 0.22), tex="white", tint=(1, 1, 1), emissive=1.0, edge_ao=0.0)

        elif set_name == "clock_closeup":
            self._box((0, 4.0, -2.0), (16, 16, 0.5), tex="wall_green", tint=(0.92, 1.0, 0.94), edge_ao=0.0)
            self._cyl((0, 4.0, -1.6), 3.3, 0.22, rot=(90, 0, 0), tex="clock_face", emissive=1.0)
            min_ang = 38.0 - min(t * 14.0, 38.0)
            hr_ang = 24.0 - min(t * 4.0, 24.0)
            m_min = mat4_translate(0, 4.0, -1.35) @ mat4_rot_z(min_ang) @ mat4_translate(0, 1.05, 0) @ mat4_scale(0.22, 2.2, 0.12)
            m_hr = mat4_translate(0, 4.0, -1.24) @ mat4_rot_z(hr_ang) @ mat4_translate(0, 0.72, 0) @ mat4_scale(0.28, 1.5, 0.12)
            self._draw(self.box_vao, m_min, "white", (0.06, 0.06, 0.08), emissive=1.0, edge_ao=0.0)
            self._draw(self.box_vao, m_hr, "white", (0.06, 0.06, 0.08), emissive=1.0, edge_ao=0.0)
            self._cyl((0, 4.0, -1.16), 0.24, 0.16, rot=(90, 0, 0), tex="white", tint=(0.1, 0.1, 0.12), emissive=1.0)

        else:
            self._cyl((0.5, 14.0, -18.0), 3.2, 0.3, rot=(90, 0, 0), tex="white", tint=(0.90, 0.95, 1.0), emissive=1.0)
            for sx, sy in [(-8, 12), (-5, 16), (6, 15), (9, 11), (-9, 8), (7, 9), (-3, 18), (4, 18)]:
                self._box((sx, sy, -20), (0.2, 0.2, 0.2), tex="white", tint=(1, 1, 1), emissive=1.0, edge_ao=0.0)
            self._box((-2.2, 5.0, -6.0), (0.9, 14.0, 0.9), tex="wood_dark", tint=(0.85, 0.42, 0.28))
            self._box((2.2, 5.0, -6.0), (0.9, 14.0, 0.9), tex="wood_dark", tint=(0.85, 0.42, 0.28))
            self._box((0.0, 11.6, -6.0), (6.0, 1.0, 1.2), tex="wood_dark", tint=(0.85, 0.42, 0.28))
            swing = math.sin(t * 5.0) * 32.0
            bell_m = mat4_translate(0, 11.0, -6.0) @ mat4_rot_z(swing) @ mat4_translate(0, -1.6, 0) @ mat4_scale(2.8, 2.4, 2.8)
            self._draw(self.cyl_vao, bell_m, "wood_floor", (1.1, 0.65, 0.35), edge_ao=0.0)

    def get_camera(self, cam_name: str, t: float, duration: float, characters: List[dict]) -> Tuple[tuple, tuple]:
        frac = min(max(t / max(duration, 0.1), 0.0), 1.0)
        anchor = characters[0]["pos"] if characters else [0.0, 0.0, 0.0]
        ax, ay, az = anchor

        if cam_name == "closeup_mc":
            return ((ax + 0.3, ay + 4.2, az + 6.6 - frac * 0.9), (ax, ay + 3.6, az))
        elif cam_name == "medium_mc":
            return ((ax + 0.6, ay + 4.1, az + 9.4 - frac * 1.0), (ax, ay + 3.0, az))
        elif cam_name == "two_shot":
            return ((0.0 + frac * 0.7, 4.1, 11.4 - frac * 1.0), (0.0, 3.2, 0.5))
        elif cam_name == "over_shoulder":
            return ((ax - 3.4 + frac * 0.6, ay + 4.8, az + 7.6), (ax + 1.0, ay + 3.8, az - 2.0))
        elif cam_name == "wide_street":
            return ((-4.8 + frac * 3.8, 4.5, 12.2 - frac * 1.2), (0.0, 3.0, -1.0))
        elif cam_name == "door_reveal":
            return ((0.6 - frac * 0.6, 4.3, 8.8 - frac * 1.0), (0.0, 3.5, -3.5))
        elif cam_name == "clock_zoom":
            return ((0.0, 4.0, 7.6 - frac * 1.8), (0.0, 4.0, -1.5))
        elif cam_name == "low_angle_tower":
            return ((-1.2 + frac * 1.5, 2.2, 5.8 - frac * 1.2), (0.2, 10.5, -7.5))
        else:
            return ((ax + 0.5, ay + 4.2, az + 8.8 - frac * 1.2), (ax, ay + 3.3, az))

    def _set_lighting(self, set_name: str):
        if set_name == "bedroom":
            return ((0.4, 0.9, 0.7), (0.86, 0.84, 0.78), (0.38, 0.40, 0.38), 0.0, (0, 7.0, 2.5), 0.60)
        elif set_name == "living_room_door":
            return ((0.3, 0.8, 0.6), (0.85, 0.80, 0.68), (0.38, 0.36, 0.34), 0.015, (0.0, 5.5, 1.0), 1.6)
        elif set_name == "street_day":
            return ((0.5, 0.95, 0.6), (0.95, 0.92, 0.86), (0.46, 0.50, 0.56), 0.0, (0, 0, 0), 0.0)
        elif set_name == "street_night":
            return ((0.2, 0.8, 0.4), (0.35, 0.42, 0.68), (0.20, 0.24, 0.36), 0.022, (1.5, 5.5, 1.5), 3.6)
        elif set_name == "clock_closeup":
            return ((0.0, 0.0, 1.0), (1.0, 1.0, 1.0), (0.70, 0.70, 0.70), 0.0, (0, 0, 0), 0.0)
        else:
            return ((0.3, 0.5, 0.8), (0.65, 0.45, 0.35), (0.22, 0.22, 0.30), 0.012, (0, 9.0, -4.0), 2.5)

    def render_scene_mp4(self, scene_cfg: dict, duration: float, out_mp4: str, fps: int = 30) -> None:
        total_frames = max(int(round(duration * fps)), fps)
        set_name = scene_cfg.get("set", "street_day")
        cam_name = scene_cfg.get("camera", "medium_mc")
        raw_chars = scene_cfg.get("characters", [{"role": "mc", "pos": [0, 0, 0], "yaw": 0, "action": "talk", "face": "smile"}])
        characters = self.sanitize_characters(raw_chars, set_name)
        speaking_role = scene_cfg.get("speaking_role", "mc")
        door_anim = bool(scene_cfg.get("door_open", False))

        ffmpeg_cmd = [
            "ffmpeg", "-y",
            "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{self.width}x{self.height}", "-r", str(fps), "-i", "-",
            "-vf", "vflip,scale=1080:1920:flags=lanczos",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
            "-pix_fmt", "yuv420p", "-r", str(fps), out_mp4,
        ]
        proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)
        proj = mat4_perspective(54.0, self.width / float(self.height), 0.1, 120.0)

        sky_map = {
            "bedroom": (0.36, 0.76, 0.48),
            "living_room_door": (0.03, 0.04, 0.10),
            "street_day": (0.34, 0.70, 0.96),
            "street_night": (0.02, 0.03, 0.09),
            "clock_closeup": (0.75, 0.96, 0.80),
            "bell_tower": (0.02, 0.04, 0.11),
        }
        sky = sky_map.get(set_name, (0.34, 0.70, 0.96))
        light_cfg = self._set_lighting(set_name)

        for frame_idx in range(total_frames):
            t = frame_idx / float(fps)
            door_open = min(t / 1.1, 1.0) if door_anim else 0.0

            self.fbo.use()
            self.ctx.viewport = (0, 0, self.width, self.height)
            self.ctx.clear(sky[0], sky[1], sky[2], 1.0, depth=1.0)

            eye, target = self.get_camera(cam_name, t, duration, characters)
            vp = proj @ mat4_look_at(eye, target)
            self.prog["u_vp"].write(vp.T.tobytes())
            self.prog["u_cam_pos"].value = eye
            self.prog["u_light_dir"].value = light_cfg[0]
            self.prog["u_light_color"].value = light_cfg[1]
            self.prog["u_ambient_color"].value = light_cfg[2]
            self.prog["u_fog_color"].value = sky
            self.prog["u_fog_density"].value = light_cfg[3]
            self.prog["u_point_pos"].value = light_cfg[4]
            self.prog["u_point_color"].value = (1.0, 0.78, 0.42)
            self.prog["u_point_strength"].value = light_cfg[5]

            self.draw_set(set_name, t, door_open=door_open)
            if set_name not in ("clock_closeup", "bell_tower"):
                for ch in characters:
                    self.draw_r6_character(ch, t, speaking=(ch.get("role") == speaking_role))

            proc.stdin.write(self.fbo.read(components=3, alignment=1))

        proc.stdin.close()
        ret = proc.wait()
        if ret != 0:
            raise RuntimeError(f"FFmpeg failed encoding 3D scene {out_mp4} (exit {ret})")

    def release(self) -> None:
        self.fbo.release()
        self.fbo_color.release()
        self.fbo_depth.release()
        self.ctx.release()
