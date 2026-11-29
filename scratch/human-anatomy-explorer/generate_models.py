"""High-detail procedural anatomical 3D GLB (glTF 2.0) asset generator.

Builds 11 valid binary .glb files in assets/models/ covering 10 anatomical
systems plus the translucent integumentary body contour, totaling 98 named
3D mesh structures with smooth normals, UV texture coordinates, and PBR materials.
"""

from __future__ import annotations

import json
import math
import struct
from pathlib import Path
from typing import Callable

import numpy as np


# ---------------------------------------------------------------------------
# Mesh container & smooth geometry primitives (with UVs)
# ---------------------------------------------------------------------------


class MeshPart:
    """Stores triangle mesh geometry in float32/uint32 arrays with UVs."""

    def __init__(self, positions: np.ndarray, indices: np.ndarray, uvs: np.ndarray | None = None):
        self.positions = np.asarray(positions, dtype=np.float32).reshape(-1, 3)
        self.indices = np.asarray(indices, dtype=np.uint32).reshape(-1)
        if uvs is None:
            self.uvs = np.zeros((len(self.positions), 2), dtype=np.float32)
        else:
            self.uvs = np.asarray(uvs, dtype=np.float32).reshape(-1, 2)

    @staticmethod
    def merge(parts: list["MeshPart"]) -> "MeshPart":
        if not parts:
            return MeshPart(
                np.zeros((0, 3), dtype=np.float32),
                np.zeros((0,), dtype=np.uint32),
                np.zeros((0, 2), dtype=np.float32),
            )
        pos_list, idx_list, uv_list = [], [], []
        offset = 0
        for p in parts:
            if len(p.positions) == 0 or len(p.indices) == 0:
                continue
            pos_list.append(p.positions)
            uv_list.append(p.uvs)
            idx_list.append(p.indices + offset)
            offset += len(p.positions)
        if not pos_list:
            return MeshPart(
                np.zeros((0, 3), dtype=np.float32),
                np.zeros((0,), dtype=np.uint32),
                np.zeros((0, 2), dtype=np.float32),
            )
        return MeshPart(np.vstack(pos_list), np.concatenate(idx_list), np.vstack(uv_list))

    def compute_normals(self) -> np.ndarray:
        """Compute smooth area-weighted vertex normals."""
        v = self.positions
        tris = self.indices.reshape(-1, 3)
        normals = np.zeros_like(v, dtype=np.float32)
        v0, v1, v2 = v[tris[:, 0]], v[tris[:, 1]], v[tris[:, 2]]
        fn = np.cross(v1 - v0, v2 - v0)
        np.add.at(normals, tris[:, 0], fn)
        np.add.at(normals, tris[:, 1], fn)
        np.add.at(normals, tris[:, 2], fn)
        lengths = np.linalg.norm(normals, axis=1, keepdims=True)
        lengths = np.where(lengths < 1e-8, 1.0, lengths)
        return (normals / lengths).astype(np.float32)

    def mirror_x(self) -> "MeshPart":
        mirrored = self.positions.copy()
        mirrored[:, 0] = -mirrored[:, 0]
        tris = self.indices.reshape(-1, 3)[:, [0, 2, 1]].reshape(-1)
        return MeshPart(mirrored, tris, self.uvs.copy())

    def translate(self, dx: float, dy: float, dz: float) -> "MeshPart":
        p = self.positions.copy()
        p += np.array([dx, dy, dz], dtype=np.float32)
        return MeshPart(p, self.indices.copy(), self.uvs.copy())


def catmull_rom_spline(points: list[tuple[float, float, float]], samples_per_seg: int = 8) -> np.ndarray:
    pts = np.asarray(points, dtype=np.float64)
    if len(pts) < 2:
        return pts
    if len(pts) == 2:
        t = np.linspace(0.0, 1.0, samples_per_seg + 1)[:, None]
        return pts[0] * (1 - t) + pts[1] * t

    padded = np.vstack([2 * pts[0] - pts[1], pts, 2 * pts[-1] - pts[-2]])
    out = []
    for i in range(1, len(padded) - 2):
        p0, p1, p2, p3 = padded[i - 1], padded[i], padded[i + 1], padded[i + 2]
        n = samples_per_seg + (1 if i == len(padded) - 3 else 0)
        ts = np.linspace(0.0, 1.0, n, endpoint=(i == len(padded) - 3))
        for t in ts:
            t2 = t * t
            t3 = t2 * t
            val = 0.5 * (
                (2.0 * p1)
                + (-p0 + p2) * t
                + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
                + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3
            )
            out.append(val)
    return np.asarray(out, dtype=np.float64)


def sweep_tube(
    points: list[tuple[float, float, float]] | np.ndarray,
    radii: list[float | tuple[float, float]] | float,
    radial_segs: int = 16,
    cap_ends: bool = True,
    spline_samples: int = 0,
    profile_fn: Callable[[float, float, float, float], tuple[float, float]] | None = None,
) -> MeshPart:
    """Sweep an elliptical/modulated cross-section along a 3D curve with clean UVs."""
    pts = np.asarray(points, dtype=np.float64)
    if spline_samples > 0 and len(pts) >= 2:
        raw_pts = pts
        pts = catmull_rom_spline([tuple(p) for p in raw_pts], samples_per_seg=spline_samples)
        if isinstance(radii, (int, float)):
            radii_arr = np.full((len(pts), 2), float(radii))
        else:
            r_in = np.asarray([(r, r) if isinstance(r, (int, float)) else r for r in radii], dtype=np.float64)
            t_old = np.linspace(0.0, 1.0, len(r_in))
            t_new = np.linspace(0.0, 1.0, len(pts))
            radii_arr = np.stack(
                [np.interp(t_new, t_old, r_in[:, 0]), np.interp(t_new, t_old, r_in[:, 1])],
                axis=1,
            )
    else:
        if isinstance(radii, (int, float)):
            radii_arr = np.full((len(pts), 2), float(radii))
        else:
            r_in = np.asarray([(r, r) if isinstance(r, (int, float)) else r for r in radii], dtype=np.float64)
            if len(r_in) != len(pts):
                t_old = np.linspace(0.0, 1.0, len(r_in))
                t_new = np.linspace(0.0, 1.0, len(pts))
                radii_arr = np.stack(
                    [np.interp(t_new, t_old, r_in[:, 0]), np.interp(t_new, t_old, r_in[:, 1])],
                    axis=1,
                )
            else:
                radii_arr = r_in

    n_pts = len(pts)
    tangents = np.zeros_like(pts)
    tangents[0] = pts[1] - pts[0]
    tangents[-1] = pts[-1] - pts[-2]
    if n_pts > 2:
        tangents[1:-1] = pts[2:] - pts[:-2]
    norms = np.linalg.norm(tangents, axis=1, keepdims=True)
    tangents = tangents / np.where(norms < 1e-9, 1.0, norms)

    t0 = tangents[0]
    ref = np.array([1.0, 0.0, 0.0]) if abs(t0[0]) < 0.85 else np.array([0.0, 0.0, 1.0])
    n_vec = np.cross(t0, ref)
    n_vec /= np.linalg.norm(n_vec)
    b_vec = np.cross(t0, n_vec)

    angles = np.linspace(0.0, 2.0 * math.pi, radial_segs, endpoint=False)
    verts, uvs = [], []
    for i in range(n_pts):
        if i > 0:
            t_prev = tangents[i - 1]
            t_curr = tangents[i]
            axis = np.cross(t_prev, t_curr)
            axis_len = np.linalg.norm(axis)
            if axis_len > 1e-7:
                axis /= axis_len
                angle = math.acos(max(-1.0, min(1.0, float(np.dot(t_prev, t_curr)))))
                c, s = math.cos(angle), math.sin(angle)
                n_vec = n_vec * c + np.cross(axis, n_vec) * s + axis * np.dot(axis, n_vec) * (1 - c)
                n_vec /= np.linalg.norm(n_vec)
                b_vec = np.cross(t_curr, n_vec)

        v_coord = i / max(1, n_pts - 1)
        rx, rz = radii_arr[i]
        for j, theta in enumerate(angles):
            lrx, lrz = rx, rz
            if profile_fn is not None:
                lrx, lrz = profile_fn(v_coord, theta, rx, rz)
            offset = (lrx * math.cos(theta)) * n_vec + (lrz * math.sin(theta)) * b_vec
            verts.append(pts[i] + offset)
            uvs.append((j / radial_segs, v_coord))

    verts_arr = np.asarray(verts, dtype=np.float32)
    uvs_arr = np.asarray(uvs, dtype=np.float32)
    tris = []
    for i in range(n_pts - 1):
        row0 = i * radial_segs
        row1 = (i + 1) * radial_segs
        for j in range(radial_segs):
            jn = (j + 1) % radial_segs
            a, b, c, d = row0 + j, row0 + jn, row1 + jn, row1 + j
            tris.extend([a, c, b, a, d, c])

    if cap_ends:
        c0_idx = len(verts_arr)
        c1_idx = len(verts_arr) + 1
        verts_arr = np.vstack([verts_arr, pts[0].astype(np.float32), pts[-1].astype(np.float32)])
        uvs_arr = np.vstack([uvs_arr, np.array([[0.5, 0.0], [0.5, 1.0]], dtype=np.float32)])
        for j in range(radial_segs):
            jn = (j + 1) % radial_segs
            tris.extend([c0_idx, j, jn])
            last_row = (n_pts - 1) * radial_segs
            tris.extend([c1_idx, last_row + jn, last_row + j])

    return MeshPart(verts_arr, np.asarray(tris, dtype=np.uint32), uvs_arr)


def sculpted_ellipsoid(
    center: tuple[float, float, float],
    radii: tuple[float, float, float],
    u_segs: int = 24,
    v_segs: int = 18,
    deform_fn: Callable[[float, float, float, float, float], tuple[float, float, float]] | None = None,
) -> MeshPart:
    cx, cy, cz = center
    rx, ry, rz = radii
    verts, uvs = [], []
    for iv in range(v_segs + 1):
        v = iv / v_segs
        phi = v * math.pi
        sin_p = math.sin(phi)
        cos_p = math.cos(phi)
        for iu in range(u_segs):
            u = iu / u_segs
            theta = u * 2.0 * math.pi
            nx = sin_p * math.cos(theta)
            ny = cos_p
            nz = sin_p * math.sin(theta)
            px, py, pz = nx * rx, ny * ry, nz * rz
            if deform_fn is not None:
                px, py, pz = deform_fn(px, py, pz, nx, ny)
            verts.append((cx + px, cy + py, cz + pz))
            uvs.append((u, v))

    tris = []
    for iv in range(v_segs):
        r0 = iv * u_segs
        r1 = (iv + 1) * u_segs
        for iu in range(u_segs):
            iun = (iu + 1) % u_segs
            a, b, c, d = r0 + iu, r0 + iun, r1 + iun, r1 + iu
            if iv > 0:
                tris.extend([a, b, c])
            if iv < v_segs - 1:
                tris.extend([a, c, d])
    return MeshPart(
        np.asarray(verts, dtype=np.float32),
        np.asarray(tris, dtype=np.uint32),
        np.asarray(uvs, dtype=np.float32),
    )


# ---------------------------------------------------------------------------
# glTF 2.0 binary (.glb) writer with POSITION, NORMAL, TEXCOORD_0
# ---------------------------------------------------------------------------


def write_glb(out_path: Path, nodes_spec: list[dict]) -> None:
    bin_chunks = bytearray()
    buffer_views, accessors, materials, meshes, nodes = [], [], [], [], []

    def append_bytes(raw: bytes, target: int) -> int:
        while len(bin_chunks) % 4 != 0:
            bin_chunks.append(0)
        offset = len(bin_chunks)
        bin_chunks.extend(raw)
        bv_idx = len(buffer_views)
        buffer_views.append({"buffer": 0, "byteOffset": offset, "byteLength": len(raw), "target": target})
        return bv_idx

    for spec in nodes_spec:
        mesh_part: MeshPart = spec["mesh"]
        if len(mesh_part.positions) == 0 or len(mesh_part.indices) == 0:
            continue

        pos = mesh_part.positions.astype(np.float32)
        norms = mesh_part.compute_normals().astype(np.float32)
        uvs = mesh_part.uvs.astype(np.float32)
        indices = mesh_part.indices.astype(np.uint32)

        pos_bv = append_bytes(pos.tobytes(), 34962)
        norm_bv = append_bytes(norms.tobytes(), 34962)
        uv_bv = append_bytes(uvs.tobytes(), 34962)
        idx_bv = append_bytes(indices.tobytes(), 34963)

        p_min = pos.min(axis=0).tolist()
        p_max = pos.max(axis=0).tolist()

        pos_acc = len(accessors)
        accessors.append(
            {
                "bufferView": pos_bv,
                "componentType": 5126,
                "count": int(len(pos)),
                "type": "VEC3",
                "min": [float(x) for x in p_min],
                "max": [float(x) for x in p_max],
            }
        )
        norm_acc = len(accessors)
        accessors.append({"bufferView": norm_bv, "componentType": 5126, "count": int(len(norms)), "type": "VEC3"})
        uv_acc = len(accessors)
        accessors.append({"bufferView": uv_bv, "componentType": 5126, "count": int(len(uvs)), "type": "VEC2"})
        idx_acc = len(accessors)
        accessors.append({"bufferView": idx_bv, "componentType": 5125, "count": int(len(indices)), "type": "SCALAR"})

        mat_cfg = spec["material"]
        mat_idx = len(materials)
        mat_dict: dict = {
            "name": f"{spec['name']}_mat",
            "pbrMetallicRoughness": {
                "baseColorFactor": mat_cfg.get("color", [0.85, 0.85, 0.85, 1.0]),
                "metallicFactor": mat_cfg.get("metallic", 0.04),
                "roughnessFactor": mat_cfg.get("roughness", 0.5),
            },
            "doubleSided": mat_cfg.get("doubleSided", False),
        }
        if "emissive" in mat_cfg:
            mat_dict["emissiveFactor"] = mat_cfg["emissive"]
        if mat_cfg.get("alphaMode"):
            mat_dict["alphaMode"] = mat_cfg["alphaMode"]
        materials.append(mat_dict)

        mesh_idx = len(meshes)
        meshes.append(
            {
                "name": spec["name"],
                "primitives": [
                    {
                        "attributes": {"POSITION": pos_acc, "NORMAL": norm_acc, "TEXCOORD_0": uv_acc},
                        "indices": idx_acc,
                        "material": mat_idx,
                    }
                ],
            }
        )
        nodes.append({"name": spec["name"], "mesh": mesh_idx})

    while len(bin_chunks) % 4 != 0:
        bin_chunks.append(0)

    gltf = {
        "asset": {"version": "2.0", "generator": "HumanAnatomyExplorer GLB Builder 2.0"},
        "scene": 0,
        "scenes": [{"name": "AnatomyScene", "nodes": list(range(len(nodes)))}],
        "nodes": nodes,
        "meshes": meshes,
        "materials": materials,
        "accessors": accessors,
        "bufferViews": buffer_views,
        "buffers": [{"byteLength": len(bin_chunks)}],
    }

    json_bytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    while len(json_bytes) % 4 != 0:
        json_bytes += b" "

    total_length = 12 + 8 + len(json_bytes) + 8 + len(bin_chunks)
    header = struct.pack("<III", 0x46546C67, 2, total_length)
    json_header = struct.pack("<II", len(json_bytes), 0x4E4F534A)
    bin_header = struct.pack("<II", len(bin_chunks), 0x004E4942)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(header)
        f.write(json_header)
        f.write(json_bytes)
        f.write(bin_header)
        f.write(bin_chunks)


# ---------------------------------------------------------------------------
# System Builders (11 GLB files, 98 distinct anatomical nodes)
# ---------------------------------------------------------------------------


def build_body_shell() -> list[dict]:
    parts = []
    torso_pts = [
        (0.0, 0.85, 0.0), (0.0, 0.92, 0.0), (0.0, 1.05, 0.005),
        (0.0, 1.20, 0.01), (0.0, 1.35, 0.005), (0.0, 1.44, 0.0),
        (0.0, 1.50, 0.0), (0.0, 1.55, 0.01),
    ]
    torso_r = [
        (0.16, 0.115), (0.172, 0.122), (0.145, 0.105), (0.168, 0.118),
        (0.192, 0.122), (0.212, 0.102), (0.062, 0.062), (0.06, 0.062),
    ]
    parts.append(sweep_tube(torso_pts, torso_r, radial_segs=32, spline_samples=5))

    def head_deform(px, py, pz, nx, ny):
        if ny < -0.15:
            taper = max(0.55, 1.0 + ny * 0.48)
            px *= taper
            pz *= taper * (1.06 if pz > 0 else 0.85)
        if pz > 0 and -0.2 < ny < 0.1:
            pz += 0.014
        return px, py, pz

    parts.append(sculpted_ellipsoid((0.0, 1.655, 0.005), (0.088, 0.112, 0.102), 28, 22, head_deform))

    arm_pts = [
        (0.19, 1.40, 0.0), (0.225, 1.28, -0.005), (0.245, 1.12, -0.01),
        (0.265, 0.96, 0.01), (0.278, 0.85, 0.02), (0.288, 0.74, 0.02),
    ]
    arm_r = [(0.064, 0.064), (0.055, 0.055), (0.046, 0.046), (0.044, 0.04), (0.032, 0.025), (0.036, 0.018)]
    r_arm = sweep_tube(arm_pts, arm_r, radial_segs=20, spline_samples=4)
    parts.extend([r_arm, r_arm.mirror_x()])

    leg_pts = [
        (0.105, 0.89, 0.0), (0.105, 0.72, 0.005), (0.102, 0.50, 0.005),
        (0.10, 0.34, -0.01), (0.098, 0.14, 0.0), (0.098, 0.05, 0.01),
    ]
    leg_r = [(0.09, 0.094), (0.084, 0.086), (0.06, 0.062), (0.063, 0.066), (0.042, 0.044), (0.04, 0.045)]
    r_leg = sweep_tube(leg_pts, leg_r, radial_segs=22, spline_samples=4)
    r_foot = sculpted_ellipsoid((0.098, 0.028, 0.055), (0.046, 0.028, 0.115), 20, 14)
    parts.extend([r_leg, r_leg.mirror_x(), r_foot, r_foot.mirror_x()])

    return [
        {
            "name": "body_shell",
            "mesh": MeshPart.merge(parts),
            "material": {"color": [0.45, 0.78, 0.98, 0.16], "metallic": 0.05, "roughness": 0.28, "alphaMode": "BLEND"},
        }
    ]


def build_skeletal() -> list[dict]:
    bone_mat = {"color": [0.92, 0.88, 0.79, 1.0], "metallic": 0.03, "roughness": 0.45}
    cart_mat = {"color": [0.75, 0.84, 0.90, 1.0], "metallic": 0.02, "roughness": 0.34}
    tooth_mat = {"color": [0.97, 0.96, 0.92, 1.0], "metallic": 0.04, "roughness": 0.22}

    # 1. Skull (Cranium, brow, orbital sockets, zygomatic arches, maxilla)
    def cranium_deform(px, py, pz, nx, ny):
        if pz < 0:
            pz *= 1.14
        if pz > 0.03 and -0.18 < ny < 0.25:
            eye_dist = min(abs(px - 0.03), abs(px + 0.03))
            if eye_dist < 0.022 and -0.02 < py < 0.024:
                pz -= 0.022 * (1.0 - eye_dist / 0.022)
        if pz > 0.02 and 0.18 < ny < 0.36:
            pz += 0.009
        if ny < -0.25:
            px *= 0.72
            pz *= 0.8
        return px, py, pz

    cranium = sculpted_ellipsoid((0.0, 1.668, -0.005), (0.075, 0.088, 0.092), 32, 24, cranium_deform)
    zygoma = sweep_tube([(0.048, 1.622, 0.058), (0.068, 1.62, 0.028), (0.064, 1.624, -0.005)], 0.0075, 10, True, 3)
    nasal_bone = sculpted_ellipsoid((0.0, 1.628, 0.074), (0.011, 0.02, 0.015), 14, 10)
    maxilla = sculpted_ellipsoid((0.0, 1.592, 0.058), (0.042, 0.02, 0.028), 18, 12)
    skull_mesh = MeshPart.merge([cranium, zygoma, zygoma.mirror_x(), nasal_bone, maxilla])

    # 2. Mandible + teeth arch
    jaw_pts = [
        (-0.052, 1.615, 0.005), (-0.048, 1.568, 0.022), (-0.028, 1.554, 0.062),
        (0.0, 1.55, 0.074), (0.028, 1.554, 0.062), (0.048, 1.568, 0.022), (0.052, 1.615, 0.005),
    ]
    mandible_body = sweep_tube(jaw_pts, [(0.012, 0.009), (0.013, 0.01), (0.015, 0.011), (0.016, 0.012), (0.015, 0.011), (0.013, 0.01), (0.012, 0.009)], 12, True, 4)
    teeth = sweep_tube([(-0.03, 1.572, 0.055), (0.0, 1.57, 0.073), (0.03, 1.572, 0.055)], (0.006, 0.009), 10, True, 3)
    mandible_mesh = MeshPart.merge([mandible_body, teeth])

    # 3. Spine
    spine_parts = []
    for i in range(24):
        t = i / 23.0
        y = 1.53 - t * 0.57
        z = 0.012 * math.sin(t * math.pi * 2.5) - 0.036
        rad = 0.016 + 0.014 * t
        v_body = sculpted_ellipsoid((0.0, y, z), (rad * 1.15, 0.0095, rad * 0.95), 14, 10)
        spinous = sweep_tube([(0.0, y, z - rad * 0.7), (0.0, y - 0.006, z - rad * 1.85)], [0.006, 0.004], 8)
        trans_r = sweep_tube([(0.0, y, z - rad * 0.4), (rad * 1.65, y, z - rad * 0.8)], [0.005, 0.0035], 8)
        spine_parts.extend([v_body, spinous, trans_r, trans_r.mirror_x()])
    sacrum = sculpted_ellipsoid((0.0, 0.895, -0.052), (0.045, 0.052, 0.022), 16, 14)
    coccyx = sweep_tube([(0.0, 0.85, -0.054), (0.0, 0.82, -0.04)], [0.014, 0.005], 10, True, 3)
    spine_mesh = MeshPart.merge(spine_parts + [sacrum, coccyx])

    # 4. Rib Cage (12 pairs)
    rib_parts = []
    for i in range(12):
        rt = i / 11.0
        y_back = 1.425 - rt * 0.24
        y_front = y_back - 0.045 - 0.015 * rt
        w_rib = 0.09 + 0.068 * math.sin(math.pi * (0.15 + 0.78 * rt))
        d_front = 0.072 + 0.02 * math.sin(math.pi * rt)
        z_back = -0.045 - 0.015 * math.sin(math.pi * rt * 0.7)
        if i < 7:
            pts = [(0.015, y_back, z_back), (w_rib * 0.72, y_back - 0.015, z_back - 0.012), (w_rib, (y_back + y_front) * 0.5, 0.01), (w_rib * 0.65, y_front, d_front * 0.88), (0.018, y_front + 0.008, d_front)]
        elif i < 10:
            pts = [(0.015, y_back, z_back), (w_rib * 0.74, y_back - 0.018, z_back - 0.01), (w_rib * 0.96, (y_back + y_front) * 0.5, 0.01), (w_rib * 0.55, y_front + 0.02, d_front * 0.8)]
        else:
            pts = [(0.015, y_back, z_back), (w_rib * 0.6, y_back - 0.015, z_back - 0.006), (w_rib * 0.72, y_front + 0.01, 0.0)]
        rib_r = sweep_tube(pts, (0.0052, 0.0078), radial_segs=10, spline_samples=4)
        rib_parts.extend([rib_r, rib_r.mirror_x()])
    rib_mesh = MeshPart.merge(rib_parts)

    # 5. Sternum
    sternum_mesh = sweep_tube(
        [(0.0, 1.42, 0.072), (0.0, 1.385, 0.082), (0.0, 1.29, 0.088), (0.0, 1.225, 0.084)],
        [(0.028, 0.008), (0.02, 0.007), (0.018, 0.007), (0.008, 0.005)],
        14,
        True,
        3,
    )

    # 6. Pelvis
    def ilium_deform(px, py, pz, nx, ny):
        if ny > 0:
            px += 0.018 * ny
        pz += 0.015 * math.sin(nx * 2.0)
        return px, py, pz

    ilium_r = sculpted_ellipsoid((0.095, 0.945, -0.012), (0.048, 0.062, 0.065), 18, 14, ilium_deform)
    pubis_r = sweep_tube([(0.095, 0.895, 0.005), (0.065, 0.855, 0.042), (0.006, 0.855, 0.052)], [0.016, 0.012, 0.014], 10, True, 3)
    ischium_r = sweep_tube([(0.095, 0.895, -0.008), (0.072, 0.83, -0.018), (0.02, 0.845, 0.032)], [0.017, 0.014, 0.01], 10, True, 3)
    pelvis_mesh = MeshPart.merge([ilium_r, ilium_r.mirror_x(), pubis_r, pubis_r.mirror_x(), ischium_r, ischium_r.mirror_x()])

    # 7. Clavicle & 8. Scapula
    clav_r = sweep_tube([(0.016, 1.425, 0.07), (0.08, 1.435, 0.065), (0.14, 1.432, 0.025), (0.188, 1.425, 0.005)], [0.011, 0.009, 0.009, 0.012], 12, True, 4)
    clavicle_mesh = MeshPart.merge([clav_r, clav_r.mirror_x()])
    scap_blade = sculpted_ellipsoid((0.115, 1.355, -0.072), (0.055, 0.072, 0.011), 16, 12)
    scap_spine = sweep_tube([(0.065, 1.385, -0.082), (0.15, 1.405, -0.074), (0.188, 1.42, -0.01)], 0.009, 10, True, 3)
    scap_r = MeshPart.merge([scap_blade, scap_spine])
    scapula_mesh = MeshPart.merge([scap_r, scap_r.mirror_x()])

    # 9. Humerus, 10. Radius, 11. Ulna, 12. Hand bones
    hum_shaft = sweep_tube([(0.195, 1.40, 0.0), (0.218, 1.32, -0.004), (0.232, 1.21, -0.008), (0.242, 1.12, -0.005)], [0.017, 0.013, 0.012, 0.019], 14, True, 3)
    hum_head = sculpted_ellipsoid((0.188, 1.405, 0.0), (0.024, 0.024, 0.024), 14, 12)
    hum_r = MeshPart.merge([hum_shaft, hum_head])
    humerus_mesh = MeshPart.merge([hum_r, hum_r.mirror_x()])

    rad_r = sweep_tube([(0.252, 1.11, 0.005), (0.264, 1.00, 0.015), (0.275, 0.88, 0.022)], [0.01, 0.0085, 0.013], 12, True, 3)
    radius_mesh = MeshPart.merge([rad_r, rad_r.mirror_x()])

    uln_r = sweep_tube([(0.235, 1.125, -0.012), (0.248, 1.00, -0.004), (0.26, 0.88, 0.004)], [0.014, 0.0085, 0.009], 12, True, 3)
    ulna_mesh = MeshPart.merge([uln_r, uln_r.mirror_x()])

    hand_parts = [carpals_r := sculpted_ellipsoid((0.268, 0.86, 0.014), (0.018, 0.014, 0.01), 12, 10), carpals_r.mirror_x()]
    for f in range(5):
        z_off = -0.016 + f * 0.009
        x_tip = 0.286 + (0.012 if f == 4 else 0.0)
        len_f = 0.075 if f == 4 else (0.115 - abs(f - 1.5) * 0.012)
        finger = sweep_tube([(0.268, 0.85, 0.014 + z_off * 0.5), (0.278, 0.81, 0.016 + z_off), (x_tip, 0.85 - len_f, 0.018 + z_off * 1.1)], [0.005, 0.0042, 0.003], 8, True, 2)
        hand_parts.extend([finger, finger.mirror_x()])
    hand_mesh = MeshPart.merge(hand_parts)

    # 13. Femur, 14. Patella, 15. Tibia, 16. Fibula, 17. Foot bones
    fem_head = sculpted_ellipsoid((0.095, 0.895, 0.0), (0.025, 0.025, 0.025), 14, 12)
    fem_neck = sweep_tube([(0.095, 0.895, 0.0), (0.132, 0.875, 0.0)], [0.016, 0.018], 12)
    fem_shaft = sweep_tube([(0.132, 0.885, 0.0), (0.12, 0.72, 0.006), (0.105, 0.52, 0.004), (0.102, 0.485, 0.0)], [0.021, 0.017, 0.018, 0.029], 14, True, 3)
    fem_r = MeshPart.merge([fem_head, fem_neck, fem_shaft])
    femur_mesh = MeshPart.merge([fem_r, fem_r.mirror_x()])

    pat_r = sculpted_ellipsoid((0.102, 0.49, 0.034), (0.019, 0.021, 0.011), 14, 12)
    patella_mesh = MeshPart.merge([pat_r, pat_r.mirror_x()])

    tib_r = sweep_tube([(0.096, 0.472, 0.0), (0.095, 0.30, 0.006), (0.094, 0.075, 0.002)], [0.026, 0.015, 0.02], 14, True, 3)
    tibia_mesh = MeshPart.merge([tib_r, tib_r.mirror_x()])

    fib_r = sweep_tube([(0.126, 0.455, -0.012), (0.122, 0.27, -0.012), (0.116, 0.068, -0.008)], [0.009, 0.0065, 0.01], 10, True, 3)
    fibula_mesh = MeshPart.merge([fib_r, fib_r.mirror_x()])

    foot_parts = [tarsal_r := sculpted_ellipsoid((0.10, 0.042, 0.01), (0.026, 0.022, 0.042), 14, 10), tarsal_r.mirror_x()]
    for t in range(5):
        x_off = -0.024 + t * 0.012
        toe_len = 0.14 - t * 0.006
        ray = sweep_tube([(0.10 + x_off * 0.6, 0.035, 0.03), (0.10 + x_off, 0.02, 0.08), (0.10 + x_off * 1.1, 0.016, toe_len)], [0.007, 0.0055, 0.0045], 8, True, 2)
        foot_parts.extend([ray, ray.mirror_x()])
    foot_mesh = MeshPart.merge(foot_parts)

    return [
        {"name": "skull", "mesh": skull_mesh, "material": bone_mat},
        {"name": "mandible", "mesh": mandible_mesh, "material": tooth_mat if False else bone_mat},
        {"name": "spine", "mesh": spine_mesh, "material": bone_mat},
        {"name": "rib_cage", "mesh": rib_mesh, "material": cart_mat},
        {"name": "sternum", "mesh": sternum_mesh, "material": bone_mat},
        {"name": "pelvis", "mesh": pelvis_mesh, "material": bone_mat},
        {"name": "clavicle", "mesh": clavicle_mesh, "material": bone_mat},
        {"name": "scapula", "mesh": scapula_mesh, "material": bone_mat},
        {"name": "humerus", "mesh": humerus_mesh, "material": bone_mat},
        {"name": "radius", "mesh": radius_mesh, "material": bone_mat},
        {"name": "ulna", "mesh": ulna_mesh, "material": bone_mat},
        {"name": "hand_bones", "mesh": hand_mesh, "material": bone_mat},
        {"name": "femur", "mesh": femur_mesh, "material": bone_mat},
        {"name": "patella", "mesh": patella_mesh, "material": bone_mat},
        {"name": "tibia", "mesh": tibia_mesh, "material": bone_mat},
        {"name": "fibula", "mesh": fibula_mesh, "material": bone_mat},
        {"name": "foot_bones", "mesh": foot_mesh, "material": bone_mat},
    ]


def build_muscular() -> list[dict]:
    m_red = {"color": [0.76, 0.23, 0.23, 1.0], "metallic": 0.04, "roughness": 0.40}
    m_deep = {"color": [0.66, 0.19, 0.21, 1.0], "metallic": 0.04, "roughness": 0.44}
    tendon_mat = {"color": [0.85, 0.80, 0.75, 1.0], "metallic": 0.02, "roughness": 0.38}

    def fiber_mod(u: float, theta: float, rx: float, rz: float) -> tuple[float, float]:
        ripple = 1.0 + 0.032 * math.sin(theta * 12.0) * math.sin(u * math.pi)
        return rx * ripple, rz * ripple

    # Facial muscles (temporalis, masseter, cheek/orbicularis)
    temp_r = sculpted_ellipsoid((0.068, 1.66, 0.01), (0.012, 0.034, 0.036), 14, 12)
    mass_r = sculpted_ellipsoid((0.056, 1.59, 0.028), (0.013, 0.028, 0.02), 14, 12)
    cheek_r = sculpted_ellipsoid((0.035, 1.615, 0.068), (0.024, 0.022, 0.014), 14, 12)
    facial_mesh = MeshPart.merge([temp_r, temp_r.mirror_x(), mass_r, mass_r.mirror_x(), cheek_r, cheek_r.mirror_x()])

    # Sternocleidomastoid
    scm_r = sweep_tube([(0.054, 1.60, -0.018), (0.036, 1.50, 0.02), (0.016, 1.43, 0.072)], [(0.012, 0.008), (0.015, 0.01), (0.011, 0.007)], 12, True, 3)
    scm_mesh = MeshPart.merge([scm_r, scm_r.mirror_x()])

    # Pectoralis major
    pec_r = sculpted_ellipsoid((0.082, 1.335, 0.088), (0.078, 0.068, 0.026), 22, 16)
    pec_arm_r = sweep_tube([(0.12, 1.34, 0.08), (0.19, 1.345, 0.025)], [(0.026, 0.015), (0.016, 0.012)], 12)
    pec_mesh = MeshPart.merge([pec_r, pec_r.mirror_x(), pec_arm_r, pec_arm_r.mirror_x()])

    # Serratus anterior (rib-digitated lateral chest slips)
    serr_parts = []
    for k in range(5):
        yk = 1.31 - k * 0.028
        slip = sweep_tube([(0.135, yk, 0.042), (0.158, yk - 0.005, 0.0), (0.128, yk + 0.01, -0.065)], (0.008, 0.012), 10, True, 3)
        serr_parts.extend([slip, slip.mirror_x()])
    serratus_mesh = MeshPart.merge(serr_parts)

    # Deltoids
    delt_r = sculpted_ellipsoid((0.198, 1.39, 0.0), (0.042, 0.062, 0.044), 18, 14)
    delt_mesh = MeshPart.merge([delt_r, delt_r.mirror_x()])

    # Biceps & Brachialis
    bic_r = sweep_tube([(0.205, 1.35, 0.025), (0.222, 1.25, 0.026), (0.238, 1.14, 0.016)], [(0.016, 0.014), (0.03, 0.026), (0.014, 0.012)], 14, True, 4, fiber_mod)
    biceps_mesh = MeshPart.merge([bic_r, bic_r.mirror_x()])

    brach_r = sweep_tube([(0.222, 1.24, 0.014), (0.234, 1.16, 0.014), (0.244, 1.10, 0.005)], [(0.018, 0.014), (0.026, 0.018), (0.014, 0.01)], 12, True, 3)
    brachialis_mesh = MeshPart.merge([brach_r, brach_r.mirror_x()])

    # Forearm flexors & extensors
    fa_flex = sweep_tube([(0.244, 1.11, 0.012), (0.258, 1.02, 0.022), (0.268, 0.90, 0.018)], [(0.022, 0.018), (0.032, 0.024), (0.016, 0.012)], 14, True, 3, fiber_mod)
    fa_ext = sweep_tube([(0.242, 1.11, -0.012), (0.256, 1.01, -0.008), (0.266, 0.90, 0.004)], [(0.02, 0.016), (0.028, 0.02), (0.014, 0.01)], 14, True, 3, fiber_mod)
    forearm_mesh = MeshPart.merge([fa_flex, fa_flex.mirror_x(), fa_ext, fa_ext.mirror_x()])

    # Triceps
    tri_r = sweep_tube([(0.202, 1.35, -0.026), (0.222, 1.25, -0.03), (0.236, 1.135, -0.022)], [(0.018, 0.015), (0.032, 0.026), (0.015, 0.012)], 14, True, 4, fiber_mod)
    triceps_mesh = MeshPart.merge([tri_r, tri_r.mirror_x()])

    # Rectus Abdominis & External Obliques
    abs_parts = []
    for row in range(4):
        seg = sculpted_ellipsoid((0.032, 1.18 - row * 0.068, 0.088), (0.028, 0.028, 0.018), 14, 12)
        abs_parts.extend([seg, seg.mirror_x()])
    abdominals_mesh = MeshPart.merge(abs_parts)

    oblique_r = sculpted_ellipsoid((0.118, 1.07, 0.036), (0.028, 0.112, 0.056), 18, 14)
    obliques_mesh = MeshPart.merge([oblique_r, oblique_r.mirror_x()])

    # Trapezius, Latissimus Dorsi & Erector Spinae
    trap_r = sweep_tube([(0.01, 1.54, -0.055), (0.06, 1.46, -0.068), (0.145, 1.425, -0.052), (0.015, 1.27, -0.072)], [(0.02, 0.01), (0.045, 0.014), (0.03, 0.012), (0.018, 0.01)], 12, True, 4)
    trap_fill = sculpted_ellipsoid((0.0, 1.42, -0.072), (0.11, 0.11, 0.02), 18, 14)
    trapezius_mesh = MeshPart.merge([trap_r, trap_r.mirror_x(), trap_fill])

    lat_r = sculpted_ellipsoid((0.095, 1.21, -0.068), (0.082, 0.14, 0.024), 18, 14)
    lat_mesh = MeshPart.merge([lat_r, lat_r.mirror_x()])

    es_r = sweep_tube([(0.032, 1.48, -0.052), (0.038, 1.26, -0.064), (0.036, 0.96, -0.056)], [(0.016, 0.014), (0.024, 0.018), (0.022, 0.018)], 12, True, 4, fiber_mod)
    erector_mesh = MeshPart.merge([es_r, es_r.mirror_x()])

    # Gluteus Maximus & Medius
    glut_max = sculpted_ellipsoid((0.075, 0.89, -0.068), (0.068, 0.076, 0.048), 20, 16)
    glut_med = sculpted_ellipsoid((0.125, 0.955, -0.022), (0.036, 0.05, 0.052), 16, 12)
    gluteus_mesh = MeshPart.merge([glut_max, glut_max.mirror_x(), glut_med, glut_med.mirror_x()])

    # Quadriceps, Sartorius, Adductors
    quad_r = sweep_tube([(0.108, 0.88, 0.032), (0.11, 0.71, 0.046), (0.103, 0.52, 0.03)], [(0.036, 0.024), (0.056, 0.038), (0.032, 0.022)], 16, True, 4, fiber_mod)
    quad_mesh = MeshPart.merge([quad_r, quad_r.mirror_x()])

    sart_r = sweep_tube([(0.145, 0.92, 0.035), (0.105, 0.74, 0.056), (0.068, 0.56, 0.032), (0.072, 0.45, 0.008)], (0.012, 0.007), 10, True, 4)
    sartorius_mesh = MeshPart.merge([sart_r, sart_r.mirror_x()])

    add_r = sweep_tube([(0.032, 0.86, 0.018), (0.056, 0.74, 0.018), (0.076, 0.56, 0.006)], [(0.026, 0.022), (0.034, 0.026), (0.018, 0.016)], 14, True, 3, fiber_mod)
    adductors_mesh = MeshPart.merge([add_r, add_r.mirror_x()])

    # Hamstrings
    ham_r = sweep_tube([(0.105, 0.87, -0.034), (0.108, 0.70, -0.044), (0.102, 0.51, -0.026)], [(0.034, 0.022), (0.052, 0.034), (0.028, 0.018)], 16, True, 4, fiber_mod)
    ham_mesh = MeshPart.merge([ham_r, ham_r.mirror_x()])

    # Tibialis Anterior, Gastrocnemius, Soleus & Achilles
    tib_ant = sweep_tube([(0.112, 0.44, 0.02), (0.114, 0.30, 0.028), (0.095, 0.10, 0.032)], [(0.015, 0.012), (0.022, 0.018), (0.008, 0.007)], 12, True, 3, fiber_mod)
    tib_ant_mesh = MeshPart.merge([tib_ant, tib_ant.mirror_x()])

    gastroc_r = sweep_tube([(0.10, 0.47, -0.024), (0.10, 0.36, -0.046), (0.098, 0.24, -0.034)], [(0.024, 0.015), (0.045, 0.032), (0.022, 0.016)], 14, True, 4, fiber_mod)
    gastroc_mesh = MeshPart.merge([gastroc_r, gastroc_r.mirror_x()])

    soleus_r = sweep_tube([(0.10, 0.38, -0.028), (0.10, 0.24, -0.032), (0.098, 0.14, -0.028), (0.098, 0.05, -0.032)], [(0.032, 0.02), (0.034, 0.022), (0.014, 0.012), (0.009, 0.008)], 12, True, 4)
    soleus_mesh = MeshPart.merge([soleus_r, soleus_r.mirror_x()])

    return [
        {"name": "facial_muscles", "mesh": facial_mesh, "material": m_red},
        {"name": "sternocleidomastoid", "mesh": scm_mesh, "material": m_red},
        {"name": "pectoralis_major", "mesh": pec_mesh, "material": m_red},
        {"name": "serratus_anterior", "mesh": serratus_mesh, "material": m_deep},
        {"name": "deltoids", "mesh": delt_mesh, "material": m_red},
        {"name": "biceps", "mesh": biceps_mesh, "material": m_red},
        {"name": "brachialis", "mesh": brachialis_mesh, "material": m_deep},
        {"name": "forearm_flexors", "mesh": forearm_mesh, "material": m_red},
        {"name": "triceps", "mesh": triceps_mesh, "material": m_deep},
        {"name": "abdominals", "mesh": abdominals_mesh, "material": m_red},
        {"name": "external_obliques", "mesh": obliques_mesh, "material": m_deep},
        {"name": "trapezius", "mesh": trapezius_mesh, "material": m_deep},
        {"name": "latissimus_dorsi", "mesh": lat_mesh, "material": m_deep},
        {"name": "erector_spinae", "mesh": erector_mesh, "material": m_deep},
        {"name": "gluteus_maximus", "mesh": gluteus_mesh, "material": m_red},
        {"name": "quadriceps", "mesh": quad_mesh, "material": m_red},
        {"name": "sartorius", "mesh": sartorius_mesh, "material": m_red},
        {"name": "adductors", "mesh": adductors_mesh, "material": m_deep},
        {"name": "hamstrings", "mesh": ham_mesh, "material": m_deep},
        {"name": "tibialis_anterior", "mesh": tib_ant_mesh, "material": m_red},
        {"name": "gastrocnemius", "mesh": gastroc_mesh, "material": m_red},
        {"name": "soleus_achilles", "mesh": soleus_mesh, "material": tendon_mat},
    ]


def build_nervous() -> list[dict]:
    brain_mat = {"color": [0.92, 0.78, 0.74, 1.0], "metallic": 0.02, "roughness": 0.42}
    cereb_mat = {"color": [0.85, 0.68, 0.66, 1.0], "metallic": 0.02, "roughness": 0.46}
    nerve_mat = {"color": [0.97, 0.82, 0.28, 1.0], "metallic": 0.08, "roughness": 0.30, "emissive": [0.22, 0.16, 0.03]}

    def gyri_deform(px, py, pz, nx, ny):
        fold = 0.004 * math.sin(nx * 22.0 + ny * 14.0) * math.cos(pz * 160.0)
        return px * (1.0 + fold * 4.5), py * (1.0 + fold * 3.5), pz * (1.0 + fold * 4.5)

    hemi_r = sculpted_ellipsoid((0.031, 1.672, -0.004), (0.032, 0.056, 0.072), 28, 22, gyri_deform)
    brain_mesh = MeshPart.merge([hemi_r, hemi_r.mirror_x()])

    def folia_deform(px, py, pz, nx, ny):
        fold = 0.002 * math.sin(py * 240.0)
        return px + fold, py, pz + fold

    cereb_r = sculpted_ellipsoid((0.024, 1.61, -0.045), (0.026, 0.021, 0.025), 20, 14, folia_deform)
    cerebellum_mesh = MeshPart.merge([cereb_r, cereb_r.mirror_x()])

    brainstem_mesh = sweep_tube([(0.0, 1.63, -0.014), (0.0, 1.605, -0.018), (0.0, 1.575, -0.028)], [0.014, 0.016, 0.01], 14, True, 3)

    # Cranial Nerves (CN I–XII radiating filaments)
    cn_parts = []
    cn_olf = sweep_tube([(0.012, 1.635, 0.005), (0.01, 1.628, 0.055)], 0.0022, 6, True, 2)
    cn_trig = sweep_tube([(0.016, 1.61, -0.01), (0.042, 1.615, 0.02), (0.038, 1.585, 0.062)], 0.0024, 6, True, 3)
    cn_fac = sweep_tube([(0.016, 1.595, -0.015), (0.055, 1.60, 0.015), (0.048, 1.61, 0.05)], 0.0022, 6, True, 2)
    cn_parts.extend([cn_olf, cn_olf.mirror_x(), cn_trig, cn_trig.mirror_x(), cn_fac, cn_fac.mirror_x()])
    cranial_mesh = MeshPart.merge(cn_parts)

    # Spinal Cord + segmental roots
    cord = sweep_tube([(0.0, 1.57, -0.032), (0.0, 1.45, -0.036), (0.0, 1.28, -0.052), (0.0, 1.06, -0.042)], [0.0085, 0.009, 0.0075, 0.006], 12, True, 4)
    cauda = sweep_tube([(0.0, 1.06, -0.042), (0.0, 0.91, -0.05)], [0.005, 0.0025], 8, True, 3)
    spinal_cord_mesh = MeshPart.merge([cord, cauda])

    # Brachial Plexus
    bp_parts = []
    for r_idx in range(4):
        y_root = 1.50 - r_idx * 0.02
        root = sweep_tube([(0.008, y_root, -0.034), (0.078, 1.44, -0.022), (0.16, 1.40, -0.008)], 0.0036, 8, True, 3)
        bp_parts.extend([root, root.mirror_x()])
    brachial_mesh = MeshPart.merge(bp_parts)

    # Radial, Median, Ulnar upper limb nerves
    rum_parts = []
    median_n = sweep_tube([(0.16, 1.40, -0.005), (0.21, 1.26, 0.005), (0.245, 1.11, 0.006), (0.268, 0.88, 0.016), (0.28, 0.77, 0.018)], 0.0032, 8, True, 4)
    radial_n = sweep_tube([(0.16, 1.39, -0.01), (0.215, 1.28, -0.016), (0.238, 1.14, 0.006), (0.26, 0.95, 0.012)], 0.0028, 8, True, 4)
    ulnar_n = sweep_tube([(0.16, 1.39, -0.008), (0.21, 1.24, -0.012), (0.232, 1.12, -0.016), (0.258, 0.88, 0.002), (0.272, 0.77, 0.004)], 0.0028, 8, True, 4)
    rum_parts.extend([median_n, median_n.mirror_x(), radial_n, radial_n.mirror_x(), ulnar_n, ulnar_n.mirror_x()])
    rum_mesh = MeshPart.merge(rum_parts)

    # Lumbosacral Plexus
    lp_parts = []
    for r_idx in range(4):
        y_root = 1.03 - r_idx * 0.03
        root = sweep_tube([(0.008, y_root, -0.04), (0.052, y_root - 0.02, -0.032), (0.085, 0.90, -0.02)], 0.0038, 8, True, 3)
        lp_parts.extend([root, root.mirror_x()])
    lumbosacral_mesh = MeshPart.merge(lp_parts)

    # Sciatic Nerve
    sci_r = sweep_tube([(0.052, 0.92, -0.036), (0.088, 0.87, -0.034), (0.10, 0.68, -0.022), (0.10, 0.50, -0.018)], [0.0068, 0.0072, 0.0058, 0.0046], 10, True, 4)
    sciatic_mesh = MeshPart.merge([sci_r, sci_r.mirror_x()])

    # Femoral Nerve
    fem_r = sweep_tube([(0.042, 1.00, -0.032), (0.084, 0.88, 0.016), (0.102, 0.62, 0.026), (0.088, 0.42, 0.015)], [0.0044, 0.0042, 0.0028, 0.0022], 8, True, 4)
    femoral_mesh = MeshPart.merge([fem_r, fem_r.mirror_x()])

    # Distal Peripheral Nerves (Tibial, Fibular, Sural)
    tib_n = sweep_tube([(0.10, 0.50, -0.018), (0.098, 0.28, -0.016), (0.096, 0.06, -0.008), (0.10, 0.02, 0.07)], [0.0042, 0.0034, 0.0026, 0.002], 8, True, 4)
    fib_n = sweep_tube([(0.10, 0.50, -0.018), (0.125, 0.45, -0.008), (0.118, 0.25, 0.016), (0.105, 0.04, 0.08)], [0.0034, 0.003, 0.0024, 0.0018], 8, True, 4)
    peripheral_mesh = MeshPart.merge([tib_n, tib_n.mirror_x(), fib_n, fib_n.mirror_x()])

    # Autonomic Pathways (Vagus + Sympathetic Chain + Intercostals)
    path_parts = []
    vagus = sweep_tube([(0.022, 1.56, -0.01), (0.024, 1.38, 0.01), (0.018, 1.24, 0.012), (0.015, 1.12, 0.015)], 0.0032, 8, True, 4)
    symp = sweep_tube([(0.024, 1.48, -0.038), (0.026, 1.25, -0.044), (0.024, 0.98, -0.04)], 0.0032, 8, True, 4)
    path_parts.extend([vagus, vagus.mirror_x(), symp, symp.mirror_x()])
    for k in range(6):
        yk = 1.39 - k * 0.036
        ic = sweep_tube([(0.012, yk, -0.045), (0.11, yk - 0.015, -0.01), (0.08, yk - 0.03, 0.06)], 0.0022, 6, True, 3)
        path_parts.extend([ic, ic.mirror_x()])
    pathways_mesh = MeshPart.merge(path_parts)

    return [
        {"name": "brain", "mesh": brain_mesh, "material": brain_mat},
        {"name": "cerebellum", "mesh": cerebellum_mesh, "material": cereb_mat},
        {"name": "brainstem", "mesh": brainstem_mesh, "material": brain_mat},
        {"name": "cranial_nerves", "mesh": cranial_mesh, "material": nerve_mat},
        {"name": "spinal_cord", "mesh": spinal_cord_mesh, "material": nerve_mat},
        {"name": "brachial_plexus", "mesh": brachial_mesh, "material": nerve_mat},
        {"name": "radial_ulnar_median", "mesh": rum_mesh, "material": nerve_mat},
        {"name": "lumbosacral_plexus", "mesh": lumbosacral_mesh, "material": nerve_mat},
        {"name": "sciatic_nerve", "mesh": sciatic_mesh, "material": nerve_mat},
        {"name": "femoral_nerve", "mesh": femoral_mesh, "material": nerve_mat},
        {"name": "peripheral_nerves", "mesh": peripheral_mesh, "material": nerve_mat},
        {"name": "major_nerve_pathways", "mesh": pathways_mesh, "material": nerve_mat},
    ]


def build_cardiovascular() -> list[dict]:
    heart_mat = {"color": [0.76, 0.10, 0.16, 1.0], "metallic": 0.06, "roughness": 0.32}
    art_mat = {"color": [0.91, 0.14, 0.20, 1.0], "metallic": 0.06, "roughness": 0.30}
    vein_mat = {"color": [0.16, 0.42, 0.86, 1.0], "metallic": 0.06, "roughness": 0.32}
    pulm_mat = {"color": [0.68, 0.24, 0.56, 1.0], "metallic": 0.05, "roughness": 0.34}

    def heart_deform(px, py, pz, nx, ny):
        if ny < 0:
            taper = max(0.42, 1.0 + ny * 0.55)
            px = px * taper - ny * 0.022
            pz = pz * taper - ny * 0.012
        return px, py, pz

    ventricles = sculpted_ellipsoid((0.022, 1.285, 0.036), (0.042, 0.056, 0.038), 26, 20, heart_deform)
    ra = sculpted_ellipsoid((-0.022, 1.32, 0.032), (0.024, 0.024, 0.022), 14, 12)
    la = sculpted_ellipsoid((0.026, 1.33, 0.015), (0.022, 0.02, 0.02), 14, 12)
    heart_mesh = MeshPart.merge([ventricles, ra, la])

    # Coronary arteries hugging anterior/lateral heart surface
    lad = sweep_tube([(0.012, 1.32, 0.058), (0.026, 1.28, 0.068), (0.045, 1.235, 0.052)], 0.0026, 8, True, 3)
    lcx = sweep_tube([(0.012, 1.32, 0.058), (0.048, 1.315, 0.042), (0.052, 1.295, 0.012)], 0.0024, 8, True, 3)
    rca = sweep_tube([(-0.005, 1.315, 0.058), (-0.024, 1.285, 0.056), (-0.012, 1.245, 0.038)], 0.0024, 8, True, 3)
    coronary_mesh = MeshPart.merge([lad, lcx, rca])

    aorta_mesh = sweep_tube(
        [(0.01, 1.32, 0.035), (-0.005, 1.37, 0.03), (0.015, 1.39, 0.008), (0.02, 1.34, -0.022), (0.012, 1.18, -0.026), (0.006, 0.96, -0.018)],
        [0.014, 0.014, 0.013, 0.012, 0.011, 0.0095],
        14,
        True,
        5,
    )

    # Carotids + Circle of Willis cerebral arterial ring
    car_r = sweep_tube([(-0.005, 1.385, 0.02), (-0.024, 1.50, 0.014), (-0.022, 1.622, 0.014)], 0.0046, 8, True, 3)
    car_l = sweep_tube([(0.016, 1.39, 0.012), (0.024, 1.50, 0.014), (0.022, 1.622, 0.014)], 0.0046, 8, True, 3)
    willis_ring = sweep_tube(
        [(-0.02, 1.624, 0.014), (-0.012, 1.626, 0.026), (0.012, 1.626, 0.026), (0.02, 1.624, 0.014), (0.012, 1.622, -0.004), (-0.012, 1.622, -0.004), (-0.02, 1.624, 0.014)],
        0.0026,
        8,
        False,
        2,
    )
    carotid_willis_mesh = MeshPart.merge([car_r, car_l, willis_ring])

    arm_a = sweep_tube([(0.02, 1.385, 0.01), (0.14, 1.40, 0.005), (0.215, 1.25, 0.005), (0.258, 0.92, 0.015)], [0.005, 0.0045, 0.0038, 0.0028], 8, True, 4)
    leg_a = sweep_tube([(0.006, 0.96, -0.018), (0.068, 0.88, 0.01), (0.095, 0.65, 0.012), (0.098, 0.20, 0.0)], [0.007, 0.006, 0.0048, 0.0032], 8, True, 4)
    arteries_mesh = MeshPart.merge([arm_a, arm_a.mirror_x(), leg_a, leg_a.mirror_x()])

    vena_cava_mesh = sweep_tube(
        [(-0.024, 1.42, 0.022), (-0.022, 1.32, 0.028), (-0.02, 1.15, -0.008), (-0.014, 0.95, -0.015)],
        [0.011, 0.013, 0.013, 0.011],
        12,
        True,
        4,
    )

    jug_v = sweep_tube([(0.028, 1.42, 0.018), (0.032, 1.56, 0.01)], 0.005, 8, True, 3)
    arm_v = sweep_tube([(0.025, 1.41, 0.015), (0.15, 1.39, 0.012), (0.228, 1.24, 0.01), (0.268, 0.90, 0.018)], [0.005, 0.0045, 0.0038, 0.0028], 8, True, 4)
    leg_v = sweep_tube([(0.014, 0.95, -0.015), (0.078, 0.88, 0.016), (0.104, 0.64, 0.016), (0.105, 0.18, 0.005)], [0.007, 0.006, 0.0048, 0.0032], 8, True, 4)
    veins_mesh = MeshPart.merge([jug_v, jug_v.mirror_x(), arm_v, arm_v.mirror_x(), leg_v, leg_v.mirror_x()])

    pulm_trunk = sweep_tube([(0.008, 1.31, 0.048), (0.012, 1.355, 0.032), (-0.075, 1.35, 0.012)], [0.011, 0.01, 0.0075], 12, True, 3)
    pulm_left = sweep_tube([(0.012, 1.355, 0.032), (0.075, 1.35, 0.012)], [0.009, 0.0075], 10, True, 3)
    pulm_veins = sweep_tube([(-0.085, 1.32, 0.012), (0.025, 1.33, 0.015), (0.085, 1.32, 0.012)], 0.006, 8, True, 3)
    pulm_mesh = MeshPart.merge([pulm_trunk, pulm_left, pulm_veins])

    return [
        {"name": "heart", "mesh": heart_mesh, "material": heart_mat},
        {"name": "coronary_arteries", "mesh": coronary_mesh, "material": art_mat},
        {"name": "aorta", "mesh": aorta_mesh, "material": art_mat},
        {"name": "carotid_circle_willis", "mesh": carotid_willis_mesh, "material": art_mat},
        {"name": "arteries", "mesh": arteries_mesh, "material": art_mat},
        {"name": "vena_cava", "mesh": vena_cava_mesh, "material": vein_mat},
        {"name": "veins", "mesh": veins_mesh, "material": vein_mat},
        {"name": "pulmonary_circulation", "mesh": pulm_mesh, "material": pulm_mat},
    ]


def build_respiratory() -> list[dict]:
    lung_mat = {"color": [0.92, 0.56, 0.62, 1.0], "metallic": 0.02, "roughness": 0.44}
    airway_mat = {"color": [0.85, 0.78, 0.76, 1.0], "metallic": 0.03, "roughness": 0.38}
    diaph_mat = {"color": [0.74, 0.31, 0.34, 1.0], "metallic": 0.04, "roughness": 0.46}

    nose_mesh = sweep_tube([(0.0, 1.638, 0.072), (0.0, 1.612, 0.095), (0.0, 1.595, 0.068)], [(0.012, 0.01), (0.016, 0.014), (0.018, 0.018)], 14, True, 3)

    larynx_mesh = sculpted_ellipsoid((0.0, 1.505, 0.022), (0.018, 0.022, 0.018), 16, 12)

    def ring_mod(u: float, theta: float, rx: float, rz: float) -> tuple[float, float]:
        ring = 1.0 + 0.11 * math.sin(u * 16.0 * 2.0 * math.pi)
        return rx * ring, rz * ring

    trachea_mesh = sweep_tube([(0.0, 1.482, 0.018), (0.0, 1.43, 0.014), (0.0, 1.375, 0.008)], 0.011, 16, True, 5, ring_mod)

    br_r = sweep_tube([(0.0, 1.375, 0.008), (-0.045, 1.345, 0.008), (-0.088, 1.315, 0.008)], [0.009, 0.0075, 0.0055], 12, True, 3)
    br_l = sweep_tube([(0.0, 1.375, 0.008), (0.048, 1.342, 0.006), (0.092, 1.31, 0.006)], [0.0085, 0.007, 0.005], 12, True, 3)
    br_up = sweep_tube([(-0.055, 1.34, 0.008), (-0.082, 1.375, 0.01)], 0.0045, 8, True, 2)
    bronchi_mesh = MeshPart.merge([br_r, br_l, br_up, br_up.mirror_x()])

    def r_lung_deform(px, py, pz, nx, ny):
        if ny > 0:
            taper = max(0.45, 1.0 - ny * 0.52)
            px *= taper
            pz *= taper
        if ny < -0.55:
            py *= 0.65
        return px, py, pz

    def l_lung_deform(px, py, pz, nx, ny):
        px, py, pz = r_lung_deform(px, py, pz, nx, ny)
        if nx < -0.2 and -0.45 < ny < 0.2:
            px += 0.022 * abs(nx)
        return px, py, pz

    right_lung = sculpted_ellipsoid((-0.078, 1.32, 0.008), (0.062, 0.112, 0.072), 26, 20, r_lung_deform)
    left_lung = sculpted_ellipsoid((0.082, 1.32, 0.008), (0.058, 0.11, 0.07), 26, 20, l_lung_deform)
    lungs_mesh = MeshPart.merge([right_lung, left_lung])

    def diaph_deform(px, py, pz, nx, ny):
        r2 = nx * nx + (pz / 0.085) ** 2
        py = py * 0.35 + (1.0 - min(1.0, r2)) * 0.028
        return px, py, pz

    diaphragm_mesh = sculpted_ellipsoid((0.0, 1.195, 0.008), (0.135, 0.045, 0.082), 24, 14, diaph_deform)

    return [
        {"name": "nose", "mesh": nose_mesh, "material": airway_mat},
        {"name": "larynx", "mesh": larynx_mesh, "material": airway_mat},
        {"name": "trachea", "mesh": trachea_mesh, "material": airway_mat},
        {"name": "bronchi", "mesh": bronchi_mesh, "material": airway_mat},
        {"name": "lungs", "mesh": lungs_mesh, "material": lung_mat},
        {"name": "diaphragm", "mesh": diaphragm_mesh, "material": diaph_mat},
    ]


def build_digestive() -> list[dict]:
    mouth_mat = {"color": [0.86, 0.48, 0.50, 1.0], "metallic": 0.02, "roughness": 0.44}
    sal_mat = {"color": [0.92, 0.75, 0.55, 1.0], "metallic": 0.02, "roughness": 0.40}
    gi_mat = {"color": [0.88, 0.57, 0.48, 1.0], "metallic": 0.03, "roughness": 0.38}
    stomach_mat = {"color": [0.86, 0.49, 0.45, 1.0], "metallic": 0.03, "roughness": 0.36}
    liver_mat = {"color": [0.56, 0.21, 0.19, 1.0], "metallic": 0.05, "roughness": 0.30}
    gb_mat = {"color": [0.22, 0.65, 0.38, 1.0], "metallic": 0.04, "roughness": 0.32}
    pancreas_mat = {"color": [0.90, 0.72, 0.42, 1.0], "metallic": 0.03, "roughness": 0.42}
    colon_mat = {"color": [0.80, 0.54, 0.46, 1.0], "metallic": 0.03, "roughness": 0.42}

    mouth_mesh = sculpted_ellipsoid((0.0, 1.575, 0.055), (0.03, 0.014, 0.032), 16, 12)

    parotid_r = sculpted_ellipsoid((-0.06, 1.59, 0.015), (0.012, 0.022, 0.016), 12, 10)
    submand_r = sculpted_ellipsoid((-0.034, 1.545, 0.036), (0.012, 0.01, 0.012), 10, 8)
    salivary_mesh = MeshPart.merge([parotid_r, parotid_r.mirror_x(), submand_r, submand_r.mirror_x()])

    esophagus_mesh = sweep_tube([(0.0, 1.54, 0.015), (0.0, 1.42, -0.005), (0.008, 1.27, -0.008), (0.022, 1.16, 0.012)], 0.0085, 12, True, 5)
    stomach_mesh = sweep_tube([(0.022, 1.16, 0.012), (0.068, 1.15, 0.028), (0.078, 1.105, 0.038), (0.042, 1.075, 0.034), (0.005, 1.09, 0.022)], [0.012, 0.034, 0.038, 0.026, 0.012], 18, True, 5)

    def liver_deform(px, py, pz, nx, ny):
        if px > 0:
            py *= 0.65
            pz *= 0.75
        if ny < -0.2:
            pz *= 0.85
        return px, py, pz

    liver_r = sculpted_ellipsoid((-0.058, 1.135, 0.036), (0.065, 0.048, 0.052), 24, 18, liver_deform)
    liver_l = sculpted_ellipsoid((0.005, 1.148, 0.042), (0.045, 0.026, 0.032), 16, 12)
    liver_mesh = MeshPart.merge([liver_r, liver_l])

    gb_sac = sculpted_ellipsoid((-0.046, 1.094, 0.048), (0.012, 0.018, 0.012), 14, 12)
    gb_duct = sweep_tube([(-0.046, 1.094, 0.042), (-0.022, 1.078, 0.018)], 0.003, 8, True, 2)
    gb_mesh = MeshPart.merge([gb_sac, gb_duct])

    pancreas_mesh = sweep_tube([(-0.022, 1.06, 0.002), (0.01, 1.072, -0.004), (0.068, 1.088, -0.012)], [0.019, 0.014, 0.009], 14, True, 4)

    duodenum_mesh = sweep_tube([(0.005, 1.09, 0.022), (-0.032, 1.085, 0.016), (-0.038, 1.04, 0.008), (0.008, 1.032, 0.014)], 0.013, 12, True, 4)

    si_pts = []
    for k in range(28):
        t = k / 27.0
        si_pts.append((0.048 * math.sin(t * math.pi * 6.5), 1.035 - t * 0.125, 0.032 + 0.016 * math.cos(t * math.pi * 4.5)))
    small_int_mesh = sweep_tube(si_pts, 0.0125, 12, True, 3)

    def haustra_mod(u: float, theta: float, rx: float, rz: float) -> tuple[float, float]:
        bulge = 1.0 + 0.14 * abs(math.sin(u * 26.0 * math.pi))
        return rx * bulge, rz * bulge

    colon_pts = [
        (-0.075, 0.90, 0.028), (-0.082, 0.99, 0.022), (-0.076, 1.07, 0.028),
        (0.0, 1.062, 0.048), (0.076, 1.08, 0.024), (0.08, 0.98, 0.018),
        (0.055, 0.90, 0.012), (0.0, 0.89, -0.018),
    ]
    large_int_mesh = sweep_tube(colon_pts, 0.021, 14, True, 5, haustra_mod)

    appendix_mesh = sweep_tube([(-0.072, 0.895, 0.026), (-0.062, 0.865, 0.022), (-0.048, 0.855, 0.012)], 0.0048, 10, True, 3)
    rectum_mesh = sweep_tube([(0.0, 0.89, -0.018), (0.0, 0.855, -0.032), (0.0, 0.825, -0.022)], [0.016, 0.018, 0.012], 14, True, 3)

    return [
        {"name": "mouth", "mesh": mouth_mesh, "material": mouth_mat},
        {"name": "salivary_glands", "mesh": salivary_mesh, "material": sal_mat},
        {"name": "esophagus", "mesh": esophagus_mesh, "material": gi_mat},
        {"name": "stomach", "mesh": stomach_mesh, "material": stomach_mat},
        {"name": "liver", "mesh": liver_mesh, "material": liver_mat},
        {"name": "gallbladder", "mesh": gb_mesh, "material": gb_mat},
        {"name": "pancreas", "mesh": pancreas_mesh, "material": pancreas_mat},
        {"name": "duodenum", "mesh": duodenum_mesh, "material": gi_mat},
        {"name": "small_intestine", "mesh": small_int_mesh, "material": gi_mat},
        {"name": "large_intestine", "mesh": large_int_mesh, "material": colon_mat},
        {"name": "appendix", "mesh": appendix_mesh, "material": colon_mat},
        {"name": "rectum", "mesh": rectum_mesh, "material": colon_mat},
    ]


def build_urinary() -> list[dict]:
    kidney_mat = {"color": [0.62, 0.23, 0.22, 1.0], "metallic": 0.04, "roughness": 0.34}
    hilum_mat = {"color": [0.88, 0.52, 0.44, 1.0], "metallic": 0.04, "roughness": 0.36}
    ureter_mat = {"color": [0.85, 0.68, 0.55, 1.0], "metallic": 0.02, "roughness": 0.40}
    bladder_mat = {"color": [0.84, 0.55, 0.48, 1.0], "metallic": 0.03, "roughness": 0.36}

    def kidney_deform(px, py, pz, nx, ny):
        if nx < 0 and abs(ny) < 0.45:
            px += 0.012 * (1.0 - abs(ny) / 0.45)
        return px, py, pz

    k_left = sculpted_ellipsoid((0.056, 1.088, -0.028), (0.024, 0.042, 0.02), 20, 16, kidney_deform)
    k_right = k_left.mirror_x().translate(0.0, -0.016, 0.0)
    kidneys_mesh = MeshPart.merge([k_right, k_left])

    rp_r = sweep_tube([(0.008, 1.082, -0.02), (0.042, 1.084, -0.026)], 0.006, 10, True, 2)
    rp_l = sweep_tube([(-0.008, 1.068, -0.02), (-0.042, 1.068, -0.026)], 0.006, 10, True, 2)
    renal_pelvis_mesh = MeshPart.merge([rp_r, rp_l])

    u_r = sweep_tube([(-0.044, 1.065, -0.024), (-0.036, 0.96, -0.015), (-0.016, 0.875, 0.018)], 0.0042, 8, True, 4)
    u_l = sweep_tube([(0.044, 1.08, -0.024), (0.036, 0.96, -0.015), (0.016, 0.875, 0.018)], 0.0042, 8, True, 4)
    ureters_mesh = MeshPart.merge([u_r, u_l])

    bladder_mesh = sculpted_ellipsoid((0.0, 0.868, 0.028), (0.032, 0.028, 0.03), 18, 14)
    urethra_mesh = sweep_tube([(0.0, 0.845, 0.028), (0.0, 0.805, 0.034)], 0.0045, 10, True, 2)

    return [
        {"name": "kidneys", "mesh": kidneys_mesh, "material": kidney_mat},
        {"name": "renal_pelvis_vessels", "mesh": renal_pelvis_mesh, "material": hilum_mat},
        {"name": "ureters", "mesh": ureters_mesh, "material": ureter_mat},
        {"name": "urinary_bladder", "mesh": bladder_mesh, "material": bladder_mat},
        {"name": "urethra", "mesh": urethra_mesh, "material": ureter_mat},
    ]


def build_reproductive() -> list[dict]:
    male_mat = {"color": [0.76, 0.56, 0.78, 1.0], "metallic": 0.03, "roughness": 0.40}
    female_mat = {"color": [0.85, 0.48, 0.72, 1.0], "metallic": 0.03, "roughness": 0.38}

    testis_r = sculpted_ellipsoid((-0.016, 0.765, 0.042), (0.013, 0.018, 0.014), 14, 12)
    vas_r = sweep_tube([(-0.016, 0.78, 0.042), (-0.028, 0.85, 0.045), (-0.012, 0.845, 0.018)], 0.003, 8, True, 3)
    phallus = sweep_tube([(0.0, 0.818, 0.044), (0.0, 0.778, 0.064)], [0.013, 0.012], 12, True, 2)
    male_mesh = MeshPart.merge([testis_r, testis_r.mirror_x(), vas_r, vas_r.mirror_x(), phallus])

    prostate_mesh = sculpted_ellipsoid((0.0, 0.832, 0.025), (0.018, 0.015, 0.016), 14, 12)

    uterus = sculpted_ellipsoid((0.0, 0.865, 0.004), (0.025, 0.032, 0.018), 16, 14)
    vagina = sweep_tube([(0.0, 0.838, 0.004), (0.0, 0.798, 0.014)], [0.012, 0.011], 12, True, 2)
    female_mesh = MeshPart.merge([uterus, vagina])

    ovary_r = sculpted_ellipsoid((-0.046, 0.872, -0.002), (0.014, 0.01, 0.009), 12, 10)
    tube_r = sweep_tube([(-0.018, 0.885, 0.004), (-0.038, 0.892, 0.002), (-0.05, 0.878, -0.002)], 0.0038, 8, True, 3)
    ovaries_mesh = MeshPart.merge([ovary_r, ovary_r.mirror_x(), tube_r, tube_r.mirror_x()])

    return [
        {"name": "male_reproductive", "mesh": male_mesh, "material": male_mat},
        {"name": "prostate_gland", "mesh": prostate_mesh, "material": male_mat},
        {"name": "female_reproductive", "mesh": female_mesh, "material": female_mat},
        {"name": "ovaries_tubes", "mesh": ovaries_mesh, "material": female_mat},
    ]


def build_endocrine() -> list[dict]:
    endo_mat = {"color": [0.18, 0.82, 0.76, 1.0], "metallic": 0.06, "roughness": 0.30, "emissive": [0.04, 0.16, 0.15]}
    adrenal_mat = {"color": [0.95, 0.75, 0.25, 1.0], "metallic": 0.05, "roughness": 0.34, "emissive": [0.12, 0.08, 0.02]}

    pineal_mesh = sculpted_ellipsoid((0.0, 1.648, -0.018), (0.007, 0.007, 0.008), 12, 10)
    pituitary_mesh = sculpted_ellipsoid((0.0, 1.622, 0.012), (0.009, 0.0075, 0.008), 12, 10)

    thy_r = sculpted_ellipsoid((-0.018, 1.472, 0.025), (0.013, 0.024, 0.012), 14, 12)
    thy_isth = sculpted_ellipsoid((0.0, 1.468, 0.03), (0.014, 0.009, 0.007), 12, 10)
    thyroid_mesh = MeshPart.merge([thy_r, thy_r.mirror_x(), thy_isth])

    pt_parts = []
    for sx in (-0.018, 0.018):
        for sy in (1.482, 1.46):
            pt_parts.append(sculpted_ellipsoid((sx, sy, 0.013), (0.004, 0.004, 0.004), 8, 6))
    parathyroid_mesh = MeshPart.merge(pt_parts)

    adr_r = sculpted_ellipsoid((-0.05, 1.116, -0.028), (0.018, 0.012, 0.012), 14, 10)
    adr_l = sculpted_ellipsoid((0.05, 1.132, -0.028), (0.018, 0.012, 0.012), 14, 10)
    adrenal_mesh = MeshPart.merge([adr_r, adr_l])

    islets = [sculpted_ellipsoid((-0.01 + (k / 6.0) * 0.072, 1.064 + (k / 6.0) * 0.022, 0.002 - (k / 6.0) * 0.012), (0.0055, 0.0055, 0.0055), 10, 8) for k in range(7)]
    endocrine_pancreas_mesh = MeshPart.merge(islets)

    return [
        {"name": "pineal_gland", "mesh": pineal_mesh, "material": endo_mat},
        {"name": "pituitary_gland", "mesh": pituitary_mesh, "material": endo_mat},
        {"name": "thyroid_gland", "mesh": thyroid_mesh, "material": endo_mat},
        {"name": "parathyroid_glands", "mesh": parathyroid_mesh, "material": adrenal_mat},
        {"name": "adrenal_glands", "mesh": adrenal_mesh, "material": adrenal_mat},
        {"name": "endocrine_pancreas", "mesh": endocrine_pancreas_mesh, "material": endo_mat},
    ]


def build_lymphatic_sensory() -> list[dict]:
    eye_mat = {"color": [0.93, 0.96, 0.99, 1.0], "metallic": 0.05, "roughness": 0.16}
    ear_mat = {"color": [0.92, 0.78, 0.62, 1.0], "metallic": 0.05, "roughness": 0.35}
    thymus_mat = {"color": [0.82, 0.68, 0.66, 1.0], "metallic": 0.02, "roughness": 0.42}
    spleen_mat = {"color": [0.54, 0.16, 0.28, 1.0], "metallic": 0.05, "roughness": 0.32}
    lymph_mat = {"color": [0.22, 0.84, 0.56, 1.0], "metallic": 0.04, "roughness": 0.35, "emissive": [0.03, 0.14, 0.08]}

    globe_r = sculpted_ellipsoid((-0.03, 1.65, 0.068), (0.012, 0.012, 0.012), 16, 14)
    optic_r = sweep_tube([(-0.03, 1.65, 0.056), (-0.01, 1.635, 0.024), (0.02, 1.63, -0.01)], 0.0028, 8, True, 3)
    eyes_mesh = MeshPart.merge([globe_r, globe_r.mirror_x(), optic_r, optic_r.mirror_x()])

    cochlea_r = sculpted_ellipsoid((-0.058, 1.63, -0.008), (0.008, 0.008, 0.008), 12, 10)
    canal_r = sweep_tube([(-0.058, 1.63, -0.008), (-0.062, 1.644, -0.014), (-0.054, 1.636, -0.02)], 0.0022, 8, True, 3)
    inner_ear_mesh = MeshPart.merge([cochlea_r, cochlea_r.mirror_x(), canal_r, canal_r.mirror_x()])

    thymus_r = sculpted_ellipsoid((-0.014, 1.38, 0.055), (0.016, 0.026, 0.012), 14, 12)
    thymus_mesh = MeshPart.merge([thymus_r, thymus_r.mirror_x()])

    spleen_mesh = sculpted_ellipsoid((0.105, 1.132, -0.015), (0.026, 0.038, 0.028), 18, 14)

    # Thoracic duct + cervical/axillary/inguinal lymph node clusters
    l_parts = [sweep_tube([(0.006, 0.98, -0.022), (0.005, 1.24, -0.026), (0.026, 1.43, 0.014)], 0.0032, 8, True, 4)]
    node_pts = [
        (0.042, 1.52, 0.022), (0.044, 1.49, 0.02),
        (0.14, 1.37, 0.01), (0.15, 1.34, 0.005),
        (0.07, 0.89, 0.025), (0.085, 0.87, 0.022),
    ]
    for nx, ny, nz in node_pts:
        node = sculpted_ellipsoid((nx, ny, nz), (0.007, 0.009, 0.007), 10, 8)
        l_parts.extend([node, node.mirror_x()])
    lymph_mesh = MeshPart.merge(l_parts)

    return [
        {"name": "eyes_optic", "mesh": eyes_mesh, "material": eye_mat},
        {"name": "inner_ear", "mesh": inner_ear_mesh, "material": ear_mat},
        {"name": "thymus", "mesh": thymus_mesh, "material": thymus_mat},
        {"name": "spleen", "mesh": spleen_mesh, "material": spleen_mat},
        {"name": "lymph_nodes_ducts", "mesh": lymph_mesh, "material": lymph_mat},
    ]


def generate_all_models(out_dir: Path | None = None) -> dict[str, Path]:
    if out_dir is None:
        out_dir = Path(__file__).resolve().parent / "assets" / "models"
    out_dir.mkdir(parents=True, exist_ok=True)

    builders = {
        "body_shell": build_body_shell,
        "skeletal": build_skeletal,
        "muscular": build_muscular,
        "nervous": build_nervous,
        "cardiovascular": build_cardiovascular,
        "respiratory": build_respiratory,
        "digestive": build_digestive,
        "urinary": build_urinary,
        "reproductive": build_reproductive,
        "endocrine": build_endocrine,
        "lymphatic_sensory": build_lymphatic_sensory,
    }

    written: dict[str, Path] = {}
    for name, builder in builders.items():
        path = out_dir / f"{name}.glb"
        write_glb(path, builder())
        written[name] = path
    return written


if __name__ == "__main__":
    results = generate_all_models()
    for sys_name, file_path in results.items():
        print(f"Generated {sys_name}.glb -> {file_path.stat().st_size:,} bytes")
