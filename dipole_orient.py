import os
import argparse
import random
import colorsys
import numpy as np
from tqdm import tqdm

import open3d as o3d
import trimesh
from sklearn.neighbors import NearestNeighbors

import torch
import torch.nn as nn
import torch.nn.functional as F


# ----------------------------
# Repro
# ----------------------------
def set_seed(seed=0):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ----------------------------
# IO & normalization
# ----------------------------
def load_points(path):
    ext = os.path.splitext(path)[1].lower()
    if ext in [".ply", ".pcd", ".xyzrgb", ".xyzn"]:
        pcd = o3d.io.read_point_cloud(path)
        pts = np.asarray(pcd.points, dtype=np.float64)
        if pts.ndim != 2 or pts.shape[1] != 3:
            raise ValueError("Invalid point cloud file.")
        return pts
    else:
        pts = np.loadtxt(path)
        if pts.ndim == 1:
            pts = pts.reshape(1, -1)
        pts = pts[:, :3].astype(np.float64)
        mask = np.all(np.isfinite(pts), axis=1)
        pts = pts[mask]
        if len(pts) < 3:
            raise ValueError("need at least 3 valid points")
        return pts


def normalize_points(points):
    center = points.mean(axis=0)
    points = points - center
    scale = np.max(np.linalg.norm(points, axis=1))
    points = points / (scale + 1e-12)
    return points, center, scale


# ----------------------------
# Normal estimation (unoriented)
# ----------------------------
def estimate_normals_open3d(points, radius=0.06, max_nn=30):
    pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points.astype(np.float64)))
    pcd.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=radius, max_nn=max_nn)
    )
    n = np.asarray(pcd.normals).astype(np.float64)
    n /= (np.linalg.norm(n, axis=1, keepdims=True) + 1e-12)
    return n


# ----------------------------
# Patch construction
# ----------------------------
def build_voxel_patches(points, voxel_size=0.08, min_points=100):
    mins = points.min(axis=0)
    coords = np.floor((points - mins) / voxel_size).astype(np.int64)

    buckets = {}
    for i, c in enumerate(coords):
        key = tuple(c.tolist())
        buckets.setdefault(key, []).append(i)

    patches = [np.asarray(v, dtype=np.int64) for v in buckets.values() if len(v) > 0]
    large = [p for p in patches if len(p) >= min_points]
    small = [p for p in patches if len(p) < min_points]

    if len(large) == 0:
        return patches

    large_centers = np.asarray([points[p].mean(axis=0) for p in large])
    nbrs = NearestNeighbors(n_neighbors=1).fit(large_centers)

    merged = [list(p) for p in large]
    for p in small:
        c = points[p].mean(axis=0, keepdims=True)
        _, nn = nbrs.kneighbors(c)
        merged[int(nn[0, 0])].extend(p.tolist())

    return [np.asarray(p, dtype=np.int64) for p in merged]


def patch_flatness(points, idx):
    if len(idx) < 3:
        return np.inf
    pts = points[idx]
    centered = pts - pts.mean(axis=0, keepdims=True)
    cov = (centered.T @ centered) / max(len(idx) - 1, 1)
    eigvals = np.linalg.eigvalsh(cov)
    eigvals = np.maximum(eigvals, 0.0)
    return float(eigvals[0] / (eigvals.sum() + 1e-12))


def canonicalize_patch(patch_points, patch_normals):
    center = patch_points.mean(axis=0)
    pts = patch_points - center

    cov = (pts.T @ pts) / max(len(pts), 1)
    eigvals, eigvecs = np.linalg.eigh(cov)
    order = np.argsort(eigvals)[::-1]
    basis = eigvecs[:, order]

    if np.linalg.det(basis) < 0:
        basis[:, -1] *= -1.0

    canon_points = pts @ basis
    canon_normals = patch_normals @ basis

    scale = np.max(np.linalg.norm(canon_points, axis=1))
    if scale > 1e-12:
        canon_points = canon_points / scale

    return canon_points, canon_normals, basis, center, scale


def orient_normals_away_from_reference(points, normals, ref_point):
    v = points - ref_point[None, :]
    s = np.sum(normals * v, axis=1)
    out = normals.copy()
    out[s < 0] *= -1.0
    return out


def sample_or_pad_indices(m, n, rng):
    if m >= n:
        idx = rng.choice(m, size=n, replace=False)
    else:
        idx = rng.choice(m, size=n, replace=True)
    return idx


def majority_enforce_patch(normals_patch, weights=None):
    """
    强制 patch 内符号一致化（解决 s_abs 高、s_vec 低）
    normals_patch: (M,3)
    weights: (M,) optional
    """
    n = normals_patch.copy()
    if weights is None:
        m = n.sum(axis=0)
    else:
        w = weights.reshape(-1, 1)
        m = (w * n).sum(axis=0)
    nm = np.linalg.norm(m)
    if nm < 1e-12:
        return n
    mhat = m / nm
    flip = (n @ mhat) < 0
    n[flip] *= -1.0
    return n


# ----------------------------
# Visualization helpers (patch colors + normals lines)
# ----------------------------
def save_colored_ply(points, colors, out_path):
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points.astype(np.float64))
    pcd.colors = o3d.utility.Vector3dVector(colors.astype(np.float64))
    o3d.io.write_point_cloud(out_path, pcd)
    print(f"[OK] saved colored ply: {out_path}")


def build_patch_adjacency_from_centroids(centers, k=12, radius=None):
    P = len(centers)
    if P == 0:
        return []

    kk = min(k + 1, P)
    nn = NearestNeighbors(n_neighbors=kk).fit(centers)
    dist, ind = nn.kneighbors(centers)

    neigh = [set() for _ in range(P)]
    for i in range(P):
        for d, j in zip(dist[i, 1:], ind[i, 1:]):
            if radius is None or d <= radius:
                neigh[i].add(int(j))
                neigh[int(j)].add(int(i))
    return neigh


def greedy_maxmin_patch_coloring(neigh, n_candidates=256, seed=0):
    rng = np.random.RandomState(seed)
    P = len(neigh)
    hues = np.linspace(0, 1, n_candidates, endpoint=False)
    palette = np.array([colorsys.hsv_to_rgb(float(h), 0.85, 0.95) for h in hues], dtype=np.float64)

    deg = np.array([len(neigh[i]) for i in range(P)], dtype=np.int64)
    order = np.argsort(-deg + 1e-6 * rng.rand(P))

    color_idx = -np.ones((P,), dtype=np.int64)
    for pid in order:
        used = [color_idx[j] for j in neigh[pid] if color_idx[j] >= 0]
        if len(used) == 0:
            color_idx[pid] = int(rng.randint(0, n_candidates))
            continue
        used_rgb = palette[np.asarray(used, dtype=np.int64)]
        dist = np.linalg.norm(palette[:, None, :] - used_rgb[None, :, :], axis=2)
        score = dist.min(axis=1)
        color_idx[pid] = int(np.argmax(score))
    return color_idx, palette


def colorize_patches(points, patches, voxel_size, neighbor_k=12, neighbor_radius_scale=2.2, seed=0):
    centers = np.array([points[idx].mean(axis=0) for idx in patches], dtype=np.float64)
    radius = float(neighbor_radius_scale * voxel_size) if neighbor_radius_scale is not None else None
    neigh = build_patch_adjacency_from_centroids(centers, k=neighbor_k, radius=radius)
    cidx, palette = greedy_maxmin_patch_coloring(neigh, n_candidates=256, seed=seed)

    colors = np.zeros((len(points), 3), dtype=np.float64)
    for pid, idx in enumerate(patches):
        colors[idx] = palette[cidx[pid]]
    return colors


def write_lineset_ply_ascii(out_path, vertices, vertex_colors, edges):
    v = vertices
    c = np.clip(vertex_colors * 255.0, 0, 255).astype(np.uint8)
    e = edges.astype(np.int32)

    with open(out_path, "w") as f:
        f.write("ply\n")
        f.write("format ascii 1.0\n")
        f.write(f"element vertex {len(v)}\n")
        f.write("property float x\nproperty float y\nproperty float z\n")
        f.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
        f.write(f"element edge {len(e)}\n")
        f.write("property int vertex1\nproperty int vertex2\n")
        f.write("end_header\n")
        for i in range(len(v)):
            f.write(f"{v[i,0]} {v[i,1]} {v[i,2]} {int(c[i,0])} {int(c[i,1])} {int(c[i,2])}\n")
        for i in range(len(e)):
            f.write(f"{int(e[i,0])} {int(e[i,1])}\n")
    print(f"[OK] saved normal lineset (manual ply): {out_path}")


def save_colored_normals_lineset(points, normals, colors, out_path, normal_scale=0.03, stride=1):
    pts = points[::stride].astype(np.float64)
    nrm = normals[::stride].astype(np.float64)
    col = colors[::stride].astype(np.float64)
    nrm = nrm / (np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-12)

    M = len(pts)
    line_pts = np.empty((2 * M, 3), dtype=np.float64)
    line_pts[0::2] = pts
    line_pts[1::2] = pts + nrm * float(normal_scale)

    edges = np.empty((M, 2), dtype=np.int32)
    edges[:, 0] = np.arange(0, 2 * M, 2, dtype=np.int32)
    edges[:, 1] = np.arange(1, 2 * M, 2, dtype=np.int32)

    ls = o3d.geometry.LineSet()
    ls.points = o3d.utility.Vector3dVector(line_pts)
    ls.lines = o3d.utility.Vector2iVector(edges)
    ls.colors = o3d.utility.Vector3dVector(col)

    if hasattr(o3d.io, "write_line_set"):
        o3d.io.write_line_set(out_path, ls)
        print(f"[OK] saved colored normal lineset: {out_path}")
    else:
        vcol = np.empty((2 * M, 3), dtype=np.float64)
        vcol[0::2] = col
        vcol[1::2] = col
        write_lineset_ply_ascii(out_path, line_pts, vcol, edges)


# ----------------------------
# Patch coherency network (simple PointNet-style)
# ----------------------------
class CoherencyNet(nn.Module):
    def __init__(self, feat=256, dropout=0.2):
        super().__init__()
        self.mlp1 = nn.Sequential(
            nn.Linear(6, 64), nn.ReLU(),
            nn.Linear(64, 128), nn.ReLU(),
            nn.Linear(128, feat), nn.ReLU(),
        )
        self.mlp2 = nn.Sequential(
            nn.Linear(feat + feat, 256), nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128), nn.ReLU(),
            nn.Linear(128, 2),
        )

    def forward(self, x):
        f = self.mlp1(x)              # (B,N,feat)
        g = torch.max(f, dim=1)[0]    # (B,feat)
        g = g[:, None, :].expand_as(f)
        y = torch.cat([f, g], dim=-1)
        return self.mlp2(y)           # (B,N,2)


class EnsembleCoherency:
    def __init__(self, weight_paths, device="cuda"):
        self.device = device
        self.models = []
        for wp in weight_paths:
            m = CoherencyNet()
            sd = torch.load(wp, map_location=device)
            m.load_state_dict(sd)
            m.to(device).eval()
            self.models.append(m)

    @torch.no_grad()
    def predict(self, canon_points, canon_normals):
        x = np.concatenate([canon_points, canon_normals], axis=1).astype(np.float32)
        x = torch.from_numpy(x)[None].to(self.device)  # (1,N,6)
        probs = []
        for m in self.models:
            logits = m(x)
            p = torch.softmax(logits, dim=-1)[0, :, 1]
            probs.append(p)
        p = torch.stack(probs, dim=0).mean(dim=0).detach().cpu().numpy()
        conf = np.clip(2.0 * np.abs(p - 0.5), 0.05, 1.0)
        return p, conf


# ----------------------------
# Training dataset (self-supervised majority labels)
# ----------------------------
class PatchDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        mesh_paths,
        n_points_total=120000,
        voxel_size=0.08,
        min_patch_points=100,
        patch_n=256,
        noise_sigma=0.002,
        flip_p=0.20,
        ref_jitter=True,
        planar_filter=True,
        seed=0
    ):
        self.rng = np.random.RandomState(seed)
        self.samples = []

        for mp in tqdm(mesh_paths, desc="Preparing training patches"):
            mesh = trimesh.load(mp, force="mesh")
            if not isinstance(mesh, trimesh.Trimesh):
                continue
            if mesh.vertices.shape[0] < 3 or mesh.faces.shape[0] < 1:
                continue

            pts, _ = trimesh.sample.sample_surface(mesh, n_points_total)
            pts = pts.astype(np.float64)
            pts += self.rng.normal(scale=noise_sigma, size=pts.shape)

            n0 = estimate_normals_open3d(pts, radius=0.04, max_nn=30)
            patches = build_voxel_patches(pts, voxel_size=voxel_size, min_points=min_patch_points)

            for idx in patches:
                if len(idx) < 20:
                    continue

                if planar_filter:
                    f = patch_flatness(pts, idx)
                    if np.isfinite(f) and f < 0.01:
                        continue

                ppts = pts[idx]
                pn = n0[idx]

                if ref_jitter:
                    bb_min = ppts.min(axis=0)
                    bb_max = ppts.max(axis=0)
                    ref = self.rng.uniform(bb_min, bb_max)
                else:
                    ref = ppts.mean(axis=0)

                pn = orient_normals_away_from_reference(ppts, pn, ref)

                if flip_p > 0:
                    mask = self.rng.rand(len(pn)) < flip_p
                    pn = pn.copy()
                    pn[mask] *= -1.0

                canon_pts, canon_n, *_ = canonicalize_patch(ppts, pn)

                sub = sample_or_pad_indices(len(canon_pts), patch_n, self.rng)
                x_pts = canon_pts[sub]
                x_nrm = canon_n[sub]
                x = np.concatenate([x_pts, x_nrm], axis=1).astype(np.float32)  # (N,6)

                # majority label (as in paper)
                m = x_nrm.mean(axis=0)
                nm = np.linalg.norm(m)
                ref_dir = x_nrm[0] if nm < 1e-8 else m / nm
                y = ((x_nrm @ ref_dir) < 0).astype(np.int64)

                self.samples.append((x, y))

        if len(self.samples) == 0:
            raise RuntimeError("No training patches prepared. Check mesh paths / parameters.")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        x, y = self.samples[i]
        return torch.from_numpy(x), torch.from_numpy(y)


def train_coherency_net(
    mesh_dir,
    out_dir,
    epochs=20,
    lr=1e-3,
    batch_size=16,
    device="cuda",
    seed=0,
    ensemble_id=0
):
    set_seed(seed + ensemble_id)

    mesh_paths = []
    for fn in os.listdir(mesh_dir):
        if fn.lower().endswith((".obj", ".ply", ".stl", ".off")):
            mesh_paths.append(os.path.join(mesh_dir, fn))
    mesh_paths.sort()
    if len(mesh_paths) == 0:
        raise ValueError("No meshes found in mesh_dir")

    ds = PatchDataset(
        mesh_paths=mesh_paths,
        n_points_total=120000,
        voxel_size=0.08 + 0.01 * ensemble_id,
        min_patch_points=100,
        patch_n=256,
        noise_sigma=0.002,
        flip_p=0.20,
        ref_jitter=True,
        planar_filter=True,
        seed=seed + ensemble_id,
    )
    dl = torch.utils.data.DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=True)

    model = CoherencyNet().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)

    os.makedirs(out_dir, exist_ok=True)
    save_path = os.path.join(out_dir, f"coherency_net_{ensemble_id}.pth")

    for ep in range(epochs):
        model.train()
        losses = []
        for x, y in tqdm(dl, desc=f"Train ep {ep+1}/{epochs}"):
            x = x.to(device)
            y = y.to(device)
            logits = model(x)
            loss = F.cross_entropy(logits.reshape(-1, 2), y.reshape(-1))
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())

        print(f"[ep {ep+1}] loss={np.mean(losses):.6f}")
        torch.save(model.state_dict(), save_path)

    print(f"[OK] saved: {save_path}")


# ----------------------------
# Dipole field (paper-consistent direction)
# E ∝ (n - 3(n·rhat)rhat) / r^3
# ----------------------------
def dipole_field(query_points, source_points, source_normals, source_conf,
                eps=1e-6, r_min=0.0, batch_q=2048):
    if len(source_points) == 0:
        return np.zeros_like(query_points)

    Q = len(query_points)
    out = np.zeros((Q, 3), dtype=np.float64)

    sp = source_points.astype(np.float64)
    sn = source_normals.astype(np.float64)
    sc = source_conf.astype(np.float64)

    for st in range(0, Q, batch_q):
        ed = min(st + batch_q, Q)
        q = query_points[st:ed].astype(np.float64)

        r = q[:, None, :] - sp[None, :, :]
        dist = np.linalg.norm(r, axis=2)
        dist = np.maximum(dist, eps)

        if r_min > 0:
            near = dist < r_min
        else:
            near = None

        rhat = r / dist[:, :, None]
        ndotr = np.sum(sn[None, :, :] * rhat, axis=2)

        contrib = (sc[None, :, None] *
                   (sn[None, :, :] - 3.0 * ndotr[:, :, None] * rhat)
                  ) / (dist[:, :, None] ** 3)

        if near is not None:
            contrib[near] = 0.0

        out[st:ed] = np.sum(contrib, axis=1)

    return out


# ----------------------------
# Inference: local coherent phase
# ----------------------------
def local_patch_coherent(points, normals_unoriented, patches, net_ensemble,
                         patch_n=256, seed=0, majority_post=True):
    rng = np.random.RandomState(seed)
    N = len(points)

    normals = normals_unoriented.copy()
    conf = np.ones((N,), dtype=np.float64) * 0.5
    flip_prob_all = np.ones((N,), dtype=np.float64) * 0.5

    for idx in tqdm(patches, desc="Local coherent phase"):
        ppts = points[idx]
        pn = normals[idx]

        # reference-based initial sign (paper inference uses patch COM)
        ref = ppts.mean(axis=0)
        pn = orient_normals_away_from_reference(ppts, pn, ref)

        canon_pts, canon_n, *_ = canonicalize_patch(ppts, pn)

        # fixed N input to net
        sub = sample_or_pad_indices(len(canon_pts), patch_n, rng)
        canon_ptsN = canon_pts[sub]
        canon_nN = canon_n[sub]

        flip_p, cN = net_ensemble.predict(canon_ptsN, canon_nN)

        # map to all points by nearest in canonical space
        nbrs = NearestNeighbors(n_neighbors=1).fit(canon_ptsN)
        _, nn = nbrs.kneighbors(canon_pts)
        nn = nn[:, 0]

        local_flip_prob = flip_p[nn]
        local_conf = cN[nn]

        pn2 = pn.copy()
        pn2[local_flip_prob > 0.5] *= -1.0

        # IMPORTANT: enforce patch majority coherence as a post-process
        if majority_post:
            pn2 = majority_enforce_patch(pn2, weights=local_conf)

        normals[idx] = pn2
        conf[idx] = local_conf
        flip_prob_all[idx] = local_flip_prob

    normals /= (np.linalg.norm(normals, axis=1, keepdims=True) + 1e-12)
    return normals, conf, flip_prob_all


# ----------------------------
# Inference: global dipole propagation (patch-based)
# ----------------------------
def dipole_patch_propagation(points, normals, conf, patches,
                             patch_repr=64, seed=1, r_min=0.0):
    rng = np.random.RandomState(seed)

    P = len(patches)
    flat = np.array([patch_flatness(points, idx) for idx in patches], dtype=np.float64)
    seed_patch = int(np.nanargmin(flat)) if np.any(np.isfinite(flat)) else int(np.argmax([len(p) for p in patches]))

    patch_rep_idx = []
    for idx in patches:
        idx = np.asarray(idx, dtype=np.int64)
        if len(idx) <= patch_repr:
            rep = idx
        else:
            rep = rng.choice(idx, size=patch_repr, replace=False)
        patch_rep_idx.append(rep)

    oriented = np.zeros((P,), dtype=bool)
    oriented[seed_patch] = True
    order = [seed_patch]

    # sources (reps)
    src_pts = points[patch_rep_idx[seed_patch]].copy()
    src_n   = normals[patch_rep_idx[seed_patch]].copy()
    src_c   = conf[patch_rep_idx[seed_patch]].copy()

    # cache field on all rep points
    rep_points_all = np.concatenate([points[r] for r in patch_rep_idx], axis=0)
    rep_owner = np.concatenate([np.full(len(r), i, dtype=np.int64) for i, r in enumerate(patch_rep_idx)], axis=0)
    rep_normals_all = np.concatenate([normals[r] for r in patch_rep_idx], axis=0)
    rep_conf_all = np.concatenate([conf[r] for r in patch_rep_idx], axis=0)

    field_rep = dipole_field(rep_points_all, src_pts, src_n, src_c, batch_q=4096, r_min=r_min)
    print(f"Seed patch = {seed_patch} / {P}")

    while oriented.sum() < P:
        energies = np.zeros((P,), dtype=np.float64)

        dots = np.sum(rep_normals_all * field_rep, axis=1)
        contrib = rep_conf_all * dots
        np.add.at(energies, rep_owner, contrib)

        energies[oriented] = 0.0
        pid = int(np.argmax(np.abs(energies)))
        if oriented[pid]:
            break

        V = float(energies[pid])
        if V < 0:
            normals[patches[pid]] *= -1.0
            mask = (rep_owner == pid)
            rep_normals_all[mask] *= -1.0

        oriented[pid] = True
        order.append(pid)

        rep = patch_rep_idx[pid]
        new_pts = points[rep]
        new_n = normals[rep]
        new_c = conf[rep]

        field_rep += dipole_field(rep_points_all, new_pts, new_n, new_c, batch_q=4096, r_min=r_min)

        src_pts = np.concatenate([src_pts, new_pts], axis=0)
        src_n   = np.concatenate([src_n,   new_n], axis=0)
        src_c   = np.concatenate([src_c,   new_c], axis=0)

        if len(order) % 10 == 0 or oriented.sum() == P:
            print(f"dipole propagation {oriented.sum()}/{P}")

    normals /= (np.linalg.norm(normals, axis=1, keepdims=True) + 1e-12)
    return normals, order, (src_pts, src_n, src_c), patch_rep_idx


# ----------------------------
# Inference: diffusion (iterative leave-one-out + gating)
# ----------------------------
def diffusion_leave_one_out_iter(points, normals, conf, patches, patch_rep_idx,
                                 iters=3, eps=1e-6, r_min=0.0,
                                 cmin=0.0, margin=0.0):
    n = normals.copy()
    n /= (np.linalg.norm(n, axis=1, keepdims=True) + 1e-12)

    for t in range(iters):
        # global sources from reps with current normals
        src_idx = np.concatenate(patch_rep_idx, axis=0)
        src_pts = points[src_idx]
        src_n = n[src_idx]
        src_c = conf[src_idx]

        field_all = dipole_field(points, src_pts, src_n, src_c, eps=eps, batch_q=4096, r_min=r_min)

        total_flip = 0
        fixed = n.copy()

        for pid, idx in enumerate(patches):
            idx = np.asarray(idx, dtype=np.int64)
            if len(idx) == 0:
                continue
            rep = patch_rep_idx[pid]

            self_field = dipole_field(points[idx], points[rep], fixed[rep], conf[rep],
                                      eps=eps, batch_q=4096, r_min=r_min)
            other_field = field_all[idx] - self_field

            dots = np.sum(fixed[idx] * other_field, axis=1)
            ok = conf[idx] > cmin
            flip = (dots < -margin) & ok
            total_flip += int(np.sum(flip))
            fixed[idx[flip]] *= -1.0

        fixed /= (np.linalg.norm(fixed, axis=1, keepdims=True) + 1e-12)
        n = fixed
        print(f"[diffusion] iter {t+1}/{iters}: flips={total_flip} ({100.0*total_flip/len(points):.3f}%)")

    return n


# ----------------------------
# Output
# ----------------------------
def save_oriented_ply(points, normals, out_path):
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points.astype(np.float64))
    pcd.normals = o3d.utility.Vector3dVector(normals.astype(np.float64))
    o3d.io.write_point_cloud(out_path, pcd)
    print(f"[OK] saved oriented point cloud: {out_path}")


def poisson_reconstruct(points, normals, out_mesh_path, depth=9):
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points.astype(np.float64))
    pcd.normals = o3d.utility.Vector3dVector(normals.astype(np.float64))

    mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(pcd, depth=depth)
    densities = np.asarray(densities)
    keep = densities > np.quantile(densities, 0.02)
    mesh.remove_vertices_by_mask(~keep)
    mesh.compute_vertex_normals()
    o3d.io.write_triangle_mesh(out_mesh_path, mesh)
    print(f"[OK] saved poisson mesh: {out_mesh_path}")


# ----------------------------
# CLI
# ----------------------------
def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)

    # train
    p_tr = sub.add_parser("train")
    p_tr.add_argument("--mesh_dir", required=True)
    p_tr.add_argument("--out_dir", required=True)
    p_tr.add_argument("--epochs", type=int, default=20)
    p_tr.add_argument("--lr", type=float, default=1e-3)
    p_tr.add_argument("--batch", type=int, default=16)
    p_tr.add_argument("--device", default="cuda")
    p_tr.add_argument("--seed", type=int, default=0)
    p_tr.add_argument("--ensemble_id", type=int, default=0)

    # orient
    p_or = sub.add_parser("orient")
    p_or.add_argument("--input", required=True, help="xyz/txt Nx3 or ply/pcd")
    p_or.add_argument("--weights", required=True, nargs="+", help="ensemble weight paths")
    p_or.add_argument("--device", default="cuda")
    p_or.add_argument("--no_normalize", action="store_true")

    # normals estimation
    p_or.add_argument("--radius", type=float, default=0.06)
    p_or.add_argument("--max_nn", type=int, default=30)

    # patch params
    p_or.add_argument("--voxel_size", type=float, default=0.08)
    p_or.add_argument("--min_patch_points", type=int, default=100)
    p_or.add_argument("--patch_n", type=int, default=256)
    p_or.add_argument("--patch_repr", type=int, default=64)

    # dipole / diffusion params
    p_or.add_argument("--r_min", type=float, default=0.0, help="near-field cutoff for dipole field")
    p_or.add_argument("--diff_iters", type=int, default=3)
    p_or.add_argument("--diff_cmin", type=float, default=0.0)
    p_or.add_argument("--diff_margin", type=float, default=0.0)

    # save network outputs
    p_or.add_argument("--save_conf", default=None, help="save per-point confidence to npy (N,)")
    p_or.add_argument("--save_flip_prob", default=None, help="save per-point flip probability to npy (N,)")

    # visualization outputs
    p_or.add_argument("--patch_vis_ply", default=None)
    p_or.add_argument("--patch_neighbor_k", type=int, default=12)
    p_or.add_argument("--patch_neighbor_radius_scale", type=float, default=2.2)
    p_or.add_argument("--patch_normals_vis", default=None)
    p_or.add_argument("--normals_stage", choices=["raw", "local", "final"], default="final")
    p_or.add_argument("--normal_scale", type=float, default=0.03)
    p_or.add_argument("--normal_stride", type=int, default=1)

    # outputs
    p_or.add_argument("--out_ply", default="oriented_normals.ply")
    p_or.add_argument("--poisson", action="store_true")
    p_or.add_argument("--poisson_depth", type=int, default=9)

    args = parser.parse_args()

    if args.cmd == "train":
        train_coherency_net(
            mesh_dir=args.mesh_dir,
            out_dir=args.out_dir,
            epochs=args.epochs,
            lr=args.lr,
            batch_size=args.batch,
            device=args.device,
            seed=args.seed,
            ensemble_id=args.ensemble_id,
        )
        return

    if args.cmd == "orient":
        points = load_points(args.input)
        if not args.no_normalize:
            points, _, _ = normalize_points(points)

        print("[1] estimate unoriented normals (raw)...")
        n0 = estimate_normals_open3d(points, radius=args.radius, max_nn=args.max_nn)

        print("[2] build patches...")
        patches = build_voxel_patches(points, voxel_size=args.voxel_size, min_points=args.min_patch_points)
        print(f"patches: {len(patches)}")

        patch_colors = None
        if args.patch_vis_ply is not None or args.patch_normals_vis is not None:
            patch_colors = colorize_patches(
                points, patches,
                voxel_size=args.voxel_size,
                neighbor_k=args.patch_neighbor_k,
                neighbor_radius_scale=args.patch_neighbor_radius_scale,
                seed=0
            )
        if args.patch_vis_ply is not None:
            save_colored_ply(points, patch_colors, args.patch_vis_ply)

        print("[3] local coherent phase (network + majority post)...")
        ens = EnsembleCoherency(args.weights, device=args.device)
        n1, c1, flip_prob = local_patch_coherent(points, n0, patches, ens, patch_n=args.patch_n, seed=0, majority_post=True)

        # ---- save conf.npy / flip_prob.npy ----
        if args.save_conf is not None:
            np.save(args.save_conf, c1.astype(np.float32))
            print(f"[OK] saved conf: {args.save_conf} (shape {c1.shape})")
        if args.save_flip_prob is not None:
            np.save(args.save_flip_prob, flip_prob.astype(np.float32))
            print(f"[OK] saved flip_prob: {args.save_flip_prob} (shape {flip_prob.shape})")
        # --------------------------------------

        print("[4] global dipole propagation...")
        n2, order, sources, patch_rep_idx = dipole_patch_propagation(
            points, n1, c1, patches, patch_repr=args.patch_repr, seed=1, r_min=args.r_min
        )

        print("[5] diffusion (iterative leave-one-out)...")
        n3 = diffusion_leave_one_out_iter(
            points, n2, c1, patches, patch_rep_idx,
            iters=args.diff_iters, r_min=args.r_min,
            cmin=args.diff_cmin, margin=args.diff_margin
        )

        if args.patch_normals_vis is not None:
            if args.normals_stage == "raw":
                vis_normals = n0
            elif args.normals_stage == "local":
                vis_normals = n1
            else:
                vis_normals = n3

            save_colored_normals_lineset(
                points,
                vis_normals,
                patch_colors,
                out_path=args.patch_normals_vis,
                normal_scale=args.normal_scale,
                stride=max(1, args.normal_stride),
            )

        save_oriented_ply(points, n3, args.out_ply)

        if args.poisson:
            poisson_reconstruct(points, n3, out_mesh_path="poisson_mesh.ply", depth=args.poisson_depth)


if __name__ == "__main__":
    main()