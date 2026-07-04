import argparse
import os
import numpy as np
import open3d as o3d
from sklearn.neighbors import NearestNeighbors
from scipy.sparse.csgraph import minimum_spanning_tree
from patchnet import PatchNet

def load_xyz(path):
    pts = np.loadtxt(path)

    if pts.ndim == 1:
        pts = pts.reshape(1, -1)

    if pts.shape[1] > 3:
        pts = pts[:, :3]

    pts = pts.astype(np.float64)

    mask = np.all(np.isfinite(pts), axis=1)
    pts = pts[mask]

    if len(pts) < 3:
        raise ValueError("input point cloud must contain at least 3 valid points")

    return pts

def normalize_points(points):
    center = points.mean(axis=0)
    points = points - center
    scale = np.max(np.linalg.norm(points, axis=1))
    points = points / scale
    return points, center, scale

def estimate_pca_normals(points, k=20):
    nbrs = NearestNeighbors(n_neighbors=k + 1).fit(points)
    _, indices = nbrs.kneighbors(points)

    normals = np.zeros_like(points)

    for i in range(points.shape[0]):
        neigh = points[indices[i, 1:]]
        centroid = neigh.mean(axis=0)
        cov = (neigh - centroid).T @ (neigh - centroid)
        eigvals, eigvecs = np.linalg.eigh(cov)
        normals[i] = eigvecs[:, np.argmin(eigvals)]

    normals /= np.linalg.norm(normals, axis=1, keepdims=True) + 1e-12
    return normals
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
def canonicalize_patch(patch_points, patch_normals):
    center = patch_points.mean(axis=0)
    pts = patch_points - center

    cov = pts.T @ pts / max(len(pts), 1)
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

class PatchOrientationModel:
    def __init__(self, weight_path=None, device="cpu"):
        self.model = None
        self.device = device

        if weight_path is not None:
            import torch
            self.model = PatchNet()
            self.model.load_state_dict(torch.load(weight_path, map_location=device))
            self.model.to(device)
            self.model.eval()

    def predict(self, points, normals):
        if self.model is None:
            return None

        import torch

        x = np.concatenate([points, normals], axis=1).astype(np.float32)
        x = torch.from_numpy(x)[None].to(self.device)

        with torch.no_grad():
            logits = self.model(x)
            prob = torch.softmax(logits, dim=-1)[0, :, 1].cpu().numpy()

        confidence = np.abs(prob - 0.5) * 2.0
        confidence = np.clip(confidence, 0.05, 1.0)

        return prob, confidence
def orient_patch_by_mst(points, normals, idx):
    """
    patch 内局部一致化。
    论文这里用 neural patch coherency network。
    这里用 MST 近似：相邻点法线夹角小则连接，沿树传播翻转。
    """
    patch_pts = points[idx]
    patch_normals = normals[idx].copy()

    m = len(idx)
    if m < 3:
        return patch_normals, 0.0

    k = min(12, m - 1)
    nbrs = NearestNeighbors(n_neighbors=k + 1).fit(patch_pts)
    _, neigh = nbrs.kneighbors(patch_pts)

    W = np.full((m, m), np.inf)

    for i in range(m):
        for j in neigh[i, 1:]:
            d = np.linalg.norm(patch_pts[i] - patch_pts[j])
            normal_cost = 1.0 - abs(np.dot(patch_normals[i], patch_normals[j]))
            W[i, j] = d + normal_cost
            W[j, i] = W[i, j]

    mst = minimum_spanning_tree(W).toarray()
    graph = [[] for _ in range(m)]

    edges = np.argwhere(mst > 0)
    for a, b in edges:
        graph[a].append(b)
        graph[b].append(a)

    visited = np.zeros(m, dtype=bool)
    stack = [0]
    visited[0] = True

    while stack:
        u = stack.pop()
        for v in graph[u]:
            if visited[v]:
                continue
            if np.dot(patch_normals[u], patch_normals[v]) < 0:
                patch_normals[v] *= -1.0
            visited[v] = True
            stack.append(v)

    # patch normal 用平均方向表示
    patch_mean = patch_normals.mean(axis=0)
    patch_mean /= np.linalg.norm(patch_mean) + 1e-12

    # 置信度：patch 内法线越一致，置信度越高
    confidence = np.mean(np.abs(patch_normals @ patch_mean))

    return patch_normals, confidence
def coherent_patch_phase(points, normals, patches, patch_model=None):
    point_normals = normals.copy()
    point_confidences = np.ones(len(points), dtype=np.float64) * 0.5

    for idx in patches:
        patch_pts = points[idx]
        patch_normals = point_normals[idx]

        canon_pts, canon_normals, basis, _, _ = canonicalize_patch(
            patch_pts,
            patch_normals,
        )

        pred = None
        if patch_model is not None:
            pred = patch_model.predict(canon_pts, canon_normals)

        if pred is not None:
            
            flip_prob, conf = pred
            local_normals = patch_normals.copy()
            local_normals[flip_prob > 0.5] *= -1.0
            point_normals[idx] = local_normals
            point_confidences[idx] = conf
        else:
            local_normals, conf = orient_patch_by_mst(points, point_normals, idx)
            point_normals[idx] = local_normals
            point_confidences[idx] = conf

    return point_normals, point_confidences
def dipole_field_points(query_points, source_points, source_normals, source_confidences, eps=1e-5, batch=512):
    if len(source_points) == 0:
        return np.zeros_like(query_points)

    field = np.zeros_like(query_points)

    for start in range(0, len(query_points), batch):
        end = min(start + batch, len(query_points))
        q = query_points[start:end]

        r = q[:, None, :] - source_points[None, :, :]
        dist = np.linalg.norm(r, axis=2)
        dist = np.maximum(dist, eps)

        r_hat = r / dist[:, :, None]
        n = source_normals[None, :, :]
        c = source_confidences[None, :, None]

        ndotr = np.sum(n * r_hat, axis=2)

        contrib = c * (
            3.0 * ndotr[:, :, None] * r_hat - n
        ) / (dist[:, :, None] ** 3)

        field[start:end] = contrib.sum(axis=1)

    return field

def dipole_propagation_points(points, point_normals, point_confidences, patches):
    num_patches = len(patches)
    oriented = np.zeros(num_patches, dtype=bool)
    normals = point_normals.copy()

    patch_flatness = []
    for idx in patches:
        idx = np.asarray(idx, dtype=np.int64)
        if len(idx) < 3:
            patch_flatness.append(np.inf)
            continue

        pts = points[idx]
        centered = pts - pts.mean(axis=0, keepdims=True)
        cov = centered.T @ centered / max(len(idx) - 1, 1)
        eigvals = np.linalg.eigvalsh(cov)
        eigvals = np.maximum(eigvals, 0.0)
        patch_flatness.append(float(eigvals[0] / (eigvals.sum() + 1e-12)))

    patch_flatness = np.asarray(patch_flatness)
    valid_seed = np.where(np.isfinite(patch_flatness))[0]
    if len(valid_seed) == 0:
        seed = int(np.argmax([len(p) for p in patches]))
    else:
        seed = int(valid_seed[np.argmin(patch_flatness[valid_seed])])

    field_all = np.zeros_like(points)
    order = []

    def add_patch_to_field(pid):
        idx = patches[pid]
        if len(idx) == 0:
            return

        field_all[:] += dipole_field_points(
            points,
            points[idx],
            normals[idx],
            point_confidences[idx],
            batch=512,
        )

    oriented[seed] = True
    order.append(seed)
    add_patch_to_field(seed)

    print(f"    seed patch: {seed}, patches={num_patches}", flush=True)

    while oriented.sum() < num_patches:
        rest_patch_ids = np.where(~oriented)[0]

        best_patch = None
        best_score_abs = -np.inf
        best_energy = 0.0

        for pid in rest_patch_ids:
            idx = patches[pid]
            if len(idx) == 0:
                continue

            energy = np.sum(
                point_confidences[idx] *
                np.sum(normals[idx] * field_all[idx], axis=1)
            )

            score_abs = abs(float(energy))
            if score_abs > best_score_abs:
                best_score_abs = score_abs
                best_energy = float(energy)
                best_patch = int(pid)

        if best_patch is None:
            break

        if best_energy < 0:
            normals[patches[best_patch]] *= -1.0

        oriented[best_patch] = True
        order.append(best_patch)

        add_patch_to_field(best_patch)

        if len(order) % 10 == 0 or len(order) == num_patches:
            print(
                f"    dipole propagation: {len(order)}/{num_patches}",
                flush=True,
            )

    return normals, order, field_all
def diffuse_to_points_by_field(normals, field_all):
    fixed = normals.copy()

    dots = np.sum(fixed * field_all, axis=1)
    fixed[dots < 0] *= -1.0

    fixed /= np.linalg.norm(fixed, axis=1, keepdims=True) + 1e-12
    return fixed
'''
def diffuse_to_points_by_patch(points, normals, confidences, patches):
    fixed = normals.copy()

    all_indices = np.arange(len(points))

    for pid, idx in enumerate(patches):
        mask = np.ones(len(points), dtype=bool)
        mask[idx] = False
        src = all_indices[mask]

        field = dipole_field_points(
            points[idx],
            points[src],
            fixed[src],
            confidences[src],
        )

        dots = np.sum(fixed[idx] * field, axis=1)
        fixed[idx[dots < 0]] *= -1.0

    return fixed

'''
def save_oriented_ply(points, normals, out_path):
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    pcd.normals = o3d.utility.Vector3dVector(normals)
    o3d.io.write_point_cloud(out_path, pcd)
    print(f"[OK] saved oriented point cloud: {out_path}")

def poisson_reconstruct(points, normals, out_mesh_path, depth=9):
    """
    这里用 Open3D 直接跑 Poisson。
    如果你要用 MeshLab，也可以只输出 oriented.ply，然后在 MeshLab 里跑：
    Filters -> Remeshing, Simplification and Reconstruction -> Surface Reconstruction: Screened Poisson
    """
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    pcd.normals = o3d.utility.Vector3dVector(normals)

    mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
        pcd,
        depth=depth,
    )

    densities = np.asarray(densities)
    keep = densities > np.quantile(densities, 0.02)
    mesh.remove_vertices_by_mask(~keep)

    mesh.compute_vertex_normals()
    o3d.io.write_triangle_mesh(out_mesh_path, mesh)
    print(f"[OK] saved poisson mesh: {out_mesh_path}")

def evaluate_consistency(points, normals, k=10):
    nbrs = NearestNeighbors(n_neighbors=k + 1).fit(points)
    _, idx = nbrs.kneighbors(points)

    vals = []
    for i in range(len(points)):
        neigh = idx[i, 1:]
        dots = normals[i] @ normals[neigh].T
        vals.append(np.mean(dots > 0))

    local_consistency = float(np.mean(vals))

    center = points.mean(axis=0)
    outward_ratio = float(np.mean(np.sum((points - center) * normals, axis=1) > 0))

    return local_consistency, outward_ratio

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="input xyz/txt file, shape Nx3")
    parser.add_argument("--oriented_ply", default="oriented_normals.ply")
    parser.add_argument("--mesh", default="poisson_mesh.ply")
    parser.add_argument("--k", type=int, default=30, help="PCA neighbor size")
    parser.add_argument("--patch_size", type=int, default=256)
    parser.add_argument("--poisson", action="store_true")
    parser.add_argument("--poisson_depth", type=int, default=9)
    parser.add_argument("--no_normalize", action="store_true")
    parser.add_argument("--model", default=None)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--voxel_size", type=float, default=0.08)
    parser.add_argument("--min_patch_points", type=int, default=100)
    args = parser.parse_args()

    points = load_xyz(args.input)
    patch_model = None
    if args.model is not None:
        patch_model = PatchOrientationModel(args.model, device=args.device)
    if not args.no_normalize:
        points, center, scale = normalize_points(points)

    print("[1] estimating unoriented normals by local PCA...")
    normals = estimate_pca_normals(points, k=args.k)

    before_local, before_outward = evaluate_consistency(points, normals)
    print(f"    before orientation: local consistency={before_local:.4f}, outward ratio={before_outward:.4f}")

    print("[2] building patches...")
    patches = build_voxel_patches(
    points,
    voxel_size=args.voxel_size,
    min_points=args.min_patch_points,
)
    print(f"    number of patches: {len(patches)}")

    print("[3] making each patch locally coherent...")
    point_normals, point_confidences = coherent_patch_phase(
        points,
        normals,
        patches,
        patch_model=patch_model,
    )

    print("[4] global dipole propagation...")
    oriented_normals, order, field_all = dipole_propagation_points(
    points,
    point_normals,
    point_confidences,
    patches,
)

    print("[5] diffusion from oriented field to all point normals...")
    final_normals = diffuse_to_points_by_field(
        oriented_normals,
        field_all,
    )
    

    after_local, after_outward = evaluate_consistency(points, final_normals)
    print(f"    after orientation: local consistency={after_local:.4f}, outward ratio={after_outward:.4f}")

    save_oriented_ply(points, final_normals, args.oriented_ply)

    if args.poisson:
        print("[6] poisson reconstruction...")
        poisson_reconstruct(points, final_normals, args.mesh, depth=args.poisson_depth)

if __name__ == "__main__":
    main()