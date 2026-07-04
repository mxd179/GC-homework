import argparse
import os
import glob
import numpy as np
from sklearn.neighbors import NearestNeighbors

def load_xyz_normal(path):
    data = np.loadtxt(path)

    if data.ndim == 1:
        data = data.reshape(1, -1)

    if data.shape[1] < 6:
        raise ValueError(f"{path} must contain x y z nx ny nz")

    points = data[:, :3].astype(np.float64)
    normals = data[:, 3:6].astype(np.float64)

    mask = np.all(np.isfinite(points), axis=1) & np.all(np.isfinite(normals), axis=1)
    points = points[mask]
    normals = normals[mask]

    normals /= np.linalg.norm(normals, axis=1, keepdims=True) + 1e-12

    if len(points) < 10:
        raise ValueError(f"{path} has too few valid points")

    return points, normals

def normalize_to_unit_cube(points):
    mins = points.min(axis=0)
    maxs = points.max(axis=0)
    center = 0.5 * (mins + maxs)
    scale = np.max(maxs - mins)

    points = (points - center) / (scale + 1e-12)
    return points

def estimate_pca_normals(points, k=30):
    k = min(k, len(points) - 1)
    nbrs = NearestNeighbors(n_neighbors=k + 1).fit(points)
    _, indices = nbrs.kneighbors(points)

    normals = np.zeros_like(points)

    for i in range(len(points)):
        neigh = points[indices[i, 1:]]
        centroid = neigh.mean(axis=0)
        centered = neigh - centroid
        cov = centered.T @ centered / max(len(neigh) - 1, 1)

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

    patches = [
        np.asarray(v, dtype=np.int64)
        for v in buckets.values()
        if len(v) > 0
    ]

    if len(patches) == 0:
        return []

    large = [p for p in patches if len(p) >= min_points]
    small = [p for p in patches if len(p) < min_points]

    if len(large) == 0:
        return [np.arange(len(points), dtype=np.int64)]

    large_centers = np.asarray([points[p].mean(axis=0) for p in large])
    nbrs = NearestNeighbors(n_neighbors=1).fit(large_centers)

    merged = [list(p) for p in large]

    for p in small:
        c = points[p].mean(axis=0, keepdims=True)
        _, nn = nbrs.kneighbors(c)
        merged[int(nn[0, 0])].extend(p.tolist())

    return [
        np.asarray(p, dtype=np.int64)
        for p in merged
        if len(p) >= 16
    ]

def canonicalize_patch(points, normals):
    center = points.mean(axis=0)
    pts = points - center

    cov = pts.T @ pts / max(len(pts) - 1, 1)
    eigvals, eigvecs = np.linalg.eigh(cov)

    order = np.argsort(eigvals)[::-1]
    basis = eigvecs[:, order]

    if np.linalg.det(basis) < 0:
        basis[:, -1] *= -1.0

    pts = pts @ basis
    normals = normals @ basis

    scale = np.max(np.linalg.norm(pts, axis=1))
    if scale > 1e-12:
        pts = pts / scale

    return pts, normals

def orient_away_from_reference(points, normals, reference):
    oriented = normals.copy()
    direction = points - reference[None, :]
    dots = np.sum(oriented * direction, axis=1)
    oriented[dots < 0] *= -1.0
    return oriented

def make_majority_flip_labels(input_normals, gt_normals):
    """
    论文的 majority-based label 近似版本。

    input_normals: 初始化后的估计法线
    gt_normals: mesh 采样得到的真实 outward normals

    patch 本身没有 inside/outside，因此不能直接要求 input normal 等于 gt normal。
    要先判断当前 patch 里多数估计法线更接近 gt 还是 -gt。
    """
    agreement = np.sum(input_normals * gt_normals, axis=1)

    majority_sign = 1.0
    if np.mean(agreement >= 0.0) < 0.5:
        majority_sign = -1.0

    target_normals = majority_sign * gt_normals
    labels = np.sum(input_normals * target_normals, axis=1) < 0.0

    return labels.astype(np.int64)

def is_planar_patch(points, threshold=0.002):
    if len(points) < 16:
        return True

    centered = points - points.mean(axis=0, keepdims=True)
    cov = centered.T @ centered / max(len(points) - 1, 1)

    try:
        eigvals = np.linalg.eigvalsh(cov)
    except np.linalg.LinAlgError:
        return True

    eigvals = np.maximum(eigvals, 0.0)
    ratio = eigvals[0] / (eigvals.sum() + 1e-12)

    return ratio < threshold

def sample_or_pad(points, normals, labels, num_points):
    n = len(points)

    if n >= num_points:
        choice = np.random.choice(n, num_points, replace=False)
    else:
        choice = np.random.choice(n, num_points, replace=True)

    return points[choice], normals[choice], labels[choice]

def augment_normals(normals, flip_prob=0.15):
    normals = normals.copy()
    mask = np.random.rand(len(normals)) < flip_prob
    normals[mask] *= -1.0
    return normals

def process_file(path, out_dir, split, args, file_index):
    points, gt_normals = load_xyz_normal(path)
    points = normalize_to_unit_cube(points)

    estimated_normals = estimate_pca_normals(points, k=args.k)

    patches = build_voxel_patches(
        points,
        voxel_size=args.voxel_size,
        min_points=args.min_patch_points,
    )

    saved = 0

    for patch_id, idx in enumerate(patches):
        patch_points = points[idx]
        patch_gt_normals = gt_normals[idx]
        patch_est_normals = estimated_normals[idx]

        if args.filter_planar and is_planar_patch(patch_points, threshold=args.planar_threshold):
            continue

        for aug_id in range(args.augmentations):
            mins = patch_points.min(axis=0)
            maxs = patch_points.max(axis=0)

            if args.random_reference:
                reference = np.random.uniform(mins, maxs)
            else:
                reference = patch_points.mean(axis=0)

            input_normals = orient_away_from_reference(
                patch_points,
                patch_est_normals,
                reference,
            )

            input_normals = augment_normals(
                input_normals,
                flip_prob=args.random_flip_prob,
            )

            labels = make_majority_flip_labels(
                input_normals,
                patch_gt_normals,
            )

            canon_points, canon_normals = canonicalize_patch(
                patch_points,
                input_normals,
            )

            canon_points, canon_normals, labels = sample_or_pad(
                canon_points,
                canon_normals,
                labels,
                args.num_points,
            )

            x = np.concatenate([canon_points, canon_normals], axis=1).astype(np.float32)
            y = labels.astype(np.int64)

            out_path = os.path.join(
                out_dir,
                split,
                f"shape{file_index:05d}_patch{patch_id:05d}_aug{aug_id:02d}.npz",
            )

            np.savez_compressed(out_path, x=x, y=y)
            saved += 1

    return saved

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", required=True, help="folder containing txt/xyz files with x y z nx ny nz")
    parser.add_argument("--out_dir", default="dataset_patches")
    parser.add_argument("--num_points", type=int, default=512)
    parser.add_argument("--k", type=int, default=30)
    parser.add_argument("--voxel_size", type=float, default=0.08)
    parser.add_argument("--min_patch_points", type=int, default=100)
    parser.add_argument("--augmentations", type=int, default=8)
    parser.add_argument("--random_flip_prob", type=float, default=0.15)
    parser.add_argument("--random_reference", action="store_true")
    parser.add_argument("--filter_planar", action="store_true")
    parser.add_argument("--planar_threshold", type=float, default=0.002)
    parser.add_argument("--val_ratio", type=float, default=0.1)
    args = parser.parse_args()

    os.makedirs(os.path.join(args.out_dir, "train"), exist_ok=True)
    os.makedirs(os.path.join(args.out_dir, "val"), exist_ok=True)

    files = sorted(
        glob.glob(os.path.join(args.input_dir, "*.txt")) +
        glob.glob(os.path.join(args.input_dir, "*.xyz"))
    )

    if len(files) == 0:
        raise ValueError("no .txt or .xyz files found")

    rng = np.random.default_rng(0)
    order = rng.permutation(len(files))
    val_count = max(1, int(len(files) * args.val_ratio))
    val_set = set(order[:val_count].tolist())

    total_train = 0
    total_val = 0

    for i, path in enumerate(files):
        split = "val" if i in val_set else "train"
        print(f"[{i + 1}/{len(files)}] {split}: {path}")

        count = process_file(path, args.out_dir, split, args, i)

        if split == "train":
            total_train += count
        else:
            total_val += count

        print(f"    saved patches: {count}")

    print(f"[OK] train patches: {total_train}")
    print(f"[OK] val patches: {total_val}")

if __name__ == "__main__":
    main()