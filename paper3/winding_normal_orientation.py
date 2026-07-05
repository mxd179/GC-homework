#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
增强版：基于 winding number 正则化的点云法线全局一致定向 + 表面重建。

针对稀疏点云、薄壁、破洞问题，本版本加入：
1. Open3D/PCA 法线初始化；
2. 多 seed 优化并选择最低目标函数；
3. 子集优化 + 全量点法线传播；
4. Open3D 局部一致化兜底；
5. Poisson 重建和 Ball Pivoting 重建两种输出方式。

依赖：
    pip install numpy scipy trimesh open3d

示例：
    python winding_normal_recon_enhanced.py input.xyz out.xyz \
        --mesh-output recon.ply \
        --max-points 1200 \
        --propagate-to-full \
        --init-method open3d \
        --multi-seeds 0,1,2 \
        --max-iter 80 \
        --area-knn 8 \
        --query-min-dist-factor 0.35 \
        --poisson-depth 6 \
        --poisson-density-quantile 0.0
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from typing import List, Tuple, Optional

import numpy as np
from scipy.optimize import minimize
from scipy.spatial import Voronoi, cKDTree, QhullError

EPS = 1e-12

@dataclass
class VoronoiData:
    """保存 Voronoi 查询点、每个 cell 对应的 query 索引、面积权重。"""
    queries: np.ndarray
    cell_query_indices: List[np.ndarray]
    area_weights: np.ndarray

class EarlyStop(Exception):
    """用于在 callback 里手动停止 L-BFGS。"""
    pass

# ============================================================
# 1. 点云读写和预处理
# ============================================================

def load_point_cloud(path: str) -> np.ndarray:
    """读取 .xyz/.txt/.ply 点云，只取前三列坐标。"""
    lower = path.lower()

    if lower.endswith(".xyz") or lower.endswith(".txt"):
        data = np.loadtxt(path)
        if data.ndim == 1:
            data = data.reshape(1, -1)
        if data.shape[1] < 3:
            raise ValueError("输入文件至少需要 x y z 三列")
        return np.asarray(data[:, :3], dtype=np.float64)

    if lower.endswith(".ply"):
        try:
            import trimesh
        except ImportError as exc:
            raise ImportError("读取 PLY 需要 trimesh：pip install trimesh") from exc

        obj = trimesh.load(path, process=False)
        if not hasattr(obj, "vertices"):
            raise ValueError("PLY 中没有 vertices")
        return np.asarray(obj.vertices, dtype=np.float64)

    raise ValueError(f"不支持的输入格式：{path}")

def remove_duplicate_points(points: np.ndarray, decimals: int = 12) -> Tuple[np.ndarray, np.ndarray]:
    """
    删除重复点。

    返回：
        unique_points
        unique_indices: unique_points 对应原始 points 的索引
    """
    rounded = np.round(points, decimals=decimals)
    _, idx = np.unique(rounded, axis=0, return_index=True)
    idx = np.sort(idx)
    return points[idx], idx

def normalize_points(points: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    将点云归一化到最长包围盒边长为 1。

    论文实验中将模型缩放到 [-0.5, 0.5]^3 附近。
    """
    pmin = points.min(axis=0)
    pmax = points.max(axis=0)
    center = 0.5 * (pmin + pmax)
    scale = float(np.max(pmax - pmin))

    if scale < EPS:
        raise ValueError("点云退化，包围盒尺度接近 0")

    return (points - center) / scale, center, scale

def save_xyz_normals(path: str, points: np.ndarray, normals: np.ndarray) -> None:
    """保存 x y z nx ny nz。"""
    normals = normals / (np.linalg.norm(normals, axis=1, keepdims=True) + EPS)
    out = np.hstack([points, normals])
    np.savetxt(path, out, fmt="%.10f %.10f %.10f %.10f %.10f %.10f")

# ============================================================
# 2. 法线参数化
# ============================================================

def normals_to_angles(normals: np.ndarray) -> np.ndarray:
    """
    单位法线转球坐标参数。

        n = (sin(u)cos(v), sin(u)sin(v), cos(u))

    优化变量为 [u_0...u_N-1, v_0...v_N-1]。
    """
    normals = normals / (np.linalg.norm(normals, axis=1, keepdims=True) + EPS)
    u = np.arccos(np.clip(normals[:, 2], -1.0, 1.0))
    v = np.arctan2(normals[:, 1], normals[:, 0])
    return np.concatenate([u, v])

def angles_to_normals(x: np.ndarray) -> np.ndarray:
    """球坐标参数转单位法线。"""
    n = x.size // 2
    u = x[:n]
    v = x[n:]

    su = np.sin(u)
    normals = np.empty((n, 3), dtype=np.float64)
    normals[:, 0] = su * np.cos(v)
    normals[:, 1] = su * np.sin(v)
    normals[:, 2] = np.cos(u)

    return normals

def normal_angle_jacobian(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """计算 dn/du 和 dn/dv。"""
    n = x.size // 2
    u = x[:n]
    v = x[n:]

    dn_du = np.empty((n, 3), dtype=np.float64)
    dn_du[:, 0] = np.cos(u) * np.cos(v)
    dn_du[:, 1] = np.cos(u) * np.sin(v)
    dn_du[:, 2] = -np.sin(u)

    dn_dv = np.empty((n, 3), dtype=np.float64)
    dn_dv[:, 0] = -np.sin(u) * np.sin(v)
    dn_dv[:, 1] = np.sin(u) * np.cos(v)
    dn_dv[:, 2] = 0.0

    return dn_du, dn_dv

def random_normals(n: int, seed: int) -> np.ndarray:
    """随机单位法线。"""
    rng = np.random.default_rng(seed)
    normals = rng.normal(size=(n, 3))
    normals /= np.linalg.norm(normals, axis=1, keepdims=True) + EPS
    return normals

def estimate_initial_normals_open3d(points: np.ndarray, k: int = 20) -> np.ndarray:
    """
    用 Open3D 估计初始法线，并做一次局部一致化。

    对薄壁结构，k 不宜过大，否则可能跨层传播。
    推荐 k=10~20。
    """
    try:
        import open3d as o3d
    except ImportError as exc:
        raise ImportError("Open3D 初始化法线需要：pip install open3d") from exc

    k = max(3, min(k, len(points) - 1))

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points.astype(np.float64))
    pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamKNN(knn=k))

    try:
        pcd.orient_normals_consistent_tangent_plane(k=k)
    except Exception as exc:
        print(f"Open3D 初始局部一致化失败，继续使用未定向 PCA 法线：{exc}")

    normals = np.asarray(pcd.normals, dtype=np.float64)
    normals /= np.linalg.norm(normals, axis=1, keepdims=True) + EPS
    return normals

def build_initial_normals(points: np.ndarray,
                          method: str,
                          seed: int,
                          open3d_k: int) -> np.ndarray:
    """
    构造优化初始法线。

    method:
        random: 完全随机
        open3d: Open3D PCA + 局部一致化
        open3d-random-sign: Open3D 无向法线 + 随机翻转符号
    """
    if method == "random":
        return random_normals(len(points), seed)

    if method == "open3d":
        return estimate_initial_normals_open3d(points, k=open3d_k)

    if method == "open3d-random-sign":
        normals = estimate_initial_normals_open3d(points, k=open3d_k)
        rng = np.random.default_rng(seed)
        signs = rng.choice([-1.0, 1.0], size=len(points))
        normals = normals * signs[:, None]
        return normals

    raise ValueError(f"未知 init-method：{method}")

# ============================================================
# 3. Voronoi 查询点和面积权重
# ============================================================

def expanded_bbox(points: np.ndarray, factor: float = 1.3) -> Tuple[np.ndarray, np.ndarray]:
    """构造 factor 倍包围盒。"""
    pmin = points.min(axis=0)
    pmax = points.max(axis=0)
    center = 0.5 * (pmin + pmax)
    half = 0.5 * (pmax - pmin) * factor
    return center - half, center + half

def ray_box_intersection(origin: np.ndarray,
                         direction: np.ndarray,
                         bmin: np.ndarray,
                         bmax: np.ndarray) -> Optional[np.ndarray]:
    """射线与 AABB 包围盒求交。"""
    norm = np.linalg.norm(direction)
    if norm < EPS:
        return None

    direction = direction / norm
    tmin = -np.inf
    tmax = np.inf

    for axis in range(3):
        if abs(direction[axis]) < EPS:
            if origin[axis] < bmin[axis] or origin[axis] > bmax[axis]:
                return None
        else:
            t1 = (bmin[axis] - origin[axis]) / direction[axis]
            t2 = (bmax[axis] - origin[axis]) / direction[axis]
            near = min(t1, t2)
            far = max(t1, t2)
            tmin = max(tmin, near)
            tmax = min(tmax, far)

    if tmax < max(tmin, 0.0):
        return None

    t = tmin if tmin > 0.0 else tmax
    if t <= 0.0 or not np.isfinite(t):
        return None

    return origin + t * direction

def unique_rows(points: np.ndarray, decimals: int = 12) -> Tuple[np.ndarray, np.ndarray]:
    """三维点去重，返回 unique 和 inverse 映射。"""
    if len(points) == 0:
        return points.reshape(0, 3), np.empty(0, dtype=np.int64)

    rounded = np.round(points, decimals=decimals)
    unique, inverse = np.unique(rounded, axis=0, return_inverse=True)
    return unique.astype(np.float64), inverse

def estimate_area_weights_knn(points: np.ndarray, k: int = 8) -> np.ndarray:
    """
    用 KNN 局部尺度估计面积权重。

    论文使用 Voronoi cut polygon 的 parameter-free 面积估计。
    SciPy 版无法稳定构造完整 3D Voronoi cell，因此这里使用：

        a_i ~= pi * r_k^2 / k

    并归一化 sum(a_i)=1，提升数值稳定性。
    """
    n = len(points)
    k = max(1, min(k, n - 1))

    tree = cKDTree(points)
    dists, _ = tree.query(points, k=k + 1)
    rk = dists[:, -1]

    area = math.pi * rk ** 2 / k

    lo = np.quantile(area, 0.05)
    hi = np.quantile(area, 0.95)
    area = np.clip(area, lo, hi)

    s = area.sum()
    if s > EPS:
        area /= s
    else:
        area[:] = 1.0 / n

    print("面积权重统计：")
    print(f"  a min/median/max = {area.min():.6e}, {np.median(area):.6e}, {area.max():.6e}")
    print(f"  sum(a) = {area.sum():.6e}")

    return area

def filter_queries(points: np.ndarray,
                   queries: np.ndarray,
                   bbox_factor: float,
                   min_dist_factor: float) -> Tuple[np.ndarray, np.ndarray]:
    """
    过滤不稳定 Voronoi 查询点。

    winding number 有 1/r^3，如果 query 离输入点过近会导致数值爆炸。
    """
    tree = cKDTree(points)
    bmin, bmax = expanded_bbox(points, bbox_factor)
    box_diag = np.linalg.norm(bmax - bmin)

    nn_dists, _ = tree.query(points, k=2)
    mean_nn = float(np.mean(nn_dists[:, 1]))
    min_allowed_dist = min_dist_factor * mean_nn

    qdist, _ = tree.query(queries, k=1)

    finite_mask = np.all(np.isfinite(queries), axis=1)
    margin = 0.05 * box_diag
    bbox_mask = np.all(queries >= bmin - margin, axis=1) & np.all(queries <= bmax + margin, axis=1)
    dist_mask = qdist > min_allowed_dist

    keep = finite_mask & bbox_mask & dist_mask

    old_to_new = -np.ones(len(queries), dtype=np.int64)
    old_to_new[np.where(keep)[0]] = np.arange(np.count_nonzero(keep))

    filtered = queries[keep]

    print("Voronoi query 过滤统计：")
    print(f"  原始 query 数量: {len(queries)}")
    print(f"  保留 query 数量: {len(filtered)}")
    print(f"  query-point 距离 min/median/max = {qdist.min():.3e}, {np.median(qdist):.3e}, {qdist.max():.3e}")
    print(f"  mean_nn = {mean_nn:.3e}")
    print(f"  最小允许距离 = {min_allowed_dist:.3e}")

    if len(filtered) == 0:
        raise RuntimeError("Voronoi query 全部被过滤，请调小 --query-min-dist-factor")

    return filtered, old_to_new

def build_voronoi_data(points: np.ndarray,
                       bbox_factor: float = 1.3,
                       query_min_dist_factor: float = 0.35,
                       area_knn: int = 8) -> VoronoiData:
    """
    构建 3D Voronoi 数据。

    注意：
        SciPy 的 3D Voronoi 不如 CGAL 完整。
        这里是工程近似版。
    """
    try:
        vor = Voronoi(points)
    except QhullError as exc:
        raise RuntimeError("Voronoi 构建失败。点云可能共面、重复点过多或过于退化。") from exc

    bmin, bmax = expanded_bbox(points, bbox_factor)
    cloud_center = points.mean(axis=0)

    raw_queries = []
    source_vertex_to_raw = {}

    # 有限 Voronoi 顶点
    for vertex_id, vertex in enumerate(vor.vertices):
        if np.all(np.isfinite(vertex)):
            source_vertex_to_raw[vertex_id] = len(raw_queries)
            raw_queries.append(vertex)

    # 无界 ridge 与扩展包围盒近似求交
    for ridge_points, ridge_vertices in zip(vor.ridge_points, vor.ridge_vertices):
        if -1 not in ridge_vertices:
            continue

        finite = [rv for rv in ridge_vertices if rv >= 0]
        if len(finite) == 0:
            continue

        origin = vor.vertices[finite].mean(axis=0)
        direction = origin - cloud_center

        if np.linalg.norm(direction) < EPS:
            p0 = points[ridge_points[0]]
            p1 = points[ridge_points[1]]
            direction = p1 - p0

        hit = ray_box_intersection(origin, direction, bmin, bmax)
        if hit is not None and np.all(np.isfinite(hit)):
            raw_queries.append(hit)

    if len(raw_queries) == 0:
        raise RuntimeError("没有提取到 Voronoi 查询点")

    queries_unique, inverse = unique_rows(np.asarray(raw_queries, dtype=np.float64))

    queries, old_to_new = filter_queries(
        points=points,
        queries=queries_unique,
        bbox_factor=bbox_factor,
        min_dist_factor=query_min_dist_factor,
    )

    vertex_to_query = {}
    for vertex_id, raw_idx in source_vertex_to_raw.items():
        old_qid = inverse[raw_idx]
        new_qid = old_to_new[old_qid]
        if new_qid >= 0:
            vertex_to_query[vertex_id] = new_qid

    cell_query_indices: List[np.ndarray] = []
    empty_cells = 0

    for i in range(len(points)):
        region_id = vor.point_region[i]
        region = vor.regions[region_id]

        qids = []
        for rv in region:
            if rv >= 0 and rv in vertex_to_query:
                qids.append(vertex_to_query[rv])

        qids = np.unique(np.asarray(qids, dtype=np.int64))
        if len(qids) == 0:
            empty_cells += 1

        cell_query_indices.append(qids)

    sizes = np.array([len(c) for c in cell_query_indices], dtype=np.int64)
    print("Voronoi cell 统计：")
    print(f"  空 cell 数量: {empty_cells} / {len(points)}")
    print(f"  cell 顶点数 min/median/max = {sizes.min()}, {np.median(sizes):.1f}, {sizes.max()}")

    area_weights = estimate_area_weights_knn(points, k=area_knn)

    return VoronoiData(
        queries=queries,
        cell_query_indices=cell_query_indices,
        area_weights=area_weights,
    )

# ============================================================
# 4. Winding number 和目标函数
# ============================================================

def compute_default_min_radius(points: np.ndarray, factor: float = 0.1) -> float:
    """根据平均最近邻距离计算 winding number 的最小半径截断。"""
    tree = cKDTree(points)
    dists, _ = tree.query(points, k=2)
    return max(float(np.mean(dists[:, 1])) * factor, EPS)

def winding_numbers(points: np.ndarray,
                    normals: np.ndarray,
                    area_weights: np.ndarray,
                    queries: np.ndarray,
                    chunk_size: int = 2048,
                    min_radius: Optional[float] = None) -> np.ndarray:
    """
    计算所有 query 的 winding number。

        w(q) = sum_i a_i * ((p_i - q) dot n_i) / (4 pi ||p_i - q||^3)

    加入 min_radius 防止 1/r^3 数值爆炸。
    """
    if min_radius is None:
        min_radius = compute_default_min_radius(points)

    w = np.zeros(len(queries), dtype=np.float64)
    weighted_normals = area_weights[:, None] * normals

    for start in range(0, len(queries), chunk_size):
        q = queries[start:start + chunk_size]

        diff = points[None, :, :] - q[:, None, :]
        r = np.linalg.norm(diff, axis=2)
        r = np.maximum(r, min_radius)

        numerator = np.einsum("cni,ni->cn", diff, weighted_normals)
        contrib = numerator / (4.0 * math.pi * r ** 3)

        w[start:start + chunk_size] = contrib.sum(axis=1)

    return w

class WindingObjective:
    """
    论文目标函数：

        f(n) = (f_01 + lambda_B f_B + lambda_A f_A) / N

    f_01:
        双井势，让 winding number 靠近 0 或 1。

    f_B:
        cell 内 winding number 方差平衡项。

    f_A:
        法线和 Voronoi pole 方向对齐项。
    """

    def __init__(self,
                 points: np.ndarray,
                 vor_data: VoronoiData,
                 lambda_b: float = 50.0,
                 lambda_a: float = 10.0,
                 d: float = 4.0,
                 chunk_size: int = 1024,
                 min_radius_factor: float = 0.1):
        self.points = points
        self.queries = vor_data.queries
        self.cells = vor_data.cell_query_indices
        self.area_weights = vor_data.area_weights
        self.lambda_b = lambda_b
        self.lambda_a = lambda_a
        self.d = d
        self.chunk_size = chunk_size
        self.min_radius = compute_default_min_radius(points, factor=min_radius_factor)
        self._printed_stats = False

        print(f"winding min_radius = {self.min_radius:.6e}")

    def value_and_grad(self, x: np.ndarray) -> Tuple[float, np.ndarray]:
        points = self.points
        queries = self.queries
        cells = self.cells
        area_weights = self.area_weights

        n_points = len(points)
        n_queries = len(queries)

        normals = angles_to_normals(x)

        w = winding_numbers(
            points=points,
            normals=normals,
            area_weights=area_weights,
            queries=queries,
            chunk_size=self.chunk_size,
            min_radius=self.min_radius,
        )

        if not self._printed_stats:
            self._printed_stats = True
            print("初始/当前 winding number 统计：")
            print(f"  w min/median/max = {w.min():.6e}, {np.median(w):.6e}, {w.max():.6e}")
            print(f"  |w| 99% quantile = {np.quantile(np.abs(w), 0.99):.6e}")

        # f_01
        y = w - 0.5
        f01_terms = 4.0 * y ** 4 - 2.0 * y ** 2 - w / self.d
        f01 = np.sum(f01_terms)
        coeff_w = 16.0 * y ** 3 - 4.0 * y - 1.0 / self.d

        # f_B
        f_b = 0.0
        for qidx in cells:
            m_i = len(qidx)
            if m_i == 0:
                continue

            wi = w[qidx]
            mean_w = np.mean(wi)
            centered = wi - mean_w

            f_b -= np.mean(centered ** 2)
            np.add.at(coeff_w, qidx, self.lambda_b * (-2.0 / m_i) * centered)

        # f_A
        f_a = 0.0
        grad_n_direct = np.zeros_like(normals)

        for i, qidx in enumerate(cells):
            m_i = len(qidx)
            if m_i == 0:
                continue

            vec = queries[qidx] - points[i]
            dist = np.linalg.norm(vec, axis=1) + EPS
            dirs = vec / dist[:, None]

            dot_vals = dirs @ normals[i]

            # 论文公式中有 1/M_i
            f_a += np.sum(w[qidx] * dot_vals) / m_i
            grad_n_direct[i] += self.lambda_a * np.sum(w[qidx, None] * dirs, axis=0) / m_i
            np.add.at(coeff_w, qidx, self.lambda_a * dot_vals / m_i)

        f = (f01 + self.lambda_b * f_b + self.lambda_a * f_a) / n_points

        if not np.isfinite(f):
            raise FloatingPointError("目标函数出现 NaN/Inf")

        # 通过 w 反传到 n
        grad_n = grad_n_direct.copy()

        for start in range(0, n_queries, self.chunk_size):
            q = queries[start:start + self.chunk_size]
            c = coeff_w[start:start + self.chunk_size]

            diff = points[None, :, :] - q[:, None, :]
            r = np.linalg.norm(diff, axis=2)
            r = np.maximum(r, self.min_radius)

            kernel = diff / (4.0 * math.pi * r[:, :, None] ** 3)
            kernel *= area_weights[None, :, None]

            grad_n += np.einsum("c,cni->ni", c, kernel)

        grad_n /= n_points

        dn_du, dn_dv = normal_angle_jacobian(x)
        grad_u = np.einsum("ni,ni->n", grad_n, dn_du)
        grad_v = np.einsum("ni,ni->n", grad_n, dn_dv)
        grad_x = np.concatenate([grad_u, grad_v])

        if not np.all(np.isfinite(grad_x)):
            raise FloatingPointError("梯度出现 NaN/Inf")

        return float(f), grad_x

    def scipy_fun(self, x: np.ndarray) -> Tuple[float, np.ndarray]:
        return self.value_and_grad(x)

def optimize_normals_once(points: np.ndarray,
                          vor_data: VoronoiData,
                          init_normals: np.ndarray,
                          max_iter: int,
                          lambda_a: float,
                          lambda_b: float,
                          d: float,
                          force_full_iter: bool,
                          early_stop_delta: float,
                          early_stop_min_iter: int) -> Tuple[np.ndarray, float]:
    """执行一次 L-BFGS 优化，返回法线和最终目标函数值。"""
    x0 = normals_to_angles(init_normals)

    objective = WindingObjective(
        points=points,
        vor_data=vor_data,
        lambda_a=lambda_a,
        lambda_b=lambda_b,
        d=d,
    )

    history_f: List[float] = []
    history_x: List[np.ndarray] = []

    def callback(xk: np.ndarray):
        f, _ = objective.value_and_grad(xk)
        history_f.append(float(f))
        history_x.append(xk.copy())

        if len(history_f) >= 2:
            delta = abs(history_f[-1] - history_f[-2])
            print(f"iter={len(history_f):03d}, f={f:.6e}, delta={delta:.6e}")
        else:
            print(f"iter={len(history_f):03d}, f={f:.6e}")

        if not force_full_iter and len(history_f) >= early_stop_min_iter:
            delta = abs(history_f[-1] - history_f[-2])
            if delta < early_stop_delta:
                raise EarlyStop()

    try:
        result = minimize(
            fun=objective.scipy_fun,
            x0=x0,
            method="L-BFGS-B",
            jac=True,
            callback=callback,
            options={
                "maxiter": max_iter,
                "ftol": 1e-12,
                "gtol": 1e-8,
                "maxls": 50,
                "disp": True,
            },
        )
        x_opt = result.x
        final_f, _ = objective.value_and_grad(x_opt)
        print("优化结束状态：", result.message)

    except EarlyStop:
        x_opt = history_x[-1]
        final_f = history_f[-1]
        print(f"达到 early stop：delta < {early_stop_delta}")

    normals = angles_to_normals(x_opt)
    normals /= np.linalg.norm(normals, axis=1, keepdims=True) + EPS

    return normals, float(final_f)

def optimize_normals_multi_seed(points: np.ndarray,
                                vor_data: VoronoiData,
                                seeds: List[int],
                                init_method: str,
                                open3d_k: int,
                                max_iter: int,
                                lambda_a: float,
                                lambda_b: float,
                                d: float,
                                force_full_iter: bool,
                                early_stop_delta: float,
                                early_stop_min_iter: int) -> Tuple[np.ndarray, float]:
    """多 seed 优化，选择最终目标函数最低的结果。"""
    best_normals = None
    best_f = np.inf

    for seed in seeds:
        print("=" * 70)
        print(f"开始 seed={seed}, init_method={init_method}")

        init_normals = build_initial_normals(
            points=points,
            method=init_method,
            seed=seed,
            open3d_k=open3d_k,
        )

        normals, final_f = optimize_normals_once(
            points=points,
            vor_data=vor_data,
            init_normals=init_normals,
            max_iter=max_iter,
            lambda_a=lambda_a,
            lambda_b=lambda_b,
            d=d,
            force_full_iter=force_full_iter,
            early_stop_delta=early_stop_delta,
            early_stop_min_iter=early_stop_min_iter,
        )

        print(f"seed={seed} final_f={final_f:.6e}")

        if final_f < best_f:
            best_f = final_f
            best_normals = normals

    assert best_normals is not None
    print("=" * 70)
    print(f"选择最佳结果：final_f={best_f:.6e}")

    return best_normals, best_f

# ============================================================
# 5. 法线传播和后处理
# ============================================================

def propagate_normals_to_full_points(sample_points: np.ndarray,
                                     sample_normals: np.ndarray,
                                     full_points: np.ndarray,
                                     full_normal_k: int = 16,
                                     ref_k: int = 3) -> np.ndarray:
    """
    将子集优化后的法线传播到全量点。

    流程：
        1. 全量点用 Open3D 估计无向法线；
        2. 每个全量点找最近的若干 sample 点；
        3. 用 sample 法线平均方向决定全量点法线是否翻转。
    """
    try:
        import open3d as o3d
    except ImportError as exc:
        raise ImportError("传播法线需要 open3d：pip install open3d") from exc

    full_normal_k = max(3, min(full_normal_k, len(full_points) - 1))
    ref_k = max(1, min(ref_k, len(sample_points)))

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(full_points.astype(np.float64))
    pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamKNN(knn=full_normal_k))

    full_normals = np.asarray(pcd.normals, dtype=np.float64)
    full_normals /= np.linalg.norm(full_normals, axis=1, keepdims=True) + EPS

    tree = cKDTree(sample_points)
    _, idx = tree.query(full_points, k=ref_k)

    if idx.ndim == 1:
        ref = sample_normals[idx]
    else:
        ref = sample_normals[idx].mean(axis=1)

    ref /= np.linalg.norm(ref, axis=1, keepdims=True) + EPS

    flip = np.sum(full_normals * ref, axis=1) < 0
    full_normals[flip] *= -1.0

    print("法线传播统计：")
    print(f"  full points = {len(full_points)}")
    print(f"  sample points = {len(sample_points)}")
    print(f"  flipped full normals = {np.count_nonzero(flip)}")

    return full_normals

def open3d_orient_fallback(points: np.ndarray,
                           normals: np.ndarray,
                           k: int = 10) -> np.ndarray:
    """
    Open3D 局部一致化兜底。

    对薄壁点云 k 不宜过大，推荐 8~15。
    """
    try:
        import open3d as o3d
    except ImportError as exc:
        raise ImportError("Open3D 兜底需要 open3d：pip install open3d") from exc

    k = max(3, min(k, len(points) - 1))

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points.astype(np.float64))
    normals = normals / (np.linalg.norm(normals, axis=1, keepdims=True) + EPS)
    pcd.normals = o3d.utility.Vector3dVector(normals.astype(np.float64))

    print(f"执行 Open3D 局部一致化兜底，k={k}")
    pcd.orient_normals_consistent_tangent_plane(k=k)

    out = np.asarray(pcd.normals, dtype=np.float64)
    out /= np.linalg.norm(out, axis=1, keepdims=True) + EPS
    return out

def majority_flip_postprocess(points: np.ndarray,
                              normals: np.ndarray,
                              k: int = 8,
                              rounds: int = 2) -> np.ndarray:
    """
    简单多数投票翻转后处理。

    适合修正零星反向法线。
    对整片薄壁整体翻转的情况帮助有限。
    """
    if rounds <= 0:
        return normals

    k = max(1, min(k, len(points) - 1))
    tree = cKDTree(points)
    _, idx = tree.query(points, k=k + 1)

    normals = normals.copy()
    normals /= np.linalg.norm(normals, axis=1, keepdims=True) + EPS

    for _ in range(rounds):
        flips = 0
        for i in range(len(points)):
            neigh = idx[i, 1:]
            ref = normals[neigh].mean(axis=0)
            norm = np.linalg.norm(ref)
            if norm < EPS:
                continue
            ref /= norm
            if np.dot(normals[i], ref) < 0:
                normals[i] *= -1.0
                flips += 1
        print(f"多数投票后处理翻转数量：{flips}")

    return normals

# ============================================================
# 6. 表面重建
# ============================================================

def poisson_surface_reconstruction(points: np.ndarray,
                                   normals: np.ndarray,
                                   mesh_output: str,
                                   depth: int = 6,
                                   density_quantile: float = 0.0,
                                   scale: float = 1.05,
                                   linear_fit: bool = False) -> None:
    """
    Open3D Screened Poisson 重建。

    稀疏点云建议：
        depth=6 或 7
        density_quantile=0.0~0.03

    density 裁剪过大可能导致薄壁边缘破洞。
    """
    try:
        import open3d as o3d
    except ImportError as exc:
        raise ImportError("Poisson 重建需要 open3d：pip install open3d") from exc

    normals = normals / (np.linalg.norm(normals, axis=1, keepdims=True) + EPS)

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points.astype(np.float64))
    pcd.normals = o3d.utility.Vector3dVector(normals.astype(np.float64))

    print("开始 Poisson 表面重建...")
    print(f"  depth={depth}")
    print(f"  density_quantile={density_quantile}")
    print(f"  scale={scale}")

    mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
        pcd,
        depth=depth,
        scale=scale,
        linear_fit=linear_fit,
    )

    densities = np.asarray(densities)

    if 0.0 < density_quantile < 1.0 and len(densities) > 0:
        threshold = np.quantile(densities, density_quantile)
        mesh.remove_vertices_by_mask(densities < threshold)
        print(f"已删除低 density 顶点比例：{density_quantile:.3f}")

    mesh.remove_degenerate_triangles()
    mesh.remove_duplicated_triangles()
    mesh.remove_duplicated_vertices()
    mesh.remove_non_manifold_edges()
    mesh.compute_triangle_normals()
    mesh.compute_vertex_normals()

    ok = o3d.io.write_triangle_mesh(mesh_output, mesh)
    if not ok:
        raise RuntimeError(f"写入 mesh 失败：{mesh_output}")

    print(f"Poisson mesh 已保存：{mesh_output}")
    print(f"  vertices={len(mesh.vertices)}, triangles={len(mesh.triangles)}")

def ball_pivoting_reconstruction(points: np.ndarray,
                                 normals: np.ndarray,
                                 mesh_output: str,
                                 radius_multipliers: List[float]) -> None:
    """
    Ball Pivoting 重建。

    对开放表面、薄壁点云，有时比 Poisson 更少强行补洞/粘连。
    """
    try:
        import open3d as o3d
    except ImportError as exc:
        raise ImportError("BPA 重建需要 open3d：pip install open3d") from exc

    normals = normals / (np.linalg.norm(normals, axis=1, keepdims=True) + EPS)

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points.astype(np.float64))
    pcd.normals = o3d.utility.Vector3dVector(normals.astype(np.float64))

    dists = np.asarray(pcd.compute_nearest_neighbor_distance())
    avg_dist = float(np.mean(dists))

    radii = [m * avg_dist for m in radius_multipliers]
    print("开始 Ball Pivoting 重建...")
    print(f"  avg_nn_dist={avg_dist:.6e}")
    print(f"  radii={radii}")

    mesh = o3d.geometry.TriangleMesh.create_from_point_cloud_ball_pivoting(
        pcd,
        o3d.utility.DoubleVector(radii),
    )

    mesh.remove_degenerate_triangles()
    mesh.remove_duplicated_triangles()
    mesh.remove_duplicated_vertices()
    mesh.remove_non_manifold_edges()
    mesh.compute_triangle_normals()
    mesh.compute_vertex_normals()

    ok = o3d.io.write_triangle_mesh(mesh_output, mesh)
    if not ok:
        raise RuntimeError(f"写入 mesh 失败：{mesh_output}")

    print(f"BPA mesh 已保存：{mesh_output}")
    print(f"  vertices={len(mesh.vertices)}, triangles={len(mesh.triangles)}")

# ============================================================
# 7. 主程序
# ============================================================

def parse_seed_list(text: str) -> List[int]:
    """解析 0,1,2 形式的 seed 列表。"""
    return [int(x.strip()) for x in text.split(",") if x.strip() != ""]

def parse_float_list(text: str) -> List[float]:
    """解析 1.5,2.5,4.0 形式的浮点列表。"""
    return [float(x.strip()) for x in text.split(",") if x.strip() != ""]

def main():
    parser = argparse.ArgumentParser(
        description="增强版 winding number 法线定向 + Poisson/BPA 表面重建"
    )

    parser.add_argument("input", help="输入点云 .xyz/.txt/.ply")
    parser.add_argument("output", help="输出带法线点云 x y z nx ny nz")

    parser.add_argument("--mesh-output", default=None,
                        help="输出 mesh 路径，例如 recon.ply；不指定则不重建")

    parser.add_argument("--recon-method", choices=["poisson", "bpa"], default="poisson",
                        help="表面重建方法：poisson 或 bpa")

    parser.add_argument("--max-points", type=int, default=3000,
                        help="用于 winding 优化的点数；<=0 表示全量优化")

    parser.add_argument("--propagate-to-full", action="store_true",
                        help="用子集优化法线后传播到全量点，并用全量点重建")

    parser.add_argument("--init-method",
                        choices=["random", "open3d", "open3d-random-sign"],
                        default="open3d",
                        help="优化初始法线。稀疏/薄壁推荐 open3d 或 open3d-random-sign")

    parser.add_argument("--init-open3d-k", type=int, default=14,
                        help="Open3D 初始化法线 k。薄壁推荐 10~20")

    parser.add_argument("--multi-seeds", default="0",
                        help="多 seed，例如 0,1,2。程序选择最终目标函数最低者")

    parser.add_argument("--max-iter", type=int, default=80,
                        help="L-BFGS 最大迭代次数")

    parser.add_argument("--force-full-iter", action="store_true",
                        help="尽量跑满 max_iter，不使用 early stop")

    parser.add_argument("--early-stop-delta", type=float, default=1e-3,
                        help="early stop 阈值：相邻目标函数差值小于该值")

    parser.add_argument("--early-stop-min-iter", type=int, default=15,
                        help="至少迭代多少次后才允许 early stop")

    parser.add_argument("--lambda-a", type=float, default=10.0,
                        help="论文 lambda_A")

    parser.add_argument("--lambda-b", type=float, default=50.0,
                        help="论文 lambda_B")

    parser.add_argument("--d", type=float, default=4.0,
                        help="论文 shear correction 参数 D")

    parser.add_argument("--bbox-factor", type=float, default=1.3,
                        help="扩展包围盒倍率，论文使用 1.3")

    parser.add_argument("--query-min-dist-factor", type=float, default=0.35,
                        help="过滤过近 Voronoi query 的阈值。数值越大越保守")

    parser.add_argument("--area-knn", type=int, default=8,
                        help="KNN 面积权重 k。薄壁推荐 6~12")

    parser.add_argument("--fallback-open3d-orient", action="store_true",
                        help="优化后再做一次 Open3D 局部一致化兜底")

    parser.add_argument("--fallback-open3d-k", type=int, default=10,
                        help="Open3D 兜底一致化 k。薄壁推荐 8~15")

    parser.add_argument("--majority-rounds", type=int, default=0,
                        help="多数投票后处理轮数，默认关闭")

    parser.add_argument("--majority-k", type=int, default=8,
                        help="多数投票后处理邻居数")

    parser.add_argument("--propagate-full-normal-k", type=int, default=16,
                        help="传播到全量点时，全量点 PCA 法线估计 k")

    parser.add_argument("--propagate-ref-k", type=int, default=3,
                        help="传播到全量点时，参考优化子集法线的近邻数")

    parser.add_argument("--poisson-depth", type=int, default=7,
                        help="Poisson depth。800 点稀疏点云推荐 6~7")

    parser.add_argument("--poisson-density-quantile", type=float, default=0.0,
                        help="Poisson 低 density 顶点裁剪比例。稀疏薄壁推荐 0~0.03")

    parser.add_argument("--poisson-scale", type=float, default=1.05,
                        help="Poisson scale")

    parser.add_argument("--poisson-linear-fit", action="store_true",
                        help="Poisson linear_fit")

    parser.add_argument("--bpa-radii", default="1.5,2.5,4.0",
                        help="BPA 半径倍数，例如 1.5,2.5,4.0")

    args = parser.parse_args()

    # 读取点云
    points_raw = load_point_cloud(args.input)
    print(f"原始点数：{len(points_raw)}")

    # 去重
    points_raw, unique_idx = remove_duplicate_points(points_raw)
    print(f"去重后点数：{len(points_raw)}")

    # 归一化全量点
    points_full, center, scale = normalize_points(points_raw)
    print("点云已归一化到最长包围盒边长为 1")

    # 选择优化子集
    if args.max_points > 0 and len(points_full) > args.max_points:
        rng = np.random.default_rng(parse_seed_list(args.multi_seeds)[0])
        sample_idx = rng.choice(len(points_full), size=args.max_points, replace=False)
        sample_idx = np.sort(sample_idx)
        points_opt = points_full[sample_idx]
        print(f"用于 winding 优化的点数：{len(points_opt)} / {len(points_full)}")
    else:
        sample_idx = np.arange(len(points_full))
        points_opt = points_full
        print(f"使用全量点进行 winding 优化：{len(points_opt)}")

    # 构建 Voronoi 数据
    print("开始构建 3D Voronoi 图...")
    vor_data = build_voronoi_data(
        points=points_opt,
        bbox_factor=args.bbox_factor,
        query_min_dist_factor=args.query_min_dist_factor,
        area_knn=args.area_knn,
    )
    print(f"Voronoi 查询点数量：{len(vor_data.queries)}")

    # 多 seed 优化
    seeds = parse_seed_list(args.multi_seeds)
    normals_opt, best_f = optimize_normals_multi_seed(
        points=points_opt,
        vor_data=vor_data,
        seeds=seeds,
        init_method=args.init_method,
        open3d_k=args.init_open3d_k,
        max_iter=args.max_iter,
        lambda_a=args.lambda_a,
        lambda_b=args.lambda_b,
        d=args.d,
        force_full_iter=args.force_full_iter,
        early_stop_delta=args.early_stop_delta,
        early_stop_min_iter=args.early_stop_min_iter,
    )

    # 是否传播到全量点
    if args.propagate_to_full and len(points_opt) < len(points_full):
        print("开始将优化法线传播到全量点...")
        recon_points = points_full
        recon_normals = propagate_normals_to_full_points(
            sample_points=points_opt,
            sample_normals=normals_opt,
            full_points=points_full,
            full_normal_k=args.propagate_full_normal_k,
            ref_k=args.propagate_ref_k,
        )
    else:
        recon_points = points_opt
        recon_normals = normals_opt

    # 后处理：Open3D 一致化兜底
    if args.fallback_open3d_orient:
        recon_normals = open3d_orient_fallback(
            points=recon_points,
            normals=recon_normals,
            k=args.fallback_open3d_k,
        )

    # 后处理：多数投票修正零星翻转
    if args.majority_rounds > 0:
        recon_normals = majority_flip_postprocess(
            points=recon_points,
            normals=recon_normals,
            k=args.majority_k,
            rounds=args.majority_rounds,
        )

    # 保存带法线点云。这里保存的是归一化坐标。
    save_xyz_normals(args.output, recon_points, recon_normals)
    print(f"带法线点云已保存：{args.output}")

    # 表面重建
    if args.mesh_output is not None:
        if args.recon_method == "poisson":
            poisson_surface_reconstruction(
                points=recon_points,
                normals=recon_normals,
                mesh_output=args.mesh_output,
                depth=args.poisson_depth,
                density_quantile=args.poisson_density_quantile,
                scale=args.poisson_scale,
                linear_fit=args.poisson_linear_fit,
            )
        elif args.recon_method == "bpa":
            ball_pivoting_reconstruction(
                points=recon_points,
                normals=recon_normals,
                mesh_output=args.mesh_output,
                radius_multipliers=parse_float_list(args.bpa_radii),
            )
        else:
            raise ValueError(f"未知重建方法：{args.recon_method}")

if __name__ == "__main__":
    main()