import argparse
import glob
import os
import numpy as np
import open3d as o3d

def normalize_normals(normals):
    normals = np.asarray(normals, dtype=np.float64)
    normals /= np.linalg.norm(normals, axis=1, keepdims=True) + 1e-12
    return normals

def load_and_prepare_mesh(path):
    mesh = o3d.io.read_triangle_mesh(path)

    if mesh.is_empty():
        raise ValueError(f"failed to load mesh: {path}")

    mesh.remove_duplicated_vertices()
    mesh.remove_duplicated_triangles()
    mesh.remove_degenerate_triangles()
    mesh.remove_non_manifold_edges()

    if len(mesh.vertices) == 0 or len(mesh.triangles) == 0:
        raise ValueError(f"empty mesh after cleanup: {path}")

    if mesh.is_orientable():
        mesh.orient_triangles()

    mesh.compute_triangle_normals()
    mesh.compute_vertex_normals()

    return mesh

def sample_mesh_points(mesh, num_points):
    pcd = mesh.sample_points_poisson_disk(
        number_of_points=num_points,
        init_factor=5,
    )

    points = np.asarray(pcd.points)
    normals = np.asarray(pcd.normals)

    if len(normals) != len(points) or normals.size == 0:
        pcd.estimate_normals()
        normals = np.asarray(pcd.normals)

    normals = normalize_normals(normals)

    return points, normals

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mesh_dir", required=True)
    parser.add_argument("--out_dir", default="sampled_points")
    parser.add_argument("--num_points", type=int, default=30000)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    files = sorted(glob.glob(os.path.join(args.mesh_dir, "*.off")))

    if len(files) == 0:
        raise ValueError("no .off files found")

    for i, path in enumerate(files):
        name = os.path.splitext(os.path.basename(path))[0]
        out_path = os.path.join(args.out_dir, name + ".xyz")

        print(f"[{i + 1}/{len(files)}] {path}")

        try:
            mesh = load_and_prepare_mesh(path)

            print(
                f"    vertices={len(mesh.vertices)}, "
                f"triangles={len(mesh.triangles)}, "
                f"watertight={mesh.is_watertight()}, "
                f"orientable={mesh.is_orientable()}"
            )

            points, normals = sample_mesh_points(mesh, args.num_points)

            data = np.concatenate([points, normals], axis=1)
            np.savetxt(out_path, data, fmt="%.8f")

            print(f"    saved: {out_path}")

        except Exception as e:
            print(f"    failed: {e}")

if __name__ == "__main__":
    main()