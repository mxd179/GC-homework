import argparse
import glob
import os
import open3d as o3d

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mesh_dir", required=True)
    args = parser.parse_args()

    files = sorted(glob.glob(os.path.join(args.mesh_dir, "*.off")))

    if len(files) == 0:
        raise ValueError("no .off files found")

    for path in files:
        mesh = o3d.io.read_triangle_mesh(path)

        vertices = len(mesh.vertices)
        triangles = len(mesh.triangles)

        print(os.path.basename(path))
        print(f"  vertices: {vertices}")
        print(f"  triangles: {triangles}")

        if vertices == 0 or triangles == 0:
            print("  status: failed to load as mesh")
            continue

        print(f"  edge manifold: {mesh.is_edge_manifold()}")
        print(f"  vertex manifold: {mesh.is_vertex_manifold()}")
        print(f"  watertight: {mesh.is_watertight()}")
        print(f"  orientable: {mesh.is_orientable()}")
        print()

if __name__ == "__main__":
    main()