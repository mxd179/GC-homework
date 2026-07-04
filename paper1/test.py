import open3d as o3d
pcd = o3d.io.read_point_cloud("oriented_normals.ply")
# 核心参数：point_show_normal=True 显示每条法线小线段
o3d.visualization.draw_geometries([pcd], point_show_normal=True)