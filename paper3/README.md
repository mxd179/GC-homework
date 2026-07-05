# README.md

# Winding Number 点云法线定向与表面重建

本项目实现了一个点云法线一致定向与表面重建程序。输入点云后，程序会估计一致方向的法线，并可选择使用 Poisson 或 Ball Pivoting 方法生成网格。

主要基于论文：

> Globally Consistent Normal Orientation for Point Clouds by Regularizing the Winding-Number Field  
> ACM TOG, 2023

---

## 1. 环境安装

建议使用 Python 3.8 及以上版本。

安装依赖：

```bash
pip install numpy scipy trimesh open3d
```

---

## 2. 文件说明

程序支持输入：

```text
.xyz
.txt
.ply
```

输出带法线点云，格式为：

```text
x y z nx ny nz
```

注意：程序会将点云归一化到最长包围盒边长为 1，因此输出坐标是归一化后的坐标。

---

## 3. 基本运行

只估计法线：

```bash
python winding_normal_orientation.py input.xyz out_normals.xyz
```

输出：

```text
out_normals.xyz
```

---

## 4. 法线估计 + Poisson 重建

```bash
python winding_normal_orientation.py input.xyz out_normals.xyz \
  --mesh-output recon_poisson.ply 
```

输出：

```text
out_normals.xyz
recon_poisson.ply
```

---

## 5. 使用 BPA 重建

如果 Poisson 对薄壁结构出现粘连或补洞，可以尝试 BPA：

```bash
python winding_normal_orientation.py input.xyz out_normals.xyz \
  --mesh-output recon_bpa.ply \
  --recon-method bpa \
  --max-points 1200 \
  --propagate-to-full \
  --init-method open3d \
  --multi-seeds 0,1,2 \
  --max-iter 80 \
  --area-knn 8 \
  --bpa-radii 1.5,2.5,4.0
```

---

## 6. 常用参数说明

| 参数                           | 说明                            |
| ---------------------------- | ----------------------------- |
| `input`                      | 输入点云路径                        |
| `output`                     | 输出带法线点云路径                     |
| `--mesh-output`              | 输出网格路径，不指定则不重建                |
| `--recon-method`             | 重建方法，`poisson` 或 `bpa`        |
| `--max-points`               | 用于 winding 优化的点数，`<=0` 表示全量优化 |
| `--propagate-to-full`        | 将子集优化结果传播到全量点                 |
| `--init-method`              | 初始法线方法，推荐 `open3d`            |
| `--init-open3d-k`            | Open3D 初始法线邻居数                |
| `--multi-seeds`              | 多 seed 优化，例如 `0,1,2`          |
| `--max-iter`                 | 最大优化迭代次数                      |
| `--area-knn`                 | 面积权重估计的 KNN 数                 |
| `--query-min-dist-factor`    | 过滤过近 Voronoi 查询点的阈值           |
| `--poisson-depth`            | Poisson 重建深度                  |
| `--poisson-density-quantile` | Poisson 低密度顶点裁剪比例             |
| `--bpa-radii`                | BPA 半径倍数                      |

---

## 7. 查看帮助

```bash
python winding_normal_orientation.py --help
```

---

## 8. 注意事项

1. 输入 `.xyz` 或 `.txt` 文件至少需要前三列为 `x y z`。
2. 程序输出的是归一化坐标。
3. 点数太少时，薄壁、孔洞和细节结构可能重建不好。
4. Poisson 更适合闭合模型，BPA 更适合部分开放或薄壁结构。
5. 当前实现是论文方法的 Python 近似复现，薄壁结构效果仍有限。

---

## 9. 示例目录结构

```text
project/
├── winding_normal_orientation.py
├── input.xyz
├── out_normals.xyz
└── recon_poisson.ply
```

运行：

```bash
python winding_normal_orientation.py input.xyz out_normals.xyz --mesh-output recon_poisson.ply
```


