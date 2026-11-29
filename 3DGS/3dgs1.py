"""COLMAP -> 3D Gaussian initialization -> first Gaussian Splatting.

Run from 3DGS/: python 3dgs1.py
CPU / NumPy implementation for learning the forward rendering algorithm.
No training, densification, or GPU rasterizer is used.
References: Kerbl et al. (2023), Sec. 4, and the reference rasterizer.
https://github.com/graphdeco-inria/diff-gaussian-rasterization
"""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from PIL import Image


SH_C0 = 1.0 / np.sqrt(4.0 * np.pi)
SH_DEGREE = 3
INITIAL_OPACITY = 0.1
MIN_DISTANCE_SQUARED = 1e-7
MIN_DEPTH = 1e-6
LOW_PASS_VARIANCE = 0.3  # pixel^2, added to screen-space covariance
ALPHA_THRESHOLD = 1.0 / 255.0
SIGMA_RADIUS = 3.0


def read_cameras(path):
    """Read undistorted COLMAP SIMPLE_PINHOLE / PINHOLE cameras."""
    cameras = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            fields = line.split()
            camera_id = int(fields[0])
            model = fields[1]
            width, height = int(fields[2]), int(fields[3])
            if model == "SIMPLE_PINHOLE":
                focal, cx, cy = map(float, fields[4:])
                fx = fy = focal
            elif model == "PINHOLE":
                fx, fy, cx, cy = map(float, fields[4:])
            else:
                raise ValueError(f"Unsupported camera model: {model}")
            K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)
            cameras[camera_id] = (width, height, K)
    return cameras


def quaternion_to_rotation(q):
    """Hamilton quaternion (w, x, y, z) to a rotation matrix."""
    q = np.asarray(q, dtype=np.float64)
    norm = np.linalg.norm(q)
    if not np.isfinite(norm) or norm == 0:
        raise ValueError("Invalid quaternion")
    w, x, y, z = q / norm
    return np.array([
        [1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y)],
        [2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x)],
        [2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)],
    ])


def read_images(path, cameras, image_dir):
    """Read poses and image paths. Pixel arrays are loaded only when needed."""
    views = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            # Each pose record is followed by one observations line, possibly empty.
            fields = line.split(maxsplit=9)
            image_id = int(fields[0])
            q = np.array(tuple(map(float, fields[1:5])))
            t = np.array(tuple(map(float, fields[5:8])))
            camera_id = int(fields[8])
            name = fields[9]
            if f.readline() == "":
                raise ValueError(f"Missing observations line for {name}")
            R = quaternion_to_rotation(q)
            width, height, K = cameras[camera_id]
            image_path = image_dir / name
            if not image_path.is_file():
                raise FileNotFoundError(image_path)
            views.append(dict(image_id=image_id, camera_id=camera_id, name=name,
                              path=image_path, width=width, height=height, K=K,
                              R=R, t=t, center=-R.T @ t))
    if not views:
        raise ValueError("No registered images")
    return views


def read_points3d(path):
    ids, xyz, rgb = [], [], []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            fields = line.split()
            ids.append(int(fields[0]))
            xyz.append(tuple(map(float, fields[1:4])))
            rgb.append(tuple(map(int, fields[4:7])))
    if len(xyz) < 4:
        raise ValueError("At least 4 points are required for 3-neighbor initialization")
    xyz = np.asarray(xyz, dtype=np.float32)
    rgb = np.asarray(rgb, dtype=np.float32)
    if not np.all(np.isfinite(xyz)) or np.any((rgb < 0) | (rgb > 255)):
        raise ValueError("Invalid point coordinates or colors")
    return np.asarray(ids, dtype=np.int64), xyz, rgb / 255.0


@dataclass
class Gaussian3D:
    """One Gaussian. Store the same parameterization as the 3DGS model."""
    xyz: np.ndarray
    log_scale: np.ndarray
    rotation: np.ndarray     # quaternion (w, x, y, z)
    opacity_logit: float
    sh: np.ndarray           # (16, 3), coefficients x RGB

    @property
    def scale(self):
        return np.exp(self.log_scale)

    @property
    def opacity(self):
        return 1.0 / (1.0 + np.exp(-self.opacity_logit))

    @property
    def color(self):
        # Only degree 0 is active before training.
        return np.clip(SH_C0 * self.sh[0] + 0.5, 0.0, 1.0)

    def covariance(self):
        # Sigma = Q S S^T Q^T. Q is the Gaussian's rotation, not the camera R.
        Q = quaternion_to_rotation(self.rotation)
        S = np.diag(self.scale)
        L = Q @ S
        return L @ L.T


@dataclass
class Gaussian2D:
    """Projected Gaussian on the image plane."""
    mean: np.ndarray
    covariance: np.ndarray
    depth: float
    opacity: float
    color: np.ndarray


def initialize_gaussians(xyz, rgb):
    # Find 3 nearest neighbors excluding the point itself.
    tree = cKDTree(xyz)
    distances, indices = tree.query(xyz, k=4)
    gaussians = []
    for i in range(len(xyz)):
        neighbors = distances[i][indices[i] != i][:3]
        variance = max(np.mean(neighbors ** 2), MIN_DISTANCE_SQUARED)
        sigma = np.sqrt(variance)
        log_scale = np.full(3, np.log(sigma), dtype=np.float32)
        rotation = np.array([1, 0, 0, 0], dtype=np.float32)
        opacity_logit = np.log(INITIAL_OPACITY / (1.0 - INITIAL_OPACITY))
        sh = np.zeros(((SH_DEGREE + 1)**2, 3), dtype=np.float32)
        sh[0] = (rgb[i] - 0.5) / SH_C0
        gaussian = Gaussian3D(xyz[i].copy(), log_scale, rotation, opacity_logit, sh)
        gaussians.append(gaussian)
    return gaussians


def pack_gaussians(gaussians):
    """Convert objects to arrays for the previous NPZ / PLY format."""
    n = len(gaussians)
    model = dict(xyz=np.empty((n, 3), dtype=np.float32),
                 log_scales=np.empty((n, 3), dtype=np.float32),
                 rotation=np.empty((n, 4), dtype=np.float32),
                 opacity_logits=np.empty((n, 1), dtype=np.float32),
                 sh=np.empty((n, (SH_DEGREE + 1)**2, 3), dtype=np.float32))
    for i, gaussian in enumerate(gaussians):
        model["xyz"][i] = gaussian.xyz
        model["log_scales"][i] = gaussian.log_scale
        model["rotation"][i] = gaussian.rotation
        model["opacity_logits"][i, 0] = gaussian.opacity_logit
        model["sh"][i] = gaussian.sh
    return model


def save_npz(path, point_ids, model, views):
    camera_ids, image_ids, names, sizes, Ks, Rs, ts, centers = [], [], [], [], [], [], [], []
    for view in views:
        camera_ids.append(view["camera_id"])
        image_ids.append(view["image_id"])
        names.append(view["name"])
        sizes.append((view["width"], view["height"]))
        Ks.append(view["K"])
        Rs.append(view["R"])
        ts.append(view["t"])
        centers.append(view["center"])
    centers = np.asarray(centers)
    scene_center = centers.mean(axis=0)
    scene_radius = 1.1 * np.max(np.linalg.norm(centers - scene_center, axis=1))
    np.savez_compressed(path, **model, point_ids=point_ids,
                        max_sh_degree=SH_DEGREE, active_sh_degree=0,
                        camera_ids=camera_ids, image_ids=image_ids, image_names=names,
                        image_sizes=sizes, K=Ks, R=Rs, t=ts, camera_centers=centers,
                        scene_center=scene_center, scene_radius=scene_radius)


def save_gaussian_ply(path, model):
    """Binary PLY using original 3DGS Gaussian attribute names and order."""
    names = ["x", "y", "z", "nx", "ny", "nz"]
    for i in range(3):
        names.append(f"f_dc_{i}")
    for i in range(3 * ((SH_DEGREE + 1)**2 - 1)):
        names.append(f"f_rest_{i}")
    names.append("opacity")
    for i in range(3):
        names.append(f"scale_{i}")
    for i in range(4):
        names.append(f"rot_{i}")
    xyz = model["xyz"]
    sh = model["sh"]
    # PLY stores all higher coefficients of R, then G, then B.
    rest = sh[:, 1:, :].transpose(0, 2, 1).reshape(len(xyz), -1)
    values = np.column_stack((xyz, np.zeros_like(xyz), sh[:, 0, :], rest,
                              model["opacity_logits"], model["log_scales"], model["rotation"]))
    with path.open("wb") as f:
        f.write(f"ply\nformat binary_little_endian 1.0\nelement vertex {len(xyz)}\n".encode("ascii"))
        for name in names:
            f.write(f"property float {name}\n".encode("ascii"))
        f.write(b"end_header\n")
        f.write(values.astype("<f4").tobytes(order="C"))


def read_view_image(view):
    with Image.open(view["path"]) as img:
        if img.size != (view["width"], view["height"]):
            raise ValueError(f"Image dimensions disagree with COLMAP: {view['name']}")
        return np.asarray(img.convert("RGB"))


def select_preview_views(views, image_names=None):
    """Choose fixed registered camera poses in chronological filename order."""
    ordered = sorted(views, key=lambda view: view["name"])
    if image_names is not None:
        by_name = {}
        for view in ordered:
            by_name[view["name"]] = view
        selected = []
        for name in image_names:
            if name not in by_name:
                raise ValueError(f"Unknown registered image: {name}")
            selected.append(by_name[name])
        return selected
    indices = sorted({0, len(ordered) // 2, len(ordered) - 1})
    selected = []
    for index in indices:
        selected.append(ordered[index])
    return selected


def render_points(xyz, rgb, view):
    """Project each point into one pixel; retain the nearest point per pixel."""
    width, height = view["width"], view["height"]
    K, R, t = view["K"], view["R"], view["t"]
    image = np.zeros((height, width, 3), dtype=np.uint8)
    depth = np.full((height, width), np.inf)

    # World -> camera coordinates. Points behind the camera are not visible.
    camera_xyz = (R @ xyz.T).T + t
    front = camera_xyz[:, 2] > 0.0
    camera_xyz = camera_xyz[front]
    colors = np.rint(np.clip(rgb[front], 0, 1) * 255).astype(np.uint8)

    # Perspective projection in COLMAP's corner-based pixel convention.
    projected = (K @ camera_xyz.T).T
    uv = projected[:, :2] / projected[:, 2:3]
    inside = ((uv[:, 0] >= 0) & (uv[:, 0] < width) &
              (uv[:, 1] >= 0) & (uv[:, 1] < height))
    pixels = np.floor(uv[inside]).astype(np.int64)
    z = camera_xyz[inside, 2]
    colors = colors[inside]

    # Simple Z-buffer: no Gaussian size, opacity, or alpha blending.
    for i in range(len(pixels)):
        u, v = pixels[i]
        if z[i] < depth[v, u]:
            depth[v, u] = z[i]
            image[v, u] = colors[i]
    return image


def project_gaussian(gaussian, view):
    """Project a 3D Gaussian into a 2D Gaussian (local linearization)."""
    K, R, t = view["K"], view["R"], view["t"]

    # 1. Transform the Gaussian center into camera coordinates.
    X, Y, Z = R @ gaussian.xyz + t
    if Z <= MIN_DEPTH:
        return None

    # 2. Perspective projection of the center.
    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]
    mean = np.array([fx * X / Z + cx, fy * Y / Z + cy])

    # 3. Jacobian of the perspective projection at the center.
    J = np.array([[fx / Z, 0, -fx * X / (Z * Z)],
                  [0, fy / Z, -fy * Y / (Z * Z)]])

    # 4. Transform the covariance, then project it to the image plane.
    covariance_world = gaussian.covariance()
    covariance_camera = R @ covariance_world @ R.T
    covariance_2d = J @ covariance_camera @ J.T

    # Low-pass filter: prevent a projected Gaussian becoming too small.
    covariance_2d += LOW_PASS_VARIANCE * np.eye(2)
    return Gaussian2D(mean, covariance_2d, float(Z), gaussian.opacity, gaussian.color)


def splat_gaussian(gaussian, image, transmittance):
    """Draw one projected Gaussian using front-to-back alpha blending.

    image: accumulated RGB, initially zero (black background).
    transmittance: remaining light fraction T, initially one.
    """
    height, width = transmittance.shape
    u, v = gaussian.mean
    covariance = gaussian.covariance

    # 1. Limit evaluation to a square containing the 3-sigma ellipse.
    # Clip to image boundaries, including splats centered outside the image.
    eigenvalues = np.linalg.eigvalsh(covariance)
    radius = np.ceil(SIGMA_RADIUS * np.sqrt(eigenvalues[-1]))
    x0 = max(0, int(np.floor(u - radius)))
    x1 = min(width, int(np.ceil(u + radius)) + 1)
    y0 = max(0, int(np.floor(v - radius)))
    y1 = min(height, int(np.ceil(v + radius)) + 1)
    if x0 >= x1 or y0 >= y1:
        return

    # 2. Evaluate the 2D Gaussian at each pixel center.
    # COLMAP coordinates place the first pixel center at (0.5, 0.5).
    px, py = np.meshgrid(np.arange(x0, x1) + 0.5,
                         np.arange(y0, y1) + 0.5)
    dx = px - u
    dy = py - v
    inverse = np.linalg.inv(covariance)
    distance_squared = (inverse[0, 0] * dx**2
                        + 2.0 * inverse[0, 1] * dx * dy
                        + inverse[1, 1] * dy**2)
    G = np.exp(-0.5 * distance_squared)

    # 3. Pixel alpha = opacity * Gaussian weight (not a normalized PDF).
    alpha = np.minimum(0.99, gaussian.opacity * G)
    alpha[alpha < ALPHA_THRESHOLD] = 0.0

    # 4. Front-to-back alpha blending, independently at every pixel.
    # C <- C + T * alpha * color
    # T <- T * (1 - alpha)
    T = transmittance[y0:y1, x0:x1]
    C = image[y0:y1, x0:x1]
    weight = T * alpha
    C += weight[:, :, None] * gaussian.color
    T *= 1.0 - alpha


def render_gaussians(gaussians, view):
    """Project, depth-sort, and splat all Gaussians for one view."""
    projected = []
    for gaussian in gaussians:
        gaussian_2d = project_gaussian(gaussian, view)
        if gaussian_2d is not None:
            projected.append(gaussian_2d)

    # Sort by the depth of the projected center: nearest first.
    projected.sort(key=lambda gaussian: gaussian.depth)
    height, width = view["height"], view["width"]
    image = np.zeros((height, width, 3), dtype=np.float64)
    transmittance = np.ones((height, width), dtype=np.float64)
    for gaussian in projected:
        splat_gaussian(gaussian, image, transmittance)

    # Background is black, so the remaining T contributes zero RGB.
    return np.rint(np.clip(image, 0, 1) * 255).astype(np.uint8)


def save_preview_images(output, gaussians, xyz, rgb, views):
    """Save point-only, initial splatting, and target images at identical poses."""
    manifest = dict(background=[0, 0, 0], views=[])
    previews = []
    for i, view in enumerate(views, start=1):
        name = f"view_{i:02d}"
        points = render_points(xyz, rgb, view)
        rendered = render_gaussians(gaussians, view)
        reference = read_view_image(view)
        point_file = f"{name}_points.png"
        splat_file = f"{name}.png"
        reference_file = f"{name}_reference.png"
        Image.fromarray(points).save(output / point_file)
        Image.fromarray(rendered).save(output / splat_file)
        Image.fromarray(reference).save(output / reference_file)
        manifest["views"].append(dict(
            image_id=view["image_id"], image_name=view["name"],
            width=view["width"], height=view["height"],
            K=view["K"].tolist(), R=view["R"].tolist(), t=view["t"].tolist(),
            point_image=point_file, splat_image=splat_file, reference_image=reference_file))
        previews.append((points, rendered, reference))
        print(f"{splat_file}: {view['name']}", flush=True)
    with (output / "preview_views.json").open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    return previews


def visualize(path, previews, views, show):
    """Rows: SfM points, untrained splatting, reference. Columns: views."""
    import matplotlib.pyplot as plt
    count = len(previews)
    fig, axes = plt.subplots(3, count, figsize=(5 * count, 8.5),
                             squeeze=False, layout="constrained")
    labels = ("SfM points", "Initial splatting", "Reference")
    for i in range(count):
        for j in range(3):
            ax = axes[j, i]
            ax.imshow(previews[i][j], interpolation="nearest")
            ax.set_title(f"{labels[j]} | View {i + 1}: {views[i]['name']}", fontsize=9)
            ax.axis("off")
    fig.savefig(path, dpi=150)
    if show:
        plt.show()
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("input/colmap"))
    parser.add_argument("--output", type=Path, default=Path("output/3dgs1"))
    parser.add_argument("--view-images", nargs=3, metavar="IMAGE",
                        help="Three registered image names for fixed preview poses")
    parser.add_argument("--no-show", action="store_true", help="Save plot without opening a window")
    args = parser.parse_args()
    if args.no_show:
        import matplotlib
        matplotlib.use("Agg")
    sparse = args.input / "sparse" / "0"
    cameras = read_cameras(sparse / "cameras.txt")
    views = read_images(sparse / "images.txt", cameras, args.input / "images")
    point_ids, xyz, rgb = read_points3d(sparse / "points3D.txt")
    print(f"Registered images: {len(views):,}")
    print(f"Initializing {len(xyz):,} Gaussians...")
    gaussians = initialize_gaussians(xyz, rgb)
    model = pack_gaussians(gaussians)
    sigma = np.exp(model["log_scales"][:, 0])
    print(f"Initial sigma (min/median/max): {sigma.min():.6g} / {np.median(sigma):.6g} / {sigma.max():.6g}")
    args.output.mkdir(parents=True, exist_ok=True)
    save_npz(args.output / "gaussians_init.npz", point_ids, model, views)
    save_gaussian_ply(args.output / "gaussians_init.ply", model)
    print(f"Saved Gaussian parameters to {args.output}")
    preview_views = select_preview_views(views, args.view_images)
    previews = save_preview_images(args.output, gaussians, xyz, rgb, preview_views)
    print(f"Visualization: {args.output / 'initialization.png'}")
    visualize(args.output / "initialization.png", previews, preview_views, not args.no_show)


if __name__ == "__main__":
    main()
