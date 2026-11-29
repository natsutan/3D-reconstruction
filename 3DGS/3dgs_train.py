"""Educational 3D Gaussian Splatting training, from COLMAP text files.
Run beside the unchanged 3dgs1.py: python 3dgs_train.py
PyTorch CPU/CUDA, no custom CUDA extension. See Kerbl et al. (2023), Sec. 4-6.
The rasterizer follows 3dgs1.py's pixel convention, bounds and alpha cutoff.
"""
import argparse
import csv
import importlib
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

# Reuse exactly the original functions and classes; do not modify 3dgs1.py.
base = importlib.import_module('3dgs1')
Gaussian3D = base.Gaussian3D
Gaussian2D = base.Gaussian2D
read_cameras = base.read_cameras
read_images = base.read_images
read_points3d = base.read_points3d
initialize_gaussians = base.initialize_gaussians
pack_gaussians = base.pack_gaussians
read_view_image = base.read_view_image
select_preview_views = base.select_preview_views
render_points = base.render_points
save_gaussian_ply = base.save_gaussian_ply

# Official default training schedule (iteration, not epoch).
POSITION_LR_INIT = 0.00016
POSITION_LR_FINAL = 0.0000016
FEATURE_LR = 0.0025
OPACITY_LR = 0.025
SCALING_LR = 0.005
ROTATION_LR = 0.001
LAMBDA_DSSIM = 0.2
GRAD_THRESHOLD = 0.0002
PERCENT_DENSE = 0.01
MIN_OPACITY = 0.005
OPACITY_RESET_INTERVAL = 3000
SH_INTERVAL = 1000
TILE_SIZE = 16
PAIR_BUDGET = 524288  # limit temporary (Gaussian, pixel) arrays per block
MAX_GPU_TILE_PAIRS = 4000000  # avoid excessive GPU memory for tile sorting
NEAR_DEPTH = 0.2  # official rasterizer near-plane cutoff, in COLMAP scene units
MAX_CONSECUTIVE_SKIPS = 5  # stop on persistent numerical errors


@dataclass
class GaussianModel:
    """Batch of Gaussian3D objects, with trainable arrays on the selected device."""
    xyz: torch.Tensor
    log_scales: torch.Tensor
    rotation: torch.Tensor
    opacity_logits: torch.Tensor
    sh_dc: torch.Tensor
    sh_rest: torch.Tensor
    active_sh_degree: int = 0

    @classmethod
    def from_gaussians(cls, gaussians, device):
        data = pack_gaussians(gaussians)
        def parameter(value):
            return torch.nn.Parameter(torch.tensor(value, device=device, dtype=torch.float32))
        return cls(parameter(data['xyz']), parameter(data['log_scales']),
                   parameter(data['rotation']), parameter(data['opacity_logits']),
                   parameter(data['sh'][:, :1, :]), parameter(data['sh'][:, 1:, :]))

    def __len__(self):
        return self.xyz.shape[0]

    def numpy_model(self):
        result = {}
        for name in ('xyz', 'log_scales', 'rotation', 'opacity_logits'):
            result[name] = getattr(self, name).detach().cpu().numpy()
        result['sh'] = torch.cat((self.sh_dc, self.sh_rest), dim=1).detach().cpu().numpy()
        return result


PARAMETER_NAMES = ('xyz', 'log_scales', 'rotation', 'opacity_logits', 'sh_dc', 'sh_rest')


def activate_parameters(model):
    scale = torch.exp(model.log_scales)
    rotation = F.normalize(model.rotation, dim=1)
    opacity = torch.sigmoid(model.opacity_logits).squeeze(1)
    return scale, rotation, opacity


def quaternion_to_rotation(q):
    """Batched version of the same Hamilton quaternion formula in 3dgs1.py.
    Input is already normalized; output maps local Gaussian axes to world axes.
    """
    w, x, y, z = q.unbind(dim=1)
    return torch.stack((1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y),
                        2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x),
                        2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)), dim=1).reshape(-1, 3, 3)


def covariance(scale, rotation):
    # Paper Eq. (6): Sigma = Q S S^T Q^T.
    # Float64 for small covariance matrices: avoid loss of positive definiteness.
    Q = quaternion_to_rotation(rotation.double())
    S = torch.diag_embed(scale.double())
    L = Q @ S
    return L @ L.transpose(1, 2)


def evaluate_sh(xyz, sh_dc, sh_rest, camera_center, degree):
    """Real SH basis in the official coefficient order (0 through 3)."""
    if degree == 0:
        return (base.SH_C0 * sh_dc[:, 0] + 0.5).clamp_min(0)
    direction = F.normalize(xyz - camera_center, dim=1, eps=1e-12)
    x, y, z = direction.unbind(dim=1)
    xx, yy, zz = x*x, y*y, z*z
    # Normalized real spherical harmonics, same sign convention as 3DGS.
    c1 = math.sqrt(3/(4*math.pi))
    basis = [torch.ones_like(x) * base.SH_C0, -c1*y, c1*z, -c1*x]
    if degree >= 2:
        basis.extend((math.sqrt(15/(4*math.pi))*x*y,
                      -math.sqrt(15/(4*math.pi))*y*z,
                      math.sqrt(5/(16*math.pi))*(2*zz-xx-yy),
                      -math.sqrt(15/(4*math.pi))*x*z,
                      math.sqrt(15/(16*math.pi))*(xx-yy)))
    if degree >= 3:
        basis.extend((-math.sqrt(35/(32*math.pi))*y*(3*xx-yy),
                      math.sqrt(105/(4*math.pi))*x*y*z,
                      -math.sqrt(21/(32*math.pi))*y*(4*zz-xx-yy),
                      math.sqrt(7/(16*math.pi))*z*(2*zz-3*xx-3*yy),
                      -math.sqrt(21/(32*math.pi))*x*(4*zz-xx-yy),
                      math.sqrt(105/(16*math.pi))*z*(xx-yy),
                      -math.sqrt(35/(32*math.pi))*x*(xx-3*yy)))
    coefficients = torch.cat((sh_dc, sh_rest), dim=1)[:, :len(basis), :]
    return (torch.sum(torch.stack(basis, dim=1).unsqueeze(-1)*coefficients, dim=1)+0.5).clamp_min(0)


@dataclass
class ProjectedGaussians:
    # Batch counterpart of Gaussian2D in 3dgs1.py.
    mean: torch.Tensor
    covariance: torch.Tensor
    depth: torch.Tensor
    opacity: torch.Tensor
    color: torch.Tensor
    visible: torch.Tensor


def project_gaussian(xyz, covariance_world, opacity, color, view):
    """Batched differentiable counterpart of 3dgs1.project_gaussian (Eq. 5)."""
    K, R, t = view['K_t'].double(), view['R_t'].double(), view['t_t'].double()
    X, Y, Z = (xyz.double() @ R.T + t).unbind(dim=1)
    # As in the reference rasterizer, reject near-camera centers BEFORE division.
    visible = Z > NEAR_DEPTH
    safe_z = torch.where(visible, Z, torch.ones_like(Z))
    X = torch.where(visible, X, torch.zeros_like(X))
    Y = torch.where(visible, Y, torch.zeros_like(Y))
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    xz, yz = X/safe_z, Y/safe_z
    mean = torch.stack((fx*xz+cx, fy*yz+cy), dim=1)
    # Guard band: clamp only the ratios used in the covariance Jacobian.
    # Do not clamp the projected center itself.
    lim_x = 1.3*view['width']/(2*fx)
    lim_y = 1.3*view['height']/(2*fy)
    jx = xz.clamp(-lim_x, lim_x)
    jy = yz.clamp(-lim_y, lim_y)
    zero = torch.zeros_like(Z)
    J = torch.stack((fx/safe_z, zero, -fx*jx/safe_z,
                     zero, fy/safe_z, -fy*jy/safe_z), dim=1).reshape(-1, 2, 3)
    covariance_camera = R @ covariance_world @ R.T
    covariance_2d = J @ covariance_camera @ J.transpose(1, 2)
    covariance_2d = covariance_2d + base.LOW_PASS_VARIANCE*torch.eye(2, dtype=J.dtype, device=xyz.device)
    # Detect singular/non-positive matrices rather than dividing by an artificial tiny determinant.
    a = covariance_2d[:, 0, 0]
    b = covariance_2d[:, 0, 1]
    c = covariance_2d[:, 1, 1]
    good_a = a > 0
    safe_a = torch.where(good_a, a, torch.ones_like(a))
    schur = c-b*(b/safe_a)
    visible = visible & good_a & (schur > 0) & torch.isfinite(schur)
    # Invalid 2D covariances are never rasterized; finite placeholders are used for padding.
    covariance_2d = torch.where(visible[:, None, None], covariance_2d,
                                torch.eye(2, dtype=J.dtype, device=xyz.device))
    return ProjectedGaussians(mean.float(), covariance_2d, Z, opacity, color, visible)


def differentiable_projection(model, view):
    """Keep intermediate nodes for the explicitly separated backward stages."""
    scale, rotation, opacity = activate_parameters(model)
    sigma = covariance(scale, rotation)
    color = evaluate_sh(model.xyz, model.sh_dc, model.sh_rest, view['center_t'], model.active_sh_degree)
    projected = project_gaussian(model.xyz, sigma, opacity, color, view)
    return projected, (scale, rotation, opacity, sigma, color)


@dataclass
class TileBatch:
    ids: torch.Tensor       # (tiles, sorted splats), padding uses -1
    pixels: torch.Tensor    # (tiles, tile pixels, 2), pixel centers
    pixel_ids: torch.Tensor # (tiles, tile pixels), flattened image indices
    valid: torch.Tensor


def build_tile_batches_cpu(projected, width, height):
    """Discrete operations: bounds, tile membership and depth sorting.
    These are held fixed during the backward pass, as in rasterization.
    Return padded groups of tiles; the inner loop is parallel on CPU/GPU.
    """
    device = projected.mean.device
    # Compute the same enclosing square as the original CPU renderer.
    mean = projected.mean.detach().cpu().numpy().astype(np.float64)
    cov = projected.covariance.detach().cpu().numpy().astype(np.float64)
    depth = projected.depth.detach().cpu().numpy()
    visible = projected.visible.detach().cpu().numpy().copy()
    if not np.isfinite(mean).all() or not np.isfinite(cov).all() or not np.isfinite(depth).all():
        raise FloatingPointError('Non-finite Gaussian projection')
    # Largest eigenvalue of a symmetric 2x2 matrix.
    a, b, c = cov[:, 0, 0], cov[:, 0, 1], cov[:, 1, 1]
    radius = np.ceil(base.SIGMA_RADIUS*np.sqrt(np.maximum(0, (a+c)/2+np.hypot((a-c)/2, b))))
    lo = np.floor(mean-radius[:, None]); hi = np.ceil(mean+radius[:, None])+1
    limits = np.array([width, height])
    lo = np.clip(lo, 0, limits).astype(np.int64)
    hi = np.clip(hi, 0, limits).astype(np.int64)
    visible &= (hi[:, 0] > lo[:, 0]) & (hi[:, 1] > lo[:, 1])
    radius = np.where(visible, radius, 0)
    ids = np.flatnonzero(visible)
    ids = ids[np.argsort(depth[ids], kind='stable')]
    nx = (width+TILE_SIZE-1)//TILE_SIZE
    ny = (height+TILE_SIZE-1)//TILE_SIZE
    tile_lists = []
    for _ in range(nx*ny):
        tile_lists.append([])
    # Simple tile assignment, preserving the front-to-back order.
    for i in ids:
        x0, y0 = lo[i]//TILE_SIZE
        x1, y1 = (hi[i]-1)//TILE_SIZE
        for ty in range(y0, y1+1):
            for tx in range(x0, x1+1):
                tile_lists[ty*nx+tx].append(i)
    counts = np.zeros(nx*ny, dtype=np.int64)
    for i, items in enumerate(tile_lists):
        counts[i] = len(items)
    tiles = np.flatnonzero(counts)
    tiles = tiles[np.argsort(counts[tiles], kind='stable')]
    batches = []
    start = 0
    p = TILE_SIZE*TILE_SIZE
    # Group similarly sized lists to avoid wasting GPU memory on padding.
    while start < len(tiles):
        end = start+1
        while end < len(tiles) and (end-start+1)*counts[tiles[end]]*p <= PAIR_BUDGET:
            end += 1
        group = tiles[start:end]
        k = counts[group[-1]]
        indices = np.full((len(group), k), -1, dtype=np.int64)
        for j, tile in enumerate(group):
            indices[j, :counts[tile]] = tile_lists[tile]
        tx = group % nx; ty = group // nx
        ox = np.arange(p)%TILE_SIZE; oy = np.arange(p)//TILE_SIZE
        px = tx[:, None]*TILE_SIZE+ox
        py = ty[:, None]*TILE_SIZE+oy
        valid = (px < width) & (py < height)
        pixel_ids = np.where(valid, py*width+px, 0)
        pixels = np.stack((px+0.5, py+0.5), axis=-1)
        batches.append(TileBatch(torch.as_tensor(indices, device=device),
                                 torch.as_tensor(pixels, dtype=torch.float32, device=device),
                                 torch.as_tensor(pixel_ids, device=device),
                                 torch.as_tensor(valid, device=device)))
        start = end
    return batches, torch.as_tensor(lo, device=device), torch.as_tensor(hi, device=device), torch.as_tensor(radius, dtype=torch.float32, device=device)


@torch.no_grad()
def build_tile_batches_gpu(projected, width, height):
    """GPU tile assignment and stable depth sorting, using PyTorch only.

    Same bounding boxes and tile lists as the CPU implementation. Only the
    small tile-count array is copied to the host to plan bounded-size batches.
    """
    device = projected.mean.device
    mean = projected.mean.detach().double()
    cov = projected.covariance.detach().double()
    depth = projected.depth.detach()
    if not (torch.isfinite(mean).all() & torch.isfinite(cov).all() & torch.isfinite(depth).all()):
        raise FloatingPointError('Non-finite Gaussian projection')
    a, b, c = cov[:, 0, 0], cov[:, 0, 1], cov[:, 1, 1]
    radius = torch.ceil(base.SIGMA_RADIUS*torch.sqrt(((a+c)/2+torch.hypot((a-c)/2, b)).clamp_min(0)))
    limits = mean.new_tensor([width, height])
    lo = torch.minimum(torch.floor(mean-radius[:, None]).clamp_min(0), limits).long()
    hi = torch.minimum((torch.ceil(mean+radius[:, None])+1).clamp_min(0), limits).long()
    visible = projected.visible & (hi[:, 0] > lo[:, 0]) & (hi[:, 1] > lo[:, 1])
    radius = torch.where(visible, radius, 0).float()
    ids = torch.nonzero(visible).flatten()
    ids = ids[torch.argsort(depth[ids], stable=True)]
    nx = (width+TILE_SIZE-1)//TILE_SIZE
    ny = (height+TILE_SIZE-1)//TILE_SIZE
    x0, y0 = (lo[ids]//TILE_SIZE).unbind(dim=1)
    x1, y1 = ((hi[ids]-1)//TILE_SIZE).unbind(dim=1)
    span_x = x1-x0+1
    pair_counts = span_x*(y1-y0+1)
    total = int(pair_counts.sum().item())
    if total == 0:
        return [], lo, hi, radius
    if total > MAX_GPU_TILE_PAIRS:
        # Pathological large splats: keep the original bounded CPU tile builder.
        # Rasterization and gradients still run on the selected GPU.
        return build_tile_batches_cpu(projected, width, height)

    # Emit one (tile, Gaussian) pair for each overlapped tile in depth order.
    starts = torch.cumsum(pair_counts, dim=0)-pair_counts
    owner = torch.repeat_interleave(torch.arange(len(ids), device=device), pair_counts, output_size=total)
    offset = torch.arange(total, device=device)-starts[owner]
    tx = x0[owner]+offset % span_x[owner]
    ty = y0[owner]+offset // span_x[owner]
    tile_ids = ty*nx+tx
    # Stable tile sorting preserves the depth order inside each tile.
    order = torch.argsort(tile_ids, stable=True)
    sorted_ids = ids[owner[order]]
    counts = torch.bincount(tile_ids, minlength=nx*ny)
    tile_starts = torch.cumsum(counts, dim=0)-counts
    counts_cpu = counts.cpu().numpy()
    tiles = np.flatnonzero(counts_cpu)
    tiles = tiles[np.argsort(counts_cpu[tiles], kind='stable')]
    batches = []
    start = 0
    p = TILE_SIZE*TILE_SIZE
    pixel = torch.arange(p, device=device)
    while start < len(tiles):
        end = start+1
        while end < len(tiles) and (end-start+1)*counts_cpu[tiles[end]]*p <= PAIR_BUDGET:
            end += 1
        group = torch.as_tensor(tiles[start:end], device=device)
        k = int(counts_cpu[tiles[end-1]])
        rank = torch.arange(k, device=device)[None, :]
        valid_id = rank < counts[group, None]
        index = (tile_starts[group, None]+rank).clamp_max(total-1)
        indices = torch.where(valid_id, sorted_ids[index], -1)
        tx = group % nx; ty = group // nx
        px = tx[:, None]*TILE_SIZE+pixel % TILE_SIZE
        py = ty[:, None]*TILE_SIZE+pixel // TILE_SIZE
        valid = (px < width) & (py < height)
        pixel_ids = torch.where(valid, py*width+px, 0)
        pixels = torch.stack((px+0.5, py+0.5), dim=-1)
        batches.append(TileBatch(indices, pixels, pixel_ids, valid))
        start = end
    return batches, lo, hi, radius


def build_tile_batches(projected, width, height):
    if projected.mean.is_cuda:
        return build_tile_batches_gpu(projected, width, height)
    return build_tile_batches_cpu(projected, width, height)


def gaussian_values(projected, ids, pixels, valid, lo, hi):
    """Evaluate Eq. (4) in 2D, with the same bounds/cutoffs as 3dgs1.py."""
    safe = ids.clamp_min(0)
    mean = projected.mean[safe]
    cov = projected.covariance[safe]
    # Stable 2x2 Cholesky solve. Compute coefficients in float64 once per
    # (tile, Gaussian), then evaluate pixels in float32 on the GPU.
    a, b, c = cov[..., 0, 0], cov[..., 0, 1], cov[..., 1, 1]
    ratio = b/a
    schur = c-b*ratio
    inv_sqrt_a = torch.rsqrt(a).float()[..., None]
    inv_sqrt_schur = torch.rsqrt(schur).float()[..., None]
    ratio = ratio.float()[..., None]
    dx = pixels[:, None, :, 0]-mean[..., 0, None]
    dy = pixels[:, None, :, 1]-mean[..., 1, None]
    wx = dx*inv_sqrt_a
    wy = (dy-ratio*dx)*inv_sqrt_schur
    # Squared Mahalanobis distance as a sum of squares (no cancellation).
    G = torch.exp(-0.5*(wx.square()+wy.square()))
    vy = wy*inv_sqrt_schur
    vx = wx*inv_sqrt_a-ratio*vy
    raw_alpha = projected.opacity[safe][..., None]*G
    low = lo[safe]; high = hi[safe]
    x = pixels[:, None, :, 0]; y = pixels[:, None, :, 1]
    mask = ((ids >= 0)[..., None] & valid[:, None, :] &
            (x >= low[..., 0, None]) & (x < high[..., 0, None]) &
            (y >= low[..., 1, None]) & (y < high[..., 1, None]) &
            (raw_alpha >= base.ALPHA_THRESHOLD))
    alpha = torch.where(mask, raw_alpha.clamp_max(0.99), torch.zeros_like(raw_alpha))
    differentiable = mask & (raw_alpha < 0.99)
    return safe, G, alpha, differentiable, vx, vy


def splat_gaussian(alpha, color, T_start):
    """Parallel form of the original front-to-back alpha blending, Eq. (3)."""
    cumulative = torch.cumprod(1-alpha, dim=1)
    prefix = torch.cat((torch.ones_like(cumulative[:, :1]), cumulative[:, :-1]), dim=1)
    T = T_start[:, None, :]*prefix
    weight = T*alpha
    contributions = weight[..., None]*color[:, :, None, :]
    return contributions, T, weight, T_start*cumulative[:, -1]


@torch.no_grad()
def render_gaussians(projected, view):
    """Differentiable rasterizer forward (backward is implemented separately)."""
    width, height = view['width'], view['height']
    batches, lo, hi, radii = build_tile_batches(projected, width, height)
    image = projected.mean.new_zeros((height*width, 3))
    cache = []
    for batch in batches:
        b, k = batch.ids.shape
        p = batch.pixels.shape[1]
        chunk = max(1, PAIR_BUDGET//(b*p))
        T = image.new_ones((b, p))
        C = image.new_zeros((b, p, 3))
        starts = []
        for j in range(0, k, chunk):
            starts.append(T)
            safe, _, alpha, _, _, _ = gaussian_values(projected, batch.ids[:, j:j+chunk], batch.pixels, batch.valid, lo, hi)
            contribution, _, _, T = splat_gaussian(alpha, projected.color[safe], T)
            C += contribution.sum(dim=1)
        image[batch.pixel_ids[batch.valid]] = C[batch.valid]
        cache.append((batch, chunk, starts))
    return image.reshape(height, width, 3), (cache, lo, hi), radii


def ssim(image, target):
    """11x11 Gaussian window, sigma 1.5, RGB independently, zero padding."""
    axis = torch.arange(-5, 6, dtype=image.dtype, device=image.device)
    w = torch.exp(-axis.square()/(2*1.5**2)); w = w/w.sum()
    kernel = (w[:, None]*w[None, :]).reshape(1, 1, 11, 11).repeat(3, 1, 1, 1)
    a = image.permute(2, 0, 1).unsqueeze(0)
    b = target.permute(2, 0, 1).unsqueeze(0)
    def local_mean(x):
        return F.conv2d(x, kernel, padding=5, groups=3)
    ma, mb = local_mean(a), local_mean(b)
    va = local_mean(a*a)-ma*ma
    vb = local_mean(b*b)-mb*mb
    cab = local_mean(a*b)-ma*mb
    return (((2*ma*mb+0.01**2)*(2*cab+0.03**2))/
            ((ma*ma+mb*mb+0.01**2)*(va+vb+0.03**2))).mean()


def compute_loss(image, target):
    l1 = (image-target).abs().mean()
    dssim = 1-ssim(image, target)
    loss = (1-LAMBDA_DSSIM)*l1+LAMBDA_DSSIM*dssim
    return loss, l1, dssim


def loss_gradient(image, target):
    """1. Loss Gradient: dLoss/dImage, including D-SSIM."""
    image = image.detach().requires_grad_(True)
    loss, l1, dssim = compute_loss(image, target)
    gradient, = torch.autograd.grad(loss, image)
    return gradient, (loss.item(), l1.item(), dssim.item())


def backward_alpha_blending(alpha, color, contribution, T, weight, tail, grad_image):
    """3. Backward alpha blending: analytical dLoss/dAlpha and dLoss/dColor.
    For a black background, dC/da_i = T_i*c_i - C_after_i/(1-a_i).
    C_after_i is the sum of later, already weighted RGB contributions.
    """
    reversed_contribution = torch.flip(contribution, dims=(1,))
    suffix = torch.flip(torch.cumsum(reversed_contribution, dim=1), dims=(1,))
    after = torch.cat((suffix[:, 1:], torch.zeros_like(suffix[:, :1])), dim=1)+tail[:, None, :, :]
    dC_da = T[..., None]*color[:, :, None, :]-after/(1-alpha)[..., None]
    d_alpha = (dC_da*grad_image[:, None, :, :]).sum(dim=-1)
    d_color = (weight[..., None]*grad_image[:, None, :, :]).sum(dim=2)
    return d_alpha, d_color, tail+contribution.sum(dim=1)


def gaussian_derivatives(opacity, G, differentiable, vx, vy, d_alpha):
    """4. Gaussian derivatives: mean, covariance and opacity.
    v = Sigma2D^-1 (pixel-mean); dG/dmean = G*v;
    dG/dSigma = 0.5*G*v*v^T. Cutoff/clamp masks are fixed.
    """
    # Mask inactive pixels BEFORE multiplying; 0 * inf would otherwise yield NaN.
    da = torch.where(differentiable, d_alpha, 0.0)
    vx = torch.where(differentiable, vx, 0.0)
    vy = torch.where(differentiable, vy, 0.0)
    G = torch.where(differentiable, G, 0.0)
    d_opacity = (da*G).sum(dim=2)
    factor = da*opacity[..., None]*G
    d_mean = torch.stack(((factor*vx).sum(dim=2), (factor*vy).sum(dim=2)), dim=-1)
    d00 = 0.5*(factor*vx*vx).sum(dim=2)
    d01 = 0.5*(factor*vx*vy).sum(dim=2)
    d11 = 0.5*(factor*vy*vy).sum(dim=2)
    d_cov = torch.stack((d00, d01, d01, d11), dim=-1).reshape(*d00.shape, 2, 2)
    return d_mean, d_cov, d_opacity


@torch.no_grad()
def backward_rasterization(projected, cache, grad_image):
    """2. Differentiable Rasterization: reverse tile traversal, Eq. (3),(4)."""
    batches, lo, hi = cache
    d_mean = torch.zeros_like(projected.mean)
    d_cov = torch.zeros_like(projected.covariance)
    d_opacity = torch.zeros_like(projected.opacity)
    d_color = torch.zeros_like(projected.color)
    grad_flat = grad_image.reshape(-1, 3)
    for batch, chunk, starts in batches:
        b, k = batch.ids.shape
        p = batch.pixels.shape[1]
        g = grad_flat[batch.pixel_ids]*batch.valid[..., None]
        tail = grad_image.new_zeros((b, p, 3))
        for block in range(len(starts)-1, -1, -1):
            j = block*chunk
            ids = batch.ids[:, j:j+chunk]
            safe, G, alpha, mask, vx, vy = gaussian_values(projected, ids, batch.pixels, batch.valid, lo, hi)
            color = projected.color[safe]
            contribution, T, weight, _ = splat_gaussian(alpha, color, starts[block])
            da, dc, tail = backward_alpha_blending(alpha, color, contribution, T, weight, tail, g)
            dm, ds, do = gaussian_derivatives(projected.opacity[safe], G, mask, vx, vy, da)
            valid = ids >= 0
            index = ids[valid]
            d_mean.index_add_(0, index, dm[valid]); d_cov.index_add_(0, index, ds[valid].to(d_cov.dtype))
            d_opacity.index_add_(0, index, do[valid]); d_color.index_add_(0, index, dc[valid])
    return d_mean, d_cov, d_opacity, d_color


def spherical_harmonics_derivatives(model, color, grad_color):
    """5. SH derivatives: color -> SH coefficients and view direction/xyz."""
    inputs = (model.xyz, model.sh_dc, model.sh_rest)
    grads = torch.autograd.grad(color, inputs, grad_color, allow_unused=True, retain_graph=True)
    result = []
    for parameter, grad in zip(inputs, grads):
        result.append(torch.zeros_like(parameter) if grad is None else grad)
    return tuple(result)


def projection_derivatives(model, projected, sigma, grad_mean, grad_cov):
    """6. Projection derivatives: 2D mean/covariance -> xyz/3D covariance."""
    return torch.autograd.grad((projected.mean, projected.covariance), (model.xyz, sigma),
                               (grad_mean, grad_cov), retain_graph=True)


def covariance_derivatives(sigma, scale, rotation, grad_sigma):
    """7. Covariance derivatives: Sigma3D -> scale and unit quaternion."""
    return torch.autograd.grad(sigma, (scale, rotation), grad_sigma, retain_graph=True)


def activation_function_derivatives(model, scale, rotation, opacity, grad_scale, grad_rotation, grad_opacity):
    """8. exp, normalization, sigmoid -> raw trainable parameters."""
    return torch.autograd.grad((scale, rotation, opacity),
                               (model.log_scales, model.rotation, model.opacity_logits),
                               (grad_scale, grad_rotation, grad_opacity))


def backward_gaussians(model, projected, nodes, cache, grad_image):
    """Whole reverse pass; explicitly gather gradients for every parameter."""
    scale, rotation, opacity, sigma, color = nodes
    dm, ds, do, dc = backward_rasterization(projected, cache, grad_image)
    dx_sh, d_dc, d_rest = spherical_harmonics_derivatives(model, color, dc)
    dx_proj, d_sigma = projection_derivatives(model, projected, sigma, dm, ds)
    d_scale, d_rotation = covariance_derivatives(sigma, scale, rotation, d_sigma)
    d_log_scale, d_q, d_logit = activation_function_derivatives(model, scale, rotation, opacity, d_scale, d_rotation, do)
    model.xyz.grad = dx_sh+dx_proj
    model.log_scales.grad = d_log_scale
    model.rotation.grad = d_q
    model.opacity_logits.grad = d_logit
    model.sh_dc.grad = d_dc
    model.sh_rest.grad = d_rest
    return dm


def create_optimizer(model, extent):
    rates = (POSITION_LR_INIT*extent, SCALING_LR, ROTATION_LR, OPACITY_LR, FEATURE_LR, FEATURE_LR/20)
    groups = []
    for name, lr in zip(PARAMETER_NAMES, rates):
        groups.append({'params': [getattr(model, name)], 'lr': lr, 'name': name})
    return torch.optim.Adam(groups, lr=0, eps=1e-15)


def set_position_learning_rate(optimizer, iteration, extent):
    fraction = min(iteration/30000, 1.0)
    rate = extent*math.exp(math.log(POSITION_LR_INIT)*(1-fraction)+math.log(POSITION_LR_FINAL)*fraction)
    optimizer.param_groups[0]['lr'] = rate


def validate_gradients(model):
    """Check all gradients before density control or Adam changes the model."""
    checks = []
    names = []
    for name in PARAMETER_NAMES:
        param = getattr(model, name)
        if param.grad is not None:
            # Adam squares the gradient in float32; guard that operation too.
            limit = math.sqrt(torch.finfo(param.grad.dtype).max)*0.1
            checks.append((torch.isfinite(param.grad) & (param.grad.abs() <= limit)).all())
            names.append(name)
    if checks and not torch.stack(checks).all():
        bad = []
        for name, valid in zip(names, checks):
            if not valid:
                bad.append(name)
        raise FloatingPointError('Non-finite or overflowing gradient: '+', '.join(bad))


def update_gaussians(model, optimizer):
    """9. Adam optimizer: update raw parameters, not projected Gaussians."""
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)

@dataclass
class DensityStats:
    gradient_sum: torch.Tensor
    observations: torch.Tensor
    max_radii: torch.Tensor

    @classmethod
    def create(cls, model):
        zeros = model.xyz.new_zeros(len(model))
        return cls(zeros.clone(), zeros.clone(), zeros.clone())

    @torch.no_grad()
    def add(self, mean_gradient, radii, view):
        # Official rasterizer's mean gradient is measured in normalized screen
        # coordinates: multiply pixel-coordinate derivatives by W/2 and H/2.
        visible = radii > 0
        conversion = mean_gradient.new_tensor([view['width']/2, view['height']/2])
        norm = torch.linalg.vector_norm(mean_gradient*conversion, dim=1)
        self.gradient_sum[visible] += norm[visible]
        self.observations[visible] += 1
        self.max_radii = torch.maximum(self.max_radii, radii)

    def average(self):
        return self.gradient_sum/self.observations.clamp_min(1)


@torch.no_grad()
def replace_parameters(model, optimizer, sources, is_new, changes):
    """Resize model/Adam together. Existing moments retained, new ones zero.
    Official-style global Adam step counter is preserved for each tensor.
    Current gradients are intentionally discarded when tensors are replaced.
    """
    for group in optimizer.param_groups:
        name = group['name']
        old = getattr(model, name)
        data = old.detach()[sources].clone()
        if name in changes:
            data[is_new] = changes[name]
        new = torch.nn.Parameter(data)
        state = optimizer.state.pop(old, {})
        for key in ('exp_avg', 'exp_avg_sq', 'max_exp_avg_sq'):
            if key in state:
                state[key] = state[key][sources].clone()
                state[key][is_new] = 0
        group['params'][0] = new
        setattr(model, name, new)
        if state:
            optimizer.state[new] = state


@torch.no_grad()
def clone_split_prune(model, optimizer, stats, extent, iteration, max_gaussians):
    """Adaptive Density Control: select -> Clone -> Split -> Prune.
    Clone: exact copy at the same position. Split: two samples from N(mu,Sigma),
    scale / 1.6; remove parent. Prune: low opacity OR excessive size.
    """
    n = len(model)
    average = stats.average()
    scale, rotation, _ = activate_parameters(model)
    biggest = scale.max(dim=1).values
    candidates = torch.nonzero(average >= GRAD_THRESHOLD).flatten()
    # Optional educational memory guard: each selected parent adds one net point.
    if max_gaussians > 0:
        budget = max(0, max_gaussians-n)
        if candidates.numel() > budget:
            order = torch.argsort(average[candidates], descending=True)
            candidates = candidates[order[:budget]]
    clones = candidates[biggest[candidates] <= PERCENT_DENSE*extent]
    splits = candidates[biggest[candidates] > PERCENT_DENSE*extent]
    all_ids = torch.arange(n, device=model.xyz.device)
    keep = torch.ones(n, dtype=torch.bool, device=model.xyz.device)
    keep[splits] = False
    retained = all_ids[keep]
    children = splits.repeat(2)
    new_sources = torch.cat((clones, children))
    sources = torch.cat((retained, new_sources))
    is_new = torch.arange(len(sources), device=model.xyz.device) >= len(retained)
    # Clone parameters remain identical. Only Split children change xyz/scale.
    changes = {}
    xyz_new = model.xyz[new_sources].detach().clone()
    log_new = model.log_scales[new_sources].detach().clone()
    if children.numel():
        offsets = torch.randn_like(scale[children])*scale[children]
        Q = quaternion_to_rotation(rotation[children])
        xyz_new[len(clones):] = model.xyz[children]+(Q @ offsets.unsqueeze(-1)).squeeze(-1)
        log_new[len(clones):] = model.log_scales[children]-math.log(1.6)
    changes['xyz'] = xyz_new
    changes['log_scales'] = log_new
    # Preserve pre-refinement screen radii for unchanged objects and clones.
    # New split children have no observed radius yet. This intentionally avoids
    # the reference implementation's reset-before-screen-pruning issue.
    radii = stats.max_radii[sources].clone()
    if children.numel():
        radii[-len(children):] = 0
    if new_sources.numel():
        replace_parameters(model, optimizer, sources, is_new, changes)
    # Prune after densification, using OR (not AND).
    prune = torch.sigmoid(model.opacity_logits).squeeze(1) < MIN_OPACITY
    if iteration > OPACITY_RESET_INTERVAL:
        prune |= radii > 20
        prune |= torch.exp(model.log_scales).max(dim=1).values > 0.1*extent
    # Do not silently continue with an empty scene; preserve one strongest point.
    if prune.all():
        prune[torch.argmax(model.opacity_logits[:, 0])] = False
    removed = int(prune.sum().item())
    if removed:
        survivors = torch.nonzero(~prune).flatten()
        replace_parameters(model, optimizer, survivors, torch.zeros_like(survivors, dtype=torch.bool), {})
    return DensityStats.create(model), (len(clones), len(splits), removed)


@torch.no_grad()
def reset_opacity(model, optimizer):
    """Cap opacity at 0.01 and clear its Adam moments, as in original 3DGS."""
    opacity = torch.sigmoid(model.opacity_logits).clamp(max=0.01, min=1e-8)
    model.opacity_logits.copy_(torch.logit(opacity))
    state = optimizer.state.get(model.opacity_logits, {})
    for key in ('exp_avg', 'exp_avg_sq', 'max_exp_avg_sq'):
        if key in state:
            state[key].zero_()
    model.opacity_logits.grad = None


def prepare_views(views, device):
    for view in views:
        for key in ('K', 'R', 't', 'center'):
            view[key+'_t'] = torch.as_tensor(view[key], device=device, dtype=torch.float32)


def target_image(view, device):
    return torch.as_tensor(read_view_image(view).copy(), device=device, dtype=torch.float32)/255


@torch.no_grad()
def render_preview(model, view):
    projected, _ = differentiable_projection(model, view)
    image, _, _ = render_gaussians(projected, view)
    return np.rint(image.clamp(0, 1).cpu().numpy()*255).astype(np.uint8)


def save_model(output, model, views):
    data = model.numpy_model()
    # Keep the same NPZ keys as 3dgs1.py, except active degree and point_ids.
    # After density control there is no one-to-one correspondence with SfM IDs.
    ids = np.full(len(model), -1, dtype=np.int64)
    base.save_npz(output/'gaussians_trained.npz', ids, data, views)
    path = output/'gaussians_trained.npz'
    with np.load(path, allow_pickle=False) as loaded:
        fields = dict(loaded)
    fields['active_sh_degree'] = model.active_sh_degree
    np.savez_compressed(path, **fields)
    save_gaussian_ply(output/'gaussians_trained.ply', data)


def save_previews(output, model, xyz, rgb, views, show=False):
    """Same 3 rows, same poses and filenames as 3dgs1.py, trained middle row."""
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(3, len(views), figsize=(5*len(views), 8.5), squeeze=False, layout='constrained')
    manifest = dict(background=[0, 0, 0], views=[])
    for i, view in enumerate(views):
        name = f'view_{i+1:02d}'
        images = (render_points(xyz, rgb, view), render_preview(model, view), read_view_image(view))
        files = (name+'_points.png', name+'.png', name+'_reference.png')
        labels = ('SfM points', 'Trained splatting', 'Reference')
        for j in range(3):
            Image.fromarray(images[j]).save(output/files[j])
            axes[j, i].imshow(images[j], interpolation='nearest')
            axes[j, i].set_title(f'{labels[j]} | View {i+1}: {view["name"]}', fontsize=9)
            axes[j, i].axis('off')
        manifest['views'].append(dict(image_id=view['image_id'], image_name=view['name'], width=view['width'], height=view['height'], K=view['K'].tolist(), R=view['R'].tolist(), t=view['t'].tolist(), point_image=files[0], splat_image=files[1], reference_image=files[2]))
    (output/'preview_views.json').write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding='utf-8')
    fig.savefig(output/'trained.png', dpi=150)
    if not show:
        plt.close(fig)


def save_learning_curve(output, history, show=False):
    import matplotlib.pyplot as plt
    data = np.asarray(history, dtype=np.float64)
    fig, axes = plt.subplots(3, 1, figsize=(10, 9), layout='constrained')
    x = data[:, 0]
    for column, label in ((2, 'Total'), (3, 'L1'), (4, 'D-SSIM')):
        axes[0].plot(x, data[:, column], alpha=0.35, label=label)
        if len(x) >= 100:
            mean = np.convolve(data[:, column], np.ones(100)/100, mode='valid')
            axes[0].plot(x[99:], mean, label=label+' (100-step mean)')
    axes[0].set_ylabel('Loss'); axes[0].legend(fontsize=8)
    axes[1].plot(x, data[:, 5]); axes[1].set_ylabel('PSNR (dB, training view)')
    axes[2].plot(x, data[:, 6]); axes[2].set_ylabel('Gaussian count')
    for ax in axes:
        ax.set_xlabel('Iteration'); ax.grid(alpha=0.25)
    fig.savefig(output/'learning_curve.png', dpi=150)
    if not show:
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=Path('input/colmap'))
    parser.add_argument('--output', type=Path, default=Path('output/3dgs_train'))
    parser.add_argument('--iterations', type=int, default=30000)
    parser.add_argument('--device', choices=('auto', 'cuda', 'cpu'), default='auto')
    parser.add_argument('--densify-from', type=int, default=500)
    parser.add_argument('--densify-until', type=int, default=15000)
    parser.add_argument('--densify-every', type=int, default=100)
    parser.add_argument('--max-gaussians', type=int, default=200000, help='Educational memory guard; 0 disables it')
    parser.add_argument('--preview-every', type=int, default=1000, help='Save fixed 3-view PNGs; 0 disables intermediate previews')
    parser.add_argument('--view-images', nargs=3)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--no-show', action='store_true')
    args = parser.parse_args()
    if args.iterations < 1 or args.densify_every < 1 or args.densify_from < 0 or args.densify_until < 0 or args.max_gaussians < 0 or args.preview_every < 0:
        parser.error('Invalid iteration/count arguments')
    if args.no_show:
        import matplotlib
        matplotlib.use('Agg')
    device = torch.device('cuda' if args.device == 'auto' and torch.cuda.is_available() else 'cpu' if args.device == 'auto' else args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA is unavailable in this PyTorch installation')
    print(f'PyTorch: {torch.__version__}; CUDA build: {torch.version.cuda}; CUDA available: {torch.cuda.is_available()}', flush=True)
    if device.type == 'cuda':
        print(f'Using GPU: {torch.cuda.get_device_name(device)}', flush=True)
    else:
        print('Using CPU.', flush=True)
        if args.device == 'auto':
            print('CUDA unavailable. Check your NVIDIA driver and CUDA-enabled PyTorch installation.', flush=True)
        torch.set_num_threads(min(4, torch.get_num_threads()))
    random.seed(args.seed); torch.manual_seed(args.seed); np.random.seed(args.seed)
    sparse = args.input/'sparse'/'0'
    cameras = read_cameras(sparse/'cameras.txt')
    views = read_images(sparse/'images.txt', cameras, args.input/'images')
    _, xyz, rgb = read_points3d(sparse/'points3D.txt')
    gaussians = initialize_gaussians(xyz, rgb)
    model = GaussianModel.from_gaussians(gaussians, device)
    del gaussians
    centers = np.empty((len(views), 3))
    for i, view in enumerate(views):
        centers[i] = view['center']
    extent = 1.1*np.linalg.norm(centers-centers.mean(axis=0), axis=1).max()
    if extent <= 0:
        raise ValueError('Camera centers must have nonzero extent for training')
    prepare_views(views, device)
    # Reuse explicit preview poses from 3dgs1, when available.
    names = args.view_images
    manifest = Path('output/3dgs1/preview_views.json')
    if names is None and manifest.is_file():
        names = []
        for item in json.loads(manifest.read_text(encoding='utf-8'))['views']:
            names.append(item['image_name'])
    preview = select_preview_views(views, names)
    args.output.mkdir(parents=True, exist_ok=True)
    settings = vars(args).copy()
    settings.update(input=str(args.input), output=str(args.output), device=str(device), extent=float(extent))
    (args.output/'settings.json').write_text(json.dumps(settings, indent=2), encoding='utf-8')
    print(f'Device: {device}; views: {len(views)}; initial Gaussians: {len(model)}', flush=True)
    optimizer = create_optimizer(model, extent)
    stats = DensityStats.create(model)
    history = []
    unused = []
    consecutive_skips = 0
    skipped = 0
    skipped_path = args.output/'skipped_iterations.csv'
    skipped_path.write_text('iteration,image_name,reason\n', encoding='utf-8')
    log_path = args.output/'training_log.csv'
    with log_path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(('iteration', 'epoch', 'loss', 'l1', 'dssim', 'psnr', 'gaussians', 'cloned', 'split_parents', 'pruned', 'active_sh_degree', 'image_name'))
        for iteration in range(1, args.iterations+1):
            if not unused:
                unused = list(range(len(views))); random.shuffle(unused)
            view = views[unused.pop()]
            target = target_image(view, device)
            model.active_sh_degree = min(iteration//SH_INTERVAL, base.SH_DEGREE)
            set_position_learning_rate(optimizer, iteration, extent)
            # Forward: 3D -> 2D -> Splatting -> image.
            projected, nodes = differentiable_projection(model, view)
            image, cache, radii = render_gaussians(projected, view)
            # Backward: 1 through 8, then 9 (Adam).
            grad_image, losses = loss_gradient(image, target)
            grad_mean = backward_gaussians(model, projected, nodes, cache, grad_image)
            # Do not propagate a bad iteration into Adam or densification statistics.
            try:
                if not math.isfinite(losses[0]):
                    raise FloatingPointError('Non-finite loss')
                if not torch.isfinite(grad_mean).all():
                    raise FloatingPointError('Non-finite screen-space gradient')
                validate_gradients(model)
            except FloatingPointError as error:
                optimizer.zero_grad(set_to_none=True)
                del projected, nodes, cache, grad_image, grad_mean, image
                consecutive_skips += 1
                skipped += 1
                with skipped_path.open('a', newline='', encoding='utf-8') as skip_file:
                    csv.writer(skip_file).writerow((iteration, view['name'], str(error)))
                print(f'WARNING: skipped iteration {iteration} ({view["name"]}): {error}', flush=True)
                if consecutive_skips >= MAX_CONSECUTIVE_SKIPS or skipped > max(10, args.iterations//100):
                    raise FloatingPointError('Too many numerical failures; see skipped_iterations.csv') from error
                continue
            consecutive_skips = 0
            mse = (image.clamp(0, 1)-target).square().mean().item()
            psnr = -10*math.log10(max(mse, 1e-12))
            del projected, nodes, cache, grad_image, image
            counts = (0, 0, 0)
            # Official train.py ordering: densification and reset before Adam.
            if iteration < args.densify_until:
                stats.add(grad_mean, radii, view)
                if iteration > args.densify_from and iteration % args.densify_every == 0:
                    stats, counts = clone_split_prune(model, optimizer, stats, extent, iteration, args.max_gaussians)
                if iteration % OPACITY_RESET_INTERVAL == 0:
                    reset_opacity(model, optimizer)
            update_gaussians(model, optimizer)
            row = (iteration, iteration/len(views), *losses, psnr, len(model), *counts, model.active_sh_degree)
            if not math.isfinite(losses[0]):
                raise FloatingPointError('Non-finite loss')
            history.append(row)
            writer.writerow((*row, view['name'])); f.flush()
            if iteration == 1 or iteration % 100 == 0 or iteration == args.iterations:
                print(f'{iteration:6d}/{args.iterations} loss={losses[0]:.6f} PSNR={psnr:.2f} N={len(model)} clone/split/prune={counts}', flush=True)
            if args.preview_every and iteration % args.preview_every == 0 and iteration < args.iterations:
                folder = args.output/'previews'/f'iter_{iteration:06d}'
                folder.mkdir(parents=True, exist_ok=True)
                for i, pv in enumerate(preview):
                    Image.fromarray(render_preview(model, pv)).save(folder/f'view_{i+1:02d}.png')
    if not history:
        raise FloatingPointError('No successful training iterations')
    print(f'Skipped iterations: {skipped}', flush=True)
    save_model(args.output, model, views)
    save_previews(args.output, model, xyz, rgb, preview, not args.no_show)
    save_learning_curve(args.output, history, not args.no_show)
    print(f'Saved training results: {args.output.resolve()}', flush=True)
    if not args.no_show:
        import matplotlib.pyplot as plt
        plt.show()


if __name__ == '__main__':
    main()
