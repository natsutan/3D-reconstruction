"""Interactive viewer for output/3dgs_train/gaussians_trained.npz.
Place beside 3dgs1.py and 3dgs_train.py. Run: python 3dgs_viewer.py
Reuses the training renderer (CPU/CUDA) without training or custom CUDA kernels.
"""
import argparse
import importlib
import math
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import tkinter as tk
from tkinter import ttk, messagebox

import numpy as np
import torch
from PIL import Image, ImageTk

train = importlib.import_module('3dgs_train')
base = importlib.import_module('3dgs1')
ROOT = Path(__file__).resolve().parent


def load_model(path, device):
    """Read the exact NPZ format written by 3dgs_train.save_model()."""
    with np.load(path, allow_pickle=False) as data:
        def tensor(name):
            return torch.as_tensor(data[name], dtype=torch.float32, device=device)
        sh = tensor('sh')
        degree = int(data['active_sh_degree'].item())
        model = train.GaussianModel(tensor('xyz'), tensor('log_scales'),
                                    tensor('rotation'), tensor('opacity_logits'),
                                    sh[:, :1, :], sh[:, 1:, :], degree)
        if len(model) == 0 or not 0 <= degree <= 3 or sh.shape != (len(model), 16, 3):
            raise ValueError('Invalid Gaussian model or SH degree')
        views = []
        for i, name in enumerate(data['image_names']):
            width, height = map(int, data['image_sizes'][i])
            R = data['R'][i].astype(np.float64)
            t = data['t'][i].astype(np.float64)
            views.append(dict(name=str(name), width=width, height=height,
                              K=data['K'][i].astype(np.float64), R=R, t=t,
                              center=-R.T @ t))
    if not views:
        raise ValueError('No saved cameras')
    return model, sorted(views, key=lambda v: v['name'])


def axis_rotation(axis, angle):
    """Rodrigues rotation, in world coordinates."""
    axis = np.asarray(axis, dtype=np.float64)
    axis = axis / np.linalg.norm(axis)
    x, y, z = axis
    A = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + math.sin(angle)*A + (1-math.cos(angle))*(A @ A)


class Camera:
    """COLMAP convention: X_camera = R X_world + t, +Z forward, +Y down."""
    def __init__(self, view, xyz):
        self.reset(view, xyz)

    def reset(self, view, xyz):
        self.K = view['K'].copy()
        self.width, self.height = view['width'], view['height']
        self.R = view['R'].copy()
        self.center = view['center'].copy()
        camera_xyz = (xyz-self.center) @ self.R.T
        z = camera_xyz[:, 2]
        # Choose a pivot on the optical axis near the typical visible depth.
        front = z > train.NEAR_DEPTH
        valid = camera_xyz[front]
        if len(valid):
            uv = valid[:, :2] / valid[:, 2:3]
            uv = uv * np.array([self.K[0, 0], self.K[1, 1]]) + self.K[:2, 2]
            inside = ((uv[:, 0] >= 0) & (uv[:, 0] < self.width) &
                      (uv[:, 1] >= 0) & (uv[:, 1] < self.height))
            depth = valid[inside, 2] if inside.any() else valid[:, 2]
            distance = float(np.median(depth))
        else:
            distance = float(np.median(np.linalg.norm(xyz-self.center, axis=1)))
        self.distance = max(distance, train.NEAR_DEPTH*2)
        self.original_distance = self.distance
        self.pivot = self.center + self.R[2]*self.distance

    def orbit(self, yaw, pitch):
        # Rotate the camera position AND its axes about a fixed pivot.
        for axis_index, angle in ((1, yaw), (0, pitch)):
            if angle == 0:
                continue
            A = axis_rotation(self.R[axis_index], angle)
            self.center = self.pivot + A @ (self.center-self.pivot)
            self.R = self.R @ A.T

    def pan(self, x, y):
        shift = self.distance*0.03*(x*self.R[0]+y*self.R[1])
        self.center += shift
        self.pivot += shift

    def zoom(self, direction):
        distance = self.distance*math.exp(direction*0.08)
        distance = float(np.clip(distance, max(train.NEAR_DEPTH*1.05, self.original_distance*0.05),
                                 self.original_distance*20))
        self.center = self.pivot-self.R[2]*distance
        self.distance = distance

    def view(self, resolution=1.0):
        width = max(1, round(self.width*resolution))
        height = max(1, round(self.height*resolution))
        K = self.K.copy()
        K[0] *= width/self.width
        K[1] *= height/self.height
        R = self.R.copy()
        center = self.center.copy()
        return dict(width=width, height=height, K=K, R=R,
                    t=-R @ center, center=center)


class Renderer:
    def __init__(self, model):
        self.model = model
        self.device = model.xyz.device
        self.xyz = model.xyz.cpu().numpy()
        # These do not change during viewing, so compute them only once.
        with torch.no_grad():
            scale, rotation, self.opacity = train.activate_parameters(model)
            self.sigma = train.covariance(scale, rotation)

    @torch.no_grad()
    def render(self, view, splatting):
        train.prepare_views([view], self.device)
        color = train.evaluate_sh(self.model.xyz, self.model.sh_dc,
                                  self.model.sh_rest, view['center_t'],
                                  self.model.active_sh_degree)
        if splatting:
            # Identical projection and alpha blending to the training code.
            projected = train.project_gaussian(self.model.xyz, self.sigma,
                                               self.opacity, color, view)
            image, _, _ = train.render_gaussians(projected, view)
            return np.rint(image.clamp(0, 1).cpu().numpy()*255).astype(np.uint8)
        # Same learned centers and view-dependent colors, no extent/opacity.
        return base.render_points(self.xyz, color.cpu().numpy(), view)


class Viewer:
    def __init__(self, root, renderer, views, initial_index, preview_scale):
        self.root, self.renderer, self.views = root, renderer, views
        self.preview_scale = preview_scale
        self.index = initial_index
        self.camera = Camera(views[self.index], renderer.xyz)
        self.splatting = tk.BooleanVar(value=True)
        self.fast_preview = tk.BooleanVar(value=True)
        self.status = tk.StringVar(value='Loading...')
        self.executor = ThreadPoolExecutor(max_workers=1)
        self.future = None
        self.pending = None
        self.hold_id = None
        self.poll_id = None
        self.closed = False
        self.photo = None
        root.title('3DGS Viewer')
        root.protocol('WM_DELETE_WINDOW', self.close)
        root.bind('<FocusOut>', self.focus_out, add='+')
        body = ttk.Frame(root, padding=10)
        body.pack(fill='both', expand=True)
        display = ttk.Frame(body)
        display.pack(side='left', fill='both', expand=True)
        self.canvas = tk.Label(display, bg='black', bd=0)
        self.canvas.pack(fill='both', expand=True)
        ttk.Label(display, textvariable=self.status).pack(anchor='w', pady=(6, 0))
        panel = ttk.Frame(body, padding=(12, 0, 0, 0))
        panel.pack(side='right', fill='y')
        ttk.Label(panel, text=f'{renderer.device.type.upper()} | {len(renderer.model):,} Gaussians | SH {renderer.model.active_sh_degree}').pack(anchor='w')
        ttk.Checkbutton(panel, text='Splatting ON', variable=self.splatting,
                        command=lambda: self.request(False)).pack(anchor='w', pady=8)
        ttk.Checkbutton(panel, text='Low resolution while moving', variable=self.fast_preview).pack(anchor='w')
        self.make_pad(panel, 'Orbit / 視点回転', self.orbit)
        self.make_pad(panel, 'Pan / 平行移動', self.camera_pan)
        zoom = ttk.LabelFrame(panel, text='Zoom / 前後移動', padding=4)
        zoom.pack(fill='x', pady=5)
        self.hold_button(zoom, '＋', lambda: self.camera.zoom(-1)).pack(side='left', expand=True, fill='x')
        self.hold_button(zoom, '−', lambda: self.camera.zoom(1)).pack(side='left', expand=True, fill='x')
        ttk.Label(panel, text='Registered camera / 撮影視点').pack(anchor='w', pady=(8, 2))
        self.combo = ttk.Combobox(panel, state='readonly', width=24,
                                  values=tuple(v['name'] for v in views))
        self.combo.current(self.index)
        self.combo.bind('<<ComboboxSelected>>', self.select_camera)
        self.combo.pack(fill='x')
        ttk.Button(panel, text='Reset / リセット', command=self.reset).pack(fill='x', pady=6)
        ttk.Label(panel, text='矢印はクリックまたは長押し\n離すと元の解像度で描画', justify='left').pack(anchor='w', pady=8)
        self.request(False)
        self.poll_id = root.after(30, self.poll)

    def make_pad(self, parent, title, action):
        pad = ttk.LabelFrame(parent, text=title, padding=4)
        pad.pack(fill='x', pady=5)
        for text, row, col, x, y in (('↑', 0, 1, 0, -1), ('←', 1, 0, -1, 0),
                                     ('→', 1, 2, 1, 0), ('↓', 2, 1, 0, 1)):
            self.hold_button(pad, text, lambda x=x, y=y: action(x, y)).grid(row=row, column=col, sticky='ew')
        for i in range(3):
            pad.columnconfigure(i, weight=1)

    def hold_button(self, parent, text, action):
        button = ttk.Button(parent, text=text, width=4)
        def press(event):
            self.stop_hold(False)
            button.grab_set()
            self.held_button = button
            action()
            self.request(True)
            self.hold_id = self.root.after(250, repeat)
            return 'break'
        def repeat():
            self.hold_id = None
            action()
            self.request(True)
            self.hold_id = self.root.after(90, repeat)
        def release(event):
            self.stop_hold(True)
            return 'break'
        button.bind('<ButtonPress-1>', press)
        button.bind('<ButtonRelease-1>', release)
        return button

    def stop_hold(self, render):
        if self.hold_id is not None:
            self.root.after_cancel(self.hold_id)
            self.hold_id = None
        button = getattr(self, 'held_button', None)
        if button is not None:
            if button.grab_current() == button:
                button.grab_release()
            self.held_button = None
            if render:
                self.request(False)

    def focus_out(self, event):
        # Ignore focus changes between child widgets in this window.
        if event.widget == self.root and self.root.focus_displayof() is None:
            self.stop_hold(True)

    def orbit(self, x, y):
        self.camera.orbit(math.radians(x*2), math.radians(-y*2))

    def camera_pan(self, x, y):
        self.camera.pan(x, y)

    def select_camera(self, event=None):
        self.index = self.combo.current()
        self.reset()

    def reset(self):
        self.stop_hold(False)
        self.camera.reset(self.views[self.index], self.renderer.xyz)
        self.request(False)

    def request(self, moving):
        if self.closed:
            return
        scale = self.preview_scale if moving and self.fast_preview.get() else 1.0
        # Coalesce input while rendering: only keep the latest requested pose.
        self.pending = (self.camera.view(scale), bool(self.splatting.get()),
                        (self.camera.width, self.camera.height))
        self.start_render()

    def start_render(self):
        if self.future is not None or self.pending is None or self.closed:
            return
        view, mode, display_size = self.pending
        self.pending = None
        self.status.set('Rendering...')
        def work():
            start = time.perf_counter()
            result = self.renderer.render(view, mode)
            return result, mode, display_size, time.perf_counter()-start
        self.future = self.executor.submit(work)

    def poll(self):
        if self.closed:
            return
        if self.future is not None and self.future.done():
            future = self.future
            self.future = None
            try:
                array, mode, size, seconds = future.result()
                image = Image.fromarray(array)
                if image.size != size:
                    image = image.resize(size, Image.Resampling.BILINEAR if mode else Image.Resampling.NEAREST)
                self.photo = ImageTk.PhotoImage(image)
                self.canvas.configure(image=self.photo)
                h, w = array.shape[:2]
                self.status.set(f'{"Splatting" if mode else "Points"} | {w} x {h} | {seconds:.2f} s/frame')
            except Exception as error:
                self.stop_hold(False)
                self.pending = None
                self.status.set('Render failed: '+str(error))
                messagebox.showerror('Render failed', str(error), parent=self.root)
            self.start_render()
        self.poll_id = self.root.after(30, self.poll)

    def close(self):
        self.closed = True
        self.stop_hold(False)
        if self.poll_id is not None:
            self.root.after_cancel(self.poll_id)
        self.executor.shutdown(wait=False, cancel_futures=True)
        self.root.destroy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, default=ROOT/'output/3dgs_train/gaussians_trained.npz')
    parser.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto')
    parser.add_argument('--preview-scale', type=float, default=0.5)
    args = parser.parse_args()
    if not 0 < args.preview_scale <= 1:
        parser.error('--preview-scale must be in (0, 1]')
    device = torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA is unavailable in this PyTorch installation')
    if not args.model.is_file():
        parser.error(f'Model not found: {args.model}')
    if device.type == 'cpu':
        torch.set_num_threads(min(4, torch.get_num_threads()))
    model, views = load_model(args.model, device)
    renderer = Renderer(model)
    print(f'Device: {device}; Gaussians: {len(model)}; SH degree: {model.active_sh_degree}', flush=True)
    root = tk.Tk()
    Viewer(root, renderer, views, len(views)//2, args.preview_scale)
    root.mainloop()


if __name__ == '__main__':
    main()
