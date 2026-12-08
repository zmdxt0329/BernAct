"""Fixed-frame official10-channel rendering for V04 pretrained trunks.

World points use fixed scene bounds, and local crops use fixed grid centers.
The official CUDA point renderer is imported only for a nonempty render. This
integration preserves fixed per-region crops, independent of demonstration
targets and official predicted waypoint crop centers.
"""

import importlib
import math
import sys

import torch

from bernact_paths import UPSTREAM
from .adapter import box_descriptors, grid_boxes


CHANNEL_ORDER = [
    "x",
    "y",
    "z",
    "red",
    "green",
    "blue",
    "depth",
    "view_index",
    "pixel_row",
    "pixel_column",
]
OFFICIAL_BACKEND_ID = "point_renderer.RVTBoxRenderer:367995a:three_views"


def _tensor(value, name):
    try:
        return torch.as_tensor(value).detach().cpu()
    except (TypeError, ValueError, RuntimeError) as exc:
        raise ValueError(f"{name} must be a numeric tensor/array") from exc


def _float_tensor(value, name):
    value = _tensor(value, name)
    if value.is_complex() or value.dtype == torch.bool:
        raise ValueError(f"{name} must contain real numbers")
    return value.to(dtype=torch.float32)


def _rgb_features(rgb, encoding):
    rgb = _tensor(rgb, "rgb")
    if rgb.ndim < 2 or rgb.shape[-1] != 3:
        raise ValueError("rgb must have a final dimension of three channels")
    if encoding == "uint8":
        if rgb.dtype != torch.uint8:
            raise ValueError(
                "uint8 RGB requires uint8 input; floating RGB needs an explicit encoding"
            )
        return rgb.float().div(127.5).sub(1)
    if encoding not in ("zero_one", "minus_one_one"):
        raise ValueError("rgb_encoding must be uint8, zero_one, or minus_one_one")
    if not rgb.is_floating_point():
        raise ValueError("zero_one/minus_one_one RGB requires floating-point input")
    rgb = rgb.float()
    lower = 0 if encoding == "zero_one" else -1
    if not torch.isfinite(rgb).all() or torch.any((rgb < lower) | (rgb > 1)):
        raise ValueError(f"RGB values must be finite and within [{lower}, 1]")
    return rgb.mul(2).sub(1) if encoding == "zero_one" else rgb


@torch.no_grad()
def rgbd_to_point_cloud(cameras, *, rgb_encoding="uint8"):
    """Backproject a camera list to CPU world XYZ and RGB in [-1,1].

    Depth is camera-Z in meters. Integer pixel coordinates (column, row) are
    backprojected through intrinsics, then camera_to_world is applied.
    Nonpositive or nonfinite depths are omitted. No targets are consulted.
    """
    if not isinstance(cameras, (list, tuple)) or not cameras:
        raise ValueError("cameras must be a nonempty list of RGB-D camera dictionaries")
    points, colors = [], []
    for camera in cameras:
        required = {"rgb", "depth", "intrinsics", "camera_to_world", "depth_units"}
        if not isinstance(camera, dict) or not required.issubset(camera):
            raise ValueError(
                "Each camera requires rgb, depth, intrinsics, camera_to_world, and depth_units"
            )
        if camera["depth_units"] != "meters":
            raise ValueError("RGB-D depth_units must explicitly be 'meters'")
        rgb = _rgb_features(camera["rgb"], rgb_encoding)
        depth = _float_tensor(camera["depth"], "depth")
        intrinsics = _float_tensor(camera["intrinsics"], "intrinsics")
        transform = _float_tensor(camera["camera_to_world"], "camera_to_world")
        if depth.ndim != 2 or min(depth.shape) <= 0 or rgb.shape != (*depth.shape, 3):
            raise ValueError("Camera rgb/depth must have matching [H,W,3]/[H,W] shapes")
        if (
            intrinsics.shape != (3, 3)
            or not torch.isfinite(intrinsics).all()
            or not torch.allclose(intrinsics[2], torch.tensor([0.0, 0.0, 1.0]))
            # PyRep's original camera convention uses negative focal lengths.
            # Preserve their signs; K^-1 below handles either convention.
            or intrinsics[0, 0] == 0
            or intrinsics[1, 1] == 0
            or torch.abs(torch.linalg.det(intrinsics)) <= 1e-12
        ):
            raise ValueError(
                "intrinsics must be a finite invertible pinhole camera matrix"
            )
        if (
            transform.shape != (4, 4)
            or not torch.isfinite(transform).all()
            or not torch.allclose(transform[3], torch.tensor([0.0, 0.0, 0.0, 1.0]))
            or not torch.allclose(
                transform[:3, :3].T @ transform[:3, :3],
                torch.eye(3),
                atol=1e-4,
                rtol=1e-4,
            )
            or not torch.isclose(
                torch.linalg.det(transform[:3, :3]),
                torch.tensor(1.0),
                atol=1e-4,
                rtol=1e-4,
            )
        ):
            raise ValueError("camera_to_world must be a finite rigid 4x4 camera pose")
        valid = torch.isfinite(depth) & (depth > 0)
        row, column = torch.where(valid)
        pixels = torch.stack(
            (column.float(), row.float(), torch.ones_like(row).float()), dim=-1
        )
        camera_points = (pixels @ torch.linalg.inv(intrinsics).T) * depth[
            valid
        ].unsqueeze(-1)
        points.append(camera_points @ transform[:3, :3].T + transform[:3, 3])
        colors.append(rgb[valid])
    return torch.cat(points, dim=0).contiguous(), torch.cat(colors, dim=0).contiguous()


class ObservationRenderer:
    """Render global and fixed-region observations with one shared contract.

    An injected backend has the official callable signature
    ``backend(pc, feat, fix_cam=True) -> [V,S,S,7]``. It may use CPU for focused
    checks; its backend_id is recorded separately from the official algorithm.
    """

    def __init__(self, domain_config, vision_config, device="cuda:0", backend=None):
        if not isinstance(domain_config, dict) or not isinstance(vision_config, dict):
            raise ValueError("domain_config and vision_config must be dictionaries")
        required = {"lo", "hi", "grid", "crop_context", "zoom", "resolution"}
        if not required.issubset(domain_config):
            raise ValueError(
                "domain configuration requires lo/hi/grid/crop_context/zoom/resolution"
            )
        lower = _float_tensor(domain_config["lo"], "domain.lo")
        upper = _float_tensor(domain_config["hi"], "domain.hi")
        if (
            lower.shape != (3,)
            or upper.shape != (3,)
            or not torch.equal(lower, torch.full((3,), -1.0))
            or not torch.equal(upper, torch.ones(3))
        ):
            raise ValueError("V04 rendering requires the normalized domain [-1,1]^3")
        grid = domain_config["grid"]
        if (
            not isinstance(grid, (list, tuple))
            or len(grid) != 3
            or any(
                isinstance(v, bool) or not isinstance(v, int) or v <= 0 for v in grid
            )
        ):
            raise ValueError("domain.grid must contain three positive integers")
        resolution = domain_config["resolution"]
        if (
            isinstance(resolution, bool)
            or not isinstance(resolution, int)
            or resolution <= 0
        ):
            raise ValueError("domain.resolution must be a positive integer")
        if (
            vision_config.get("views") != 3
            or vision_config.get("input_channels") not in (7, 10)
            or vision_config.get("image_size") != resolution
        ):
            raise ValueError(
                "Rendering requires three views,10 channels, and resolution == vision.image_size"
            )
        # Seven-channel legacy CPU tests retain their original rendering
        # contract. All V04 production configs explicitly select10 channels.
        self.official10 = vision_config.get("input_channels") == 10
        try:
            context, zoom = (
                float(domain_config["crop_context"]),
                float(domain_config["zoom"]),
            )
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "crop_context and zoom must be finite positive numbers"
            ) from exc
        if (
            isinstance(domain_config["crop_context"], bool)
            or isinstance(domain_config["zoom"], bool)
            or not math.isfinite(context)
            or context < 1
            or not math.isfinite(zoom)
            or zoom <= 0
        ):
            raise ValueError(
                "crop_context must be >= 1 and zoom must be finite and positive"
            )
        region_lower, region_upper = grid_boxes(
            tuple(grid), lower.numpy(), upper.numpy()
        )
        self.boxes = box_descriptors(region_lower, region_upper).cpu()
        self._centers = self.boxes[:, :3]
        self._crop_widths = self.boxes[:, 3:].amax(dim=-1) * context
        if not all(
            math.isclose(zoom, 2 / float(width), rel_tol=1e-6, abs_tol=1e-6)
            for width in self._crop_widths
        ):
            raise ValueError(
                "domain.zoom must equal 2/(max region edge * crop_context)"
            )
        try:
            self.device = torch.device(device)
        except (TypeError, RuntimeError, ValueError) as exc:
            raise ValueError("Invalid rendering device") from exc
        if self.device.type not in ("cpu", "cuda"):
            raise ValueError("Rendering device must be CPU or CUDA")
        if self.device.type == "cuda" and self.device.index is None:
            self.device = torch.device("cuda:0")
        if backend is not None and not callable(backend):
            raise ValueError("backend must be callable")
        backend_id = (
            OFFICIAL_BACKEND_ID
            if backend is None
            else getattr(backend, "backend_id", "injected")
        )
        if not isinstance(backend_id, str) or not backend_id:
            raise ValueError("backend.backend_id must be a nonempty string")
        self._backend = backend
        self.resolution, self.zoom = resolution, zoom
        self.pixel_loc = torch.zeros(3, 3, resolution, resolution, device=self.device)
        self.pixel_loc[:, 0] = torch.linspace(-1, 1, 3, device=self.device)[
            :, None, None
        ]
        self.pixel_loc[:, 1] = torch.linspace(-1, 1, resolution, device=self.device)[
            None, :, None
        ]
        self.pixel_loc[:, 2] = torch.linspace(-1, 1, resolution, device=self.device)[
            None, None, :
        ]
        self.signature = {
            "version": "v04_rvt2_official10_fixed_region_1"
            if self.official10
            else "v04_fixed_region_rendering_1",
            "backend_id": backend_id,
            "domain": {
                "lo": lower.tolist(),
                "hi": upper.tolist(),
                "grid": list(grid),
                "crop_context": context,
                "zoom": zoom,
                "resolution": resolution,
            },
            "vision": {
                "views": 3,
                "input_channels": 10 if self.official10 else 7,
                "image_size": resolution,
            },
            "channel_order": list(CHANNEL_ORDER)
            if self.official10
            else ["red", "green", "blue", "x", "y", "z", "depth"],
            "view_order": ["top", "front", "right"],
            "region_order": "x_slow_z_fast",
            "world_normalization": "scene_bounds_center_longest_side",
            "rgb_range": [0.0, 1.0] if self.official10 else [-1.0, 1.0],
            "correspondence_normalization": "crop_pc_div_max_abs"
            if self.official10
            else "none",
            "depth": "per_view_valid_mean_centered",
            "background": {"features": 0.0, "depth": -1.0},
            "renderer": {
                "orthographic": True,
                "radius": 0.012,
                "antialiasing_factor": 1,
                "normalize_output": True,
            },
        }

    def _get_backend(self):
        if self._backend is None:
            if self.device.type != "cuda":
                raise ValueError("The official point renderer requires a CUDA device")
            try:
                module = importlib.import_module("point_renderer.rvt_renderer")
            except ModuleNotFoundError:
                upstream = UPSTREAM / "RVT" / "rvt"
                for source in (upstream, upstream / "libs" / "point-renderer"):
                    if source.is_dir() and str(source) not in sys.path:
                        sys.path.insert(0, str(source))
                try:
                    module = importlib.import_module("point_renderer.rvt_renderer")
                except ImportError as exc:
                    raise RuntimeError(
                        "Official rendering requires RVT's point_renderer package and its compiled CUDA extension"
                    ) from exc
            self._backend = module.RVTBoxRenderer(
                img_size=(self.resolution, self.resolution),
                device=str(self.device),
                radius=0.012,
                default_color=0.0,
                default_depth=-1.0,
                antialiasing_factor=1,
                pers=False,
                normalize_output=True,
                with_depth=True,
                three_views=True,
                no_down=False,
            )
        return self._backend

    def _render_points(self, points, rgb):
        if len(points) == 0:
            images = torch.zeros(
                (3, 7, self.resolution, self.resolution),
                dtype=torch.float32,
                device=self.device,
            )
            images[:, 6].fill_(-1)
            return (
                torch.cat((images, self.pixel_loc), dim=1)
                if self.official10
                else images
            )
        points = points.to(device=self.device, dtype=torch.float32).contiguous()
        rgb = rgb.to(device=self.device, dtype=torch.float32)
        if self.official10:
            # Geometry uses the FIXED crop coordinates. Only the XYZ feature
            # channels use official norm_corr; the geometry/crop is not moved.
            denominator = points.abs().max().clamp_min(torch.finfo(torch.float32).eps)
            features = torch.cat(
                (points / denominator, (rgb + 1) / 2), dim=-1
            ).contiguous()
        else:
            features = torch.cat((rgb, points), dim=-1).contiguous()
        with torch.autocast(device_type=self.device.type, enabled=False):
            images = self._get_backend()(points, features, fix_cam=True)
        expected = (3, self.resolution, self.resolution, 7)
        if (
            not isinstance(images, torch.Tensor)
            or tuple(images.shape) != expected
            or images.dtype != torch.float32
            or images.device != points.device
            or not torch.isfinite(images).all()
        ):
            raise ValueError(
                f"Rendering backend must return finite float32 {expected} images on {points.device}"
            )
        images = images.permute(0, 3, 1, 2).contiguous()
        return torch.cat((images, self.pixel_loc), dim=1) if self.official10 else images

    @torch.no_grad()
    def render(self, points_world, rgb, scene_bounds, *, rgb_encoding="uint8"):
        """Render world XYZ/RGB using fixed workspace bounds and fixed crops."""
        points = _float_tensor(points_world, "points_world")
        colors = _rgb_features(rgb, rgb_encoding)
        bounds = _float_tensor(scene_bounds, "scene_bounds")
        if bounds.shape not in ((6,), (2, 3)):
            raise ValueError("scene_bounds must have shape [6] or [2,3]")
        bounds = bounds.reshape(2, 3)
        if not torch.isfinite(bounds).all() or torch.any(bounds[1] <= bounds[0]):
            raise ValueError(
                "scene_bounds must be finite with strictly positive widths"
            )
        if (
            points.ndim != 2
            or points.shape[-1] != 3
            or colors.shape != points.shape
            or not torch.isfinite(points).all()
        ):
            raise ValueError(
                "points_world and rgb require matching finite [N,3] arrays"
            )
        mask = ((points >= bounds[0]) & (points <= bounds[1])).all(dim=-1)
        points, colors = points[mask], colors[mask]
        points = (points - bounds.mean(dim=0)) * (2 / (bounds[1] - bounds[0]).max())
        global_images = self._render_points(points, colors)
        local_images = []
        for center, width in zip(self._centers, self._crop_widths):
            mask = (torch.abs(points - center) <= width / 2).all(dim=-1)
            local_images.append(
                self._render_points((points[mask] - center) * self.zoom, colors[mask])
            )
        return {
            "global_images": global_images,
            "local_images": torch.stack(local_images),
            "render_config": self.signature,
            "scene_bounds": bounds.flatten().clone(),
        }

    @torch.no_grad()
    def render_rgbd(self, cameras, scene_bounds, *, rgb_encoding="uint8"):
        points, colors = rgbd_to_point_cloud(cameras, rgb_encoding=rgb_encoding)
        return self.render(points, colors, scene_bounds, rgb_encoding="minus_one_one")

    def render_sample(self, sample):
        """Render either world points/RGB or calibrated RGB-D camera inputs."""
        if not isinstance(sample, dict) or "scene_bounds" not in sample:
            raise ValueError("A raw observation sample requires scene_bounds")
        has_points = "points_world" in sample or "rgb" in sample
        has_cameras = "cameras" in sample
        if has_points == has_cameras:
            raise ValueError("Provide exactly one of points_world+rgb or cameras")
        encoding = sample.get("rgb_encoding", "uint8")
        if has_cameras:
            return self.render_rgbd(
                sample["cameras"], sample["scene_bounds"], rgb_encoding=encoding
            )
        if "points_world" not in sample or "rgb" not in sample:
            raise ValueError(
                "Point-cloud observations require both points_world and rgb"
            )
        return self.render(
            sample["points_world"],
            sample["rgb"],
            sample["scene_bounds"],
            rgb_encoding=encoding,
        )


class LocalObservationRenderer(ObservationRenderer):
    """Official global/4x observations, then independent region crops.

    Input points are already normalized with fixed scene bounds; colors are
    [-1,1]. The official second stage reprojects the *whole* transformed cloud.
    Fine regions crop the original normalized cloud, retaining context even
    beyond the large local cube. Nothing reads an expert target.
    """

    def __init__(self, domain_config, vision_config, device="cuda:0", backend=None):
        super().__init__(domain_config, vision_config, device, backend)
        if tuple(domain_config["grid"]) != (3, 3, 3) or not self.official10:
            raise ValueError("V04 requires 27 local roots and official10 views")
        self.local_scale = float(domain_config.get("local_scale", 4.0))
        if self.local_scale != 4.0:
            raise ValueError("V04 frozen official local stage requires scale4")
        self.context = float(domain_config["crop_context"])
        self.signature.update(
            version="v04_predicted_center_local27_official10_1",
            local_scale=self.local_scale,
            region_definition="fixed27_inside_predicted_4x_local",
            large_cloud="official_whole_scene_reprojection",
            fine_cloud="original_cloud_region_context",
            fine_overall_zoom=self.local_scale * self.zoom,
        )

    @staticmethod
    def _cloud(points, colors):
        points = torch.as_tensor(points).detach().float()
        colors = torch.as_tensor(colors).detach().float()
        if (
            points.ndim != 2
            or points.shape[-1] != 3
            or colors.shape != points.shape
            or not torch.isfinite(points).all()
            or not torch.isfinite(colors).all()
            or bool((colors.abs() > 1.00001).any())
        ):
            raise ValueError("Expected finite normalized XYZ and RGB[-1,1] [N,3]")
        return points, colors

    @torch.no_grad()
    def render_global(self, points, colors):
        points, colors = self._cloud(points, colors)
        return self._render_points(points, colors)

    @torch.no_grad()
    def render_large(self, points, colors, centers):
        centers = torch.as_tensor(centers).detach().float()
        if centers.shape != (len(points), 3) or len(colors) != len(points):
            raise ValueError("Large-local centers must be [batch,3]")
        images = []
        for pc, rgb, center in zip(points, colors, centers):
            pc, rgb = self._cloud(pc, rgb)
            images.append(
                self._render_points((pc - center.to(pc.device)) * self.local_scale, rgb)
            )
        return torch.stack(images)

    @torch.no_grad()
    def render_region(self, points, colors, center, box_local):
        points, colors = self._cloud(points, colors)
        center = torch.as_tensor(center, device=points.device).detach().float()
        box = torch.as_tensor(box_local, device=points.device).detach().float()
        if center.shape != (3,) or box.shape != (6,) or bool((box[3:] <= 0).any()):
            raise ValueError("Expected predicted center[3] and local region box[6]")
        crop_center = center + box[:3] / self.local_scale
        crop_width = box[3:].amax() * self.context / self.local_scale
        mask = ((points - crop_center).abs() <= crop_width / 2).all(-1)
        return self._render_points(
            (points[mask] - crop_center) * (2 / crop_width), colors[mask]
        )

    @torch.no_grad()
    def render_regions(self, points, colors, centers, region_indices=None):
        centers = torch.as_tensor(centers).detach()
        if centers.shape != (len(points), 3) or len(colors) != len(points):
            raise ValueError("Fine centers must be [batch,3]")
        indices = (
            list(range(len(self.boxes)))
            if region_indices is None
            else list(region_indices)
        )
        if not indices or any(
            int(i) != i or not 0 <= int(i) < len(self.boxes) for i in indices
        ):
            raise ValueError("Region indices must select nonempty original27 roots")
        return torch.stack(
            [
                torch.stack(
                    [
                        self.render_region(pc, rgb, center, self.boxes[int(i)])
                        for i in indices
                    ]
                )
                for pc, rgb, center in zip(points, colors, centers)
            ]
        )

    def global_boxes(self, centers):
        centers = torch.as_tensor(centers)
        if centers.ndim != 2 or centers.shape[-1] != 3:
            raise ValueError("Predicted centers must be [batch,3]")
        boxes = self.boxes.to(centers)
        return torch.cat(
            (
                centers[:, None] + boxes[None, :, :3] / self.local_scale,
                (boxes[None, :, 3:] / self.local_scale).expand(len(centers), -1, -1),
            ),
            -1,
        )

    @torch.no_grad()
    def heatmap_to_center(self, maps):
        if (
            maps.ndim != 4
            or tuple(maps.shape[1:]) != (3, self.resolution, self.resolution)
            or not torch.isfinite(maps).all()
        ):
            raise ValueError("Global heatmaps require finite [B,3,S,S]")
        backend = self._get_backend()
        points = [
            backend.get_max_3d_frm_hm_cube(
                item[None].to(device=self.device, dtype=torch.float32).contiguous(),
                fix_cam=True,
            ).reshape(-1, 3)[0]
            for item in maps
        ]
        return torch.stack(points)
