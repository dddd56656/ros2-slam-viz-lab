"""Log-Odds Occupancy Grid Mapping with Bresenham ray-casting and Nav2 export.

Strictly performs mapping from sensor rays and robot poses WITHOUT peeking at the
ground-truth occupancy map. Ground truth is used ONLY after mapping for IoU,
Precision, and Recall evaluation.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from .world import (
    LidarScan,
    LidarSimulator,
    OccupancyGrid,
    Pose2D,
    World2D,
    sample_trajectory_along_waypoints,
)


def bresenham_line(x0: int, y0: int, x1: int, y1: int) -> List[Tuple[int, int]]:
    """Classic integer Bresenham line rasterizer covering all 8 octants.

    Returns ordered grid coordinates inclusive of (x0, y0) and (x1, y1).
    """
    points: List[Tuple[int, int]] = []
    dx = abs(x1 - x0)
    dy = abs(y1 - y0)
    sx = 1 if x1 >= x0 else -1
    sy = 1 if y1 >= y0 else -1
    x, y = x0, y0

    if dx >= dy:
        err = dx // 2
        while x != x1:
            points.append((x, y))
            err -= dy
            if err < 0:
                y += sy
                err += dx
            x += sx
    else:
        err = dy // 2
        while y != y1:
            points.append((x, y))
            err -= dx
            if err < 0:
                x += sx
                err += dy
            y += sy
    points.append((x1, y1))
    return points


def _log_odds_to_prob(log_odds: float) -> float:
    if log_odds >= 20.0:
        return 1.0
    if log_odds <= -20.0:
        return 0.0
    return 1.0 / (1.0 + math.exp(-log_odds))


def _rle_encode_ints(values: Sequence[int]) -> List[int]:
    """Compact [val, count, val, count, ...] encoding for viewer JSON."""
    if not values:
        return []
    out: List[int] = []
    cur = values[0]
    cnt = 1
    for v in values[1:]:
        if v == cur:
            cnt += 1
        else:
            out.append(cur)
            out.append(cnt)
            cur = v
            cnt = 1
    out.append(cur)
    out.append(cnt)
    return out


@dataclass
class MapEvalMetrics:
    """Quantitative map accuracy metrics against ground-truth occupancy."""

    occ_iou: float
    occ_precision: float
    occ_recall: float
    occ_f1: float
    tol_iou: float
    tol_precision: float
    tol_recall: float
    free_iou: float
    coverage: float
    tp: int
    fp: int
    fn: int
    observed_cells: int
    total_cells: int

    def to_dict(self) -> Dict[str, object]:
        return {
            "occ_iou": round(self.occ_iou, 4),
            "occ_precision": round(self.occ_precision, 4),
            "occ_recall": round(self.occ_recall, 4),
            "occ_f1": round(self.occ_f1, 4),
            "tol_iou": round(self.tol_iou, 4),
            "tol_precision": round(self.tol_precision, 4),
            "tol_recall": round(self.tol_recall, 4),
            "free_iou": round(self.free_iou, 4),
            "coverage": round(self.coverage, 4),
            "tp": self.tp,
            "fp": self.fp,
            "fn": self.fn,
            "observed_cells": self.observed_cells,
            "total_cells": self.total_cells,
        }


class LogOddsMap:
    """Bounded Log-Odds Occupancy Grid updated via Bresenham inverse sensor model."""

    def __init__(
        self,
        width_m: float,
        height_m: float,
        resolution: float = 0.10,
        origin_x: Optional[float] = None,
        origin_y: Optional[float] = None,
        l_occ: float = 0.78,
        l_free: float = -0.50,
        l_min: float = -4.0,
        l_max: float = 4.0,
    ) -> None:
        self.resolution = resolution
        self.width = int(math.ceil(width_m / resolution - 1e-9))
        self.height = int(math.ceil(height_m / resolution - 1e-9))
        self.origin_x = -0.5 * width_m if origin_x is None else origin_x
        self.origin_y = -0.5 * height_m if origin_y is None else origin_y
        self.l_occ = l_occ
        self.l_free = l_free
        self.l_min = l_min
        self.l_max = l_max

        n = self.width * self.height
        self.log_odds: List[float] = [0.0] * n
        self.observed: bytearray = bytearray(n)
        self.updates_count: int = 0
        self.rays_cast: int = 0

    def in_bounds(self, gx: int, gy: int) -> bool:
        return 0 <= gx < self.width and 0 <= gy < self.height

    def world_to_grid(self, x: float, y: float) -> Tuple[int, int]:
        gx = int(math.floor((x - self.origin_x) / self.resolution))
        gy = int(math.floor((y - self.origin_y) / self.resolution))
        return gx, gy

    def update_ray(self, sx: int, sy: int, ex: int, ey: int, is_hit: bool) -> None:
        """Apply inverse sensor model along a single integer Bresenham ray."""
        line = bresenham_line(sx, sy, ex, ey)
        free_cells = line[:-1] if is_hit else line
        w = self.width
        h = self.height
        l_free = self.l_free
        l_occ = self.l_occ
        l_min = self.l_min
        l_max = self.l_max
        lo = self.log_odds
        obs = self.observed

        for cx, cy in free_cells:
            if 0 <= cx < w and 0 <= cy < h:
                idx = cy * w + cx
                val = lo[idx] + l_free
                if val < l_min:
                    val = l_min
                lo[idx] = val
                obs[idx] = 1

        if is_hit and 0 <= ex < w and 0 <= ey < h:
            idx = ey * w + ex
            val = lo[idx] + l_occ
            if val > l_max:
                val = l_max
            lo[idx] = val
            obs[idx] = 1

        self.rays_cast += 1

    def update_scan(self, pose: Pose2D, scan: LidarScan) -> List[Tuple[float, float]]:
        """Integrate a 2D LiDAR scan from `pose` into log-odds grid.

        Returns list of world-space hit endpoints for visualization.
        """
        sx, sy = self.world_to_grid(pose.x, pose.y)
        endpoints: List[Tuple[float, float]] = []

        for rel_angle, r, valid in zip(scan.angles, scan.ranges, scan.valid_mask):
            ray_angle = pose.yaw + rel_angle
            dist = r if valid else scan.max_range
            hx = pose.x + dist * math.cos(ray_angle)
            hy = pose.y + dist * math.sin(ray_angle)
            ex, ey = self.world_to_grid(hx, hy)
            self.update_ray(sx, sy, ex, ey, is_hit=valid)
            if valid:
                endpoints.append((hx, hy))

        self.updates_count += 1
        return endpoints

    def to_occupancy_grid(
        self,
        occ_thresh: float = 0.65,
        free_thresh: float = 0.25,
    ) -> OccupancyGrid:
        """Convert log-odds map into Nav2 trinary OccupancyGrid (-1/0/100)."""
        n = self.width * self.height
        data = [-1] * n
        lo = self.log_odds
        obs = self.observed
        for i in range(n):
            if not obs[i]:
                continue
            p = _log_odds_to_prob(lo[i])
            if p >= occ_thresh:
                data[i] = 100
            elif p <= free_thresh:
                data[i] = 0
        return OccupancyGrid(
            data=data,
            width=self.width,
            height=self.height,
            resolution=self.resolution,
            origin_x=self.origin_x,
            origin_y=self.origin_y,
        )

    def to_pgm_values(
        self,
        occ_thresh: float = 0.65,
        free_thresh: float = 0.25,
    ) -> List[int]:
        """Return PGM grayscale values flipped top-to-bottom (row 0 = max_y)."""
        grid = self.to_occupancy_grid(occ_thresh=occ_thresh, free_thresh=free_thresh)
        w, h = grid.width, grid.height
        out = [205] * (w * h)
        for gy in range(h):
            src_row = (h - 1 - gy) * w
            dst_row = gy * w
            for gx in range(w):
                cell = grid.data[src_row + gx]
                if cell == 100:
                    out[dst_row + gx] = 0
                elif cell == 0:
                    out[dst_row + gx] = 254
                else:
                    out[dst_row + gx] = 205
        return out

    def export_pgm_yaml(
        self,
        output_prefix: str | Path,
        fmt: str = "P5",
        occ_thresh: float = 0.65,
        free_thresh: float = 0.25,
    ) -> Dict[str, str]:
        """Export genuine Nav2 map_server compatible `.pgm` (P5 or P2) and `.yaml`."""
        fmt_upper = fmt.upper()
        if fmt_upper not in ("P5", "P2"):
            raise ValueError(f"Unsupported PGM format '{fmt}'. Expected 'P5' or 'P2'.")

        prefix = Path(output_prefix)
        prefix.parent.mkdir(parents=True, exist_ok=True)
        pgm_path = prefix.with_suffix(".pgm")
        yaml_path = prefix.with_suffix(".yaml")

        vals = self.to_pgm_values(occ_thresh=occ_thresh, free_thresh=free_thresh)
        w, h = self.width, self.height

        if fmt_upper == "P5":
            header = f"P5\n# Created by ros2-slam-viz-lab\n{w} {h}\n255\n".encode("ascii")
            pgm_path.write_bytes(header + bytes(vals))
        else:
            lines = [
                "P2",
                "# Created by ros2-slam-viz-lab",
                f"{w} {h}",
                "255",
            ]
            for gy in range(h):
                row = vals[gy * w : (gy + 1) * w]
                lines.append(" ".join(str(v) for v in row))
            pgm_path.write_text("\n".join(lines) + "\n", encoding="ascii")

        yaml_text = (
            f"image: {pgm_path.name}\n"
            f"mode: trinary\n"
            f"resolution: {self.resolution:.4f}\n"
            f"origin: [{self.origin_x:.4f}, {self.origin_y:.4f}, 0.0]\n"
            f"negate: 0\n"
            f"occupied_thresh: {occ_thresh:.2f}\n"
            f"free_thresh: {free_thresh:.2f}\n"
        )
        yaml_path.write_text(yaml_text, encoding="utf-8")
        return {"pgm": str(pgm_path), "yaml": str(yaml_path), "format": fmt_upper}


def parse_pgm(path: str | Path) -> Tuple[str, int, int, int, List[int]]:
    """Parse a P2 (ASCII) or P5 (binary) PGM file and validate its header/payload."""
    raw = Path(path).read_bytes()
    tokens: List[bytes] = []
    pos = 0
    n = len(raw)

    while len(tokens) < 4 and pos < n:
        ch = raw[pos : pos + 1]
        if ch in (b" ", b"\t", b"\r", b"\n"):
            pos += 1
            continue
        if ch == b"#":
            nl = raw.find(b"\n", pos)
            pos = n if nl == -1 else nl + 1
            continue
        start = pos
        while pos < n and raw[pos : pos + 1] not in (b" ", b"\t", b"\r", b"\n", b"#"):
            pos += 1
        tokens.append(raw[start:pos])

    if len(tokens) < 4:
        raise ValueError("Invalid PGM header: fewer than 4 header tokens")

    magic = tokens[0].decode("ascii")
    width = int(tokens[1].decode("ascii"))
    height = int(tokens[2].decode("ascii"))
    maxval = int(tokens[3].decode("ascii"))
    if magic not in ("P2", "P5"):
        raise ValueError(f"Unsupported PGM magic: {magic}")
    if width <= 0 or height <= 0 or maxval <= 0 or maxval > 255:
        raise ValueError(f"Invalid PGM dimensions/maxval: {width}x{height} max={maxval}")

    if magic == "P5":
        # Per Netpbm spec, a single whitespace byte separates header from binary pixels.
        if pos < n and raw[pos : pos + 1] in (b" ", b"\t", b"\r", b"\n"):
            pos += 1
        payload = list(raw[pos:])
        if len(payload) != width * height:
            raise ValueError(f"P5 payload length {len(payload)} != {width * height}")
        return magic, width, height, maxval, payload

    text = raw[pos:].decode("ascii")
    vals = [int(tok) for tok in text.split()]
    if len(vals) != width * height:
        raise ValueError(f"P2 payload length {len(vals)} != {width * height}")
    return magic, width, height, maxval, vals


def parse_map_yaml(path: str | Path) -> Dict[str, object]:
    """Minimal pure-stdlib parser for Nav2 map_server YAML files."""
    out: Dict[str, object] = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or ":" not in stripped:
            continue
        k, v = stripped.split(":", 1)
        key = k.strip()
        val = v.strip()
        if val.startswith("[") and val.endswith("]"):
            out[key] = [float(item.strip()) for item in val[1:-1].split(",") if item.strip()]
        else:
            try:
                out[key] = int(val)
            except ValueError:
                try:
                    out[key] = float(val)
                except ValueError:
                    out[key] = val.strip('"').strip("'")
    return out


def _has_occupied_neighbor(grid: OccupancyGrid, gx: int, gy: int, radius: int = 1) -> bool:
    w, h = grid.width, grid.height
    data = grid.data
    x0 = max(0, gx - radius)
    x1 = min(w - 1, gx + radius)
    y0 = max(0, gy - radius)
    y1 = min(h - 1, gy + radius)
    for y in range(y0, y1 + 1):
        row_off = y * w
        for x in range(x0, x1 + 1):
            if data[row_off + x] >= 50:
                return True
    return False


def evaluate_map(est_grid: OccupancyGrid, gt_grid: OccupancyGrid) -> MapEvalMetrics:
    """Compute exact & 1-cell-tolerance occupied IoU/Precision/Recall and free IoU."""
    if est_grid.width != gt_grid.width or est_grid.height != gt_grid.height:
        raise ValueError("Estimated and ground-truth grids must have matching dimensions.")

    w, h = gt_grid.width, gt_grid.height
    total = w * h
    tp = fp = fn = 0
    free_tp = free_fp = free_fn = 0
    observed = 0
    tol_tp = tol_fp = tol_fn = 0

    for gy in range(h):
        row_off = gy * w
        for gx in range(w):
            idx = row_off + gx
            e = est_grid.data[idx]
            g = gt_grid.data[idx]
            if e != -1:
                observed += 1

            e_occ = e >= 50
            g_occ = g >= 50
            if e_occ and g_occ:
                tp += 1
            elif e_occ and not g_occ:
                fp += 1
            elif not e_occ and g_occ:
                fn += 1

            # 1-cell tolerance handles rasterization aliasing & interior-only wall faces
            if e_occ:
                if _has_occupied_neighbor(gt_grid, gx, gy, radius=1):
                    tol_tp += 1
                else:
                    tol_fp += 1
            if g_occ and not _has_occupied_neighbor(est_grid, gx, gy, radius=1):
                tol_fn += 1

            e_free = e == 0
            g_free = g == 0
            if e_free and g_free:
                free_tp += 1
            elif e_free and not g_free:
                free_fp += 1
            elif not e_free and g_free:
                free_fn += 1

    occ_iou = tp / (tp + fp + fn) if (tp + fp + fn) else 0.0
    occ_precision = tp / (tp + fp) if (tp + fp) else 0.0
    occ_recall = tp / (tp + fn) if (tp + fn) else 0.0
    occ_f1 = (
        2.0 * occ_precision * occ_recall / (occ_precision + occ_recall)
        if (occ_precision + occ_recall)
        else 0.0
    )

    tol_iou = tol_tp / (tol_tp + tol_fp + tol_fn) if (tol_tp + tol_fp + tol_fn) else 0.0
    tol_precision = tol_tp / (tol_tp + tol_fp) if (tol_tp + tol_fp) else 0.0
    tol_recall = tol_tp / (tol_tp + tol_fn) if (tol_tp + tol_fn) else 0.0
    free_iou = free_tp / (free_tp + free_fp + free_fn) if (free_tp + free_fp + free_fn) else 0.0
    coverage = observed / total if total else 0.0

    return MapEvalMetrics(
        occ_iou=occ_iou,
        occ_precision=occ_precision,
        occ_recall=occ_recall,
        occ_f1=occ_f1,
        tol_iou=tol_iou,
        tol_precision=tol_precision,
        tol_recall=tol_recall,
        free_iou=free_iou,
        coverage=coverage,
        tp=tp,
        fp=fp,
        fn=fn,
        observed_cells=observed,
        total_cells=total,
    )


def run_slam_session(
    world: World2D,
    resolution: float = 0.10,
    num_beams: int = 120,
    noise_std: float = 0.02,
    dropout_prob: float = 0.02,
    outlier_prob: float = 0.01,
    seed: int = 42,
    max_frames: int = 38,
    occ_thresh: float = 0.65,
    free_thresh: float = 0.25,
) -> Dict[str, object]:
    """Run full patrol-loop Log-Odds Occupancy Grid Mapping and capture replay frames."""
    poses = sample_trajectory_along_waypoints(world.waypoints, step_dist=0.35, turn_step_rad=0.6)
    lidar = LidarSimulator(
        num_beams=num_beams,
        min_range=0.10,
        max_range=10.0,
        range_noise_std=noise_std,
        dropout_prob=dropout_prob,
        outlier_prob=outlier_prob,
        seed=seed,
    )
    mapper = LogOddsMap(
        width_m=world.width,
        height_m=world.height,
        resolution=resolution,
        origin_x=world.min_x,
        origin_y=world.min_y,
    )
    gt_grid = world.to_occupancy_grid(resolution=resolution, inflation_radius=0.0)

    n_poses = len(poses)
    stride = max(1, int(math.ceil(n_poses / max_frames)))
    frames: List[Dict[str, object]] = []
    trail: List[List[float]] = []

    for step, pose in enumerate(poses):
        scan = lidar.scan(world, pose)
        endpoints = mapper.update_scan(pose, scan)
        trail.append([round(pose.x, 3), round(pose.y, 3)])

        is_last = step == n_poses - 1
        if step % stride == 0 or is_last:
            est_grid = mapper.to_occupancy_grid(occ_thresh=occ_thresh, free_thresh=free_thresh)
            metrics = evaluate_map(est_grid, gt_grid)
            # Subsample rays for smooth SVG overlay
            ray_step = max(1, len(endpoints) // 48)
            rays_viz = [
                [round(hx, 3), round(hy, 3)] for hx, hy in endpoints[::ray_step]
            ]
            frames.append(
                {
                    "step": step,
                    "pose": [round(pose.x, 3), round(pose.y, 3), round(pose.yaw, 4)],
                    "trail": list(trail[:: max(1, len(trail) // 60)]) + [trail[-1]],
                    "rays": rays_viz,
                    "grid_rle": _rle_encode_ints(est_grid.data),
                    "occ_iou": round(metrics.occ_iou, 4),
                    "tol_iou": round(metrics.tol_iou, 4),
                    "occ_precision": round(metrics.occ_precision, 4),
                    "occ_recall": round(metrics.occ_recall, 4),
                    "free_iou": round(metrics.free_iou, 4),
                    "coverage": round(metrics.coverage, 4),
                }
            )

    final_grid = mapper.to_occupancy_grid(occ_thresh=occ_thresh, free_thresh=free_thresh)
    final_metrics = evaluate_map(final_grid, gt_grid)

    return {
        "mapper": mapper,
        "est_grid": final_grid,
        "gt_grid": gt_grid,
        "metrics": final_metrics,
        "num_poses": n_poses,
        "rays_cast": mapper.rays_cast,
        "frames": frames,
        "grid_meta": {
            "width": final_grid.width,
            "height": final_grid.height,
            "resolution": final_grid.resolution,
            "origin_x": final_grid.origin_x,
            "origin_y": final_grid.origin_y,
        },
        "gt_grid_rle": _rle_encode_ints(gt_grid.data),
    }
