"""Continuous 2D indoor worlds and raycast 2D LiDAR simulator.

Zero external dependencies (Python 3.10+ stdlib only). Optional numpy helpers are
provided only for convenience when callers opt in.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import random
from typing import Dict, List, Optional, Sequence, Tuple


def normalize_angle(angle: float) -> float:
    """Wrap angle in radians into (-pi, pi]."""
    wrapped = (angle + math.pi) % (2.0 * math.pi) - math.pi
    if wrapped <= -math.pi:
        wrapped += 2.0 * math.pi
    return wrapped


@dataclass(frozen=True)
class Pose2D:
    """2D planar robot pose (meters, radians)."""

    x: float
    y: float
    yaw: float = 0.0


@dataclass(frozen=True)
class BoxObstacle:
    """Axis-aligned rectangular wall or obstacle."""

    name: str
    cx: float
    cy: float
    sx: float
    sy: float
    is_wall: bool = True

    @property
    def min_x(self) -> float:
        return self.cx - 0.5 * self.sx

    @property
    def max_x(self) -> float:
        return self.cx + 0.5 * self.sx

    @property
    def min_y(self) -> float:
        return self.cy - 0.5 * self.sy

    @property
    def max_y(self) -> float:
        return self.cy + 0.5 * self.sy

    def distance_to_point(self, x: float, y: float) -> float:
        """Signed-free Euclidean distance from (x, y) to box surface (0 if inside)."""
        dx = max(self.min_x - x, 0.0, x - self.max_x)
        dy = max(self.min_y - y, 0.0, y - self.max_y)
        if dx == 0.0 and dy == 0.0:
            return 0.0
        return math.hypot(dx, dy)

    def ray_intersect(self, ox: float, oy: float, dx: float, dy: float) -> Optional[float]:
        """Slab-method ray vs AABB intersection distance t >= 0, or None."""
        tmin = 0.0
        tmax = float("inf")
        for origin, direction, bmin, bmax in (
            (ox, dx, self.min_x, self.max_x),
            (oy, dy, self.min_y, self.max_y),
        ):
            if abs(direction) < 1e-12:
                if origin < bmin or origin > bmax:
                    return None
            else:
                inv_d = 1.0 / direction
                t1 = (bmin - origin) * inv_d
                t2 = (bmax - origin) * inv_d
                if t1 > t2:
                    t1, t2 = t2, t1
                if t1 > tmin:
                    tmin = t1
                if t2 < tmax:
                    tmax = t2
                if tmin > tmax:
                    return None
        return tmin if tmin >= 0.0 else None

    def to_dict(self) -> Dict[str, object]:
        return {
            "name": self.name,
            "cx": round(self.cx, 4),
            "cy": round(self.cy, 4),
            "sx": round(self.sx, 4),
            "sy": round(self.sy, 4),
            "is_wall": self.is_wall,
        }


@dataclass(frozen=True)
class CylinderObstacle:
    """Vertical cylindrical obstacle or inspection beacon."""

    name: str
    cx: float
    cy: float
    radius: float
    label: str = ""
    color_hex: str = ""

    def distance_to_point(self, x: float, y: float) -> float:
        """Euclidean distance from (x, y) to cylinder surface (0 if inside)."""
        return max(0.0, math.hypot(x - self.cx, y - self.cy) - self.radius)

    def ray_intersect(self, ox: float, oy: float, dx: float, dy: float) -> Optional[float]:
        """Ray vs circle intersection distance t >= 0, or None."""
        fx = ox - self.cx
        fy = oy - self.cy
        a = dx * dx + dy * dy
        if a < 1e-12:
            return None
        b = 2.0 * (fx * dx + fy * dy)
        c = fx * fx + fy * fy - self.radius * self.radius
        disc = b * b - 4.0 * a * c
        if disc < 0.0:
            return None
        sqrt_disc = math.sqrt(disc)
        t1 = (-b - sqrt_disc) / (2.0 * a)
        t2 = (-b + sqrt_disc) / (2.0 * a)
        if t1 >= 0.0:
            return t1
        if t2 >= 0.0:
            return t2
        return None

    def to_dict(self) -> Dict[str, object]:
        return {
            "name": self.name,
            "cx": round(self.cx, 4),
            "cy": round(self.cy, 4),
            "radius": round(self.radius, 4),
            "label": self.label,
            "color_hex": self.color_hex,
        }


@dataclass(frozen=True)
class Waypoint:
    """2D navigation waypoint."""

    x: float
    y: float
    yaw: float = 0.0
    label: str = ""


@dataclass
class OccupancyGrid:
    """Nav2-compatible row-major occupancy grid (row 0 = min_y / bottom).

    Cell values: -1 (unknown), 0 (free), 100 (occupied).
    """

    data: List[int]
    width: int
    height: int
    resolution: float
    origin_x: float
    origin_y: float

    def in_bounds(self, gx: int, gy: int) -> bool:
        return 0 <= gx < self.width and 0 <= gy < self.height

    def index(self, gx: int, gy: int) -> int:
        return gy * self.width + gx

    def get(self, gx: int, gy: int) -> int:
        return self.data[gy * self.width + gx]

    def set(self, gx: int, gy: int, value: int) -> None:
        self.data[gy * self.width + gx] = value

    def world_to_grid(self, x: float, y: float) -> Tuple[int, int]:
        gx = int(math.floor((x - self.origin_x) / self.resolution))
        gy = int(math.floor((y - self.origin_y) / self.resolution))
        return gx, gy

    def grid_to_world(self, gx: int, gy: int) -> Tuple[float, float]:
        x = self.origin_x + (gx + 0.5) * self.resolution
        y = self.origin_y + (gy + 0.5) * self.resolution
        return x, y

    def is_occupied(self, gx: int, gy: int) -> bool:
        if not self.in_bounds(gx, gy):
            return True
        return self.data[gy * self.width + gx] >= 50

    def is_free(self, gx: int, gy: int) -> bool:
        if not self.in_bounds(gx, gy):
            return False
        return self.data[gy * self.width + gx] == 0

    def free_cells(self) -> List[Tuple[int, int]]:
        cells: List[Tuple[int, int]] = []
        w = self.width
        for gy in range(self.height):
            row_off = gy * w
            for gx in range(w):
                if self.data[row_off + gx] == 0:
                    cells.append((gx, gy))
        return cells

    def to_numpy(self):
        """Optional helper returning a 2D int8 numpy array if numpy is installed."""
        import numpy as np  # type: ignore[import-not-found]

        return np.asarray(self.data, dtype=np.int8).reshape((self.height, self.width))


@dataclass(frozen=True)
class LidarScan:
    """Single 2D planar LiDAR scan in sensor/robot frame."""

    angles: List[float]
    ranges: List[float]
    valid_mask: List[bool]
    origin_pose: Pose2D
    min_range: float
    max_range: float


@dataclass
class World2D:
    """Continuous 2D indoor simulation environment."""

    name: str
    width: float
    height: float
    wall_thickness: float = 0.2
    robot_radius: float = 0.14
    home_pose: Pose2D = field(default_factory=lambda: Pose2D(0.0, 0.0, 0.0))
    boxes: List[BoxObstacle] = field(default_factory=list)
    cylinders: List[CylinderObstacle] = field(default_factory=list)
    beacons: List[CylinderObstacle] = field(default_factory=list)
    waypoints: List[Waypoint] = field(default_factory=list)
    default_plan_start: Tuple[float, float] = (-3.5, -2.5)
    default_plan_goal: Tuple[float, float] = (3.4, 2.8)
    default_track_start: Pose2D = field(default_factory=lambda: Pose2D(-3.5, -2.5, 0.0))
    default_track_goal: Tuple[float, float] = (3.6, 2.2)

    @property
    def min_x(self) -> float:
        return -0.5 * self.width

    @property
    def max_x(self) -> float:
        return 0.5 * self.width

    @property
    def min_y(self) -> float:
        return -0.5 * self.height

    @property
    def max_y(self) -> float:
        return 0.5 * self.height

    def all_cylinders(self) -> List[CylinderObstacle]:
        return [*self.cylinders, *self.beacons]

    def raycast(
        self,
        ox: float,
        oy: float,
        angle: float,
        max_range: float = 10.0,
        min_range: float = 0.08,
        include_beacons: bool = True,
    ) -> Tuple[float, str]:
        """Cast a 2D ray and return (hit_distance, hit_object_name)."""
        dx = math.cos(angle)
        dy = math.sin(angle)
        best_t = max_range
        hit_name = ""

        for box in self.boxes:
            t = box.ray_intersect(ox, oy, dx, dy)
            if t is not None and min_range <= t < best_t:
                best_t = t
                hit_name = box.name

        cyls = self.all_cylinders() if include_beacons else self.cylinders
        for cyl in cyls:
            t = cyl.ray_intersect(ox, oy, dx, dy)
            if t is not None and min_range <= t < best_t:
                best_t = t
                hit_name = cyl.name

        return best_t, hit_name

    def min_clearance(self, x: float, y: float, include_beacons: bool = True) -> float:
        """Minimum Euclidean distance from point (x, y) to any obstacle surface."""
        best = float("inf")
        for box in self.boxes:
            d = box.distance_to_point(x, y)
            if d < best:
                best = d
        cyls = self.all_cylinders() if include_beacons else self.cylinders
        for cyl in cyls:
            d = cyl.distance_to_point(x, y)
            if d < best:
                best = d
        return best

    def is_collision_free(
        self,
        x: float,
        y: float,
        radius: Optional[float] = None,
        margin: float = 0.0,
        include_beacons: bool = True,
    ) -> bool:
        """Return True iff circular footprint at (x, y) fits safely inside world."""
        r = self.robot_radius if radius is None else radius
        if not (self.min_x + r < x < self.max_x - r and self.min_y + r < y < self.max_y - r):
            return False
        return self.min_clearance(x, y, include_beacons=include_beacons) >= (r + margin)

    def to_occupancy_grid(
        self,
        resolution: float = 0.10,
        inflation_radius: float = 0.0,
        include_beacons: bool = True,
    ) -> OccupancyGrid:
        """Rasterize continuous geometry into a Nav2-compatible binary occupancy grid."""
        w_cells = int(math.ceil(self.width / resolution - 1e-9))
        h_cells = int(math.ceil(self.height / resolution - 1e-9))
        data = [0] * (w_cells * h_cells)
        ox, oy = self.min_x, self.min_y
        cyls = self.all_cylinders() if include_beacons else self.cylinders

        for gy in range(h_cells):
            y = oy + (gy + 0.5) * resolution
            row_off = gy * w_cells
            for gx in range(w_cells):
                x = ox + (gx + 0.5) * resolution
                occupied = False
                for box in self.boxes:
                    if box.distance_to_point(x, y) <= inflation_radius:
                        occupied = True
                        break
                if not occupied:
                    for cyl in cyls:
                        if cyl.distance_to_point(x, y) <= inflation_radius:
                            occupied = True
                            break
                if occupied:
                    data[row_off + gx] = 100

        return OccupancyGrid(
            data=data,
            width=w_cells,
            height=h_cells,
            resolution=resolution,
            origin_x=ox,
            origin_y=oy,
        )

    def to_dict(self) -> Dict[str, object]:
        return {
            "name": self.name,
            "width": self.width,
            "height": self.height,
            "min_x": self.min_x,
            "max_x": self.max_x,
            "min_y": self.min_y,
            "max_y": self.max_y,
            "robot_radius": self.robot_radius,
            "boxes": [b.to_dict() for b in self.boxes],
            "cylinders": [c.to_dict() for c in self.cylinders],
            "beacons": [b.to_dict() for b in self.beacons],
            "waypoints": [
                {"x": w.x, "y": w.y, "yaw": w.yaw, "label": w.label} for w in self.waypoints
            ],
        }


def create_patrol_office() -> World2D:
    """10x8 m indoor patrol office aligned with Gazebo patrol_office.sdf."""
    w, h, t = 10.0, 8.0, 0.2
    hx, hy = 0.5 * w, 0.5 * h

    boxes = [
        BoxObstacle("wall_north", 0.0, hy, w + t, t, is_wall=True),
        BoxObstacle("wall_south", 0.0, -hy, w + t, t, is_wall=True),
        BoxObstacle("wall_east", hx, 0.0, t, h + t, is_wall=True),
        BoxObstacle("wall_west", -hx, 0.0, t, h + t, is_wall=True),
        BoxObstacle("wall_left_div", -1.2, 1.3, 0.2, 2.4, is_wall=True),
        BoxObstacle("wall_right_div", 1.8, -1.2, 0.2, 2.2, is_wall=True),
        BoxObstacle("wall_center_h", 0.3, 0.0, 1.6, 0.2, is_wall=True),
        BoxObstacle("obs_box_1", 2.5, 2.2, 0.6, 0.6, is_wall=False),
        BoxObstacle("obs_box_2", 3.6, -0.4, 0.5, 0.8, is_wall=False),
    ]
    cylinders = [
        CylinderObstacle("obs_pillar_1", -2.3, 0.4, radius=0.25),
        CylinderObstacle("obs_pillar_2", 0.4, -2.0, radius=0.25),
    ]
    beacons = [
        CylinderObstacle("beacon_red", -3.2, 2.8, radius=0.18, label="red", color_hex="#ef4444"),
        CylinderObstacle("beacon_green", 1.2, 3.1, radius=0.18, label="green", color_hex="#22c55e"),
        CylinderObstacle("beacon_yellow", 3.8, 1.2, radius=0.18, label="yellow", color_hex="#eab308"),
        CylinderObstacle("beacon_blue", 3.8, -3.0, radius=0.18, label="blue", color_hex="#3b82f6"),
    ]
    # Full room-sweeping patrol loop maximizing LiDAR coverage for SLAM & MCL
    waypoints = [
        Waypoint(-3.5, -2.5, 0.0, "home"),
        Waypoint(-3.6, 0.2, 1.57, "west_mid"),
        Waypoint(-3.2, 1.9, 0.6, "wp_red"),
        Waypoint(-2.2, 3.1, 0.0, "nw_corridor"),
        Waypoint(0.3, 3.1, 0.0, "north_hall"),
        Waypoint(1.2, 2.1, 0.0, "wp_green"),
        Waypoint(3.4, 3.0, -1.57, "ne_bay"),
        Waypoint(2.9, 1.1, -1.57, "wp_yellow"),
        Waypoint(2.8, -1.2, -1.57, "east_aisle"),
        Waypoint(2.8, -3.0, 3.14, "wp_blue"),
        Waypoint(0.5, -3.1, 3.14, "south_east"),
        Waypoint(-1.8, -2.8, 2.8, "south_west"),
        Waypoint(-3.5, -2.5, 0.0, "home_return"),
    ]
    return World2D(
        name="patrol_office",
        width=w,
        height=h,
        wall_thickness=t,
        robot_radius=0.14,
        home_pose=Pose2D(-3.5, -2.5, 0.0),
        boxes=boxes,
        cylinders=cylinders,
        beacons=beacons,
        waypoints=waypoints,
        default_plan_start=(-3.5, -2.5),
        default_plan_goal=(3.6, 2.6),
        default_track_start=Pose2D(-3.5, -2.5, 0.0),
        default_track_goal=(3.6, -2.6),
    )


def create_maze_warehouse() -> World2D:
    """12x10 m multi-aisle maze warehouse environment."""
    w, h, t = 12.0, 10.0, 0.2
    hx, hy = 0.5 * w, 0.5 * h

    boxes = [
        BoxObstacle("wall_north", 0.0, hy, w + t, t, is_wall=True),
        BoxObstacle("wall_south", 0.0, -hy, w + t, t, is_wall=True),
        BoxObstacle("wall_east", hx, 0.0, t, h + t, is_wall=True),
        BoxObstacle("wall_west", -hx, 0.0, t, h + t, is_wall=True),
        # Vertical staggered warehouse racks forcing S-bend detours
        BoxObstacle("rack_w1", -3.0, -1.2, 0.45, 5.2, is_wall=False),
        BoxObstacle("rack_c1", -0.6, 1.4, 0.45, 5.2, is_wall=False),
        BoxObstacle("rack_e1", 1.9, -1.3, 0.45, 5.2, is_wall=False),
        BoxObstacle("rack_e2", 4.1, 1.5, 0.45, 4.4, is_wall=False),
        # Cross baffles / pallet stacks
        BoxObstacle("pallet_sw", -4.4, 2.8, 1.1, 0.6, is_wall=False),
        BoxObstacle("pallet_mid", 0.65, -2.8, 1.0, 0.7, is_wall=False),
        BoxObstacle("pallet_ne", 3.0, 3.6, 0.8, 0.6, is_wall=False),
    ]
    cylinders = [
        CylinderObstacle("col_1", -4.5, -0.5, radius=0.28),
        CylinderObstacle("col_2", 3.0, -0.6, radius=0.28),
    ]
    beacons = [
        CylinderObstacle("beacon_dock_a", -5.0, 4.0, radius=0.18, label="dock_a", color_hex="#ef4444"),
        CylinderObstacle("beacon_dock_b", 0.65, 4.1, radius=0.18, label="dock_b", color_hex="#22c55e"),
        CylinderObstacle("beacon_dock_c", 5.1, -3.9, radius=0.18, label="dock_c", color_hex="#3b82f6"),
    ]
    waypoints = [
        Waypoint(-4.6, -3.6, 1.57, "entry"),
        Waypoint(-4.5, 1.2, 1.57, "aisle_1_mid"),
        Waypoint(-3.0, 3.2, 0.0, "nw_turn"),
        Waypoint(-1.8, 1.0, -1.57, "aisle_2_down"),
        Waypoint(-1.7, -3.2, 0.0, "south_cross"),
        Waypoint(0.7, -1.2, 1.57, "aisle_3_up"),
        Waypoint(0.7, 3.0, 0.0, "north_cross"),
        Waypoint(2.9, 1.8, -1.57, "aisle_4_down"),
        Waypoint(3.0, -3.4, 0.0, "se_cross"),
        Waypoint(5.1, -2.2, 1.57, "east_aisle_up"),
        Waypoint(5.1, 3.6, 3.14, "exit_bay"),
    ]
    return World2D(
        name="maze_warehouse",
        width=w,
        height=h,
        wall_thickness=t,
        robot_radius=0.14,
        home_pose=Pose2D(-4.6, -3.6, 1.57),
        boxes=boxes,
        cylinders=cylinders,
        beacons=beacons,
        waypoints=waypoints,
        default_plan_start=(-4.6, -3.6),
        default_plan_goal=(5.0, 3.6),
        default_track_start=Pose2D(-4.6, -3.6, 1.57),
        default_track_goal=(5.0, 3.6),
    )


def create_world(name: str = "patrol_office") -> World2D:
    """Create a named benchmark world."""
    if name == "patrol_office":
        return create_patrol_office()
    if name == "maze_warehouse":
        return create_maze_warehouse()
    raise ValueError(f"Unknown world '{name}'. Expected 'patrol_office' or 'maze_warehouse'.")


@dataclass
class LidarSimulator:
    """Simulated 2D planar LiDAR with Gaussian noise, dropouts, and outliers."""

    num_beams: int = 120
    fov_rad: float = 2.0 * math.pi
    min_range: float = 0.10
    max_range: float = 10.0
    range_noise_std: float = 0.02
    dropout_prob: float = 0.02
    outlier_prob: float = 0.01
    seed: int = 42
    _rng: random.Random = field(init=False, repr=False)
    _angles: List[float] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._rng = random.Random(self.seed)
        if self.fov_rad >= 2.0 * math.pi - 1e-6:
            step = 2.0 * math.pi / self.num_beams
            self._angles = [-math.pi + i * step for i in range(self.num_beams)]
        elif self.num_beams == 1:
            self._angles = [0.0]
        else:
            step = self.fov_rad / (self.num_beams - 1)
            self._angles = [-0.5 * self.fov_rad + i * step for i in range(self.num_beams)]

    @property
    def angles(self) -> List[float]:
        return list(self._angles)

    def scan(
        self,
        world: World2D,
        pose: Pose2D,
        include_beacons: bool = True,
    ) -> LidarScan:
        """Simulate a LiDAR scan from `pose` inside `world`."""
        ranges: List[float] = []
        valid_mask: List[bool] = []
        rng = self._rng

        for rel_angle in self._angles:
            r_true, hit_name = world.raycast(
                pose.x,
                pose.y,
                pose.yaw + rel_angle,
                max_range=self.max_range,
                min_range=self.min_range,
                include_beacons=include_beacons,
            )
            if self.dropout_prob > 0.0 and rng.random() < self.dropout_prob:
                ranges.append(self.max_range)
                valid_mask.append(False)
                continue

            if self.outlier_prob > 0.0 and rng.random() < self.outlier_prob:
                spurious = rng.uniform(self.min_range + 0.05, max(self.min_range + 0.1, r_true * 0.85))
                ranges.append(min(self.max_range, max(self.min_range, spurious)))
                valid_mask.append(True)
                continue

            if not hit_name:
                ranges.append(self.max_range)
                valid_mask.append(False)
                continue

            noisy = r_true + (rng.gauss(0.0, self.range_noise_std) if self.range_noise_std > 0.0 else 0.0)
            clamped = min(self.max_range, max(self.min_range, noisy))
            ranges.append(clamped)
            valid_mask.append(clamped < self.max_range - 1e-4)

        return LidarScan(
            angles=list(self._angles),
            ranges=ranges,
            valid_mask=valid_mask,
            origin_pose=pose,
            min_range=self.min_range,
            max_range=self.max_range,
        )


def sample_trajectory_along_waypoints(
    waypoints: Sequence[Waypoint],
    step_dist: float = 0.28,
    turn_step_rad: float = 0.45,
) -> List[Pose2D]:
    """Generate smooth dense poses connecting patrol waypoints for mapping/MCL."""
    if not waypoints:
        return []
    poses: List[Pose2D] = []
    cur = Pose2D(waypoints[0].x, waypoints[0].y, waypoints[0].yaw)
    poses.append(cur)

    for wp in waypoints[1:]:
        dx = wp.x - cur.x
        dy = wp.y - cur.y
        dist = math.hypot(dx, dy)
        if dist < 1e-6:
            continue
        target_yaw = math.atan2(dy, dx)
        yaw_diff = normalize_angle(target_yaw - cur.yaw)
        n_turn = max(0, int(math.ceil(abs(yaw_diff) / turn_step_rad)) - 1)
        for i in range(1, n_turn + 1):
            ang = normalize_angle(cur.yaw + yaw_diff * (i / (n_turn + 1)))
            poses.append(Pose2D(cur.x, cur.y, ang))

        n_move = max(1, int(math.ceil(dist / step_dist)))
        for i in range(1, n_move + 1):
            t = i / n_move
            poses.append(Pose2D(cur.x + dx * t, cur.y + dy * t, target_yaw))
        cur = poses[-1]

    return poses
