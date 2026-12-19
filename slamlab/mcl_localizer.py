"""Monte Carlo Localization (Particle Filter / AMCL-lite) with kidnap recovery.

Implements:
- Precomputed Euclidean-like distance transform & scan-likelihood field
- Differential-drive odometry motion model noise (alpha1..alpha4)
- Low-variance systematic resampling (O(N))
- Augmented MCL (w_slow / w_fast) random particle injection for kidnapped-robot recovery
- Live position/heading RMSE and convergence/recovery step metrics
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
import random
from typing import Dict, List, Optional, Sequence, Tuple

from .world import (
    LidarScan,
    LidarSimulator,
    OccupancyGrid,
    Pose2D,
    World2D,
    normalize_angle,
    sample_trajectory_along_waypoints,
)


@dataclass
class Particle:
    """Weighted 2D pose hypothesis."""

    x: float
    y: float
    yaw: float
    weight: float


@dataclass
class MCLMetrics:
    """Summary metrics for an MCL localization & kidnapped-robot run."""

    num_particles: int
    total_steps: int
    kidnap_step: Optional[int]
    convergence_step: Optional[int]
    recovery_steps: Optional[int]
    overall_pos_rmse_m: float
    overall_heading_rmse_deg: float
    steady_pos_rmse_m: float
    steady_heading_rmse_deg: float
    final_pos_err_m: float
    final_heading_err_deg: float
    total_injected: int

    def to_dict(self) -> Dict[str, object]:
        return {
            "num_particles": self.num_particles,
            "total_steps": self.total_steps,
            "kidnap_step": self.kidnap_step,
            "convergence_step": self.convergence_step,
            "recovery_steps": self.recovery_steps,
            "overall_pos_rmse_m": round(self.overall_pos_rmse_m, 4),
            "overall_heading_rmse_deg": round(self.overall_heading_rmse_deg, 2),
            "steady_pos_rmse_m": round(self.steady_pos_rmse_m, 4),
            "steady_heading_rmse_deg": round(self.steady_heading_rmse_deg, 2),
            "final_pos_err_m": round(self.final_pos_err_m, 4),
            "final_heading_err_deg": round(self.final_heading_err_deg, 2),
            "total_injected": self.total_injected,
        }


class LikelihoodField:
    """Precomputed multi-source BFS distance transform for AMCL scan matching."""

    def __init__(
        self,
        grid: OccupancyGrid,
        sigma_hit: float = 0.16,
        z_hit: float = 0.85,
        z_rand: float = 0.15,
        max_dist: float = 2.0,
    ) -> None:
        self.grid = grid
        self.sigma_hit = sigma_hit
        self.z_hit = z_hit
        self.z_rand = z_rand
        self.max_dist = max_dist
        self.dist_m: List[float] = self._compute_distance_field(grid, max_dist)
        self._norm_hit = 1.0 / (math.sqrt(2.0 * math.pi) * sigma_hit)
        self._inv_2sig2 = 1.0 / (2.0 * sigma_hit * sigma_hit)
        self._rand_term = z_rand / max_dist

    @staticmethod
    def _compute_distance_field(grid: OccupancyGrid, max_dist: float) -> List[float]:
        w, h = grid.width, grid.height
        res = grid.resolution
        inf = max_dist
        dist = [inf] * (w * h)
        # Store nearest occupied source cell for true Euclidean distance (not Manhattan drift)
        src_x = [-1] * (w * h)
        src_y = [-1] * (w * h)
        q: deque[Tuple[int, int]] = deque()

        for gy in range(h):
            row_off = gy * w
            for gx in range(w):
                idx = row_off + gx
                if grid.data[idx] >= 50:
                    dist[idx] = 0.0
                    src_x[idx] = gx
                    src_y[idx] = gy
                    q.append((gx, gy))

        while q:
            cx, cy = q.popleft()
            cidx = cy * w + cx
            ox, oy = src_x[cidx], src_y[cidx]
            for nx, ny in ((cx - 1, cy), (cx + 1, cy), (cx, cy - 1), (cx, cy + 1)):
                if not (0 <= nx < w and 0 <= ny < h):
                    continue
                nidx = ny * w + nx
                d = math.hypot(nx - ox, ny - oy) * res
                if d < dist[nidx] and d <= max_dist:
                    dist[nidx] = d
                    src_x[nidx] = ox
                    src_y[nidx] = oy
                    q.append((nx, ny))
        return dist

    def log_prob_endpoint(self, x: float, y: float) -> float:
        """Log-likelihood of a projected LiDAR endpoint at world (x, y)."""
        gx, gy = self.grid.world_to_grid(x, y)
        if not self.grid.in_bounds(gx, gy):
            d = self.max_dist
        else:
            d = self.dist_m[gy * self.grid.width + gx]
        p = self.z_hit * self._norm_hit * math.exp(-d * d * self._inv_2sig2) + self._rand_term
        return math.log(max(p, 1e-12))

    def to_normalized_grid(self) -> List[float]:
        """Return 0..1 visual likelihood heatmap aligned with OccupancyGrid."""
        return [
            round(math.exp(-d * d * self._inv_2sig2), 3)
            for d in self.dist_m
        ]


def low_variance_resample(
    particles: Sequence[Particle],
    num_out: int,
    rng: random.Random,
) -> List[Particle]:
    """Systematic low-variance resampling (Thrun Probabilistic Robotics, Ch.4)."""
    if not particles or num_out <= 0:
        return []
    inv_m = 1.0 / num_out
    r = rng.uniform(0.0, inv_m)
    c = particles[0].weight
    i = 0
    n = len(particles)
    out: List[Particle] = []
    for m in range(num_out):
        u = r + m * inv_m
        while u > c and i < n - 1:
            i += 1
            c += particles[i].weight
        src = particles[i]
        out.append(Particle(src.x, src.y, src.yaw, inv_m))
    return out


class MCLLocalizer:
    """Augmented Monte Carlo Localization (AMCL-lite) particle filter."""

    def __init__(
        self,
        occ_grid: OccupancyGrid,
        num_particles: int = 450,
        max_beams: int = 28,
        alpha1: float = 0.08,
        alpha2: float = 0.08,
        alpha3: float = 0.08,
        alpha4: float = 0.06,
        alpha_slow: float = 0.01,
        alpha_fast: float = 0.25,
        sigma_hit: float = 0.20,
        beam_temp: float = 0.30,
        seed: int = 42,
    ) -> None:
        self.grid = occ_grid
        self.num_particles = num_particles
        self.max_beams = max_beams
        self.alpha1 = alpha1
        self.alpha2 = alpha2
        self.alpha3 = alpha3
        self.alpha4 = alpha4
        self.alpha_slow = alpha_slow
        self.alpha_fast = alpha_fast
        self.beam_temp = beam_temp
        self.rng = random.Random(seed)
        self.field = LikelihoodField(occ_grid, sigma_hit=sigma_hit)
        self.free_cells = occ_grid.free_cells()
        if not self.free_cells:
            raise ValueError("Occupancy grid contains no free cells for MCL initialization.")

        self.particles: List[Particle] = []
        self.w_slow: float = 0.0
        self.w_fast: float = 0.0
        self.last_injected: int = 0
        self.total_injected: int = 0
        self.last_mean_log_lik: float = 0.0
        self.init_global()

    def _random_free_particle(self, weight: float) -> Particle:
        gx, gy = self.rng.choice(self.free_cells)
        cx, cy = self.grid.grid_to_world(gx, gy)
        half = 0.45 * self.grid.resolution
        x = cx + self.rng.uniform(-half, half)
        y = cy + self.rng.uniform(-half, half)
        yaw = self.rng.uniform(-math.pi, math.pi)
        return Particle(x, y, yaw, weight)

    def init_global(self) -> None:
        """Uniformly scatter particles across all free cells (global localization)."""
        w = 1.0 / self.num_particles
        self.particles = [self._random_free_particle(w) for _ in range(self.num_particles)]
        self.w_slow = 0.0
        self.w_fast = 0.0

    def init_around_pose(self, pose: Pose2D, std_xy: float = 0.25, std_yaw: float = 0.20) -> None:
        """Initialize particles as a Gaussian around an initial pose hint."""
        w = 1.0 / self.num_particles
        out: List[Particle] = []
        for _ in range(self.num_particles):
            x = pose.x + self.rng.gauss(0.0, std_xy)
            y = pose.y + self.rng.gauss(0.0, std_xy)
            yaw = normalize_angle(pose.yaw + self.rng.gauss(0.0, std_yaw))
            gx, gy = self.grid.world_to_grid(x, y)
            if self.grid.is_free(gx, gy):
                out.append(Particle(x, y, yaw, w))
            else:
                out.append(self._random_free_particle(w))
        self.particles = out
        self.w_slow = 0.0
        self.w_fast = 0.0

    def motion_update(self, prev_odom: Pose2D, curr_odom: Pose2D) -> None:
        """Propagate particles using differential-drive odometry motion model."""
        dx = curr_odom.x - prev_odom.x
        dy = curr_odom.y - prev_odom.y
        delta_trans = math.hypot(dx, dy)
        if delta_trans < 1e-4:
            delta_rot1 = 0.0
        else:
            delta_rot1 = normalize_angle(math.atan2(dy, dx) - prev_odom.yaw)
        delta_rot2 = normalize_angle(curr_odom.yaw - prev_odom.yaw - delta_rot1)

        s_rot1 = math.sqrt(self.alpha1 * delta_rot1 * delta_rot1 + self.alpha2 * delta_trans * delta_trans)
        s_trans = math.sqrt(
            self.alpha3 * delta_trans * delta_trans
            + self.alpha4 * (delta_rot1 * delta_rot1 + delta_rot2 * delta_rot2)
        )
        s_rot2 = math.sqrt(self.alpha1 * delta_rot2 * delta_rot2 + self.alpha2 * delta_trans * delta_trans)
        # Small floor ensures particles don't collapse into a single point
        s_rot1 = max(s_rot1, 0.015)
        s_trans = max(s_trans, 0.015)
        s_rot2 = max(s_rot2, 0.015)

        rng = self.rng
        for p in self.particles:
            r1 = delta_rot1 + rng.gauss(0.0, s_rot1)
            tr = delta_trans + rng.gauss(0.0, s_trans)
            r2 = delta_rot2 + rng.gauss(0.0, s_rot2)
            p.x += tr * math.cos(p.yaw + r1)
            p.y += tr * math.sin(p.yaw + r1)
            p.yaw = normalize_angle(p.yaw + r1 + r2)

    def measurement_update(self, scan: LidarScan) -> float:
        """Reweight particles using scan-likelihood field and return mean raw score."""
        valid_indices = [i for i, ok in enumerate(scan.valid_mask) if ok]
        if not valid_indices:
            return 0.0

        step = max(1, len(valid_indices) // self.max_beams)
        chosen = valid_indices[::step][: self.max_beams]
        beams = [(scan.angles[i], scan.ranges[i]) for i in chosen]

        log_weights: List[float] = []
        raw_scores: List[float] = []
        field = self.field
        grid = self.grid

        for p in self.particles:
            gx, gy = grid.world_to_grid(p.x, p.y)
            if not grid.is_free(gx, gy):
                log_w = -20.0 * len(beams)
                raw_score = 1e-9
            else:
                acc = 0.0
                for rel_ang, rng_val in beams:
                    ang = p.yaw + rel_ang
                    ex = p.x + rng_val * math.cos(ang)
                    ey = p.y + rng_val * math.sin(ang)
                    acc += field.log_prob_endpoint(ex, ey)
                # Temper correlated LiDAR beams to prevent step-0 particle deprivation
                log_w = self.beam_temp * acc
                raw_score = math.exp(max(-30.0, acc / len(beams)))
            log_weights.append(log_w)
            raw_scores.append(raw_score)

        # Log-sum-exp normalization
        max_lw = max(log_weights)
        exp_w = [math.exp(max(-60.0, lw - max_lw)) for lw in log_weights]
        sum_w = sum(exp_w)
        if sum_w <= 0.0:
            inv_n = 1.0 / len(self.particles)
            for p in self.particles:
                p.weight = inv_n
        else:
            for p, ew in zip(self.particles, exp_w):
                p.weight = ew / sum_w

        # Augmented MCL tracking using the top-quantile match quality
        best_raw = max(raw_scores)
        mean_raw = sum(raw_scores) / len(raw_scores)
        self.last_mean_log_lik = (max_lw / max(1e-6, self.beam_temp)) / len(beams)

        # Combine average and best particle confidence to detect real kidnapping cleanly
        signal = 0.5 * mean_raw + 0.5 * best_raw
        if self.w_slow == 0.0:
            self.w_slow = signal
            self.w_fast = signal
        else:
            self.w_slow += self.alpha_slow * (signal - self.w_slow)
            self.w_fast += self.alpha_fast * (signal - self.w_fast)

        return mean_raw

    def resample(self, allow_recovery: bool = True, min_good_beam_prob: float = 0.50) -> int:
        """Low-variance resample with augmented MCL kidnap recovery injection."""
        n = self.num_particles
        inject_prob = 0.0
        if allow_recovery and self.w_slow > 1e-9:
            inject_prob = max(0.0, 1.0 - self.w_fast / self.w_slow)
            best_beam_prob = math.exp(max(-30.0, self.last_mean_log_lik))
            if best_beam_prob < min_good_beam_prob:
                inject_prob = max(inject_prob, 0.40)
            inject_prob = min(0.55, inject_prob)

        n_inject = int(round(inject_prob * n))
        n_keep = n - n_inject
        kept = low_variance_resample(self.particles, n_keep, self.rng)
        inv_n = 1.0 / n
        rng = self.rng
        for p in kept:
            p.x += rng.gauss(0.0, 0.02)
            p.y += rng.gauss(0.0, 0.02)
            p.yaw = normalize_angle(p.yaw + rng.gauss(0.0, 0.025))
            p.weight = inv_n
        injected = [self._random_free_particle(inv_n) for _ in range(n_inject)]

        self.particles = kept + injected
        self.last_injected = n_inject
        self.total_injected += n_inject
        return n_inject

    def estimate_pose(self) -> Tuple[Pose2D, float]:
        """Return (dominant-cluster weighted pose estimate, 1-sigma spread).

        Uses a coarse 0.6m spatial histogram around the highest-weight mode so
        symmetric corridors (perceptual aliasing) never average through a wall.
        """
        if not self.particles:
            return Pose2D(0.0, 0.0, 0.0), 0.0

        sum_w = sum(p.weight for p in self.particles)
        if sum_w <= 0.0:
            inv_n = 1.0 / len(self.particles)
            weights = [inv_n] * len(self.particles)
        else:
            weights = [p.weight / sum_w for p in self.particles]

        cell_size = 0.60
        bins: Dict[Tuple[int, int], float] = {}
        for p, w in zip(self.particles, weights):
            key = (int(math.floor(p.x / cell_size)), int(math.floor(p.y / cell_size)))
            bins[key] = bins.get(key, 0.0) + w
        best_bx, best_by = max(bins.items(), key=lambda kv: kv[1])[0]
        cx_mode = (best_bx + 0.5) * cell_size
        cy_mode = (best_by + 0.5) * cell_size

        cluster = [
            (p, w)
            for p, w in zip(self.particles, weights)
            if math.hypot(p.x - cx_mode, p.y - cy_mode) <= 1.0
        ]
        if not cluster:
            cluster = list(zip(self.particles, weights))
        c_sum = sum(w for _, w in cluster)
        if c_sum <= 1e-12:
            c_norm = [(p, 1.0 / len(cluster)) for p, _ in cluster]
        else:
            c_norm = [(p, w / c_sum) for p, w in cluster]

        mean_x = sum(p.x * w for p, w in c_norm)
        mean_y = sum(p.y * w for p, w in c_norm)
        sin_sum = sum(math.sin(p.yaw) * w for p, w in c_norm)
        cos_sum = sum(math.cos(p.yaw) * w for p, w in c_norm)
        mean_yaw = math.atan2(sin_sum, cos_sum)

        # Report global particle spread so convergence/uncertainty stays honest
        gx_all = sum(p.x * w for p, w in zip(self.particles, weights))
        gy_all = sum(p.y * w for p, w in zip(self.particles, weights))
        var = sum(
            w * ((p.x - gx_all) ** 2 + (p.y - gy_all) ** 2)
            for p, w in zip(self.particles, weights)
        )
        return Pose2D(mean_x, mean_y, mean_yaw), math.sqrt(max(0.0, var))

    def effective_sample_size(self) -> float:
        denom = sum(p.weight * p.weight for p in self.particles)
        return 1.0 / denom if denom > 1e-12 else 0.0


def _first_sustained_step(
    errors: Sequence[float],
    start_idx: int,
    threshold: float,
    sustain: int = 3,
) -> Optional[int]:
    consec = 0
    for idx in range(start_idx, len(errors)):
        if errors[idx] <= threshold:
            consec += 1
            if consec >= sustain:
                return idx - sustain + 1
        else:
            consec = 0
    return None


def _pick_kidnap_pose(world: World2D, current_pose: Pose2D) -> Pose2D:
    """Select a distant collision-free pose for kidnapped-robot testing."""
    best = current_pose
    best_dist = -1.0
    for wp in world.waypoints:
        if not world.is_collision_free(wp.x, wp.y, margin=0.05):
            continue
        d = math.hypot(wp.x - current_pose.x, wp.y - current_pose.y)
        if d > best_dist:
            best_dist = d
            best = Pose2D(wp.x, wp.y, wp.yaw)
    return best


def run_mcl_session(
    world: World2D,
    resolution: float = 0.10,
    num_particles: int = 450,
    num_beams: int = 120,
    noise_std: float = 0.025,
    seed: int = 42,
    enable_kidnap: bool = True,
    max_viz_particles: int = 180,
) -> Dict[str, object]:
    """Run MCL global localization with an optional kidnapped-robot recovery event."""
    occ_grid = world.to_occupancy_grid(resolution=resolution, inflation_radius=0.0)
    mcl = MCLLocalizer(
        occ_grid=occ_grid,
        num_particles=num_particles,
        max_beams=28,
        seed=seed,
    )
    lidar = LidarSimulator(
        num_beams=num_beams,
        min_range=0.10,
        max_range=10.0,
        range_noise_std=noise_std,
        dropout_prob=0.02,
        outlier_prob=0.01,
        seed=seed + 101,
    )

    base_poses = sample_trajectory_along_waypoints(world.waypoints, step_dist=0.32, turn_step_rad=0.55)
    # Trim very long loops slightly while keeping plenty of post-kidnap recovery steps
    if len(base_poses) > 95:
        stride = len(base_poses) / 95.0
        base_poses = [base_poses[int(i * stride)] for i in range(95)]

    kidnap_step: Optional[int] = (len(base_poses) // 2) if enable_kidnap and len(base_poses) >= 30 else None

    # Build true pose sequence & odom sequence (odom misses the teleport jump!)
    true_poses: List[Pose2D] = []
    odom_poses: List[Pose2D] = []
    shift_dx = shift_dy = shift_dyaw = 0.0

    for i, p in enumerate(base_poses):
        if kidnap_step is not None and i == kidnap_step:
            target = _pick_kidnap_pose(world, p)
            shift_dx = target.x - p.x
            shift_dy = target.y - p.y
            shift_dyaw = normalize_angle(target.yaw - p.yaw)
            # Keep subsequent robot motion valid inside world by following waypoints from target
            post_pose = target
            true_poses.append(post_pose)
            odom_poses.append(Pose2D(p.x, p.y, p.yaw))
            # Build continuation trajectory from nearest waypoint to target
            break
        true_poses.append(p)
        odom_poses.append(p)

    if kidnap_step is not None and kidnap_step < len(base_poses):
        target = true_poses[-1]
        # Construct continuation poses rotating smoothly through remaining waypoints
        wp_idx = min(
            range(len(world.waypoints)),
            key=lambda k: math.hypot(world.waypoints[k].x - target.x, world.waypoints[k].y - target.y),
        )
        rotated = list(world.waypoints[wp_idx:]) + list(world.waypoints[:wp_idx])
        cont_poses = sample_trajectory_along_waypoints(rotated, step_dist=0.32, turn_step_rad=0.55)
        n_post = max(32, len(base_poses) - kidnap_step)
        cont_poses = cont_poses[1 : n_post + 1]
        # Append true continuation and matching relative odom deltas (MCL does NOT see kidnap!)
        prev_t = target
        prev_o = odom_poses[-1]
        for ct in cont_poses:
            dx_w = ct.x - prev_t.x
            dy_w = ct.y - prev_t.y
            dist = math.hypot(dx_w, dy_w)
            dyaw = normalize_angle(ct.yaw - prev_t.yaw)
            new_o_yaw = normalize_angle(prev_o.yaw + dyaw)
            if dist > 1e-4:
                rel_heading = normalize_angle(math.atan2(dy_w, dx_w) - prev_t.yaw)
                o_heading = prev_o.yaw + rel_heading
                ox = prev_o.x + dist * math.cos(o_heading)
                oy = prev_o.y + dist * math.sin(o_heading)
            else:
                ox, oy = prev_o.x, prev_o.y
            next_o = Pose2D(ox, oy, new_o_yaw)
            true_poses.append(ct)
            odom_poses.append(next_o)
            prev_t = ct
            prev_o = next_o

    pos_errors: List[float] = []
    heading_errors_rad: List[float] = []
    frames: List[Dict[str, object]] = []
    viz_stride = max(1, mcl.num_particles // max_viz_particles)

    for step, (tp, op) in enumerate(zip(true_poses, odom_poses)):
        if step > 0:
            mcl.motion_update(odom_poses[step - 1], op)
        scan = lidar.scan(world, tp)
        mcl.measurement_update(scan)
        neff = mcl.effective_sample_size()
        est_pose, spread = mcl.estimate_pose()
        injected = mcl.resample(allow_recovery=True)

        # Evaluate post-measurement estimate before next motion step
        p_err = math.hypot(est_pose.x - tp.x, est_pose.y - tp.y)
        h_err = abs(normalize_angle(est_pose.yaw - tp.yaw))
        pos_errors.append(p_err)
        heading_errors_rad.append(h_err)

        pts_viz = [
            [round(pt.x, 3), round(pt.y, 3), round(pt.yaw, 2)]
            for pt in mcl.particles[::viz_stride]
        ]
        # Beam hits in world frame for visual intuition
        hits: List[List[float]] = []
        for idx in range(0, len(scan.angles), max(1, len(scan.angles) // 32)):
            if scan.valid_mask[idx]:
                ang = tp.yaw + scan.angles[idx]
                hx = tp.x + scan.ranges[idx] * math.cos(ang)
                hy = tp.y + scan.ranges[idx] * math.sin(ang)
                hits.append([round(hx, 3), round(hy, 3)])

        frames.append(
            {
                "step": step,
                "true_pose": [round(tp.x, 3), round(tp.y, 3), round(tp.yaw, 4)],
                "est_pose": [round(est_pose.x, 3), round(est_pose.y, 3), round(est_pose.yaw, 4)],
                "pos_err": round(p_err, 4),
                "heading_err_deg": round(math.degrees(h_err), 2),
                "spread": round(spread, 4),
                "neff": round(neff, 1),
                "injected": injected,
                "kidnapped": kidnap_step is not None and step == kidnap_step,
                "particles": pts_viz,
                "hits": hits,
            }
        )

    conv_step = _first_sustained_step(pos_errors, 0, threshold=0.40, sustain=3)
    recovery_steps: Optional[int] = None
    if kidnap_step is not None:
        rec_idx = _first_sustained_step(pos_errors, kidnap_step + 1, threshold=0.50, sustain=3)
        if rec_idx is not None:
            recovery_steps = rec_idx - kidnap_step

    overall_pos_rmse = math.sqrt(sum(e * e for e in pos_errors) / len(pos_errors))
    overall_hdg_rmse = math.degrees(
        math.sqrt(sum(e * e for e in heading_errors_rad) / len(heading_errors_rad))
    )

    # Steady-state window excludes initial convergence & immediate post-kidnap spike
    steady_indices: List[int] = []
    if conv_step is not None:
        end_pre = kidnap_step if kidnap_step is not None else len(pos_errors)
        steady_indices.extend(range(conv_step, end_pre))
    if kidnap_step is not None and recovery_steps is not None:
        steady_indices.extend(range(kidnap_step + recovery_steps, len(pos_errors)))
    if not steady_indices:
        steady_indices = list(range(len(pos_errors) // 2, len(pos_errors)))

    steady_pos_rmse = math.sqrt(
        sum(pos_errors[i] ** 2 for i in steady_indices) / len(steady_indices)
    )
    steady_hdg_rmse = math.degrees(
        math.sqrt(sum(heading_errors_rad[i] ** 2 for i in steady_indices) / len(steady_indices))
    )

    metrics = MCLMetrics(
        num_particles=num_particles,
        total_steps=len(true_poses),
        kidnap_step=kidnap_step,
        convergence_step=conv_step,
        recovery_steps=recovery_steps,
        overall_pos_rmse_m=overall_pos_rmse,
        overall_heading_rmse_deg=overall_hdg_rmse,
        steady_pos_rmse_m=steady_pos_rmse,
        steady_heading_rmse_deg=steady_hdg_rmse,
        final_pos_err_m=pos_errors[-1],
        final_heading_err_deg=math.degrees(heading_errors_rad[-1]),
        total_injected=mcl.total_injected,
    )

    # Compact downsampled likelihood field for UI heatmap overlay
    field_vals = mcl.field.to_normalized_grid()
    return {
        "metrics": metrics,
        "frames": frames,
        "likelihood_field": field_vals,
        "grid_meta": {
            "width": occ_grid.width,
            "height": occ_grid.height,
            "resolution": occ_grid.resolution,
            "origin_x": occ_grid.origin_x,
            "origin_y": occ_grid.origin_y,
        },
        "occ_data": occ_grid.data,
    }
