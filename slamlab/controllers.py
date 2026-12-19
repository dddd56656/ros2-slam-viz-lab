"""Three-controller differential-drive trajectory tracking bake-off.

Controllers:
1. PID Tracker: cross-track + heading error PID with anti-windup clamp
2. Pure Pursuit: Nav2 RegulatedPurePursuit-style geometric lookahead controller
3. DWA-lite: Dynamic Window Approach velocity-space arc sampler dodging an
   unexpected dynamic obstacle NOT known to the global planner!
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Dict, List, Optional, Sequence, Tuple

from .planners import compute_distance_map, plan_inflation_astar_los
from .world import OccupancyGrid, Pose2D, World2D, normalize_angle


@dataclass(frozen=True)
class DynamicObstacle:
    """Unexpected moving obstacle (person/cart) unknown to global planner."""

    cx: float
    cy: float
    radius: float = 0.22
    amp_x: float = 0.0
    amp_y: float = 0.0
    omega: float = 0.25
    phase: float = 0.0

    def position_at(self, t: float) -> Tuple[float, float]:
        s = math.sin(self.omega * t + self.phase)
        return self.cx + self.amp_x * s, self.cy + self.amp_y * s


@dataclass
class TrackResult:
    """Quantitative tracking and collision-avoidance metrics for one controller."""

    controller: str
    display_name: str
    reached_goal: bool
    completion_time_s: float
    cte_rmse_m: float
    max_cte_m: float
    collisions: int
    collision_ticks: int
    min_clearance_m: float
    path_length_m: float
    frames: List[Dict[str, object]] = field(default_factory=list)

    def to_summary_dict(self) -> Dict[str, object]:
        return {
            "controller": self.controller,
            "display_name": self.display_name,
            "reached_goal": self.reached_goal,
            "completion_time_s": round(self.completion_time_s, 2),
            "cte_rmse_m": round(self.cte_rmse_m, 4),
            "max_cte_m": round(self.max_cte_m, 4),
            "collisions": self.collisions,
            "collision_ticks": self.collision_ticks,
            "min_clearance_m": round(self.min_clearance_m, 4),
            "path_length_m": round(self.path_length_m, 3),
        }


def densify_path(
    path: Sequence[Tuple[float, float]],
    spacing: float = 0.08,
) -> List[Tuple[float, float]]:
    """Interpolate a polyline into evenly spaced reference points."""
    if len(path) <= 1:
        return list(path)
    out: List[Tuple[float, float]] = [path[0]]
    for (x0, y0), (x1, y1) in zip(path[:-1], path[1:]):
        dist = math.hypot(x1 - x0, y1 - y0)
        steps = max(1, int(math.ceil(dist / spacing)))
        for i in range(1, steps + 1):
            t = i / steps
            out.append((x0 + (x1 - x0) * t, y0 + (y1 - y0) * t))
    return out


def _nearest_path_point(
    x: float,
    y: float,
    ref_path: Sequence[Tuple[float, float]],
    hint_idx: int = 0,
) -> Tuple[int, float, float]:
    """Return (nearest_idx, unsigned_dist, signed_cte) relative to path tangent."""
    n = len(ref_path)
    lo = max(0, hint_idx - 10)
    hi = min(n, hint_idx + 45)
    best_i = hint_idx
    best_d2 = float("inf")
    for i in range(lo, hi):
        px, py = ref_path[i]
        d2 = (x - px) ** 2 + (y - py) ** 2
        if d2 < best_d2:
            best_d2 = d2
            best_i = i
    # Fallback full search if robot detoured far (e.g., DWA obstacle dodge)
    if best_d2 > 0.8 * 0.8:
        for i, (px, py) in enumerate(ref_path):
            d2 = (x - px) ** 2 + (y - py) ** 2
            if d2 < best_d2:
                best_d2 = d2
                best_i = i

    j = min(n - 1, best_i + 1)
    k = max(0, j - 1)
    tx = ref_path[j][0] - ref_path[k][0]
    ty = ref_path[j][1] - ref_path[k][1]
    tlen = math.hypot(tx, ty)
    px, py = ref_path[best_i]
    dist = math.sqrt(best_d2)
    if tlen < 1e-9:
        return best_i, dist, 0.0
    cross = (tx * (y - py) - ty * (x - px)) / tlen
    return best_i, dist, cross


def _lookahead_point(
    x: float,
    y: float,
    ref_path: Sequence[Tuple[float, float]],
    nearest_idx: int,
    lookahead: float,
) -> Tuple[float, float]:
    acc = 0.0
    for i in range(nearest_idx, len(ref_path) - 1):
        p0 = ref_path[i]
        p1 = ref_path[i + 1]
        acc += math.hypot(p1[0] - p0[0], p1[1] - p0[1])
        if acc >= lookahead:
            return p1
    return ref_path[-1]


def _surface_clearance(
    world: World2D,
    x: float,
    y: float,
    dyn_pos: Optional[Tuple[float, float]],
    dyn_radius: float,
) -> float:
    """Exact gap in meters between robot hull and nearest obstacle (<0 = collision)."""
    clr = world.min_clearance(x, y) - world.robot_radius
    if dyn_pos is not None:
        d_dyn = math.hypot(x - dyn_pos[0], y - dyn_pos[1]) - dyn_radius - world.robot_radius
        if d_dyn < clr:
            clr = d_dyn
    return clr


def _fast_static_clearance(
    dist_map: Sequence[float],
    grid: OccupancyGrid,
    x: float,
    y: float,
    robot_radius: float,
) -> float:
    """O(1) distance-transform static clearance lookup for DWA rollouts."""
    gx = int(math.floor((x - grid.origin_x) / grid.resolution))
    gy = int(math.floor((y - grid.origin_y) / grid.resolution))
    if not (0 <= gx < grid.width and 0 <= gy < grid.height):
        return -1.0
    return dist_map[gy * grid.width + gx] - robot_radius


def _step_unicycle(pose: Pose2D, v: float, w: float, dt: float) -> Pose2D:
    if abs(w) < 1e-6:
        nx = pose.x + v * math.cos(pose.yaw) * dt
        ny = pose.y + v * math.sin(pose.yaw) * dt
        nyaw = pose.yaw
    else:
        nyaw = normalize_angle(pose.yaw + w * dt)
        nx = pose.x + (v / w) * (math.sin(pose.yaw + w * dt) - math.sin(pose.yaw))
        ny = pose.y - (v / w) * (math.cos(pose.yaw + w * dt) - math.cos(pose.yaw))
    return Pose2D(nx, ny, nyaw)


def _clamp(val: float, lo: float, hi: float) -> float:
    return lo if val < lo else (hi if val > hi else val)


def _dwa_control(
    pose: Pose2D,
    v_cur: float,
    w_cur: float,
    target: Tuple[float, float],
    goal: Tuple[float, float],
    ref_path: Sequence[Tuple[float, float]],
    world: World2D,
    static_grid: OccupancyGrid,
    static_dist: Sequence[float],
    dyn_obs: Optional[DynamicObstacle],
    t_now: float,
    dt: float,
    v_max: float,
    w_max: float,
    a_max: float,
    alpha_max: float,
) -> Tuple[float, float, List[List[List[float]]]]:
    """Dynamic Window Approach returning (cmd_v, cmd_w, sampled_arcs_for_viz)."""
    v_lo = max(-0.08, v_cur - a_max * dt)
    v_hi = min(v_max, v_cur + a_max * dt)
    w_lo = max(-w_max, w_cur - alpha_max * dt)
    w_hi = min(w_max, w_cur + alpha_max * dt)

    n_v = 5
    n_w = 15
    predict_time = 1.35
    sim_dt = 0.135
    n_sim = int(round(predict_time / sim_dt))
    safety_buf = 0.04
    robot_r = world.robot_radius

    best_score = -1e18
    best_u = (0.0, 0.0)
    viz_arcs: List[List[List[float]]] = []
    arc_counter = 0

    tx, ty = target
    cur_dist_target = math.hypot(tx - pose.x, ty - pose.y)
    goal_dist_now = math.hypot(goal[0] - pose.x, goal[1] - pose.y)

    # Precompute obstacle position snapshots along prediction horizon
    dyn_future: List[Optional[Tuple[float, float]]] = []
    for s_idx in range(1, n_sim + 1):
        dyn_future.append(dyn_obs.position_at(t_now + s_idx * sim_dt) if dyn_obs is not None else None)
    dyn_r = dyn_obs.radius if dyn_obs is not None else 0.0

    # Sample path sparsely for fast detour penalty
    sparse_path = ref_path[::3] if len(ref_path) > 12 else ref_path
    # Soften path-hugging when dodging near a dynamic obstacle so DWA commits to passing
    dp_now = dyn_obs.position_at(t_now) if dyn_obs is not None else None
    near_dyn = (
        dp_now is not None
        and math.hypot(pose.x - dp_now[0], pose.y - dp_now[1]) < dyn_r + robot_r + 1.15
    )
    path_weight = 0.08 if near_dyn else 0.35

    for iv in range(n_v):
        v = v_lo if n_v == 1 else v_lo + (v_hi - v_lo) * (iv / (n_v - 1))
        for iw in range(n_w):
            w = w_lo if n_w == 1 else w_lo + (w_hi - w_lo) * (iw / (n_w - 1))
            sim_p = pose
            min_clr = float("inf")
            collided = False
            pts: List[List[float]] = [[round(pose.x, 3), round(pose.y, 3)]]

            for s_idx in range(n_sim):
                sim_p = _step_unicycle(sim_p, v, w, sim_dt)
                c = _fast_static_clearance(static_dist, static_grid, sim_p.x, sim_p.y, robot_r)
                dp = dyn_future[s_idx]
                if dp is not None:
                    d_dyn = math.hypot(sim_p.x - dp[0], sim_p.y - dp[1]) - dyn_r - robot_r
                    if d_dyn < c:
                        c = d_dyn
                if c < min_clr:
                    min_clr = c
                if c <= safety_buf:
                    collided = True
                    break
                if s_idx % 2 == 1:
                    pts.append([round(sim_p.x, 3), round(sim_p.y, 3)])

            arc_counter += 1
            if arc_counter % 6 == 1 and len(viz_arcs) < 14:
                viz_arcs.append(pts)

            if collided:
                continue

            # Dynamic stopping-distance guard (classic DWA admissibility check)
            max_brake_dist = (v * v) / (2.0 * a_max) if v > 0 else 0.0
            if min_clr < max_brake_dist:
                continue

            ang_to_target = math.atan2(ty - sim_p.y, tx - sim_p.x)
            heading_err = abs(normalize_angle(ang_to_target - sim_p.yaw))
            heading_score = (math.pi - heading_err) / math.pi

            target_prog = cur_dist_target - math.hypot(tx - sim_p.x, ty - sim_p.y)
            clr_score = min(min_clr, 0.70) / 0.70
            vel_score = max(0.0, v) / v_max

            best_pd2 = float("inf")
            sx_p, sy_p = sim_p.x, sim_p.y
            for px_r, py_r in sparse_path:
                d2 = (sx_p - px_r) ** 2 + (sy_p - py_r) ** 2
                if d2 < best_pd2:
                    best_pd2 = d2
            path_score = max(0.0, 1.0 - math.sqrt(best_pd2) / 1.6)

            if goal_dist_now < 0.7:
                vel_score *= 0.4

            score = (
                2.0 * heading_score
                + 2.3 * target_prog
                + 1.15 * clr_score
                + 1.35 * vel_score
                + path_weight * path_score
            )
            if score > best_score:
                best_score = score
                best_u = (v, w)

    if best_score < -1e17:
        left_p = _step_unicycle(pose, 0.0, 0.5, 0.25)
        right_p = _step_unicycle(pose, 0.0, -0.5, 0.25)
        lx = pose.x + 0.40 * math.cos(left_p.yaw)
        ly = pose.y + 0.40 * math.sin(left_p.yaw)
        rx = pose.x + 0.40 * math.cos(right_p.yaw)
        ry = pose.y + 0.40 * math.sin(right_p.yaw)
        cl = _surface_clearance(world, lx, ly, dp_now, dyn_r)
        cr = _surface_clearance(world, rx, ry, dp_now, dyn_r)
        turn_w = 1.8 if cl >= cr else -1.8
        return max(-0.08, v_cur - a_max * dt), turn_w, viz_arcs

    return best_u[0], best_u[1], viz_arcs


def _simulate_controller(
    controller: str,
    display_name: str,
    world: World2D,
    ref_path: Sequence[Tuple[float, float]],
    start_pose: Pose2D,
    dyn_obs: Optional[DynamicObstacle],
    static_grid: Optional[OccupancyGrid] = None,
    static_dist: Optional[Sequence[float]] = None,
    dt: float = 0.05,
    max_time_s: float = 42.0,
    goal_tol: float = 0.26,
    v_max: float = 0.45,
    w_max: float = 2.0,
    a_max: float = 1.0,
    alpha_max: float = 3.2,
    frame_stride: int = 4,
) -> TrackResult:
    pose = start_pose
    v_cur = 0.0
    w_cur = 0.0
    goal = ref_path[-1]
    nearest_idx = 0

    # PID state
    int_err = 0.0
    prev_err = 0.0

    # Metrics
    cte_sq_sum = 0.0
    max_cte = 0.0
    ticks = 0
    collision_ticks = 0
    collision_events = 0
    in_collision = False
    min_clearance = float("inf")
    traveled = 0.0
    reached = False
    frames: List[Dict[str, object]] = []

    max_ticks = int(round(max_time_s / dt))
    for tick in range(max_ticks):
        t = tick * dt
        dyn_pos = dyn_obs.position_at(t) if dyn_obs is not None else None
        dyn_r = dyn_obs.radius if dyn_obs is not None else 0.0

        nearest_idx, u_cte, s_cte = _nearest_path_point(pose.x, pose.y, ref_path, nearest_idx)
        clr = _surface_clearance(world, pose.x, pose.y, dyn_pos, dyn_r)

        ticks += 1
        cte_sq_sum += u_cte * u_cte
        if u_cte > max_cte:
            max_cte = u_cte
        if clr < min_clearance:
            min_clearance = clr

        if clr < 0.0:
            collision_ticks += 1
            if not in_collision:
                collision_events += 1
                in_collision = True
        else:
            in_collision = False

        dist_goal = math.hypot(goal[0] - pose.x, goal[1] - pose.y)
        viz_arcs: List[List[List[float]]] = []

        if dist_goal <= goal_tol:
            reached = True
            frames.append(
                {
                    "t": round(t, 2),
                    "x": round(pose.x, 3),
                    "y": round(pose.y, 3),
                    "yaw": round(pose.yaw, 3),
                    "v": round(v_cur, 3),
                    "w": round(w_cur, 3),
                    "cte": round(u_cte, 3),
                    "clr": round(clr, 3),
                    "collision": clr < 0.0,
                    "dyn": [round(dyn_pos[0], 3), round(dyn_pos[1], 3)] if dyn_pos else None,
                    "arcs": [],
                }
            )
            break

        if controller == "pid":
            target = _lookahead_point(pose.x, pose.y, ref_path, nearest_idx, 0.35)
            heading_err = normalize_angle(math.atan2(target[1] - pose.y, target[0] - pose.x) - pose.yaw)
            err = heading_err - 0.85 * s_cte
            int_err = _clamp(int_err + err * dt, -1.2, 1.2)
            deriv = (err - prev_err) / dt
            prev_err = err
            cmd_w = _clamp(2.6 * err + 0.12 * int_err + 0.18 * deriv, -w_max, w_max)
            cmd_v = v_max * max(0.20, math.cos(min(abs(heading_err), math.pi * 0.48)))
            if dist_goal < 0.55:
                cmd_v = min(cmd_v, max(0.14, 0.7 * dist_goal))
        elif controller == "pure_pursuit":
            ld = _clamp(0.45 + 0.3 * v_cur, 0.35, 0.65)
            target = _lookahead_point(pose.x, pose.y, ref_path, nearest_idx, ld)
            dx = target[0] - pose.x
            dy = target[1] - pose.y
            local_x = math.cos(-pose.yaw) * dx - math.sin(-pose.yaw) * dy
            local_y = math.sin(-pose.yaw) * dx + math.cos(-pose.yaw) * dy
            l2 = max(0.08, dx * dx + dy * dy)
            curvature = (2.0 * local_y) / l2
            cmd_v = v_max * (0.55 if abs(curvature) > 1.8 or local_x < 0.0 else 1.0)
            if dist_goal < 0.55:
                cmd_v = min(cmd_v, max(0.14, 0.7 * dist_goal))
            if local_x < -0.05:
                # Target behind robot: turn crisply toward it
                cmd_w = math.copysign(min(w_max, 1.6), local_y if abs(local_y) > 1e-4 else 1.0)
                cmd_v = 0.08
            else:
                cmd_w = _clamp(cmd_v * curvature, -w_max, w_max)
        elif controller == "dwa":
            assert static_grid is not None and static_dist is not None
            look_dist = 0.95
            target = _lookahead_point(pose.x, pose.y, ref_path, nearest_idx, look_dist)
            # Advance target past unexpected blocker so DWA arcs smoothly around it
            if dyn_pos is not None:
                while (
                    math.hypot(target[0] - dyn_pos[0], target[1] - dyn_pos[1])
                    < dyn_r + world.robot_radius + 0.45
                    and look_dist < 2.4
                ):
                    look_dist += 0.35
                    target = _lookahead_point(pose.x, pose.y, ref_path, nearest_idx, look_dist)
            cmd_v, cmd_w, viz_arcs = _dwa_control(
                pose=pose,
                v_cur=v_cur,
                w_cur=w_cur,
                target=target,
                goal=goal,
                ref_path=ref_path,
                world=world,
                static_grid=static_grid,
                static_dist=static_dist,
                dyn_obs=dyn_obs,
                t_now=t,
                dt=0.14,
                v_max=v_max,
                w_max=w_max,
                a_max=a_max,
                alpha_max=alpha_max,
            )
        else:
            raise ValueError(f"Unknown controller '{controller}'")

        if tick % frame_stride == 0:
            frames.append(
                {
                    "t": round(t, 2),
                    "x": round(pose.x, 3),
                    "y": round(pose.y, 3),
                    "yaw": round(pose.yaw, 3),
                    "v": round(v_cur, 3),
                    "w": round(w_cur, 3),
                    "cte": round(u_cte, 3),
                    "clr": round(clr, 3),
                    "collision": clr < 0.0,
                    "dyn": [round(dyn_pos[0], 3), round(dyn_pos[1], 3)] if dyn_pos else None,
                    "arcs": viz_arcs,
                }
            )

        # Apply accel limits for realistic differential-drive dynamics
        dv = _clamp(cmd_v - v_cur, -a_max * dt, a_max * dt)
        dw = _clamp(cmd_w - w_cur, -alpha_max * dt, alpha_max * dt)
        v_cur = _clamp(v_cur + dv, -0.10, v_max)
        w_cur = _clamp(w_cur + dw, -w_max, w_max)

        next_pose = _step_unicycle(pose, v_cur, w_cur, dt)
        traveled += math.hypot(next_pose.x - pose.x, next_pose.y - pose.y)
        pose = next_pose

    completion_time = (ticks - 1) * dt
    cte_rmse = math.sqrt(cte_sq_sum / max(1, ticks))
    return TrackResult(
        controller=controller,
        display_name=display_name,
        reached_goal=reached,
        completion_time_s=completion_time,
        cte_rmse_m=cte_rmse,
        max_cte_m=max_cte,
        collisions=collision_events,
        collision_ticks=collision_ticks,
        min_clearance_m=min_clearance if math.isfinite(min_clearance) else 0.0,
        path_length_m=traveled,
        frames=frames,
    )


def _place_dynamic_obstacle(
    world: World2D,
    ref_path: Sequence[Tuple[float, float]],
) -> DynamicObstacle:
    """Place an unexpected obstacle right across the widest mid-segment of ref_path."""
    n = len(ref_path)
    best_i = n // 2
    best_clr = -1.0
    for i in range(int(n * 0.35), int(n * 0.72)):
        px, py = ref_path[i]
        c = world.min_clearance(px, py)
        if c > best_clr:
            best_clr = c
            best_i = i
    px, py = ref_path[best_i]
    j = min(n - 1, best_i + 2)
    tx = ref_path[j][0] - ref_path[best_i][0]
    ty = ref_path[j][1] - ref_path[best_i][1]
    tlen = max(1e-6, math.hypot(tx, ty))
    # Tiny slow sway perpendicular to the path around the blocker point
    nx, ny = -ty / tlen, tx / tlen
    return DynamicObstacle(
        cx=px,
        cy=py,
        radius=0.22,
        amp_x=0.12 * nx,
        amp_y=0.12 * ny,
        omega=0.25,
        phase=0.0,
    )


def run_controller_bakeoff(
    world: World2D,
    resolution: float = 0.10,
    enable_dynamic_obstacle: bool = True,
    start_pose: Optional[Pose2D] = None,
    goal: Optional[Tuple[float, float]] = None,
) -> Dict[str, object]:
    """Run PID vs Pure Pursuit vs DWA-lite tracking the same global reference path."""
    sp = world.default_track_start if start_pose is None else start_pose
    gp = world.default_track_goal if goal is None else goal
    grid = world.to_occupancy_grid(resolution=resolution, inflation_radius=0.0)
    plan_res, _ = plan_inflation_astar_los(world, grid, (sp.x, sp.y), gp)
    if not plan_res.success:
        raise RuntimeError(f"Failed to plan reference path for tracking bake-off: {plan_res.notes}")

    ref_path = densify_path(plan_res.path_world, spacing=0.08)
    # Orient robot toward initial path tangent so all controllers start fairly
    if len(ref_path) >= 2:
        init_yaw = math.atan2(ref_path[1][1] - ref_path[0][1], ref_path[1][0] - ref_path[0][0])
        sp = Pose2D(sp.x, sp.y, init_yaw)

    dyn_obs = _place_dynamic_obstacle(world, ref_path) if enable_dynamic_obstacle else None
    max_t = 55.0 if world.name == "maze_warehouse" else 36.0
    # Fine 0.05m static distance map makes DWA arc checks O(1) and super fast
    dwa_grid = world.to_occupancy_grid(resolution=0.05, inflation_radius=0.0)
    dwa_dist = compute_distance_map(dwa_grid, max_dist=1.8)

    r_pid = _simulate_controller("pid", "PID", world, ref_path, sp, dyn_obs, max_time_s=max_t)
    r_pp = _simulate_controller("pure_pursuit", "Pure Pursuit", world, ref_path, sp, dyn_obs, max_time_s=max_t)
    r_dwa = _simulate_controller(
        "dwa", "DWA-lite", world, ref_path, sp, dyn_obs,
        static_grid=dwa_grid, static_dist=dwa_dist, max_time_s=max_t,
    )

    results = [r_pid, r_pp, r_dwa]
    return {
        "enable_dynamic_obstacle": enable_dynamic_obstacle,
        "dynamic_obstacle_radius": dyn_obs.radius if dyn_obs else 0.0,
        "dynamic_obstacle_center": [round(dyn_obs.cx, 3), round(dyn_obs.cy, 3)] if dyn_obs else None,
        "reference_path": [[round(x, 3), round(y, 3)] for x, y in ref_path[::2]] + [
            [round(ref_path[-1][0], 3), round(ref_path[-1][1], 3)]
        ],
        "start_pose": [round(sp.x, 3), round(sp.y, 3), round(sp.yaw, 3)],
        "goal": [round(gp[0], 3), round(gp[1], 3)],
        "results": results,
        "summaries": [r.to_summary_dict() for r in results],
        "viewer_results": [
            {
                **r.to_summary_dict(),
                "frames": r.frames,
            }
            for r in results
        ],
    }
