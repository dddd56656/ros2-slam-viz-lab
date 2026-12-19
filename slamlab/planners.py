"""Five-algorithm 2D path planning bake-off with step-by-step exploration traces.

Algorithms:
1. BFS (4-connected, unit hop cost)
2. Dijkstra (8-connected, corner-cutting guard, exact Euclidean step weights)
3. A* (octile heuristic, 8-connected, same graph as Dijkstra -> provably optimal)
4. Inflation-Costmap A* + Line-of-Sight (LOS) Smoothing
   (explicitly fixes course Ch7.4 Astar.py bugs: fresh open/closed state per run,
   O(log N) heapq priority queue, append+reverse path reconstruction, safe
   PlanResult(success=False) instead of implicit None crash, inflation safety
   margin, and corner-cutting prevention)
5. RRT (deterministic seeded Rapidly-exploring Random Tree in continuous 2D)
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import heapq
import math
import random
import time
from typing import Dict, List, Optional, Sequence, Tuple

from .world import OccupancyGrid, World2D

_SQRT2 = math.sqrt(2.0)
_NEIGHBORS_4 = ((1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0))
_NEIGHBORS_8 = (
    (1, 0, 1.0),
    (-1, 0, 1.0),
    (0, 1, 1.0),
    (0, -1, 1.0),
    (1, 1, _SQRT2),
    (1, -1, _SQRT2),
    (-1, 1, _SQRT2),
    (-1, -1, _SQRT2),
)


@dataclass
class PlanResult:
    """Unified planner output contract (never returns None on failure)."""

    algorithm: str
    display_name: str
    success: bool
    path_world: List[Tuple[float, float]] = field(default_factory=list)
    raw_path_world: List[Tuple[float, float]] = field(default_factory=list)
    nodes_expanded: int = 0
    path_length_m: float = 0.0
    min_clearance_m: float = 0.0
    runtime_ms: float = 0.0
    cost_grid: float = float("inf")
    explored_trace: List[List[int]] = field(default_factory=list)
    tree_edges: List[List[float]] = field(default_factory=list)
    notes: str = ""

    def to_summary_dict(self) -> Dict[str, object]:
        return {
            "algorithm": self.algorithm,
            "display_name": self.display_name,
            "success": self.success,
            "nodes_expanded": self.nodes_expanded,
            "waypoints": len(self.path_world),
            "raw_waypoints": len(self.raw_path_world) if self.raw_path_world else len(self.path_world),
            "path_length_m": round(self.path_length_m, 4),
            "min_clearance_m": round(self.min_clearance_m, 4),
            "runtime_ms": round(self.runtime_ms, 3),
            "cost_grid": round(self.cost_grid, 4) if math.isfinite(self.cost_grid) else None,
            "notes": self.notes,
        }

    def to_viewer_dict(self, max_trace: int = 2400, max_edges: int = 1200) -> Dict[str, object]:
        d = self.to_summary_dict()
        d["path"] = [[round(x, 3), round(y, 3)] for x, y in self.path_world]
        d["raw_path"] = [[round(x, 3), round(y, 3)] for x, y in self.raw_path_world]
        if len(self.explored_trace) > max_trace:
            stride = len(self.explored_trace) / max_trace
            trace = [self.explored_trace[int(i * stride)] for i in range(max_trace - 1)]
            trace.append(self.explored_trace[-1])
        else:
            trace = self.explored_trace
        d["explored"] = trace
        d["tree_edges"] = self.tree_edges[:max_edges]
        return d


def path_length(path: Sequence[Tuple[float, float]]) -> float:
    if len(path) < 2:
        return 0.0
    total = 0.0
    for (x0, y0), (x1, y1) in zip(path[:-1], path[1:]):
        total += math.hypot(x1 - x0, y1 - y0)
    return total


def measure_path_clearance(
    world: World2D,
    path: Sequence[Tuple[float, float]],
    sample_step: float = 0.04,
) -> float:
    """Densely measure minimum surface clearance from continuous path to world obstacles."""
    if not path:
        return 0.0
    best = float("inf")
    if len(path) == 1:
        return world.min_clearance(path[0][0], path[0][1])
    for (x0, y0), (x1, y1) in zip(path[:-1], path[1:]):
        seg_len = math.hypot(x1 - x0, y1 - y0)
        steps = max(1, int(math.ceil(seg_len / sample_step)))
        for i in range(steps + 1):
            t = i / steps
            x = x0 + (x1 - x0) * t
            y = y0 + (y1 - y0) * t
            d = world.min_clearance(x, y)
            if d < best:
                best = d
    return best


def compute_distance_map(grid: OccupancyGrid, max_dist: float = 2.0) -> List[float]:
    """Multi-source BFS Euclidean distance transform from occupied cells (meters)."""
    w, h = grid.width, grid.height
    res = grid.resolution
    dist = [max_dist] * (w * h)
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
        for nx, ny, _ in _NEIGHBORS_4:
            tx, ty = cx + nx, cy + ny
            if not (0 <= tx < w and 0 <= ty < h):
                continue
            nidx = ty * w + tx
            d = math.hypot(tx - ox, ty - oy) * res
            if d < dist[nidx] and d <= max_dist:
                dist[nidx] = d
                src_x[nidx] = ox
                src_y[nidx] = oy
                q.append((tx, ty))
    return dist


def build_inflation_costmap(
    grid: OccupancyGrid,
    robot_radius: float = 0.14,
    safety_margin: float = 0.10,
    inflation_radius: float = 0.65,
    cost_scaling: float = 4.0,
    decay: float = 4.5,
) -> Tuple[List[float], List[bool], List[float]]:
    """Build Nav2-style inflation costmap: (extra_penalty, lethal_mask, dist_map_m).

    - Cells with dist <= inscribed_radius (robot_radius + safety_margin) are LETHAL.
    - Cells in (inscribed_radius, inflation_radius] receive exponential decay cost.
    """
    inscribed = robot_radius + safety_margin
    dist_map = compute_distance_map(grid, max_dist=max(inflation_radius + 0.5, 1.5))
    n = grid.width * grid.height
    penalties = [0.0] * n
    lethal = [False] * n
    for i, d in enumerate(dist_map):
        if grid.data[i] >= 50 or d <= inscribed:
            lethal[i] = True
            penalties[i] = float("inf")
        elif d <= inflation_radius:
            penalties[i] = cost_scaling * math.exp(-decay * (d - inscribed))
    return penalties, lethal, dist_map


def octile_heuristic(x0: int, y0: int, x1: int, y1: int) -> float:
    """Exact admissible 8-connected octile heuristic."""
    dx = abs(x1 - x0)
    dy = abs(y1 - y0)
    return (dx + dy) + (_SQRT2 - 2.0) * min(dx, dy)


def _reconstruct_grid_path(
    came_from: Dict[Tuple[int, int], Tuple[int, int]],
    goal: Tuple[int, int],
    grid: OccupancyGrid,
) -> List[Tuple[float, float]]:
    # Uses append() + reverse() (fixes O(N^2) insert(0) from Ch7.4 Astar.py)
    cells: List[Tuple[int, int]] = []
    cur: Optional[Tuple[int, int]] = goal
    while cur is not None:
        cells.append(cur)
        cur = came_from.get(cur)
    cells.reverse()
    return [grid.grid_to_world(gx, gy) for gx, gy in cells]


def _can_move_8(
    grid: OccupancyGrid,
    cx: int,
    cy: int,
    dx: int,
    dy: int,
    lethal: Optional[Sequence[bool]] = None,
) -> bool:
    nx, ny = cx + dx, cy + dy
    if not grid.in_bounds(nx, ny):
        return False
    w = grid.width
    blocked = (lambda x, y: lethal[y * w + x]) if lethal is not None else grid.is_occupied
    if blocked(nx, ny):
        return False
    # Prevent diagonal corner cutting through touching obstacle corners
    if dx != 0 and dy != 0:
        if blocked(cx + dx, cy) or blocked(cx, cy + dy):
            return False
    return True


def plan_bfs(
    world: World2D,
    grid: OccupancyGrid,
    start: Tuple[float, float],
    goal: Tuple[float, float],
) -> PlanResult:
    """4-connected Breadth-First Search on occupancy grid."""
    t0 = time.perf_counter()
    s = grid.world_to_grid(*start)
    g = grid.world_to_grid(*goal)
    if not grid.in_bounds(*s) or not grid.in_bounds(*g) or grid.is_occupied(*s) or grid.is_occupied(*g):
        return PlanResult(
            "bfs", "BFS (4-connected)", False,
            runtime_ms=(time.perf_counter() - t0) * 1000.0,
            notes="Start or goal cell is occupied/out of bounds.",
        )

    q: deque[Tuple[int, int]] = deque([s])
    came_from: Dict[Tuple[int, int], Tuple[int, int]] = {}
    visited = {s}
    explored: List[List[int]] = []
    found = False
    hops: Dict[Tuple[int, int], int] = {s: 0}

    while q:
        cur = q.popleft()
        explored.append([cur[0], cur[1]])
        if cur == g:
            found = True
            break
        cx, cy = cur
        for dx, dy, _ in _NEIGHBORS_4:
            nx, ny = cx + dx, cy + dy
            nxt = (nx, ny)
            if nxt in visited or not grid.in_bounds(nx, ny) or grid.is_occupied(nx, ny):
                continue
            visited.add(nxt)
            came_from[nxt] = cur
            hops[nxt] = hops[cur] + 1
            q.append(nxt)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    if not found:
        return PlanResult(
            "bfs", "BFS (4-connected)", False,
            nodes_expanded=len(explored),
            runtime_ms=elapsed_ms,
            explored_trace=explored,
            notes="No 4-connected path found.",
        )

    pts = _reconstruct_grid_path(came_from, g, grid)
    pts[0] = start
    pts[-1] = goal
    return PlanResult(
        algorithm="bfs",
        display_name="BFS (4-connected)",
        success=True,
        path_world=pts,
        raw_path_world=list(pts),
        nodes_expanded=len(explored),
        path_length_m=path_length(pts),
        min_clearance_m=measure_path_clearance(world, pts),
        runtime_ms=elapsed_ms,
        cost_grid=float(hops[g]),
        explored_trace=explored,
        notes="Optimal only in 4-connected Manhattan hops; ignores clearance.",
    )


def _plan_weighted_grid(
    world: World2D,
    grid: OccupancyGrid,
    start: Tuple[float, float],
    goal: Tuple[float, float],
    algorithm: str,
    display_name: str,
    use_heuristic: bool,
    penalties: Optional[Sequence[float]] = None,
    lethal: Optional[Sequence[bool]] = None,
    notes: str = "",
) -> PlanResult:
    t0 = time.perf_counter()
    s = grid.world_to_grid(*start)
    g = grid.world_to_grid(*goal)
    w = grid.width

    def is_blocked(cell: Tuple[int, int]) -> bool:
        if not grid.in_bounds(*cell):
            return True
        if lethal is not None:
            return lethal[cell[1] * w + cell[0]]
        return grid.is_occupied(*cell)

    if is_blocked(s) or is_blocked(g):
        return PlanResult(
            algorithm, display_name, False,
            runtime_ms=(time.perf_counter() - t0) * 1000.0,
            notes="Start or goal cell is blocked/inside lethal inflation zone.",
        )

    # Fresh heap, g_score, closed set every call (fixes Ch7.4 Astar.py state leak bug).
    counter = 0
    g_score: Dict[Tuple[int, int], float] = {s: 0.0}
    came_from: Dict[Tuple[int, int], Tuple[int, int]] = {}
    closed = set()
    h0 = octile_heuristic(s[0], s[1], g[0], g[1]) if use_heuristic else 0.0
    heap: List[Tuple[float, float, int, Tuple[int, int]]] = [(h0, h0, counter, s)]
    explored: List[List[int]] = []
    found = False

    while heap:
        _, _, _, cur = heapq.heappop(heap)
        if cur in closed:
            continue
        closed.add(cur)
        explored.append([cur[0], cur[1]])
        if cur == g:
            found = True
            break

        cx, cy = cur
        base_g = g_score[cur]
        for dx, dy, step_cost in _NEIGHBORS_8:
            if not _can_move_8(grid, cx, cy, dx, dy, lethal=lethal):
                continue
            nxt = (cx + dx, cy + dy)
            if nxt in closed:
                continue
            extra = penalties[nxt[1] * w + nxt[0]] if penalties is not None else 0.0
            tentative_g = base_g + step_cost + extra
            if tentative_g < g_score.get(nxt, float("inf")):
                g_score[nxt] = tentative_g
                came_from[nxt] = cur
                h = octile_heuristic(nxt[0], nxt[1], g[0], g[1]) if use_heuristic else 0.0
                counter += 1
                # Slight tie-break on h preserves strict optimality since admissible h
                heapq.heappush(heap, (tentative_g + h, h, counter, nxt))

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    if not found:
        return PlanResult(
            algorithm, display_name, False,
            nodes_expanded=len(explored),
            runtime_ms=elapsed_ms,
            explored_trace=explored,
            notes="No valid path found (safe non-None failure result).",
        )

    pts = _reconstruct_grid_path(came_from, g, grid)
    pts[0] = start
    pts[-1] = goal
    return PlanResult(
        algorithm=algorithm,
        display_name=display_name,
        success=True,
        path_world=pts,
        raw_path_world=list(pts),
        nodes_expanded=len(explored),
        path_length_m=path_length(pts),
        min_clearance_m=measure_path_clearance(world, pts),
        runtime_ms=elapsed_ms,
        cost_grid=g_score[g],
        explored_trace=explored,
        notes=notes,
    )


def plan_dijkstra(
    world: World2D,
    grid: OccupancyGrid,
    start: Tuple[float, float],
    goal: Tuple[float, float],
) -> PlanResult:
    """Optimal 8-connected Dijkstra search (NavFn default when use_astar=false)."""
    return _plan_weighted_grid(
        world, grid, start, goal,
        algorithm="dijkstra",
        display_name="Dijkstra (8-connected)",
        use_heuristic=False,
        notes="Optimal 8-connected cost; explores uniformly in all directions.",
    )


def plan_astar_octile(
    world: World2D,
    grid: OccupancyGrid,
    start: Tuple[float, float],
    goal: Tuple[float, float],
) -> PlanResult:
    """Optimal 8-connected A* with exact admissible octile heuristic."""
    return _plan_weighted_grid(
        world, grid, start, goal,
        algorithm="astar_octile",
        display_name="A* (octile)",
        use_heuristic=True,
        notes="Exact octile heuristic; matches Dijkstra cost with fewer expansions.",
    )


def _segment_is_safe(
    world: World2D,
    p0: Tuple[float, float],
    p1: Tuple[float, float],
    min_clearance: float,
    step: float = 0.04,
) -> bool:
    dist = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
    steps = max(1, int(math.ceil(dist / step)))
    for i in range(steps + 1):
        t = i / steps
        x = p0[0] + (p1[0] - p0[0]) * t
        y = p0[1] + (p1[1] - p0[1]) * t
        if not world.is_collision_free(x, y, radius=min_clearance):
            return False
    return True


def smooth_path_los(
    world: World2D,
    raw_path: Sequence[Tuple[float, float]],
    min_clearance: float,
    sample_step: float = 0.04,
) -> List[Tuple[float, float]]:
    """Greedy Line-of-Sight string-pulling smoother preserving obstacle clearance."""
    if len(raw_path) <= 2:
        return list(raw_path)
    smoothed: List[Tuple[float, float]] = [raw_path[0]]
    idx = 0
    n = len(raw_path)
    while idx < n - 1:
        far = n - 1
        while far > idx + 1:
            if _segment_is_safe(world, raw_path[idx], raw_path[far], min_clearance, sample_step):
                break
            far -= 1
        smoothed.append(raw_path[far])
        idx = far
    return smoothed


def plan_inflation_astar_los(
    world: World2D,
    grid: OccupancyGrid,
    start: Tuple[float, float],
    goal: Tuple[float, float],
    safety_margin: float = 0.08,
    inflation_radius: float = 0.65,
) -> Tuple[PlanResult, List[float]]:
    """Nav2-style Inflation-Costmap A* + LOS Smoothing (fixes Ch7.4 Astar.py)."""
    t0 = time.perf_counter()
    penalties, lethal, dist_map = build_inflation_costmap(
        grid,
        robot_radius=world.robot_radius,
        safety_margin=safety_margin,
        inflation_radius=inflation_radius,
    )
    res = _plan_weighted_grid(
        world, grid, start, goal,
        algorithm="inflation_astar_los",
        display_name="Inflation-A* + LOS",
        use_heuristic=True,
        penalties=penalties,
        lethal=lethal,
        notes="Fixes Ch7.4 Astar.py: heapq, fresh state, safe failure, inflation margin & LOS.",
    )
    # Build visual normalized costmap 0..1 (1 = lethal, 0 = free)
    viz_cost: List[float] = []
    inscribed = world.robot_radius + safety_margin
    for i, d in enumerate(dist_map):
        if lethal[i]:
            viz_cost.append(1.0)
        elif d <= inflation_radius:
            ratio = 1.0 - (d - inscribed) / max(1e-6, inflation_radius - inscribed)
            viz_cost.append(round(0.2 + 0.75 * ratio * ratio, 3))
        else:
            viz_cost.append(0.0)

    if not res.success:
        res.runtime_ms = (time.perf_counter() - t0) * 1000.0
        return res, viz_cost

    # Maintain at least inscribed clearance during LOS string-pulling (falls back to robot_radius+0.02)
    los_clearance = world.robot_radius + safety_margin
    smoothed = smooth_path_los(world, res.path_world, min_clearance=los_clearance)
    if measure_path_clearance(world, smoothed) < world.robot_radius:
        smoothed = list(res.path_world)

    res.raw_path_world = list(res.path_world)
    res.path_world = smoothed
    res.path_length_m = path_length(smoothed)
    res.min_clearance_m = measure_path_clearance(world, smoothed)
    res.runtime_ms = (time.perf_counter() - t0) * 1000.0
    return res, viz_cost


def plan_rrt(
    world: World2D,
    start: Tuple[float, float],
    goal: Tuple[float, float],
    seed: int = 42,
    max_iter: int = 3500,
    step_size: float = 0.45,
    goal_bias: float = 0.14,
    goal_thresh: float = 0.45,
    safety_margin: float = 0.06,
) -> PlanResult:
    """Deterministic seeded continuous 2D Rapidly-exploring Random Tree (RRT)."""
    t0 = time.perf_counter()
    min_clr = world.robot_radius + safety_margin
    if not world.is_collision_free(start[0], start[1], radius=world.robot_radius) or not world.is_collision_free(
        goal[0], goal[1], radius=world.robot_radius
    ):
        return PlanResult(
            "rrt", "RRT (seeded)", False,
            runtime_ms=(time.perf_counter() - t0) * 1000.0,
            notes="Start or goal collides with obstacle.",
        )

    rng = random.Random(seed)
    nodes: List[Tuple[float, float]] = [start]
    parents: List[int] = [-1]
    tree_edges: List[List[float]] = []
    goal_idx: Optional[int] = None

    margin_box = min_clr + 0.02
    x_lo, x_hi = world.min_x + margin_box, world.max_x - margin_box
    y_lo, y_hi = world.min_y + margin_box, world.max_y - margin_box

    for _ in range(max_iter):
        if rng.random() < goal_bias:
            rx, ry = goal
        else:
            rx = rng.uniform(x_lo, x_hi)
            ry = rng.uniform(y_lo, y_hi)

        # Nearest neighbor
        nearest_i = 0
        best_d2 = float("inf")
        for idx, (nx, ny) in enumerate(nodes):
            d2 = (nx - rx) ** 2 + (ny - ry) ** 2
            if d2 < best_d2:
                best_d2 = d2
                nearest_i = idx

        nx, ny = nodes[nearest_i]
        dist = math.sqrt(best_d2)
        if dist < 1e-6:
            continue
        scale = min(step_size, dist) / dist
        qx = nx + (rx - nx) * scale
        qy = ny + (ry - ny) * scale

        if not _segment_is_safe(world, (nx, ny), (qx, qy), min_clearance=min_clr, step=0.06):
            continue

        new_i = len(nodes)
        nodes.append((qx, qy))
        parents.append(nearest_i)
        tree_edges.append([round(nx, 3), round(ny, 3), round(qx, 3), round(qy, 3)])

        if math.hypot(qx - goal[0], qy - goal[1]) <= goal_thresh:
            if _segment_is_safe(world, (qx, qy), goal, min_clearance=min_clr, step=0.06):
                goal_idx = len(nodes)
                nodes.append(goal)
                parents.append(new_i)
                tree_edges.append([round(qx, 3), round(qy, 3), round(goal[0], 3), round(goal[1], 3)])
                break

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    if goal_idx is None:
        return PlanResult(
            "rrt", "RRT (seeded)", False,
            nodes_expanded=len(nodes),
            runtime_ms=elapsed_ms,
            tree_edges=tree_edges,
            notes=f"Reached max_iter={max_iter} without connecting goal.",
        )

    pts: List[Tuple[float, float]] = []
    cur = goal_idx
    while cur != -1:
        pts.append(nodes[cur])
        cur = parents[cur]
    pts.reverse()
    length = path_length(pts)
    return PlanResult(
        algorithm="rrt",
        display_name="RRT (seeded)",
        success=True,
        path_world=pts,
        raw_path_world=list(pts),
        nodes_expanded=len(nodes),
        path_length_m=length,
        min_clearance_m=measure_path_clearance(world, pts),
        runtime_ms=elapsed_ms,
        cost_grid=length,
        tree_edges=tree_edges,
        notes=f"Probabilistically complete, seeded (seed={seed}), non-optimal path.",
    )


def run_planner_bakeoff(
    world: World2D,
    resolution: float = 0.10,
    start: Optional[Tuple[float, float]] = None,
    goal: Optional[Tuple[float, float]] = None,
    seed: int = 42,
) -> Dict[str, object]:
    """Run all 5 planners on identical world/start/goal and return full bake-off."""
    s = world.default_plan_start if start is None else start
    g = world.default_plan_goal if goal is None else goal
    grid = world.to_occupancy_grid(resolution=resolution, inflation_radius=0.0)

    r_bfs = plan_bfs(world, grid, s, g)
    r_dij = plan_dijkstra(world, grid, s, g)
    r_ast = plan_astar_octile(world, grid, s, g)
    r_inf, viz_cost = plan_inflation_astar_los(world, grid, s, g)
    r_rrt = plan_rrt(world, s, g, seed=seed)

    results = [r_bfs, r_dij, r_ast, r_inf, r_rrt]
    return {
        "start": [round(s[0], 3), round(s[1], 3)],
        "goal": [round(g[0], 3), round(g[1], 3)],
        "grid_meta": {
            "width": grid.width,
            "height": grid.height,
            "resolution": grid.resolution,
            "origin_x": grid.origin_x,
            "origin_y": grid.origin_y,
        },
        "occ_data": grid.data,
        "costmap": viz_cost,
        "results": results,
        "summaries": [r.to_summary_dict() for r in results],
        "viewer_results": [r.to_viewer_dict() for r in results],
    }
