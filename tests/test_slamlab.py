"""Comprehensive unittest + pytest-compatible suite for ros2-slam-viz-lab."""

from __future__ import annotations

import math
from pathlib import Path
import re
import tempfile
import unittest

from slamlab.controllers import run_controller_bakeoff
from slamlab.mcl_localizer import low_variance_resample, Particle, run_mcl_session
from slamlab.occupancy_slam import (
    LogOddsMap,
    bresenham_line,
    parse_map_yaml,
    parse_pgm,
    run_slam_session,
)
from slamlab.planners import (
    plan_astar_octile,
    plan_dijkstra,
    plan_inflation_astar_los,
    plan_rrt,
    run_planner_bakeoff,
)
from slamlab.viewer import build_theater_html
from slamlab.world import LidarSimulator, Pose2D, create_world


class TestWorldAndLidar(unittest.TestCase):
    def test_both_worlds_have_safe_home_and_waypoints(self) -> None:
        for name in ("patrol_office", "maze_warehouse"):
            world = create_world(name)
            self.assertTrue(
                world.is_collision_free(world.home_pose.x, world.home_pose.y),
                f"{name} home pose collides",
            )
            for wp in world.waypoints:
                self.assertTrue(
                    world.is_collision_free(wp.x, wp.y),
                    f"{name} waypoint {wp.label} ({wp.x}, {wp.y}) collides",
                )

    def test_lidar_noise_dropout_and_outliers(self) -> None:
        world = create_world("patrol_office")
        clean = LidarSimulator(num_beams=72, range_noise_std=0.0, dropout_prob=0.0, outlier_prob=0.0, seed=1)
        noisy = LidarSimulator(num_beams=72, range_noise_std=0.03, dropout_prob=0.25, outlier_prob=0.25, seed=1)
        sc_clean = clean.scan(world, world.home_pose)
        sc_noisy = noisy.scan(world, world.home_pose)

        self.assertEqual(len(sc_clean.ranges), 72)
        self.assertTrue(all(sc_clean.valid_mask))
        # With 25% dropout probability we expect at least one dropped beam
        self.assertTrue(any(not ok for ok in sc_noisy.valid_mask))
        diffs = [abs(a - b) for a, b in zip(sc_clean.ranges, sc_noisy.ranges)]
        self.assertGreater(max(diffs), 0.01)


class TestOccupancySLAM(unittest.TestCase):
    def test_bresenham_all_octants_and_endpoints(self) -> None:
        cases = [
            ((0, 0), (0, 0)),
            ((0, 0), (7, 0)),
            ((7, 0), (0, 0)),
            ((0, 0), (0, 7)),
            ((0, 7), (0, 0)),
            ((0, 0), (6, 6)),
            ((6, 6), (0, 0)),
            ((0, 0), (8, 3)),
            ((0, 0), (3, 8)),
            ((0, 0), (-8, 3)),
            ((0, 0), (-3, -8)),
            ((5, -2), (-4, 7)),
        ]
        for (x0, y0), (x1, y1) in cases:
            pts = bresenham_line(x0, y0, x1, y1)
            self.assertEqual(pts[0], (x0, y0))
            self.assertEqual(pts[-1], (x1, y1))
            expected_len = max(abs(x1 - x0), abs(y1 - y0)) + 1
            self.assertEqual(len(pts), expected_len)
            for (ax, ay), (bx, by) in zip(pts[:-1], pts[1:]):
                self.assertLessEqual(abs(bx - ax), 1)
                self.assertLessEqual(abs(by - ay), 1)

    def test_log_odds_bounds_clamping(self) -> None:
        m = LogOddsMap(width_m=4.0, height_m=4.0, resolution=0.1, l_min=-3.5, l_max=3.5)
        for _ in range(40):
            m.update_ray(20, 20, 35, 20, is_hit=True)
        self.assertLessEqual(max(m.log_odds), 3.5)
        self.assertGreaterEqual(min(m.log_odds), -3.5)
        self.assertAlmostEqual(m.log_odds[20 * m.width + 35], 3.5)
        self.assertAlmostEqual(m.log_odds[20 * m.width + 25], -3.5)

    def test_slam_iou_and_pgm_yaml_export_p5_and_p2(self) -> None:
        world = create_world("patrol_office")
        res = run_slam_session(world, resolution=0.10, num_beams=120, seed=42)
        metrics = res["metrics"]
        self.assertGreaterEqual(metrics.occ_iou, 0.55)
        self.assertGreaterEqual(metrics.tol_iou, 0.85)
        self.assertGreaterEqual(metrics.free_iou, 0.85)
        self.assertGreaterEqual(metrics.coverage, 0.80)

        mapper: LogOddsMap = res["mapper"]
        with tempfile.TemporaryDirectory() as tmp:
            p5_info = mapper.export_pgm_yaml(Path(tmp) / "map_bin", fmt="P5")
            p2_info = mapper.export_pgm_yaml(Path(tmp) / "map_txt", fmt="P2")

            magic5, w5, h5, mv5, pix5 = parse_pgm(p5_info["pgm"])
            magic2, w2, h2, mv2, pix2 = parse_pgm(p2_info["pgm"])
            self.assertEqual(magic5, "P5")
            self.assertEqual(magic2, "P2")
            self.assertEqual((w5, h5, mv5), (mapper.width, mapper.height, 255))
            self.assertEqual((w2, h2, mv2), (mapper.width, mapper.height, 255))
            self.assertEqual(pix5, pix2)
            self.assertTrue(set(pix5).issubset({0, 205, 254}))

            meta = parse_map_yaml(p5_info["yaml"])
            self.assertEqual(meta["image"], "map_bin.pgm")
            self.assertEqual(meta["mode"], "trinary")
            self.assertAlmostEqual(float(meta["resolution"]), 0.10, places=4)
            self.assertEqual(meta["origin"], [-5.0, -4.0, 0.0])
            self.assertEqual(meta["negate"], 0)
            self.assertAlmostEqual(float(meta["occupied_thresh"]), 0.65, places=2)
            self.assertAlmostEqual(float(meta["free_thresh"]), 0.25, places=2)


class TestMCLLocalizer(unittest.TestCase):
    def test_low_variance_resample_preserves_count_and_uniform_weights(self) -> None:
        import random

        pts = [
            Particle(0.0, 0.0, 0.0, 0.05),
            Particle(5.0, 5.0, 1.0, 0.90),
            Particle(1.0, 1.0, 0.5, 0.05),
        ]
        out = low_variance_resample(pts, 100, random.Random(7))
        self.assertEqual(len(out), 100)
        dominant = sum(1 for p in out if math.isclose(p.x, 5.0))
        self.assertGreater(dominant, 75)
        self.assertAlmostEqual(sum(p.weight for p in out), 1.0, places=6)

    def test_mcl_converges_and_recovers_from_kidnap(self) -> None:
        world = create_world("patrol_office")
        res = run_mcl_session(
            world,
            resolution=0.10,
            num_particles=450,
            seed=42,
            enable_kidnap=True,
        )
        m = res["metrics"]
        self.assertIsNotNone(m.convergence_step)
        self.assertIsNotNone(m.kidnap_step)
        self.assertIsNotNone(m.recovery_steps)
        self.assertLess(m.steady_pos_rmse_m, 0.40)
        self.assertGreater(m.total_injected, 0)
        self.assertLess(m.final_pos_err_m, 0.50)


class TestPlanners(unittest.TestCase):
    def test_optimality_expansion_and_inflation_clearance(self) -> None:
        for world_name in ("patrol_office", "maze_warehouse"):
            world = create_world(world_name)
            bakeoff = run_planner_bakeoff(world, resolution=0.10, seed=42)
            by_name = {r.algorithm: r for r in bakeoff["results"]}

            for alg in ("bfs", "dijkstra", "astar_octile", "inflation_astar_los", "rrt"):
                self.assertTrue(by_name[alg].success, f"{world_name} {alg} failed")

            # Optimality: A* (octile) matches Dijkstra discrete cost identically
            self.assertAlmostEqual(
                by_name["astar_octile"].cost_grid,
                by_name["dijkstra"].cost_grid,
                places=6,
            )
            # Efficiency: A* expands <= Dijkstra
            self.assertLessEqual(
                by_name["astar_octile"].nodes_expanded,
                by_name["dijkstra"].nodes_expanded,
            )
            # Safety: Inflation-Costmap A* + LOS respects robot_radius clearance
            self.assertGreaterEqual(
                by_name["inflation_astar_los"].min_clearance_m,
                world.robot_radius,
            )

    def test_rrt_is_deterministic_and_blocked_goal_returns_safe_failure(self) -> None:
        world = create_world("patrol_office")
        r1 = plan_rrt(world, world.default_plan_start, world.default_plan_goal, seed=123)
        r2 = plan_rrt(world, world.default_plan_start, world.default_plan_goal, seed=123)
        self.assertEqual(r1.path_world, r2.path_world)
        self.assertEqual(r1.nodes_expanded, r2.nodes_expanded)

        # Blocked goal inside wall MUST return PlanResult(success=False), never None/crash
        grid = world.to_occupancy_grid(resolution=0.10)
        res_dij = plan_dijkstra(world, grid, world.default_plan_start, (0.0, 4.0))
        res_ast = plan_astar_octile(world, grid, world.default_plan_start, (0.0, 4.0))
        res_inf, _ = plan_inflation_astar_los(world, grid, world.default_plan_start, (0.0, 4.0))
        for res in (res_dij, res_ast, res_inf):
            self.assertIsNotNone(res)
            self.assertFalse(res.success)

        # Repeated calls stay clean (no leaked open/closed sets)
        a1 = plan_astar_octile(world, grid, world.default_plan_start, world.default_plan_goal)
        a2 = plan_astar_octile(world, grid, world.default_plan_start, world.default_plan_goal)
        self.assertEqual(a1.nodes_expanded, a2.nodes_expanded)
        self.assertAlmostEqual(a1.cost_grid, a2.cost_grid, places=6)


class TestControllers(unittest.TestCase):
    def test_free_space_tracking_and_dwa_dynamic_obstacle_avoidance(self) -> None:
        world = create_world("patrol_office")
        clean_res = run_controller_bakeoff(world, resolution=0.10, enable_dynamic_obstacle=False)
        clean_map = {r.controller: r for r in clean_res["results"]}
        for ctrl in ("pid", "pure_pursuit", "dwa"):
            self.assertTrue(clean_map[ctrl].reached_goal, f"{ctrl} did not reach goal without obstacle")
            self.assertEqual(clean_map[ctrl].collisions, 0)
        self.assertLess(clean_map["pure_pursuit"].cte_rmse_m, 0.25)

        dyn_res = run_controller_bakeoff(world, resolution=0.10, enable_dynamic_obstacle=True)
        dyn_map = {r.controller: r for r in dyn_res["results"]}
        dwa = dyn_map["dwa"]
        self.assertTrue(dwa.reached_goal, "DWA failed to reach goal around dynamic obstacle")
        self.assertEqual(dwa.collisions, 0, "DWA collided with dynamic obstacle")
        self.assertGreaterEqual(dwa.min_clearance_m, 0.0)


class TestViewerSecurity(unittest.TestCase):
    def test_zero_cdn_and_xss_escaping(self) -> None:
        world = create_world("patrol_office")
        slam_res = run_slam_session(world, resolution=0.10, num_beams=60, seed=7, max_frames=8)
        mcl_res = run_mcl_session(world, resolution=0.10, num_particles=120, num_beams=60, seed=7)
        plan_res = run_planner_bakeoff(world, resolution=0.10, seed=7)
        track_res = run_controller_bakeoff(world, resolution=0.10, enable_dynamic_obstacle=True)

        malicious_title = '</script><img src=x onerror="alert(1)">'
        world_dict = world.to_dict()
        world_dict["name"] = malicious_title

        doc = build_theater_html(
            world_dict=world_dict,
            slam_payload=slam_res,
            mcl_payload=mcl_res,
            plan_payload=plan_res,
            track_payload=track_res,
            seed=7,
            title=malicious_title,
        )
        # Zero external CDN or remote fetches
        self.assertIsNone(re.search(r'(?i)(src|href)\s*=\s*["\']https?://', doc))
        self.assertNotIn("@import", doc)
        self.assertIsNone(re.search(r'(?i)url\(["\']?https?://', doc))
        self.assertNotIn("fetch(", doc)
        self.assertNotIn("XMLHttpRequest", doc)

        # XSS payload MUST be escaped in both HTML title and embedded JSON script block
        self.assertNotIn(malicious_title, doc)
        self.assertIn("&lt;/script&gt;", doc)
        self.assertIn("\\u003c/script\\u003e", doc)


if __name__ == "__main__":
    unittest.main()
