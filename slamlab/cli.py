"""Command-line interface for ros2-slam-viz-lab.

Subcommands: demo, slam, mcl, plan, track.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Optional, Sequence

from .controllers import run_controller_bakeoff
from .mcl_localizer import run_mcl_session
from .occupancy_slam import run_slam_session
from .planners import run_planner_bakeoff
from .viewer import build_theater_html, write_theater_html
from .world import create_world


def _print_table(headers: Sequence[str], rows: Sequence[Sequence[object]]) -> None:
    str_rows = [[str(c) for c in row] for row in rows]
    widths = [len(h) for h in headers]
    for row in str_rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))
    fmt = " | ".join(f"{{:<{w}}}" for w in widths)
    sep = "-+-".join("-" * w for w in widths)
    print(fmt.format(*headers))
    print(sep)
    for row in str_rows:
        print(fmt.format(*row))


def _cmd_slam(args: argparse.Namespace) -> int:
    world = create_world(args.world)
    res = run_slam_session(
        world=world,
        resolution=args.resolution,
        num_beams=args.beams,
        noise_std=args.noise,
        dropout_prob=args.dropout,
        outlier_prob=args.outlier,
        seed=args.seed,
    )
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    mapper = res["mapper"]
    exported = mapper.export_pgm_yaml(out_dir / f"{args.world}_map", fmt=args.pgm_format)
    m = res["metrics"]
    print(f"[SLAM] world={args.world} res={args.resolution}m poses={res['num_poses']} rays={res['rays_cast']}")
    _print_table(
        ["Metric", "Value"],
        [
            ("Occupied IoU (exact)", f"{m.occ_iou:.4f}"),
            ("Occupied Precision", f"{m.occ_precision:.4f}"),
            ("Occupied Recall", f"{m.occ_recall:.4f}"),
            ("Occupied F1", f"{m.occ_f1:.4f}"),
            ("1-Cell Tolerance IoU", f"{m.tol_iou:.4f}"),
            ("Free-Space IoU", f"{m.free_iou:.4f}"),
            ("Indoor Coverage", f"{m.coverage:.4f}"),
            ("PGM Output", f"{exported['pgm']} ({exported['format']})"),
            ("YAML Output", exported["yaml"]),
        ],
    )
    return 0


def _cmd_mcl(args: argparse.Namespace) -> int:
    world = create_world(args.world)
    res = run_mcl_session(
        world=world,
        resolution=args.resolution,
        num_particles=args.particles,
        seed=args.seed,
        enable_kidnap=not args.no_kidnap,
    )
    m = res["metrics"]
    print(f"[MCL] world={args.world} particles={m.num_particles} steps={m.total_steps}")
    _print_table(
        ["Metric", "Value"],
        [
            ("Initial Convergence Step", m.convergence_step),
            ("Kidnap Step", m.kidnap_step),
            ("Post-Kidnap Recovery Steps", m.recovery_steps),
            ("Steady Position RMSE (m)", f"{m.steady_pos_rmse_m:.4f}"),
            ("Steady Heading RMSE (deg)", f"{m.steady_heading_rmse_deg:.2f}"),
            ("Overall Position RMSE (m)", f"{m.overall_pos_rmse_m:.4f}"),
            ("Final Position Error (m)", f"{m.final_pos_err_m:.4f}"),
            ("Total Recovery Injections", m.total_injected),
        ],
    )
    return 0


def _cmd_plan(args: argparse.Namespace) -> int:
    world = create_world(args.world)
    res = run_planner_bakeoff(world=world, resolution=args.resolution, seed=args.seed)
    print(f"[PLAN] world={args.world} start={res['start']} goal={res['goal']} res={args.resolution}m")
    rows = []
    for s in res["summaries"]:
        rows.append([
            s["display_name"],
            "OK" if s["success"] else "FAIL",
            s["nodes_expanded"],
            f"{s['path_length_m']:.3f}",
            f"{s['min_clearance_m']:.3f}",
            f"{s['cost_grid']:.3f}" if s["cost_grid"] is not None else "-",
            f"{s['runtime_ms']:.2f}",
        ])
    _print_table(
        ["Algorithm", "Status", "Expanded", "Length(m)", "MinClr(m)", "GridCost", "Time(ms)"],
        rows,
    )
    return 0


def _cmd_track(args: argparse.Namespace) -> int:
    world = create_world(args.world)
    res = run_controller_bakeoff(
        world=world,
        resolution=args.resolution,
        enable_dynamic_obstacle=not args.no_dynamic_obs,
    )
    print(f"[TRACK] world={args.world} dynamic_obs={res['enable_dynamic_obstacle']}")
    rows = []
    for s in res["summaries"]:
        rows.append([
            s["display_name"],
            "YES" if s["reached_goal"] else "NO",
            f"{s['completion_time_s']:.2f}",
            f"{s['cte_rmse_m']:.4f}",
            f"{s['max_cte_m']:.4f}",
            s["collisions"],
            f"{s['min_clearance_m']:.4f}",
            f"{s['path_length_m']:.2f}",
        ])
    _print_table(
        ["Controller", "Reached", "Time(s)", "CTE RMSE", "Max CTE", "Collisions", "MinClr(m)", "PathLen(m)"],
        rows,
    )
    return 0


def _cmd_demo(args: argparse.Namespace) -> int:
    world = create_world(args.world)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    slam_res = run_slam_session(world=world, resolution=args.resolution, seed=args.seed)
    mcl_res = run_mcl_session(
        world=world,
        resolution=args.resolution,
        num_particles=args.particles,
        seed=args.seed,
        enable_kidnap=True,
    )
    plan_res = run_planner_bakeoff(world=world, resolution=args.resolution, seed=args.seed)
    track_res = run_controller_bakeoff(
        world=world,
        resolution=args.resolution,
        enable_dynamic_obstacle=True,
    )

    mapper = slam_res["mapper"]
    pgm_p5 = mapper.export_pgm_yaml(out_dir / f"{args.world}_map", fmt="P5")
    pgm_p2 = mapper.export_pgm_yaml(out_dir / f"{args.world}_map_ascii", fmt="P2")

    html_text = build_theater_html(
        world_dict=world.to_dict(),
        slam_payload=slam_res,
        mcl_payload=mcl_res,
        plan_payload=plan_res,
        track_payload=track_res,
        seed=args.seed,
        title=f"ros2-slam-viz-lab · {args.world} 回放剧场",
    )
    theater_path = write_theater_html(out_dir / "slam_theater.html", html_text)

    metrics_payload = {
        "world": args.world,
        "resolution": args.resolution,
        "seed": args.seed,
        "slam": slam_res["metrics"].to_dict(),
        "mcl": mcl_res["metrics"].to_dict(),
        "planners": plan_res["summaries"],
        "controllers": track_res["summaries"],
        "artifacts": {
            "pgm_p5": pgm_p5["pgm"],
            "yaml_p5": pgm_p5["yaml"],
            "pgm_p2": pgm_p2["pgm"],
            "theater_html": str(theater_path),
        },
    }
    metrics_path = out_dir / "metrics.json"
    metrics_path.write_text(json.dumps(metrics_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    sm = slam_res["metrics"]
    mm = mcl_res["metrics"]
    print(f"=== ros2-slam-viz-lab DEMO ({args.world}, res={args.resolution}m, seed={args.seed}) ===")
    print(
        f"[SLAM] occ_iou={sm.occ_iou:.4f} tol_iou={sm.tol_iou:.4f} "
        f"P={sm.occ_precision:.4f} R={sm.occ_recall:.4f} free_iou={sm.free_iou:.4f} cov={sm.coverage:.4f}"
    )
    print(
        f"[MCL]  conv={mm.convergence_step} kidnap={mm.kidnap_step} rec={mm.recovery_steps} "
        f"steady_pos_rmse={mm.steady_pos_rmse_m:.4f}m steady_hdg_rmse={mm.steady_heading_rmse_deg:.2f}deg "
        f"final_err={mm.final_pos_err_m:.4f}m injected={mm.total_injected}"
    )
    print("\n[PLANNERS]")
    _print_table(
        ["Algorithm", "Expanded", "Length(m)", "MinClr(m)", "GridCost", "Time(ms)"],
        [
            [
                s["display_name"],
                s["nodes_expanded"],
                f"{s['path_length_m']:.3f}",
                f"{s['min_clearance_m']:.3f}",
                f"{s['cost_grid']:.3f}" if s["cost_grid"] is not None else "-",
                f"{s['runtime_ms']:.2f}",
            ]
            for s in plan_res["summaries"]
        ],
    )
    print("\n[CONTROLLERS (dynamic obstacle)]")
    _print_table(
        ["Controller", "Reached", "Time(s)", "CTE RMSE", "Collisions", "MinClr(m)"],
        [
            [
                s["display_name"],
                "YES" if s["reached_goal"] else "NO",
                f"{s['completion_time_s']:.2f}",
                f"{s['cte_rmse_m']:.4f}",
                s["collisions"],
                f"{s['min_clearance_m']:.4f}",
            ]
            for s in track_res["summaries"]
        ],
    )
    print(f"\nArtifacts written to: {out_dir}")
    print(f"  - {theater_path} ({len(html_text.encode('utf-8')) // 1024} KB)")
    print(f"  - {pgm_p5['pgm']} (P5 binary) + {pgm_p5['yaml']}")
    print(f"  - {pgm_p2['pgm']} (P2 ASCII)")
    print(f"  - {metrics_path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="slamlab",
        description="Zero-Gazebo pure-Python SLAM / MCL / Planning / Tracking lab",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    def add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--world", choices=("patrol_office", "maze_warehouse"), default="patrol_office")
        p.add_argument("--resolution", type=float, default=0.10)
        p.add_argument("--seed", type=int, default=42)

    p_demo = sub.add_parser("demo", help="Run full pipeline and generate interactive HTML5/SVG theater")
    add_common(p_demo)
    p_demo.add_argument("--out", default="out")
    p_demo.add_argument("--particles", type=int, default=450)
    p_demo.set_defaults(func=_cmd_demo)

    p_slam = sub.add_parser("slam", help="Run Log-Odds occupancy mapping and export Nav2 .pgm/.yaml")
    add_common(p_slam)
    p_slam.add_argument("--out", default="out")
    p_slam.add_argument("--beams", type=int, default=120)
    p_slam.add_argument("--noise", type=float, default=0.02)
    p_slam.add_argument("--dropout", type=float, default=0.02)
    p_slam.add_argument("--outlier", type=float, default=0.01)
    p_slam.add_argument("--pgm-format", choices=("P5", "P2"), default="P5")
    p_slam.set_defaults(func=_cmd_slam)

    p_mcl = sub.add_parser("mcl", help="Run Monte Carlo Localization with kidnapped-robot recovery")
    add_common(p_mcl)
    p_mcl.add_argument("--particles", type=int, default=450)
    p_mcl.add_argument("--no-kidnap", action="store_true")
    p_mcl.set_defaults(func=_cmd_mcl)

    p_plan = sub.add_parser("plan", help="Run 5-algorithm path planning bake-off")
    add_common(p_plan)
    p_plan.set_defaults(func=_cmd_plan)

    p_track = sub.add_parser("track", help="Run PID vs Pure Pursuit vs DWA-lite tracking bake-off")
    add_common(p_track)
    p_track.add_argument("--no-dynamic-obs", action="store_true")
    p_track.set_defaults(func=_cmd_track)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
