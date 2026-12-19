# ros2-slam-viz-lab

> **零 Gazebo 纯 Python SLAM / 定位 / 规划 / 跟踪算法可视化实验室**  
> 无需 Ubuntu、无需 ROS 2 守护进程、无需 Gazebo 3D 渲染管线、**零强制第三方依赖（仅 Python 3.10+ 标准库，可选 `numpy` 互操作）**，单命令跑通 **Log-Odds 占用栅格建图 → Nav2 `.pgm/.yaml` 导出 → 粒子滤波 MCL（含绑架恢复）→ 5 大路径规划擂台 → PID / Pure Pursuit / DWA-lite 动态避障跟踪 → 100% 离线零 CDN 交互式 HTML5/SVG 回放剧场**。

[![CI](https://github.com/dddd56656/ros2-slam-viz-lab/actions/workflows/ci.yml/badge.svg)](.github/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.10%2B%20stdlib%20only-22d3ee)
![License](https://img.shields.io/badge/License-MIT-34d399)

---

## 一、全链路算法架构

```mermaid
flowchart LR
  W["World2D 连续几何世界\n(patrol_office 10×8m / maze_warehouse 12×10m)"] --> L["2D LiDAR 光线投射模拟器\n(高斯噪声 + 丢包 + 离群点)"]
  L --> SLAM["Log-Odds 占用栅格建图\n(Bresenham 光线投射 · 无真值透视)"]
  SLAM --> PGM["Nav2 map_server 导出\n(.pgm P5/P2 + .yaml)"]
  SLAM --> EVAL["地图精度评估\n(IoU / Precision / Recall / Coverage)"]
  W --> MCL["Monte Carlo 定位 (AMCL-lite)\n(似然场 + 低方差重采样 + 绑架恢复)"]
  L --> MCL
  PGM --> PLAN["5 大路径规划擂台\n(BFS / Dijkstra / A* / Inflation-A*+LOS / RRT)"]
  PLAN --> CTRL["3 控制器跟踪与动态避障\n(PID / Pure Pursuit / DWA-lite)"]
  SLAM --> VIZ["零 CDN HTML5/SVG 回放剧场\n(4 Tab · 播放/暂停/倍速/进度条)"]
  MCL --> VIZ
  PLAN --> VIZ
  CTRL --> VIZ
```

---

## 二、核心模块与特性

| 模块 | 核心算法 | 关键工程细节 |
| :--- | :--- | :--- |
| [`slamlab/world.py`](slamlab/world.py) | 连续 2D 室内环境 + 光线投射 LiDAR | 内置 `patrol_office`（10×8m，对齐 Gazebo `patrol_office.sdf` 与 4 色信标）与 `maze_warehouse`（12×10m 多通道货架迷宫）；Slab AABB + 圆求交，支持可配置高斯测距噪声、丢包与随机短距离群点。 |
| [`slamlab/occupancy_slam.py`](slamlab/occupancy_slam.py) | Log-Odds 占用栅格建图 | 全 8 象限整数 **Bresenham** 光线投射，有界 `[-4.0, 4.0]` 对数几率更新（`l_occ=0.78, l_free=-0.50`），**建图过程严禁读取真值地图**；导出真 **Nav2 兼容 `.pgm`（`P5` 二进制或 `P2` ASCII）+ `.yaml`**；附带 `parse_pgm` / `parse_map_yaml` 往返校验器。 |
| [`slamlab/mcl_localizer.py`](slamlab/mcl_localizer.py) | 粒子滤波定位（AMCL-lite） | 多源欧氏距离变换预计算**似然场**（`sigma_hit=0.20`，对齐 Nav2 `nav2_humble.yaml`）；差分里程计噪声模型（`alpha1..alpha4`）；相关性束退火（`beam_temp=0.30` 防首帧粒子贫化）；`O(N)` 系统低方差重采样；`w_slow / w_fast` **绑架机器人恢复注入**；空间直方图主簇位姿估计防双峰穿墙平均。 |
| [`slamlab/planners.py`](slamlab/planners.py) | 5 算法路径规划擂台 | `BFS (4-connected)`、`Dijkstra (8-connected)`、`A* (octile)`、**`Inflation-A* + LOS`**（显式修复课程 Ch7.4 `Astar.py` 缺陷）、确定性种子 `RRT`。输出精确扩展节点数、路径长度、连续最小障碍间隙、网格代价、耗时与逐帧前沿/树边轨迹。 |
| [`slamlab/controllers.py`](slamlab/controllers.py) | 3 控制器轨迹跟踪与动态避障 | 差分驱动运动学（含加减速限幅）；`PID`（抗饱和积分限幅）、`Pure Pursuit`（Nav2 `RegulatedPurePursuit` 思想）、`DWA-lite`（基于 0.05m 距离变换的 `O(1)` 碰撞查询、制动距离 admissibility 校验、动态障碍绕行前瞻推进）。 |
| [`slamlab/viewer.py`](slamlab/viewer.py) | 零 CDN 交互式回放剧场 | 单文件自包含 HTML5 Canvas + SVG 矢量叠加（4 个可切换 Tab、播放/暂停 `Space`、单步 `←`/`→`、进度条、0.5×–4× 倍速、热力图/真值轮廓/DWA 候选速度弧开关、内联 SVG 实时指标曲线）；严格 HTML 转义 + `<script>` JSON 上下文转义，零 `innerHTML` 拼接。 |
| [`slamlab/cli.py`](slamlab/cli.py) | 统一 CLI | 支持 `demo`、`slam`、`mcl`、`plan`、`track` 五个子命令，同时支持 `python -m slamlab ...` 与安装后的 `slamlab ...`。 |

---

## 三、快速开始

```bash
# 1. 运行全量单元测试（纯标准库 unittest，兼容 pytest）
python -m unittest discover -s tests -v

# 2. 一键运行 patrol_office 全流程并生成回放剧场 + Nav2 地图
python -m slamlab demo --world patrol_office --out out_office

# 3. 切换 12×10m 货架迷宫场景
python -m slamlab demo --world maze_warehouse --out out_maze

# 4. 分模块独立运行
python -m slamlab slam --world patrol_office --pgm-format P2 --out out_slam
python -m slamlab mcl --world patrol_office --particles 450
python -m slamlab plan --world patrol_office
python -m slamlab track --world patrol_office
python -m slamlab track --world patrol_office --no-dynamic-obs
```

生成产物（位于 `--out` 目录，已被 `.gitignore` 排除）：
- `slam_theater.html`：双击即可离线浏览器打开的 4-Tab 交互回放剧场（`patrol_office` 约 1.0 MB，零外链）。
- `<world>_map.pgm`（`P5` 二进制）+ `<world>_map.yaml`（Nav2 `map_server` 兼容）。
- `<world>_map_ascii.pgm`（`P2` ASCII 可读版本）。
- `metrics.json`：结构化全流程实测指标。

---

## 四、实测基准数据（Windows 10 AMD64 · Python 3.11.5 · `resolution=0.10m` · `seed=42`）

以下数据均由 `python -m slamlab demo` 实际运行输出记录，无估算或人工修饰。

### 4.1 `patrol_office`（10×8m，对齐 Gazebo 办公室巡检世界）

- **Log-Odds SLAM 建图**（`occ_thresh=0.65`）：`occ_iou=0.5917`、`tol_iou(1-cell)=0.9678`（`tol_precision=1.0000`）、`Precision=0.6862`、`Recall=0.8113`、`free_iou=0.9481`、`coverage=0.9735`
- **MCL 定位（`N=450`，含 step 47 绑架）**：首次收敛 `step 1` · 绑架后重定位 `36 steps` · 稳态位置 RMSE `0.0656 m` · 稳态航向 RMSE `0.58°` · 终态误差 `0.0443 m` · 累计恢复注入 `3206` 粒子

| 路径规划算法 | 扩展节点 | 路径长度 (m) | 最小障碍间隙 (m) | 离散代价 | 耗时 (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `BFS (4-connected)` | 7000 | 12.116 | 0.000 | 120.000 | 17.72 |
| `Dijkstra (8-connected)` | 6922 | 9.200 | 0.050 | 90.711 | 132.04 |
| `A* (octile)` | **515** | 9.200 | 0.050 | **90.711** | **14.42** |
| `Inflation-A* + LOS` | 3965 | **9.025** | **0.230** | 120.600 | 208.31 |
| `RRT (seeded)` | 49 | 10.289 | 0.200 | 10.289 | 13.07 |

> `A* (octile)` 与 `Dijkstra` 离散最优代价完全一致（`90.711`），扩展节点减少 **13.4×**（`6922 → 515`）、耗时加快 **9.2×**；`Inflation-A* + LOS` 最小间隙达 **`0.230 m`**（高于机器人半径 `0.14 m`），且经 LOS 拉直平滑后总长最短（`9.025 m`）。

| 控制器（含未知动态障碍横穿） | 到达终点 | 耗时 (s) | CTE RMSE (m) | 碰撞次数 | 最小表面间隙 (m) |
| :--- | :---: | ---: | ---: | ---: | ---: |
| `PID` | YES | 15.80 | 0.0230 | 1 | -0.2413 |
| `Pure Pursuit` | YES | 15.80 | 0.0230 | 1 | -0.2413 |
| **`DWA-lite`** | **YES** | **17.10** | 0.1220 | **0** | **+0.0432** |

### 4.2 `maze_warehouse`（12×10m，多通道货架迷宫世界）

- **Log-Odds SLAM 建图**（`occ_thresh=0.65`）：`occ_iou=0.2883`、`tol_iou(1-cell)=0.8193`（`tol_precision=1.0000`）、`Precision=0.4988`、`Recall=0.4060`、`free_iou=0.9140`、`coverage=0.9222`（注：实心货架厚 `0.45m` ≈ 4–5 栅格，室内激光只能照到外表面，无法穿透实心内部，因此精确体素 IoU 天然低于 `1-cell` 容差 IoU，见第六节说明）
- **MCL 定位（`N=450`，含 step 47 绑架）**：首次收敛 `step 17` · 绑架前稳态位置 RMSE `0.0320 m`（航向 `0.77°`）· 绑架后因 4 排货架接近 180° 中心对称导致典型**感知混叠（Perceptual Aliasing）**，终态误差 `5.1848 m`（诚实暴露对称无特征通道的 AMCL 局限）

| 路径规划算法 | 扩展节点 | 路径长度 (m) | 最小障碍间隙 (m) | 离散代价 | 耗时 (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `BFS (4-connected)` | 10309 | 17.516 | 0.025 | 174.000 | 29.39 |
| `Dijkstra (8-connected)` | 10056 | 13.487 | 0.025 | 134.995 | 189.30 |
| `A* (octile)` | **2075** | 13.528 | 0.025 | **134.995** | **45.53** |
| `Inflation-A* + LOS` | 6023 | 15.738 | **0.227** | 184.771 | 439.18 |
| `RRT (seeded)` | 490 | 18.661 | 0.200 | 18.661 | 190.96 |

| 控制器（含未知动态障碍横穿） | 到达终点 | 耗时 (s) | CTE RMSE (m) | 碰撞次数 | 最小表面间隙 (m) |
| :--- | :---: | ---: | ---: | ---: | ---: |
| `PID` | YES | 34.95 | 0.0245 | 1 | -0.2531 |
| `Pure Pursuit` | YES | 34.80 | 0.0295 | 1 | -0.2600 |
| `DWA-lite` | NO（超时安全停车） | 54.95 | 0.0498 | **0** | **+0.0676** |

> 诚实记录：在 `maze_warehouse` 拐角窄带场景中，`DWA-lite` 宁可保持 `+0.0676 m` 间隙安全刹停（`0` 碰撞），也未像盲目路径跟踪器一样撞穿动态障碍——直观体现了局部规划器“零碰撞安全 vs 局部极小值死锁”的真实工程权衡。

---

## 五、与 ROS 2 课程 Ch5–Ch10 及 Nav2 / Cartographer 的对应关系

| 本实验室模块 | ROS 2 课程章节 | 对应真实 Nav2 / SLAM 组件 | 修复的课程典型问题 |
| :--- | :--- | :--- | :--- |
| `world.py` + `Pose2D` | Ch5 TF2 坐标变换 | `map → odom → base_footprint` 刚体几何 | 统一 `robot_radius = 0.14 m` 契约 |
| `world.py` (`patrol_office`) | Ch6–Ch7.2 Gazebo / URDF | `patrol_office.sdf` 10×8m + 2D 激光插件 | 无 GPU 环境也能验证几何/间隙 |
| `occupancy_slam.py` | Ch7.4 & Ch9 SLAM 建图 | `slam_toolbox` / `Cartographer` + `nav2_map_server` | 严格无真值透视；导出规范 `trinary` `.pgm/.yaml` |
| `mcl_localizer.py` | Ch7.4 & Ch10 定位 | `nav2_amcl` (`likelihood_field`, `sigma_hit=0.20`) | 演示 `with_odom_2d.lua` 名实相符的里程计模型与绑架恢复 |
| `planners.py` | Ch7.4 `Astar.py` / Ch10 | `NavFnPlanner`（默认 `use_astar: false` 即 Dijkstra!）+ `Costmap2D` | 逐项修复课程 Ch7.4 `Astar.py`：① 每次调用重置 open/closed（无状态泄漏）；② `heapq` `O(log N)` 替代线性扫表；③ `append`+`reverse` 替代 `insert(0)`；④ 无路径返回 `PlanResult(success=False)` 而非隐式 `None` 触发 `TypeError`；⑤ 增加对角防切角 + 膨胀安全半径 + LOS 平滑 |
| `controllers.py` | Ch10 自主导航控制 | `RegulatedPurePursuitController` / `DWB` (DWA) | 直观对比纯跟踪与动态窗口局部避障 |

---

## 六、诚实边界说明（2D 实验室 vs 3D Gazebo / 真机）

- **这是算法原理与回归验证实验室，不是 3D 物理引擎替代品**：不包含刚体接触摩擦、电机 PID 电流环、打滑、3D 悬崖/玻璃穿透、点云遮挡、IMU 偏置漂移与相机光学畸变。
- **SLAM 为已知位姿建图（Known-Pose Mapping）**：演示核心 Bresenham + Log-Odds 逆传感器模型与含噪激光过滤，**不包含** `slam_toolbox` / `Cartographer` 的在线相关扫描匹配（CSM）与后端位姿图回环优化（Loop Closure）。
- **墙体边界离散误差与实心障碍不可见内部**：当墙面恰好落在栅格边界（如 `x=4.90m`）叠加 `±2cm` 测距噪声时，相邻两格会出现 1-cell 晕边，因此同时汇报 `exact occ_iou` 与 `1-cell tolerance IoU`。
- **MCL 对称走廊感知混叠与 DWA 局部极小值**：在 `maze_warehouse` 这类高度中心对称且无语义信标/回环的环境中，纯激光粒子滤波可能停留在镜像模态；DWA 仅前向采样 `1.35s`，在急弯拐角遇阻时可能安全刹停等待而非全局重规划。生产系统需搭配 `BehaviorTree` 恢复动作（如 `ClearCostmap` + 全局重规划 + `Spin`）。

---

## 七、License

MIT License © 2026 **苏炜炜** — 详见 [LICENSE](LICENSE)。
