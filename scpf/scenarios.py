"""Benchmark scenes, dual Monte Carlo protocols (v1 Moderate & v2 Dense), and 4D kinodynamic feasibility."""
import heapq
import math
import numpy as np
from scipy import ndimage
from shapely.geometry import Point, Polygon

C_SHAPE = [[6.0, 3.0], [15.0, 3.0], [15.0, 13.0], [6.0, 13.0], [6.0, 9.75], [7.0, 9.75],
           [7.0, 12.0], [14.0, 12.0], [14.0, 4.0], [7.0, 4.0], [7.0, 6.25], [6.0, 6.25]]

ZIGZAG = [
    [[4.0, 0.0], [6.0, 0.0], [6.0, 10.0], [4.0, 10.0]],
    [[9.0, 5.0], [10.0, 5.0], [10.0, 25.0], [0.0, 25.0], [0.0, 14.0], [9.0, 14.0]],
]

DENSE = [
    ((2.2, 11.2), 0.60), ((4.6, 12.0), 0.60), ((2.5, 5.8), 0.60), ((3.7, 7.2), 0.60),
    ((2.3, 8.8), 0.60), ((5.5, 9.5), 0.65), ((7.0, 8.9), 0.65), ((8.65, 7.85), 0.60),
    ((7.2, 12.4), 0.60), ((9.5, 12.7), 0.60), ((11.5, 12.7), 0.55), ((13.3, 12.85), 0.55),
    ((5.6, 2.2), 0.60), ((7.3, 4.0), 0.60), ((9.2, 3.4), 0.60), ((10.6, 3.6), 0.60),
    ((11.9, 5.0), 0.60), ((13.0, 6.4), 0.55), ((13.6, 7.8), 0.55), ((13.8, 9.4), 0.55),
]


def _circle(c, r, vel=(0.0, 0.0)):
    return {"type": "circle", "pos": list(c), "rad": r, "vel": list(vel)}


def _poly(v):
    return {"type": "polygon", "vertices": v}


def scenario(name):
    """Return a dict with obstacles, start, goal, theta0 and plotting limits."""
    if name == "baseline":
        return dict(obstacles=[_circle((7.0, 7.0), 1.5)], start=(2.0, 2.0), goal=(13.0, 13.0),
                    theta0=0.785, xlim=(0, 15), ylim=(0, 15))
    if name == "baseline_offset":
        # Non-collinear start heading (theta0 = 40 deg) avoiding zero-cross-product symmetry axis
        return dict(obstacles=[_circle((7.0, 7.0), 1.5)], start=(2.0, 2.0), goal=(13.0, 13.0),
                    theta0=math.radians(40.0), xlim=(0, 15), ylim=(0, 15))
    if name == "cshape_trap":
        return dict(obstacles=[_poly(C_SHAPE)], start=(1.5, 8.0), goal=(19.0, 8.0),
                    theta0=0.0, xlim=(0, 20), ylim=(0, 16))
    if name == "cshape_entrance":
        return dict(obstacles=[_poly(C_SHAPE)], start=(1.5, 15.0), goal=(11.0, 8.0),
                    theta0=0.0, xlim=(0, 15), ylim=(0, 15))
    if name == "cshape_escape":
        return dict(obstacles=[_poly(C_SHAPE)], start=(10.0, 8.0), goal=(19.0, 8.0),
                    theta0=0.0, xlim=(0, 20), ylim=(0, 16))
    if name == "zigzag":
        return dict(obstacles=[_poly(v) for v in ZIGZAG], start=(3.0, 3.0), goal=(13.0, 13.0),
                    theta0=math.pi / 2, xlim=(0, 15), ylim=(0, 16))
    if name == "clutter":
        return dict(obstacles=[_circle(c, r) for c, r in DENSE], start=(1.8, 2.2),
                    goal=(13.0, 12.0), theta0=None, xlim=(0, 15), ylim=(0, 15))
    raise KeyError(name)


def dynamic_scenario(speed=1.2, angle_deg=90.0, t_cross=5.5):
    """A circular obstacle (r = 1 m) crossing the straight start-goal line."""
    a = math.radians(angle_deg)
    vel = (speed * math.cos(a), speed * math.sin(a))
    c = (7.5 - vel[0] * t_cross, 7.5 - vel[1] * t_cross)
    return dict(obstacles=[_circle(c, 1.0, vel)], start=(2.0, 7.5), goal=(13.0, 7.5),
                theta0=0.0, xlim=(0, 15), ylim=(0, 15))


MC_FIELD = 50.0
MC_GOAL = (25.0, 25.0)


def escape_starts(min_clearance=0.3):
    """Start poses (x, y, heading) inside the C-shape cavity whose tractor-trailer
    footprint keeps at least `min_clearance` from the walls."""
    from .config import Params
    from .vehicle import footprint
    p = Params()
    wall = Polygon(C_SHAPE)
    out = []
    for x in (9.0, 10.5, 12.0):
        for y in (6.0, 8.0, 10.0):
            for th_deg in (0, 90, 180, 270):
                th = math.radians(th_deg)
                tr, tl = footprint((x, y, th, th), p)
                if min(tr.distance(wall), tl.distance(wall)) >= min_clearance:
                    out.append((x, y, th))
    return out


def monte_carlo_scene_v1(seed):
    """Protocol v1 (Initial Submission — Moderate Clutter, 15-30 circular obstacles):
    50 m x 50 m yard with 15-30 obstacles arranged in 5-7 clusters with broader corridors,
    preserving the exact initial submission benchmark protocol for audit traceability."""
    rng = np.random.default_rng(seed + 10000)
    goal = MC_GOAL
    phi = float(rng.uniform(0, 2 * math.pi))
    R = float(rng.uniform(18.5, 21.5))
    sx = float(np.clip(goal[0] + R * math.cos(phi), 4.0, 46.0))
    sy = float(np.clip(goal[1] + R * math.sin(phi), 4.0, 46.0))
    start = (sx, sy)
    th = math.atan2(goal[1] - sy, goal[0] - sx)

    n_clusters = int(rng.integers(5, 8))
    obs, cluster_centers = [], []
    for _ in range(n_clusters):
        for _ in range(400):
            ang = float(rng.uniform(0, 2 * math.pi))
            dist = float(rng.uniform(5.8, 16.5))
            ccx = goal[0] + dist * math.cos(ang)
            ccy = goal[1] + dist * math.sin(ang)
            if all(np.hypot(ccx - ox, ccy - oy) >= 5.5 for ox, oy in cluster_centers):
                cluster_centers.append((ccx, ccy))
                break

    for ccx, ccy in cluster_centers:
        n_in_c = int(rng.integers(3, 5))
        for _ in range(n_in_c):
            for _ in range(200):
                ox = ccx + float(rng.uniform(-2.1, 2.1))
                oy = ccy + float(rng.uniform(-2.1, 2.1))
                rad = float(rng.uniform(0.75, 1.20))
                if np.hypot(ox - start[0], oy - start[1]) < rad + 3.4:
                    continue
                if np.hypot(ox - goal[0], oy - goal[1]) < rad + 2.8:
                    continue
                if any(np.hypot(ox - o["pos"][0], oy - o["pos"][1]) < rad + o["rad"] + 0.35 for o in obs):
                    continue
                obs.append({"type": "circle", "pos": [ox, oy], "rad": rad})
                break

    for _ in range(4):
        for _ in range(200):
            ang = float(rng.uniform(0, 2 * math.pi))
            dist = float(rng.uniform(4.8, 18.0))
            ox = goal[0] + dist * math.cos(ang)
            oy = goal[1] + dist * math.sin(ang)
            rad = float(rng.uniform(0.70, 1.05))
            if np.hypot(ox - start[0], oy - start[1]) < rad + 3.4:
                continue
            if np.hypot(ox - goal[0], oy - goal[1]) < rad + 2.8:
                continue
            if any(np.hypot(ox - o["pos"][0], oy - o["pos"][1]) < rad + o["rad"] + 2.1 for o in obs):
                continue
            obs.append({"type": "circle", "pos": [ox, oy], "rad": rad})
            break

    return dict(obstacles=obs, start=start, goal=goal, theta0=th,
                xlim=(0, MC_FIELD), ylim=(0, MC_FIELD), n_obstacles=len(obs), protocol="v1_moderate")


def monte_carlo_scene(seed):
    """Protocol v2 (Revised Stress-Test — Dense Clustered Yard, 35-48 circular obstacles):
    Central goal at (25, 25) with 35-48 circular obstacles arranged in 8-11 dense clusters
    with narrow winding corridors and concavities, plus corridor obstacles, with randomized
    perimeter start (R in [18.5, 21.5] m) oriented inward toward the central goal."""
    rng = np.random.default_rng(seed)
    goal = MC_GOAL
    phi = float(rng.uniform(0, 2 * math.pi))
    R = float(rng.uniform(18.5, 21.5))
    sx = float(np.clip(goal[0] + R * math.cos(phi), 4.0, 46.0))
    sy = float(np.clip(goal[1] + R * math.sin(phi), 4.0, 46.0))
    start = (sx, sy)
    th = math.atan2(goal[1] - sy, goal[0] - sx)

    n_clusters = int(rng.integers(8, 11))
    obs, cluster_centers = [], []
    for _ in range(n_clusters):
        for _ in range(500):
            ang = float(rng.uniform(0, 2 * math.pi))
            dist = float(rng.uniform(5.5, 17.0))
            ccx = goal[0] + dist * math.cos(ang)
            ccy = goal[1] + dist * math.sin(ang)
            if all(np.hypot(ccx - ox, ccy - oy) >= 5.0 for ox, oy in cluster_centers):
                cluster_centers.append((ccx, ccy))
                break

    for ccx, ccy in cluster_centers:
        n_in_c = int(rng.integers(3, 6))
        for _ in range(n_in_c):
            for _ in range(200):
                ox = ccx + float(rng.uniform(-2.2, 2.2))
                oy = ccy + float(rng.uniform(-2.2, 2.2))
                rad = float(rng.uniform(0.75, 1.25))
                if np.hypot(ox - start[0], oy - start[1]) < rad + 3.2:
                    continue
                if np.hypot(ox - goal[0], oy - goal[1]) < rad + 2.5:
                    continue
                if any(np.hypot(ox - o["pos"][0], oy - o["pos"][1]) < rad + o["rad"] + 0.3 for o in obs):
                    continue
                obs.append({"type": "circle", "pos": [ox, oy], "rad": rad})
                break

    for _ in range(8):
        for _ in range(200):
            ang = float(rng.uniform(0, 2 * math.pi))
            dist = float(rng.uniform(4.5, 18.5))
            ox = goal[0] + dist * math.cos(ang)
            oy = goal[1] + dist * math.sin(ang)
            rad = float(rng.uniform(0.7, 1.1))
            if np.hypot(ox - start[0], oy - start[1]) < rad + 3.2:
                continue
            if np.hypot(ox - goal[0], oy - goal[1]) < rad + 2.5:
                continue
            if any(np.hypot(ox - o["pos"][0], oy - o["pos"][1]) < rad + o["rad"] + 2.4 for o in obs):
                continue
            obs.append({"type": "circle", "pos": [ox, oy], "rad": rad})
            break

    return dict(obstacles=obs, start=start, goal=goal, theta0=th,
                xlim=(0, MC_FIELD), ylim=(0, MC_FIELD), n_obstacles=len(obs), protocol="v2_dense")


def feasible(obstacles, start, goal, inflation, res=0.25, extent=(0.0, 50.0)):
    """2D Grid connectivity test on the free space inflated by `inflation` metres."""
    lo, hi = extent
    n = int(round((hi - lo) / res)) + 1
    xs = lo + res * np.arange(n)
    X, Y = np.meshgrid(xs, xs, indexing="ij")
    occ = np.zeros_like(X, dtype=bool)
    for o in obstacles:
        if o.get("type", "circle") == "circle":
            occ |= np.hypot(X - o["pos"][0], Y - o["pos"][1]) <= o["rad"] + inflation
        else:
            g = Polygon(o["vertices"]).buffer(inflation)
            minx, miny, maxx, maxy = g.bounds
            idx = np.where((X >= minx) & (X <= maxx) & (Y >= miny) & (Y <= maxy))
            for i, j in zip(*idx):
                if g.contains(Point(X[i, j], Y[i, j])):
                    occ[i, j] = True
    lab, _ = ndimage.label(~occ)
    si = tuple(int(round((s - lo) / res)) for s in start)
    gi = tuple(int(round((g - lo) / res)) for g in goal)
    return bool(lab[si] != 0 and lab[si] == lab[gi])


def kinodynamic_feasible(obstacles, start, goal, theta0=None, p=None, max_expansions=15000):
    """Independent 4D Forward-Only Articulated Kinodynamic Hybrid A* feasibility test.
    Searches in the articulated state space (x, y, theta, theta_t) under forward-only
    speed v = 1.0 m/s, 4-stage actuator rate/filter/saturation limits, full-body OBB
    collision checking, and jackknife constraint |gamma| < gamma_max = 70.0 deg.
    """
    from .config import Params
    from .simulator import prepare_obstacles
    from .vehicle import rk4_step, wrap, articulation, fast_body_clearance

    p = p or Params()
    obs = prepare_obstacles(obstacles)
    if theta0 is None:
        theta0 = math.atan2(goal[1] - start[1], goal[0] - start[0])
    st0 = np.array([start[0], start[1], theta0, theta0])
    cmds = [math.radians(a) for a in (-45.0, -30.0, -15.0, 0.0, 15.0, 30.0, 45.0)]
    pq = [(math.hypot(start[0] - goal[0], start[1] - goal[1]), 0.0, 0,
           st0[0], st0[1], st0[2], st0[3], 0.0)]
    visited = {}
    uid = 1
    expansions = 0
    while pq and expansions < max_expansions:
        f, g_cost, _, x, y, th, tht, d_prev = heapq.heappop(pq)
        if math.hypot(x - goal[0], y - goal[1]) <= p.goal_tol:
            return True
        key = (int(round(x / 0.5)), int(round(y / 0.5)),
               int(round(wrap(th) / 0.26)), int(round(wrap(th - tht) / 0.35)))
        if key in visited and visited[key] <= g_cost:
            continue
        visited[key] = g_cost
        expansions += 1
        for cmd in cmds:
            st = np.array([x, y, th, tht])
            d_act = d_prev
            ok = True
            for _ in range(5):
                d_rate = np.clip(cmd, d_act - p.delta_rate_max * p.dt, d_act + p.delta_rate_max * p.dt)
                d_act = p.alpha_steer * d_rate + (1.0 - p.alpha_steer) * d_act
                st = rk4_step(st, p.v, d_act, p.L1, p.L2, p.dt)
                if abs(articulation(st)) >= p.gamma_max or fast_body_clearance(st, obs, p) <= 0.01:
                    ok = False
                    break
            if not ok:
                continue
            ng = g_cost + 0.5
            nh = math.hypot(st[0] - goal[0], st[1] - goal[1])
            uid += 1
            heapq.heappush(pq, (ng + 1.2 * nh, ng, uid, st[0], st[1], st[2], st[3], d_act))
    return False
