"""Tractor-trailer kinematics, 4-stage actuator pipeline, and full-body OBB footprint."""
import math
import numpy as np
from shapely.geometry import Polygon


def wrap(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def rk4_step(state, v, delta, L1, L2, dt):
    """One RK4 step of x' = v cos th, y' = v sin th, th' = v/L1 tan(delta),
    th_t' = v/L2 sin(th - th_t). Steering is held constant over the step (ZOH)."""
    x, y, th, tht = state

    def f(th_, tht_):
        return np.array([v * math.cos(th_), v * math.sin(th_),
                         v / L1 * math.tan(delta), v / L2 * math.sin(th_ - tht_)])

    k1 = f(th, tht)
    k2 = f(th + 0.5 * dt * k1[2], tht + 0.5 * dt * k1[3])
    k3 = f(th + 0.5 * dt * k2[2], tht + 0.5 * dt * k2[3])
    k4 = f(th + dt * k3[2], tht + dt * k3[3])
    d = dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
    return np.array([x + d[0], y + d[1], wrap(th + d[2]), wrap(tht + d[3])])


class ActuatorPipeline:
    """Four-stage discrete actuator pipeline (Eq. 17):
    Stage 1: Raw steering synthesis delta_{raw,k} (computed in planner)
    Stage 2: Pre-filter slew-rate limiter delta_{rate,k} = clip(delta_{raw,k}, ref - step_max, ref + step_max)
    Stage 3: First-order low-pass filter delta_{filt,k} = alpha * delta_{rate,k} + (1 - alpha) * delta_{k-1}
    Stage 4: Mechanical travel saturation delta_k = clip(delta_{filt,k}, -delta_max, +delta_max)

    When rate_ref_applied=True (Eq. 17), ref = delta_{k-1}, so the realized per-step steering
    change is bounded by |delta_k - delta_{k-1}| <= alpha * rate_max * dt = 0.05 rad (2.865 deg/step).
    """

    def __init__(self, delta_max, rate_max, alpha, dt, delta0=0.0, rate_ref_applied=True):
        self.delta_max = delta_max
        self.step_max = rate_max * dt
        self.alpha = alpha
        self.rate_ref_applied = rate_ref_applied
        self.rate_state = delta0
        self.filt_state = delta0

    def step(self, delta_raw):
        ref = self.filt_state if self.rate_ref_applied else self.rate_state
        change = float(np.clip(delta_raw - ref, -self.step_max, self.step_max))
        self.rate_state = ref + change
        self.filt_state = self.alpha * self.rate_state + (1.0 - self.alpha) * self.filt_state
        self.filt_state = float(np.clip(self.filt_state, -self.delta_max, self.delta_max))
        return self.filt_state


def articulation(state):
    return wrap(state[2] - state[3])


def trailer_axle(state, L2):
    return np.array([state[0] - L2 * math.cos(state[3]), state[1] - L2 * math.sin(state[3])])


def _rect(cx, cy, heading, back, front, half_w):
    c, s = math.cos(heading), math.sin(heading)
    pts = [(-back, -half_w), (front, -half_w), (front, half_w), (-back, half_w)]
    return Polygon([(cx + c * a - s * b, cy + s * a + c * b) for a, b in pts])


def footprint(state, p):
    """Tractor and trailer body rectangles (hitch located at the tractor rear axle)."""
    x, y, th, tht = state
    hw = 0.5 * p.body_width
    tractor = _rect(x, y, th, p.tractor_rear, p.tractor_front, hw)
    # trailer body spans from the hitch back to the trailer rear bumper
    trailer = _rect(x, y, tht, p.L2 + p.trailer_rear, 0.0, hw)
    return tractor, trailer


def _fast_rect_circle_dist(cx, cy, c_th, s_th, back, front, hw, ox, oy, rad):
    dx = ox - cx
    dy = oy - cy
    lx = c_th * dx + s_th * dy
    ly = -s_th * dx + c_th * dy
    qx = min(max(lx, -back), front)
    qy = min(max(ly, -hw), hw)
    return math.hypot(lx - qx, ly - qy) - rad


def fast_body_clearance(state, obstacles, p):
    """Exact OBB-to-circle and OBB-to-polygon clearance for rollouts."""
    x, y, th, tht = state
    hw = 0.5 * p.body_width
    c1, s1 = math.cos(th), math.sin(th)
    c2, s2 = math.cos(tht), math.sin(tht)
    tr_back = p.L2 + p.trailer_rear
    d_min = math.inf
    tr_poly = None
    for o in obstacles:
        if o.get("type", "circle") == "circle":
            pos = o["pos"]
            ox, oy = float(pos[0]), float(pos[1])
            rad = float(o["rad"])
            if abs(ox - x) > 5.0 or abs(oy - y) > 5.0:
                continue
            d1 = _fast_rect_circle_dist(x, y, c1, s1, p.tractor_rear, p.tractor_front, hw, ox, oy, rad)
            d2 = _fast_rect_circle_dist(x, y, c2, s2, tr_back, 0.0, hw, ox, oy, rad)
            d = d1 if d1 < d2 else d2
            if d < d_min:
                d_min = d
        else:
            if tr_poly is None:
                tr_poly, tl_poly = footprint(state, p)
            g = o["geom"]
            d = min(tr_poly.distance(g), tl_poly.distance(g))
            if d < d_min:
                d_min = d
    return max(0.0, d_min)
