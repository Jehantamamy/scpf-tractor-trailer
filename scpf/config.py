"""Simulation and controller parameters (Table 1 of the manuscript)."""
from dataclasses import dataclass, asdict
import math


@dataclass
class Params:
    # Integration and kinematics
    dt: float = 0.1                  # control / integration period [s]
    v: float = 1.0                   # nominal forward speed on active domain [m/s]
    L1: float = 0.8                  # tractor wheelbase [m]
    L2: float = 1.2                  # hitch-to-trailer-axle distance [m]
    body_width: float = 0.6          # body width of tractor and trailer w_veh [m]
    tractor_front: float = 1.0       # rear axle to tractor front bumper L_f1 = L1 + l_f1 [m]
    tractor_rear: float = 0.2        # rear axle to tractor rear bumper l_r1 [m]
    trailer_rear: float = 0.2        # trailer axle to trailer rear bumper l_r2 [m]

    # Actuator limits (Assumptions 2-3, Eq. 17)
    delta_max_deg: float = 45.0      # steering travel limit [deg]
    delta_rate_max: float = 1.0      # pre-filter steering slew-rate limit [rad/s]
    alpha_steer: float = 0.5         # first-order smoothing filter coefficient
    rate_ref_applied: bool = False   # False: cascaded internal rate state delta_{rate,k-1}; True: coupled to delta_{k-1}

    # Articulation thresholds
    gamma_safe_deg: float = 60.0     # governor intervention threshold [deg]
    gamma_max_deg: float = 70.0      # mechanical jackknife limit [deg]

    # Common potential-field gains (shared by APF, CPF, CBF-QP, and SCPF)
    k_att: float = 5.0
    k_rep: float = 10.0
    rho_0: float = 3.0               # obstacle influence radius [m]
    d_floor: float = 0.05            # clearance floor in the repulsive law [m]
    F_sat: float = 50.0              # saturation of the resultant field
    k_head: float = 1.0              # heading-error-to-steering gain (all methods)
    k_t: float = 2.5                 # tangential (circulatory) gain relative to repulsion

    # SCPF-specific terms
    k_overdrive: float = 5.0         # attractive gain multiplier toward a subgoal
    eta_g: float = 0.8               # goal-proximity attenuation range factor
    w_single: float = 2.0            # repulsion weight of isolated obstacles
    w_cluster: float = 0.6           # repulsion weight of clustered obstacles / lids
    rho_trailer: float = 1.5         # trailer clearance base radius [m]
    k_gamma: float = 1.5             # trailer clearance expansion gain [1/rad]
    k_trailer: float = 1.0           # trailer correction gain
    tau_trailer_max_deg: float = 45.0  # bound on trailer correction [deg]
    k_jk: float = 10.0               # virtual counter-torque gain
    eps_latch: float = 1.0           # subgoal latch radius [m]
    stage_dist: float = 2.5          # portal staging distance along the portal normal [m]
    R_sense: float = 8.0             # sensing radius [m]
    eps_disc: float = 0.0058         # range-scan discretization tolerance (d_margin = 0.3866 + 0.0058 = 0.3924 m -> W_swept = 2.1200 m) [m]

    # Episode termination
    goal_tol: float = 1.0            # goal acceptance radius at tractor rear axle [m] (front bumper at goal)
    max_steps: int = 1500            # 150 s horizon
    stall_window: int = 100          # 10 s sliding window
    stall_dist: float = 1.0          # minimum displacement within the window [m]

    # Component toggles (ablation)
    use_hysteresis: bool = True
    use_projection: bool = True
    use_hull: bool = True
    use_gap_screening: bool = True
    use_governor: bool = True
    use_trailer_zone: bool = True
    use_goal_attenuation: bool = True

    @property
    def delta_max(self) -> float:
        return math.radians(self.delta_max_deg)

    @property
    def gamma_safe(self) -> float:
        return math.radians(self.gamma_safe_deg)

    @property
    def gamma_max(self) -> float:
        return math.radians(self.gamma_max_deg)

    @property
    def R_min(self) -> float:
        """Minimum tractor rear-axle turning radius L1 / tan(delta_max) = 0.80 m."""
        return self.L1 / math.tan(self.delta_max)

    @property
    def delta_R_front_out(self) -> float:
        """Maximum radial projection of outer front tractor bumper corner beyond R_min (0.6866 m)."""
        hw = 0.5 * self.body_width
        return math.hypot(self.R_min + hw, self.tractor_front) - self.R_min

    @property
    def delta_R_swing(self) -> float:
        """Outward front-overhang swing beyond straight-line half-width w_veh/2 (0.3866 m)."""
        return self.delta_R_front_out - 0.5 * self.body_width

    @property
    def d_margin(self) -> float:
        """Combined front-overhang swing-out and discretization margin (0.3866 + 0.0058 = 0.3924 m)."""
        return self.delta_R_swing + self.eps_disc

    @property
    def delta_R_max(self) -> float:
        """Transient trailer linkage off-tracking evaluated at the jackknife limit L2*sin(70 deg) = 1.1276 m."""
        return self.L2 * math.sin(self.gamma_max)

    def W_body(self, delta: float, gamma: float) -> float:
        """Instantaneous full-body swept width for steering angle delta [rad] and articulation gamma [rad]."""
        hw = 0.5 * self.body_width
        tan_d = abs(math.tan(delta))
        if tan_d < 1e-6:
            swing = 0.0
        else:
            R = self.L1 / tan_d
            swing = math.hypot(R + hw, self.tractor_front) - (R + hw)
        return self.body_width + self.L2 * math.sin(abs(gamma)) + swing

    @property
    def W_swept(self) -> float:
        """Worst-case full-body swept envelope W_swept = w_veh + L2*sin(gamma_max) + delta_R_swing + eps_disc."""
        return self.body_width + self.delta_R_max + self.d_margin

    def to_dict(self):
        d = asdict(self)
        d["R_min"] = self.R_min
        d["delta_R_front_out"] = self.delta_R_front_out
        d["delta_R_swing"] = self.delta_R_swing
        d["delta_R_max"] = self.delta_R_max
        d["d_margin"] = self.d_margin
        d["W_swept"] = self.W_swept
        return d
