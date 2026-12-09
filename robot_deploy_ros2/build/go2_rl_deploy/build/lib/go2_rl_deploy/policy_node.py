#!/usr/bin/env python3
"""ROS 2 node that runs the Isaac Lab / RSL-RL locomotion policy on the Go2 (Gazebo or real robot bridge).

It rebuilds, at every control step (0.02 s = sim.dt 0.005 x decimation 4), EXACTLY the observation used in
training (my_robot/.../velocity_env_cfg.py, ObservationsCfg.PolicyCfg, in this order):

    base_lin_vel       (3)  linear velocity of the base COM, expressed in the base frame        [m/s]
    base_ang_vel       (3)  angular velocity of the base, expressed in the base frame          [rad/s]
    projected_gravity  (3)  unit gravity vector (0, 0, -1) expressed in the base frame
    velocity_commands  (3)  (vx, vy, wz) command                                               [m/s, rad/s]
    joint_pos         (12)  q - q_default
    joint_vel         (12)  dq
    actions           (12)  previous raw action of the network

then  a = MLP(obs)  and  q_target = q_default + action_scale * a  (JointPositionAction, scale 0.25).
q_target is sent to the ros2_control `pid_controller` that applies, at 200 Hz like Isaac Lab,
the same explicit PD as the Isaac Lab DCMotor actuator:  tau = Kp (q_target - q) - Kd dq   (Kp 25, Kd 0.5).

The 12 joints are always handled in the Isaac Lab order (policy_meta.json -> joint_names):
    FL_hip FR_hip RL_hip RR_hip  FL_thigh FR_thigh RL_thigh RR_thigh  FL_calf FR_calf RL_calf RR_calf

Start-up sequence (state machine), as on the real robot:
    WAITING  -> sensors + controller ready, holds the current (lying) posture
    STAND_UP -> smooth interpolation from the current posture to the default posture of the policy
    HOLD     -> keeps the default posture a moment
    POLICY   -> the neural network controls the robot, /cmd_vel is the velocity command
    FALLEN   -> the base tilted more than ~60 deg, or stayed below collapse_height (robot sitting on its belly):
                the policy is stopped (call ~/restart to stand up again)
"""

import json
import math
import os
import time

import numpy as np
import rclpy
from control_msgs.msg import MultiDOFCommand, MultiDOFStateStamped
from geometry_msgs.msg import Twist, TwistStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import Imu, JointState
from std_msgs.msg import Float32MultiArray, String
from std_srvs.srv import Trigger

WAITING, STAND_UP, HOLD, POLICY, FALLEN = "WAITING", "STAND_UP", "HOLD", "POLICY", "FALLEN"


# --------------------------------------------------------------------------------------------------
# Policy (pure numpy, no torch needed)
# --------------------------------------------------------------------------------------------------
class MLPPolicy:
    """Actor MLP exported by scripts/export_policy.py (validated against the RSL-RL TorchScript export)."""

    def __init__(self, npz_path: str, meta: dict):
        data = np.load(npz_path)
        n_layers = len([k for k in data.files if k.startswith("W")])
        self.layers = [(data[f"W{i}"].astype(np.float64), data[f"b{i}"].astype(np.float64)) for i in range(n_layers)]
        self.obs_mean = data["obs_mean"] if "obs_mean" in data.files else None
        self.obs_std = data["obs_std"] if "obs_std" in data.files else None
        self.eps = float(meta.get("obs_normalizer_eps", 1e-2))
        self.activation = meta.get("activation", "elu")
        self.obs_dim = self.layers[0][0].shape[1]
        self.action_dim = self.layers[-1][0].shape[0]

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        x = obs
        if self.obs_mean is not None:
            x = (x - self.obs_mean) / (self.obs_std + self.eps)
        last = len(self.layers) - 1
        for i, (w, b) in enumerate(self.layers):
            x = w @ x + b
            if i < last:
                x = np.where(x > 0.0, x, np.expm1(np.minimum(x, 0.0))) if self.activation == "elu" else np.maximum(x, 0.0)
        return x


def quat_to_rot(x: float, y: float, z: float, w: float) -> np.ndarray:
    """Rotation matrix base->world from a (x, y, z, w) quaternion."""
    n = math.sqrt(x * x + y * y + z * z + w * w)
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def stamp_to_sec(stamp) -> float:
    return stamp.sec + stamp.nanosec * 1e-9


# --------------------------------------------------------------------------------------------------
class Go2RLPolicyNode(Node):
    def __init__(self):
        super().__init__("go2_rl_policy")

        # ---------------- parameters ----------------
        p = self.declare_parameter
        p("policy_dir", "")
        p("joint_states_topic", "/joint_states")
        p("imu_topic", "/go2/imu")
        p("odom_topic", "/go2/odom")
        p("cmd_vel_topic", "/cmd_vel")
        p("reference_topic", "/joint_pd_controller/reference")
        p("controller_state_topic", "/joint_pd_controller/controller_state")
        p("cmd_vel_timeout", 0.0)            # [s] 0 = keep the last command forever
        p("default_command", [0.0, 0.0, 0.0])
        p("base_com_offset", [0.021112, 0.0, -0.005366])  # base COM in base frame (URDF inertial origin)
        p("lin_vel_source", "finite_difference")  # or "odom_twist"
        p("wait_after_ready", 1.0)          # [s]
        p("stand_up_duration", 2.5)         # [s]
        p("stand_hold_duration", 1.0)       # [s]
        p("auto_start", True)               # False -> wait for the ~/start service after standing up
        p("fall_gravity_z", -0.5)           # projected_gravity.z above this => fallen (tilt > 60 deg)
        p("collapse_height", 0.17)          # [m] base lower than this for collapse_time => collapsed (0 = off)
        p("collapse_time", 1.0)             # [s]
        p("cmd_max_accel", [0.0, 0.0])      # [m/s^2, rad/s^2] rate limit of the command (0 = step, as in training)
        p("log_period", 2.0)                # [s]
        p("publish_debug", True)
        p("obs_noise_scale", 0.0)           # x training noise (Isaac Lab enable_corruption): 0 = clean observations
        p("record_csv", "")                 # path: log t, command, obs, action, latencies at every policy step

        gp = lambda name: self.get_parameter(name).value  # noqa: E731
        policy_dir = gp("policy_dir")
        if not policy_dir:
            raise RuntimeError("parameter 'policy_dir' is empty")
        with open(os.path.join(policy_dir, "policy_meta.json"), encoding="utf-8") as f:
            self.meta = json.load(f)
        self.policy = MLPPolicy(os.path.join(policy_dir, "policy.npz"), self.meta)

        self.joint_names = list(self.meta["joint_names"])
        self.n = len(self.joint_names)
        self.q_default = np.array(self.meta["default_joint_pos"], dtype=np.float64)
        self.action_scale = float(self.meta["action_scale"])
        self.control_dt = float(self.meta["control_dt"])
        self.obs_terms = [(t["name"], int(t["dim"])) for t in self.meta["observation_terms"]]
        rng = self.meta.get("command_ranges", {})
        self.cmd_low = np.array([rng.get("lin_vel_x", [-1, 1])[0], rng.get("lin_vel_y", [-1, 1])[0], rng.get("ang_vel_z", [-1, 1])[0]])
        self.cmd_high = np.array([rng.get("lin_vel_x", [-1, 1])[1], rng.get("lin_vel_y", [-1, 1])[1], rng.get("ang_vel_z", [-1, 1])[1]])
        if sum(d for _, d in self.obs_terms) != self.policy.obs_dim or self.policy.action_dim != self.n:
            raise RuntimeError("policy_meta.json does not match policy.npz (observation/action sizes)")

        self.cmd_vel_timeout = float(gp("cmd_vel_timeout"))
        self.base_com_offset = np.array(gp("base_com_offset"), dtype=np.float64)
        self.lin_vel_source = gp("lin_vel_source")
        self.fall_gravity_z = float(gp("fall_gravity_z"))
        self.collapse_height = float(gp("collapse_height"))
        self.collapse_time = float(gp("collapse_time"))
        acc = list(gp("cmd_max_accel"))
        self.cmd_max_accel = np.array([acc[0], acc[0], acc[1]], dtype=np.float64)
        self.cmd_filtered = np.zeros(3)
        self.low_since = None
        self.publish_debug = bool(gp("publish_debug"))
        self.obs_noise_scale = float(gp("obs_noise_scale"))
        # uniform noise amplitudes used in training (velocity_env_cfg.py, ObservationsCfg.PolicyCfg)
        noise = {"base_lin_vel": 0.1, "base_ang_vel": 0.2, "projected_gravity": 0.05, "velocity_commands": 0.0,
                 "joint_pos": 0.01, "joint_vel": 1.5, "actions": 0.0}
        self.noise_amp = np.concatenate([np.full(d, noise.get(name, 0.0)) for name, d in self.obs_terms])
        self.rng = np.random.default_rng()
        self.csv = None
        if gp("record_csv"):
            self.csv = open(gp("record_csv"), "w", encoding="utf-8")
            obs_names = [f"obs_{name}_{i}" for name, d in self.obs_terms for i in range(d)]
            self.csv.write(",".join(["t", "dt_tick", "js_age", "odom_age", "imu_age", "height"] + obs_names +
                                    [f"act_{j}" for j in self.joint_names]) + "\n")

        # ---------------- state ----------------
        self.state = WAITING
        self.q = None
        self.dq = None
        self.js_index = None            # index of each policy joint inside the JointState message
        self._js_names = []
        self.js_stamp = self.imu_stamp = 0.0
        self.last_tick = None
        self.imu_ang_vel = None
        self.odom = None                # (t, position(3), quat xyzw(4), twist_lin_body(3))
        self.prev_odom_sample = None    # (t, position) used for the finite difference
        self.v_world = np.zeros(3)
        self.controller_active = False
        self.command = np.array(gp("default_command"), dtype=np.float64)
        self.last_cmd_time = None
        self.last_action = np.zeros(self.n)
        self.target = None
        self.phase_t0 = 0.0
        self.q_from = None
        self.ready_since = None
        self.stats = self._new_stats()
        self.last_log = 0.0
        self.last_wait_log = 0.0

        # ---------------- ROS interfaces ----------------
        self.create_subscription(JointState, gp("joint_states_topic"), self._on_joint_states, 10)
        self.create_subscription(Imu, gp("imu_topic"), self._on_imu, qos_profile_sensor_data)
        self.create_subscription(Odometry, gp("odom_topic"), self._on_odom, qos_profile_sensor_data)
        self.create_subscription(Twist, gp("cmd_vel_topic"), self._on_cmd_vel, 10)
        self.ctrl_state_sub = self.create_subscription(
            MultiDOFStateStamped, gp("controller_state_topic"), self._on_controller_state, 10)

        self.ref_pub = self.create_publisher(MultiDOFCommand, gp("reference_topic"), 10)
        latched = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.state_pub = self.create_publisher(String, "~/state", latched)
        self.vel_pub = self.create_publisher(TwistStamped, "~/base_velocity", 10)
        self.cmd_pub = self.create_publisher(TwistStamped, "~/command", 10)
        self.obs_pub = self.create_publisher(Float32MultiArray, "~/observation", 10)
        self.act_pub = self.create_publisher(Float32MultiArray, "~/action", 10)

        self.create_service(Trigger, "~/start", self._srv_start)
        self.create_service(Trigger, "~/restart", self._srv_restart)

        # Timer on the ROS clock => simulation time when use_sim_time is true.
        self.timer = self.create_timer(self.control_dt, self._on_timer)
        self._set_state(WAITING)

        self.get_logger().info(
            f"policy loaded: {self.meta.get('source_checkpoint', '?')} (iteration {self.meta.get('iteration')})\n"
            f"  network {self.meta.get('layer_sizes')} {self.policy.activation}, control dt {self.control_dt} s, "
            f"action scale {self.action_scale}\n"
            f"  joint order {self.joint_names}\n"
            f"  default q {np.round(self.q_default, 3).tolist()}\n"
            f"  commands clipped to vx {self.cmd_low[0]}..{self.cmd_high[0]}, vy {self.cmd_low[1]}..{self.cmd_high[1]}, "
            f"wz {self.cmd_low[2]}..{self.cmd_high[2]}")

    # ============================== callbacks ==============================
    def _on_joint_states(self, msg: JointState):
        if self.js_index is None or list(msg.name) != self._js_names:
            try:
                self.js_index = np.array([list(msg.name).index(j) for j in self.joint_names])
                self._js_names = list(msg.name)
                self.get_logger().info(f"/joint_states order {self._js_names} -> remapped to the Isaac Lab order")
            except ValueError as e:
                self.get_logger().error(f"joint missing in {msg.name}: {e}", throttle_duration_sec=5.0)
                self.js_index = None
                return
        pos = np.asarray(msg.position, dtype=np.float64)
        vel = np.asarray(msg.velocity, dtype=np.float64) if len(msg.velocity) == len(msg.name) else np.zeros(len(msg.name))
        self.q = pos[self.js_index]
        self.dq = vel[self.js_index]
        self.js_stamp = stamp_to_sec(msg.header.stamp)

    def _on_imu(self, msg: Imu):
        self.imu_ang_vel = np.array([msg.angular_velocity.x, msg.angular_velocity.y, msg.angular_velocity.z])
        self.imu_stamp = stamp_to_sec(msg.header.stamp)

    def _on_odom(self, msg: Odometry):
        p = msg.pose.pose.position
        o = msg.pose.pose.orientation
        tw = msg.twist.twist.linear
        self.odom = (stamp_to_sec(msg.header.stamp), np.array([p.x, p.y, p.z]),
                     np.array([o.x, o.y, o.z, o.w]), np.array([tw.x, tw.y, tw.z]))

    def _on_cmd_vel(self, msg: Twist):
        self.command = np.array([msg.linear.x, msg.linear.y, msg.angular.z])
        self.last_cmd_time = self._now()

    def _on_controller_state(self, _msg):
        if not self.controller_active:
            self.controller_active = True
            self.get_logger().info("joint_pd_controller is active")
            self.destroy_subscription(self.ctrl_state_sub)

    def _srv_start(self, _req, res):
        if self.state == HOLD:
            self._start_policy()
            res.success, res.message = True, "policy started"
        else:
            res.success, res.message = False, f"cannot start from state {self.state} (must be HOLD)"
        return res

    def _srv_restart(self, _req, res):
        if self.q is None:
            res.success, res.message = False, "no joint state yet"
            return res
        self._start_stand_up()
        res.success, res.message = True, "standing up again"
        return res

    # ============================== helpers ==============================
    def _now(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def _set_state(self, s: str):
        self.state = s
        self.state_pub.publish(String(data=s))
        self.get_logger().info(f"state -> {s}")

    def _publish_target(self, q_target: np.ndarray):
        self.target = q_target
        msg = MultiDOFCommand()
        msg.dof_names = self.joint_names
        msg.values = [float(v) for v in q_target]
        msg.values_dot = [0.0] * self.n  # => D term = Kd * (0 - dq), exactly like the Isaac Lab PD
        self.ref_pub.publish(msg)

    def _start_stand_up(self):
        self.q_from = self.q.copy()
        self.phase_t0 = self._now()
        self._set_state(STAND_UP)

    def _start_policy(self):
        self.last_action = np.zeros(self.n)  # Isaac Lab resets the last action to 0
        self.cmd_filtered = np.zeros(3)
        self.low_since = None
        self.stats = self._new_stats()
        self.last_log = self._now()
        self.last_tick = None
        self._set_state(POLICY)

    @staticmethod
    def _new_stats():
        return {"n": 0, "cmd": np.zeros(3), "meas": np.zeros(3), "abs_err": np.zeros(3), "height": 0.0, "t_inf": 0.0,
                "dt_max": 0.0, "js_age_max": 0.0, "odom_age_max": 0.0}

    def _update_base_velocity(self):
        """Linear velocity of the base COM in the base frame (Isaac Lab root_lin_vel_b == root_com_lin_vel_b)."""
        t, pos, quat, twist_lin = self.odom
        rot = quat_to_rot(*quat)
        if self.lin_vel_source == "odom_twist":
            v_body = twist_lin
        else:
            if self.prev_odom_sample is not None and t > self.prev_odom_sample[0] + 1e-6:
                self.v_world = (pos - self.prev_odom_sample[1]) / (t - self.prev_odom_sample[0])
            if self.prev_odom_sample is None or t > self.prev_odom_sample[0] + 1e-6:
                self.prev_odom_sample = (t, pos.copy())
            v_body = rot.T @ self.v_world
        omega = self.imu_ang_vel
        v_com = v_body + np.cross(omega, self.base_com_offset)
        gravity_b = rot.T @ np.array([0.0, 0.0, -1.0])
        return v_com, omega, gravity_b, pos

    def _build_observation(self, v_com, omega, gravity_b, command):
        parts = {
            "base_lin_vel": v_com,
            "base_ang_vel": omega,
            "projected_gravity": gravity_b,
            "velocity_commands": command,
            "joint_pos": self.q - self.q_default,
            "joint_vel": self.dq,  # default joint velocity is 0
            "actions": self.last_action,
        }
        obs = np.concatenate([parts[name] for name, _ in self.obs_terms])
        if self.obs_noise_scale > 0.0:
            obs = obs + self.obs_noise_scale * self.noise_amp * self.rng.uniform(-1.0, 1.0, obs.shape)
        return obs

    def _current_command(self, now):
        cmd = self.command
        if self.cmd_vel_timeout > 0.0 and self.last_cmd_time is not None and now - self.last_cmd_time > self.cmd_vel_timeout:
            cmd = np.zeros(3)
        cmd = np.clip(cmd, self.cmd_low, self.cmd_high)
        if np.any(self.cmd_max_accel > 0.0):
            step = np.where(self.cmd_max_accel > 0.0, self.cmd_max_accel * self.control_dt, np.inf)
            self.cmd_filtered = self.cmd_filtered + np.clip(cmd - self.cmd_filtered, -step, step)
            return self.cmd_filtered.copy()
        return cmd

    # ============================== control loop ==============================
    def _on_timer(self):
        now = self._now()
        missing = [n for n, v in (("joint_states", self.q), ("imu", self.imu_ang_vel), ("odometry", self.odom)) if v is None]
        if missing:
            if now - self.last_wait_log > 3.0 or self.last_wait_log == 0.0:
                self.get_logger().info(f"waiting for {missing} ...")
                self.last_wait_log = now
            return

        v_com, omega, gravity_b, pos = self._update_base_velocity()

        if self.state == WAITING:
            if self.target is None:
                self.target = self.q.copy()  # hold the posture we find the robot in
            self._publish_target(self.target)
            if not self.controller_active:
                if now - self.last_wait_log > 3.0:
                    self.get_logger().info("waiting for joint_pd_controller to be active ...")
                    self.last_wait_log = now
                return
            if self.ready_since is None:
                self.ready_since = now
            if now - self.ready_since >= float(self.get_parameter("wait_after_ready").value):
                self._start_stand_up()
            return

        if self.state == STAND_UP:
            duration = max(1e-3, float(self.get_parameter("stand_up_duration").value))
            alpha = min(1.0, (now - self.phase_t0) / duration)
            s = 0.5 * (1.0 - math.cos(math.pi * alpha))
            self._publish_target(self.q_from + s * (self.q_default - self.q_from))
            if alpha >= 1.0:
                self.phase_t0 = now
                self._set_state(HOLD)
            return

        if self.state == HOLD:
            self._publish_target(self.q_default)
            if bool(self.get_parameter("auto_start").value) and \
                    now - self.phase_t0 >= float(self.get_parameter("stand_hold_duration").value):
                self._start_policy()
            return

        if self.state == FALLEN:
            self._publish_target(self.q.copy())  # no stiffness: only the D term damps the motion
            return

        # ------------------------------ POLICY ------------------------------
        if gravity_b[2] > self.fall_gravity_z:
            self.get_logger().error(
                f"robot fell (projected gravity {np.round(gravity_b, 2).tolist()}), policy stopped. "
                "Call: ros2 service call /go2_rl_policy/restart std_srvs/srv/Trigger")
            self._set_state(FALLEN)
            return
        if self.collapse_height > 0.0:
            if pos[2] < self.collapse_height:
                self.low_since = now if self.low_since is None else self.low_since
                if now - self.low_since >= self.collapse_time:
                    self.get_logger().error(
                        f"robot collapsed (base height {pos[2]:.3f} m < {self.collapse_height} m), policy stopped. "
                        "Call: ros2 service call /go2_rl_policy/restart std_srvs/srv/Trigger")
                    self._set_state(FALLEN)
                    return
            else:
                self.low_since = None

        command = self._current_command(now)
        obs = self._build_observation(v_com, omega, gravity_b, command)
        t0 = time.perf_counter()
        action = self.policy(obs)
        t_inf = time.perf_counter() - t0
        self.last_action = action
        self._publish_target(self.q_default + self.action_scale * action)

        # ---------------- monitoring ----------------
        meas = np.array([v_com[0], v_com[1], omega[2]])
        st = self.stats
        st["n"] += 1
        st["cmd"] += command
        st["meas"] += meas
        st["abs_err"] += np.abs(meas - command)
        st["height"] += pos[2]
        st["t_inf"] += t_inf
        dt_tick = now - self.last_tick if self.last_tick is not None else self.control_dt
        self.last_tick = now
        js_age, odom_age, imu_age = now - self.js_stamp, now - self.odom[0], now - self.imu_stamp
        st["dt_max"] = max(st["dt_max"], dt_tick)
        st["js_age_max"] = max(st["js_age_max"], js_age)
        st["odom_age_max"] = max(st["odom_age_max"], odom_age)
        if self.csv is not None:
            row = [now, dt_tick, js_age, odom_age, imu_age, pos[2]] + obs.tolist() + action.tolist()
            self.csv.write(",".join(f"{v:.6g}" for v in row) + "\n")
        if self.publish_debug:
            stamp = self.get_clock().now().to_msg()
            tw = TwistStamped()
            tw.header.stamp, tw.header.frame_id = stamp, "base"
            tw.twist.linear.x, tw.twist.linear.y, tw.twist.linear.z = (float(v) for v in v_com)
            tw.twist.angular.x, tw.twist.angular.y, tw.twist.angular.z = (float(v) for v in omega)
            self.vel_pub.publish(tw)
            cm = TwistStamped()
            cm.header.stamp, cm.header.frame_id = stamp, "base"
            cm.twist.linear.x, cm.twist.linear.y, cm.twist.angular.z = (float(v) for v in command)
            self.cmd_pub.publish(cm)
            self.obs_pub.publish(Float32MultiArray(data=[float(v) for v in obs]))
            self.act_pub.publish(Float32MultiArray(data=[float(v) for v in action]))

        log_period = float(self.get_parameter("log_period").value)
        if log_period > 0.0 and now - self.last_log >= log_period and st["n"] > 0:
            k = st["n"]
            c, m, e = st["cmd"] / k, st["meas"] / k, st["abs_err"] / k
            self.get_logger().info(
                f"cmd vx {c[0]:+.2f} vy {c[1]:+.2f} wz {c[2]:+.2f} | "
                f"measured vx {m[0]:+.2f} vy {m[1]:+.2f} wz {m[2]:+.2f} | "
                f"|err| {e[0]:.2f} {e[1]:.2f} {e[2]:.2f} | height {st['height'] / k:.3f} m | "
                f"inference {1e3 * st['t_inf'] / k:.2f} ms | {k} steps, max dt {1e3 * st['dt_max']:.0f} ms, "
                f"max age joints {1e3 * st['js_age_max']:.0f} ms odom {1e3 * st['odom_age_max']:.0f} ms")
            self.stats = self._new_stats()
            self.last_log = now


def main(args=None):
    rclpy.init(args=args)
    node = Go2RLPolicyNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node.csv is not None:
            node.csv.close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
