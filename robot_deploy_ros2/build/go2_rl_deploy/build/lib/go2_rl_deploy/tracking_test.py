#!/usr/bin/env python3
"""Automatic velocity-tracking test of the deployed policy.

Waits until go2_rl_policy is in the POLICY state, then sends a sequence of /cmd_vel commands and, for each
segment, compares the commanded velocity with the velocity measured by the policy node
(/go2_rl_policy/base_velocity, base COM velocity in the base frame = what Isaac Lab rewards).

    ros2 run go2_rl_deploy tracking_test --ros-args -p use_sim_time:=true

Each segment is (vx [m/s], vy [m/s], wz [rad/s], duration [s]); the first `settle_time` seconds of every segment
are not scored (transient).
"""

import numpy as np
import rclpy
from geometry_msgs.msg import Twist, TwistStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from std_msgs.msg import String

DEFAULT_SEGMENTS = [
    # vx,  vy,  wz, duration
    0.0, 0.0, 0.0, 4.0,
    0.5, 0.0, 0.0, 6.0,
    1.0, 0.0, 0.0, 6.0,
    -0.5, 0.0, 0.0, 6.0,
    0.0, 0.5, 0.0, 6.0,
    0.0, -0.5, 0.0, 6.0,
    0.0, 0.0, 1.0, 6.0,
    0.0, 0.0, -1.0, 6.0,
    0.6, 0.0, 0.6, 6.0,
    0.0, 0.0, 0.0, 4.0,
]


class TrackingTest(Node):
    def __init__(self):
        super().__init__("go2_tracking_test")
        self.declare_parameter("segments", DEFAULT_SEGMENTS)
        self.declare_parameter("settle_time", 2.0)
        self.declare_parameter("cmd_vel_topic", "/cmd_vel")
        seg = list(self.get_parameter("segments").value)
        self.segments = [tuple(seg[i:i + 4]) for i in range(0, len(seg), 4)]
        self.settle = float(self.get_parameter("settle_time").value)

        self.cmd_pub = self.create_publisher(Twist, self.get_parameter("cmd_vel_topic").value, 10)
        latched = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(String, "/go2_rl_policy/state", self._on_state, latched)
        self.create_subscription(TwistStamped, "/go2_rl_policy/base_velocity", self._on_vel, 10)
        self.create_subscription(Odometry, "/go2/odom", self._on_odom, qos_profile_sensor_data)

        self.policy_state = None
        self.fell = False
        self.height = None
        self.seg_idx = -1
        self.seg_t0 = None
        self.samples = []
        self.results = []
        self.done = False
        self.timer = self.create_timer(0.05, self._on_timer)
        self.get_logger().info("waiting for the policy (state POLICY) ...")

    def _now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def _on_state(self, msg):
        self.policy_state = msg.data
        if msg.data == "FALLEN":
            self.fell = True

    def _on_odom(self, msg):
        self.height = msg.pose.pose.position.z

    def _on_vel(self, msg):
        if self.seg_idx < 0 or self.seg_t0 is None or self.seg_idx >= len(self.segments):
            return
        if self._now() - self.seg_t0 >= self.settle:
            self.samples.append((msg.twist.linear.x, msg.twist.linear.y, msg.twist.angular.z,
                                 self.height if self.height is not None else np.nan))

    def _send(self, vx, vy, wz):
        t = Twist()
        t.linear.x, t.linear.y, t.angular.z = float(vx), float(vy), float(wz)
        self.cmd_pub.publish(t)

    def _close_segment(self):
        vx, vy, wz, _ = self.segments[self.seg_idx]
        if self.samples:
            s = np.array(self.samples)
            mean = s[:, :3].mean(axis=0)
            self.results.append(((vx, vy, wz), mean, np.abs(mean - np.array([vx, vy, wz])), np.nanmean(s[:, 3])))
        self.samples = []

    def _on_timer(self):
        if self.done:
            return
        if self.seg_idx < 0:
            if self.policy_state != "POLICY":
                return
            self.seg_idx, self.seg_t0 = 0, self._now()
            self.get_logger().info(f"policy running, starting {len(self.segments)} segments")
        now = self._now()
        if self.fell:
            self.get_logger().error("the robot FELL during the test")
            self._finish()
            return
        vx, vy, wz, dur = self.segments[self.seg_idx]
        if now - self.seg_t0 >= dur:
            self._close_segment()
            self.seg_idx += 1
            if self.seg_idx >= len(self.segments):
                self._finish()
                return
            self.seg_t0 = now
            vx, vy, wz, dur = self.segments[self.seg_idx]
            self.get_logger().info(f"segment {self.seg_idx}: vx {vx:+.2f} vy {vy:+.2f} wz {wz:+.2f} for {dur:.0f} s")
        self._send(vx, vy, wz)

    def _finish(self):
        self.done = True
        self._send(0.0, 0.0, 0.0)
        lines = ["", "=" * 86,
                 " command (vx, vy, wz)      | measured (vx, vy, wz)     | |error|               | height",
                 "-" * 86]
        for cmd, mean, err, h in self.results:
            lines.append(f" {cmd[0]:+5.2f} {cmd[1]:+5.2f} {cmd[2]:+5.2f}         | "
                         f"{mean[0]:+5.2f} {mean[1]:+5.2f} {mean[2]:+5.2f}         | "
                         f"{err[0]:4.2f} {err[1]:4.2f} {err[2]:4.2f}        | {h:.3f} m")
        if self.results:
            errs = np.array([r[2] for r in self.results])
            lines.append("-" * 86)
            lines.append(f" mean |error|: vx {errs[:, 0].mean():.3f} m/s, vy {errs[:, 1].mean():.3f} m/s, "
                         f"wz {errs[:, 2].mean():.3f} rad/s   (training error_vel_xy ~0.16, error_vel_yaw ~0.25)")
        lines.append(f" robot fell: {'YES' if self.fell else 'no'}")
        lines.append("=" * 86)
        self.get_logger().info("\n".join(lines))


def main(args=None):
    rclpy.init(args=args)
    node = TrackingTest()
    try:
        while rclpy.ok() and not node.done:
            rclpy.spin_once(node, timeout_sec=0.1)
        # make sure the zero command goes out before leaving
        for _ in range(5):
            rclpy.spin_once(node, timeout_sec=0.05)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
