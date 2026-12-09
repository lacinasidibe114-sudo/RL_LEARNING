#!/usr/bin/env python3
"""Extract the mass properties that Isaac Lab / PhysX REALLY simulates for the Go2, for the Gazebo model.

Why: the USD (my_robot/source/my_robot/data/go2.usd) gives masses and COMs but no inertia tensor
(diagonalInertia = 0), so PhysX computes the inertias from the collision shapes, and the links
'imu' and 'radar' (mass 0 in the URDF, no collider) get the PhysX default mass of 1 kg each.
The policy was trained on THAT robot (17.0 kg), not on the URDF one (16.1 kg with the 12 rotor links that
the USD does not have). The launch file uses the yaml written here to give Gazebo the same mass properties.

Run with the Isaac Lab python (starts Isaac Sim headless, ~1 min):
    conda activate env_isaaclab
    python extract_isaac_inertia.py [--task Template-My-Robot-Flat-Play-v0]
Writes go2_rl_deploy/config/isaac_inertial.yaml (then: colcon build).
"""
import argparse
import os

from isaaclab.app import AppLauncher

HERE = os.path.dirname(os.path.abspath(__file__))
parser = argparse.ArgumentParser()
parser.add_argument("--task", default="Template-My-Robot-Flat-Play-v0")
parser.add_argument("--out", default=os.path.normpath(os.path.join(HERE, "..", "config", "isaac_inertial.yaml")))
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.headless = True
app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import yaml  # noqa: E402

import isaaclab_tasks  # noqa: E402,F401
import my_robot.tasks  # noqa: E402,F401
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402

env_cfg = parse_env_cfg(args.task, device="cuda:0", num_envs=1)
env_cfg.events.add_base_mass = None   # nominal masses (no randomization)
env_cfg.events.base_com = None
env = gym.make(args.task, cfg=env_cfg)
robot = env.unwrapped.scene["robot"]
view = robot.root_physx_view
masses = view.get_masses()[0].cpu()
coms = view.get_coms()[0].cpu()          # (B, 7): position + quaternion (x, y, z, w) of the COM frame
inertias = view.get_inertias()[0].cpu()  # (B, 9): inertia tensor about the COM

links = {}
for i, name in enumerate(robot.body_names):
    m = float(masses[i])
    if m < 1e-5:
        continue
    I = [float(v) for v in inertias[i]]
    links[name] = {
        "mass": round(m, 6),
        "com": [round(float(v), 6) for v in coms[i][:3]],
        "com_quat_xyzw": [round(float(v), 6) for v in coms[i][3:7]],
        "ixx": I[0], "ixy": I[1], "ixz": I[2], "iyy": I[4], "iyz": I[5], "izz": I[8],
    }
data = {
    "source": "Isaac Lab PhysX view of " + args.task,
    "total_mass": round(float(masses.sum()), 4),
    "links": links,
}
with open(args.out, "w", encoding="utf-8") as f:
    yaml.safe_dump(data, f, sort_keys=False)
print(f"[inertia] total mass {data['total_mass']} kg, {len(links)} bodies -> {args.out}", flush=True)
for n, v in links.items():
    print(f"[inertia] {n:14s} m={v['mass']:.4f} com={v['com']} quat={v['com_quat_xyzw']}", flush=True)
env.close()
app.close()
