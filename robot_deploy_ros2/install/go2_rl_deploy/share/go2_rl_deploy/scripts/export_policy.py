#!/usr/bin/env python3
"""Export an RSL-RL (Isaac Lab) checkpoint into a torch-free policy for the ROS 2 deployment.

Run it with the Isaac Lab python (it needs torch), NOT with the ROS 2 python:

    conda activate env_isaaclab
    python export_policy.py                      # latest run + latest checkpoint
    python export_policy.py --run 2026-12-07_01-17-14 --checkpoint model_37400.pt

It writes, in the deploy package (go2_rl_deploy/policy/ by default):
    policy.npz         actor MLP weights (W0, b0, W1, b1, ...) [+ obs_mean / obs_std if obs normalization was used]
    policy_meta.json   everything the deployment needs to rebuild the observation / action exactly as in training,
                       read from the run's params/env.yaml and params/agent.yaml (action scale, default joint
                       positions, PD gains, control period, observation layout, command ranges, ...)

The ROS 2 node then only needs numpy to run the policy.
"""

import argparse
import datetime
import glob
import json
import os
import re
import sys

import numpy as np
import torch
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_LOG_ROOT = os.path.normpath(
    os.path.join(HERE, "..", "..", "..", "..", "my_robot", "logs", "rsl_rl", "unitree_go2_flat")
)
DEFAULT_OUT_DIR = os.path.normpath(os.path.join(HERE, "..", "policy"))

# Joint order used by Isaac Lab for this robot (PhysX breadth-first order of the USD articulation:
# base -> 4 hips -> 4 thighs -> 4 calves). This is the order of the 12 joint entries of the observation
# (joint_pos_rel, joint_vel_rel, last_action) and of the 12 actions.
# To double check it in Isaac Lab: print(env.unwrapped.scene["robot"].joint_names)
ISAAC_JOINT_NAMES = [
    "FL_hip_joint", "FR_hip_joint", "RL_hip_joint", "RR_hip_joint",
    "FL_thigh_joint", "FR_thigh_joint", "RL_thigh_joint", "RR_thigh_joint",
    "FL_calf_joint", "FR_calf_joint", "RL_calf_joint", "RR_calf_joint",
]

# Size of each observation term of the "policy" group (in the order they are concatenated).
KNOWN_OBS_TERM_DIMS = {
    "base_lin_vel": 3,
    "base_ang_vel": 3,
    "projected_gravity": 3,
    "velocity_commands": 3,
    "joint_pos": 12,
    "joint_vel": 12,
    "actions": 12,
}
OBS_GROUP_NON_TERM_KEYS = {
    "concatenate_terms", "enable_corruption", "history_length", "flatten_history_dim",
    "concatenate_dim", "func", "params", "modifiers", "noise", "clip", "scale",
}


# --------------------------------------------------------------------------------------------------
# YAML loader that tolerates the python-specific tags written by Isaac Lab (!!python/tuple, slices, ...)
# --------------------------------------------------------------------------------------------------
class _IsaacYamlLoader(yaml.SafeLoader):
    pass


def _construct_python_tag(loader, tag_suffix, node):
    if isinstance(node, yaml.SequenceNode):
        return loader.construct_sequence(node, deep=True)
    if isinstance(node, yaml.MappingNode):
        return loader.construct_mapping(node, deep=True)
    return loader.construct_scalar(node)


_IsaacYamlLoader.add_multi_constructor("tag:yaml.org,2002:python/", _construct_python_tag)


def load_isaac_yaml(path):
    with open(path, encoding="utf-8") as f:
        return yaml.load(f, Loader=_IsaacYamlLoader)


# --------------------------------------------------------------------------------------------------
def find_latest_run(log_root):
    runs = sorted(d for d in glob.glob(os.path.join(log_root, "*")) if os.path.isdir(d) and glob.glob(os.path.join(d, "model_*.pt")))
    if not runs:
        sys.exit(f"[export] no run with model_*.pt found in {log_root}")
    return runs[-1]


def find_latest_checkpoint(run_dir):
    ckpts = glob.glob(os.path.join(run_dir, "model_*.pt"))
    return max(ckpts, key=lambda p: int(re.findall(r"model_(\d+)\.pt", os.path.basename(p))[0]))


def extract_actor(checkpoint):
    """Return (list of (W, b), normalizer or None) from an RSL-RL checkpoint (new and old formats)."""
    if "actor_state_dict" in checkpoint:  # rsl-rl >= 4 (MLPModel)
        sd = checkpoint["actor_state_dict"]
        layer_re = re.compile(r"^mlp\.(\d+)\.weight$")
        prefix = "mlp."
        norm_prefix = "obs_normalizer."
    elif "model_state_dict" in checkpoint:  # rsl-rl < 4 (ActorCritic)
        sd = checkpoint["model_state_dict"]
        layer_re = re.compile(r"^actor\.(\d+)\.weight$")
        prefix = "actor."
        norm_prefix = "actor_obs_normalizer."
    else:
        sys.exit(f"[export] unknown checkpoint format, keys = {list(checkpoint.keys())}")

    idx = sorted(int(m.group(1)) for k in sd for m in [layer_re.match(k)] if m)
    layers = [
        (sd[f"{prefix}{i}.weight"].detach().cpu().numpy().astype(np.float64),
         sd[f"{prefix}{i}.bias"].detach().cpu().numpy().astype(np.float64))
        for i in idx
    ]
    normalizer = None
    if f"{norm_prefix}_mean" in sd:
        normalizer = (
            sd[f"{norm_prefix}_mean"].detach().cpu().numpy().reshape(-1).astype(np.float64),
            sd[f"{norm_prefix}_std"].detach().cpu().numpy().reshape(-1).astype(np.float64),
        )
    return layers, normalizer


def numpy_forward(obs, layers, activation, normalizer, eps=1e-2):
    x = obs
    if normalizer is not None:
        x = (x - normalizer[0]) / (normalizer[1] + eps)
    for i, (w, b) in enumerate(layers):
        x = x @ w.T + b
        if i < len(layers) - 1:
            x = np.where(x > 0.0, x, np.expm1(np.minimum(x, 0.0))) if activation == "elu" else np.maximum(x, 0.0)
    return x


def torch_forward(obs, layers, activation, normalizer, eps=1e-2):
    act = torch.nn.ELU() if activation == "elu" else torch.nn.ReLU()
    x = torch.as_tensor(obs, dtype=torch.float32)
    if normalizer is not None:
        x = (x - torch.as_tensor(normalizer[0], dtype=torch.float32)) / (torch.as_tensor(normalizer[1], dtype=torch.float32) + eps)
    for i, (w, b) in enumerate(layers):
        x = torch.nn.functional.linear(x, torch.as_tensor(w, dtype=torch.float32), torch.as_tensor(b, dtype=torch.float32))
        if i < len(layers) - 1:
            x = act(x)
    return x.numpy()


def resolve_patterns(pattern_dict, names, default=None):
    out = []
    for n in names:
        val = default
        for pat, v in pattern_dict.items():
            if re.fullmatch(pat, n):
                val = v
        if val is None:
            sys.exit(f"[export] no value found for joint {n} in {pattern_dict}")
        out.append(float(val))
    return out


def per_joint(value, names):
    """Isaac Lab actuator values are either a float or a {regex: float} dict."""
    if isinstance(value, dict):
        return resolve_patterns(value, names)
    return [float(value)] * len(names)


def extract_env_meta(env_cfg):
    robot = env_cfg["scene"]["robot"]
    act = env_cfg["actions"]["joint_pos"]
    obs_group = env_cfg["observations"]["policy"]

    # observation layout (order of the dict == order of concatenation)
    obs_terms = []
    for name, term in obs_group.items():
        if name in OBS_GROUP_NON_TERM_KEYS or term is None or not isinstance(term, dict):
            continue
        if name not in KNOWN_OBS_TERM_DIMS:
            sys.exit(f"[export] observation term '{name}' is not supported by the deployment node")
        if term.get("scale") not in (None, 1.0) or term.get("clip") is not None:
            sys.exit(f"[export] observation term '{name}' uses scale/clip, the deployment node does not handle it yet")
        if term.get("history_length", 0) not in (0, None):
            sys.exit(f"[export] observation term '{name}' uses an history, not supported yet")
        obs_terms.append({"name": name, "dim": KNOWN_OBS_TERM_DIMS[name], "func": term.get("func")})

    actuators = {}
    for act_name, a in robot["actuators"].items():
        actuators[act_name] = {
            "class_type": a.get("class_type"),
            "joint_names_expr": a.get("joint_names_expr"),
            "stiffness": a.get("stiffness"),
            "damping": a.get("damping"),
            "effort_limit": a.get("effort_limit"),
            "saturation_effort": a.get("saturation_effort"),
            "velocity_limit": a.get("velocity_limit"),
        }
    # Here a single actuator group drives all 12 joints.
    a0 = next(iter(robot["actuators"].values()))

    if not act.get("use_default_offset", True) or act.get("clip") is not None:
        sys.exit("[export] action term without default offset / with clip is not supported yet")
    if not str(act.get("class_type", "")).endswith("JointPositionAction"):
        sys.exit(f"[export] unsupported action term {act.get('class_type')}")

    cmd = env_cfg["commands"]["base_velocity"]
    return {
        "control_dt": float(env_cfg["sim"]["dt"]) * int(env_cfg["decimation"]),
        "sim_dt": float(env_cfg["sim"]["dt"]),
        "decimation": int(env_cfg["decimation"]),
        "action_scale": float(act["scale"]),
        "default_joint_pos": resolve_patterns(robot["init_state"]["joint_pos"], ISAAC_JOINT_NAMES),
        "default_joint_vel": [0.0] * len(ISAAC_JOINT_NAMES),
        "init_base_pos": [float(v) for v in robot["init_state"]["pos"]],
        "stiffness": per_joint(a0["stiffness"], ISAAC_JOINT_NAMES),
        "damping": per_joint(a0["damping"], ISAAC_JOINT_NAMES),
        "effort_limit": per_joint(a0.get("saturation_effort") or a0["effort_limit"], ISAAC_JOINT_NAMES),
        "actuators": actuators,
        "observation_terms": obs_terms,
        "command_ranges": {k: [float(x) for x in v] for k, v in cmd["ranges"].items() if v is not None},
        "heading_command": bool(cmd.get("heading_command", False)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--log_root", default=DEFAULT_LOG_ROOT, help="logs/rsl_rl/<experiment_name> folder")
    parser.add_argument("--run", default=None, help="run folder name (default: latest)")
    parser.add_argument("--checkpoint", default=None, help="model_XXXX.pt (default: highest iteration)")
    parser.add_argument("--out_dir", default=DEFAULT_OUT_DIR)
    parser.add_argument("--compare_jit", default=None,
                        help="optional exported/policy.pt (TorchScript from play.py) of the SAME checkpoint to cross-check")
    args = parser.parse_args()

    run_dir = os.path.join(args.log_root, args.run) if args.run else find_latest_run(args.log_root)
    ckpt_path = os.path.join(run_dir, args.checkpoint) if args.checkpoint else find_latest_checkpoint(run_dir)
    print(f"[export] run        : {run_dir}")
    print(f"[export] checkpoint : {ckpt_path}")

    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    layers, normalizer = extract_actor(checkpoint)

    agent_cfg = load_isaac_yaml(os.path.join(run_dir, "params", "agent.yaml"))
    env_cfg = load_isaac_yaml(os.path.join(run_dir, "params", "env.yaml"))
    actor_cfg = agent_cfg.get("actor") or agent_cfg.get("policy") or {}
    activation = actor_cfg.get("activation", "elu")
    if activation not in ("elu", "relu"):
        sys.exit(f"[export] activation {activation} not supported")

    meta = extract_env_meta(env_cfg)
    obs_dim = sum(t["dim"] for t in meta["observation_terms"])
    if layers[0][0].shape[1] != obs_dim:
        sys.exit(f"[export] network input {layers[0][0].shape[1]} != observation size {obs_dim} from env.yaml")
    if layers[-1][0].shape[0] != len(ISAAC_JOINT_NAMES):
        sys.exit(f"[export] network output {layers[-1][0].shape[0]} != 12 joints")

    # --- self check: numpy forward == torch forward ------------------------------------------------
    rng = np.random.default_rng(0)
    test_obs = rng.normal(size=(256, obs_dim))
    err = float(np.abs(numpy_forward(test_obs, layers, activation, normalizer) -
                       torch_forward(test_obs, layers, activation, normalizer)).max())
    print(f"[export] numpy vs torch max abs diff : {err:.2e}")
    if err > 1e-4:
        sys.exit("[export] numpy implementation does not match torch!")

    if args.compare_jit:
        jit = torch.jit.load(args.compare_jit, map_location="cpu")
        jit.eval()
        with torch.no_grad():
            ref = jit(torch.as_tensor(test_obs, dtype=torch.float32)).numpy()
        jit_err = float(np.abs(numpy_forward(test_obs, layers, activation, normalizer) - ref).max())
        print(f"[export] numpy vs exported TorchScript max abs diff : {jit_err:.2e}")

    # --- write files --------------------------------------------------------------------------------
    os.makedirs(args.out_dir, exist_ok=True)
    arrays = {}
    for i, (w, b) in enumerate(layers):
        arrays[f"W{i}"] = w
        arrays[f"b{i}"] = b
    if normalizer is not None:
        arrays["obs_mean"], arrays["obs_std"] = normalizer
    np.savez(os.path.join(args.out_dir, "policy.npz"), **arrays)

    meta.update({
        "source_run": os.path.abspath(run_dir),
        "source_checkpoint": os.path.abspath(ckpt_path),
        "iteration": int(checkpoint.get("iter", -1)),
        "export_date": datetime.datetime.now().isoformat(timespec="seconds"),
        "activation": activation,
        "layer_sizes": [int(layers[0][0].shape[1])] + [int(w.shape[0]) for w, _ in layers],
        "obs_normalization": normalizer is not None,
        "obs_normalizer_eps": 1e-2,
        "obs_dim": obs_dim,
        "action_dim": len(ISAAC_JOINT_NAMES),
        "joint_names": ISAAC_JOINT_NAMES,
        "numpy_vs_torch_max_err": err,
    })
    with open(os.path.join(args.out_dir, "policy_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(f"[export] network    : {meta['layer_sizes']} ({activation}), obs normalization: {meta['obs_normalization']}")
    print(f"[export] obs layout : {[(t['name'], t['dim']) for t in meta['observation_terms']]}")
    print(f"[export] action     : q_target = default + {meta['action_scale']} * a   (control dt = {meta['control_dt']} s)")
    print(f"[export] PD         : Kp = {meta['stiffness'][0]}, Kd = {meta['damping'][0]}, tau_max = {meta['effort_limit'][0]}")
    print(f"[export] written to : {os.path.abspath(args.out_dir)}")
    print("[export] -> rebuild the ROS 2 workspace (colcon build) so the installed copy is updated.")


if __name__ == "__main__":
    main()
