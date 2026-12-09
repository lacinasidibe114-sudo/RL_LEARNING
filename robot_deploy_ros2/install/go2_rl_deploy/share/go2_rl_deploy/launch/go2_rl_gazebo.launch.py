"""Sim-to-sim test of the Isaac Lab Go2 locomotion policy in Gazebo (Ignition Fortress) with ROS 2 Humble.

    ros2 launch go2_rl_deploy go2_rl_gazebo.launch.py                 # Gazebo GUI
    ros2 launch go2_rl_deploy go2_rl_gazebo.launch.py gui:=false      # headless
    ros2 launch go2_rl_deploy go2_rl_gazebo.launch.py rviz:=true

Then drive the robot:  ros2 run teleop_twist_keyboard teleop_twist_keyboard
or run the automatic test: ros2 run go2_rl_deploy tracking_test --ros-args -p use_sim_time:=true

Pipeline:
    Gazebo --(ros_gz_bridge)--> /clock, /go2/imu, /go2/odom, /tf (odom->base)
    gz_ros2_control --> joint_state_broadcaster (/joint_states) + joint_pd_controller (PD, effort)
    go2_rl_policy: obs -> MLP -> q_target --> /joint_pd_controller/reference
"""

import json
import os
import xml.etree.ElementTree as ET

import xacro
import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, IncludeLaunchDescription, LogInfo, OpaqueFunction,
                            RegisterEventHandler)
from launch.event_handlers import OnProcessExit
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def apply_isaac_inertia(root, inertia_file):
    """Give every link the mass / COM / inertia that PhysX simulated during training.

    Links that do not exist (or are massless) in Isaac, e.g. the 12 *_rotor links of the URDF, become massless.
    """
    with open(inertia_file, encoding="utf-8") as f:
        links = yaml.safe_load(f)["links"]
    for link in root.findall("link"):
        old = link.find("inertial")
        if old is not None:
            link.remove(old)
        p = links.get(link.get("name"))
        if p is None:
            continue  # massless: lumped into its parent by Gazebo (fixed joints)
        inertial = ET.SubElement(link, "inertial")
        ET.SubElement(inertial, "origin", xyz=" ".join(f"{v:.6g}" for v in p["com"]), rpy="0 0 0")
        ET.SubElement(inertial, "mass", value=f"{p['mass']:.6g}")
        ET.SubElement(inertial, "inertia", **{k: f"{p[k]:.6g}" for k in ("ixx", "ixy", "ixz", "iyy", "iyz", "izz")})


def build_robot_description(xacro_file, mappings, effort_limit, mesh_share, inertia_file=""):
    """xacro -> URDF string, with the Isaac Lab torque saturation, mass properties and absolute mesh paths."""
    urdf = xacro.process_file(xacro_file, mappings=mappings).toxml()
    root = ET.fromstring(urdf)
    if inertia_file:
        apply_isaac_inertia(root, inertia_file)
    for joint in root.findall("joint"):
        if joint.get("type") in ("revolute", "continuous", "prismatic"):
            limit = joint.find("limit")
            if limit is not None and effort_limit > 0.0:
                limit.set("effort", f"{effort_limit:g}")
    urdf = ET.tostring(root, encoding="unicode")
    # file:// URIs work in Gazebo AND RViz without any resource path configuration
    return urdf.replace("package://go2_description/", f"file://{mesh_share}/")


def launch_setup(context, *args, **kwargs):
    cfg = lambda name: LaunchConfiguration(name).perform(context)  # noqa: E731
    gui = cfg("gui").lower() == "true"
    rviz = cfg("rviz").lower() == "true"

    pkg_share = get_package_share_directory("go2_rl_deploy")
    desc_share = get_package_share_directory("go2_description")
    policy_dir = cfg("policy_dir") or os.path.join(pkg_share, "policy")
    controllers_file = cfg("controllers_file") or os.path.join(pkg_share, "config", "go2_controllers.yaml")
    policy_params = cfg("policy_params") or os.path.join(pkg_share, "config", "go2_rl_policy.yaml")

    with open(os.path.join(policy_dir, "policy_meta.json"), encoding="utf-8") as f:
        meta = json.load(f)
    effort_limit = float(cfg("effort_limit")) if cfg("effort_limit") else max(meta["effort_limit"])
    inertia_file = ""
    if cfg("isaac_inertia").lower() == "true":
        inertia_file = os.path.join(pkg_share, "config", "isaac_inertial.yaml")
    elif cfg("isaac_inertia").lower() not in ("false", ""):
        inertia_file = cfg("isaac_inertia")

    robot_description = build_robot_description(
        os.path.join(pkg_share, "urdf", "go2_rl_gazebo.urdf.xacro"),
        mappings={"controllers_file": controllers_file, "foot_friction": cfg("foot_friction"),
                  "imu_rate": cfg("sensor_rate"), "odom_rate": cfg("sensor_rate")},
        effort_limit=effort_limit,
        mesh_share=desc_share,
        inertia_file=inertia_file,
    )

    gz_args = f"-r -v {cfg('gz_verbosity')} {cfg('world')}" + ("" if gui else " -s")
    gazebo = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(get_package_share_directory("ros_gz_sim"), "launch", "gz_sim.launch.py")),
        launch_arguments={"gz_args": gz_args, "on_exit_shutdown": "true"}.items(),
    )

    robot_state_publisher = Node(
        package="robot_state_publisher",
        executable="robot_state_publisher",
        parameters=[{"robot_description": robot_description, "use_sim_time": True}],
        output="screen",
    )

    spawn = Node(
        package="ros_gz_sim",
        executable="create",
        arguments=["-name", "go2", "-topic", "robot_description",
                   "-x", "0.0", "-y", "0.0", "-z", cfg("spawn_z")],
        output="screen",
    )

    bridge = Node(
        package="ros_gz_bridge",
        executable="parameter_bridge",
        arguments=[
            "/clock@rosgraph_msgs/msg/Clock[ignition.msgs.Clock",
            "/go2/imu@sensor_msgs/msg/Imu[ignition.msgs.IMU",
            "/go2/odom@nav_msgs/msg/Odometry[ignition.msgs.Odometry",
            "/go2/tf@tf2_msgs/msg/TFMessage[ignition.msgs.Pose_V",
        ],
        remappings=[("/go2/tf", "/tf")],
        output="screen",
    )

    spawner_args = ["--controller-manager", "/controller_manager", "--controller-manager-timeout", "120"]
    jsb_spawner = Node(package="controller_manager", executable="spawner",
                       arguments=["joint_state_broadcaster"] + spawner_args, output="screen")
    pd_spawner = Node(package="controller_manager", executable="spawner",
                      arguments=["joint_pd_controller"] + spawner_args, output="screen")

    policy = Node(
        package="go2_rl_deploy",
        executable="go2_rl_policy",
        name="go2_rl_policy",
        parameters=[policy_params, {"policy_dir": policy_dir, "use_sim_time": True,
                                    "record_csv": cfg("record_csv")}],
        output="screen",
    )

    actions = [
        LogInfo(msg=f"[go2_rl] policy: {meta.get('source_checkpoint')} (iteration {meta.get('iteration')})"),
        LogInfo(msg=f"[go2_rl] joint effort limit in Gazebo: {effort_limit} N.m"),
        LogInfo(msg=f"[go2_rl] mass properties: {inertia_file or 'URDF values'}"),
        gazebo,
        robot_state_publisher,
        bridge,
        spawn,
        # controllers once the robot exists in Gazebo (the gz_ros2_control plugin is loaded with the model)
        RegisterEventHandler(OnProcessExit(target_action=spawn, on_exit=[jsb_spawner, pd_spawner])),
        policy,
    ]
    if rviz:
        actions.append(Node(package="rviz2", executable="rviz2",
                            arguments=["-d", os.path.join(pkg_share, "rviz", "go2_rl.rviz")],
                            parameters=[{"use_sim_time": True}], output="screen"))
    return actions


def generate_launch_description():
    pkg_share = get_package_share_directory("go2_rl_deploy")
    return LaunchDescription([
        DeclareLaunchArgument("gui", default_value="true", description="Gazebo GUI (false = headless server)"),
        DeclareLaunchArgument("rviz", default_value="false", description="Start RViz2"),
        DeclareLaunchArgument("world", default_value=os.path.join(pkg_share, "worlds", "flat.sdf")),
        DeclareLaunchArgument("policy_dir", default_value="",
                              description="Folder with policy.npz + policy_meta.json (default: installed policy/)"),
        DeclareLaunchArgument("spawn_z", default_value="0.15", description="Spawn height of the base (robot lying)"),
        DeclareLaunchArgument("effort_limit", default_value="",
                              description="Joint torque limit [N.m] (default: Isaac Lab value from policy_meta.json)"),
        DeclareLaunchArgument("foot_friction", default_value="0.6",
                              description="Foot/ground friction. Isaac: static 0.8, dynamic 0.6; 0.6 matches best"),
        DeclareLaunchArgument("isaac_inertia", default_value="true",
                              description="true: masses/inertias simulated by Isaac (config/isaac_inertial.yaml), "
                                          "false: raw URDF values, or a path to another yaml"),
        DeclareLaunchArgument("controllers_file", default_value="",
                              description="ros2_control yaml (default: installed config/go2_controllers.yaml)"),
        DeclareLaunchArgument("sensor_rate", default_value="200", description="IMU and odometry rate [Hz]"),
        DeclareLaunchArgument("gz_verbosity", default_value="2"),
        DeclareLaunchArgument("policy_params", default_value="",
                              description="Parameter file of the policy node (default: installed config/go2_rl_policy.yaml)"),
        DeclareLaunchArgument("record_csv", default_value="",
                              description="CSV file to record observations/actions of every policy step"),
        OpaqueFunction(function=launch_setup),
    ])
