from glob import glob

from setuptools import setup

package_name = "go2_rl_deploy"

setup(
    name=package_name,
    version="0.1.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/launch", glob("launch/*.launch.py")),
        ("share/" + package_name + "/config", glob("config/*.yaml")),
        ("share/" + package_name + "/urdf", glob("urdf/*.xacro")),
        ("share/" + package_name + "/worlds", glob("worlds/*.sdf")),
        ("share/" + package_name + "/rviz", glob("rviz/*.rviz")),
        ("share/" + package_name + "/policy", glob("policy/*.npz") + glob("policy/*.json")),
        ("share/" + package_name + "/scripts", glob("scripts/*.py")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="sidibe",
    maintainer_email="sidibe@todo.todo",
    description="Deployment of the Isaac Lab Go2 locomotion policy with ROS 2",
    license="BSD",
    entry_points={
        "console_scripts": [
            "go2_rl_policy = go2_rl_deploy.policy_node:main",
            "tracking_test = go2_rl_deploy.tracking_test:main",
        ],
    },
)
