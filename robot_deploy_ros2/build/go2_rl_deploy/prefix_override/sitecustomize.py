import sys
if sys.prefix == '/usr':
    sys.real_prefix = sys.prefix
    sys.prefix = sys.exec_prefix = '/home/sidibe/RL_LEARNING/robot_deploy_ros2/install/go2_rl_deploy'
