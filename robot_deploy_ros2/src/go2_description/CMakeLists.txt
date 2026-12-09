cmake_minimum_required(VERSION 3.8)
project(go2_description)

find_package(ament_cmake REQUIRED)

# Only the ROS 2 resources are installed.
# The old ROS 1 files (launch/*.launch, config/*.yaml, xacro/) are kept in the
# source tree for reference but are NOT used by ROS 2.
install(DIRECTORY urdf meshes dae rviz
  DESTINATION share/${PROJECT_NAME})

install(DIRECTORY launch/
  DESTINATION share/${PROJECT_NAME}/launch
  FILES_MATCHING PATTERN "*.launch.py")

ament_package()
