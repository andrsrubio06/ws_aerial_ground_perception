cmake_minimum_required(VERSION 3.0.2)
project(tello_sdk_tools)

find_package(catkin REQUIRED)

catkin_package()

catkin_install_python(PROGRAMS
  scripts/ros_h264_pub.py
  scripts/ros_h264_view.py
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)
