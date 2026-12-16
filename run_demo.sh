#!/usr/bin/env bash
set -e
cd -- "$(dirname -- "$0")"
source /opt/ros/jazzy/setup.bash
source install/setup.bash
exec ros2 run mobile_manipulator experiment --scenario shifted --output demo-results/shifted.csv
