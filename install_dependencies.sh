#!/usr/bin/env bash
set -euo pipefail
. /etc/os-release
if [[ ${VERSION_CODENAME:-} != noble ]]; then
    echo 'This script targets Ubuntu 24.04 (Noble).' >&2
    exit 1
fi

sudo -v
sudo apt-get update
sudo apt-get install -y ca-certificates curl software-properties-common
sudo add-apt-repository -y universe

if ! dpkg-query -W -f='${db:Status-Status}' ros2-apt-source 2>/dev/null | grep -qx installed; then
    temp_dir=$(mktemp -d)
    trap 'rm -rf "$temp_dir"' EXIT
    version=$(curl -fsSL https://api.github.com/repos/ros-infrastructure/ros-apt-source/releases/latest |
        python3 -c 'import json, sys; print(json.load(sys.stdin)["tag_name"])')
    curl -fsSL -o "$temp_dir/ros2-apt-source.deb" \
        "https://github.com/ros-infrastructure/ros-apt-source/releases/download/$version/ros2-apt-source_$version.noble_all.deb"
    sudo apt-get install -y "$temp_dir/ros2-apt-source.deb"
fi

sudo apt-get update
sudo apt-get install -y ros-jazzy-ros-base ros-jazzy-ros-gz ros-jazzy-navigation2 ros-jazzy-moveit ros-jazzy-slam-toolbox ros-jazzy-rviz2 python3-colcon-common-extensions
