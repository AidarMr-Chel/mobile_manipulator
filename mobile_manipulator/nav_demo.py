"""Run a live SLAM and Nav2 obstacle-avoidance demonstration in the button lab."""

import argparse
import errno
import json
from math import cos, isfinite, sin
import os
from pathlib import Path
import subprocess
import signal
import socket
import time
from tempfile import TemporaryDirectory
import uuid

import rclpy
from action_msgs.msg import GoalStatus
from ament_index_python.packages import get_package_prefix
from nav2_msgs.action import NavigateToPose
from nav2_msgs.srv import ClearCostmapAroundPose, GetCostmap
from nav_msgs.msg import OccupancyGrid, Path as NavPath
from rclpy.action import ActionClient
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from sensor_msgs.msg import JointState, LaserScan
from std_msgs.msg import Float64

from .experiment import Mission, MotionError, bridge_arguments, stop
from . import moveit_arm
from .planning import STOW
from .world import CART_SIZE, CART_START, LIDAR_OFFSET, Panel, build_world

CONFIG = Path(__file__).with_name("navigation")
PANELS = (Panel("demo", .37, -2.95, .25), Panel("inner", 2.52, -.72, .26))
STAGING_DISTANCE = .55


class NavigationDemo(Mission):
    def __init__(self, processes):
        super().__init__(PANELS, processes)
        self.arm_plans = 0
        self.arm_planner = self.create_client(moveit_arm.GetMotionPlan, "/plan_kinematic_path")
        self.action = ActionClient(self, NavigateToPose, "navigate_to_pose")
        self.cart = self.create_publisher(Float64, "/cart/target", 10)
        self.slam_scan = self.create_publisher(LaserScan, "/scan_static", qos_profile_sensor_data)
        self.clear_clients = [self.create_client(ClearCostmapAroundPose,
                              f"/{name}_costmap/clear_around_pose_{name}_costmap")
                              for name in ("local", "global")]
        self.global_grid = self.create_client(GetCostmap, "/global_costmap/get_costmap")
        self.vacated_lethal_cells = None
        self.cart_travel = 0.
        self.monitor_crossing = True
        self.cart_scan_hits = 0
        self.max_detour = 0.
        self.map_size = None
        self.initial_crossing_x = None
        self.replan_shift = 0.
        self.create_subscription(NavPath, "/plan", self.plan_received, 10)
        self.create_subscription(JointState, "/joint_states/crossing_cart", self.cart_state, 10)
        self.create_subscription(LaserScan, "/scan", self.scan, qos_profile_sensor_data)
        self.create_subscription(OccupancyGrid, "/map", self.map_received,
                                 QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))

    def arm(self, angles):
        moveit_arm.follow_arm_path(self, angles)

    def cart_state(self, msg):
        if "travel" in msg.name:
            self.cart_travel = msg.position[msg.name.index("travel")]

    def plan_received(self, msg):
        # Compare actual published plans at the same cross-section of the aisle.
        line_y = CART_START[1]
        if not self.monitor_crossing or not msg.poses or self.base is None or self.base[1] < line_y + .3:
            return
        waypoint = min((p.pose.position for p in msg.poses), key=lambda p: abs(p.y - line_y))
        if abs(waypoint.y - line_y) > .1:
            return
        if self.initial_crossing_x is None and self.cart_travel < .05:
            self.initial_crossing_x = waypoint.x
        if self.initial_crossing_x is not None and self.cart_travel > .25:
            self.replan_shift = max(self.replan_shift, abs(waypoint.x - self.initial_crossing_x))

    def map_received(self, msg):
        if 100 in msg.data:
            self.map_size = (msg.info.width, msg.info.height)

    def scan(self, msg):
        if self.base is None:
            return
        x, y, _, yaw = self.base
        crossing = self.monitor_crossing and self.cart_travel >= .78
        if crossing and abs(y - CART_START[1]) < .25:
            self.max_detour = max(self.max_detour, abs(x))
        cx, cy = CART_START[0] - self.cart_travel, CART_START[1]
        half_x, half_y = CART_SIZE[0] / 2, CART_SIZE[1] / 2
        lx = x + LIDAR_OFFSET[0] * cos(yaw)
        ly = y + LIDAR_OFFSET[0] * sin(yaw)
        hits = 0
        for i, radius in enumerate(msg.ranges):
            if not isfinite(radius):
                continue
            angle = yaw + msg.angle_min + i * msg.angle_increment
            dx = abs(lx + radius * cos(angle) - cx)
            dy = abs(ly + radius * sin(angle) - cy)
            # Filter only endpoints on the simulated cart. Occluded cells stay unknown.
            if dx <= half_x + .09 and dy <= half_y + .09:
                msg.ranges[i] = float("nan")
                if (dx <= half_x + .03 and dy <= half_y + .03
                        and (abs(dx - half_x) < .03 or abs(dy - half_y) < .03)):
                    hits += 1
        self.slam_scan.publish(msg)
        if crossing:
            self.cart_scan_hits = max(self.cart_scan_hits, hits)

    def navigate(self, goal, crossing):
        self.ready()
        self.arm(STOW)
        self.wait_for(lambda: self.map_size and self.action.server_is_ready(), 100,
                      "SLAM map or Nav2 action unavailable")
        target = NavigateToPose.Goal()
        target.pose.header.frame_id = "map"
        target.pose.pose.position.x, target.pose.pose.position.y = goal
        target.pose.pose.orientation.w = 1.
        deadline = time.monotonic() + 15
        while True:
            future = self.action.send_goal_async(target)
            self.wait_for(future.done, 10, "Nav2 goal timed out")
            handle = future.result()
            if handle.accepted:
                break
            if time.monotonic() >= deadline:
                raise MotionError("Nav2 rejected the goal")
            rclpy.spin_once(self, timeout_sec=.25)
            time.sleep(.25)
        result = handle.get_result_async()
        if crossing:
            self.wait_for(lambda: self.base[3] < -.30 or result.done(), 75, "Robot did not depart")
            print("Тележка выезжает поперёк маршрута.", flush=True)
            self.wait_for(result.done, 180, "Navigation timed out",
                          lambda: self.cart.publish(Float64(data=CART_START[0])))
        else:
            self.wait_for(result.done, 180, "Navigation to the inner panel timed out")
        if result.result().status != GoalStatus.STATUS_SUCCEEDED:
            raise MotionError(f"Navigation failed: {result.result().result}")
        if not crossing:
            return
        self.monitor_crossing = False
        print(f"Nav2 достиг цели. Карта {self.map_size}, лучей на тележке {self.cart_scan_hits}, "
              f"отклонение у тележки {self.max_detour:.2f} м.", flush=True)
        if (self.cart_scan_hits < 3 or self.replan_shift < .30 or self.max_detour < .36
                or self.collision_events):
            raise MotionError(f"Detour not confirmed: hits={self.cart_scan_hits}, "
                              f"replan={self.replan_shift}, offset={self.max_detour}, contacts={self.collision_events}")
        self.cart.publish(Float64(data=0.))

    def clear_crossing(self):
        self.wait_for(lambda: self.cart_travel < .025, 20, "Cart did not return",
                      lambda: self.cart.publish(Float64(data=0.)))
        # Clear the dynamic layer at the vacated crossing while the base is stationary.
        for client in self.clear_clients:
            self.wait_for(client.service_is_ready, 8, "Nav2 clearing service unavailable")
            request = ClearCostmapAroundPose.Request()
            request.pose.header.frame_id = "map" if "global" in client.srv_name else "odom"
            request.pose.pose.position.y = CART_START[1]
            request.pose.pose.orientation.w = 1.
            request.reset_distance = 1.35
            future = client.call_async(request)
            self.wait_for(future.done, 8, "Nav2 clearing timed out")
            future.result()

        # Check the recomposed master grid after multiple global updates (4 Hz).
        ready_at = time.monotonic() + 1.5
        self.wait_for(lambda: time.monotonic() >= ready_at and self.global_grid.service_is_ready(),
                      10, "Global costmap unavailable")
        future = self.global_grid.call_async(GetCostmap.Request())
        self.wait_for(future.done, 8, "Global costmap query timed out")
        grid = future.result().map
        meta = grid.metadata
        occupied = []
        for i, value in enumerate(grid.data):
            x = meta.origin.position.x + (i % meta.size_x + .5) * meta.resolution
            y = meta.origin.position.y + (i // meta.size_x + .5) * meta.resolution
            if abs(x) < CART_SIZE[0]/2 + .10 and abs(y - CART_START[1]) < CART_SIZE[1]/2 + .10:
                occupied.append(value)
        self.vacated_lethal_cells = occupied.count(254)
        if not occupied or self.vacated_lethal_cells or 255 in occupied:
            raise MotionError("The vacated crossing is still occupied or unknown in the global costmap")
        print("Тележка уехала: прежнее место свободно в глобальной карте Nav2.", flush=True)

    def back_away(self, staging_x):
        # Docking finishes facing +X. Reverse along the just-traversed approach.
        try:
            self.wait_for(lambda: self.base[0] <= staging_x, 10, "Could not leave the first panel",
                          lambda: self.velocity(-.10))
        finally:
            self.velocity()


def select_domain():
    """Avoid stale clocks, lifecycle services and action servers."""
    requested = os.environ.get("ROS_DOMAIN_ID")
    candidates = [int(requested)] if requested else range(54, 64)
    for domain in candidates:
        rclpy.init(args=[], domain_id=domain)
        probe = rclpy.create_node("button_demo_probe")
        try:
            conflicts = {"bt_navigator", "planner_server", "move_group", "button_mission"}
            deadline = time.monotonic() + 1.5
            while time.monotonic() < deadline:
                rclpy.spin_once(probe, timeout_sec=.1)
                if probe.count_publishers("/clock") or conflicts.intersection(probe.get_node_names()):
                    break
            else:
                os.environ["ROS_DOMAIN_ID"] = str(domain)
                print(f"ROS_DOMAIN_ID={domain}", flush=True)
                return
        finally:
            probe.destroy_node()
        rclpy.shutdown()
        print(f"Домен ROS {domain} уже занят другим запуском.", flush=True)
    raise MotionError("Закройте прежний показ или выберите свободный ROS_DOMAIN_ID.")


def interrupt_demo(signum, frame):
    raise KeyboardInterrupt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--rviz", action="store_true", help="Show the live SLAM map, lidar and Nav2 path")
    parser.add_argument("--output-dir", type=Path, default=Path("demo-results/nav2"))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    # The kernel releases this abstract socket when the process exits.
    lock = socket.socket(socket.AF_UNIX)
    try:
        lock.bind(f"\0mobile_manipulator.nav_demo.{os.getuid()}")
    except OSError as error:
        lock.close()
        if error.errno != errno.EADDRINUSE:
            raise
        print("Показ уже запущен. Закройте его окно Gazebo или нажмите Ctrl+C в первом терминале.")
        return 1
    signal.signal(signal.SIGTERM, interrupt_demo)
    signal.signal(signal.SIGHUP, interrupt_demo)
    try:
        select_domain()
    except (MotionError, ValueError, KeyboardInterrupt) as error:
        print(error, flush=True)
        rclpy.try_shutdown()
        lock.close()
        return 1
    env = dict(os.environ, GZ_PARTITION=f"nav_demo_{uuid.uuid4().hex}")
    processes = []

    def start(*command):
        processes.append(subprocess.Popen(command, env=env, start_new_session=True))

    def ros_node(package, executable, *arguments):
        start(str(Path(get_package_prefix(package)) / "lib" / package / executable), *arguments)

    node = None
    rviz = None
    try:
        with TemporaryDirectory(prefix="nav2_button_lab_") as folder:
            world = Path(folder) / "lab.sdf"
            world.write_text(build_world(PANELS, navigation=True))
            start("gz", "sim", "-r", *(["-s", "--headless-rendering"] if args.headless else []), str(world))
            ros_node("ros_gz_bridge", "parameter_bridge", *bridge_arguments(PANELS),
                     "/scan@sensor_msgs/msg/LaserScan[gz.msgs.LaserScan",
                     "/odom@nav_msgs/msg/Odometry[gz.msgs.Odometry",
                     "/tf@tf2_msgs/msg/TFMessage[gz.msgs.Pose_V",
                     "/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock",
                     "/cart/target@std_msgs/msg/Float64]gz.msgs.Double",
                     "/joint_states/crossing_cart@sensor_msgs/msg/JointState[gz.msgs.Model")
            ros_node("tf2_ros", "static_transform_publisher", "--frame-id", "base_footprint",
                     "--child-frame-id", "laser", "--x", str(LIDAR_OFFSET[0]), "--z", str(LIDAR_OFFSET[2]))
            start("ros2", "launch", "slam_toolbox", "online_async_launch.py", "use_sim_time:=true",
                  f"slam_params_file:={CONFIG / 'slam.yaml'}")
            # Let SLAM produce the first transform and map before Nav2 activation.
            node = NavigationDemo(processes)
            node.ready()
            node.wait_for(lambda: node.map_size, 100, "SLAM did not publish a map")
            servers = {"planner_server": "nav2_planner", "controller_server": "nav2_controller",
                       "bt_navigator": "nav2_bt_navigator"}
            for server, package in servers.items():
                extra = ["-p", f"default_nav_to_pose_bt_xml:={CONFIG / 'replan.xml'}"] if server == "bt_navigator" else []
                ros_node(package, server, "--ros-args", "--params-file", str(CONFIG / "nav2.yaml"), *extra)
            ros_node("nav2_lifecycle_manager", "lifecycle_manager", "--ros-args", "-p", "autostart:=true",
                     "-p", f"node_names:={list(servers)}", "-p", "use_sim_time:=true")
            moveit_config = Path(folder) / "moveit.yaml"
            moveit_arm.parameters(moveit_config)
            ros_node("moveit_ros_move_group", "move_group", "--ros-args", "--params-file",
                     str(moveit_config), "-r", "joint_states:=/joint_states/robot")
            if args.rviz:
                rviz = subprocess.Popen(["rviz2", "-d", str(CONFIG / "demo.rviz"), "--ros-args",
                                         "-p", "use_sim_time:=true"], env=env, start_new_session=True)
            buttons = []
            goals = []
            success = False
            for index, panel in enumerate(PANELS):
                goal = (panel.x - STAGING_DISTANCE, panel.y)
                goals.append(goal)
                print(f"Цель {index + 1}/{len(PANELS)}: {panel.name}", flush=True)
                node.navigate(goal, crossing=(index == 0))
                row = node.execute(panel)
                buttons.append(row)
                print(json.dumps(row), flush=True)
                success = row["status"] == "pressed" and node.collision_events == 0
                if not success:
                    break
                if index + 1 < len(PANELS):
                    node.clear_crossing()
                    node.back_away(goal[0])
            subprocess.run(["ros2", "run", "nav2_map_server", "map_saver_cli",
                            "-f", str(args.output_dir / "map"), "--ros-args",
                            "-p", "save_map_timeout:=12.0"], env=env, check=True, timeout=30)
            report = dict(button=buttons[0], nav2_goal=goals[0], buttons=buttons, nav2_goals=goals,
                          moveit_arm_plans=node.arm_plans, vacated_lethal_cells=node.vacated_lethal_cells,
                          max_plan_shift_m=round(node.replan_shift, 3),
                          max_detour_m=round(node.max_detour, 3),
                          max_cart_scan_hits=node.cart_scan_hits, map_cells=node.map_size,
                          total_collision_events=node.collision_events)
            (args.output_dir / "run.json").write_text(json.dumps(report, indent=2) + "\n")
            if not success:
                raise MotionError("Button press or contact check failed; see run.json")
            print(f"Демонстрация завершена. Карта и отчёт: {args.output_dir}", flush=True)
            if not args.headless:
                while rclpy.ok() and processes[0].poll() is None:
                    rclpy.spin_once(node, timeout_sec=.25)
    except (MotionError, OSError, subprocess.SubprocessError) as error:
        print(error, flush=True)
        return 1
    except KeyboardInterrupt:
        return 130
    finally:
        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            signal.signal(sig, signal.SIG_IGN)
        if rviz is not None:
            stop(rviz)
        for process in reversed(processes):
            stop(process)
        if node is not None:
            node.destroy_node()
        rclpy.try_shutdown()
        lock.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
