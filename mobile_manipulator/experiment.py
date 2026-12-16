"""Launch Gazebo, bridge its joints and contacts, and execute a measured mission."""

import argparse
import csv
import json
from math import atan2, cos, dist, hypot, pi, sin
import os
from pathlib import Path
import signal
import subprocess
from tempfile import TemporaryDirectory
import time
import uuid

from geometry_msgs.msg import Twist
import rclpy
from rclpy.node import Node
from ros_gz_interfaces.msg import Contacts
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64
from tf2_msgs.msg import TFMessage

from .planning import STOW, approaches, arm_pose, button_xyz
from .world import ARM_JOINTS, GRIPPER_JOINTS, PRESS_THRESHOLD, ROBOT_JOINTS, SCENARIOS, build_world, contact_topics


def wrap(angle):
    return (angle + pi) % (2 * pi) - pi


def limit(value, magnitude):
    return max(-magnitude, min(value, magnitude))


class MotionError(RuntimeError):
    pass


class Mission(Node):
    def __init__(self, panels, processes):
        super().__init__("button_mission")
        self.panels = panels
        self.processes = processes
        self.states = {}
        self.velocities = {}
        self.active_contacts = {name: set() for name in contact_topics()}
        self.base = None
        self.drive = self.create_publisher(Twist, "/cmd_vel", 10)
        self.create_subscription(TFMessage, "/model/robot/pose", self.localize, 10)
        self.collision_events = 0
        self.pressing_panel = None
        self.press_peak = 0.0
        self.commands = {}
        for joint in ROBOT_JOINTS:
            self.commands[joint] = self.create_publisher(Float64, f"/command/{joint}", 10)
        for name in ("robot", *(f"panel_{panel.name}" for panel in panels)):
            self.create_subscription(JointState, f"/joint_states/{name}",
                                     lambda msg, name=name: self.observe(name, msg), 10)
        for topic in self.active_contacts:
            self.create_subscription(Contacts, topic,
                                     lambda msg, topic=topic: self.contact(topic, msg), 10)

    def localize(self, message):
        for transform in message.transforms:
            if transform.child_frame_id == "robot":
                position = transform.transform.translation
                q = transform.transform.rotation
                heading = atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y**2 + q.z**2))
                self.base = (position.x, position.y, position.z, heading)

    def observe(self, model, message):
        self.states[model] = dict(zip(message.name, message.position))
        self.velocities[model] = dict(zip(message.name, message.velocity))
        if model == "robot":
            stamp = message.header.stamp
            self.arm_time = stamp.sec + stamp.nanosec * 1e-9
        if model == "robot" and self.pressing_panel:
            self.press_speed = max(self.press_speed, *(abs(self.velocities[model].get(j, 0.)) for j in ARM_JOINTS))
        if model == self.pressing_panel:
            self.press_peak = max(self.press_peak, self.states[model].get("button", 0.0))

    def contact(self, sensor, message):
        observed = set()
        for contact in message.contacts:
            names = (contact.collision1.name, contact.collision2.name)
            if all(not name for name in names):
                names = (str(contact.collision1.id), str(contact.collision2.id))
            if any("floor::" in name for name in names) and (
                    "wheel" in sensor or "caster" in sensor):
                continue
            intended = (sensor.endswith("/press_tip") and self.pressing_panel is not None
                        and any(self.pressing_panel in name and "::cap::" in name
                                for name in names))
            if not intended:
                observed.add(tuple(sorted(names)))
        self.collision_events += len(observed - self.active_contacts[sensor])
        self.active_contacts[sensor] = observed

    def wait_for(self, condition, timeout, description, publish=None):
        deadline = time.monotonic() + timeout
        last_publish = 0.0
        while rclpy.ok() and time.monotonic() < deadline:
            for process in self.processes:
                if process.poll() is not None:
                    raise MotionError(f"{process.args[0]} exited with code {process.returncode}")
            if publish and time.monotonic() - last_publish >= .08:
                publish()
                last_publish = time.monotonic()
            rclpy.spin_once(self, timeout_sec=.025)
            if condition():
                return
        raise MotionError(description)

    def ready(self):
        self.wait_for(
            lambda: self.base is not None and self.drive.get_subscription_count()
            and set(ROBOT_JOINTS) <= self.states.get("robot", {}).keys()
            and all("button" in self.states.get(f"panel_{panel.name}", {}) for panel in self.panels)
            and all(pub.get_subscription_count() for pub in self.commands.values()),
            35, "Timed out waiting for joint feedback and command bridge",
        )

    def send(self, targets):
        for joint, value in targets.items():
            self.commands[joint].publish(Float64(data=float(value)))

    def move(self, **targets):
        settled_since = None

        def settled():
            nonlocal settled_since
            positions = self.states["robot"]
            speeds = self.velocities["robot"]
            if any(abs(positions[joint] - target) > .006
                   or abs(speeds.get(joint, float("inf"))) > .035
                   for joint, target in targets.items()):
                settled_since = None
                return False
            if settled_since is None:
                settled_since = time.monotonic()
            return time.monotonic() - settled_since >= .18

        self.wait_for(settled, 10, f"Motion did not settle at {targets}", lambda: self.send(targets))

    def stream_arm(self, names, waypoints, speed=.65, pressing=False):
        # Parameterize the joint-space polyline by distance, with a quintic
        # start/finish ramp. Use simulation timestamps even on a slow renderer.
        points = [tuple(self.states["robot"][j] for j in names)]
        distances = [0.]
        for point in waypoints:
            length = max(abs(a-b) for a, b in zip(point, points[-1]))
            if length > 1e-7:
                points.append(tuple(point))
                distances.append(distances[-1] + length)
        total = distances[-1]
        duration = max(.4, 1.875 * total / speed)
        started = self.arm_time
        last = -1.
        segment = 1

        def update():
            nonlocal last, segment
            if pressing and self.press_peak >= PRESS_THRESHOLD:
                self.send({j: self.states["robot"][j] for j in names})
                return True
            elapsed = self.arm_time - started
            if elapsed - last < .012:
                return False
            last = elapsed
            u = min(1., max(0., elapsed / duration))
            progress = total * u**3 * (10 + u * (-15 + 6*u))
            if u >= 1. or total == 0.:
                positions = points[-1]
            else:
                while segment < len(points)-1 and distances[segment] < progress:
                    segment += 1
                ratio = (progress-distances[segment-1]) / (distances[segment]-distances[segment-1])
                positions = [a+(b-a)*ratio for a,b in zip(points[segment-1], points[segment])]
            self.send(dict(zip(names, positions)))
            return u >= 1. and not pressing

        self.wait_for(update, duration * 5 + 5, "Button travel or arm trajectory timed out")
        if not pressing:
            self.move(**dict(zip(names, points[-1])), **dict.fromkeys(GRIPPER_JOINTS, 0.))

    def arm(self, angles):
        self.stream_arm(ARM_JOINTS, [angles])

    def velocity(self, linear=0., angular=0.):
        command = Twist()
        command.linear.x = linear
        command.angular.z = angular
        self.drive.publish(command)

    def drive_to(self, goal, heading=None):
        settled_since = None
        arrived = False

        def update():
            nonlocal arrived, settled_since
            x, y, _, yaw = self.base
            dx, dy = goal[0] - x, goal[1] - y
            distance = hypot(dx, dy)
            arrived = arrived or distance <= .010
            if not arrived:
                error = wrap(atan2(dy, dx) - yaw)
                linear = min(.26, 1.8 * distance) * max(0., cos(error)) if abs(error) < .35 else 0.
                self.velocity(linear, limit(3.0 * error, 1.55))
                settled_since = None
            elif heading is not None and abs(error := wrap(heading - yaw)) > .018:
                self.velocity(0., limit(3.0 * error, 1.55))
                settled_since = None
            else:
                self.velocity()
                if settled_since is None:
                    settled_since = time.monotonic()

        try:
            dwell = .55 if heading is not None else 0.
            self.wait_for(lambda: settled_since is not None and time.monotonic() - settled_since >= dwell,
                          45, f"Base did not settle at {goal}", update)
        except MotionError as error:
            raise MotionError(f"{error}. Last measured base pose: {self.base}") from error
        finally:
            self.velocity()

    def execute(self, panel):
        started = time.monotonic()
        initial_collisions = self.collision_events
        options = approaches(self.base[:2], panel, self.panels)
        attempts = 0
        best_press = 0.0
        self.press_speed = 0.0
        status = "unreachable" if not options else "press_failed"
        reason = "No reachable collision-free approach" if not options else ""
        tried_goals = set()
        planned_length = 0.
        detour_points = 0
        while options and attempts < 3:
            route = options[0]
            tried_goals.add(route[-1])
            planned_length += sum(dist(a, b) for a, b in zip((self.base[:2], *route), route))
            detour_points += len(route) - 1
            attempts += 1
            self.arm(STOW)
            for waypoint in route[:-1]:
                self.drive_to(waypoint)
            self.drive_to(route[-1], heading=0.)
            base = self.base
            before, after = (arm_pose(*button_xyz(panel, travel), base)
                             for travel in (-.03, .025))
            if before is None or after is None:
                reason = "Measured base pose is outside the arm workspace"
                options = [r for r in approaches(self.base[:2], panel, self.panels)
                           if r[-1] not in tried_goals]
                continue
            self.arm(before)
            self.pressing_panel = f"panel_{panel.name}"
            self.press_peak = 0.0
            try:
                try:
                    self.stream_arm(ARM_JOINTS, [after], speed=.25, pressing=True)
                    status, reason = "pressed", ""
                except MotionError as error:
                    reason = str(error)
                best_press = max(best_press, self.press_peak)
                self.arm(before)
            finally:
                self.pressing_panel = None
            self.arm(STOW)
            if status == "pressed":
                break
            options = [r for r in approaches(self.base[:2], panel, self.panels)
                       if r[-1] not in tried_goals]
        return {
            "planned_path_m": round(planned_length, 3), "detour_waypoints": detour_points,
            "panel": panel.name, "x_m": panel.x, "y_m": panel.y, "height_m": panel.z,
            "status": status, "reason": reason, "approaches": attempts,
            "repositions": max(0, attempts - 1),
            "wall_seconds": round(time.monotonic() - started, 3),
            "peak_contact_cycle_speed_rad_s": round(self.press_speed, 3),
            "max_button_travel_mm": round(best_press * 1000, 2),
            "collision_events": self.collision_events - initial_collisions,
        }


def write_results(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def bridge_arguments(panels):
    return [
        "/cmd_vel@geometry_msgs/msg/Twist]gz.msgs.Twist",
        "/model/robot/pose@tf2_msgs/msg/TFMessage[gz.msgs.Pose_V",
        *(f"/command/{joint}@std_msgs/msg/Float64]gz.msgs.Double" for joint in ROBOT_JOINTS),
        *(f"/joint_states/{model}@sensor_msgs/msg/JointState[gz.msgs.Model"
          for model in ("robot", *(f"panel_{panel.name}" for panel in panels))),
        *(f"{topic}@ros_gz_interfaces/msg/Contacts[gz.msgs.Contacts"
          for topic in contact_topics()),
    ]


def stop(process):
    if process.poll() is None:
        os.killpg(process.pid, signal.SIGINT)
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", choices=SCENARIOS, default="baseline")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    panels = SCENARIOS[args.scenario]
    output = args.output or Path("results") / f"{args.scenario}.csv"
    env = dict(os.environ, GZ_PARTITION=f"button_lab_{uuid.uuid4().hex}")
    processes = []
    node = None
    rows = []
    rclpy.init(args=[])
    try:
        with TemporaryDirectory(prefix="button_lab_") as directory:
            world = Path(directory) / "button_lab.sdf"
            world.write_text(build_world(panels), encoding="utf-8")
            gz_arguments = ["gz", "sim", "-r", "-v", "2"]
            if args.headless:
                gz_arguments.append("-s")
            processes.append(subprocess.Popen(
                [*gz_arguments, str(world)], env=env, start_new_session=True))
            processes.append(subprocess.Popen(
                ["ros2", "run", "ros_gz_bridge", "parameter_bridge", *bridge_arguments(panels)],
                env=env, start_new_session=True))
            node = Mission(panels, processes)
            node.ready()
            for panel in panels:
                try:
                    row = node.execute(panel)
                except MotionError as error:
                    print(f"Mission stopped at panel {panel.name}. {error}", flush=True)
                    return 1
                rows.append({"scenario": args.scenario, **row})
                write_results(output, rows)
                print(json.dumps(rows[-1], ensure_ascii=False), flush=True)
            expected = sum(bool(approaches((0.0, 0.0), panel, panels)) for panel in panels)
            pressed = sum(row["status"] == "pressed" for row in rows)
            print(f"Pressed {pressed}/{len(rows)} targets. Results: {output}", flush=True)
            if not args.headless:
                print("Simulation remains open. Close Gazebo or press Ctrl+C to exit.", flush=True)
                while rclpy.ok() and processes[0].poll() is None:
                    rclpy.spin_once(node, timeout_sec=.2)
            return 0 if pressed == expected else 1
    except (MotionError, OSError) as error:
        print(error, flush=True)
        return 1
    except KeyboardInterrupt:
        return 130
    finally:
        for process in reversed(processes):
            stop(process)
        if node is not None:
            node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
