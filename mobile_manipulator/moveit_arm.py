"""Plan arm transfers in MoveIt and follow the returned joint path in Gazebo."""
from xml.etree import ElementTree as ET

import yaml
from moveit_msgs.msg import Constraints, JointConstraint, MoveItErrorCodes
from moveit_msgs.srv import GetMotionPlan

from .experiment import MotionError
from .world import ARM_JOINTS, GRIPPER_JOINTS, robot_model


def parameters(path):
    model = robot_model(ET.Element("world"))
    robot = ET.Element("robot", name="button_robot")
    semantic = ET.Element("robot", name="button_robot")
    group = ET.SubElement(semantic, "group", name="arm")
    names = ["base_footprint"]
    for name in ARM_JOINTS + GRIPPER_JOINTS:
        source = model.find(f"joint[@name='{name}']")
        moving = name in ARM_JOINTS
        joint = ET.SubElement(robot, "joint", name=name, type="revolute" if moving else "fixed")
        parent, child = source.findtext("parent"), source.findtext("child")
        names.append(child)
        ET.SubElement(joint, "parent", link=parent)
        ET.SubElement(joint, "child", link=child)
        pose = source.findtext("pose").split()
        ET.SubElement(joint, "origin", xyz=" ".join(pose[:3]), rpy=" ".join(pose[3:]))
        ET.SubElement(semantic, "disable_collisions", link1=parent, link2=child, reason="Adjacent")
        if moving:
            ET.SubElement(group, "joint", name=name)
            ET.SubElement(joint, "axis", xyz=source.findtext("axis/xyz"))
            ET.SubElement(joint, "limit", **{e.tag: e.text for e in source.findall("axis/limit/*")})
    for name in names:
        link = ET.SubElement(robot, "link", name=name)
        for src in model.findall(f"link[@name='{name}']/collision"):
            col = ET.SubElement(link, "collision")
            pose = src.findtext("pose", "0 0 0 0 0 0").split()
            ET.SubElement(col, "origin", xyz=" ".join(pose[:3]), rpy=" ".join(pose[3:]))
            shape = src.find("geometry")[0]
            attrs = {e.tag: e.text for e in shape}
            if shape.tag == "mesh":
                attrs["filename"] = attrs.pop("uri")
            ET.SubElement(ET.SubElement(col, "geometry"), shape.tag, **attrs)
    config = {"robot_description": ET.tostring(robot, encoding="unicode"),
              "robot_description_semantic": ET.tostring(semantic, encoding="unicode"),
              # The measured start state is supplied in each planning request.
              # Gazebo timestamps are used by the executor in Mission.stream_arm.
              "allow_trajectory_execution": False,
              "planning_pipelines": ["ompl"], "default_planning_pipeline": "ompl",
              "ompl": {"planning_plugins": ["ompl_interface/OMPLPlanner"]}}
    path.write_text(yaml.safe_dump({"move_group": {"ros__parameters": config}}))


def follow_arm_path(node, angles):
    node.wait_for(node.arm_planner.service_is_ready, 25, "MoveIt planner unavailable")
    request = GetMotionPlan.Request()
    plan = request.motion_plan_request
    plan.group_name = "arm"
    plan.pipeline_id = "ompl"
    plan.allowed_planning_time = 3.
    plan.num_planning_attempts = 3
    state = plan.start_state.joint_state
    state.name = list(ARM_JOINTS)
    state.position = [node.states["robot"][j] for j in ARM_JOINTS]
    goal = Constraints()
    goal.joint_constraints = [JointConstraint(joint_name=j, position=a, tolerance_above=.001,
                                              tolerance_below=.001, weight=1.)
                              for j, a in zip(ARM_JOINTS, angles)]
    plan.goal_constraints = [goal]
    future = node.arm_planner.call_async(request)
    node.wait_for(future.done, 12, "MoveIt planning timed out")
    result = future.result().motion_plan_response
    trajectory = result.trajectory.joint_trajectory
    if result.error_code.val != MoveItErrorCodes.SUCCESS or not trajectory.points:
        raise MotionError(f"MoveIt arm planning failed: {result.error_code.val}")
    node.stream_arm(trajectory.joint_names, (point.positions for point in trajectory.points))
    node.arm_plans += 1
