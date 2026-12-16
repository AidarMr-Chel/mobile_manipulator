"""Generate the physics world from the same scenario data used by the controller."""

from dataclasses import dataclass
from pathlib import Path
from xml.etree import ElementTree as ET


@dataclass(frozen=True)
class Panel:
    name: str
    x: float
    y: float
    z: float


SCENARIOS = {
    "baseline": (Panel("a", 1.4, -0.65, 0.235), Panel("b", 2.40, 0.65, 0.28)),
    "shifted": (Panel("a", 1.8, 0.8, 0.305), Panel("high", 2.15, -.10, .72),
                Panel("b", 1.15, -0.85, 0.21), Panel("c", 2.8, -1.65, .26),
                Panel("d", 3.95, -.70, .29), Panel("e", 4.26, 1.05, .27)),
    "unreachable": (Panel("a", 1.4, 0.7, 0.65), Panel("b", 2.05, -0.65, 0.255)),
}

@dataclass(frozen=True)
class Barrier:
    name: str
    x: float
    y: float
    width: float
    depth: float
    height: float


BARRIERS = (
    Barrier("test_block", .68, .34, .31, .31, .34),
    Barrier("test_partition", 1.32, -.08, .50, .15, .41),
    Barrier("south_cube", 1.72, -1.34, .31, .31, .30),
    Barrier("south_divider", 2.84, -1.00, .16, .55, .35),
    Barrier("east_cube", 3.50, .22, .35, .35, .38),
    Barrier("north_divider", 2.75, .88, .18, .64, .48),
    Barrier("low_block", 2.50, -.12, .38, .20, .22),
)


def laboratory(world):
    floor = tag(world, "model", name="floor")
    tag(floor, "static", "true")
    slab = body(floor, "surface", 1)
    solid(slab, "ground", "box", "14 10 .1", ".81 .84 .86 1", (2, 0, -.052))
    # The seams are visual only so the wheel contact surface stays continuous.
    joint_color = ".46 .51 .54 1"
    for i in range(-9, 19):
        solid(slab, f"seam_x_{i}", "box", ".007 10 .0008", joint_color,
              (i / 2, 0, -.0017), collide=False)
    for i in range(-9, 10):
        solid(slab, f"seam_y_{i}", "box", "14 .007 .0008", joint_color,
              (2, i / 2, -.0016), collide=False)

    for barrier in BARRIERS:
        model = tag(world, "model", name=barrier.name)
        tag(model, "static", "true")
        pose(model, barrier.x, barrier.y, 0)
        link = body(model, "housing", 1)
        w, d, h = barrier.width, barrier.depth, barrier.height
        solid(link, "frame", "box", f"{w} {d} {h}", ".12 .16 .19 1", (0, 0, h/2))
        for side in (-1, 1):
            for i in (-1, 1):
                solid(link, f"ceramic_{side}_{i}", "box", f"{w*.44} .003 {h*.70}",
                      ".9 .92 .91 1", (i*w*.235, side*d/2, h*.52), collide=False)
            solid(link, f"signal_{side}", "box", f"{w*.72} .005 .009",
                  ".04 .74 .84 1", (0, side*d/2, h*.105), collide=False,
                  glow=".02 .30 .36 1")
            solid(link, f"end_{side}", "box", f".003 {d*.87} {h*.75}",
                  ".78 .82 .84 1", (side*w/2, 0, h*.51), collide=False)
        solid(link, "lid", "box", f"{w*.94} {d*.9} .004",
              ".83 .87 .88 1", (0, 0, h), collide=False)


BUTTON_FRONT = -0.117
TIP_RADIUS = 0.012
TIP_X = 0.144
PRESS_THRESHOLD = 0.014
ARM_JOINTS = ("joint1", "joint2", "joint3", "joint4")
GRIPPER_JOINTS = ("gripper_left_joint", "gripper_right_joint")
ROBOT_JOINTS = ARM_JOINTS + GRIPPER_JOINTS
MODEL_DIR = Path(__file__).with_name("model")


LIDAR_OFFSET = (-.024, 0., .16)


def robot_model(world, navigation=False):
    robot = ET.parse(MODEL_DIR / "robot.sdf").getroot().find("model")
    robot.set("name", "robot")
    pose(robot, z=.012)
    for mesh in robot.findall(".//uri"):
        mesh.text = (MODEL_DIR / "meshes" / mesh.text.split("/meshes/", 1)[1]).as_uri()
    teal = ".025 .57 .54 1"
    navy = ".035 .105 .18 1"
    amber = ".98 .42 .055 1"
    ivory = ".88 .92 .89 1"
    colors = {"base": teal, "left_tire": navy, "right_tire": navy, "ladar": amber,
              "link1": navy, "link2": amber, "link3": ivory, "link4": teal,
              "link5": amber, "gripper_left_palm": navy, "gripper_right_palm": navy}
    for visual in robot.findall(".//visual"):
        uri = visual.find("geometry/mesh/uri")
        if uri is not None:
            paint(visual, colors[Path(uri.text).stem])
    drive = plugin(robot, "diff-drive", "DiffDrive")
    for key, value in {
        "left_joint": "wheel_left_joint", "right_joint": "wheel_right_joint",
        "wheel_separation": .288, "wheel_radius": .033, "topic": "/cmd_vel",
        "odom_publish_frequency": 40, "max_linear_acceleration": .7,
        "max_angular_acceleration": 3,
    }.items():
        tag(drive, key, value)
    if navigation:
        for key, value in (("odom_topic", "/odom"), ("tf_topic", "/tf"),
                           ("frame_id", "odom"), ("child_frame_id", "base_footprint")):
            tag(drive, key, value)
        sensor = tag(robot.find("link[@name='base_footprint']"), "sensor",
                     name="laser", type="gpu_lidar")
        pose(sensor, *LIDAR_OFFSET)
        for key, value in (("topic", "/scan"), ("gz_frame_id", "laser"),
                           ("always_on", "true"), ("update_rate", 10)):
            tag(sensor, key, value)
        lidar = tag(sensor, "lidar")
        horizontal = tag(tag(lidar, "scan"), "horizontal")
        for key, value in (("samples", 360), ("resolution", 1),
                           ("min_angle", -3.14159265), ("max_angle", 3.14159265)):
            tag(horizontal, key, value)
        ranges = tag(lidar, "range")
        for key, value in (("min", .20), ("max", 10.), ("resolution", .01)):
            tag(ranges, key, value)
    localization = plugin(robot, "pose-publisher", "PosePublisher")
    tag(localization, "publish_model_pose", "true")
    tag(localization, "publish_link_pose", "false")
    tag(localization, "use_pose_vector_msg", "true")
    tag(localization, "update_frequency", 50)
    for name in ROBOT_JOINTS:
        controller = plugin(robot, "joint-position-controller", "JointPositionController")
        tag(controller, "joint_name", name)
        tag(controller, "topic", f"/command/{name}")
        tag(controller, "use_velocity_commands", "true")
        if name in ARM_JOINTS:
            tag(controller, "cmd_max", .75)
            tag(controller, "cmd_min", -.75)
    wrist = robot.find("link[@name='link5']")
    solid(wrist, "press_tip", "sphere", TIP_RADIUS, ".95 .62 .10 1", (TIP_X, 0, 0))
    for link in robot.findall("link"):
        for collision in link.findall("collision"):
            name = collision.attrib["name"]
            if "caster" in name:
                friction = tag(tag(tag(collision, "surface"), "friction"), "ode")
                tag(friction, "mu", .02)
                tag(friction, "mu2", .02)
            contact(link, name, name)
    state_publisher(robot)
    world.append(robot)
    return robot


def contact_topics():
    root = ET.Element("world")
    robot = robot_model(root)
    return [topic.text for topic in robot.findall(".//sensor/topic")]


def tag(parent, element, value=None, **attrs):
    node = ET.SubElement(parent, element, attrs)
    if value is not None:
        node.text = str(value)
    return node


def pose(parent, x=0, y=0, z=0):
    tag(parent, "pose", f"{x} {y} {z} 0 0 0")


def paint(visual, color, glow=None):
    material = tag(visual, "material")
    tag(material, "ambient", color)
    tag(material, "diffuse", color)
    tag(material, "specular", ".22 .24 .25 1")
    if glow:
        tag(material, "emissive", glow)


def solid(link, name, shape, dims, color, offset=(0, 0, 0), collide=True,
          pitch=0., glow=None):
    for kind in ("visual", "collision") if collide else ("visual",):
        item = tag(link, kind, name=name)
        tag(item, "pose", f"{offset[0]} {offset[1]} {offset[2]} 0 {pitch} 0")
        geometry = tag(tag(item, "geometry"), shape)
        if shape == "cylinder":
            radius, length = dims
            tag(geometry, "radius", radius)
            tag(geometry, "length", length)
        else:
            tag(geometry, "size" if shape == "box" else "radius", dims)
        if kind == "visual":
            paint(item, color, glow)


def body(model, name, mass, xyz=(0, 0, 0), gravity=False):
    link = tag(model, "link", name=name)
    pose(link, *xyz)
    tag(link, "gravity", str(gravity).lower())
    inertial = tag(link, "inertial")
    tag(inertial, "mass", mass)
    inertia = tag(inertial, "inertia")
    for axis in ("ixx", "iyy", "izz"):
        tag(inertia, axis, max(0.001, mass * 0.025))
    return link


def slider(model, name, parent, child, direction, bounds, damping, spring=None):
    joint = tag(model, "joint", name=name, type="prismatic")
    tag(joint, "parent", parent)
    tag(joint, "child", child)
    axis = tag(joint, "axis")
    tag(axis, "xyz", direction)
    limit = tag(axis, "limit")
    tag(limit, "lower", bounds[0])
    tag(limit, "upper", bounds[1])
    dynamics = tag(axis, "dynamics")
    tag(dynamics, "damping", damping)
    if spring is not None:
        tag(dynamics, "spring_reference", 0)
        tag(dynamics, "spring_stiffness", spring)


def plugin(parent, filename, name):
    return tag(parent, "plugin", filename=f"gz-sim-{filename}-system",
               name=f"gz::sim::systems::{name}")


def state_publisher(model):
    name = model.attrib["name"]
    tag(plugin(model, "joint-state-publisher", "JointStatePublisher"),
        "topic", f"/joint_states/{name}")


def contact(link, name, collision):
    sensor = tag(link, "sensor", name=name, type="contact")
    tag(sensor, "always_on", "true")
    tag(sensor, "update_rate", 100)
    tag(sensor, "topic", f"/contacts/{name}")
    tag(tag(sensor, "contact"), "collision", collision)


CART_START = (1.05, -1.5)
CART_SIZE = (.48, .36, .48)


def navigation_lab(world):
    # Walls provide stationary scan features and define the SLAM map boundary.
    for name, x, y, w, d in (("north", .5, 3.7, 10., .1), ("south", .5, -3.7, 10., .1),
                             ("west", -4.5, 0., .1, 7.4), ("east", 5.5, 0., .1, 7.4)):
        wall = tag(world, "model", name=f"wall_{name}")
        tag(wall, "static", "true")
        solid(body(wall, "wall", 1), "surface", "box", f"{w} {d} .48",
              ".49 .59 .64 1", (x, y, .24))

    cart = tag(world, "model", name="crossing_cart")
    pose(cart, *CART_START, .01)
    link = body(cart, "cart", 4)
    solid(link, "bumper", "box", " ".join(map(str, CART_SIZE)),
          ".95 .22 .04 1", (0, 0, CART_SIZE[2] / 2))
    slider(cart, "travel", "world", "cart", "-1 0 0", (0., 1.10), 1.)
    tag(cart.find("joint/axis/limit"), "velocity", .45)
    control = plugin(cart, "joint-position-controller", "JointPositionController")
    for key, value in (("joint_name", "travel"), ("topic", "/cart/target"),
                       ("use_velocity_commands", "true"), ("cmd_max", .45), ("cmd_min", -.45)):
        tag(control, key, value)
    state_publisher(cart)


def build_world(panels, navigation=False):
    sdf = ET.Element("sdf", version="1.9")
    world = tag(sdf, "world", name="button_lab")
    physics = tag(world, "physics", name="physics", type="ignored")
    tag(physics, "max_step_size", 0.002)
    tag(physics, "real_time_factor", 1)
    for filename, name in (
        ("physics", "Physics"), ("user-commands", "UserCommands"),
        ("scene-broadcaster", "SceneBroadcaster"), ("contact", "Contact"),
    ):
        plugin(world, filename, name)

    light = tag(world, "light", name="sun", type="directional")
    tag(light, "direction", "-0.4 0.3 -1")
    tag(light, "diffuse", "0.9 0.9 0.9 1")
    laboratory(world)
    robot_model(world, navigation)
    if navigation:
        tag(plugin(world, "sensors", "Sensors"), "render_engine", "ogre2")
        navigation_lab(world)

    for panel in panels:
        model = tag(world, "model", name=f"panel_{panel.name}")
        pose(model, panel.x, panel.y, panel.z)
        mount = body(model, "mount", 30)
        shell = ".88 .91 .88 1"
        graphite = ".043 .064 .091 1"
        cyan = ".04 .78 .96 1"
        h = panel.z
        solid(mount, "foot", "cylinder", (.104, .028), graphite, (0, 0, .014-h))
        solid(mount, "foot_trim", "cylinder", (.086, .014), shell, (0, 0, .033-h))
        solid(mount, "column", "cylinder", (.060, h-.058), shell, (0, 0, -(h-.018)/2))
        for side in (-1, 1):
            solid(mount, f"light_{side}", "box", f".014 .005 {h-.090}",
                  cyan, (0, side*.059, -h/2), collide=False, glow=".02 .40 .58 1")
        solid(mount, "neck", "cylinder", (.062, .079), shell, (-.030, 0, -.025),
              pitch=-1.05)
        solid(mount, "socket", "cylinder", (.075, .018), graphite, (-.064, 0, -.031),
              pitch=-1.05)
        anchor = tag(model, "joint", name="anchor", type="fixed")
        tag(anchor, "parent", "world")
        tag(anchor, "child", "mount")
        # The inclined switch face can be pushed from the robot's horizontal approach.
        cap = body(model, "cap", .12, (-.108, 0, -.005))
        solid(cap, "cap", "cylinder", (.054, .021), ".76 .035 .052 1", pitch=-1.05)
        solid(cap, "inset", "cylinder", (.038, .002), ".95 .075 .075 1",
              (-.0094, 0, .0054), collide=False, pitch=-1.05)
        slider(model, "button", "mount", "cap", "1 0 0", (0, .020), 3, spring=180)
        state_publisher(model)

    ET.indent(sdf)
    return ET.tostring(sdf, encoding="unicode")
