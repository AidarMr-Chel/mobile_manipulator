"""Plan base approaches and solve the ROBOTIS arm's planar inverse kinematics."""

from heapq import heappop, heappush
from math import acos, atan2, cos, dist, hypot, pi, sin

from .world import BARRIERS, BUTTON_FRONT, TIP_RADIUS, TIP_X

SHOULDER_X = -.080
SHOULDER_Z = .1775
FIRST_LINK = hypot(.024, .128)
SECOND_LINK = .124
LINK_OFFSET = atan2(.128, .024)
LIMITS = ((-pi * .57, pi * .5), (-pi * .30, pi * .44), (-pi * .57, pi * .65))
STOW = (0., -.65, .25, .40)


def arm_pose(x, y, z, base):
    base_x, base_y, base_z, heading = base
    dx, dy = x - base_x, y - base_y
    forward = cos(heading) * dx + sin(heading) * dy - SHOULDER_X
    lateral = -sin(heading) * dx + cos(heading) * dy
    yaw = atan2(lateral, forward)
    wrist = hypot(forward, lateral) - TIP_X
    height = z - base_z - SHOULDER_Z
    radius = hypot(wrist, height)
    if wrist <= 0 or not abs(FIRST_LINK - SECOND_LINK) < radius < FIRST_LINK + SECOND_LINK:
        return None
    elbow = acos((radius**2 - FIRST_LINK**2 - SECOND_LINK**2) / (2 * FIRST_LINK * SECOND_LINK))
    shoulder = atan2(height, wrist) + atan2(SECOND_LINK * sin(elbow),
                                             FIRST_LINK + SECOND_LINK * cos(elbow))
    q2, q3 = LINK_OFFSET - shoulder, elbow - LINK_OFFSET
    angles = (q2, q3, -q2 - q3)
    if abs(yaw) > .25 or any(not low <= q <= high for q, (low, high) in zip(angles, LIMITS)):
        return None
    return (yaw, *angles)


def button_xyz(panel, travel):
    return panel.x + BUTTON_FRONT - TIP_RADIUS + travel, panel.y, panel.z


def blocked(start, end, bounds):
    """Clip the segment against each forbidden axis-aligned rectangle."""
    for rectangle in bounds:
        enter, leave = 0., 1.
        for initial, final, (low, high) in zip(start, end, rectangle):
            delta = final - initial
            if abs(delta) < 1e-10:
                if not low <= initial <= high:
                    break
            else:
                first, last = sorted(((low-initial)/delta, (high-initial)/delta))
                enter, leave = max(enter, first), min(leave, last)
                if enter > leave:
                    break
        else:
            return True
    return False


def shortest_route(start, goal, bounds):
    """A* on a visibility graph. Edge cost and heuristic use metres."""
    if not blocked(start, goal, bounds):
        return dist(start, goal), (goal,)
    corners = set()
    for (left, right), (bottom, top) in bounds:
        for x in (left-.015, right+.015):
            for y in (bottom-.015, top+.015):
                corners.add((x, y))
    nodes = sorted(corners | {goal})
    parent = {}
    costs = {start: 0.}
    queue = [(dist(start, goal), 0., start)]
    while queue:
        _, length, here = heappop(queue)
        if length > costs[here]:
            continue
        if here == goal:
            path = []
            while here != start:
                path.append(here)
                here = parent[here]
            return length, tuple(reversed(path))
        for nxt in nodes:
            cost = length + dist(here, nxt)
            if cost < costs.get(nxt, float("inf")) and not blocked(here, nxt, bounds):
                parent[nxt], costs[nxt] = here, cost
                heappush(queue, (cost + dist(nxt, goal), cost, nxt))
    return None


def approaches(current, target, panels):
    bounds = [((b.x-b.width/2-.29, b.x+b.width/2+.29),
               (b.y-b.depth/2-.29, b.y+b.depth/2+.29)) for b in BARRIERS]
    bounds.extend(((p.x-.32, p.x+.32), (p.y-.32, p.y+.32)) for p in panels)
    candidates = []
    for setback in (.34, .355, .37):
        goal = (target.x - setback, target.y)
        base = (*goal, .005, 0.)
        if not all(arm_pose(*button_xyz(target, travel), base) for travel in (-.03, .025)):
            continue
        route = shortest_route(current, goal, bounds)
        if route:
            length, path = route
            candidates.append((length, path))
    return [path for _, path in sorted(candidates)]
