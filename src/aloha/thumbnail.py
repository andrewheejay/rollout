"""Thumbnail for ALOHA and ACT: cheap arms, precise hands.

A follower arm from the video, filling the right of the frame, sets a glowing battery into
the slot of a remote. Rings of a target sit around the slot, and the whole frame is a field
of cells, brighter on the table, like the pictures in the video.

Render the stills:  uv run manimgl thumbnail.py thumbnail thumbnail_alt -w -s --video_dir videos/thumbs
"""

import sys
from pathlib import Path

from manimlib import *
from raenimgl import *

sys.path.insert(0, str(Path(__file__).resolve().parent))  # manimgl does not add this folder itself
from main import COPY, EXPERT, GOLD, STEEL, Text, direction, joint_points

# The video's own font, a step heavier so it reads at the size of a search result.
WEIGHT = "SEMIBOLD"
TABLE_Y = -2.35
SLOT = np.array([1.2, TABLE_Y + 0.42, 0])


def glowing(mob, color, width):
    """A stroke with a soft bloom behind it."""
    halo = [
        mob.copy().set_fill(opacity=0).set_stroke(color, width * spread, opacity=opacity)
        for spread, opacity in [(8, 0.03), (6, 0.04), (4.5, 0.06), (3.2, 0.09), (2.2, 0.13), (1.5, 0.2)]
    ]
    return VGroup(*halo, mob.copy().set_fill(opacity=0).set_stroke(color, width))


def field():
    """Cells over the whole frame: dim air, a brighter table, a warm glow around the slot."""
    rng = np.random.default_rng(5)
    step = 0.2
    cells = VGroup()
    for x in np.arange(-FRAME_WIDTH / 2 + step / 2, FRAME_WIDTH / 2, step):
        for y in np.arange(-FRAME_HEIGHT / 2 + step / 2, FRAME_HEIGHT / 2, step):
            cell = Square(side_length=step * 0.84).set_stroke(width=0).move_to([x, y, 0])
            flicker = rng.uniform(-0.06, 0.06)
            reach = np.linalg.norm(np.array([x, y, 0]) - SLOT)
            glow = max(1 - reach / 3.2, 0) ** 1.6  # light from the slot
            if y < TABLE_Y:
                cell.set_fill(interpolate_color("#5A5A5A", COPY, glow), 0.45 + 0.4 * glow + flicker)
            else:
                cell.set_fill(interpolate_color(GREY_D, COPY, min(glow * 1.3, 1)), 0.12 + 0.55 * glow + flicker / 2)
            cells.add(cell)
    return cells


def remote():
    body = RoundedRectangle(width=4.4, height=0.6, corner_radius=0.16).set_fill("#2B2F36", 1).set_stroke(GREY_B, 3)
    body.move_to([0.6, TABLE_Y + 0.3, 0])
    recess = Rectangle(width=0.62, height=0.4).set_fill("#050505", 1).set_stroke(GREY_A, 2)
    recess.move_to([SLOT[0], body.get_top()[1] - 0.2, 0])
    buttons = VGroup(*[RoundedRectangle(width=0.3, height=0.1, corner_radius=0.05).set_fill(GREY_B, 1).set_stroke(width=0) for _ in range(4)])
    buttons.arrange(RIGHT, buff=0.2).move_to(body.get_top() + UP * 0.05 + LEFT * 0.9)
    return VGroup(body, recess, buttons)


def target():
    rings = VGroup(*[Circle(radius=r).move_to(SLOT) for r in (0.55, 1.05, 1.6)])
    cross = VGroup(
        Line(SLOT + LEFT * 2.0, SLOT + LEFT * 0.7), Line(SLOT + RIGHT * 0.7, SLOT + RIGHT * 2.0),
        Line(SLOT + UP * 0.7, SLOT + UP * 2.0),
    )
    return VGroup(glowing(rings, COPY, 3), glowing(cross, COPY, 2))


def arm(base=(6.3, TABLE_Y, 0), scale=1.0, color=COPY, battery=True):
    """The follower, big, coming in from the right with the battery in its fingers.

    The same pose at a smaller scale, in the warm colour, is the leader a person holds.
    """
    base = np.array(base, dtype=float)
    lengths = [3.6, 3.3, 0.5]
    hand = SLOT + UP * 0.55
    # Solve for an elbow-up pose that points the gripper straight down at the slot
    l1, l2, l3 = lengths
    wrist = hand + UP * (l3 + 0.42)
    v = wrist - np.array([6.3, TABLE_Y, 0])  # solved for the follower; the leader copies its angles
    r = np.linalg.norm(v[:2])
    bend = np.arccos(np.clip((r * r - l1 * l1 - l2 * l2) / (2 * l1 * l2), -1, 1))
    shoulder = np.arctan2(v[1], v[0]) - np.arctan2(l2 * np.sin(bend), l1 + l2 * np.cos(bend))
    angles = [shoulder, bend, -PI / 2 - shoulder - bend]
    s = scale
    points, heading = joint_points(base, angles, [length * s for length in lengths])
    links = VGroup(*[Line(p, q) for p, q in zip(points[:-1], points[1:])]).set_stroke(STEEL, 46 * s)
    rim = links.copy().set_stroke(GREY_B, 52 * s)
    d = direction(heading)
    n = np.array([-d[1], d[0], 0.0])
    tip = points[-1]
    palm = Line(tip - n * 0.42 * s, tip + n * 0.42 * s).set_stroke(STEEL, 34 * s)
    fingers = VGroup(*[Line(tip + k * n * 0.3 * s, tip + k * n * 0.3 * s + d * 0.62 * s) for k in (1, -1)])
    joints = VGroup(*[Circle(radius=0.26 * s).set_fill(BLACK, 1).move_to(p) for p in points[:-1]])
    plinth = RoundedRectangle(width=1.6 * s, height=0.6 * s, corner_radius=0.15 * s).set_fill(STEEL, 1).set_stroke(width=0)
    plinth.move_to(base + DOWN * 0.22 * s)
    if not battery:
        return VGroup(plinth, rim, links, palm, glowing(fingers, color, 12 * s), joints, glowing(joints.copy(), color, 5 * s))
    cell = VGroup(
        Circle(radius=0.27).set_fill(GOLD, 1).set_stroke("#8A7228", 3),
        Circle(radius=0.12).set_fill("#8A7228", 1).set_stroke(width=0),
    ).move_to(tip + d * 0.42)
    return VGroup(
        plinth, rim, links, palm, glowing(fingers, COPY, 12), joints, glowing(joints.copy(), COPY, 5),
        glowing(Circle(radius=0.27).move_to(cell), GOLD, 3), cell,
    )


def picture():
    # The leader: the same angles, a third the size, in the person's colour, on the left
    leader = arm(base=(-2.2, TABLE_Y, 0), scale=0.36, color=EXPERT, battery=False)
    return VGroup(field(), target(), remote(), leader, arm())


def headline(first, second, second_color):
    block = VGroup(
        Text(first, font_size=124, weight=WEIGHT),
        Text(second, font_size=124, weight=WEIGHT).set_color(second_color),
    ).arrange(DOWN, buff=0.14, aligned_edge=LEFT)
    block.to_corner(UL, buff=0.45)
    # A dark rim so the words hold up over the cells
    rim = block.copy().set_fill(opacity=0).set_stroke(BLACK, 14, opacity=0.9)
    return VGroup(rim, block)


class thumbnail(InteractiveScene, Scene2D):
    """The roadmap's hook, in two lines: what it cost, and what it could do."""

    def construct(self):
        self.add(picture(), headline("$20k robot.", "Precise hands.", COPY))
        self.wait(0.1)


class thumbnail_alt(InteractiveScene, Scene2D):
    """The same picture, as a plain contrast."""

    def construct(self):
        self.add(picture(), headline("Cheap arms.", "Precise hands.", COPY))
        self.wait(0.1)
