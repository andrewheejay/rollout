"""Study series, video 5 of 6: EgoSwarm, part 2 (SwarmVLA, the decentralized policy).
Liu, Chen, Li, Li & Yin, "EgoSwarm: Learning Decentralized Robot Swarm Intelligence from
Human Swarm Demonstrations", arXiv 2611.20100 (15 Nov 2026).

Paper text: /private/tmp/claude-501/-Users-heejay-Desktop-rollout/58fe4b2b-b78a-471d-934f-1c0bc02250e5/scratchpad/papers/x2611/plain.txt
(Sec. 3.3 SwarmVLA; Appendix B training details, Table B1, Tables B2/B3 prompts)

Each class is one clip. Each `##` line is the narration for the beat below it. The voice
sets the timing: a beat lasts at least as long as its line, and self.until("words") cues
an animation to the moment those words are spoken. `# VISUAL:` comments are the plan for
the beat; replace the `self.wait(0.1)` placeholders with the animation.

Render order: vla, tokens, messages, context, data, stages, details
"""

from manimlib import *
from raenimgl import *
from narration import Narrated
from random import seed

seed(41)
np.random.seed(41)

# Series palette, shared by all six study videos
HUMAN = "#FF9F5A"  # warm: people and human data
ROBOT = MINT  # robots and the learned policy
OBJ = "#D4B24C"  # shared objects (garment, box, wire harness)
STEEL = "#7D838C"
FAIL = "#E06C6C"
AGENT_A = "#FF9F5A"
AGENT_B = "#6FA8FF"
AGENT_C = "#C792EA"
RADIO = "#8FD3FF"  # messages
TEACHER = "#F2C94C"  # the swarm teacher (sees more)
DECCOMM_C = "#6FA8FF"  # the Dec-VLA-Comm baseline, as in part 3's charts

_Text = Text


def Text(text, *args, **kwargs):
    """Text, with "$" drawn in Helvetica Neue: Apple SD Gothic Neo's dollar sign comes out
    as a stroke six units tall."""
    if "$" in text:
        kwargs["t2f"] = {**kwargs.get("t2f", {}), "$": "Helvetica Neue"}
    return _Text(text, *args, **kwargs)


# ---------------------------------------------------------------- EgoSwarm drawing spec
# Shared by the three EgoSwarm videos, so the people, robots, messages and objects look
# the same in each.

AGENT_COLORS = {"A": AGENT_A, "B": AGENT_B, "C": AGENT_C}
HULL = "#15191F"  # dark fill: robot bodies, the rig's band (as in part 1)
RIG = HULL


def direction(angle):
    return np.array([np.cos(angle), np.sin(angle), 0.0])


def near(value, reference):
    """value moved by whole turns to sit closest to reference, so a joint never spins the long way."""
    return value + TAU * np.round((reference - value) / TAU)


def badge(letter, radius=0.16):
    """The agent badge: a small disc in the agent's colour with a white letter."""
    disc = Circle(radius=radius).set_fill(AGENT_COLORS.get(letter, GREY_B), 1).set_stroke(BLACK, 1.5)
    name = Text(letter, font_size=max(int(radius * 115), 10), weight=BOLD).set_color(WHITE).move_to(disc)
    return VGroup(disc, name)


def head_rig(head_radius):
    """The SwarmEgo head rig: a dark band across the head with one small radio-coloured lens."""
    r = head_radius
    band = RoundedRectangle(width=2.2 * r, height=0.62 * r, corner_radius=0.22 * r)
    band.set_fill(RIG, 1).set_stroke(GREY_B, 1.5)
    lens = Circle(radius=0.17 * r).set_fill(RADIO, 1).set_stroke(width=0).move_to(band)
    return VGroup(band, lens)


def person(height=1.3, color=GREY_B):
    head = Circle(radius=0.17 * height).set_fill(color, 1).set_stroke(width=0)
    torso = RoundedRectangle(width=0.62 * height, height=0.5 * height, corner_radius=0.2 * height)
    torso.set_fill(color, 1).set_stroke(width=0)
    torso.next_to(head, DOWN, buff=0.05 * height)
    return VGroup(head, torso)


def human(letter=None, height=1.3):
    """A person from the front, wearing the head rig, with an agent badge above."""
    body = person(height, HUMAN)
    head = body[0]
    rig = head_rig(head.get_width() / 2).move_to(head.get_center() + UP * 0.02 * height)
    group = VGroup(body, rig)
    if letter:
        group.add(badge(letter, 0.1 * height + 0.03).next_to(head, UP, buff=0.08 * height))
    return group


class Bot:
    """A robot from the front: a wide base on two wheels, a lift column, a torso, the head
    rig on top, and two arms of two straight links ending in a two-finger gripper.

    Its pose lives in ValueTrackers (where it stands, how high the lift is, both arms'
    link angles and grips), so `bot.mob` (always_redraw) moves with them. Call freeze()
    before fading or dimming it. Side 0 is the arm on the left of the screen.
    """

    def __init__(self, x=0.0, floor=-2.5, letter=None, h=2.4, lift=0.0, grip=0.5, arms=None):
        self.h = h
        self.floor = floor
        self.letter = letter
        self.x = ValueTracker(x)
        self.lift = ValueTracker(lift)
        rest = arms or [(-PI / 2 - 0.45, -PI / 2 + 0.35), (-PI / 2 + 0.45, -PI / 2 - 0.35)]
        self.angles = [[ValueTracker(a), ValueTracker(b)] for a, b in rest]
        self.grips = [ValueTracker(grip), ValueTracker(grip)]
        self.lengths = (0.27 * h, 0.25 * h)
        self.finger = 0.07 * h
        self.mob = always_redraw(self.draw)

    # where things are
    def ground(self):
        return np.array([self.x.get_value(), self.floor, 0.0])

    def shoulder_y(self):
        return self.floor + (0.66 + self.lift.get_value()) * self.h

    def shoulder(self, side):
        return np.array([self.x.get_value() + (-1 if side == 0 else 1) * 0.2 * self.h, self.shoulder_y(), 0.0])

    def joints(self, side, angles=None):
        a1, a2 = angles if angles is not None else [t.get_value() for t in self.angles[side]]
        s = self.shoulder(side)
        e = s + self.lengths[0] * direction(a1)
        w = e + self.lengths[1] * direction(a2)
        return s, e, w, a2

    def hand(self, side, angles=None):
        """The point between the fingertips, where a held thing sits."""
        _, _, w, a2 = self.joints(side, angles)
        return w + direction(a2) * self.finger * 0.65

    def head_center(self):
        return np.array([self.x.get_value(), self.floor + (0.86 + self.lift.get_value()) * self.h, 0.0])

    def top(self):
        return self.head_center() + UP * 0.1 * self.h

    def draw(self):
        h, x, f = self.h, self.x.get_value(), self.floor
        lift = self.lift.get_value() * h
        line = max(1.2, 1.25 * h)
        parts = VGroup()
        wheels = VGroup(*[
            Circle(radius=0.055 * h).set_fill("#151515", 1).set_stroke(ROBOT, line).move_to([x + k * 0.2 * h, f + 0.055 * h, 0])
            for k in (-1, 1)
        ])
        base = RoundedRectangle(width=0.62 * h, height=0.14 * h, corner_radius=0.05 * h)
        base.set_fill(HULL, 1).set_stroke(ROBOT, line).move_to([x, f + 0.13 * h, 0])
        column = Rectangle(width=0.07 * h, height=0.22 * h + lift).set_fill(HULL, 1).set_stroke(ROBOT, line)
        column.move_to([x, f + 0.2 * h + (0.22 * h + lift) / 2, 0])
        torso = RoundedRectangle(width=0.42 * h, height=0.27 * h, corner_radius=0.04 * h)
        torso.set_fill(HULL, 1).set_stroke(ROBOT, line).move_to([x, f + 0.42 * h + lift + 0.135 * h, 0])
        neck = Rectangle(width=0.06 * h, height=0.05 * h).set_fill(HULL, 1).set_stroke(ROBOT, line * 0.8)
        neck.move_to([x, f + 0.715 * h + lift, 0])
        head = Circle(radius=0.1 * h).set_fill(HULL, 1).set_stroke(ROBOT, line).move_to(self.head_center())
        rig = head_rig(0.1 * h).move_to(self.head_center())
        parts.add(wheels, base, column, torso, neck, head, rig)
        for side in (0, 1):
            s, e, w, a2 = self.joints(side)
            arm = VGroup(Line(s, e), Line(e, w)).set_stroke(ROBOT, 0.05 * h * 60)
            core = VGroup(Line(s, e), Line(e, w)).set_stroke(HULL, 0.05 * h * 60 - 2 * line)
            d = direction(a2)
            n = np.array([-d[1], d[0], 0.0])
            gap = (0.012 + 0.04 * self.grips[side].get_value()) * h
            palm = Line(w - n * (gap + 0.015 * h), w + n * (gap + 0.015 * h)).set_stroke(ROBOT, line * 1.6)
            fingers = VGroup(*[Line(w + k * n * gap, w + k * n * gap + d * self.finger) for k in (1, -1)]).set_stroke(ROBOT, line * 1.6)
            joint = Dot(e, radius=0.022 * h).set_fill(ROBOT, 1)
            parts.add(VGroup(arm, core, joint, palm, fingers))
        if self.letter:
            parts.add(badge(self.letter, 0.045 * h + 0.06).move_to(self.top() + UP * (0.1 * h + 0.06)))
        return parts

    # moving it
    def solve(self, side, target, elbow=None):
        """Link angles that put this arm's hand at target. The elbow points outward by default."""
        l1 = self.lengths[0]
        l2 = self.lengths[1] + self.finger * 0.65
        s = self.shoulder(side)
        v = np.array(target, dtype=float) - s
        d = np.clip(np.linalg.norm(v[:2]), abs(l1 - l2) + 1e-3, l1 + l2 - 1e-3)
        theta = np.arctan2(v[1], v[0])
        alpha = np.arccos(np.clip((l1 * l1 + d * d - l2 * l2) / (2 * l1 * d), -1, 1))
        sign = elbow if elbow is not None else (1 if side == 0 else -1)
        a1 = theta + sign * alpha
        e = s + l1 * direction(a1)
        reach = s + v * d / max(np.linalg.norm(v[:2]), 1e-6)  # the target, pulled in if out of reach
        a2 = np.arctan2(reach[1] - e[1], reach[0] - e[0])
        current = [t.get_value() for t in self.angles[side]]
        return [near(a1, current[0]), near(a2, current[1])]

    def pose(self, side, target, elbow=None, grip=None):
        for t, v in zip(self.angles[side], self.solve(side, target, elbow)):
            t.set_value(v)
        if grip is not None:
            self.grips[side].set_value(grip)
        return self

    def to(self, side, target, elbow=None, grip=None):
        anims = [t.animate.set_value(v) for t, v in zip(self.angles[side], self.solve(side, target, elbow))]
        if grip is not None:
            anims.append(self.grips[side].animate.set_value(grip))
        return anims

    def grip(self, side, value):
        return self.grips[side].animate.set_value(value)

    def freeze(self):
        self.mob.clear_updaters()
        return self.mob


def robot(letter=None, h=2.4, x=0.0, floor=0.0, **kwargs):
    """A still robot, for pictures that don't need to move their arms."""
    return Bot(x=x, floor=floor, letter=letter, h=h, **kwargs).draw()


def bot_top(letter=None, size=0.7, heading=0.0):
    """A robot seen from above: a rounded hull with its lens at the front, badge on top."""
    hull = RoundedRectangle(width=size, height=size * 0.8, corner_radius=size * 0.18)
    hull.set_fill(HULL, 1).set_stroke(ROBOT, 2)
    lens = Circle(radius=size * 0.08).set_fill(RADIO, 1).set_stroke(width=0).move_to(hull.get_right() + LEFT * size * 0.1)
    group = VGroup(hull, lens).rotate(heading)
    if letter:
        group.add(badge(letter, size * 0.2).move_to(hull))
    return group


def radio_link(a, b, opacity=0.9, width=2):
    """A message link: a radio-coloured dashed line."""
    return DashedLine(a, b, dash_length=0.1).set_stroke(RADIO, width, opacity=opacity)


def envelope(width=0.26, color=RADIO):
    """A tiny envelope: one message."""
    body = Rectangle(width=width, height=width * 0.66).set_fill(HULL, 1).set_stroke(color, 1.5)
    flap = VMobject().set_points_as_corners([body.get_corner(UL), body.get_center() + DOWN * width * 0.08, body.get_corner(UR)])
    flap.set_stroke(color, 1.5)
    return VGroup(body, flap)


def garment(width=0.9, height=0.7, color=OBJ, wave=0.05, seed=0):
    """A soft cloth: a wavy quadrilateral."""
    rng = np.random.default_rng(seed)
    corners = [np.array([-width / 2, height / 2, 0]), np.array([width / 2, height / 2 + 0.04, 0]),
               np.array([width / 2 - 0.04, -height / 2, 0]), np.array([-width / 2 + 0.03, -height / 2 - 0.03, 0])]
    points = []
    for k in range(4):
        p, q = corners[k], corners[(k + 1) % 4]
        d = q - p
        n = np.array([-d[1], d[0], 0]) / max(np.linalg.norm(d), 1e-6)
        phase = rng.uniform(0, TAU)
        for t in np.linspace(0, 1, 9, endpoint=False):
            points.append(p + d * t + n * wave * np.sin(TAU * 1.5 * t + phase) * np.sin(PI * t))
    points.append(points[0])
    cloth = VMobject().set_points_smoothly(points).set_fill(color, 0.35).set_stroke(color, 2.5)
    return VGroup(cloth)


def box_obj(width=1.2, height=0.8, color=OBJ):
    """A box, seen from the front."""
    body = Rectangle(width=width, height=height).set_fill(color, 0.3).set_stroke(color, 2.5)
    tape = Line(body.get_top(), body.get_top() + DOWN * height * 0.3).set_stroke(color, 2)
    return VGroup(body, tape)


def harness(points, color=OBJ, width=9):
    """A wire harness: a thick smooth curve through the given points."""
    return VMobject().set_points_smoothly([np.array(p, dtype=float) for p in points]).set_stroke(color, width)


def card(text, color, font_size=24, width=None, height=0.56):
    """A rounded label in one colour."""
    label = Text(text, font_size=font_size)
    box = RoundedRectangle(width=width or label.get_width() + 0.5, height=height, corner_radius=0.1)
    box.set_stroke(color, 1.5).set_fill(color, opacity=0.14)
    label.move_to(box)
    return VGroup(box, label)


def dim(mob, factor):
    """A copy with every stroke and fill `factor` as opaque, for Transform(mob, dim(mob, 0.3))."""
    target = mob.copy()
    for part in target.family_members_with_points():
        part.set_fill(opacity=part.get_fill_opacity() * factor, recurse=False)
        part.set_stroke(opacity=part.get_stroke_opacity() * factor, recurse=False)
    return target


def network(color=ROBOT, width=1.7, height=1.2):
    """A small neural network in a box."""
    box = RoundedRectangle(width=width, height=height, corner_radius=0.15)
    box.set_stroke(color, 2).set_fill(color, 0.08)
    columns = VGroup(*[VGroup(*[Dot(radius=0.05) for _ in range(k)]).arrange(DOWN, buff=0.14) for k in (4, 5, 2)]).arrange(RIGHT, buff=0.38)
    columns.set_color(color).move_to(box)
    if columns.get_height() > height * 0.8:
        columns.set_height(height * 0.75)
    wires = VGroup(*[
        Line(a.get_center(), b.get_center()).set_stroke(color, 1, opacity=0.35)
        for first, second in zip(columns, columns[1:]) for a in first for b in second
    ])
    return VGroup(box, wires, columns)


def cells(n, color, side=0.16, buff=0.03, direction=RIGHT, opacity=0.8):
    """A row (or column) of n small squares: a vector of numbers."""
    group = VGroup(*[Square(side_length=side) for _ in range(n)]).arrange(direction, buff=buff)
    return group.set_stroke(color, 1).set_fill(color, opacity)


def block(text, color, width=2.6, height=0.9, font_size=22, sub=None):
    """A labelled box in a diagram, with an optional grey second line."""
    box = RoundedRectangle(width=width, height=height, corner_radius=0.12).set_stroke(color, 2).set_fill(color, 0.12)
    label = Text(text, font_size=font_size)
    if sub:
        note = Text(sub, font_size=int(font_size * 0.75)).set_color(GREY_A)
        VGroup(label, note).arrange(DOWN, buff=0.08).move_to(box)
        return VGroup(box, label, note)
    return VGroup(box, label.move_to(box))


def camera_view(w=1.3, h=0.85, seed=0, color=GREY_B):
    """What a head camera sees: the table, a cloth on it, a partner's gripper coming in."""
    rng = np.random.default_rng(seed)
    frame = Rectangle(width=w, height=h).set_fill("#10151A", 1).set_stroke(color, 1.5)
    table = Rectangle(width=w, height=h * 0.45).set_fill("#262626", 1).set_stroke(width=0).align_to(frame, DOWN)
    cloth = garment(w * 0.3, h * 0.2, wave=0.02, seed=seed).move_to(frame.get_center() + np.array([w * rng.uniform(-0.2, 0.2), -h * 0.22, 0]))
    reach = Line(frame.get_corner(UR) + DOWN * h * 0.2, cloth.get_center() + UP * 0.08 + RIGHT * 0.1).set_stroke(ROBOT, 3)
    return VGroup(frame, table, cloth, reach)


def softly(mob, factor=0.3):
    """Shorthand: an animation that dims mob."""
    return Transform(mob, dim(mob, factor))


def hold_until(scene, cue, *mobs, scale=1.06):
    """Wait for a cue in the line; if that is a while, let `mobs` (what was just said) swell
    gently and settle meanwhile, so the frame never sits still for long."""
    wait = scene.time_to(cue)
    if mobs and wait > 1.2:
        scene.play(*[m.animate.scale(scale) for m in mobs], rate_func=there_and_back, run_time=wait)
    else:
        scene.until(cue)


def schematic_note(text, font_size=16):
    return Text(text, font_size=font_size).set_color(GREY_C)


def labelled(mob, words, font_size=18, color=GREY_A, buff=0.15):
    return VGroup(mob, Text(words, font_size=font_size).set_color(color).next_to(mob, DOWN, buff=buff))


def sip_packet(width=6.6, height=2.7):
    """A Swarm Interaction Packet, as part 1 draws it: [0] the packet, [1] its lid line and
    "SIP" label, [2] three compartments (observable interaction fields, offline supervision
    fields, causal training prefix), each a VGroup(box, label)."""
    shell = RoundedRectangle(width=width, height=height, corner_radius=0.15).set_fill(HULL, 1).set_stroke(GREY_A, 2)
    lid = Line(shell.get_corner(UL) + DOWN * 0.5, shell.get_corner(UR) + DOWN * 0.5).set_stroke(GREY_A, 1.5)
    header = VGroup(lid, Text("SIP", font_size=26).move_to(shell.get_top() + DOWN * 0.25))
    names = (("observable", "interaction fields", ROBOT), ("offline", "supervision fields", HUMAN), ("causal", "training prefix", WHITE))
    rooms = VGroup()
    inner_w = (width - 0.5) / 3
    for first, second, colour in names:
        room = RoundedRectangle(width=inner_w - 0.1, height=height - 0.85, corner_radius=0.12).set_stroke(colour, 2.5).set_fill(colour, 0.08)
        label = VGroup(Text(first, font_size=20), Text(second, font_size=18)).arrange(DOWN, buff=0.06).set_color(colour).move_to(room)
        rooms.add(VGroup(room, label))
    rooms.arrange(RIGHT, buff=0.12).move_to(shell.get_center() + DOWN * 0.22)
    return VGroup(shell, header, rooms)


def sit_chip(neighbour="j", width=1.7):
    """One Swarm Interaction Token: c for robot i about one neighbour, and its vector."""
    box = RoundedRectangle(width=width, height=1.0, corner_radius=0.12).set_stroke(ROBOT, 2).set_fill(ROBOT, 0.1)
    name = Tex(rf"c^t_{{i{neighbour}}}", font_size=36).set_color(ROBOT)
    vec = cells(8, ROBOT, side=0.13, buff=0.03, opacity=0.6)
    VGroup(name, vec).arrange(DOWN, buff=0.12).move_to(box)
    return VGroup(box, name, vec)


def neighbour_row(letter, index):
    """One neighbour in the attention: [0] who, [1] its message, [2] its SIT, [3] the join."""
    who = VGroup(badge(letter, 0.2), Text(f"neighbour {index}", font_size=16).set_color(GREY_A)).arrange(DOWN, buff=0.08)
    msg = VGroup(cells(6, RADIO, side=0.16, opacity=0.8), Text("message", font_size=14).set_color(RADIO)).arrange(DOWN, buff=0.08)
    sit = VGroup(cells(6, ROBOT, side=0.16, opacity=0.8), Tex(rf"c_{{i{index}}}", font_size=22).set_color(ROBOT)).arrange(DOWN, buff=0.08)
    join = Tex(r"\Vert", font_size=30).set_color(GREY_A)
    row = VGroup(who, msg, sit, join)
    who.move_to(LEFT * 1.6)
    msg.move_to(LEFT * 0.35)
    join.move_to(RIGHT * 0.38 + UP * 0.1)
    sit.move_to(RIGHT * 1.1)
    return row


def gamma_gauge(level, height=0.8):
    frame = Rectangle(width=0.2, height=height).set_stroke(GREY_B, 1.5)
    fill = Rectangle(width=0.2, height=height * level).set_stroke(width=0).set_fill(RADIO, 0.9).align_to(frame, DOWN)
    name = Tex(r"\gamma", font_size=24).set_color(RADIO).next_to(frame, UP, buff=0.08)
    return VGroup(frame, fill, name)


def attention_link(a, b, weight):
    return Line(a, b).set_stroke(RADIO, 1 + 9 * weight, opacity=0.9)


def neighbor_token(n=16):
    name = Tex(r"n^i_t", font_size=36).set_color(ROBOT)
    vec = cells(n, ROBOT, side=0.13, buff=0.025, direction=DOWN, opacity=0.85)
    return VGroup(name, vec).arrange(DOWN, buff=0.15)


def comparison_panel(swarm=True):
    """[0] name, [1] three robots talking, [2] messages, [3] what each message is joined with,
    [4] how they are combined, [5] the difference."""
    colour = ROBOT if swarm else DECCOMM_C
    name = Text("SwarmVLA" if swarm else "Dec-VLA-Comm", font_size=34).set_color(colour)
    trio = VGroup(*[bot_top(l, 0.55) for l in "ABC"]).arrange(RIGHT, buff=0.7)
    talk = VGroup(radio_link(trio[0].get_right(), trio[1].get_left()), radio_link(trio[1].get_right(), trio[2].get_left()))
    picture = VGroup(trio, talk)
    lines = [
        card("messages of 128 numbers, same rate", RADIO, 20, width=5.0, height=0.55),
        card("message ‖ interaction token" if swarm else "message only", colour, 20, width=5.0, height=0.55),
        card("γ-weighted set attention" if swarm else "standard attention", colour, 20, width=5.0, height=0.55),
    ]
    last = Text("structured, trust-weighted" if swarm else "no interaction tokens, no quality gate", font_size=20)
    last.set_color(colour if swarm else FAIL)
    return VGroup(name, picture, *lines, last).arrange(DOWN, buff=0.32)


def input_chip(mob, words, width=4.6, color=ROBOT):
    """One input to the Action Context: a picture and its name in a rounded box."""
    box = RoundedRectangle(width=width, height=0.72, corner_radius=0.12).set_stroke(color, 1.5).set_fill(color, 0.06)
    if mob.get_height() > 0.55:
        mob.set_height(0.55)
    mob.move_to(box.get_left() + RIGHT * (0.2 + mob.get_width() / 2))
    label = Text(words, font_size=20).next_to(mob, RIGHT, buff=0.25)
    if label.get_right()[0] > box.get_right()[0] - 0.1:
        label.set_width(box.get_right()[0] - 0.1 - mob.get_right()[0] - 0.25).next_to(mob, RIGHT, buff=0.25)
    return VGroup(box, mob, label)


def icon_joints(scale=1.0, color=GREY_A):
    """Joint positions: a little two-link arm with its joints marked."""
    points = [np.array([-0.25, -0.18, 0]), np.array([-0.05, 0.14, 0]), np.array([0.25, 0.05, 0])]
    links = VGroup(*[Line(a, b) for a, b in zip(points, points[1:])]).set_stroke(color, 4)
    joints = VGroup(*[Circle(radius=0.05).set_fill(BLACK, 1).set_stroke(ROBOT, 2).move_to(p) for p in points[:2]])
    return VGroup(links, joints).scale(scale)


def prompt_card(title, lines, color, font_size=20):
    """[0] box, [1] title, [2] the quoted lines."""
    body = VGroup(*[Text(line, font_size=font_size) for line in lines]).arrange(DOWN, buff=0.1, aligned_edge=LEFT)
    head = Text(title, font_size=18).set_color(color)
    inner = VGroup(head, body).arrange(DOWN, buff=0.18, aligned_edge=LEFT)
    box = RoundedRectangle(width=inner.get_width() + 0.6, height=inner.get_height() + 0.45, corner_radius=0.15)
    box.set_stroke(color, 1.8).set_fill(color, 0.06).move_to(inner)
    return VGroup(box, head, body)


def data_pyramid(width=7.4, heights=(1.45, 1.2, 1.2)):
    """The three data sources of Figure 4, as a pyramid: [0] human swarm data at the base,
    [1] robot adaptation data, [2] joint robot teleoperation at the top."""
    names = (
        (("SwarmEgo human group data",), HUMAN),
        (("robot adaptation data",), ROBOT),
        (("joint robot", "teleoperation"), GREY_A),
    )
    tiers = VGroup()
    y = 0.0
    total = sum(heights)
    for (lines, colour), h in zip(names, heights):
        w0 = width * (1 - y / (total + 0.5))
        w1 = width * (1 - (y + h) / (total + 0.5))
        shape = Polygon([-w0 / 2, y, 0], [w0 / 2, y, 0], [w1 / 2, y + h, 0], [-w1 / 2, y + h, 0])
        shape.set_stroke(colour, 2).set_fill(colour, 0.15)
        label = VGroup(*[Text(t, font_size=22) for t in lines]).arrange(DOWN, buff=0.06).set_color(colour)
        label.move_to(shape.get_center() + DOWN * 0.05)
        tiers.add(VGroup(shape, label))
        y += h + 0.08
    return tiers


def stage_chip(numeral, words, width=3.4):
    box = RoundedRectangle(width=width, height=0.95, corner_radius=0.14).set_stroke(GREY_A, 1.8).set_fill(GREY_E, 0.6)
    label = VGroup(Text(f"Stage {numeral}", font_size=24), Text(words, font_size=17).set_color(GREY_A)).arrange(DOWN, buff=0.08).move_to(box)
    return VGroup(box, label)


class Lanes(VGroup):
    """What happened to each of three agents over time, one strip each, with a decision time
    `cut` of the way along. Used to show who sees what."""

    def __init__(self, width=6.6, row_height=0.6, gap=0.2, cut=0.68, seed=4):
        super().__init__()
        rng = np.random.default_rng(seed)
        self.row_height = row_height
        self.cut = cut
        self.rows = VGroup()
        for k, letter in enumerate("ABC"):
            strip = Rectangle(width=width, height=row_height).set_stroke(GREY_D, 1).set_fill(GREY_E, 0.6)
            xs = np.sort(rng.uniform(-width / 2 + 0.1, width / 2 - 0.1, 26))
            marks = VGroup(*[Line(UP * h / 2, DOWN * h / 2).move_to([x, 0, 0]) for x, h in zip(xs, rng.uniform(0.15, row_height * 0.8, 26))])
            marks.set_stroke(AGENT_COLORS[letter], 2, opacity=0.8)
            row = VGroup(strip, marks).move_to(DOWN * k * (row_height + gap))
            row.add(badge(letter, 0.17).next_to(strip, LEFT, buff=0.15))
            self.rows.add(row)
        axis = Arrow(self.rows[-1][0].get_corner(DL) + DOWN * 0.2, self.rows[-1][0].get_corner(DR) + DOWN * 0.2, buff=0, thickness=1.5).set_color(GREY_C)
        axis_label = Text("time", font_size=16).set_color(GREY_C).next_to(axis, DOWN, buff=0.06).align_to(axis, RIGHT)
        self.add(self.rows, axis, axis_label)

    @property
    def width_span(self):
        return self.rows[0][0].get_width()

    def span_left(self):
        return self.rows[0][0].get_left()[0]

    def span_center(self):
        strips = VGroup(*[r[0] for r in self.rows])
        return strips.get_center()

    @property
    def decision_x(self):
        return self.span_left() + self.cut * self.width_span


def agent_lanes(**kwargs):
    return Lanes(**kwargs)


def snowflake(radius=0.28, color=RADIO):
    arms = VGroup()
    for k in range(6):
        d = direction(k * PI / 3)
        arm = VGroup(Line(ORIGIN, d * radius))
        for at in (0.55,):
            base = d * radius * at
            for turn in (PI / 4, -PI / 4):
                arm.add(Line(base, base + rotate_vector(d, turn) * radius * 0.3))
        arms.add(arm)
    return arms.set_stroke(color, 2.5)


def spec_sheet(title, rows, value_x=2.5):
    """[0] title, [1] rule, [2] rows, each VGroup(name, value)."""
    head = Text(title, font_size=26)
    lines = VGroup()
    for name, value in rows:
        n = Text(name, font_size=18).set_color(GREY_A)
        v = Text(value, font_size=20).move_to(n.get_left() + RIGHT * value_x, aligned_edge=LEFT)
        lines.add(VGroup(n, v))
    lines.arrange(DOWN, buff=0.24, aligned_edge=LEFT)
    rule = Line(LEFT, RIGHT).set_width(lines.get_width() + 0.2).set_stroke(GREY_C, 1.5)
    group = VGroup(head, rule, lines).arrange(DOWN, buff=0.2, aligned_edge=LEFT)
    return group


def field_card(tex, caption, color, width=3.6):
    box = RoundedRectangle(width=width, height=1.5, corner_radius=0.15).set_stroke(color, 2).set_fill(color, 0.08)
    value = Tex(tex, font_size=34)
    note = Text(caption, font_size=20).set_color(color)
    VGroup(value, note).arrange(DOWN, buff=0.22).move_to(box)
    return VGroup(box, value, note)


# small icons, about 0.5 units across at scale 1
def icon_camera(scale=1.0, color=GREY_A, lens=GREY_A):
    body = RoundedRectangle(width=0.5, height=0.32, corner_radius=0.06).set_fill("#1A1A1A", 1).set_stroke(color, 2)
    eye = Circle(radius=0.09).set_fill(lens, 0.6).set_stroke(lens, 1.5).move_to(body)
    bump = Rectangle(width=0.14, height=0.06).set_fill(color, 1).set_stroke(width=0).next_to(body, UP, buff=0).shift(LEFT * 0.12)
    return VGroup(body, eye, bump).scale(scale)


def icon_ir(scale=1.0):
    return icon_camera(scale, GREY_A, "#E06C6C")


def icon_uwb(scale=1.0):
    """An ultra-wideband tag: a little mast sending waves both ways."""
    top = UP * 0.12
    mast = Line(DOWN * 0.22, top).set_stroke(RADIO, 3)
    tip = Dot(top, radius=0.04).set_fill(RADIO, 1)
    waves = VGroup(*[
        Arc(start_angle=start - PI / 4, angle=PI / 2, radius=r, arc_center=top).set_stroke(RADIO, 2)
        for r in (0.14, 0.24) for start in (0, PI)
    ])
    return VGroup(mast, tip, waves).scale(scale)


def icon_geometry(scale=1.0):
    a = Dot(LEFT * 0.25 + DOWN * 0.08, radius=0.06).set_fill(AGENT_A, 1)
    b = Dot(RIGHT * 0.25 + UP * 0.1, radius=0.06).set_fill(AGENT_B, 1)
    link = DashedLine(a.get_center(), b.get_center(), dash_length=0.05).set_stroke(ROBOT, 2)
    return VGroup(link, a, b).scale(scale)


def icon_contact(scale=1.0):
    cloth = garment(0.42, 0.3, wave=0.025, seed=3)
    touch = Dot(cloth.get_right() + LEFT * 0.04, radius=0.06).set_fill(WHITE, 1)
    return VGroup(cloth, touch).scale(scale)


def icon_uncertain(scale=1.0):
    rings = VGroup(*[Circle(radius=r).set_stroke(GREY_A, 1.5, opacity=o) for r, o in ((0.08, 1.0), (0.16, 0.6), (0.24, 0.3))])
    centre = Dot(radius=0.04).set_fill(WHITE, 1)
    return VGroup(rings, centre).scale(scale)


def icon_signal(level=3, scale=1.0, color=RADIO):
    bars = VGroup(*[Rectangle(width=0.08, height=0.1 + 0.09 * k).set_stroke(width=0) for k in range(4)]).arrange(RIGHT, buff=0.05, aligned_edge=DOWN)
    for k, bar in enumerate(bars):
        bar.set_fill(color if k < level else GREY_D, 1)
    return bars.scale(scale)


def icon_clock(scale=1.0, color=RADIO):
    face = Circle(radius=0.2).set_stroke(color, 2)
    hands = VGroup(Line(ORIGIN, UP * 0.13), Line(ORIGIN, RIGHT * 0.1)).set_stroke(color, 2)
    return VGroup(face, hands).scale(scale)


def icon_bits(pattern=(1, 1, 0, 1, 1, 1), scale=1.0):
    squares = VGroup(*[Square(side_length=0.14) for _ in pattern]).arrange(RIGHT, buff=0.04)
    for sq, on in zip(squares, pattern):
        sq.set_stroke(WHITE, 1).set_fill(WHITE if on else BLACK, 0.85 if on else 1)
    digits = VGroup(*[Text(str(b), font_size=12).set_color(GREY_A).next_to(sq, DOWN, buff=0.04) for sq, b in zip(squares, pattern)])
    return VGroup(squares, digits).scale(scale)


def icon_history(scale=1.0):
    frames = VGroup(*[RoundedRectangle(width=0.3, height=0.22, corner_radius=0.04).set_stroke(GREY_A, 1.5).set_fill(GREY_E, 1) for _ in range(4)])
    frames.arrange(RIGHT, buff=-0.12)
    for k, f in enumerate(frames):
        f.set_stroke(opacity=0.35 + 0.2 * k)
    back = Arrow(RIGHT * 0.3, LEFT * 0.3, buff=0, thickness=1.5).set_color(GREY_B).next_to(frames, DOWN, buff=0.06)
    return VGroup(frames, back).scale(scale)


def chunk_points(frame, n=50):
    """A clean action chunk drawn as a path: n points of a smooth reach across `frame`."""
    s = np.linspace(0, 1, n)
    fx = -0.42 + 0.84 * s
    fy = -0.36 + 0.72 * (3 * s ** 2 - 2 * s ** 3) + 0.08 * np.sin(TAU * s)
    w, h = frame.get_width(), frame.get_height()
    return np.array([frame.get_center() + np.array([x * w, y * h, 0]) for x, y in zip(fx, fy)])


def noise_points(frame, seed=0, n=50):
    """Gaussian noise the same shape as a chunk: n points scattered around the middle of `frame`."""
    rng = np.random.default_rng(seed)
    xy = np.clip(rng.normal(0, 0.2, size=(n, 2)), -0.44, 0.44)
    w, h = frame.get_width(), frame.get_height()
    return np.array([frame.get_center() + np.array([x * w, y * h, 0]) for x, y in xy])


class vla(Narrated, InteractiveScene, Scene2D):
    def construct(self):
        ## This video is about SwarmVLA, the robot policy in EgoSwarm. It's built on a
        ## vision-language-action model, so let's start there.
        series = Text("EgoSwarm, part 2", font_size=28).set_color(GREY_A)
        name = Text("SwarmVLA", font_size=64).set_color(ROBOT)
        role = Text("the decentralized robot policy", font_size=24).set_color(GREY_B)
        heading = VGroup(series, name, role).arrange(DOWN, buff=0.22).move_to(UP * 2.1)
        team = [Bot(x=x, floor=-3.3, letter=l, h=2.3) for x, l in ((-3.6, "A"), (0.0, "B"), (3.6, "C"))]
        for bot in team:
            bot.freeze()
        links = VGroup(*[radio_link(p.mob[5].get_center(), q.mob[5].get_center()) for p, q in ((team[0], team[1]), (team[1], team[2]))])
        links.shift(UP * 0.05)
        self.play(FadeIn(series, shift=DOWN * 0.15), Write(name), run_time=1.0)
        self.play(FadeIn(role), LaggedStart(*[FadeIn(b.mob, shift=UP * 0.2) for b in team], lag_ratio=0.2), run_time=1.2)
        self.play(ShowCreation(links, lag_ratio=0.5), run_time=0.7)
        while self.time_to("vision-language-action") > 1.0:
            notes_ = VGroup(*[envelope(0.28).move_to(l.get_start()) for l in links])
            self.play(*[MoveAlongPath(e, Line(l.get_start(), l.get_end())) for e, l in zip(notes_, links)], run_time=min(1.0, self.time_to("vision-language-action")))
            self.remove(notes_)
        # Then: a vision-language-action model, as one box
        views = VGroup(*[camera_view(1.2, 0.78, seed=k) for k in range(2)]).arrange(DOWN, buff=0.15)
        words = card("“hand the garment to B”", GREY_B, 18, height=0.5)
        inputs = VGroup(views, words).arrange(DOWN, buff=0.25).move_to(LEFT * 4.6 + DOWN * 0.9)
        model = block("vision-language-action model", ROBOT, width=4.2, height=1.4, font_size=26)
        model.move_to(DOWN * 0.9)
        acts = cells(12, ROBOT, side=0.2, buff=0.04, direction=DOWN).move_to(RIGHT * 4.6 + DOWN * 0.9)
        acts_label = Text("actions", font_size=20).set_color(ROBOT).next_to(acts, DOWN, buff=0.15)
        wires = VGroup(
            Arrow(inputs.get_right(), model.get_left(), buff=0.2),
            Arrow(model.get_right(), acts.get_left(), buff=0.25),
        ).set_color(GREY_B)
        self.until("vision-language-action")
        self.play(
            FadeOut(VGroup(*[b.mob for b in team], links), shift=DOWN * 0.3),
            VGroup(series, name, role).animate.scale(0.75).move_to(UP * 3.0),
            run_time=0.7,
        )
        self.play(FadeIn(inputs, shift=RIGHT * 0.2), GrowArrow(wires[0]), FadeIn(model, scale=0.95), run_time=0.8)
        self.play(GrowArrow(wires[1]), FadeIn(acts, lag_ratio=0.1), FadeIn(acts_label), run_time=max(self.left() - 0.3, 0.6))

        ## SwarmVLA starts from pi zero point five, a VLA from Physical Intelligence. It has
        ## two parts: a vision-language backbone, which reads images and text, and an
        ## action expert, which writes motor commands.
        pi = VGroup(Tex(r"\pi_{0.5}", font_size=52).set_color(ROBOT), Text("a VLA from Physical Intelligence", font_size=22).set_color(GREY_A))
        pi.arrange(RIGHT, buff=0.35).move_to(UP * 1.55)
        backbone = block("vision-language backbone", ROBOT, width=3.3, height=1.5, font_size=22, sub="width 2048")
        expert = block("action expert", ROBOT, width=2.4, height=1.5, font_size=22, sub="width 1024")
        backbone.move_to(LEFT * 0.95 + DOWN * 0.9)
        expert.move_to(RIGHT * 2.1 + DOWN * 0.9)
        acts2 = cells(12, ROBOT, side=0.2, buff=0.04, direction=DOWN).move_to(RIGHT * 4.9 + DOWN * 0.9)
        acts_label2 = Text("motor commands", font_size=20).set_color(ROBOT).next_to(acts2, DOWN, buff=0.15)
        inputs2 = inputs.copy().move_to(LEFT * 5.0 + DOWN * 0.9)
        wires2 = VGroup(
            Arrow(inputs2.get_right(), backbone.get_left(), buff=0.15),
            Arrow(backbone.get_right(), expert.get_left(), buff=0.12),
            Arrow(expert.get_right(), acts2.get_left(), buff=0.2),
        ).set_color(GREY_B)
        reads = Text("reads images and text", font_size=18).set_color(GREY_A).next_to(backbone, DOWN, buff=0.25)
        writes = Text("writes motor commands", font_size=18).set_color(GREY_A).next_to(expert, DOWN, buff=0.25)
        self.play(FadeIn(pi, shift=DOWN * 0.15), run_time=0.7)
        while self.time_to("two parts") > 1.0:
            self.play(*[ShowPassingFlash(w.copy().set_color(ROBOT), time_width=0.6) for w in wires], run_time=min(1.0, self.time_to("two parts")))
        self.until("two parts")
        self.play(
            FadeTransform(model, VGroup(backbone, expert)),
            ReplacementTransform(inputs, inputs2),
            ReplacementTransform(wires, wires2),
            ReplacementTransform(acts, acts2),
            FadeTransform(acts_label, acts_label2),
            run_time=1.0,
        )
        self.until("which reads")
        self.play(Indicate(backbone, color=ROBOT, scale_factor=1.04), FadeIn(reads, shift=UP * 0.1), run_time=0.8)
        self.until("which writes")
        self.play(Indicate(expert, color=ROBOT, scale_factor=1.05), FadeIn(writes, shift=UP * 0.1), run_time=0.8)
        flow = VGroup(*[w.copy().set_color(ROBOT) for w in wires2])
        self.play(LaggedStart(*[ShowPassingFlash(f, time_width=0.6) for f in flow], lag_ratio=0.3), run_time=max(self.left() - 0.2, 0.6))
        self.remove(flow)

        ## The action expert outputs an action chunk: a whole sequence of future actions at
        ## once, here fifty time steps, rather than one step at a time.
        vla_picture = VGroup(pi, inputs2, backbone, expert, wires2, acts2, acts_label2, reads, writes)
        small_expert = expert.copy().scale(0.8).move_to(LEFT * 5.3 + UP * 0.5)
        strip = cells(50, ROBOT, side=0.17, buff=0.045, opacity=0.75)
        strip.move_to(DOWN * 0.9).set_x(-6.15 + strip.get_width() / 2)
        for k, cell in enumerate(strip):
            cell.set_fill(ROBOT, 0.85 - 0.5 * k / 49)
        now = Text("now", font_size=20).set_color(GREY_A).next_to(strip[0], DOWN, buff=0.35)
        later = Text("50 steps ahead", font_size=20).set_color(GREY_A).next_to(strip[-1], DOWN, buff=0.35)
        time_arrow = Arrow(now.get_right(), later.get_left(), buff=0.3).set_color(GREY_C)
        out_wire = Arrow(small_expert.get_bottom(), strip[0].get_top() + UP * 0.05, buff=0.12).set_color(GREY_B)
        chunk_name = Text("an action chunk: 50 time steps at once", font_size=28).set_color(ROBOT).next_to(strip, UP, buff=0.6).set_x(1.0)
        count = Integer(0, font_size=30).set_color(ROBOT).next_to(strip, UP, buff=0.18).align_to(strip, RIGHT)
        single = Square(side_length=0.17).set_stroke(GREY_B, 1).set_fill(GREY_B, 0.6)
        single_row = VGroup(single.copy().move_to(strip[0].get_center() + DOWN * 1.9))
        single_label = Text("instead of one step at a time", font_size=20).set_color(GREY_B).next_to(single_row, RIGHT, buff=0.3)
        self.play(FadeOut(VGroup(pi, inputs2, backbone, wires2, acts2, acts_label2, reads, writes, series, name, role)), ReplacementTransform(expert, small_expert), run_time=0.7)
        self.play(GrowArrow(out_wire), FadeIn(strip[0]), run_time=0.4)
        self.until("a whole sequence")
        self.add(count)
        self.play(
            LaggedStart(*[FadeIn(c, shift=RIGHT * 0.05) for c in strip[1:]], lag_ratio=0.06),
            ChangeDecimalToValue(count, 50),
            FadeIn(now), GrowArrow(time_arrow), FadeIn(later),
            run_time=max(self.time_to("here fifty") + 0.4, 1.2),
        )
        self.play(FadeIn(chunk_name, shift=UP * 0.1), run_time=0.5)
        self.until("rather than")
        self.play(FadeIn(single_row), FadeIn(single_label), run_time=0.5)
        ticks_ = max(int((self.left() - 0.2) // 0.35), 1)
        for k in range(min(ticks_, 6)):
            self.play(single_row[0].animate.shift(RIGHT * 0.215), run_time=0.3)

        ## It generates the chunk with flow matching. Start from random noise, shaped like an
        ## action chunk. A network predicts a velocity, which way to nudge the chunk, and the
        ## chunk moves a small step along it.
        title = Text("flow matching", font_size=40).to_edge(UP, buff=0.45)
        plane = RoundedRectangle(width=7.2, height=5.4, corner_radius=0.15).set_stroke(GREY_D, 1.5).set_fill(GREY_E, 0.25)
        plane.move_to(RIGHT * 2.75 + DOWN * 0.55)
        target = chunk_points(plane)
        noise = noise_points(plane, seed=3)
        dots = VGroup(*[Dot(p, radius=0.055).set_fill(GREY_B, 1) for p in noise])
        thread = always_redraw(lambda: VMobject().set_points_as_corners([d.get_center() for d in dots]).set_stroke(GREY_C, 1.2, opacity=0.6))
        plane_note = schematic_note("each of the 50 actions drawn as one point, joined in time order").next_to(plane, DOWN, buff=0.12)
        net = network(ROBOT, 1.7, 1.2).move_to(LEFT * 4.6 + DOWN * 0.6)
        net_label = Text("velocity network", font_size=20).set_color(ROBOT).next_to(net, DOWN, buff=0.15)
        sees = camera_view(1.5, 0.95, seed=2).move_to(LEFT * 4.6 + UP * 1.7)
        sees_label = Text("what the robot sees", font_size=18).set_color(GREY_A).next_to(sees, UP, buff=0.12)
        sees_wire = Arrow(sees.get_bottom(), net.get_top(), buff=0.12).set_color(GREY_B)
        net_wire = Arrow(net.get_right(), plane.get_left(), buff=0.15).set_color(GREY_B)
        noise_label = Text("random noise, shaped like a chunk", font_size=22).set_color(GREY_A).next_to(plane, UP, buff=0.15)
        self.play(FadeOut(VGroup(small_expert, out_wire, strip, now, later, time_arrow, chunk_name, count, single_row, single_label)), run_time=0.6)
        self.play(FadeIn(title, shift=DOWN * 0.15), FadeIn(plane), run_time=0.6)
        self.until("Start from")
        self.add(thread)
        self.play(LaggedStart(*[FadeIn(d, scale=0.3) for d in dots], lag_ratio=0.03), FadeIn(noise_label), FadeIn(plane_note), run_time=1.3)
        self.until("A network predicts")
        self.play(FadeIn(net, shift=RIGHT * 0.2), FadeIn(net_label), GrowArrow(net_wire), run_time=0.8)
        steps = 10

        def velocity_arrows(points, k):
            # Exact velocity toward the clean chunk from where the points are now; drawn at a
            # quarter of its length, so the direction reads without crossing the frame
            out = VGroup()
            for p, q in zip(points, target):
                v = (q - p) / max(1 - k / steps, 1e-6)
                out.add(Arrow(p, p + 0.22 * v, buff=0, thickness=1.6, tip_width_ratio=4, max_tip_length_to_length_ratio=0.35).set_color(RADIO))
            return out

        arrows = velocity_arrows(noise, 0)
        velocity_label = Text("predicted velocity: which way to nudge each point", font_size=20).set_color(RADIO).move_to(noise_label)
        self.until("predicts a velocity")
        self.play(LaggedStart(*[GrowArrow(a) for a in arrows], lag_ratio=0.01), FadeOut(noise_label), FadeIn(velocity_label), run_time=1.0)
        counter = VGroup(Text("Euler step", font_size=22).set_color(GREY_A), Integer(0, font_size=28).set_color(WHITE), Text("of 10", font_size=22).set_color(GREY_A))
        counter.arrange(RIGHT, buff=0.15).next_to(net_label, DOWN, buff=0.5)
        self.until("moves a small step")
        positions = [noise + (target - noise) * k / steps for k in range(steps + 1)]
        self.add(counter)
        self.play(
            *[d.animate.move_to(p) for d, p in zip(dots, positions[1])],
            Transform(arrows, velocity_arrows(positions[1], 1)),
            ChangeDecimalToValue(counter[1], 1),
            run_time=0.9,
        )
        self.wait(max(self.left() - 0.3, 0.1))

        ## Repeat that, here for ten simple Euler steps, and the noise flows into a sensible
        ## chunk of actions, conditioned on what the robot sees.
        each = max((self.time_to("conditioned") - 0.2) / 9, 0.32)
        for k in range(2, steps + 1):
            share = k / steps
            anims = [d.animate.move_to(p).set_fill(interpolate_color(GREY_B, ROBOT, share)) for d, p in zip(dots, positions[k])]
            if k < steps:
                anims.append(Transform(arrows, velocity_arrows(positions[k], k)))
            else:
                anims.append(FadeOut(arrows))
            self.play(*anims, ChangeDecimalToValue(counter[1], k), run_time=each)
        thread.clear_updaters()
        clean = VMobject().set_points_smoothly(list(target)).set_stroke(ROBOT, 3)
        clean_label = Text("a sensible chunk of actions", font_size=22).set_color(ROBOT).move_to(velocity_label)
        self.play(FadeOut(thread), ShowCreation(clean), FadeOut(velocity_label), FadeIn(clean_label), run_time=0.6)
        self.until("conditioned")
        self.play(FadeIn(sees), FadeIn(sees_label), GrowArrow(sees_wire), run_time=0.7)
        self.play(ShowPassingFlash(sees_wire.copy().set_color(WHITE), time_width=0.7), ShowPassingFlash(net_wire.copy().set_color(WHITE), time_width=0.7), run_time=max(self.left() - 0.2, 0.5))

        ## Training teaches the velocity field. Take a real action chunk, mix it with noise,
        ## and train the network to point from the noise toward the real chunk.
        heading2 = Text("training", font_size=40).to_edge(UP, buff=0.45)
        self.play(
            FadeOut(VGroup(sees, sees_label, sees_wire, counter, clean_label, plane_note)),
            ReplacementTransform(title, heading2),
            FadeOut(dots),
            clean.animate.set_stroke(ROBOT, 3),
            run_time=0.6,
        )
        real_dots = VGroup(*[Dot(p, radius=0.05).set_fill(ROBOT, 1) for p in target])
        x1_label = Tex(r"x_1", font_size=34).set_color(ROBOT).next_to(Point(target[-1]), UP, buff=0.2)
        x1_words = Text("a real action chunk", font_size=20).set_color(ROBOT).next_to(x1_label, LEFT, buff=0.2)
        noise2 = noise_points(plane, seed=8)
        noise_dots = VGroup(*[Dot(p, radius=0.05).set_fill(GREY_C, 1) for p in noise2])
        t_mix = 0.4
        blend = noise2 + (target - noise2) * t_mix
        blend_dots = VGroup(*[Dot(p, radius=0.06).set_fill(WHITE, 1) for p in blend])
        pairs = VGroup(*[DashedLine(p, q, dash_length=0.06).set_stroke(GREY_C, 1, opacity=0.6) for p, q in zip(noise2[::4], target[::4])])
        formula = VGroup(
            Tex(r"x_0 \sim \mathcal{N}(0, I)", font_size=30),
            Tex(r"x_t = (1-t)\,x_0 + t\,x_1", font_size=30),
            Tex(r"\text{target velocity: } x_1 - x_0", font_size=30),
            Tex(r"\text{loss} = \lVert v_\theta(x_t, t) - (x_1 - x_0) \rVert^2", font_size=30),
        ).arrange(DOWN, buff=0.28, aligned_edge=LEFT).move_to(LEFT * 4.3 + DOWN * 0.3)
        formula[0].set_color(GREY_A)
        self.play(FadeOut(VGroup(net, net_label, net_wire)), run_time=0.4)
        self.until("Take a real")
        self.play(FadeIn(real_dots), FadeIn(x1_label), FadeIn(x1_words), run_time=0.7)
        self.until("mix it with noise")
        self.play(FadeIn(noise_dots, lag_ratio=0.02), FadeIn(formula[0]), run_time=0.7)
        self.play(ShowCreation(pairs), FadeIn(blend_dots), FadeIn(formula[1]), run_time=0.8)
        # One point, up close: target arrow versus the network's guess
        i = int(np.argmax([np.linalg.norm(q - p) for p, q in zip(noise2[10:40], target[10:40])])) + 10
        anchor = blend[i]
        focus = VGroup(noise_dots[i], blend_dots[i], real_dots[i])
        rest = [m for k, m in enumerate(noise_dots) if k != i] + [m for k, m in enumerate(blend_dots) if k != i]
        names = VGroup(
            Tex(r"x_0", font_size=30).set_color(GREY_A).next_to(noise_dots[i], DOWN, buff=0.12),
            Tex(r"x_t", font_size=30).set_color(WHITE).next_to(blend_dots[i], LEFT, buff=0.15),
        )
        path_i = DashedLine(noise2[i], target[i], dash_length=0.08).set_stroke(GREY_B, 2)
        true_v = (target[i] - noise2[i]) * 0.5
        guess_v = rotate_vector(true_v, 0.35) * 0.85
        ring = Circle(radius=0.16).set_stroke(WHITE, 2).move_to(anchor)
        target_arrow = Arrow(anchor, anchor + true_v, buff=0, thickness=3).set_color(ROBOT)
        guess_arrow = Arrow(anchor, anchor + guess_v, buff=0, thickness=3).set_color(RADIO)
        miss = Line(anchor + guess_v, anchor + true_v).set_stroke(FAIL, 3)
        tags = VGroup(
            Tex(r"x_1 - x_0", font_size=28).set_color(ROBOT).next_to(anchor + true_v, RIGHT, buff=0.12),
            Text("network's guess", font_size=18).set_color(RADIO).next_to(anchor + guess_v, UP, buff=0.12),
        )
        self.play(*[m.animate.set_opacity(0.25) for m in rest], pairs.animate.set_stroke(opacity=0.15), *[d.animate.scale(1.6) for d in focus], ShowCreation(path_i), FadeIn(names), run_time=0.6)
        self.until("train the network")
        self.play(ShowCreation(ring), FadeIn(formula[2]), GrowArrow(target_arrow), FadeIn(tags[0]), run_time=0.8)
        self.play(GrowArrow(guess_arrow), FadeIn(tags[1]), run_time=0.6)
        self.play(ShowCreation(miss), FadeIn(formula[3]), run_time=0.6)
        self.play(Transform(guess_arrow, target_arrow.copy().set_color(RADIO)), FadeOut(miss), run_time=max(self.left() - 0.2, 0.6))

        ## SwarmVLA keeps all of this. What it adds is the swarm part: what each robot knows
        ## about its partners, and how it uses that.
        self.play(FadeOut(VGroup(heading2, plane, clean, real_dots, x1_label, x1_words, noise_dots, blend_dots, pairs, formula, ring, target_arrow, guess_arrow, tags, names, path_i)), run_time=0.6)
        backbone.move_to(LEFT * 1.4 + UP * 0.6)
        expert = block("action expert", ROBOT, width=2.4, height=1.5, font_size=22, sub="flow matching")
        expert.move_to(RIGHT * 2.0 + UP * 0.6)
        inputs3 = inputs2.copy().move_to(LEFT * 5.0 + UP * 0.6)
        acts3 = cells(12, ROBOT, side=0.2, buff=0.04, direction=DOWN).move_to(RIGHT * 4.9 + UP * 0.6)
        wires3 = VGroup(
            Arrow(inputs3.get_right(), backbone.get_left(), buff=0.15),
            Arrow(backbone.get_right(), expert.get_left(), buff=0.12),
            Arrow(expert.get_right(), acts3.get_left(), buff=0.2),
        ).set_color(GREY_B)
        kept = Text("kept from π0.5", font_size=20).set_color(GREY_A).next_to(VGroup(backbone, expert), UP, buff=0.35)
        slot = RoundedRectangle(width=4.6, height=1.25, corner_radius=0.15).set_stroke(RADIO, 2.5).set_fill(RADIO, 0.06)
        slot.move_to(DOWN * 2.1 + RIGHT * 0.3)
        slot_title = Text("partners?", font_size=30).set_color(RADIO).move_to(slot.get_center() + UP * 0.22)
        slot_sub = Text("what each robot knows about them, and how it uses that", font_size=18).set_color(GREY_A).move_to(slot.get_center() + DOWN * 0.3)
        plugs = VGroup(
            Arrow(slot.get_top() + LEFT * 1.2, backbone.get_bottom(), buff=0.1),
            Arrow(slot.get_top() + RIGHT * 1.4, expert.get_bottom(), buff=0.1),
        ).set_color(RADIO)
        added = Text("what SwarmVLA adds", font_size=20).set_color(RADIO).next_to(slot, LEFT, buff=0.3)
        self.play(FadeIn(VGroup(inputs3, backbone, expert, acts3, wires3)), FadeIn(kept), run_time=0.9)
        self.until("What it adds")
        self.play(ShowCreation(slot), FadeIn(added), run_time=0.8)
        self.until("what each robot")
        self.play(FadeIn(slot_title, scale=1.1), FadeIn(slot_sub), GrowArrow(plugs[0]), GrowArrow(plugs[1]), run_time=0.8)
        self.play(Indicate(slot_title, color=RADIO, scale_factor=1.1), run_time=max(self.left() - 0.2, 0.6))


class tokens(Narrated, InteractiveScene, Scene2D):
    def construct(self):
        ## At deployment, each robot runs a small program called the Packetizer. It turns
        ## current sensor readings, and received messages, into Swarm Interaction Tokens, or
        ## SITs, one for each neighbour.
        me = Bot(x=-5.4, floor=-2.3, letter="A", h=2.5)
        me.freeze()
        me_label = Text("robot i", font_size=22).set_color(ROBOT).next_to(me.mob, DOWN, buff=0.2)
        sensors = VGroup(icon_camera(), icon_ir(), icon_uwb()).arrange(RIGHT, buff=0.25)
        sensors_box = VGroup(SurroundingRectangle(sensors, buff=0.18).round_corners(0.12).set_stroke(GREY_B, 1.5), sensors)
        sensors_label = Text("sensor readings now", font_size=18).set_color(GREY_A).next_to(sensors_box, UP, buff=0.12)
        sensing = VGroup(sensors_box, sensors_label).move_to(LEFT * 2.5 + UP * 1.2)
        inbox = VGroup(*[envelope(0.42) for _ in range(3)]).arrange(RIGHT, buff=0.12)
        inbox_box = VGroup(SurroundingRectangle(inbox, buff=0.18).round_corners(0.12).set_stroke(RADIO, 1.5), inbox)
        inbox_label = Text("received messages", font_size=18).set_color(RADIO).next_to(inbox_box, DOWN, buff=0.12)
        inboxing = VGroup(inbox_box, inbox_label).move_to(LEFT * 2.5 + DOWN * 0.9)
        packetizer = block("Packetizer", ROBOT, width=2.4, height=1.1, font_size=26).move_to(RIGHT * 0.7 + UP * 0.15)
        feeds = VGroup(
            Arrow(sensors_box.get_right(), packetizer.get_left() + UP * 0.25, buff=0.15),
            Arrow(inbox_box.get_right(), packetizer.get_left() + DOWN * 0.25, buff=0.15),
        ).set_color(GREY_B)
        chips = VGroup(sit_chip("j"), sit_chip("k")).arrange(DOWN, buff=1.0).move_to(RIGHT * 3.6 + UP * 0.15)
        outs = VGroup(*[Arrow(packetizer.get_right(), c.get_left(), buff=0.15) for c in chips]).set_color(ROBOT)
        others = VGroup(robot("B", h=1.15), robot("C", h=1.15))
        others[0].move_to(RIGHT * 5.9 + UP * 1.0)
        others[1].move_to(RIGHT * 5.9 + DOWN * 1.6)
        about = VGroup(*[DashedLine(c.get_right(), o.get_left(), dash_length=0.07).set_stroke(GREY_B, 1.5) for c, o in zip(chips, others)])
        names = VGroup(
            Text("neighbour j", font_size=18).set_color(AGENT_B).next_to(others[0], DOWN, buff=0.1),
            Text("neighbour k", font_size=18).set_color(AGENT_C).next_to(others[1], DOWN, buff=0.1),
        )
        sit_name = Text("Swarm Interaction Tokens (SITs)", font_size=24).set_color(ROBOT).next_to(chips, UP, buff=0.4).shift(RIGHT * 0.6)
        self.play(FadeIn(me.mob, shift=UP * 0.2), FadeIn(me_label), run_time=0.7)
        hold_until(self, "the Packetizer", me.mob, scale=1.04)
        self.play(FadeIn(packetizer, scale=0.9), run_time=0.6)
        self.until("current sensor")
        self.play(FadeIn(sensing, shift=RIGHT * 0.2), GrowArrow(feeds[0]), run_time=0.7)
        self.until("received messages")
        self.play(FadeIn(inboxing, shift=RIGHT * 0.2), GrowArrow(feeds[1]), run_time=0.7)
        self.until("Swarm Interaction")
        self.play(LaggedStart(*[AnimationGroup(GrowArrow(a), FadeIn(c, shift=RIGHT * 0.2)) for a, c in zip(outs, chips)], lag_ratio=0.3), FadeIn(sit_name), run_time=1.0)
        self.until("one for each")
        self.play(FadeIn(others, lag_ratio=0.3), ShowCreation(about), FadeIn(names), run_time=max(self.left() - 0.2, 0.7))

        ## A token for robot i about neighbour j combines five fields. r: relative geometry
        ## and distance. s: shared-object information and contact states. u: how uncertain
        ## that relation is.
        terms = [r"r^t_{ij}", r"s^t_{ij}", r"u^t_{ij}", r"q^t_{ij}", r"\Delta t^t_{ij}", r"v^t_{ij}"]
        formula = Tex(
            r"c^t_{ij} = \phi_{\text{SIT}}\big(\, r^t_{ij},\ s^t_{ij},\ u^t_{ij},\ q^t_{ij},\ \Delta t^t_{ij}\ ;\ v^t_{ij} \,\big)",
            isolate=terms, font_size=46,
        ).move_to(UP * 2.75)
        parts = [formula.select_part(t) for t in terms]
        rows_info = [
            (icon_geometry(), "relative geometry and distance"),
            (icon_contact(), "shared-object information and contact states"),
            (icon_uncertain(), "how uncertain the relation is"),
            (icon_signal(), "quality of the communication link"),
            (icon_clock(), "how old the neighbour's information is"),
            (icon_bits(), "mask: which fields are actually available"),
        ]
        rows = VGroup()
        for term, (icon, words) in zip(terms, rows_info):
            symbol = Tex(term, font_size=40)
            row = VGroup(symbol, icon, Text(words, font_size=22))
            rows.add(row)
        for row in rows:
            row[0].move_to([-4.6, 0, 0])
            row[1].move_to([-3.3, 0, 0])
            row[2].move_to([-2.5, 0, 0], aligned_edge=LEFT)
        for k, row in enumerate(rows):
            row.shift(UP * (1.45 - 0.72 * k))
        rows[5].shift(DOWN * 0.12)
        colours = [ROBOT, OBJ, GREY_A, RADIO, RADIO, WHITE]
        for row, colour in zip(rows, colours):
            row[0].set_color(colour)
        self.play(FadeOut(VGroup(me.mob, me_label, sensing, inboxing, feeds, packetizer, outs, chips[1], others, about, names, sit_name)), chips[0].animate.scale(1.25).move_to(UP * 2.75 + LEFT * 4.6), run_time=0.8)
        formula.set_opacity(0.25)
        lhs = VGroup(*[m for m in formula if all(m not in p for p in parts)])
        self.play(FadeOut(chips[0], scale=0.6), FadeIn(formula), run_time=0.7)
        self.play(lhs.animate.set_opacity(1), run_time=0.4)
        self.until("five fields")
        self.play(LaggedStart(*[Indicate(p, color=WHITE, scale_factor=1.15) for p in parts[:5]], lag_ratio=0.15), run_time=0.9)
        for k, cue in enumerate(("r: relative", "s: shared", "u: how uncertain")):
            if k:
                hold_until(self, cue, rows[k - 1][1], scale=1.2)
            self.until(cue)
            self.play(parts[k].animate.set_opacity(1).set_color(colours[k]), TransformFromCopy(parts[k], rows[k][0]), FadeIn(rows[k][1:], shift=RIGHT * 0.15), run_time=0.6)
        self.play(rows[2][1].animate.scale(1.2), rate_func=there_and_back, run_time=max(self.left() - 0.3, 0.3))

        ## q: the quality of the communication link. And delta t: how old the neighbour's
        ## information is. Plus a mask, v, that says which fields are actually available.
        for k, cue in ((3, "q: the quality"), (4, "delta t"), (5, "a mask")):
            if k > 3:
                hold_until(self, cue, rows[k - 1][1], scale=1.2)
            self.until(cue)
            self.play(parts[k].animate.set_opacity(1).set_color(colours[k]), TransformFromCopy(parts[k], rows[k][0]), FadeIn(rows[k][1:], shift=RIGHT * 0.15), run_time=0.6)
        bits = rows[5][1]
        self.play(LaggedStart(*[Indicate(b, color=WHITE, scale_factor=1.3) for b in bits[0]], lag_ratio=0.2), run_time=max(self.left() - 0.2, 0.6))

        ## Geometry is expressed in the receiving robot's own frame, the way it would see it.
        stage = RoundedRectangle(width=7.6, height=4.6, corner_radius=0.15).set_stroke(GREY_D, 1.5).set_fill(GREY_E, 0.2)
        stage.move_to(RIGHT * 2.4 + DOWN * 0.95)
        heading = 0.55
        me_top = bot_top("A", 0.75, heading).move_to(stage.get_center() + LEFT * 2.0 + DOWN * 0.9)
        you_top = bot_top("B", 0.75, -2.2).move_to(stage.get_center() + RIGHT * 1.8 + UP * 0.6)
        o = me_top[0].get_center()
        fwd, side = direction(heading), direction(heading + PI / 2)
        axes_i = VGroup(
            Arrow(o, o + fwd * 2.0, buff=0, thickness=2.5).set_color(ROBOT),
            Arrow(o, o + side * 1.6, buff=0, thickness=2.5).set_color(ROBOT),
        )
        axis_names = VGroup(
            Text("forward", font_size=16).set_color(ROBOT).next_to(o + fwd * 2.0, UP, buff=0.08),
            Text("left", font_size=16).set_color(ROBOT).next_to(o + side * 1.6, LEFT, buff=0.08),
        )
        p = you_top[0].get_center()
        along, across = np.dot(p - o, fwd), np.dot(p - o, side)
        drops = VGroup(
            DashedLine(p, o + fwd * along, dash_length=0.07),
            DashedLine(p, o + side * across, dash_length=0.07),
        ).set_stroke(GREY_A, 1.5)
        reach = Line(o, p).set_stroke(ROBOT, 3)
        reads = Tex(r"r^t_{ij}\ \text{in i's own frame}", font_size=28).set_color(ROBOT).next_to(stage, UP, buff=0.12).align_to(stage, RIGHT)
        world = VGroup(Arrow(ORIGIN, RIGHT * 0.6, buff=0, thickness=1.5), Arrow(ORIGIN, UP * 0.6, buff=0, thickness=1.5)).set_color(GREY_C)
        world.move_to(stage.get_corner(DL) + np.array([0.5, 0.5, 0]))
        world_name = Text("not the room's axes", font_size=14).set_color(GREY_C).next_to(world, RIGHT, buff=0.1).shift(DOWN * 0.15)
        self.play(rows.animate.scale(0.7).to_edge(LEFT, buff=0.35).shift(DOWN * 0.4), FadeIn(stage), run_time=0.7)
        self.play(FadeIn(me_top), FadeIn(you_top), FadeIn(world), FadeIn(world_name), run_time=0.5)
        self.until("own frame")
        self.play(GrowArrow(axes_i[0]), GrowArrow(axes_i[1]), FadeIn(axis_names), Indicate(rows[0][0], color=ROBOT), run_time=0.7)
        self.play(ShowCreation(reach), ShowCreation(drops), FadeIn(reads), run_time=max(self.left() - 0.2, 0.6))

        ## The mask matters. A missing field isn't filled with zero, because zero could be a
        ## real value, like zero distance. The token says explicitly: unknown.
        self.play(FadeOut(VGroup(stage, me_top, you_top, axes_i, axis_names, drops, reach, reads, world, world_name)), rows.animate.set_opacity(0.35), run_time=0.6)
        bad = field_card(r"\text{distance} = 0", "missing, filled with zero", FAIL).move_to(RIGHT * 0.2 + UP * 0.3)
        good = field_card(r"\text{distance} = ?\quad v = 0", "explicitly: unknown", ROBOT).move_to(RIGHT * 4.3 + UP * 0.3)
        touching = VGroup(robot("A", h=0.9), robot("B", h=0.9)).arrange(RIGHT, buff=-0.02).next_to(bad, DOWN, buff=0.35)
        touching_label = Text("or really touching?", font_size=18).set_color(FAIL).next_to(touching, DOWN, buff=0.1)
        cross = Cross(bad[0], stroke_width=[0, 5, 0]).set_stroke(FAIL)
        self.until("A missing field")
        self.play(FadeIn(bad, shift=UP * 0.15), run_time=0.6)
        self.until("zero could be")
        self.play(FadeIn(touching, shift=UP * 0.1), FadeIn(touching_label), run_time=0.7)
        self.play(ShowCreation(cross), run_time=0.4)
        self.until("The token says")
        self.play(FadeIn(good, shift=UP * 0.15), rows[5].animate.set_opacity(1), run_time=0.7)
        self.play(Indicate(good, color=ROBOT, scale_factor=1.05), run_time=max(self.left() - 0.2, 0.5))

        ## Online, ultra-wideband provides distances and link status. Cameras and infrared
        ## give relative geometry, shared objects and contact. And the robot's own history
        ## provides context over time.
        self.play(FadeOut(VGroup(bad, good, touching, touching_label, cross, rows)), formula.animate.set_opacity(1).move_to(UP * 2.4), run_time=0.7)
        for part, colour in zip(parts, colours):
            part.set_color(colour)
        sources = VGroup(
            labelled(icon_uwb(1.3), "ultra-wideband: distances, link status"),
            labelled(VGroup(icon_camera(1.2), icon_ir(1.2)).arrange(RIGHT, buff=0.2), "cameras and infrared"),
            labelled(icon_history(1.2), "own history: context over time"),
        )
        sources[0].move_to(RIGHT * 2.6 + DOWN * 1.6)
        sources[1].move_to(LEFT * 1.3 + DOWN * 1.6)
        sources[2].move_to(LEFT * 4.9 + DOWN * 0.2)
        r_part, s_part, q_part = parts[0], parts[1], parts[3]

        def wire(src, dst, colour):
            return Arrow(src.get_top(), dst.get_bottom(), buff=0.15, thickness=2).set_color(colour)

        uwb_wires = VGroup(wire(sources[0], r_part, RADIO), wire(sources[0], q_part, RADIO))
        cam_wires = VGroup(wire(sources[1], r_part, ROBOT), wire(sources[1], s_part, OBJ))
        hist_wire = Arrow(sources[2].get_top(), formula.get_corner(DL) + RIGHT * 0.4, buff=0.15, thickness=2).set_color(GREY_B)
        self.until("ultra-wideband")
        self.play(FadeIn(sources[0], shift=UP * 0.2), run_time=0.5)
        self.play(GrowArrow(uwb_wires[0]), GrowArrow(uwb_wires[1]), Indicate(r_part), Indicate(q_part), run_time=0.8)
        hold_until(self, "Cameras and infrared", sources[0][0], scale=1.15)
        self.play(FadeIn(sources[1], shift=UP * 0.2), run_time=0.5)
        self.play(GrowArrow(cam_wires[0]), GrowArrow(cam_wires[1]), Indicate(r_part), Indicate(s_part), run_time=0.8)
        hold_until(self, "own history", sources[1][0], scale=1.12)
        self.play(FadeIn(sources[2], shift=UP * 0.2), run_time=0.6)
        self.play(GrowArrow(hist_wire), Indicate(formula, color=WHITE, scale_factor=1.03), run_time=max(self.left() - 0.2, 0.6))

        ## These are exactly the observable fields of the SIP: the ones that survive the trip
        ## from training to deployment.
        packet = sip_packet().move_to(DOWN * 1.3)
        observable = packet[2][0]
        deploy = Text("at deployment", font_size=22).set_color(ROBOT)
        self.play(FadeOut(VGroup(sources, uwb_wires, cam_wires, hist_wire)), run_time=0.5)
        self.until("observable fields")
        self.play(FadeIn(packet, shift=UP * 0.2), run_time=0.7)
        self.play(Indicate(observable, color=ROBOT, scale_factor=1.05), packet[2][1:].animate.set_opacity(0.3), run_time=0.6)
        target = SurroundingRectangle(VGroup(*parts), buff=0.15).round_corners(0.1).set_stroke(ROBOT, 2)
        deploy.next_to(target, DOWN, buff=0.2).align_to(target, RIGHT)
        self.until("survive the trip")
        self.play(TransformFromCopy(observable[0], target), FadeIn(deploy, shift=UP * 0.1), run_time=max(self.left() - 0.2, 0.8))


class messages(Narrated, InteractiveScene, Scene2D):
    def construct(self):
        ## Robots also talk. Each robot's vision-language module combines its own features,
        ## its tokens, and its interaction history into a Coordination Token, and broadcasts
        ## a compressed version: a hundred and twenty-eight numbers.
        me = robot("A", h=2.2).move_to(LEFT * 5.6 + DOWN * 1.2)
        others = VGroup(robot("B", h=1.4), robot("C", h=1.4)).arrange(DOWN, buff=0.9).move_to(RIGHT * 5.9 + DOWN * 0.4)
        module = block("vision-language module", ROBOT, width=3.0, height=1.0, font_size=22).move_to(LEFT * 1.9 + UP * 1.9)
        feeds_in = VGroup(
            labelled(cells(6, ROBOT, side=0.16, opacity=0.5), "own features", 16),
            labelled(VGroup(sit_chip("j", 1.1).scale(0.6), sit_chip("k", 1.1).scale(0.6)).arrange(RIGHT, buff=0.1), "its tokens", 16),
            labelled(icon_history(0.9), "interaction history", 16),
        ).arrange(RIGHT, buff=0.45).next_to(module, UP, buff=0.35)
        feed_wires = VGroup(*[Arrow(f.get_bottom(), module.get_top(), buff=0.08, thickness=1.6) for f in feeds_in]).set_color(GREY_B)
        coord = cells(24, ROBOT, side=0.14, buff=0.025, opacity=0.8)
        coord_label = Text("Coordination Token", font_size=22).set_color(ROBOT)
        coord_group = VGroup(coord, coord_label).arrange(DOWN, buff=0.12).move_to(LEFT * 1.9 + UP * 0.1)
        squeeze = Arrow(coord_group.get_bottom(), coord_group.get_bottom() + DOWN * 0.75, buff=0.1).set_color(GREY_B)
        squeeze_label = Text("compress", font_size=16).set_color(GREY_B).next_to(squeeze, RIGHT, buff=0.1)
        message = cells(12, RADIO, side=0.14, buff=0.025, opacity=0.8)
        message_label = Text("message: 128 numbers", font_size=22).set_color(RADIO)
        message_group = VGroup(message, message_label).arrange(DOWN, buff=0.12).next_to(squeeze, DOWN, buff=0.1)
        down_wire = Arrow(module.get_bottom(), coord_group.get_top(), buff=0.08).set_color(GREY_B)
        self.play(FadeIn(me, shift=UP * 0.2), FadeIn(others, lag_ratio=0.3), run_time=0.8)
        self.until("vision-language module")
        self.play(FadeIn(module, scale=0.95), run_time=0.6)
        for k, cue in enumerate(("own features", "its tokens", "interaction history")):
            self.until(cue)
            self.play(FadeIn(feeds_in[k], shift=DOWN * 0.15), GrowArrow(feed_wires[k]), run_time=0.5)
        self.until("Coordination Token")
        self.play(GrowArrow(down_wire), FadeIn(coord, lag_ratio=0.05), FadeIn(coord_label), run_time=0.8)
        self.until("broadcasts")
        self.play(GrowArrow(squeeze), FadeIn(squeeze_label), TransformFromCopy(coord, message), run_time=0.8)
        self.until("a hundred")
        self.play(FadeIn(message_label, shift=UP * 0.1), run_time=0.5)
        rings = VGroup(*[Circle(radius=0.2).set_stroke(RADIO, 3).move_to(message.get_center()) for _ in range(3)])
        rays = VGroup(*[radio_link(message.get_right() + RIGHT * 0.1, o.get_left(), opacity=0.8) for o in others])
        self.play(ShowCreation(rays), run_time=0.4)
        for k in range(max(int((self.left() - 0.2) // 0.8), 1)):
            pulses = VGroup(*[envelope(0.3).move_to(message.get_right()) for _ in others])
            self.play(
                *[MoveAlongPath(e, Line(message.get_right(), o.get_left())) for e, o in zip(pulses, others)],
                rings[k % 3].animate.scale(6).set_stroke(opacity=0),
                run_time=0.8,
            )
            self.remove(pulses)

        ## Messages arrive late, or noisy, or not at all. So the receiver weighs each
        ## neighbour's message by how much to trust it.
        self.remove(rings)
        self.play(FadeOut(VGroup(me, others, module, feeds_in, feed_wires, coord_group, squeeze, squeeze_label, message_group, down_wire, rays)), run_time=0.6)
        receiver = robot("A", h=2.2).move_to(RIGHT * 3.6 + DOWN * 0.6)
        receiver_label = Text("receiver, robot i", font_size=20).set_color(ROBOT).next_to(receiver, DOWN, buff=0.15)
        senders = VGroup(robot("B", h=1.5), robot("C", h=1.5)).arrange(DOWN, buff=1.0).move_to(LEFT * 5.2 + DOWN * 0.3)
        inbox_at = receiver.get_left() + UP * 0.2
        lanes = VGroup(*[radio_link(s.get_right(), inbox_at, opacity=0.6) for s in senders])
        self.play(FadeIn(receiver), FadeIn(receiver_label), FadeIn(senders), ShowCreation(lanes), run_time=0.7)
        notes = VGroup()

        def send(lane, duration, tag, colour, fate=None):
            e = envelope(0.34)
            path = Line(lane.get_start(), lane.get_end())
            if fate == "lost":
                cut = path.point_from_proportion(0.5)
                self.play(MoveAlongPath(e, Line(path.get_start(), cut)), run_time=duration * 0.5, rate_func=linear)
                cross = Cross(e, stroke_width=[0, 4, 0]).set_stroke(FAIL)
                self.play(ShowCreation(cross), e.animate.set_opacity(0.2), run_time=0.3)
                note = Text(tag, font_size=20).set_color(colour).next_to(cut, UP, buff=0.25)
                self.play(FadeIn(note), FadeOut(VGroup(e, cross)), run_time=0.3)
                notes.add(note)
                return
            if fate == "noisy":
                e.add_updater(lambda m, dt: m.shift(np.random.uniform(-0.05, 0.05, 3) * np.array([1, 1, 0])))
            self.play(MoveAlongPath(e, path), run_time=duration, rate_func=linear)
            e.clear_updaters()
            note = Text(tag, font_size=20).set_color(colour).next_to(path.point_from_proportion(0.5), UP, buff=0.25)
            self.play(FadeIn(note), FadeOut(e), run_time=0.3)
            notes.add(note)

        self.until("arrive late")
        send(lanes[0], 1.3, "late", RADIO)
        self.until("or noisy")
        send(lanes[1], 0.6, "noisy", RADIO, "noisy")
        self.until("not at all")
        send(lanes[0], 0.8, "lost", FAIL, "lost")
        notes[2].shift(DOWN * 0.55)
        weights = VGroup()
        for s, level in zip(senders, (0.45, 0.75)):
            frame = Rectangle(width=0.25, height=1.0).set_stroke(GREY_B, 1.5)
            fill = Rectangle(width=0.25, height=level).set_stroke(width=0).set_fill(RADIO, 0.9).align_to(frame, DOWN)
            weights.add(VGroup(frame, fill))
        weights.arrange(RIGHT, buff=0.5).next_to(receiver, UP, buff=0.45)
        weight_names = VGroup(Tex(r"\gamma_{ij}", font_size=26), Tex(r"\gamma_{ik}", font_size=26))
        for w, n in zip(weights, weight_names):
            n.set_color(RADIO).next_to(w, DOWN, buff=0.08)
        trust = Text("how much to trust each neighbour", font_size=20).set_color(RADIO).next_to(weights, UP, buff=0.2)
        self.until("weighs")
        self.play(FadeIn(VGroup(*[w[0] for w in weights])), FadeIn(weight_names), *[GrowFromEdge(w[1], DOWN) for w in weights], run_time=0.8)
        self.play(FadeIn(trust, shift=UP * 0.1), run_time=max(self.left() - 0.2, 0.5))

        ## The weight, gamma, is an exponential decay, e to the minus lambda u times the
        ## uncertainty, minus lambda t times the message's age, multiplied by a sigmoid of
        ## the link quality minus a threshold, q zero.
        pieces = [
            r"\gamma^t_{ij}\ =\ ",
            r"\mathrm{exp}(",
            r"-\lambda_u\, u^t_{ij}",
            r"\,-\,\lambda_t\, \Delta t^t_{ij}",
            r"\,)",
            r"\,\cdot\,\mathrm{sigmoid}(\lambda_q\,(q^t_{ij}",
            r"\,-\,q_0))",
        ]
        gamma = Tex(" ".join(pieces), isolate=pieces, font_size=46).move_to(UP * 1.6)
        bits_ = [gamma.select_part(p) for p in pieces]
        under = VGroup(
            Text("uncertainty", font_size=20).set_color(GREY_A).next_to(bits_[2], DOWN, buff=0.35),
            Text("message age", font_size=20).set_color(GREY_A).next_to(bits_[3], DOWN, buff=0.35),
            Text("link quality, against a threshold", font_size=20).set_color(GREY_A).next_to(VGroup(bits_[5], bits_[6]), DOWN, buff=0.35),
        )
        decay = Text("exponential decay", font_size=20).set_color(RADIO).next_to(VGroup(bits_[1], bits_[4]), UP, buff=0.3)
        self.play(FadeOut(VGroup(senders, lanes, notes, receiver, receiver_label, trust, weights[0][0], weights[1][0])), *[FadeOut(w[1]) for w in weights], ReplacementTransform(weight_names[0], bits_[0]), FadeOut(weight_names[1]), run_time=0.8)
        self.until("exponential decay")
        self.play(FadeIn(bits_[1]), FadeIn(bits_[4]), FadeIn(decay, shift=DOWN * 0.1), run_time=0.6)
        self.until("minus lambda u")
        self.play(FadeIn(bits_[2], shift=UP * 0.1), run_time=0.5)
        self.play(FadeIn(under[0]), run_time=0.4)
        self.until("minus lambda t")
        self.play(FadeIn(bits_[3], shift=UP * 0.1), run_time=0.5)
        self.play(FadeIn(under[1]), run_time=0.4)
        self.until("multiplied by")
        self.play(FadeIn(bits_[5], shift=UP * 0.1), run_time=0.6)
        self.until("minus a threshold")
        self.play(FadeIn(bits_[6], shift=UP * 0.1), FadeIn(under[2]), run_time=0.6)
        self.wait(max(self.left() - 0.3, 0.1))

        ## Read it as three dials. More uncertainty, less weight. An older message, less
        ## weight. And a link below the quality threshold is switched off smoothly, not
        ## abruptly.
        lam_u, lam_t, lam_q, q0 = 1.3, 1.1, 9.0, 0.45
        u, age, q = ValueTracker(0.1), ValueTracker(0.1), ValueTracker(0.9)

        def weight():
            return np.exp(-lam_u * u.get_value() - lam_t * age.get_value()) / (1 + np.exp(-lam_q * (q.get_value() - q0)))

        self.play(FadeOut(VGroup(under, decay)), gamma.animate.scale(0.8).move_to(UP * 3.0), run_time=0.7)
        sliders = VGroup()
        specs = ((u, r"u^t_{ij}", "uncertainty", (0, 1.6)), (age, r"\Delta t^t_{ij}", "message age", (0, 1.6)), (q, r"q^t_{ij}", "link quality", (0, 1)))
        for k, (tracker, tex, words, (lo, hi)) in enumerate(specs):
            track = Line(LEFT * 1.3, RIGHT * 1.3).set_stroke(GREY_C, 4)
            name = Tex(tex, font_size=32).next_to(track, LEFT, buff=0.35)
            caption = Text(words, font_size=16).set_color(GREY_B).next_to(track, DOWN, buff=0.15)
            group = VGroup(track, name, caption).move_to(LEFT * 4.0 + UP * (1.2 - 1.3 * k))
            knob = always_redraw(lambda t=track, tr=tracker, lo=lo, hi=hi: Circle(radius=0.12).set_fill(WHITE, 1).set_stroke(BLACK, 2).move_to(t.point_from_proportion((tr.get_value() - lo) / (hi - lo))))
            group.add(knob)
            sliders.add(group)
        sliders[2][1].set_color(RADIO)
        gauge_frame = Rectangle(width=0.6, height=3.2).set_stroke(GREY_B, 2).move_to(LEFT * 0.4 + DOWN * 0.1)
        gauge_fill = always_redraw(lambda: Rectangle(width=0.6, height=max(3.2 * weight(), 0.001)).set_stroke(width=0).set_fill(RADIO, 0.9).align_to(gauge_frame, DOWN).set_x(gauge_frame.get_x()))
        gauge_name = Tex(r"\gamma", font_size=40).set_color(RADIO).next_to(gauge_frame, UP, buff=0.15)
        gauge_ends = VGroup(Text("1", font_size=16).set_color(GREY_B).next_to(gauge_frame.get_corner(UR), RIGHT, buff=0.1), Text("0", font_size=16).set_color(GREY_B).next_to(gauge_frame.get_corner(DR), RIGHT, buff=0.1))
        axes = Axes(x_range=(0, 1, 0.5), y_range=(0, 1, 1), width=4.2, height=2.6, axis_config=dict(include_tip=False, stroke_color=GREY_C, tick_size=0.03))
        axes.move_to(RIGHT * 4.0 + DOWN * 0.3)
        smooth = axes.get_graph(lambda x: 1 / (1 + np.exp(-lam_q * (x - q0))), x_range=(0, 1, 0.01)).set_stroke(RADIO, 3)
        step = VMobject().set_points_as_corners([axes.c2p(0, 0), axes.c2p(q0, 0), axes.c2p(q0, 1), axes.c2p(1, 1)])
        step = DashedVMobject(step, num_dashes=40).set_stroke(GREY_B, 2)
        q0_mark = DashedLine(axes.c2p(q0, 0), axes.c2p(q0, 1.05), dash_length=0.06).set_stroke(GREY_A, 1.5)
        q0_name = Tex(r"q_0", font_size=28).next_to(axes.c2p(q0, 0), DOWN, buff=0.15)
        x_name = Text("link quality q", font_size=18).set_color(GREY_B).next_to(axes, DOWN, buff=0.45).shift(RIGHT * 0.9)
        y_name = Text("sigmoid factor", font_size=18).set_color(GREY_B).next_to(axes, UP, buff=0.12)
        rider = always_redraw(lambda: Dot(axes.c2p(q.get_value(), 1 / (1 + np.exp(-lam_q * (q.get_value() - q0)))), radius=0.09).set_fill(WHITE, 1))
        step_name = Text("abrupt cut-off", font_size=16).set_color(GREY_B).next_to(axes.c2p(q0, 0.7), LEFT, buff=0.15)
        smooth_name = Text("smooth", font_size=18).set_color(RADIO).next_to(axes.c2p(0.8, 0.95), DOWN, buff=0.25)
        self.play(FadeIn(sliders, lag_ratio=0.2), FadeIn(gauge_frame), FadeIn(gauge_name), FadeIn(gauge_ends), run_time=0.8)
        self.add(gauge_fill)
        self.until("More uncertainty")
        self.play(u.animate.set_value(1.3), Indicate(sliders[0][1]), run_time=1.0)
        self.play(u.animate.set_value(0.1), run_time=0.5)
        self.until("An older")
        self.play(age.animate.set_value(1.3), Indicate(sliders[1][1]), run_time=1.0)
        self.play(age.animate.set_value(0.1), run_time=0.5)
        self.until("And a link")
        self.play(FadeIn(axes), ShowCreation(smooth), FadeIn(q0_mark), FadeIn(q0_name), FadeIn(x_name), FadeIn(y_name), run_time=0.7)
        self.add(rider)
        self.play(q.animate.set_value(0.1), run_time=max(self.time_to("not abruptly") - 0.1, 1.2), rate_func=linear)
        self.play(ShowCreation(step), FadeIn(step_name), FadeIn(smooth_name), run_time=max(self.left() - 0.2, 0.6))

        ## Quality-Gated Set Attention then combines the neighbours. Each message is joined
        ## with its token, attention is computed over the set of neighbours, and the gamma
        ## weights scale each one's influence.
        for m in (gauge_fill, rider, *[s[-1] for s in sliders]):
            m.clear_updaters()
        self.play(FadeOut(VGroup(gamma, sliders, gauge_frame, gauge_fill, gauge_name, gauge_ends, axes, smooth, step, q0_mark, q0_name, x_name, y_name, rider, step_name, smooth_name)), run_time=0.6)
        title = Text("Quality-Gated Set Attention", font_size=36).to_edge(UP, buff=0.45)
        rows = VGroup(neighbour_row("B", "j"), neighbour_row("C", "k")).arrange(DOWN, buff=0.9).move_to(LEFT * 4.1 + DOWN * 0.2)
        attn = block("set attention", RADIO, width=2.4, height=1.6, font_size=24, sub="2 layers").move_to(RIGHT * 1.2 + DOWN * 0.2)
        out = neighbor_token().move_to(RIGHT * 4.9 + DOWN * 0.2)
        out_wire = Arrow(attn.get_right(), out.get_left(), buff=0.15).set_color(GREY_B)
        gates = VGroup()
        for row, level in zip(rows, (0.8, 0.45)):
            gates.add(gamma_gauge(level).next_to(row, RIGHT, buff=0.3))
        links = VGroup(*[attention_link(g.get_right(), attn.get_left(), w) for g, w in zip(gates, (0.75, 0.3))])
        self.play(FadeIn(title, shift=DOWN * 0.15), FadeIn(attn), run_time=0.7)
        self.until("Each message")
        self.play(LaggedStart(*[FadeIn(r[0]) for r in rows], lag_ratio=0.2), run_time=0.5)
        self.play(*[FadeIn(r[1], shift=RIGHT * 0.15) for r in rows], run_time=0.5)
        self.play(*[FadeIn(r[2], shift=LEFT * 0.15) for r in rows], *[FadeIn(r[3]) for r in rows], run_time=0.6)
        self.until("attention is computed")
        self.play(ShowCreation(links), GrowArrow(out_wire), FadeIn(out, shift=RIGHT * 0.15), run_time=0.9)
        self.until("the gamma")
        self.play(FadeIn(gates, shift=LEFT * 0.1), run_time=0.6)
        self.play(*[Indicate(g, color=RADIO, scale_factor=1.15) for g in gates], *[ShowPassingFlash(l.copy().set_stroke(WHITE), time_width=0.6) for l in links], run_time=max(self.left() - 0.2, 0.6))

        ## Invalid or stale messages are masked out before the attention is normalized. If no
        ## neighbour is valid, a learned null token stands in.
        stale = Text("stale", font_size=18).set_color(FAIL).next_to(rows[1], UP, buff=0.12)
        self.until("Invalid or stale")
        self.play(FadeIn(stale), rows[1].animate.set_opacity(0.25), gates[1].animate.set_opacity(0.25), links[1].animate.set_stroke(opacity=0.05), run_time=0.7)
        masked = Text("masked before the softmax", font_size=18).set_color(GREY_A).next_to(attn, DOWN, buff=0.25)
        self.play(FadeIn(masked), links[0].animate.set_stroke(width=9), run_time=0.6)
        null = RoundedRectangle(width=2.6, height=0.8, corner_radius=0.12).set_stroke(GREY_A, 2).set_fill(GREY_E, 1)
        null_label = Text("learned null token", font_size=20).move_to(null)
        null_group = VGroup(null, null_label).move_to(rows.get_center())
        hold_until(self, "If no neighbour", masked)
        self.play(rows[0].animate.set_opacity(0.25), gates[0].animate.set_opacity(0.25), links[0].animate.set_stroke(opacity=0.05), FadeOut(stale), run_time=0.6)
        null_link = Line(null_group.get_right(), attn.get_left()).set_stroke(GREY_A, 4)
        self.until("null token")
        self.play(FadeIn(null_group, scale=0.9), ShowCreation(null_link), run_time=0.7)
        self.wait(max(self.left() - 0.3, 0.1))

        ## It's set attention because neighbours have no natural order, and their number can
        ## change. The output is one Neighbor Token, of two hundred and fifty-six numbers.
        self.play(FadeOut(VGroup(null_group, null_link, masked)), rows.animate.set_opacity(1), gates.animate.set_opacity(1), links[0].animate.set_stroke(opacity=0.9, width=7), links[1].animate.set_stroke(opacity=0.9, width=3), run_time=0.6)
        top_y, bottom_y = rows[0].get_y(), rows[1].get_y()
        self.until("no natural order")
        self.play(
            rows[0].animate.set_y(bottom_y), rows[1].animate.set_y(top_y),
            gates[0].animate.set_y(bottom_y), gates[1].animate.set_y(top_y),
            links[0].animate.put_start_and_end_on(gates[0].get_right() + (bottom_y - top_y) * UP, attn.get_left()),
            links[1].animate.put_start_and_end_on(gates[1].get_right() + (top_y - bottom_y) * UP, attn.get_left()),
            run_time=1.0,
        )
        same = Text("same output", font_size=20).set_color(RADIO).next_to(out, UP, buff=0.25)
        self.play(Indicate(out, color=WHITE, scale_factor=1.05), FadeIn(same), run_time=0.6)
        self.until("number can change")
        self.play(FadeOut(VGroup(rows[0], gates[0], links[0]), shift=LEFT * 0.4), run_time=0.6)
        self.play(Indicate(out, color=WHITE, scale_factor=1.05), run_time=0.5)
        back = VGroup(rows[0], gates[0], links[0])
        self.play(FadeIn(back, shift=RIGHT * 0.4), run_time=0.5)
        self.until("The output")
        size = Text("one Neighbor Token: 256 numbers", font_size=22).set_color(ROBOT).next_to(out, DOWN, buff=0.3).set_x(3.7)
        self.play(FadeOut(same), FadeIn(size, shift=UP * 0.1), Indicate(out[1], color=ROBOT), run_time=max(self.left() - 0.2, 0.7))

        ## Compare the main baseline, Dec-VLA-Comm. It sends messages of the same size, at
        ## the same rate, but combines them with standard attention, without interaction
        ## tokens or quality gating.
        self.play(FadeOut(VGroup(title, rows, gates, links, attn, out, out_wire, size)), run_time=0.6)
        left = comparison_panel(True).move_to(LEFT * 3.5 + DOWN * 0.2)
        right = comparison_panel(False).move_to(RIGHT * 3.5 + DOWN * 0.2)
        divider = DashedLine(UP * 3.0, DOWN * 3.3, dash_length=0.1).set_stroke(GREY_D, 1.5)
        self.play(FadeIn(left, shift=RIGHT * 0.2), ShowCreation(divider), run_time=0.8)
        self.until("Dec-VLA-Comm")
        self.play(FadeIn(right[0]), FadeIn(right[1]), run_time=0.6)
        hold_until(self, "messages of the same size", right[1], scale=1.08)
        self.play(FadeIn(right[2]), Indicate(left[2], color=RADIO), run_time=0.7)
        hold_until(self, "standard attention", right[2], scale=1.04)
        self.play(FadeIn(right[3]), FadeIn(right[4]), run_time=0.7)
        hold_until(self, "without interaction", right[4], scale=1.04)
        self.play(FadeIn(right[5], shift=UP * 0.1), run_time=0.6)
        self.play(Indicate(right[5], color=FAIL, scale_factor=1.08), run_time=max(self.left() - 0.3, 0.4))


class context(Narrated, InteractiveScene, Scene2D):
    def construct(self):
        ## The Neighbor Token, the robot's own vision-language features, its Coordination
        ## Token, its joint positions, and a description of its body are combined into the
        ## Action Context.
        inputs = VGroup(
            input_chip(VGroup(Tex(r"n^i_t", font_size=28).set_color(ROBOT), cells(8, ROBOT, side=0.13, opacity=0.85)).arrange(RIGHT, buff=0.15), "Neighbor Token"),
            input_chip(cells(10, ROBOT, side=0.13, opacity=0.5), "own vision-language features"),
            input_chip(cells(10, ROBOT, side=0.13, opacity=0.8), "Coordination Token"),
            input_chip(icon_joints(), "joint positions"),
            input_chip(robot(h=0.62), "a description of its body"),
        ).arrange(DOWN, buff=0.22, aligned_edge=LEFT).move_to(LEFT * 3.9)
        context_box = block("Action Context", ROBOT, width=2.8, height=1.3, font_size=28).move_to(RIGHT * 2.6)
        wires = VGroup(*[Arrow(c.get_right(), context_box.get_left(), buff=0.15, thickness=2).set_color(GREY_B) for c in inputs])
        for k, cue in enumerate(("Neighbor Token", "own vision-language", "Coordination Token", "joint positions", "description of its body")):
            self.until(cue)
            self.play(FadeIn(inputs[k], shift=RIGHT * 0.2), run_time=0.5)
        self.until("are combined")
        self.play(LaggedStart(*[GrowArrow(w) for w in wires], lag_ratio=0.1), FadeIn(context_box, scale=0.9), run_time=1.0)
        self.play(Indicate(context_box, color=ROBOT, scale_factor=1.05), run_time=max(self.left() - 0.2, 0.5))

        ## An adapter feeds the Action Context to the flow-matching action expert, which
        ## produces a fifty-step action chunk.
        self.play(FadeOut(VGroup(inputs, wires)), context_box.animate.scale(0.8).move_to(LEFT * 5.2 + UP * 0.2), run_time=0.7)
        adapter = block("adapter", GREY_B, width=1.7, height=0.9, font_size=22).move_to(LEFT * 2.5 + UP * 0.2)
        expert = block("action expert", ROBOT, width=2.3, height=1.2, font_size=22, sub="flow matching").move_to(RIGHT * 0.2 + UP * 0.2)
        plane = RoundedRectangle(width=3.6, height=2.7, corner_radius=0.12).set_stroke(GREY_D, 1.5).set_fill(GREY_E, 0.25).move_to(RIGHT * 4.6 + UP * 0.2)
        steps = VGroup(
            Arrow(context_box.get_right(), adapter.get_left(), buff=0.12),
            Arrow(adapter.get_right(), expert.get_left(), buff=0.12),
            Arrow(expert.get_right(), plane.get_left(), buff=0.12),
        ).set_color(GREY_B)
        target = chunk_points(plane)
        noise = noise_points(plane, seed=5)
        dots = VGroup(*[Dot(p, radius=0.04).set_fill(GREY_B, 1) for p in noise])
        chunk_label = Text("a 50-step action chunk", font_size=22).set_color(ROBOT).next_to(plane, DOWN, buff=0.2)
        self.until("An adapter")
        self.play(GrowArrow(steps[0]), FadeIn(adapter), run_time=0.6)
        self.until("flow-matching")
        self.play(GrowArrow(steps[1]), FadeIn(expert), run_time=0.6)
        self.play(GrowArrow(steps[2]), FadeIn(plane), FadeIn(dots), run_time=0.5)
        self.until("which produces")
        each = max((self.time_to("action chunk") + 0.3) / 10, 0.12)
        for k in range(1, 11):
            share = k / 10
            self.play(*[d.animate.move_to(n + (t - n) * share).set_fill(interpolate_color(GREY_B, ROBOT, share)) for d, n, t in zip(dots, noise, target)], run_time=each, rate_func=linear)
        self.play(FadeIn(chunk_label, shift=UP * 0.1), run_time=max(self.left() - 0.2, 0.4))

        ## Actions use one shared format, of thirty-two numbers, and a mask picks out the
        ## channels a particular robot body actually has. That way, one policy can serve
        ## different bodies.
        self.play(FadeOut(VGroup(context_box, adapter, expert, steps, chunk_label, plane, dots)), run_time=0.7)
        slots = VGroup(*[Square(side_length=0.26) for _ in range(32)]).arrange(RIGHT, buff=0.04).move_to(UP * 0.9 + RIGHT * 0.8)
        slots.set_stroke(GREY_B, 1.2).set_fill(GREY_E, 1)
        index = VGroup(Text("1", font_size=14).set_color(GREY_C).next_to(slots[0], UP, buff=0.08), Text("32", font_size=14).set_color(GREY_C).next_to(slots[-1], UP, buff=0.08))
        format_label = Text("one shared action format: 32 numbers", font_size=24).next_to(slots, UP, buff=0.4)
        groups = [("left arm", 0, 7), ("right arm", 7, 14), ("grippers", 14, 16), ("base", 16, 19), ("lift", 19, 20)]
        mask_name = Text("this robot's mask", font_size=20).set_color(ROBOT).next_to(slots, LEFT, buff=0.25).shift(DOWN * 0.0)
        braces = VGroup()
        for name, a, b in groups:
            part = VGroup(*slots[a:b])
            br = Brace(part, DOWN, buff=0.08).set_color(ROBOT)
            braces.add(VGroup(br, Text(name, font_size=14 if b - a < 3 else 16).set_color(ROBOT).next_to(br, DOWN, buff=0.06)))
        unused = VGroup(*slots[20:])
        unused_label = Text("unused: masked out", font_size=16).set_color(GREY_C).next_to(unused, DOWN, buff=0.2)
        other = slots.copy().move_to(DOWN * 1.9 + RIGHT * 0.8)
        other_name = Text("another body", font_size=20).set_color(AGENT_B).next_to(other, LEFT, buff=0.25)
        other_lit = [0, 1, 2, 3, 4, 5, 14]
        layout_note = schematic_note("channel layout illustrative").to_edge(DOWN, buff=0.3)
        self.play(FadeIn(slots, lag_ratio=0.02), FadeIn(format_label), FadeIn(index), run_time=0.9)
        self.until("a mask")
        self.play(*[slots[k].animate.set_fill(ROBOT, 0.85).set_stroke(ROBOT) for k in range(20)], FadeIn(braces, lag_ratio=0.15), FadeIn(mask_name), run_time=1.0)
        self.play(FadeIn(unused_label), unused.animate.set_fill(GREY_E, 1).set_stroke(GREY_D), FadeIn(layout_note), run_time=0.5)
        hold_until(self, "one policy", mask_name, braces, scale=1.04)
        self.play(FadeIn(other), FadeIn(other_name), run_time=0.5)
        self.play(*[other[k].animate.set_fill(AGENT_B, 0.85).set_stroke(AGENT_B) for k in other_lit], run_time=max(self.left() - 0.2, 0.6))

        ## Every robot runs the same network, with shared weights. Different behaviour comes
        ## from different inputs: its own view, its role prompt, and what its neighbours
        ## say.
        self.play(FadeOut(VGroup(slots, index, format_label, mask_name, braces, unused_label, other, other_name, layout_note)), run_time=0.6)
        xs = (-4.4, 0.0, 4.4)
        team = VGroup(*[robot(l, h=2.0, x=x, floor=-3.3) for l, x in zip("ABC", xs)])
        nets = VGroup(*[network(ROBOT, 1.5, 1.0).move_to([x, 0.2, 0]) for x in xs])
        ties = VGroup(*[DashedLine(nets[k].get_right(), nets[k + 1].get_left(), dash_length=0.08).set_stroke(ROBOT, 1.5) for k in range(2)])
        shared = Text("same network, shared weights", font_size=24).set_color(ROBOT).move_to(UP * 1.25)
        self.play(FadeIn(team, lag_ratio=0.2), run_time=0.8)
        self.until("same network")
        self.play(LaggedStart(*[FadeIn(n, shift=UP * 0.15) for n in nets], lag_ratio=0.2), run_time=0.9)
        self.play(ShowCreation(ties), FadeIn(shared, shift=DOWN * 0.1), run_time=0.6)
        views = VGroup(*[camera_view(1.3, 0.8, seed=k + 4) for k in range(3)])
        roles = VGroup(*[card(t, AGENT_COLORS[l], 16, height=0.42) for l, t in zip("ABC", ("A: pick and hand over", "B: receive and relay", "C: receive and place"))])
        for v, r, x in zip(views, roles, xs):
            v.move_to([x - 0.9, 2.45, 0])
            r.move_to([x + 0.75, 2.45, 0])
        view_wires = VGroup(*[Arrow(v.get_bottom(), n.get_top() + LEFT * 0.3, buff=0.08, thickness=1.6).set_color(GREY_B) for v, n in zip(views, nets)])
        role_wires = VGroup(*[Arrow(r.get_bottom(), n.get_top() + RIGHT * 0.3, buff=0.08, thickness=1.6).set_color(GREY_B) for r, n in zip(roles, nets)])
        chatter = VGroup(*[radio_link(team[k][5].get_center() + RIGHT * 0.3, team[k + 1][5].get_center() + LEFT * 0.3) for k in range(2)])
        hold_until(self, "its own view", shared)
        self.play(FadeOut(shared), FadeIn(views, lag_ratio=0.2), GrowArrow(view_wires[0]), GrowArrow(view_wires[1]), GrowArrow(view_wires[2]), run_time=0.8)
        self.until("role prompt")
        self.play(FadeIn(roles, lag_ratio=0.2), *[GrowArrow(w) for w in role_wires], run_time=0.8)
        self.until("neighbours say")
        self.play(ShowCreation(chatter), run_time=0.5)
        for _ in range(max(int((self.left() - 0.2) // 0.7), 1)):
            notes_ = VGroup(*[envelope(0.28).move_to(c.get_start()) for c in chatter])
            self.play(*[MoveAlongPath(e, Line(c.get_start(), c.get_end())) for e, c in zip(notes_, chatter)], run_time=0.7)
            self.remove(notes_)

        ## Role prompts are plain language. In the laundry task, robot A is told to hand a
        ## garment to B, and to release it only after B has a stable grasp.
        self.play(FadeOut(VGroup(team[1:], nets, ties, views, view_wires, role_wires, chatter, roles[1:])), FadeOut(roles[0]), run_time=0.6)
        task_card = prompt_card("task prompt (laundry task)", [
            "“Work together to sort, hand over, and place garments into baskets.",
            "Coordinate each handover with the receiving partner’s readiness, and",
            "place all target garments into their corresponding baskets.”",
        ], GREY_B)
        role_card = prompt_card("role prompt for robot A", [
            "“Pick up a garment from the initial area and hand it to B.",
            "Release it only after B has established a stable grasp,",
            "then prepare the next garment.”",
        ], AGENT_A)
        VGroup(task_card, role_card).arrange(DOWN, buff=0.4, aligned_edge=LEFT).move_to(RIGHT * 1.6 + UP * 0.6)
        source = schematic_note("prompts quoted from the paper’s Tables B2 and B3").next_to(VGroup(task_card, role_card), DOWN, buff=0.3).align_to(task_card, LEFT)
        self.play(team[0].animate.move_to(LEFT * 5.4 + DOWN * 1.2), run_time=0.6)
        self.play(FadeIn(task_card, shift=UP * 0.15), FadeIn(source), run_time=0.7)
        self.until("robot A is told")
        self.play(FadeIn(role_card, shift=UP * 0.15), run_time=0.7)
        key = role_card[2][1]
        self.until("release it only")
        self.play(key.animate.set_color(AGENT_A), ShowCreation(Underline(key, buff=0.04, stretch_factor=1.0).set_stroke(AGENT_A, 2)), run_time=max(self.left() - 0.2, 0.8))


class data(Narrated, InteractiveScene, Scene2D):
    def construct(self):
        ## Training uses three kinds of data. Human swarm demonstrations, for how teams
        ## interact: waiting, handovers, joint manipulation, role changes, and recovery.
        heading = Text("the training data", font_size=36).to_edge(UP, buff=0.45)
        tiers = data_pyramid().move_to(LEFT * 2.3 + DOWN * 0.5)
        base, middle, top = tiers
        people = VGroup(*[human(l, 0.95) for l in "ABC"]).arrange(RIGHT, buff=0.25)
        people.next_to(base, RIGHT, buff=0.4).shift(UP * 0.2)
        kinds = VGroup(*[card(t, HUMAN, 18, height=0.44) for t in ("waiting", "handovers", "joint manipulation", "role changes", "recovery")])
        kinds.arrange(DOWN, buff=0.12, aligned_edge=LEFT).move_to(RIGHT * 5.2 + UP * 1.3)
        self.play(FadeIn(heading, shift=DOWN * 0.15), run_time=0.6)
        self.until("Human swarm")
        self.play(FadeIn(base, shift=UP * 0.2), FadeIn(people, lag_ratio=0.2), run_time=0.9)
        self.until("waiting")
        for k, cue in enumerate(("waiting", "handovers", "joint manipulation", "role changes", "recovery")):
            self.until(cue)
            self.play(FadeIn(kinds[k], shift=LEFT * 0.15), run_time=0.4)
        self.wait(max(self.left() - 0.3, 0.1))

        ## Robot adaptation data, for matching what the robot sees to what its own body
        ## should do.
        bot = robot("A", h=1.5).next_to(middle, RIGHT, buff=0.4)
        link = VGroup(camera_view(0.9, 0.55, seed=1), Arrow(LEFT * 0.3, RIGHT * 0.3, buff=0).set_color(GREY_B), icon_joints()).arrange(RIGHT, buff=0.15)
        link.next_to(bot, RIGHT, buff=0.3)
        self.play(FadeIn(middle, shift=UP * 0.2), FadeOut(kinds), people.animate.scale(0.8).next_to(base, RIGHT, buff=0.4).shift(DOWN * 0.1), run_time=0.8)
        self.play(FadeIn(bot, shift=LEFT * 0.15), run_time=0.5)
        self.until("what the robot sees")
        self.play(FadeIn(link, lag_ratio=0.3), run_time=max(self.left() - 0.2, 0.7))

        ## And joint robot teleoperation: real multi-robot demonstrations of the specific
        ## tasks.
        trio = VGroup(*[robot(l, h=0.95) for l in "ABC"]).arrange(RIGHT, buff=0.2).next_to(top, RIGHT, buff=1.2).shift(UP * 0.45)
        talk = VGroup(*[radio_link(trio[k][5].get_center(), trio[k + 1][5].get_center(), width=1.5) for k in range(2)])
        self.play(FadeIn(top, shift=UP * 0.2), FadeOut(link), run_time=0.7)
        self.until("real multi-robot")
        self.play(FadeIn(trio, lag_ratio=0.2), ShowCreation(talk), run_time=max(self.left() - 0.2, 0.7))

        ## Plus the human individual operation segments, for one-person skills.
        solo_box = RoundedRectangle(width=2.6, height=1.9, corner_radius=0.15).set_stroke(HUMAN, 2).set_fill(HUMAN, 0.08)
        solo = human(None, 0.9)
        solo_label = VGroup(Text("Human Individual", font_size=18), Text("Operation", font_size=18)).arrange(DOWN, buff=0.05).set_color(HUMAN)
        VGroup(solo, solo_label).arrange(DOWN, buff=0.15).move_to(solo_box)
        solo_group = VGroup(solo_box, solo, solo_label).move_to(RIGHT * 4.75 + DOWN * 2.15)
        from_part1 = schematic_note("segments with no interaction, from part 1").next_to(solo_group, DOWN, buff=0.12)
        self.play(FadeIn(solo_group, shift=UP * 0.2), FadeIn(from_part1), run_time=0.8)
        self.play(Indicate(solo_group, color=HUMAN, scale_factor=1.04), run_time=max(self.left() - 0.2, 0.5))


class stages(Narrated, InteractiveScene, Scene2D):
    def construct(self):
        ## Training runs in three stages. Stage one is individual adaptation. The pretrained
        ## model is fine-tuned on robot adaptation data and individual human operation, so
        ## perception lines up with action before any teamwork.
        track = VGroup(*[stage_chip(n, t) for n, t in (("I", "individual adaptation"), ("II", "swarm teacher"), ("III", "distillation"))])
        track.arrange(RIGHT, buff=0.9).to_edge(UP, buff=0.4)
        joins = VGroup(*[Arrow(track[k].get_right(), track[k + 1].get_left(), buff=0.1, thickness=2).set_color(GREY_C) for k in range(2)])
        self.play(LaggedStart(*[FadeIn(c, shift=DOWN * 0.15) for c in track], lag_ratio=0.25), LaggedStart(*[GrowArrow(j) for j in joins], lag_ratio=0.5), run_time=1.2)
        start = VGroup(Tex(r"\pi_{0.5}", font_size=40).set_color(ROBOT), Text("pretrained", font_size=18).set_color(GREY_A)).arrange(DOWN, buff=0.1).move_to(LEFT * 4.8 + DOWN * 0.3)
        sources = VGroup(card("robot adaptation data", ROBOT, 20), card("Human Individual Operation", HUMAN, 20)).arrange(DOWN, buff=0.3).move_to(LEFT * 1.0 + DOWN * 0.3)
        model = VGroup(network(ROBOT, 1.7, 1.2), Text("adapted model", font_size=18).set_color(ROBOT)).arrange(DOWN, buff=0.12).move_to(RIGHT * 3.4 + DOWN * 0.3)
        flows = VGroup(
            Arrow(start.get_right(), model[0].get_left(), buff=0.2),
            *[Arrow(s.get_right(), model[0].get_left(), buff=0.15, thickness=2) for s in sources],
        ).set_color(GREY_B)
        flows[0].set_opacity(0)
        base_arrow = CurvedArrow(start.get_bottom() + DOWN * 0.1, model[0].get_corner(DL) + LEFT * 0.1, angle=PI / 4).set_color(GREY_C)
        aligned = VGroup(icon_camera(1.2), Arrow(LEFT * 0.35, RIGHT * 0.35, buff=0).set_color(ROBOT), icon_joints(1.3)).arrange(RIGHT, buff=0.15)
        aligned_label = Text("perception lines up with action", font_size=20).set_color(ROBOT)
        aligned_group = VGroup(aligned, aligned_label).arrange(DOWN, buff=0.15).move_to(RIGHT * 3.4 + DOWN * 2.6)
        self.until("Stage one")
        self.play(track[0].animate.set_opacity(1).scale(1.08), track[1:].animate.set_opacity(0.35), run_time=0.6)
        self.until("The pretrained")
        self.play(FadeIn(start, shift=RIGHT * 0.15), FadeIn(model), ShowCreation(base_arrow), run_time=0.8)
        self.until("robot adaptation")
        self.play(FadeIn(sources[0], shift=RIGHT * 0.15), GrowArrow(flows[1]), run_time=0.6)
        self.until("individual human")
        self.play(FadeIn(sources[1], shift=RIGHT * 0.15), GrowArrow(flows[2]), run_time=0.6)
        self.until("perception lines up")
        self.play(FadeIn(aligned_group, shift=UP * 0.15), run_time=0.7)
        self.play(Indicate(aligned[1], color=ROBOT, scale_factor=1.3), run_time=max(self.left() - 0.2, 0.5))

        ## Stage two trains the swarm teacher, on human swarm interactions and robot
        ## demonstrations, with access to the swarm information reconstructed offline. This
        ## is the centralized-training side.
        self.play(FadeOut(VGroup(start, sources, model, flows, base_arrow, aligned_group)), track[0].animate.scale(1 / 1.08).set_opacity(0.35), track[1].animate.set_opacity(1).scale(1.08), run_time=0.7)
        teacher = VGroup(network(TEACHER, 2.0, 1.4), Text("swarm teacher", font_size=22).set_color(TEACHER)).arrange(DOWN, buff=0.12).move_to(LEFT * 4.6 + DOWN * 0.4)
        lanes = agent_lanes().move_to(RIGHT * 2.3 + DOWN * 0.5)
        data_in = VGroup(card("human swarm interactions", HUMAN, 18), card("robot demonstrations", GREY_A, 18)).arrange(RIGHT, buff=0.3).move_to(UP * 1.75 + LEFT * 2.6)
        data_wires = VGroup(*[Arrow(d.get_bottom(), teacher[0].get_top(), buff=0.1, thickness=2).set_color(GREY_B) for d in data_in])
        lanes_label = Text("swarm information, reconstructed offline (SIPs)", font_size=18).set_color(GREY_A).next_to(lanes, UP, buff=0.2)
        view = Rectangle(width=lanes.width_span, height=lanes.get_height() + 0.3).set_stroke(TEACHER, 2).set_fill(TEACHER, 0.1)
        view.move_to(lanes.span_center())
        sight = VGroup(*[Line(teacher[0].get_right(), view.get_corner(c)).set_stroke(TEACHER, 1.5, opacity=0.5) for c in (UL, DL)])
        ctde = card("centralized training", TEACHER, 20).next_to(view, DOWN, buff=0.35)
        self.until("swarm teacher")
        self.play(FadeIn(teacher, scale=0.9), run_time=0.6)
        self.until("human swarm")
        self.play(FadeIn(data_in[0], shift=DOWN * 0.15), GrowArrow(data_wires[0]), run_time=0.5)
        self.until("robot demonstrations")
        self.play(FadeIn(data_in[1], shift=DOWN * 0.15), GrowArrow(data_wires[1]), run_time=0.5)
        self.until("with access")
        self.play(FadeIn(lanes, lag_ratio=0.1), FadeIn(lanes_label), run_time=0.8)
        self.play(FadeIn(view), ShowCreation(sight), run_time=0.6)
        hold_until(self, "centralized-training", teacher)
        self.play(FadeIn(ctde, shift=UP * 0.1), run_time=max(self.left() - 0.2, 0.5))

        ## The paper calls it a causal teacher. It sees more than one robot would, but still
        ## nothing after the decision time.
        cut_x = lanes.decision_x
        decision = DashedLine([cut_x, view.get_top()[1] + 0.25, 0], [cut_x, view.get_bottom()[1] - 0.1, 0], dash_length=0.08).set_stroke(WHITE, 2)
        decision_label = Text("decision time", font_size=18).next_to(decision, UP, buff=0.08)
        causal = Text("causal teacher", font_size=26).set_color(TEACHER).move_to(ctde)
        future = Rectangle(width=view.get_right()[0] - cut_x, height=view.get_height()).set_stroke(width=0).set_fill(BLACK, 0.7)
        future.move_to([(cut_x + view.get_right()[0]) / 2, view.get_y(), 0])
        future_label = Text("not seen", font_size=18).set_color(GREY_B).move_to(future)
        rows_marks = VGroup(*[Text(t, font_size=16).set_color(TEACHER) for t in ("all three agents",)]).next_to(view, LEFT, buff=0.15).shift(UP * 1.2)
        self.play(FadeOut(VGroup(data_in, data_wires)), FadeOut(ctde), FadeIn(causal), run_time=0.6)
        self.until("sees more")
        self.play(Indicate(view, color=TEACHER, scale_factor=1.02), run_time=0.7)
        self.until("nothing after")
        self.play(ShowCreation(decision), FadeIn(decision_label), run_time=0.5)
        self.play(
            view.animate.stretch_to_fit_width(cut_x - view.get_left()[0], about_edge=LEFT),
            FadeIn(future), FadeIn(future_label),
            *[sight[k].animate.put_start_and_end_on(teacher[0].get_right(), [cut_x, view.get_corner(c)[1], 0]) for k, c in enumerate((UL, DL))],
            run_time=max(self.left() - 0.2, 0.7),
        )

        ## Stage three is distillation. The teacher is frozen. A shared student, which sees
        ## only local information, is trained to match the teacher in two ways.
        self.play(track[1].animate.scale(1 / 1.08).set_opacity(0.35), track[2].animate.set_opacity(1).scale(1.08), FadeOut(causal), run_time=0.6)
        snow = snowflake().move_to(teacher[0].get_corner(UR) + np.array([-0.05, -0.05, 0]))
        frozen = Text("frozen", font_size=18).set_color(RADIO).next_to(teacher, DOWN, buff=0.1)
        student = VGroup(network(ROBOT, 2.0, 1.4), Text("shared student", font_size=22).set_color(ROBOT)).arrange(DOWN, buff=0.12).move_to(LEFT * 4.6 + DOWN * 2.55)
        teacher_up = UP * 1.6
        local = Rectangle(width=cut_x - lanes.span_left(), height=lanes.row_height).set_stroke(ROBOT, 2).set_fill(ROBOT, 0.15)
        local.move_to([(cut_x + lanes.span_left()) / 2, lanes.rows[0].get_y(), 0])
        heard = VGroup(*[DashedLine([cut_x - 0.15, lanes.rows[k].get_y(), 0], [cut_x - 0.15, lanes.rows[0].get_y(), 0], dash_length=0.06).set_stroke(RADIO, 2) for k in (1, 2)])
        heard_label = Text("its own view + messages", font_size=16).set_color(ROBOT).next_to(local, UP, buff=0.08).align_to(local, LEFT)
        self.until("The teacher is frozen")
        self.play(FadeIn(snow, scale=0.5), FadeIn(frozen), run_time=0.6)
        self.play(VGroup(teacher, snow, frozen).animate.shift(teacher_up), sight.animate.set_opacity(0), view.animate.set_fill(TEACHER, 0.05).set_stroke(opacity=0.4), run_time=0.6)
        self.until("A shared student")
        self.play(FadeIn(student, shift=UP * 0.2), run_time=0.6)
        self.until("only local")
        self.play(FadeIn(local), ShowCreation(heard), FadeIn(heard_label), run_time=0.7)
        lessons = VGroup(
            Arrow(frozen.get_bottom() + LEFT * 0.35, student[0].get_top() + LEFT * 0.35, buff=0.12, thickness=3),
            Arrow(frozen.get_bottom() + RIGHT * 0.35, student[0].get_top() + RIGHT * 0.35, buff=0.12, thickness=3),
        ).set_color(TEACHER)
        two = Text("match the teacher, two ways", font_size=18).set_color(TEACHER).next_to(lessons, RIGHT, buff=0.2)
        self.until("in two ways")
        self.play(LaggedStart(*[GrowArrow(a) for a in lessons], lag_ratio=0.3), FadeIn(two), run_time=max(self.left() - 0.2, 0.6))

        ## It matches the teacher's coordination representations, its internal summary of
        ## the team's situation. And it matches the teacher's action flow fields, the
        ## velocities it would use to generate actions. That's alongside the usual
        ## flow-matching loss on the real actions.
        self.play(FadeOut(VGroup(lanes, lanes_label, view, decision, decision_label, future, future_label, local, heard, heard_label, two)), run_time=0.6)
        rep_t = cells(10, TEACHER, side=0.18, opacity=0.8)
        rep_s = cells(10, ROBOT, side=0.18, opacity=0.8)
        rep = VGroup(rep_t, rep_s).arrange(DOWN, buff=0.5).move_to(LEFT * 0.4 + UP * 0.9)
        rep_eq = Tex(r"\approx", font_size=36).move_to(rep)
        rep_label = Text("coordination representations", font_size=22).next_to(rep, UP, buff=0.25)
        rep_sub = Text("an internal summary of the team's situation", font_size=16).set_color(GREY_A).next_to(rep, DOWN, buff=0.2)
        plane = RoundedRectangle(width=3.4, height=2.6, corner_radius=0.12).set_stroke(GREY_D, 1.5).set_fill(GREY_E, 0.25).move_to(RIGHT * 4.3 + UP * 0.6)
        pts = noise_points(plane, seed=11, n=18) * 0.5 + 0.5 * chunk_points(plane, n=18)
        goal = chunk_points(plane, n=18)
        field_t = VGroup(*[Arrow(p, p + 0.3 * (q - p), buff=0, thickness=2.5).set_color(TEACHER) for p, q in zip(pts, goal)])
        field_s = VGroup(*[Arrow(p, p + 0.3 * rotate_vector(q - p, 0.35), buff=0, thickness=2).set_color(ROBOT) for p, q in zip(pts, goal)])
        dots_ = VGroup(*[Dot(p, radius=0.04).set_fill(GREY_B, 1) for p in pts])
        field_label = Text("action flow fields", font_size=22).next_to(plane, UP, buff=0.25)
        field_sub = Text("the velocities used to generate actions", font_size=16).set_color(GREY_A).next_to(plane, DOWN, buff=0.2)
        fm = card("+ the usual flow matching on the real actions", ROBOT, 20).move_to(DOWN * 2.9 + RIGHT * 1.9)
        tag1 = Text("1", font_size=20, weight=BOLD).set_color(TEACHER).next_to(lessons[0], LEFT, buff=0.12)
        tag2 = Text("2", font_size=20, weight=BOLD).set_color(TEACHER).next_to(lessons[1], RIGHT, buff=0.12)
        self.until("coordination representations")
        self.play(FadeIn(tag1), FadeIn(rep_label), FadeIn(rep_t), run_time=0.6)
        self.play(TransformFromCopy(rep_t, rep_s), FadeIn(rep_eq), run_time=0.7)
        self.until("internal summary")
        self.play(FadeIn(rep_sub), run_time=0.5)
        self.until("action flow fields")
        self.play(FadeIn(tag2), FadeIn(field_label), FadeIn(plane), FadeIn(dots_), run_time=0.6)
        self.play(LaggedStart(*[GrowArrow(a) for a in field_s], lag_ratio=0.02), run_time=0.6)
        self.until("the velocities")
        self.play(FadeIn(field_t), FadeIn(field_sub), run_time=0.5)
        self.play(Transform(field_s, field_t.copy().set_color(ROBOT)), run_time=0.9)
        self.until("alongside")
        self.play(FadeIn(fm, shift=UP * 0.15), run_time=0.6)
        self.play(Indicate(fm, color=ROBOT, scale_factor=1.05), run_time=max(self.left() - 0.3, 0.4))

        ## The overall distillation weight is one, and matching the representations gets a
        ## relative weight of zero point one.
        weights = VGroup(
            VGroup(Tex(r"\lambda_{\mathrm{KD}} = 1.0", font_size=40), Text("overall distillation weight", font_size=18).set_color(GREY_A)).arrange(DOWN, buff=0.12),
            VGroup(Tex(r"\lambda_{h} = 0.1", font_size=40), Text("relative weight of representation matching", font_size=18).set_color(GREY_A)).arrange(DOWN, buff=0.12),
        ).arrange(RIGHT, buff=1.2).move_to(DOWN * 2.85 + RIGHT * 1.7)
        weights[0][0].set_color(TEACHER)
        weights[1][0].set_color(TEACHER)
        self.play(FadeOut(fm), run_time=0.4)
        self.until("overall distillation")
        self.play(FadeIn(weights[0], shift=UP * 0.15), run_time=0.6)
        hold_until(self, "relative weight", weights[0][0], scale=1.12)
        self.play(FadeIn(weights[1], shift=UP * 0.15), Indicate(rep_label, color=TEACHER), run_time=max(self.left() - 0.2, 0.7))

        ## During training, messages are delayed and dropped, and fields are removed, at
        ## random, so the student learns not to depend on a perfect network.
        self.play(FadeOut(VGroup(rep, rep_eq, rep_label, rep_sub, plane, field_t, field_s, dots_, field_label, field_sub, weights, tag1, tag2)), run_time=0.6)
        senders = VGroup(*[bot_top(l, 0.6) for l in "BC"]).arrange(DOWN, buff=1.6).move_to(RIGHT * 4.8 + DOWN * 0.9)
        wires = VGroup(*[radio_link(s.get_left(), student[0].get_right() + RIGHT * 0.1, opacity=0.6) for s in senders])
        field_strip = icon_bits((1, 1, 1, 1, 1, 1), 1.8).next_to(student, RIGHT, buff=1.2).shift(UP * 0.1)
        field_note = Text("token fields", font_size=16).set_color(GREY_A).next_to(field_strip, DOWN, buff=0.1)
        tags = VGroup(Text("delayed", font_size=18).set_color(RADIO), Text("dropped", font_size=18).set_color(FAIL), Text("fields removed", font_size=18).set_color(GREY_A))
        self.play(FadeIn(senders), ShowCreation(wires), FadeIn(field_strip), FadeIn(field_note), run_time=0.7)
        rng = np.random.default_rng(3)
        self.until("delayed")
        e = envelope(0.3).move_to(wires[0].get_start())
        tags[0].next_to(wires[0].point_from_proportion(0.5), UP, buff=0.15)
        self.play(MoveAlongPath(e, Line(wires[0].get_start(), wires[0].get_end())), FadeIn(tags[0]), run_time=1.2, rate_func=lambda t: smooth(t) ** 2)
        self.remove(e)
        self.until("dropped")
        e2 = envelope(0.3).move_to(wires[1].get_start())
        tags[1].next_to(wires[1].point_from_proportion(0.5), DOWN, buff=0.15)
        self.play(MoveAlongPath(e2, Line(wires[1].get_start(), wires[1].point_from_proportion(0.5))), run_time=0.5, rate_func=linear)
        self.play(FadeOut(e2, scale=0.3), FadeIn(tags[1]), run_time=0.3)
        self.until("fields are removed")
        holes = [1, 4]
        squares = field_strip[0]
        tags[2].next_to(field_note, DOWN, buff=0.1)
        self.play(*[squares[k].animate.set_fill(BLACK, 1).set_stroke(GREY_D) for k in holes], FadeIn(tags[2]), run_time=0.6)
        self.until("at random")
        for _ in range(max(int((self.left() - 0.2) // 0.6), 1)):
            k = int(rng.integers(0, 6))
            e3 = envelope(0.3).move_to(wires[k % 2].get_start())
            self.play(MoveAlongPath(e3, Line(wires[k % 2].get_start(), wires[k % 2].get_end())), squares[k].animate.set_fill(WHITE if k in holes else BLACK, 0.85 if k in holes else 1), run_time=0.6)
            self.remove(e3)

        ## At deployment, the teacher and the offline reconstruction are removed. Each robot
        ## runs the student, with its Packetizer, on its own computer.
        reconstructor = card("offline SIP reconstruction", GREY_A, 18).next_to(teacher, RIGHT, buff=0.6)
        self.play(FadeOut(VGroup(senders, wires, field_strip, field_note, tags)), FadeIn(reconstructor), run_time=0.6)
        self.until("are removed")
        self.play(FadeOut(VGroup(teacher, snow, frozen, reconstructor, lessons), shift=UP * 0.3), run_time=0.8)
        xs = (-4.4, 0.0, 4.4)
        team = VGroup(*[robot(l, h=2.1, x=x, floor=-3.4) for l, x in zip("ABC", xs)])
        boards = VGroup()
        for x in xs:
            chip = RoundedRectangle(width=2.6, height=1.55, corner_radius=0.12).set_stroke(GREY_B, 1.5).set_fill(GREY_E, 0.6)
            inner = VGroup(card("student", ROBOT, 18, width=2.1, height=0.42), card("Packetizer", ROBOT, 18, width=2.1, height=0.42)).arrange(DOWN, buff=0.1)
            thor = Text("AGX Thor", font_size=14).set_color(GREY_A)
            body = VGroup(inner, thor).arrange(DOWN, buff=0.1).move_to(chip)
            boards.add(VGroup(chip, body).move_to([x, 0.6, 0]))
        talk = VGroup(*[radio_link(boards[k].get_right(), boards[k + 1].get_left()) for k in range(2)])
        self.until("Each robot")
        self.play(ReplacementTransform(student, boards[0]), FadeIn(team, lag_ratio=0.2), FadeIn(boards[1:], lag_ratio=0.3), run_time=1.0)
        self.until("on its own computer")
        self.play(ShowCreation(talk), *[Indicate(b[1][1], color=WHITE, scale_factor=1.1) for b in boards], run_time=max(self.left() - 0.2, 0.7))


class details(Narrated, InteractiveScene, Scene2D):
    def construct(self):
        ## Some details, for reproduction. Images are two hundred and twenty-four pixels
        ## square, with the current and previous frame from each camera. The backbone's
        ## width is two thousand and forty-eight, and the action expert's is one thousand
        ## and twenty-four.
        heading = Text("details, for reproduction", font_size=36).to_edge(UP, buff=0.45)
        model_rows = [
            ("images", "224 × 224 pixels"),
            ("frames per camera", "current + previous"),
            ("backbone width", "2048"),
            ("action expert width", "1024"),
            ("SIT", "256 numbers"),
            ("message", "128 numbers"),
            ("Neighbor Token", "256 numbers"),
            ("action chunk", "50 steps"),
            ("action format", "32 numbers"),
        ]
        sheet = spec_sheet("model", model_rows).move_to(LEFT * 3.6 + DOWN * 0.45)
        frames = VGroup(*[camera_view(1.0, 1.0, seed=s) for s in (7, 7)])
        frames[0].set_opacity(0.45)
        frames.arrange(RIGHT, buff=-0.6).shift(UP * 0.1)
        frame_names = VGroup(Text("previous", font_size=14).set_color(GREY_B).next_to(frames[0], DOWN, buff=0.08), Text("current", font_size=14).set_color(GREY_A).next_to(frames[1], DOWN, buff=0.08))
        pixels = VGroup(frames, frame_names).move_to(RIGHT * 3.6 + UP * 0.4)
        size = Text("224 × 224", font_size=22).next_to(frames, UP, buff=0.15)
        self.play(FadeIn(heading, shift=DOWN * 0.15), FadeIn(sheet[0]), FadeIn(sheet[1]), run_time=0.7)
        for k, cue in enumerate(("two hundred and twenty-four", "current and previous", "backbone's width", "action expert's")):
            self.until(cue)
            anims = [FadeIn(sheet[2][k], shift=RIGHT * 0.1)]
            if k == 0:
                anims += [FadeIn(frames[1]), FadeIn(size)]
            if k == 1:
                anims += [FadeIn(frames[0]), FadeIn(frame_names)]
            self.play(*anims, run_time=0.5)
        self.play(LaggedStart(*[FadeIn(r, shift=RIGHT * 0.1) for r in sheet[2][4:]], lag_ratio=0.2), run_time=max(self.left() - 0.2, 0.8))

        ## Training used four A100 GPUs, and AdamW, with a peak learning rate of two point
        ## five times ten to the minus five, decaying to a tenth of that. A thousand warm-up
        ## steps, an effective batch of sixty-four, and thirty thousand steps per stage.
        train_rows = [
            ("GPUs", "4 × A100, 80 GB each"),
            ("optimizer", "AdamW, betas (0.9, 0.95)"),
            ("learning rate", "2.5e-5 → 2.5e-6, cosine"),
            ("warm-up", "1,000 steps"),
            ("batch", "64 = 2 × 8 accumulation × 4 GPUs"),
            ("steps", "30,000 per stage, 3 stages"),
            ("inference", "10 Euler steps"),
        ]
        train = spec_sheet("training", train_rows, value_x=1.9).move_to(RIGHT * 3.0 + UP * 0.2)
        self.play(FadeOut(pixels), FadeOut(size), sheet.animate.set_opacity(0.45), run_time=0.5)
        self.play(FadeIn(train[0]), FadeIn(train[1]), run_time=0.4)
        axes = Axes(x_range=(0, 30, 10), y_range=(0, 2.5, 2.5), width=4.2, height=1.4, axis_config=dict(include_tip=False, stroke_color=GREY_C, tick_size=0.03))
        axes.next_to(train, DOWN, buff=0.35)

        def schedule(step):
            if step < 1:
                return 2.5 * step
            frac = (step - 1) / 29
            return 0.25 + (2.5 - 0.25) * 0.5 * (1 + np.cos(PI * frac))

        curve = axes.get_graph(schedule, x_range=(0, 30, 0.1)).set_stroke(ROBOT, 3)
        curve_label = Text("learning rate over one stage (30k steps)", font_size=14).set_color(GREY_B).next_to(axes, DOWN, buff=0.1)
        playhead = Dot(radius=0.07).set_fill(WHITE, 1)
        for k, cue in enumerate(("four A100", "AdamW", "peak learning", "A thousand", "effective batch", "thirty thousand")):
            if k == 3:
                # ride the schedule: warm-up, peak, decay to a tenth
                self.add(playhead.move_to(curve.get_start()))
                self.play(MoveAlongPath(playhead, curve), run_time=max(self.time_to(cue), 0.6), rate_func=linear)
                self.play(FadeOut(playhead), run_time=0.2)
            self.until(cue)
            anims = [FadeIn(train[2][k], shift=RIGHT * 0.1)]
            if k == 2:
                anims += [FadeIn(axes), ShowCreation(curve), FadeIn(curve_label)]
            self.play(*anims, run_time=0.5 if k != 2 else 0.9)
        self.play(FadeIn(train[2][6], shift=RIGHT * 0.1), run_time=max(self.left() - 0.2, 0.5))

        ## So the policy is a pretrained VLA, plus structured tokens about partners, plus
        ## messages weighted by trust, plus a teacher that knows more than any robot will.
        ## The next video asks: does it work?
        self.play(FadeOut(VGroup(heading, sheet, train, axes, curve, curve_label)), run_time=0.6)
        recipe = VGroup(
            card("a pretrained VLA (π0.5)", ROBOT, 24, width=6.4, height=0.7),
            card("+ structured tokens about partners", ROBOT, 24, width=6.4, height=0.7),
            card("+ messages weighted by trust", RADIO, 24, width=6.4, height=0.7),
            card("+ a teacher that knows more than any robot will", TEACHER, 24, width=6.4, height=0.7),
        ).arrange(DOWN, buff=0.3).move_to(LEFT * 2.2 + UP * 0.3)
        icons = VGroup(network(ROBOT, 0.8, 0.55), sit_chip("j", 1.1).scale(0.55), envelope(0.4), network(TEACHER, 0.8, 0.55))
        for i, r in zip(icons, recipe):
            i.next_to(r, LEFT, buff=0.3)
        nxt = VGroup(Text("part 3", font_size=22).set_color(GREY_A), Text("does it work?", font_size=34)).arrange(DOWN, buff=0.12).move_to(RIGHT * 4.9 + UP * 0.3)
        arrow = Arrow(recipe.get_right(), nxt.get_left(), buff=0.3).set_color(GREY_B)
        for k, cue in enumerate(("a pretrained", "structured tokens", "messages weighted", "a teacher")):
            self.until(cue)
            self.play(FadeIn(recipe[k], shift=UP * 0.15), FadeIn(icons[k]), run_time=0.5)
        self.until("The next video")
        self.play(GrowArrow(arrow), FadeIn(nxt, shift=LEFT * 0.2), run_time=0.8)
        self.wait(max(self.left() - 0.3, 0.1))
        self.wait(1.0)
