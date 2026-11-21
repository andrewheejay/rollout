"""Study series, video 6 of 6: EgoSwarm, part 3 (experiments, how much the numbers can
carry, and the series wrap-up).
Liu, Chen, Li, Li & Yin, "EgoSwarm: Learning Decentralized Robot Swarm Intelligence from
Human Swarm Demonstrations", arXiv 2611.20100 (15 Nov 2026).

Paper text: /private/tmp/claude-501/-Users-heejay-Desktop-rollout/58fe4b2b-b78a-471d-934f-1c0bc02250e5/scratchpad/papers/x2611/plain.txt
(Sec. 4; Appendix C failure analysis, Table C1; Appendix D task descriptions)

Table 1, success % over 30 trials per task:
  method                  MRFH  DCT   LSDOM  mean
  Local-Rule              20.0  26.7  10.0   18.9
  Independent VLA         43.3  46.7  36.7   42.2
  Dec-VLA-Comm            63.3  56.7  30.0   50.0
  Centralized Joint VLA   80.0  50.0  46.7   58.9
  EgoSwarm                80.0  73.3  63.3   72.2
Table 2, ablations and robustness:
  Robot-only              33.3  20.0  13.3   22.2
  50% human swarm data    63.3  46.7  50.0   53.3
  w/o SIT                 46.7  46.7  23.3   38.9
  w/o quality gate        56.7  36.7  43.3   45.6
  30% loss + 100 ms delay 76.7  70.0  53.3   66.7
  Full SwarmVLA           80.0  73.3  63.3   72.2
95% Wilson interval for 24/30 (80%): about 63% to 90%.

Each class is one clip. Each `##` line is the narration for the beat below it. The voice
sets the timing: a beat lasts at least as long as its line, and self.until("words") cues
an animation to the moment those words are spoken. `# VISUAL:` comments are the plan for
the beat; replace the `self.wait(0.1)` placeholders with the animation.

Render order: tasks, baselines, results, failures, ablations, runtime, critique, synthesis
"""

from manimlib import *
from raenimgl import *
from narration import Narrated
from random import seed

seed(41)
np.random.seed(41)

# Series palette, shared by all six study videos
HUMAN = "#FF9F5A"  # warm: people and human data
ROBOT = MINT  # robots and the learned policy (EgoSwarm in charts)
OBJ = "#D4B24C"  # shared objects (garment, box, wire harness)
STEEL = "#7D838C"
FAIL = "#E06C6C"
AGENT_A = "#FF9F5A"
AGENT_B = "#6FA8FF"
AGENT_C = "#C792EA"
RADIO = "#8FD3FF"
# Baselines in charts
RULE_C = "#7D838C"
INDEP_C = "#9AA0A6"
DECCOMM_C = "#6FA8FF"
CENTRAL_C = "#C792EA"
TEACHER = "#F2C94C"  # the swarm teacher (sees more)
EGO_C = ROBOT  # EgoSwarm in charts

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




# ------------------------------------------------------------ pieces for this video


def question_card(tag, words, width=10.6):
    box = RoundedRectangle(width=width, height=0.8, corner_radius=0.12).set_stroke(GREY_B, 1.5).set_fill(GREY_E, 0.5)
    name = Text(tag, font_size=26, weight=BOLD).set_color(ROBOT).move_to(box.get_left() + RIGHT * 0.5)
    text = Text(words, font_size=24).next_to(name, RIGHT, buff=0.35)
    return VGroup(box, text, name)


def task_title(tag, name, sub):
    head = VGroup(Text(tag, font_size=30, weight=BOLD).set_color(OBJ), Text(name, font_size=28)).arrange(RIGHT, buff=0.3)
    note = Text(sub, font_size=20).set_color(GREY_A)
    return VGroup(head, note).arrange(DOWN, buff=0.12).to_edge(UP, buff=0.35)


def basket_shape(width=1.3, height=0.8, color=GREY_B):
    body = Polygon([-width / 2, height / 2, 0], [width / 2, height / 2, 0], [width / 2 - 0.15, -height / 2, 0], [-width / 2 + 0.15, -height / 2, 0])
    body.set_stroke(color, 2).set_fill(GREY_E, 1)
    weave = VGroup(*[Line([-width / 2 + 0.1 + 0.05 * k, y, 0], [width / 2 - 0.1 - 0.05 * k, y, 0]) for k, y in enumerate((0.15, -0.05, -0.25))]).set_stroke(color, 1, opacity=0.5)
    return VGroup(body, weave)


def cart_top(width=2.2, height=1.5, color=GREY_B):
    """A cart seen from above: a deck, four wheels and a handle."""
    deck = RoundedRectangle(width=width, height=height, corner_radius=0.08).set_stroke(color, 2).set_fill(GREY_E, 1)
    wheels = VGroup(*[Rectangle(width=0.32, height=0.12).set_fill(GREY_D, 1).set_stroke(color, 1).move_to(deck.get_corner(c) + np.array([-0.3 * c[0], 0.0, 0])) for c in (UL, UR, DL, DR)])
    handle = Line(deck.get_corner(UR) + DOWN * 0.25, deck.get_corner(DR) + UP * 0.25).shift(RIGHT * 0.12).set_stroke(color, 4)
    return VGroup(wheels, deck, handle)


def lift_icon():
    """Two grippers holding a box level, seen from the front: [0] box, [1] grippers, [2] level line."""
    box = box_obj(1.6, 0.9)
    claws = VGroup()
    for side in (-1, 1):
        p = box.get_center() + RIGHT * side * (0.8 + 0.06)
        fingers = VGroup(*[Line(p + UP * dy, p + UP * dy + RIGHT * side * -0.18) for dy in (0.12, -0.12)]).set_stroke(ROBOT, 4)
        arm = Line(p, p + RIGHT * side * 0.7 + UP * 0.5).set_stroke(ROBOT, 7)
        claws.add(VGroup(arm, fingers))
    level = DashedLine(box.get_left() + LEFT * 0.9, box.get_right() + RIGHT * 0.9, dash_length=0.08).set_stroke(WHITE, 2)
    return VGroup(box, claws, level)


def handoff_gate():
    """Two conditions that must both hold before C may move the cart:
    [0] the panel, [1] the go arrow, [2] its label; `.lamps` are the two lights."""
    lamps = VGroup(*[Circle(radius=0.16).set_fill(GREY_D, 1).set_stroke(GREY_B, 2) for _ in range(2)])
    names = VGroup(Text("loading done", font_size=22), Text("path clear", font_size=22))
    rows = VGroup(*[VGroup(l, n).arrange(RIGHT, buff=0.25) for l, n in zip(lamps, names)]).arrange(DOWN, buff=0.3, aligned_edge=LEFT)
    frame = SurroundingRectangle(rows, buff=0.3).round_corners(0.12).set_stroke(GREY_B, 1.5)
    heading = Text("role change: C takes over", font_size=22).set_color(AGENT_C).next_to(frame, UP, buff=0.2)
    go = Arrow(frame.get_right(), frame.get_right() + RIGHT * 1.3, buff=0.1).set_color(ROBOT)
    go_label = Text("C moves the cart", font_size=18).set_color(ROBOT).next_to(go, DOWN, buff=0.1)
    group = VGroup(VGroup(heading, frame, rows), go, go_label)
    group.lamps = lamps
    return group


def cable_points(a, b1, b2, c, length=3.3, n=14):
    """Points along a hanging cable held at a, at b1 and b2, and at c. Between grasps it
    sags like a parabola, less when the grasps are far apart; past the ends it hangs down."""
    def sag(p, q):
        d = np.linalg.norm(q - p)
        return max(np.sqrt(max(length ** 2 - d ** 2, 0.0)) * 0.5, 0.05)

    def span(p, q, depth, first=True):
        ts = np.linspace(0, 1, n)[0 if first else 1:]
        return [p + (q - p) * t + DOWN * 4 * depth * t * (1 - t) for t in ts]

    tail_a = [a + np.array([-0.5 * t, -0.55 * t * t, 0]) for t in np.linspace(1, 0, 6)]
    tail_c = [c + np.array([0.5 * t, -0.55 * t * t, 0]) for t in np.linspace(0, 1, 6)][1:]
    points = tail_a + span(a, b1, sag(a, b1), False) + span(b1, b2, 0.03, False) + span(b2, c, sag(b2, c), False) + tail_c
    return points


def trial_grid(n=30, cols=6, side=0.3, wins=None, win_color=ROBOT, loss_color=FAIL):
    grid = VGroup(*[Square(side_length=side) for _ in range(n)]).arrange_in_grid(n // cols, cols, buff=0.06)
    grid.set_stroke(GREY_B, 1.2).set_fill(GREY_E, 1)
    if wins is not None:
        for k, sq in enumerate(grid):
            colour = win_color if k < wins else loss_color
            sq.set_fill(colour, 0.85).set_stroke(colour)
    return grid


def think_bubble(words, font_size=18):
    text = Text(words, font_size=font_size)
    cloud = RoundedRectangle(width=text.get_width() + 0.4, height=text.get_height() + 0.3, corner_radius=0.18)
    cloud.set_stroke(GREY_A, 1.5).set_fill(GREY_E, 0.9).move_to(text)
    dots = VGroup(Circle(radius=0.06), Circle(radius=0.04)).set_stroke(GREY_A, 1.2).set_fill(GREY_E, 0.9)
    dots[0].next_to(cloud, DOWN, buff=0.06).shift(LEFT * 0.2)
    dots[1].next_to(dots[0], DOWN, buff=0.04).shift(LEFT * 0.1)
    return VGroup(dots, cloud, text)


def occluded_view(center, w=4.4, h=3.0):
    """What B's head camera sees during a handover: the handover area (`.zone`), and
    `.blockers`, an arm and a cloth in front of it."""
    center = np.array(center, dtype=float)
    frame = Rectangle(width=w, height=h).set_fill("#10151A", 1).set_stroke(GREY_B, 1.5).move_to(center)
    table = Rectangle(width=w, height=h * 0.4).set_fill("#262626", 1).set_stroke(width=0).align_to(frame, DOWN).set_x(center[0])
    zone = DashedVMobject(Circle(radius=0.6), num_dashes=24).set_stroke(GREY_A, 2).move_to(center + DOWN * 0.1)
    zone_name = Text("handover area", font_size=16).set_color(GREY_A).next_to(zone, DOWN, buff=0.08)
    arm = VGroup(
        Line(frame.get_corner(UL) + RIGHT * 0.3, center + LEFT * 0.2 + UP * 0.3),
        Line(center + LEFT * 0.2 + UP * 0.3, center + RIGHT * 0.25 + DOWN * 0.05),
    ).set_stroke(ROBOT, 22)
    arm_core = arm.copy().set_stroke(HULL, 16)
    cloth = garment(1.5, 1.0, seed=6).move_to(center + RIGHT * 0.5 + DOWN * 0.35)
    group = VGroup(frame, table, zone, zone_name)
    group.zone = zone
    group.blockers = VGroup(VGroup(arm, arm_core), cloth)
    return group


def held_box(left_hand, right_hand, width=1.6, height=0.9):
    """A box held by its two sides: centred between the hands and tilted with them."""
    d = right_hand - left_hand
    angle = np.arctan2(d[1], d[0])
    return box_obj(width, height).rotate(angle).move_to((left_hand + right_hand) / 2)


def cart_front(width=2.4):
    deck = Rectangle(width=width, height=0.16).set_fill(GREY_D, 1).set_stroke(GREY_B, 1.5)
    wheels = VGroup(*[Circle(radius=0.14).set_fill("#151515", 1).set_stroke(GREY_B, 1.5) for _ in range(2)]).arrange(RIGHT, buff=width - 0.7)
    wheels.next_to(deck, DOWN, buff=0.02)
    handle = Line(deck.get_right(), deck.get_right() + UP * 0.8 + RIGHT * 0.15).set_stroke(GREY_B, 4)
    return VGroup(wheels, deck, handle)


def crossed_harness(width=5.4, height=1.9):
    ts = np.linspace(-PI, PI, 90)
    xs, ys = 1.0 * ts - 1.6 * np.sin(ts), -1.6 * np.cos(ts)
    xs = (xs - xs.min()) / (xs.max() - xs.min()) * width - width / 2
    ys = ys / (ys.max() - ys.min()) * height
    return harness([[x, y, 0] for x, y in zip(xs, ys)])


def loop_icon(words, colour=ROBOT, radius=0.38):
    ring = Arc(start_angle=PI / 2 + 0.35, angle=TAU - 0.7, radius=radius).set_stroke(colour, 4)
    tip = ArrowTip(angle=PI + 0.35, width=0.18, length=0.18).set_fill(colour, 1).move_to(ring.get_end())
    spin = VGroup(ring, tip)
    label = Text(words, font_size=16).set_color(colour).move_to(ring.get_arc_center() if hasattr(ring, "get_arc_center") else ring.get_center())
    return VGroup(spin, label)


def stat_card(big, line, sub, colour, width=3.7):
    box = RoundedRectangle(width=width, height=2.1, corner_radius=0.15).set_stroke(colour, 1.6).set_fill(colour, 0.06)
    texts = VGroup(Text(big, font_size=40).set_color(colour), Text(line, font_size=18), Text(sub, font_size=15).set_color(GREY_B)).arrange(DOWN, buff=0.14)
    return VGroup(box, texts.move_to(box))


def interval_row(axis, centre, low, high, colour, y):
    """A point estimate with an interval, drawn over a 0-100% axis at height y:
    [0] the point, [1] the interval bar with end caps."""
    a, b, c = axis.n2p(low), axis.n2p(high), axis.n2p(centre)
    bar = VGroup(
        Line([a[0], y, 0], [b[0], y, 0]).set_stroke(colour, 5),
        Line([a[0], y - 0.15, 0], [a[0], y + 0.15, 0]).set_stroke(colour, 3),
        Line([b[0], y - 0.15, 0], [b[0], y + 0.15, 0]).set_stroke(colour, 3),
    ).set_opacity(0.75)
    dot = Dot([c[0], y, 0], radius=0.11).set_fill(WHITE, 1).set_stroke(colour, 3)
    return VGroup(dot, bar)


def whisker(chart, k, half):
    """A schematic error bar of +-half points on bar k of a Bars chart."""
    top = chart.bars[k].get_top()
    d = chart.h * half / 100
    return VGroup(
        Line(top + DOWN * d, top + UP * d),
        Line(top + DOWN * d + LEFT * 0.14, top + DOWN * d + RIGHT * 0.14),
        Line(top + UP * d + LEFT * 0.14, top + UP * d + RIGHT * 0.14),
    ).set_stroke(WHITE, 2.5)


def limit_row(icon, words):
    icon_box = VGroup(icon).set_height(min(icon.get_height(), 0.55))
    holder = Square(side_length=0.9).set_stroke(width=0).move_to(icon_box)
    return VGroup(VGroup(holder, icon_box), Text(words, font_size=26)).arrange(RIGHT, buff=0.35)


# ---------------------------------------- the other two papers, for the series wrap-up
# Colours from the first two study videos: the two people of the 2022 assembly paper, and
# its action colours; CoCarry's carriers are drawn with that video's Figure, copied below.
LEAD = "#FF9F5A"
ASSIST = "#6FA8FF"
HANDOVER_C = "#A0A0A0"
MOVE_C = "#3DBE6B"
SCREW_C = "#C9A227"
HOLD_C = "#4FD8E8"
GLOW = "#FFF1B8"  # the relation between agents, in the wrap-up


def box_side(width, height, opacity=0.3, color=OBJ):
    """The shared box seen from the side."""
    return Rectangle(width=width, height=height).set_fill(color, opacity).set_stroke(color, 3)


def as_fn(g):
    return g if callable(g) else (lambda x, g=g: g)


def unit(v):
    v = np.array(v, dtype=float)
    n = np.linalg.norm(v)
    return v / n if n > 1e-9 else np.array([1.0, 0.0, 0.0])


def turn(v, angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1], 0.0])


def two_link(root, target, a, b, prefer):
    """The middle joint and the end of a two-link limb reaching from root toward target,
    bent toward `prefer`. Out of reach, the limb points straight at the target."""
    root, target = np.array(root, dtype=float), np.array(target, dtype=float)
    d = np.clip(np.linalg.norm(target - root), abs(a - b) + 1e-4, a + b - 1e-4)
    u = unit(target - root)
    bend = np.arccos(np.clip((a * a + d * d - b * b) / (2 * a * d), -1, 1))
    mid = max((root + a * turn(u, s * bend) for s in (1, -1)), key=lambda p: np.dot(p - root, prefer))
    return mid, mid + b * unit(target - mid)


HUMAN_BODY = dict(thigh=0.245, shin=0.235, torso=0.29, neck=0.04, head=0.065, upper=0.17, fore=0.16, foot=0.075, ankle=0.035)
ROBOT_BODY = dict(thigh=0.23, shin=0.23, torso=0.29, neck=0.035, head=0.07, upper=0.14, fore=0.135, foot=0.09, ankle=0.04)


class Figure:
    """A person (round joints) or a humanoid robot (blocky), seen from the side.

    Posed by where its pelvis, hands and feet go: each arm and leg is solved as a
    two-link limb. `facing` is +1 for right, -1 for left. A pose is a dict of landmark
    points (pelvis, neck, shoulder, head, elbow_n/f, hand_n/f, knee_n/f, ankle_n/f, toe_n/f),
    where n is the near side and f the far side.
    """

    def __init__(self, kind="human", color=LEAD, height=2.4, facing=1):
        self.kind, self.color, self.H, self.facing = kind, color, height, facing
        self.body = HUMAN_BODY if kind == "human" else ROBOT_BODY

    def size(self, part):
        return self.body[part] * self.H

    def standing(self, bend=0.96):
        """Pelvis height above the ground when standing."""
        return (self.size("thigh") + self.size("shin")) * bend + self.size("ankle")

    def solve(self, pelvis, hands, feet, lean=0.0):
        f = self.facing
        pelvis = np.array(pelvis, dtype=float)
        up = turn(UP, -f * lean)
        neck = pelvis + up * self.size("torso")
        shoulder = neck - up * 0.03 * self.H
        lm = dict(pelvis=pelvis, neck=neck, shoulder=shoulder, up=up, head=neck + up * (self.size("neck") + self.size("head")))
        for tag, target in zip("nf", hands):
            lm["elbow_" + tag], lm["hand_" + tag] = two_link(shoulder, target, self.size("upper"), self.size("fore"), DOWN - f * RIGHT * 0.5)
        for tag, target in zip("nf", feet):
            lm["knee_" + tag], lm["ankle_" + tag] = two_link(pelvis, target, self.size("thigh"), self.size("shin"), f * RIGHT)
            lm["toe_" + tag] = lm["ankle_" + tag] + f * RIGHT * self.size("foot") + DOWN * self.size("ankle") * 0.7
        return lm

    def gait(self, x, walked, ground_fn, step=None):
        """Ankle points for a figure whose pelvis is at x after walking `walked` units
        (negative: to the left). Each foot is planted half the time and swings the rest."""
        g = as_fn(ground_fn)
        L = step or 0.17 * self.H
        d, sign = abs(walked), (1 if walked >= 0 else -1)
        feet = []
        for i in (0, 1):
            p = d / (2 * L) + 0.5 * i
            k = np.floor(p)
            frac = p - k
            plant = 2 * L * k - L * i + L / 2
            if frac < 0.5:
                pos, lift = plant, 0.0
            else:
                u = (frac - 0.5) / 0.5
                pos, lift = plant + 2 * L * smooth(u), 0.06 * self.H * np.sin(PI * u)
            fx = x + sign * (pos - d)
            feet.append(np.array([fx, g(fx) + self.size("ankle") + lift, 0.0]))
        return feet

    def pose_at(self, x, ground_fn, hands=None, walked=0.0, lean=0.06, crouch=0.0, grip=1.0, feet=None, step=None):
        """Standing (or walking) with the pelvis above x; hands go to `hands`, or hang."""
        f, H, g = self.facing, self.H, as_fn(ground_fn)
        feet = feet or self.gait(x, walked, g, step)
        floor = min(g(p[0]) for p in feet)
        pelvis = np.array([x, floor + self.standing() - crouch * H, 0.0])
        relaxed = (pelvis + np.array([f * 0.05 * H, -0.12 * H, 0]), pelvis + np.array([-f * 0.03 * H, -0.12 * H, 0]))
        if hands is None:
            hands = relaxed
        elif grip < 1:
            hands = tuple(interpolate(r, np.array(h, dtype=float), grip) for r, h in zip(relaxed, hands))
        return self.solve(pelvis, hands, feet, lean)

    def holding(self, point, ground_fn, gap=None, far_dy=0.045, **kwargs):
        """Hands on the box face at `point`, standing `gap` back from it."""
        f, H = self.facing, self.H
        gap = (0.2 if self.kind == "human" else 0.13) * H if gap is None else gap
        e = np.array(point, dtype=float)
        hands = (e, e + np.array([f * 0.015 * H, far_dy * H, 0]))
        return self.pose_at(e[0] - f * gap, ground_fn, hands=hands, **kwargs)

    def draw(self, lm, opacity=1.0, color=None):
        c = color or self.color
        H, f = self.H, self.facing
        robot = self.kind == "robot"
        far = interpolate_color(c, BLACK, 0.5)
        w = 10 * H / 2.4

        def limb(p, q, col):
            if robot:
                d = unit(q - p)
                n = np.array([-d[1], d[0], 0.0]) * 0.027 * H
                return Polygon(p + n, q + n, q - n, p - n).set_fill(col, 1).set_stroke(BLACK, 1)
            return Line(p, q).set_stroke(col, w)

        def joint(p, col):
            if robot:
                return Square(side_length=0.048 * H).set_fill(BLACK, 1).set_stroke(col, 2).move_to(p)
            return Circle(radius=0.021 * H).set_fill(BLACK, 1).set_stroke(col, 2).move_to(p)

        def foot(tag, col):
            a, t = lm["ankle_" + tag], lm["toe_" + tag]
            if robot:
                return limb(a - f * RIGHT * 0.035 * H, t, col)
            return Line(a, t).set_stroke(col, w * 0.8)

        def hand(tag, col):
            p = lm["hand_" + tag]
            if robot:
                return Square(side_length=0.045 * H).set_fill(col, 1).set_stroke(BLACK, 1).move_to(p)
            return Dot(p, radius=0.028 * H).set_fill(col, 1)

        def side(tag, col):
            return VGroup(
                limb(lm["pelvis"], lm["knee_" + tag], col), limb(lm["knee_" + tag], lm["ankle_" + tag], col), foot(tag, col),
                limb(lm["shoulder"], lm["elbow_" + tag], col), limb(lm["elbow_" + tag], lm["hand_" + tag], col), hand(tag, col),
                joint(lm["knee_" + tag], col), joint(lm["elbow_" + tag], col),
            )

        up = lm["up"]
        if robot:
            right = np.array([up[1], -up[0], 0.0]) * 0.085 * H
            lo, hi = lm["pelvis"] - up * 0.03 * H, lm["neck"] + up * 0.01 * H
            torso = Polygon(lo + right, hi + right, hi - right, lo - right).set_fill("#0E1F1A" if c == ROBOT else "#1A1A1A", 1).set_stroke(c, 3)
            head = Square(side_length=0.13 * H).rotate(-f * np.arcsin(np.clip(up[0] * -f, -1, 1))).set_fill(c, 1).set_stroke(BLACK, 1).move_to(lm["head"])
            visor = Rectangle(width=0.06 * H, height=0.028 * H).set_fill(BLACK, 1).set_stroke(width=0).move_to(lm["head"] + f * RIGHT * 0.03 * H + up * 0.01 * H)
            core = VGroup(torso, head, visor)
        else:
            core = VGroup(
                Line(lm["pelvis"], lm["neck"]).set_stroke(c, w * 1.6),
                Circle(radius=self.size("head")).set_fill(c, 1).set_stroke(width=0).move_to(lm["head"]),
            )
        parts = VGroup(side("f", far), core, side("n", c), joint(lm["pelvis"], c), joint(lm["shoulder"], c))
        if opacity < 1:
            for m in parts.family_members_with_points():
                m.set_fill(opacity=m.get_fill_opacity() * opacity, recurse=False)
                m.set_stroke(opacity=m.get_stroke_opacity() * opacity, recurse=False)
        return parts

    def still(self, lm, **kwargs):
        return self.draw(lm, **kwargs)


def carried(f1, f2, center, size, ground_fn, tilt=0.0, walked=0.0, kw1=None, kw2=None, opacity=0.3):
    """A side-view box held at its two ends: f1 (facing right) on the left, f2 on the right.
    Returns the box and both poses."""
    w, h = size
    c = np.array(center, dtype=float)
    d = np.array([np.cos(tilt), np.sin(tilt), 0.0])
    box = box_side(w, h, opacity).rotate(tilt).move_to(c)
    lm1 = f1.holding(c - d * w / 2, ground_fn, walked=walked, **(kw1 or {}))
    lm2 = f2.holding(c + d * w / 2, ground_fn, walked=walked, **(kw2 or {}))
    return box, lm1, lm2


def pair_picture(f1, f2, center, size, ground_fn, **kwargs):
    box, a, b = carried(f1, f2, center, size, ground_fn, **kwargs)
    return VGroup(box, f1.draw(a), f2.draw(b))



def plan_graph(width=3.6, height=1.3):
    """The 2022 paper's task graph: Begin, two chains of handover, move, screw, then the end."""
    begin = Dot(radius=0.08).set_fill(GREY_A, 1).move_to(LEFT * width / 2)
    end = Dot(radius=0.08).set_fill(GREY_A, 1).move_to(RIGHT * width / 2)
    xs = np.linspace(-width / 2 + width * 0.23, width / 2 - width * 0.23, 3)
    nodes = VGroup()
    lines = VGroup()
    for y in (height / 4, -height / 4):
        row = VGroup(*[RoundedRectangle(width=0.5, height=0.24, corner_radius=0.05).set_fill(c, 1).set_stroke(width=0).move_to([x, y, 0]) for x, c in zip(xs, (HANDOVER_C, MOVE_C, SCREW_C))])
        nodes.add(row)
        points = [begin.get_center()] + [n.get_center() for n in row] + [end.get_center()]
        lines.add(*[Line(a, b) for a, b in zip(points, points[1:])])
    lines.set_stroke(GREY_B, 1.5)
    return VGroup(lines, nodes, begin, end)


def interval_bars(rows, width=3.6, height=0.32, gap=0.5, total=5.0):
    """Timing bars, one row each: (label, start, end, colour)."""
    unit = width / total
    group = VGroup()
    for k, (label, a, b, colour) in enumerate(rows):
        y = -k * gap
        bar = Rectangle(width=(b - a) * unit, height=height).set_fill(colour, 1).set_stroke(BLACK, 1)
        bar.move_to([-width / 2 + a * unit, y, 0], aligned_edge=LEFT)
        name = Text(label, font_size=15).set_color(GREY_A).next_to(bar, UP, buff=0.05).align_to(bar, LEFT)
        group.add(VGroup(bar, name))
    return group


def glow(mob, colour=GLOW):
    """A soft halo behind a line or shape: the relation, lit up."""
    halo = VGroup()
    for width, opacity in ((16, 0.12), (9, 0.25), (4, 0.9)):
        halo.add(mob.copy().set_fill(opacity=0).set_stroke(colour, width, opacity=opacity))
    return halo


# Table 1 and Table 2 of the paper: success % over 30 trials per task (MRFH, DCT, LSDOM, mean)
METHODS = ["Local-Rule", "Independent VLA", "Dec-VLA-Comm", "Centralized Joint VLA", "EgoSwarm"]
SHORT = ["Local-Rule", "Independent\nVLA", "Dec-VLA-\nComm", "Centralized\nJoint VLA", "EgoSwarm"]
METHOD_C = [RULE_C, INDEP_C, DECCOMM_C, CENTRAL_C, ROBOT]
TABLE1 = [
    [20.0, 26.7, 10.0, 18.9],
    [43.3, 46.7, 36.7, 42.2],
    [63.3, 56.7, 30.0, 50.0],
    [80.0, 50.0, 46.7, 58.9],
    [80.0, 73.3, 63.3, 72.2],
]
VARIANTS = ["Robot-only", "50% human\nswarm data", "w/o SIT", "w/o quality\ngate", "30% loss +\n100 ms delay", "Full\nSwarmVLA"]
TABLE2 = [
    [33.3, 20.0, 13.3, 22.2],
    [63.3, 46.7, 50.0, 53.3],
    [46.7, 46.7, 23.3, 38.9],
    [56.7, 36.7, 43.3, 45.6],
    [76.7, 70.0, 53.3, 66.7],
    [80.0, 73.3, 63.3, 72.2],
]
TASKS = ["MRFH", "DCT", "LSDOM"]


def lines_text(words, font_size=18, color=GREY_A):
    """Text that may hold \\n line breaks, centred line by line."""
    return VGroup(*[Text(w, font_size=font_size).set_color(color) for w in words.split("\n")]).arrange(DOWN, buff=0.06)


class Bars(VGroup):
    """The chart style of this video: vertical bars on a 0-100% scale, with dashed lines at
    50% and 100%, names under the bars and values above them."""

    def __init__(self, values, names, colors, height=3.6, bar_w=0.95, gap=0.65, name_size=18, value_size=24, fills=None):
        super().__init__()
        self.h = height
        n = len(values)
        span = n * bar_w + (n - 1) * gap
        xs = [-span / 2 + bar_w / 2 + k * (bar_w + gap) for k in range(n)]
        left, right = -span / 2 - 0.35, span / 2 + 0.35
        self.axis = Line([left, 0, 0], [right, 0, 0]).set_stroke(GREY_C, 2)
        self.grid = VGroup()
        for v in (50, 100):
            y = height * v / 100
            self.grid.add(DashedLine([left, y, 0], [right, y, 0], dash_length=0.08).set_stroke(GREY_D, 1.2))
            self.grid.add(Text(f"{v}%", font_size=16).set_color(GREY_C).next_to([left, y, 0], LEFT, buff=0.12))
        self.bars = VGroup()
        self.names = VGroup()
        self.numbers = VGroup()
        for k, (v, name, colour) in enumerate(zip(values, names, colors)):
            bar = Rectangle(width=bar_w, height=max(height * v / 100, 0.001)).set_stroke(width=0)
            bar.set_fill(colour, (fills[k] if fills else 0.9))
            bar.move_to([xs[k], 0, 0], aligned_edge=DOWN)
            self.bars.add(bar)
            self.names.add(lines_text(name, name_size).next_to([xs[k], 0, 0], DOWN, buff=0.18))
            self.numbers.add(Text(f"{v:.1f}", font_size=value_size).set_color(colour).next_to(bar, UP, buff=0.1))
        self.add(self.grid, self.axis, self.bars, self.names, self.numbers)

    def frame_parts(self):
        return VGroup(self.grid, self.axis, self.names)

    def grow(self, k, **kwargs):
        return AnimationGroup(GrowFromEdge(self.bars[k], DOWN), FadeIn(self.numbers[k], shift=UP * 0.1), **kwargs)


class GroupedBars(VGroup):
    """Bars in groups (one group per task, one bar per method), same style as Bars."""

    def __init__(self, table, colors, group_names, height=3.4, bar_w=0.34, inner=0.05, outer=0.8, value_size=18):
        super().__init__()
        n_groups, n_bars = len(group_names), len(table)
        group_w = n_bars * bar_w + (n_bars - 1) * inner
        span = n_groups * group_w + (n_groups - 1) * outer
        left, right = -span / 2 - 0.35, span / 2 + 0.35
        self.axis = Line([left, 0, 0], [right, 0, 0]).set_stroke(GREY_C, 2)
        self.grid = VGroup()
        for v in (50, 100):
            y = height * v / 100
            self.grid.add(DashedLine([left, y, 0], [right, y, 0], dash_length=0.08).set_stroke(GREY_D, 1.2))
            self.grid.add(Text(f"{v}%", font_size=16).set_color(GREY_C).next_to([left, y, 0], LEFT, buff=0.12))
        self.groups = VGroup()
        self.numbers = VGroup()
        self.names = VGroup()
        for g in range(n_groups):
            x0 = -span / 2 + g * (group_w + outer)
            bars = VGroup()
            nums = VGroup()
            for m in range(n_bars):
                v = table[m][g]
                bar = Rectangle(width=bar_w, height=max(height * v / 100, 0.001)).set_stroke(width=0).set_fill(colors[m], 0.9)
                bar.move_to([x0 + bar_w / 2 + m * (bar_w + inner), 0, 0], aligned_edge=DOWN)
                bars.add(bar)
                nums.add(Text(f"{v:.1f}", font_size=value_size).set_color(colors[m]).next_to(bar, UP, buff=0.08))
            self.groups.add(bars)
            self.numbers.add(nums)
            self.names.add(Text(group_names[g], font_size=22).set_color(GREY_A).next_to(bars, DOWN, buff=0.2).set_y(-0.3))
        # The numbers move with the chart but are shown one by one: fade in only what is needed
        self.add(self.grid, self.axis, self.groups, self.names, self.numbers)

    def frame_parts(self):
        return VGroup(self.grid, self.axis, self.names)


def legend(names, colors, font_size=18):
    items = VGroup()
    for name, colour in zip(names, colors):
        swatch = Square(side_length=0.22).set_fill(colour, 0.9).set_stroke(width=0)
        items.add(VGroup(swatch, Text(name, font_size=font_size).set_color(GREY_A)).arrange(RIGHT, buff=0.12))
    return items.arrange(RIGHT, buff=0.4)


def baseline_card(name, colour, picture, lines, width=3.25, height=4.3):
    """[0] the card, [1] name, [2] picture, [3] description."""
    box = RoundedRectangle(width=width, height=height, corner_radius=0.15).set_stroke(colour, 1.8).set_fill(colour, 0.06)
    title = Text(name, font_size=22).set_color(colour)
    if title.get_width() > width - 0.3:
        title.set_width(width - 0.3)
    title.move_to(box.get_top() + DOWN * 0.4)
    picture.move_to(box.get_center() + UP * 0.15)
    words = VGroup(*[Text(l, font_size=16).set_color(GREY_A) for l in lines]).arrange(DOWN, buff=0.08).move_to(box.get_bottom() + UP * 0.6)
    return VGroup(box, title, picture, words)


def rules_icon():
    rows = VGroup(*[Text(t, font_size=17).set_color(GREY_A) for t in ("if condition 1:", "    do step 1", "if condition 2:", "    do step 2")])
    rows.arrange(DOWN, buff=0.1, aligned_edge=LEFT)
    for k in (1, 3):
        rows[k].shift(RIGHT * 0.3)
    frame = SurroundingRectangle(rows, buff=0.2).round_corners(0.1).set_stroke(RULE_C, 1.5).set_fill(BLACK, 1)
    return VGroup(frame, rows)


def team_icon(linked=True, size=0.62):
    """Three robots from above; `.links` are the message links, `.cuts` crosses on them."""
    spots = [np.array([-0.85, -0.55, 0]), np.array([0.85, -0.55, 0]), np.array([0.0, 0.75, 0])]
    bots = VGroup(*[bot_top(l, size).move_to(p) for l, p in zip("ABC", spots)])
    links = VGroup(*[radio_link(spots[i], spots[j], opacity=0.9 if linked else 0.35) for i, j in ((0, 1), (1, 2), (2, 0))])
    for link in links:
        link.scale(0.55)
    group = VGroup(links, bots)
    group.links = links
    group.cuts = VGroup(*[Cross(Square(side_length=0.22).move_to(l.get_center()), stroke_width=[0, 4, 0]).set_stroke(FAIL) for l in links])
    return group


def central_icon():
    big = network(CENTRAL_C, 1.6, 1.0)
    views = VGroup(*[camera_view(0.6, 0.38, seed=k) for k in range(3)]).arrange(RIGHT, buff=0.12).next_to(big, UP, buff=0.35)
    bots = VGroup(*[bot_top(l, 0.42) for l in "ABC"]).arrange(RIGHT, buff=0.3).next_to(big, DOWN, buff=0.35)
    ins = VGroup(*[Line(v.get_bottom(), big.get_top()).set_stroke(GREY_B, 1.2) for v in views])
    outs = VGroup(*[Line(big.get_bottom(), b.get_top()).set_stroke(CENTRAL_C, 1.2) for b in bots])
    return VGroup(ins, outs, views, big, bots)


def bubble(lines, colour=GREY_A, font_size=20):
    words = VGroup(*[Text(l, font_size=font_size) for l in lines]).arrange(DOWN, buff=0.1)
    box = RoundedRectangle(width=words.get_width() + 0.6, height=words.get_height() + 0.5, corner_radius=0.2)
    box.set_stroke(colour, 1.5).set_fill(GREY_E, 0.8).move_to(words)
    corner = box.get_corner(DL) + RIGHT * 0.6
    tail = Polygon(corner, corner + RIGHT * 0.4, corner + DOWN * 0.35 + LEFT * 0.1).set_stroke(colour, 1.5).set_fill(GREY_E, 0.8)
    return VGroup(tail, box, words)


class tasks(Narrated, InteractiveScene, Scene2D):
    def construct(self):
        ## This last video looks at EgoSwarm's experiments: what was tested, what the
        ## numbers say, and how much weight they can carry.
        series = Text("EgoSwarm, part 3", font_size=28).set_color(GREY_A)
        name = Text("experiments", font_size=64).set_color(ROBOT)
        heading = VGroup(series, name).arrange(DOWN, buff=0.22).move_to(UP * 1.6)
        asks = VGroup(*[card(t, c, 24, height=0.62) for t, c in (("what was tested", GREY_B), ("what the numbers say", ROBOT), ("how much weight they can carry", GREY_A))])
        asks.arrange(RIGHT, buff=0.35).move_to(DOWN * 0.9)
        self.play(FadeIn(series, shift=DOWN * 0.15), Write(name), run_time=1.0)
        for k, cue in enumerate(("what was tested", "what the numbers", "how much weight")):
            self.until(cue)
            self.play(FadeIn(asks[k], shift=UP * 0.15), run_time=0.5)
        self.wait(max(self.left() - 0.3, 0.1))

        ## The paper asks four questions. Does EgoSwarm improve decentralized collaboration?
        ## Does human swarm data help, when the robot data is fixed? What do the tokens and
        ## the quality gate contribute, and how robust is it? And is the reconstruction
        ## accurate enough, and fast enough, for real use?
        questions = VGroup(*[question_card(n, t) for n, t in (
            ("Q1", "Does EgoSwarm improve decentralized collaboration?"),
            ("Q2", "Does human swarm data help, with the robot data fixed?"),
            ("Q3", "What do the tokens and the quality gate contribute? How robust is it?"),
            ("Q4", "Is the reconstruction accurate enough, and fast enough, for real use?"),
        )]).arrange(DOWN, buff=0.25, aligned_edge=LEFT).move_to(DOWN * 0.35)
        four = Text("four questions", font_size=36).to_edge(UP, buff=0.5)
        self.play(FadeOut(VGroup(heading, asks), shift=UP * 0.3), FadeIn(four, shift=DOWN * 0.15), run_time=0.7)
        for k, cue in enumerate(("Does EgoSwarm", "Does human swarm", "What do the tokens", "And is the reconstruction")):
            if k:
                hold_until(self, cue, questions[k - 1][2])
            self.until(cue)
            self.play(FadeIn(questions[k], shift=RIGHT * 0.2), run_time=0.5)
        self.play(*[Indicate(q[1], color=ROBOT, scale_factor=1.02) for q in questions[3:]], run_time=max(self.left() - 0.2, 0.5))

        ## There are three tasks, each with three robots. The first is Multi-Robot Flexible
        ## Handover, which is laundry sorting. Robot A picks up a garment and hands it to B,
        ## B passes it to C, and C puts it in the right basket.
        F = -2.7
        floor = Line([-7.2, F, 0], [7.2, F, 0]).set_stroke(GREY_C, 2)
        A = Bot(x=-4.1, floor=F, letter="A", h=2.4)
        B = Bot(x=-0.75, floor=F, letter="B", h=2.4)
        C = Bot(x=2.6, floor=F, letter="C", h=2.4)
        stand = Rectangle(width=1.1, height=1.0).set_fill(GREY_E, 1).set_stroke(GREY_B, 1.5).move_to([-6.2, F + 0.5, 0])
        cloth = garment(0.75, 0.55, seed=2).move_to(stand.get_top() + UP * 0.2)
        basket = basket_shape().move_to([5.3, F + 0.4, 0])
        basket_name = Text("basket", font_size=16).set_color(GREY_B).next_to(basket, DOWN, buff=0.08)
        title = task_title("MRFH", "Multi-Robot Flexible Handover", "laundry sorting")
        three = Text("3 tasks · 3 robots each", font_size=30).to_edge(UP, buff=0.5)
        self.play(FadeOut(VGroup(four, questions)), FadeIn(three), run_time=0.6)
        hold_until(self, "The first", three, scale=1.1)
        self.play(FadeOut(three), FadeIn(title, shift=DOWN * 0.15), FadeIn(floor), FadeIn(stand), FadeIn(cloth), FadeIn(basket), FadeIn(basket_name), run_time=0.8)
        self.add(A.mob, B.mob, C.mob)
        self.play(*[FadeIn(b.mob) for b in (A, B, C)], run_time=0.5)
        p1 = np.array([-2.42, -0.95, 0])
        p2 = np.array([0.92, -0.95, 0])
        hang = DOWN * 0.3
        hold_until(self, "Robot A picks", title[0][0], cloth)
        self.play(*A.to(0, cloth.get_top() + UP * 0.02, grip=1.0), run_time=0.6)
        self.play(A.grip(0, 0.12), run_time=0.25)
        cloth.add_updater(lambda m: m.move_to(A.hand(0) + hang))
        self.play(*A.to(0, [-4.6, -0.7, 0]), run_time=0.5)
        self.until("hands it to B")
        cloth.clear_updaters()
        self.play(*A.to(0, [-5.0, -1.6, 0]), *A.to(1, p1 + LEFT * 0.1, grip=0.12), cloth.animate.move_to(p1 + LEFT * 0.1 + hang), run_time=0.7)
        cloth.add_updater(lambda m: m.move_to(A.hand(1) + hang))
        self.play(*B.to(0, p1 + RIGHT * 0.12, grip=1.0), run_time=0.45)
        self.play(B.grip(0, 0.12), run_time=0.2)
        self.play(A.grip(1, 1.0), run_time=0.2)
        cloth.clear_updaters()
        cloth.add_updater(lambda m: m.move_to(B.hand(0) + hang))
        self.play(*A.to(1, [-3.5, -1.7, 0]), run_time=0.4)
        self.until("B passes it")
        cloth.clear_updaters()
        self.play(*B.to(0, [-1.5, -1.7, 0]), *B.to(1, p2 - RIGHT * 0.1, grip=0.12), cloth.animate.move_to(p2 - RIGHT * 0.1 + hang), run_time=0.6)
        cloth.add_updater(lambda m: m.move_to(B.hand(1) + hang))
        self.play(*C.to(0, p2 + RIGHT * 0.12, grip=1.0), run_time=0.45)
        self.play(C.grip(0, 0.12), run_time=0.2)
        self.play(B.grip(1, 1.0), run_time=0.2)
        cloth.clear_updaters()
        cloth.add_updater(lambda m: m.move_to(C.hand(0) + hang))
        self.play(*B.to(1, [0.0, -1.7, 0]), run_time=0.35)
        self.until("C puts it")
        cloth.clear_updaters()
        self.play(*C.to(0, [2.0, -1.7, 0]), *C.to(1, basket.get_top() + UP * 0.55, grip=0.12), cloth.animate.move_to(basket.get_top() + UP * 0.55 + hang), run_time=0.7)
        self.play(C.grip(1, 1.0), cloth.animate.move_to(basket.get_center() + UP * 0.1).scale(0.8), run_time=0.5)
        self.wait(max(self.left() - 0.3, 0.1))

        ## Every handover has to be timed: release only after the receiver has a stable
        ## grasp.
        # Replay the first handover up close
        cloth2 = garment(0.75, 0.55, seed=2).move_to(p1 + LEFT * 0.1 + hang)
        steps_ = VGroup(
            Text("1  B grips", font_size=22).set_color(AGENT_B),
            Text("2  then A lets go", font_size=22).set_color(AGENT_A),
        ).arrange(DOWN, buff=0.15, aligned_edge=LEFT)
        frame = self.frame
        self.play(
            frame.animate.set_width(7.0).move_to(p1 + DOWN * 0.35),
            *A.to(1, p1 + LEFT * 0.1, grip=0.12), *B.to(0, p1 + RIGHT * 0.9, grip=1.0),
            FadeIn(cloth2), run_time=0.8,
        )
        steps_.scale(0.5).next_to(p1, UP, buff=0.9)
        cloth2.add_updater(lambda m: m.move_to(A.hand(1) + hang))
        self.until("release only")
        self.play(*B.to(0, p1 + RIGHT * 0.12), run_time=0.4)
        self.play(B.grip(0, 0.12), FadeIn(steps_[0]), run_time=0.4)
        self.until("only after")
        self.play(A.grip(1, 1.0), FadeIn(steps_[1]), run_time=0.4)
        cloth2.clear_updaters()
        cloth2.add_updater(lambda m: m.move_to(B.hand(0) + hang))
        self.play(*A.to(1, [-3.3, -1.5, 0]), run_time=max(self.left() - 0.2, 0.4))

        ## The second is Dynamic Collaborative Transport. Two robots lift a box together and
        ## place it on a cart. Then the third robot, which has been holding the cart steady,
        ## moves it to the target area.
        cloth2.clear_updaters()
        for b in (A, B, C):
            b.freeze()
        self.play(FadeOut(VGroup(A.mob, B.mob, C.mob, cloth, cloth2, steps_, stand, basket, basket_name, floor, title)), frame.animate.to_default_state(), run_time=0.7)
        title2 = task_title("DCT", "Dynamic Collaborative Transport", "seen from above")
        box = box_obj(1.3, 0.9).move_to(LEFT * 3.4 + DOWN * 0.4)
        shadow = Rectangle(width=1.3, height=0.9).set_fill(BLACK, 0.0).set_stroke(width=0).move_to(box)
        a_top = bot_top("A", 0.8, -PI / 2).next_to(box, UP, buff=0.05)
        b_top = bot_top("B", 0.8, PI / 2).next_to(box, DOWN, buff=0.05)
        cart = cart_top().move_to(RIGHT * 0.9 + DOWN * 0.4)
        c_top = bot_top("C", 0.8, PI).next_to(cart, RIGHT, buff=0.1)
        target = DashedVMobject(RoundedRectangle(width=2.6, height=1.9, corner_radius=0.1), num_dashes=40).set_stroke(GREY_B, 2).move_to(RIGHT * 5.0 + DOWN * 0.4)
        target_name = Text("target area", font_size=18).set_color(GREY_B).next_to(target, DOWN, buff=0.1)
        hold_c = Text("holding the cart steady", font_size=16).set_color(AGENT_C).next_to(c_top, UP, buff=0.15)
        self.play(FadeIn(title2, shift=DOWN * 0.15), run_time=0.6)
        self.play(FadeIn(VGroup(box, a_top, b_top)), FadeIn(cart), FadeIn(c_top), FadeIn(target), FadeIn(target_name), run_time=0.7)
        self.until("lift a box")
        lifted = Text("lifted", font_size=16).set_color(OBJ).next_to(box, LEFT, buff=0.15)
        self.play(box.animate.scale(1.08), FadeIn(lifted), run_time=0.5)
        carry_shift = cart.get_center() - box.get_center()
        self.until("place it on")
        self.bring_to_front(box, a_top, b_top)
        self.play(VGroup(box, a_top, b_top).animate.shift(carry_shift), FadeOut(lifted), run_time=1.0)
        self.play(box.animate.scale(1 / 1.08), a_top.animate.shift(UP * 0.5), b_top.animate.shift(DOWN * 0.5), run_time=0.6)
        self.until("Then the third")
        self.play(FadeIn(hold_c, shift=DOWN * 0.1), Indicate(c_top, color=AGENT_C, scale_factor=1.1), run_time=0.7)
        self.until("moves it")
        self.play(VGroup(cart, box, c_top, hold_c).animate.shift(target.get_center() - cart.get_center()), run_time=max(self.left() - 0.2, 1.0))

        ## It tests joint support during the lift, and a change of roles: transport must
        ## start only once loading is done, and the path is clear.
        support = VGroup(
            Text("joint support during the lift", font_size=22).set_color(OBJ),
            lift_icon(),
        ).arrange(DOWN, buff=0.25).move_to(LEFT * 3.4 + DOWN * 0.6)
        gate = handoff_gate().move_to(RIGHT * 2.9 + DOWN * 0.6)
        self.play(FadeOut(VGroup(box, a_top, b_top, cart, c_top, hold_c, target, target_name)), run_time=0.6)
        self.play(FadeIn(support[0]), FadeIn(support[1][:2]), run_time=0.6)
        self.play(ShowCreation(support[1][2]), run_time=0.5)
        self.until("a change of roles")
        self.play(FadeIn(gate[0]), run_time=0.5)
        self.until("loading is done")
        self.play(gate.lamps[0].animate.set_fill(ROBOT, 1), run_time=0.4)
        self.until("path is clear")
        self.play(gate.lamps[1].animate.set_fill(ROBOT, 1), run_time=0.4)
        self.play(GrowArrow(gate[1]), FadeIn(gate[2]), run_time=max(self.left() - 0.2, 0.4))

        ## The third is Large-Scale Deformable Object Manipulation. Three robots move a long
        ## wire harness: one at each end, and one supporting the middle. Moving one grasp
        ## point changes the shape the others feel.
        self.play(FadeOut(VGroup(support, gate, title2)), run_time=0.5)
        title3 = task_title("LSDOM", "Large-Scale Deformable Object Manipulation", "a wire harness")
        floor3 = Line([-7.2, F, 0], [7.2, F, 0]).set_stroke(GREY_C, 2)
        A3 = Bot(x=-4.5, floor=F, letter="A", h=2.3)
        B3 = Bot(x=0.0, floor=F, letter="B", h=2.3)
        C3 = Bot(x=4.5, floor=F, letter="C", h=2.3)
        A3.pose(1, [-3.2, -1.0, 0], grip=0.12).pose(0, [-5.0, -1.9, 0])
        B3.pose(0, [-0.45, -0.95, 0], grip=0.12).pose(1, [0.45, -0.95, 0], grip=0.12)
        C3.pose(0, [3.2, -1.0, 0], grip=0.12).pose(1, [5.0, -1.9, 0])
        wire = always_redraw(lambda: harness(cable_points(A3.hand(1), B3.hand(0), B3.hand(1), C3.hand(0))))
        self.play(FadeIn(title3, shift=DOWN * 0.15), FadeIn(floor3), run_time=0.6)
        hold_until(self, "Three robots", title3[0][0], scale=1.15)
        self.add(A3.mob, B3.mob, C3.mob)
        self.play(*[FadeIn(b.mob) for b in (A3, B3, C3)], run_time=0.6)
        self.add(wire)
        self.play(ShowCreation(wire), run_time=0.6)
        roles = VGroup(
            Text("one end", font_size=18).set_color(AGENT_A).next_to(A3.mob, DOWN, buff=0.1),
            Text("supports the middle", font_size=18).set_color(AGENT_B).next_to(B3.mob, DOWN, buff=0.1),
            Text("other end", font_size=18).set_color(AGENT_C).next_to(C3.mob, DOWN, buff=0.1),
        )
        self.until("one at each")
        self.play(FadeIn(roles[0]), FadeIn(roles[2]), run_time=0.5)
        self.until("supporting the middle")
        self.play(FadeIn(roles[1]), run_time=0.5)
        feel = VGroup(*[Arrow(B3.hand(k) + UP * 0.45, B3.hand(k) + UP * 0.45 + LEFT * 0.5, buff=0, thickness=2.5).set_color(OBJ) for k in (0,)])
        self.until("Moving one")
        self.play(*A3.to(1, [-4.0, -0.2, 0]), run_time=0.9)
        self.play(FadeIn(feel), Indicate(roles[1], color=AGENT_B), run_time=0.5)
        self.play(*A3.to(1, [-3.2, -1.2, 0]), FadeOut(feel), run_time=max(self.left() - 0.2, 0.7))

        ## Each method is run thirty times on each task, and success is counted over those
        ## thirty.
        wire.clear_updaters()
        for b in (A3, B3, C3):
            b.freeze()
        self.play(FadeOut(VGroup(A3.mob, B3.mob, C3.mob, wire, roles, floor3, title3)), run_time=0.6)
        grids = VGroup()
        for tag in ("MRFH", "DCT", "LSDOM"):
            g = trial_grid(30).scale(1.15)
            grids.add(VGroup(Text(tag, font_size=26), g).arrange(DOWN, buff=0.25))
        grids.arrange(RIGHT, buff=1.2).move_to(UP * 0.2)
        rule = Text("30 trials per method, per task: success rate = successes / 30", font_size=24).set_color(GREY_A).next_to(grids, DOWN, buff=0.6)
        self.play(LaggedStart(*[FadeIn(g[0]) for g in grids], lag_ratio=0.2), LaggedStart(*[LaggedStart(*[FadeIn(c, scale=0.5) for c in g[1]], lag_ratio=0.02) for g in grids], lag_ratio=0.15), run_time=1.4)
        self.until("success is counted")
        self.play(FadeIn(rule, shift=UP * 0.1), run_time=max(self.left() - 0.2, 0.6))


class baselines(Narrated, InteractiveScene, Scene2D):
    def construct(self):
        ## There are four baselines. Local-Rule uses hand-written rules that advance on
        ## preset conditions. Independent VLA is the same kind of model, with each robot on
        ## its own, and no communication.
        heading = Text("four baselines", font_size=36).to_edge(UP, buff=0.45)
        cards = VGroup(
            baseline_card("Local-Rule", RULE_C, rules_icon(), ["hand-written rules that", "advance on preset conditions"]),
            baseline_card("Independent VLA", INDEP_C, team_icon(False), ["the same kind of model,", "each robot on its own"]),
            baseline_card("Dec-VLA-Comm", DECCOMM_C, team_icon(True), ["same message size and rate,", "standard attention"]),
            baseline_card("Centralized Joint VLA", CENTRAL_C, central_icon(), ["one model with every", "robot's observations"]),
        ).arrange(RIGHT, buff=0.25).move_to(DOWN * 0.1)
        self.play(FadeIn(heading, shift=DOWN * 0.15), *[FadeIn(c[0]) for c in cards], run_time=0.8)
        self.until("Local-Rule")
        self.play(FadeIn(cards[0][1:], shift=UP * 0.15), run_time=0.6)
        hold_until(self, "Independent VLA", cards[0][2], scale=1.08)
        self.play(FadeIn(cards[1][1:], shift=UP * 0.15), run_time=0.6)
        cut = VGroup(*[Cross(Square(side_length=0.22).move_to(l.get_center()), stroke_width=[0, 4, 0]).set_stroke(FAIL) for l in cards[1][2].links])
        hold_until(self, "no communication", cards[1][2][1])
        self.play(ShowCreation(cut), run_time=max(self.left() - 0.2, 0.5))

        ## Dec-VLA-Comm is decentralized, with messages of the same size and rate as
        ## EgoSwarm, combined by standard attention. And Centralized Joint VLA is one model
        ## with every robot's observations, as a reference.
        self.until("Dec-VLA-Comm")
        self.play(FadeIn(cards[2][1:], shift=UP * 0.15), run_time=0.6)
        pings = cards[2][2].links
        while self.time_to("Centralized Joint VLA") > 0.9:
            self.play(*[ShowPassingFlash(l.copy().set_stroke(WHITE, 3), time_width=0.6) for l in pings], run_time=min(1.0, self.time_to("Centralized Joint VLA")))
        self.until("Centralized Joint VLA")
        self.play(FadeIn(cards[3][1:], shift=UP * 0.15), run_time=0.6)
        tag = card("reference: global observations", CENTRAL_C, 16, height=0.42).next_to(cards[3], DOWN, buff=0.2)
        hold_until(self, "as a reference", cards[3][2][3], scale=1.1)
        self.play(FadeIn(tag, shift=UP * 0.1), run_time=max(self.left() - 0.2, 0.5))

        ## All the learned methods use the same data splits, the same budget of robot data,
        ## and the same hardware.
        learned = VGroup(cards[1], cards[2], cards[3])
        brace = Brace(learned, DOWN, buff=0.75).set_color(GREY_B)
        same = Text("same data splits  ·  same robot-data budget  ·  same hardware", font_size=22).next_to(brace, DOWN, buff=0.15)
        also = Text("(EgoSwarm too)", font_size=16).set_color(ROBOT).next_to(same, DOWN, buff=0.08)
        self.play(Transform(cards[0], dim(cards[0], 0.4)), GrowFromCenter(brace), run_time=0.6)
        self.until("same data splits")
        self.play(FadeIn(same, shift=UP * 0.1), FadeIn(also), run_time=max(self.left() - 0.2, 0.6))


class results(Narrated, InteractiveScene, Scene2D):
    def construct(self):
        ## Here are the results. Local-Rule averages nineteen percent. Independent VLA,
        ## forty-two. Dec-VLA-Comm, fifty. Centralized Joint VLA, fifty-nine. And EgoSwarm,
        ## seventy-two.
        means = [row[3] for row in TABLE1]
        chart = Bars(means, SHORT, METHOD_C).move_to(DOWN * 0.5)
        heading = VGroup(Text("mean success over the three tasks", font_size=32), Text("Table 1 · 30 trials per method per task", font_size=18).set_color(GREY_B)).arrange(DOWN, buff=0.12).to_edge(UP, buff=0.35)
        self.play(FadeIn(heading, shift=DOWN * 0.15), FadeIn(chart.frame_parts()), run_time=0.7)
        hold_until(self, "averages nineteen", heading[0], scale=1.05)
        for k, cue in enumerate(("averages nineteen", "forty-two", "Dec-VLA-Comm, fifty", "fifty-nine", "seventy-two")):
            if k:
                hold_until(self, cue, chart.numbers[k - 1], scale=1.2)
            self.until(cue)
            self.play(chart.grow(k), run_time=0.5)
        self.play(Indicate(chart.numbers[4], color=ROBOT, scale_factor=1.2), run_time=max(self.left() - 0.2, 0.5))

        ## By task, EgoSwarm gets eighty percent on the handover, seventy-three on transport,
        ## and sixty-three on the wire harness.
        grouped = GroupedBars(TABLE1, METHOD_C, TASKS, height=3.3).move_to(RIGHT * 1.2 + DOWN * 0.6)
        key = legend(METHODS, METHOD_C, 16).next_to(grouped, UP, buff=0.35)
        heading2 = Text("success by task (Table 1)", font_size=32).to_edge(UP, buff=0.35)
        self.play(FadeOut(chart), FadeOut(heading), run_time=0.5)
        self.play(FadeIn(heading2), FadeIn(VGroup(grouped.grid, grouped.axis, grouped.names)), FadeIn(key), LaggedStart(*[GrowFromEdge(b, DOWN) for g in grouped.groups for b in g], lag_ratio=0.03), run_time=1.2)
        for g, cue in enumerate(("eighty percent", "seventy-three", "sixty-three")):
            self.until(cue)
            self.play(FadeIn(grouped.numbers[g][4], shift=UP * 0.1), Indicate(grouped.groups[g][4], color=WHITE, scale_factor=1.05), run_time=0.5)
        self.wait(max(self.left() - 0.3, 0.1))

        ## Communication alone helps, from forty-two to fifty. Structured, trust-weighted
        ## communication helps more, up to seventy-two.
        self.play(FadeOut(VGroup(grouped.frame_parts(), grouped.groups, key, heading2, *[grouped.numbers[g][4] for g in range(3)])), run_time=0.5)
        self.play(FadeIn(heading), FadeIn(chart), run_time=0.6)
        hop1 = CurvedArrow(chart.numbers[1].get_top() + UP * 0.1, chart.numbers[2].get_top() + UP * 0.1, angle=-PI / 3).set_color(DECCOMM_C)
        hop1_label = Text("+ messages", font_size=20).set_color(DECCOMM_C).next_to(hop1, UP, buff=0.08)
        hop2 = CurvedArrow(chart.numbers[2].get_top() + UP * 0.55, chart.numbers[4].get_top() + UP * 0.1, angle=-PI / 4).set_color(ROBOT)
        hop2_label = Text("+ SIT + quality gate", font_size=20).set_color(ROBOT).next_to(hop2, UP, buff=0.08)
        self.play(chart.bars[0].animate.set_opacity(0.3), chart.bars[3].animate.set_opacity(0.3), chart.numbers[0].animate.set_opacity(0.3), chart.numbers[3].animate.set_opacity(0.3), run_time=0.4)
        self.until("from forty-two")
        self.play(ShowCreation(hop1), FadeIn(hop1_label), run_time=0.8)
        self.until("Structured")
        self.play(ShowCreation(hop2), FadeIn(hop2_label), run_time=0.9)
        self.play(Indicate(chart.numbers[4], color=ROBOT, scale_factor=1.2), run_time=max(self.left() - 0.2, 0.5))

        ## The surprise is the centralized model. It sees everything, yet averages
        ## fifty-nine. EgoSwarm ties it on the handover task, and beats it on the other two.
        pair = GroupedBars([TABLE1[3], TABLE1[4]], [CENTRAL_C, ROBOT], TASKS, height=3.3, bar_w=0.7, inner=0.12, outer=1.5, value_size=22).move_to(DOWN * 0.6 + RIGHT * 0.4)
        pair_key = legend(["Centralized Joint VLA (sees everything)", "EgoSwarm (local + messages)"], [CENTRAL_C, ROBOT], 18).next_to(pair, UP, buff=0.35)
        signs = VGroup()
        for g, sign in enumerate(("=", "<", "<")):
            top = max(pair.numbers[g][0].get_top()[1], pair.numbers[g][1].get_top()[1])
            signs.add(Text(sign, font_size=30).move_to([pair.groups[g].get_x(), top + 0.35, 0]))
        self.play(FadeOut(VGroup(chart, heading, hop1, hop1_label, hop2, hop2_label)), run_time=0.5)
        self.play(FadeIn(VGroup(pair.grid, pair.axis, pair.names)), FadeIn(pair_key), *[GrowFromEdge(b, DOWN) for g in pair.groups for b in g], run_time=0.8)
        avg = Text("Centralized mean: 58.9", font_size=20).set_color(CENTRAL_C).to_corner(UL, buff=0.5)
        self.until("yet averages")
        self.play(FadeIn(avg, shift=DOWN * 0.1), run_time=0.5)
        self.until("ties it")
        self.play(*[FadeIn(n) for n in pair.numbers[0]], FadeIn(signs[0]), run_time=0.5)
        self.until("beats it")
        self.play(*[FadeIn(n) for g in (1, 2) for n in pair.numbers[g]], FadeIn(signs[1:]), run_time=0.6)
        self.play(*[Indicate(pair.groups[g][1], color=WHITE, scale_factor=1.04) for g in (1, 2)], run_time=max(self.left() - 0.2, 0.5))

        ## The paper reads this as support for transferring interaction knowledge from human
        ## demonstrations. It doesn't analyze why the centralized model falls short.
        board = VGroup(pair, pair_key, signs, avg)
        self.play(board.animate.scale(0.6).to_edge(LEFT, buff=0.4).shift(DOWN * 0.3), run_time=0.7)
        reading = bubble([
            "“These results support the effectiveness of",
            "transferring interaction knowledge from human",
            "swarm demonstrations to decentralized robot policies.”",
        ], GREY_A).move_to(RIGHT * 3.4 + UP * 1.8)
        reading_tag = Text("the paper's reading", font_size=18).set_color(GREY_B).next_to(reading, UP, buff=0.12)
        why = RoundedRectangle(width=5.6, height=2.0, corner_radius=0.15).set_stroke(GREY_B, 1.5).set_fill(GREY_E, 0.4).move_to(RIGHT * 3.5 + DOWN * 1.35)
        why_mark = Text("why does it fall short?", font_size=24).move_to(why.get_top() + DOWN * 0.38)
        why_empty = Text("not analyzed in the paper", font_size=18).set_color(GREY_C).move_to(why.get_center() + DOWN * 0.2)
        self.play(FadeIn(reading, shift=UP * 0.15), FadeIn(reading_tag), run_time=0.8)
        hold_until(self, "It doesn't", reading, scale=1.03)
        self.play(FadeIn(why), FadeIn(why_mark), run_time=0.6)
        self.play(FadeIn(why_empty), run_time=max(self.left() - 0.2, 0.5))

        ## One possibility, which is my speculation and not the paper's: a model that takes
        ## every robot's views at once may be harder to train well, from the same budget of
        ## robot data.
        guess = VGroup(
            Text("maybe: a model that takes every robot's views", font_size=19),
            Text("at once is harder to train well from the", font_size=19),
            Text("same budget of robot data", font_size=19),
        ).arrange(DOWN, buff=0.08).move_to(why.get_center() + DOWN * 0.25)
        spec = card("my speculation, not the paper's", FAIL, 16, height=0.4).next_to(why, DOWN, buff=0.15)
        self.until("my speculation")
        self.play(FadeOut(why_empty), FadeIn(spec, shift=UP * 0.1), run_time=0.5)
        self.until("a model that")
        self.play(FadeIn(guess, lag_ratio=0.3), run_time=max(self.time_to("robot data") - 0.2, 1.0))
        self.wait(max(self.left() - 0.3, 0.1))

        ## The wire harness is the hardest task for every method: many grasp points, coupled
        ## through a deforming object, the whole time.
        self.play(FadeOut(VGroup(board, reading, reading_tag, why, why_mark, guess, spec)), run_time=0.6)
        minis = VGroup()
        for m, (name, colour) in enumerate(zip(SHORT, METHOD_C)):
            mini = Bars(TABLE1[m][:3], ["MRFH", "DCT", "LSDOM"], [colour] * 3, height=2.6, bar_w=0.42, gap=0.12, name_size=12, value_size=14)
            mini.remove(mini.grid)
            title = lines_text(name, 18, colour).next_to(mini, UP, buff=0.3)
            mini.add(title)
            minis.add(mini)
        minis.arrange(RIGHT, buff=0.45, aligned_edge=DOWN).move_to(DOWN * 0.3)
        heading3 = Text("the wire harness (LSDOM) is lowest for every method", font_size=28).to_edge(UP, buff=0.45)
        self.play(FadeIn(heading3), LaggedStart(*[FadeIn(mm) for mm in minis], lag_ratio=0.12), run_time=1.2)
        rings = VGroup(*[SurroundingRectangle(VGroup(mm.bars[2], mm.numbers[2]), buff=0.06).set_stroke(WHITE, 2) for mm in minis])
        self.until("hardest task")
        self.play(LaggedStart(*[ShowCreation(r) for r in rings], lag_ratio=0.15), run_time=1.0)
        why2 = Text("many grasp points, coupled through a deforming object, the whole time", font_size=20).set_color(OBJ).to_edge(DOWN, buff=0.35)
        self.until("many grasp")
        self.play(FadeIn(why2, shift=UP * 0.1), run_time=max(self.left() - 0.2, 0.6))


class failures(Narrated, InteractiveScene, Scene2D):
    def construct(self):
        ## The appendix explains how the baselines fail. In the handover, the classic failure
        ## is a premature release. The giver treats reaching the handover spot as done,
        ## lets go, and the garment drops before the receiver has it.
        F = -2.6
        heading = VGroup(Text("how the baselines fail", font_size=34), Text("Appendix C", font_size=18).set_color(GREY_B)).arrange(DOWN, buff=0.1).to_edge(UP, buff=0.35)
        floor = Line([-7.2, F, 0], [7.2, F, 0]).set_stroke(GREY_C, 2)
        A = Bot(x=-3.6, floor=F, letter="A", h=2.4)
        B = Bot(x=-0.1, floor=F, letter="B", h=2.4)
        spot = np.array([-1.85, -0.9, 0])
        hang = DOWN * 0.3
        A.pose(1, [-2.6, -1.3, 0], grip=0.12)
        B.pose(0, [-0.9, -1.8, 0], grip=1.0)
        cloth = garment(0.75, 0.55, seed=2)
        cloth.add_updater(lambda m: m.move_to(A.hand(1) + hang))
        zone = DashedVMobject(Circle(radius=0.55), num_dashes=24).set_stroke(GREY_B, 1.5).move_to(spot + DOWN * 0.15)
        zone_name = Text("handover spot", font_size=16).set_color(GREY_B).next_to(zone, UP, buff=0.1)
        self.play(FadeIn(heading, shift=DOWN * 0.15), FadeIn(floor), run_time=0.6)
        self.add(A.mob, B.mob, cloth)
        self.play(FadeIn(A.mob), FadeIn(B.mob), FadeIn(cloth), FadeIn(zone), FadeIn(zone_name), run_time=0.7)
        tag = card("premature release", FAIL, 24).move_to(RIGHT * 4.3 + UP * 1.6)
        self.play(Rotate(zone, -PI / 2), run_time=max(self.time_to("premature release"), 0.3))
        self.play(FadeIn(tag, shift=DOWN * 0.1), run_time=0.5)
        done = VGroup(Text("reached the spot", font_size=18), Text("→ done?", font_size=18).set_color(FAIL)).arrange(RIGHT, buff=0.12)
        hold_until(self, "treats reaching", tag)
        self.play(*A.to(1, spot + LEFT * 0.1), run_time=0.9)
        done.next_to(A.mob, UP, buff=0.15).shift(RIGHT * 0.4)
        self.play(FadeIn(done, shift=UP * 0.1), run_time=0.4)
        self.until("lets go")
        cloth.clear_updaters()
        self.play(A.grip(1, 1.0), run_time=0.3)
        floor_spot = np.array([spot[0] + 0.15, F + 0.12, 0])
        self.until("the garment drops")
        self.play(cloth.animate.move_to(floor_spot).rotate(-0.5).stretch(0.5, 1).set_color(FAIL), *B.to(0, spot + RIGHT * 0.12), run_time=0.7, rate_func=rush_into)
        self.play(B.grip(0, 0.1), run_time=0.3)
        self.wait(max(self.left() - 0.3, 0.1))

        ## The opposite failure is a stall: both robots wait for the other to move first.
        cloth2 = garment(0.75, 0.55, seed=2).move_to(spot + LEFT * 0.1 + hang)
        stall_tag = card("stall", FAIL, 24).move_to(tag)
        self.play(FadeOut(cloth), FadeOut(done), FadeIn(cloth2), *A.to(1, spot + LEFT * 0.1, grip=0.12), *B.to(0, spot + RIGHT * 0.75, grip=1.0), ReplacementTransform(tag, stall_tag), run_time=0.7)
        cloth2.add_updater(lambda m: m.move_to(A.hand(1) + hang))
        thoughts = VGroup(think_bubble("you first?").next_to(A.mob, UP, buff=-0.1).shift(RIGHT * 0.9), think_bubble("you first?").next_to(B.mob, UP, buff=-0.1).shift(LEFT * 0.9))
        clock = icon_clock(2.0, GREY_A).move_to(RIGHT * 4.3 + UP * 0.3)
        self.until("both robots wait")
        self.play(FadeIn(thoughts, lag_ratio=0.4), FadeIn(clock), run_time=0.7)
        hand = clock[1][0]
        self.play(Rotate(hand, -TAU, about_point=clock[0].get_center()), run_time=max(self.left() - 0.2, 0.8), rate_func=linear)

        ## Without communication, a robot has to judge its partner's readiness from its own
        ## camera, and the handover area is often hidden behind arms and cloth.
        cloth2.clear_updaters()
        self.play(FadeOut(VGroup(thoughts, clock)), run_time=0.4)
        view = occluded_view(RIGHT * 4.3 + DOWN * 0.3)
        view_name = Text("what B's camera sees", font_size=18).set_color(AGENT_B).next_to(view, UP, buff=0.15)
        lens = B.head_center()
        cone = VGroup(Line(lens, view.get_corner(UL)), Line(lens, view.get_corner(DL))).set_stroke(AGENT_B, 1.2, opacity=0.5)
        cut_link = VGroup(radio_link(A.head_center(), B.head_center(), opacity=0.5))
        cut_link.add(Cross(Square(side_length=0.3).move_to(cut_link[0].get_center()), stroke_width=[0, 4, 0]).set_stroke(FAIL))
        self.until("Without communication")
        self.play(FadeOut(stall_tag), ShowCreation(cut_link), run_time=0.6)
        self.until("from its own")
        self.play(FadeIn(view), FadeIn(view_name), ShowCreation(cone), run_time=0.8)
        self.until("hidden behind")
        self.play(FadeIn(view.blockers, lag_ratio=0.4), run_time=0.8)
        self.play(Indicate(view.zone, color=FAIL), run_time=max(self.left() - 0.2, 0.5))

        ## In transport, one robot lifts while the other is still gripping, and the box tilts
        ## or slips. Or the cart moves before the box is fully on it, or waits too long
        ## after.
        for b in (A, B):
            b.freeze()
        self.play(FadeOut(VGroup(A.mob, B.mob, cloth2, zone, zone_name, view, view.blockers, view_name, cone, cut_link)), run_time=0.6)
        A2 = Bot(x=-4.2, floor=F, letter="A", h=2.4)
        B2 = Bot(x=-0.8, floor=F, letter="B", h=2.4)
        lift = ValueTracker(0.0)
        side_a = ValueTracker(0.0)
        A2.pose(1, [-3.3, -2.05, 0], grip=0.15)
        B2.pose(0, [-1.7, -2.05, 0], grip=0.15)
        crate = always_redraw(lambda: held_box(A2.hand(1), B2.hand(0), 1.6, 0.9))
        self.add(A2.mob, B2.mob, crate)
        self.play(FadeIn(A2.mob), FadeIn(B2.mob), FadeIn(crate), run_time=0.6)
        self.until("one robot lifts")
        self.play(*A2.to(1, [-3.3, -1.0, 0]), run_time=1.0)
        tilt_tag = card("tilts, slips", FAIL, 20).next_to(crate, UP, buff=0.9)
        self.play(FadeIn(tilt_tag), run_time=0.4)
        crate.clear_updaters()
        self.play(crate.animate.rotate(-0.6).shift(DOWN * 0.45 + RIGHT * 0.15).set_stroke(FAIL), run_time=0.5, rate_func=rush_into)
        # The cart, on the right
        cart = cart_front().move_to(RIGHT * 3.6 + DOWN * 2.1)
        load = box_obj(1.2, 0.7).move_to(cart[1].get_corner(UL) + np.array([0.1, 0.35, 0]))
        early = card("cart moves too early", FAIL, 18).move_to(RIGHT * 3.6 + UP * 0.6)
        self.until("Or the cart")
        self.play(FadeIn(cart), FadeIn(load), run_time=0.5)
        self.play(cart.animate.shift(RIGHT * 1.3), FadeIn(early), run_time=0.7)
        self.play(load.animate.rotate(0.9).move_to([load.get_x() - 0.35, F + 0.45, 0]).set_color(FAIL), run_time=0.5, rate_func=rush_into)
        late = VGroup(icon_clock(1.4, GREY_A), Text("or waits too long after", font_size=18).set_color(GREY_A)).arrange(RIGHT, buff=0.2).next_to(early, DOWN, buff=0.3)
        self.until("waits too long")
        self.play(FadeIn(late), run_time=0.4)
        self.play(Rotate(late[0][1][0], -TAU, about_point=late[0][0].get_center()), run_time=max(self.left() - 0.2, 0.5), rate_func=linear)

        ## With the wire harness, one robot moves ahead, the harness over-stretches, and
        ## slips out of a gripper. Or the motions conflict, the harness crosses itself, and
        ## the team corrects back and forth without making progress.
        for b in (A2, B2):
            b.freeze()
        self.play(FadeOut(VGroup(A2.mob, B2.mob, crate, tilt_tag, cart, load, early, late)), run_time=0.6)
        A3 = Bot(x=-4.5, floor=F, letter="A", h=2.3)
        B3 = Bot(x=0.0, floor=F, letter="B", h=2.3)
        C3 = Bot(x=4.5, floor=F, letter="C", h=2.3)
        A3.pose(1, [-3.2, -1.0, 0], grip=0.12).pose(0, [-5.0, -1.9, 0])
        B3.pose(0, [-0.45, -0.95, 0], grip=0.12).pose(1, [0.45, -0.95, 0], grip=0.12)
        C3.pose(0, [3.2, -1.0, 0], grip=0.12).pose(1, [5.0, -1.9, 0])
        slip = ValueTracker(0.0)

        def a_end():
            return interpolate(A3.hand(1), A3.hand(1) + np.array([0.9, -1.2, 0]), slip.get_value())

        wire = always_redraw(lambda: harness(cable_points(a_end(), B3.hand(0), B3.hand(1), C3.hand(0))).set_stroke(interpolate_color(OBJ, FAIL, min(1.0, 2 * slip.get_value()))))
        self.add(A3.mob, B3.mob, C3.mob, wire)
        self.play(*[FadeIn(b.mob) for b in (A3, B3, C3)], FadeIn(wire), run_time=0.6)
        self.until("moves ahead")
        self.play(*A3.to(1, [-4.3, -0.1, 0]), run_time=1.0)
        taut = card("over-stretched", FAIL, 18).move_to(LEFT * 2.6 + UP * 1.5)
        self.until("over-stretches")
        self.play(FadeIn(taut), run_time=0.4)
        self.until("slips out")
        self.play(slip.animate.set_value(1.0), A3.grip(1, 1.0), run_time=0.6, rate_func=rush_into)
        wire.clear_updaters()
        for b in (A3, B3, C3):
            b.freeze()
        self.until("the motions conflict")
        self.play(FadeOut(VGroup(wire, taut)), A3.mob.animate.set_opacity(0.25), C3.mob.animate.set_opacity(0.25), run_time=0.5)
        knot = crossed_harness().move_to(UP * 1.45)
        self.play(ShowCreation(knot), run_time=0.9)
        cross_tag = card("crosses itself", FAIL, 18).next_to(knot, LEFT, buff=0.5)
        self.play(FadeIn(cross_tag), run_time=0.4)
        self.until("back and forth")
        swing = VGroup(Arrow(LEFT * 0.1, RIGHT * 1.0, buff=0).set_color(GREY_A), Arrow(RIGHT * 0.1, LEFT * 1.0, buff=0).set_color(GREY_A)).arrange(DOWN, buff=0.1).next_to(knot, RIGHT, buff=0.5)
        self.play(FadeIn(swing), run_time=0.3)
        for k in range(max(int((self.left() - 0.2) // 0.6), 1)):
            self.play(knot.animate.shift(RIGHT * (0.25 if k % 2 == 0 else -0.25)), run_time=0.6, rate_func=there_and_back)

        ## In each case, the missing information is about the relation between robots: who
        ## holds what, who's ready, and where the shared object is. That's what the
        ## interaction tokens carry.
        self.play(FadeOut(VGroup(A3.mob, B3.mob, C3.mob, knot, cross_tag, swing, floor)), run_time=0.6)
        needs = VGroup(*[card(t, FAIL, 22, width=3.7) for t in ("who holds what", "who's ready", "where the shared object is")])
        needs.arrange(RIGHT, buff=0.4).move_to(UP * 0.9)
        relation = Text("missing: the relation between robots", font_size=26).next_to(needs, UP, buff=0.5)
        terms = [r"r^t_{ij}", r"s^t_{ij}", r"u^t_{ij}", r"q^t_{ij}", r"\Delta t^t_{ij}", r"v^t_{ij}"]
        formula = Tex(
            r"c^t_{ij} = \phi_{\text{SIT}}\big(\, r^t_{ij},\ s^t_{ij},\ u^t_{ij},\ q^t_{ij},\ \Delta t^t_{ij}\ ;\ v^t_{ij} \,\big)",
            isolate=terms, font_size=44,
        ).move_to(DOWN * 2.1)
        r_part, s_part = formula.select_part(terms[0]), formula.select_part(terms[1])
        sit_name = Text("the interaction tokens", font_size=20).set_color(ROBOT).next_to(formula, DOWN, buff=0.2)
        self.until("the missing information")
        self.play(FadeIn(relation, shift=DOWN * 0.1), run_time=0.6)
        hold_until(self, "who holds", relation, scale=1.08)
        self.play(FadeIn(needs[0], shift=UP * 0.1), run_time=0.6)
        self.until("who's ready")
        self.play(FadeIn(needs[1], shift=UP * 0.1), run_time=0.5)
        self.until("where the shared")
        self.play(FadeIn(needs[2], shift=UP * 0.1), run_time=0.5)
        self.until("That's what")
        self.play(FadeIn(formula), FadeIn(sit_name), run_time=0.6)
        wires = VGroup(
            Arrow(needs[0].get_bottom(), s_part.get_top(), buff=0.12, thickness=2),
            Arrow(needs[1].get_bottom(), formula.get_top() + RIGHT * 0.6, buff=0.12, thickness=2),
            Arrow(needs[2].get_bottom(), r_part.get_top(), buff=0.12, thickness=2),
            Arrow(needs[2].get_bottom(), s_part.get_top(), buff=0.12, thickness=2),
        ).set_color(ROBOT)
        self.play(LaggedStart(*[GrowArrow(w) for w in wires], lag_ratio=0.15), r_part.animate.set_color(ROBOT), s_part.animate.set_color(OBJ), *[n.animate.set_stroke(ROBOT) for n in needs], run_time=max(self.left() - 0.2, 0.8))


class ablations(Narrated, InteractiveScene, Scene2D):
    def construct(self):
        ## The ablations test each ingredient. Remove the human swarm data, and train only on
        ## robot data: twenty-two percent, against seventy-two. That's the biggest drop, of
        ## fifty points.
        means = [row[3] for row in TABLE2]
        fills = [0.45, 0.45, 0.45, 0.45, 0.8, 0.9]
        colours = [ROBOT, ROBOT, ROBOT, ROBOT, RADIO, ROBOT]
        chart = Bars(means, VARIANTS, colours, height=3.5, bar_w=0.95, gap=0.75, fills=fills).move_to(DOWN * 0.55)
        heading = VGroup(Text("ablations and a stress test", font_size=32), Text("Table 2 · mean success over the three tasks", font_size=18).set_color(GREY_B)).arrange(DOWN, buff=0.12).to_edge(UP, buff=0.35)
        full_y = chart.bars[5].get_top()[1]
        reference = DashedLine([chart.bars[0].get_left()[0] - 0.2, full_y, 0], [chart.bars[5].get_right()[0], full_y, 0], dash_length=0.1).set_stroke(ROBOT, 1.5)

        def gap(k, words, colour=FAIL, up=False):
            """The difference from the full model: an arrow beside bar k between its top and
            the full model's line, and the number above the line, over the bar."""
            x = chart.bars[k].get_right()[0] + 0.12
            top = chart.bars[k].get_top()[1]
            label = Text(words, font_size=22).set_color(colour).move_to([chart.bars[k].get_x(), full_y + 0.3, 0])
            if full_y - top < 0.3:
                return VGroup(Line([x, top, 0], [x, full_y, 0]).set_stroke(colour, 3), label)
            a, b = ([x, top, 0], [x, full_y, 0]) if up else ([x, full_y, 0], [x, top, 0])
            arrow = Arrow(a, b, buff=0, thickness=3, max_tip_length_to_length_ratio=0.25).set_color(colour)
            return VGroup(arrow, label)

        self.play(FadeIn(heading, shift=DOWN * 0.15), FadeIn(chart.frame_parts()), run_time=0.7)
        self.until("Remove the human")
        self.play(chart.grow(5), run_time=0.6)
        self.play(ShowCreation(reference), run_time=0.4)
        self.until("twenty-two")
        self.play(chart.grow(0), run_time=0.6)
        drops = {0: gap(0, "−50.0")}
        self.until("biggest drop")
        self.play(GrowArrow(drops[0][0]), FadeIn(drops[0][1]), run_time=0.7)
        self.play(Indicate(drops[0][1], color=FAIL, scale_factor=1.2), run_time=max(self.left() - 0.2, 0.5))

        ## With half of the human data, it gets fifty-three. So more human data still helps:
        ## nineteen points between half and all of it.
        self.until("fifty-three")
        self.play(chart.grow(1), run_time=0.6)
        drops[1] = gap(1, "+18.9", ROBOT, up=True)
        self.until("nineteen points")
        self.play(GrowArrow(drops[1][0]), FadeIn(drops[1][1]), run_time=0.7)
        self.play(Indicate(drops[1][1], color=ROBOT, scale_factor=1.25), run_time=max(self.left() - 0.3, 0.4))

        ## Remove the interaction tokens, keeping images and basic messages: thirty-nine.
        ## Replace the quality gate's smooth weights with simple valid-or-not masks:
        ## forty-six.
        self.until("Remove the interaction")
        self.play(chart.names[2].animate.set_color(WHITE).scale(1.25), run_time=0.5)
        hold_until(self, "thirty-nine", chart.names[2])
        self.play(chart.names[2].animate.set_color(GREY_A).scale(0.8), run_time=0.3)
        drops[2] = gap(2, "−33.3")
        self.play(chart.grow(2), run_time=0.6)
        self.play(GrowArrow(drops[2][0]), FadeIn(drops[2][1]), run_time=0.6)
        masks = VGroup(
            VGroup(Text("smooth γ", font_size=16).set_color(RADIO), icon_signal(3, 0.9)).arrange(RIGHT, buff=0.12),
            Arrow(LEFT * 0.3, RIGHT * 0.3, buff=0).set_color(GREY_B),
            VGroup(Text("valid or not", font_size=16).set_color(GREY_A), icon_bits((1, 0, 1), 0.9)).arrange(RIGHT, buff=0.12),
        ).arrange(RIGHT, buff=0.15).next_to(chart.bars[3], UP, buff=1.9)
        self.until("Replace the quality")
        self.play(FadeIn(masks, shift=DOWN * 0.1), run_time=0.6)
        hold_until(self, "forty-six", masks, scale=1.12)
        drops[3] = gap(3, "−26.6")
        self.play(chart.grow(3), run_time=0.6)
        self.play(GrowArrow(drops[3][0]), FadeIn(drops[3][1]), run_time=max(self.left() - 0.2, 0.5))

        ## So the structured tokens matter more than the gating, but both matter.
        self.play(FadeOut(masks), run_time=0.3)
        self.play(Indicate(drops[2], color=FAIL, scale_factor=1.15), run_time=0.9)
        self.play(Indicate(drops[3], color=FAIL, scale_factor=1.1), run_time=max(self.left() - 0.2, 0.6))

        ## Then a stress test: the full model, with thirty percent of messages lost and an
        ## extra hundred milliseconds of delay. Sixty-seven percent, only five and a half
        ## points below normal.
        lane_a = np.array([chart.bars[4].get_x() - 1.4, 2.6, 0])
        lane_b = np.array([chart.bars[4].get_x() + 1.4, 2.6, 0])
        lane = radio_link(lane_a, lane_b, opacity=0.6)
        stress = Text("30% of messages lost · +100 ms delay", font_size=18).set_color(RADIO).next_to(lane, UP, buff=0.12)
        self.until("a stress test")
        self.play(ShowCreation(lane), FadeIn(stress), run_time=0.6)
        k = 0
        while self.time_to("Sixty-seven") > 1.0:
            e = envelope(0.3).move_to(lane_a)
            if k % 3 == 1:
                self.play(MoveAlongPath(e, Line(lane_a, (lane_a + lane_b) / 2)), run_time=0.4, rate_func=linear)
                self.play(FadeOut(e, scale=0.3), run_time=0.25)
            else:
                self.play(MoveAlongPath(e, Line(lane_a, lane_b)), run_time=0.9 if k % 3 == 2 else 0.6, rate_func=linear)
                self.remove(e)
            k += 1
        self.until("Sixty-seven")
        drops[4] = gap(4, "−5.5")
        self.play(chart.grow(4), run_time=0.6)
        self.play(ShowCreation(drops[4][0]), FadeIn(drops[4][1], shift=DOWN * 0.1), Indicate(chart.numbers[4], color=RADIO), run_time=0.6)
        self.play(Indicate(drops[4][1], color=FAIL, scale_factor=1.3), run_time=max(self.left() - 0.3, 0.4))

        ## One puzzle for a careful reader. Robot-only SwarmVLA, at twenty-two percent,
        ## scores well below the Independent VLA baseline, at forty-two.
        everything = VGroup(chart, reference, lane, stress, *drops.values())
        self.play(FadeOut(everything), FadeOut(heading), run_time=0.6)
        pair = Bars([22.2, 42.2], ["Robot-only\nSwarmVLA", "Independent VLA\n(baseline)"], [ROBOT, INDEP_C], height=3.5, bar_w=1.3, gap=2.4, fills=[0.45, 0.9]).move_to(DOWN * 0.4)
        puzzle = Text("a puzzle", font_size=34).to_edge(UP, buff=0.5)
        mark = Text("?", font_size=72).set_color(GREY_A).move_to(pair.get_center() + UP * 0.6)
        self.play(FadeIn(puzzle), FadeIn(pair.frame_parts()), run_time=0.6)
        self.until("Robot-only")
        self.play(pair.grow(0), run_time=0.6)
        hold_until(self, "Independent VLA", pair.numbers[0], scale=1.25)
        self.play(pair.grow(1), run_time=0.6)
        self.play(FadeIn(mark, scale=0.6), run_time=max(self.left() - 0.2, 0.5))

        ## The paper says all the learned methods share the same data splits. If the
        ## baselines were trained with the human data too, that would explain the gap, but
        ## the paper doesn't spell it out.
        quote = VGroup(
            Text("“All learning methods use the same data splits, robot-data", font_size=20),
            Text("budget, and hardware configuration.”", font_size=20),
        ).arrange(DOWN, buff=0.08).to_edge(UP, buff=0.4)
        self.play(FadeOut(puzzle), VGroup(pair, mark).animate.scale(0.75).move_to(LEFT * 3.2 + DOWN * 0.6), run_time=0.6)
        self.until("The paper says")
        self.play(FadeIn(quote, shift=DOWN * 0.1), run_time=0.6)
        note = VGroup(
            Text("were the baselines trained", font_size=24),
            Text("on the human data too?", font_size=24),
            Text("not stated", font_size=24).set_color(FAIL),
        ).arrange(DOWN, buff=0.12)
        frame = SurroundingRectangle(note, buff=0.35).round_corners(0.15).set_stroke(GREY_B, 1.5)
        VGroup(frame, note).move_to(RIGHT * 3.6 + DOWN * 0.4)
        hold_until(self, "If the baselines", quote, scale=1.04)
        self.play(FadeIn(frame), FadeIn(note[:2]), run_time=0.7)
        hold_until(self, "doesn't spell", note[:2], scale=1.06)
        self.play(FadeIn(note[2], shift=UP * 0.1), Indicate(mark), run_time=max(self.left() - 0.2, 0.6))


class runtime(Narrated, InteractiveScene, Scene2D):
    def construct(self):
        ## Is it fast enough? With three robots, the Packetizer takes two point two
        ## milliseconds per update, and the policy takes fourteen point one milliseconds per
        ## inference.
        heading = Text("is it fast enough?", font_size=36).to_edge(UP, buff=0.45)
        line = NumberLine(x_range=(0, 40, 5), width=9.0, include_numbers=False, tick_size=0.06).set_color(GREY_C)
        line.move_to(DOWN * 2.3 + RIGHT * 0.3)
        marks = VGroup(*[Text(f"{v}", font_size=16).set_color(GREY_C).next_to(line.n2p(v), DOWN, buff=0.15) for v in range(0, 41, 10)])
        unit = Text("ms", font_size=16).set_color(GREY_C).next_to(line, RIGHT, buff=0.2)
        rows = [("Packetizer, per update", 2.2, GREY_A), ("SwarmVLA, per inference", 14.1, ROBOT), ("end to end, 95% of cycles within", 38.6, RADIO)]
        bars = VGroup()
        for k, (name, value, colour) in enumerate(rows):
            y = 1.0 - 1.05 * k
            bar = Rectangle(width=line.n2p(value)[0] - line.n2p(0)[0], height=0.5).set_stroke(width=0).set_fill(colour, 0.85)
            bar.move_to([line.n2p(0)[0], y, 0], aligned_edge=LEFT)
            label = Text(name, font_size=20).set_color(colour).next_to([line.n2p(0)[0], y, 0], LEFT, buff=0.2)
            value_t = Text(f"{value} ms", font_size=24).set_color(colour).next_to(bar, RIGHT, buff=0.15)
            bars.add(VGroup(bar, label, value_t))
        bars[2][1].become(VGroup(Text("end to end:", font_size=20), Text("95% of cycles within", font_size=18)).arrange(DOWN, buff=0.05).set_color(RADIO).next_to([line.n2p(0)[0], bars[2][0].get_y(), 0], LEFT, buff=0.2))
        bars[2][2].become(Text("38.6 ms (P95)", font_size=24).set_color(RADIO).next_to(bars[2][0], RIGHT, buff=0.15))
        three = Text("with three robots", font_size=20).set_color(GREY_B).next_to(heading, DOWN, buff=0.15)
        self.play(FadeIn(heading, shift=DOWN * 0.15), FadeIn(line), FadeIn(marks), FadeIn(unit), run_time=0.7)
        self.until("With three robots")
        self.play(FadeIn(three), run_time=0.4)
        self.until("the Packetizer")
        self.play(FadeIn(bars[0][1]), GrowFromEdge(bars[0][0], LEFT), FadeIn(bars[0][2]), run_time=0.7)
        self.until("the policy")
        self.play(FadeIn(bars[1][1]), GrowFromEdge(bars[1][0], LEFT), run_time=0.9)
        self.play(FadeIn(bars[1][2]), run_time=max(self.left() - 0.2, 0.4))

        ## End to end, ninety-five percent of cycles finish within thirty-eight point six
        ## milliseconds, and the control loop holds thirty hertz. Messages use about eleven
        ## point eight kilobytes a second, per robot.
        self.until("ninety-five")
        self.play(FadeIn(bars[2][1]), GrowFromEdge(bars[2][0], LEFT), run_time=1.0)
        self.play(FadeIn(bars[2][2]), run_time=0.4)
        loop = loop_icon("30 Hz", ROBOT).move_to(LEFT * 3.6 + DOWN * 3.15)
        loop_name = Text("control loop holds 30 Hz", font_size=20).set_color(ROBOT).next_to(loop, RIGHT, buff=0.2)
        bandwidth = VGroup(envelope(0.4), Text("≈ 11.8 KB/s of messages per robot", font_size=20).set_color(RADIO)).arrange(RIGHT, buff=0.2).move_to(RIGHT * 3.0 + DOWN * 3.15)
        self.play(VGroup(line, marks, unit, bars).animate.shift(UP * 0.5), run_time=0.4)
        hold_until(self, "thirty hertz", bars[2][2], scale=1.15)
        self.play(FadeIn(loop), FadeIn(loop_name), run_time=0.5)
        self.play(Rotate(loop[0], -TAU, about_point=loop[0].get_center()), run_time=0.9)
        self.until("eleven point eight")
        self.play(FadeIn(bandwidth, shift=UP * 0.1), run_time=0.5)
        self.play(Indicate(bandwidth[0], color=RADIO, scale_factor=1.3), run_time=max(self.left() - 0.3, 0.4))

        ## Together with the reconstruction accuracy from the first video, sub-millisecond
        ## timing and millimetre-level geometry, that meets the needs of real-time control.
        self.play(FadeOut(VGroup(line, marks, unit, bars, loop, loop_name, bandwidth, three)), run_time=0.6)
        recap = VGroup(
            stat_card("0.21 ms", "mean time-sync error", "from part 1", GREY_A),
            stat_card("4.8 mm", "relative-geometry error (RMSE)", "from part 1", GREY_A),
            stat_card("30 Hz", "closed-loop control", "with 3 robots", ROBOT),
        ).arrange(RIGHT, buff=0.45).move_to(DOWN * 0.1)
        verdict = Text("enough for real-time control", font_size=30).set_color(ROBOT).next_to(recap, DOWN, buff=0.6)
        self.until("reconstruction accuracy")
        self.play(FadeIn(recap[0], shift=UP * 0.15), run_time=0.5)
        self.until("millimetre-level")
        self.play(FadeIn(recap[1], shift=UP * 0.15), run_time=0.5)
        self.play(FadeIn(recap[2], shift=UP * 0.15), run_time=0.5)
        self.until("meets the needs")
        self.play(FadeIn(verdict, shift=UP * 0.1), run_time=max(self.left() - 0.2, 0.6))


class critique(Narrated, InteractiveScene, Scene2D):
    def construct(self):
        ## Now, how much can these numbers carry? Each success rate comes from thirty
        ## trials. Eighty percent is twenty-four out of thirty.
        heading = Text("how much can these numbers carry?", font_size=36).to_edge(UP, buff=0.45)
        grid = trial_grid(30, cols=10, side=0.42)
        grid.move_to(UP * 0.2)
        count = Text("24 of 30 = 80%", font_size=34).set_color(ROBOT).next_to(grid, DOWN, buff=0.5)
        self.play(FadeIn(heading, shift=DOWN * 0.15), run_time=0.6)
        hold_until(self, "thirty trials", heading, scale=1.05)
        self.play(LaggedStart(*[FadeIn(c, scale=0.5) for c in grid], lag_ratio=0.02), run_time=0.9)
        self.until("Eighty percent")
        self.play(LaggedStart(*[c.animate.set_fill(ROBOT, 0.85).set_stroke(ROBOT) for c in grid[:24]], lag_ratio=0.03), *[c.animate.set_fill(FAIL, 0.85).set_stroke(FAIL) for c in grid[24:]], run_time=1.0)
        self.play(FadeIn(count, shift=UP * 0.1), run_time=max(self.left() - 0.2, 0.4))

        ## With thirty trials, the uncertainty is wide. A ninety-five percent interval around
        ## eighty percent runs from about sixty-three to about ninety percent. So
        ## differences of a few points, like seventy-three against seventy, are within the
        ## noise.
        axis = NumberLine(x_range=(0, 100, 10), width=11.0, tick_size=0.06).set_color(GREY_C).move_to(DOWN * 2.6)
        axis_marks = VGroup(*[Text(f"{v}%", font_size=16).set_color(GREY_C).next_to(axis.n2p(v), DOWN, buff=0.15) for v in range(0, 101, 20)])
        self.play(FadeOut(grid), count.animate.scale(0.7).move_to(UP * 2.3 + LEFT * 4.3), FadeIn(axis), FadeIn(axis_marks), run_time=0.7)
        row80 = interval_row(axis, 80.0, 62.7, 90.5, ROBOT, 1.4)
        label80 = Text("95% interval for 24/30: about 63% to 90%", font_size=20).set_color(ROBOT).next_to(row80, UP, buff=0.2)
        wilson = Text("Wilson score interval", font_size=14).set_color(GREY_C).next_to(label80, RIGHT, buff=0.2)
        fuzz = Rectangle(width=0.02, height=0.55).set_stroke(width=0).set_fill(ROBOT, 0.22).move_to(row80[0])
        self.play(FadeIn(row80[0], scale=0.5), run_time=0.4)
        self.add(fuzz, row80[0])
        self.until("uncertainty is wide")
        band_x = (axis.n2p(62.7)[0] + axis.n2p(90.5)[0]) / 2
        self.play(fuzz.animate.stretch_to_fit_width(axis.n2p(90.5)[0] - axis.n2p(62.7)[0]).set_x(band_x), run_time=max(self.time_to("runs from"), 0.8))
        self.until("runs from")
        self.play(GrowFromCenter(row80[1]), FadeIn(label80), FadeIn(wilson), run_time=0.9)
        row73 = interval_row(axis, 73.3, 73.3 - 14, 73.3 + 14, ROBOT, 0.2)
        row70 = interval_row(axis, 70.0, 70.0 - 14, 70.0 + 14, RADIO, -0.6)
        names = VGroup(
            Text("transport task: 73.3", font_size=18).set_color(ROBOT).next_to(axis.n2p(20) + UP * 0.2, UP, buff=0.0),
            Text("same, under message loss: 70.0", font_size=18).set_color(RADIO).next_to(axis.n2p(20) + DOWN * 0.6, UP, buff=0.0),
        )
        for n, r in zip(names, (row73, row70)):
            n.move_to([axis.n2p(26)[0], r[0].get_y(), 0])
        rough = schematic_note("schematic error bars: roughly ±14 points at n = 30").next_to(axis_marks, DOWN, buff=0.15)
        overlap = Rectangle(width=axis.n2p(84.0)[0] - axis.n2p(59.3)[0], height=1.3).set_stroke(width=0).set_fill(WHITE, 0.08)
        overlap.move_to([(axis.n2p(84.0)[0] + axis.n2p(59.3)[0]) / 2, (row73[0].get_y() + row70[0].get_y()) / 2, 0])
        self.until("differences of a few")
        self.play(FadeIn(row73[0]), GrowFromCenter(row73[1]), FadeIn(names[0]), FadeIn(row70[0]), GrowFromCenter(row70[1]), FadeIn(names[1]), FadeIn(rough), run_time=0.9)
        hold_until(self, "within the noise", rough, scale=1.15)
        self.play(FadeIn(overlap), run_time=max(self.left() - 0.2, 0.6))

        ## The large gaps, like seventy-two against twenty-two or forty-two, are far bigger
        ## than that noise. The smaller ones, like the communication stress test, are
        ## suggestive rather than settled.
        self.play(FadeOut(VGroup(axis, axis_marks, fuzz, row80, label80, wilson, row73, row70, names, rough, overlap, count)), run_time=0.6)
        values = [72.2, 22.2, 42.2, 66.7]
        chart = Bars(values, ["EgoSwarm\n(full)", "Robot-only", "Independent\nVLA", "under message\nloss + delay"], [ROBOT, ROBOT, INDEP_C, RADIO], height=3.4, bar_w=1.0, gap=1.0, fills=[0.9, 0.45, 0.9, 0.8]).move_to(DOWN * 0.6)
        # Approximate 95% half-widths for a mean over 90 trials: 1.96 * sqrt(p (1 - p) / 90)
        whiskers = VGroup(*[whisker(chart, k, h) for k, h in enumerate([9.3, 8.6, 10.2, 9.7])])
        for number, bar in zip(chart.numbers, whiskers):
            number.next_to(bar, UP, buff=0.1)
        note = schematic_note("means over 90 trials (3 tasks × 30), with approximate 95% bars of about ±9–10 points").next_to(chart, DOWN, buff=0.25)
        self.play(FadeIn(chart.frame_parts()), *[chart.grow(k) for k in range(4)], run_time=0.9)
        self.play(FadeIn(whiskers), FadeIn(note), run_time=0.5)
        big = VGroup(
            Brace(VGroup(chart.bars[0], chart.bars[1]), UP, buff=1.25).set_color(ROBOT),
        )
        big_label = Text("far apart: real", font_size=20).set_color(ROBOT).next_to(big, UP, buff=0.1)
        self.until("twenty-two")
        self.play(Indicate(VGroup(chart.bars[1], chart.numbers[1]), color=WHITE, scale_factor=1.05), run_time=0.8)
        self.until("forty-two")
        self.play(Indicate(VGroup(chart.bars[2], chart.numbers[2]), color=WHITE, scale_factor=1.05), run_time=0.8)
        self.until("far bigger")
        self.play(GrowFromCenter(big), FadeIn(big_label), run_time=0.9)
        small = SurroundingRectangle(VGroup(whiskers[0], whiskers[3]), buff=0.15).set_stroke(RADIO, 1.5)
        small_label = Text("overlapping: suggestive", font_size=20).set_color(RADIO)
        self.until("The smaller ones")
        span_ = Line(whiskers[3].get_top() + UP * 0.25, whiskers[0].get_top() + UP * 0.25)
        small_label.next_to(chart.bars[3], UP, buff=1.0).shift(RIGHT * 0.4)
        self.play(Indicate(whiskers[3], color=RADIO, scale_factor=1.1), Indicate(whiskers[0], color=RADIO, scale_factor=1.1), FadeIn(small_label), run_time=1.0)
        self.play(Indicate(small_label, color=RADIO, scale_factor=1.1), run_time=max(self.left() - 0.3, 0.4))

        ## The authors name their own limits. Sensing is visual, inertial and radio, with no
        ## touch or force. Interactions are reconstructed only where they were well
        ## observed. And the experiments mostly use three robots.
        self.play(FadeOut(VGroup(chart, whiskers, note, big, big_label, small_label, heading)), run_time=0.6)
        limits_head = Text("limits the authors name", font_size=32).to_edge(UP, buff=0.5)
        limits = VGroup(
            limit_row(VGroup(icon_camera(1.1), icon_uwb(1.0)).arrange(RIGHT, buff=0.15), "sensing: visual, inertial and radio; no touch or force"),
            limit_row(DashedVMobject(Circle(radius=0.28), num_dashes=16).set_stroke(GREY_A, 2), "interactions reconstructed only where well observed"),
            limit_row(VGroup(*[bot_top(l, 0.38) for l in "ABC"]).arrange(RIGHT, buff=0.08), "evaluated mostly with three robots"),
        ).arrange(DOWN, buff=0.5, aligned_edge=LEFT).move_to(DOWN * 0.2)
        future = Text("future work: touch and force, larger teams, changing membership", font_size=18).set_color(GREY_B).next_to(limits, DOWN, buff=0.5)
        self.play(FadeIn(limits_head), run_time=0.5)
        self.until("Sensing is")
        self.play(FadeIn(limits[0], shift=RIGHT * 0.15), run_time=0.6)
        hold_until(self, "Interactions are", limits[0][0])
        self.play(FadeIn(limits[1], shift=RIGHT * 0.15), run_time=0.6)
        hold_until(self, "mostly use", limits[1][0])
        self.play(FadeIn(limits[2], shift=RIGHT * 0.15), run_time=0.6)
        self.play(FadeIn(future), run_time=max(self.left() - 0.2, 0.5))

        ## And some things a reader can't check yet. The dataset and code are marked as
        ## coming soon, and the paper is a preprint.
        self.play(FadeOut(VGroup(limits_head, limits, future)), run_time=0.5)
        cant = Text("not checkable yet", font_size=32).to_edge(UP, buff=0.5)
        items = VGroup(
            stat_card("dataset", "marked “coming soon”", "on the project page", GREY_A),
            stat_card("code", "marked “coming soon”", "on the project page", GREY_A),
            stat_card("preprint", "arXiv, November 2026", "not yet peer reviewed", GREY_A),
        ).arrange(RIGHT, buff=0.45).move_to(DOWN * 0.1)
        self.play(FadeIn(cant), run_time=0.4)
        self.until("dataset and code")
        self.play(FadeIn(items[0], shift=UP * 0.15), FadeIn(items[1], shift=UP * 0.15), run_time=0.7)
        self.until("a preprint")
        self.play(FadeIn(items[2], shift=UP * 0.15), run_time=max(self.left() - 0.2, 0.5))


class synthesis(Narrated, InteractiveScene, Scene2D):
    def construct(self):
        ## That's the end of this series, so let's put the three papers side by side.
        xs = (-4.7, 0.0, 4.7)
        frames = VGroup(*[RoundedRectangle(width=4.4, height=6.2, corner_radius=0.18).set_stroke(GREY_D, 1.5).set_fill(GREY_E, 0.25).move_to([x, -0.45, 0]) for x in xs])
        heads = VGroup(
            VGroup(Text("You et al. 2022", font_size=26), Text("human–robot assembly", font_size=16).set_color(GREY_B)),
            VGroup(Text("CoCarry 2026", font_size=26), Text("two humanoids, one box", font_size=16).set_color(GREY_B)),
            VGroup(Text("EgoSwarm 2026", font_size=26), Text("a decentralized robot team", font_size=16).set_color(GREY_B)),
        )
        for h, f in zip(heads, frames):
            h.arrange(DOWN, buff=0.08).next_to(f.get_top(), DOWN, buff=0.2)
        self.play(LaggedStart(*[AnimationGroup(FadeIn(f), FadeIn(h, shift=DOWN * 0.1)) for f, h in zip(frames, heads)], lag_ratio=0.25), run_time=max(self.left() - 0.2, 1.2))

        ## All three learn collaboration from people collaborating. What they extract
        ## differs. The Cardiff paper extracts a plan: a task graph, and paired actions with
        ## timing rules, from one camera and hand-set thresholds.
        source = Text("all three learn from people collaborating", font_size=22).set_color(HUMAN).to_edge(UP, buff=0.12)
        words = VGroup(*[Text(w, font_size=30).set_color(c) for w, c in (("a plan", GREY_A), ("motion", GREY_A), ("a policy", GREY_A))])
        for w, h in zip(words, heads):
            w.next_to(h, DOWN, buff=0.25)
        graph = plan_graph(3.6, 1.3).move_to([xs[0], 0.55, 0])
        bars = interval_bars([("hold tabletop (assistant)", 0.4, 4.6, HOLD_C), ("screw leg 1 (operator)", 1.1, 3.9, SCREW_C)], width=3.6).move_to([xs[0], -1.25, 0])
        meantime = Text("meantime", font_size=18).set_color(GREY_A).next_to(bars, DOWN, buff=0.15)
        how1 = Text("rules · one camera · hand-set thresholds", font_size=15).set_color(GREY_B).next_to(frames[0].get_bottom(), UP, buff=0.25)
        self.play(FadeIn(source, shift=DOWN * 0.1), run_time=0.6)
        self.until("What they extract")
        self.play(LaggedStart(*[Indicate(h[0], color=WHITE, scale_factor=1.12) for h in heads], lag_ratio=0.35), run_time=max(self.time_to("Cardiff paper"), 0.8))
        self.play(FadeIn(words[0], shift=UP * 0.1), run_time=0.5)
        self.until("a task graph")
        self.play(FadeIn(graph, lag_ratio=0.1), run_time=0.8)
        self.until("paired actions")
        self.play(FadeIn(bars[0]), run_time=0.4)
        self.play(FadeIn(bars[1]), FadeIn(meantime), run_time=0.5)
        self.until("one camera")
        self.play(FadeIn(how1), run_time=max(self.left() - 0.2, 0.5))

        ## CoCarry extracts motion: whole-body references for two humanoids around one box,
        ## found by optimization, with anchors and meshes that keep the relations.
        ground = -1.95
        f1 = Figure("robot", ROBOT, height=2.2, facing=1)
        f2 = Figure("robot", ROBOT, height=2.2, facing=-1)
        crate, lm1, lm2 = carried(f1, f2, [xs[1], -0.65, 0], (1.5, 0.75), lambda x: ground, kw1=dict(gap=0.22), kw2=dict(gap=0.22))
        carriers = VGroup(crate, f1.draw(lm1), f2.draw(lm2))
        floor2 = Line([xs[1] - 2.0, ground, 0], [xs[1] + 2.0, ground, 0]).set_stroke(GREY_C, 1.5)
        anchors = VGroup(*[Dot(lm["hand_n"], radius=0.08).set_fill(WHITE, 1).set_stroke(OBJ, 2) for lm in (lm1, lm2)])
        points = [lm1["shoulder"], lm1["elbow_n"], lm1["hand_n"], lm2["shoulder"], lm2["elbow_n"], lm2["hand_n"], crate.get_corner(UL), crate.get_corner(UR)]
        pairs_ = [(0, 3), (1, 4), (0, 6), (3, 7), (1, 6), (4, 7), (2, 6), (5, 7), (6, 7)]
        mesh = VGroup(*[Line(points[a], points[b]) for a, b in pairs_]).set_stroke(GREY_A, 1.2, opacity=0.55)
        how2 = Text("optimization · anchors and meshes", font_size=15).set_color(GREY_B).next_to(frames[1].get_bottom(), UP, buff=0.25)
        self.until("CoCarry extracts")
        self.play(FadeIn(words[1], shift=UP * 0.1), run_time=0.5)
        self.until("whole-body")
        self.play(FadeIn(floor2), FadeIn(carriers, lag_ratio=0.2), run_time=0.9)
        self.until("found by optimization")
        self.play(FadeIn(how2), run_time=0.5)
        self.until("anchors")
        self.play(FadeIn(anchors, scale=0.5), run_time=0.5)
        self.play(ShowCreation(mesh, lag_ratio=0.1), run_time=max(self.left() - 0.2, 0.6))

        ## EgoSwarm extracts a policy: what each robot should do next, learned from fifty
        ## hours of group recordings, with the relations made explicit as tokens.
        team = VGroup(*[robot(l, h=1.45) for l in "ABC"]).arrange(RIGHT, buff=0.15).move_to([xs[2], -1.55, 0])
        links = VGroup(*[radio_link(team[k][5].get_center() + RIGHT * 0.15, team[k + 1][5].get_center() + LEFT * 0.15, width=2) for k in range(2)])
        chips = VGroup(*[sit_chip(n, 1.0).scale(0.6) for n in ("j", "k")]).arrange(RIGHT, buff=0.3).next_to(team, UP, buff=0.4)
        recordings = VGroup(*[human(None, 0.55) for _ in range(3)]).arrange(RIGHT, buff=0.12)
        hours = VGroup(recordings, Text("50 hours of group recordings", font_size=15).set_color(HUMAN)).arrange(DOWN, buff=0.08).next_to(chips, UP, buff=0.2)
        how3 = Text("learning · relations as tokens", font_size=15).set_color(GREY_B).next_to(frames[2].get_bottom(), UP, buff=0.25)
        self.until("EgoSwarm extracts")
        self.play(FadeIn(words[2], shift=UP * 0.1), FadeIn(team, lag_ratio=0.2), run_time=0.8)
        hold_until(self, "fifty hours", words[2], scale=1.12)
        self.play(FadeIn(hours, shift=DOWN * 0.1), FadeIn(how3), run_time=0.7)
        hold_until(self, "as tokens", hours, scale=1.08)
        self.play(ShowCreation(links), FadeIn(chips, shift=UP * 0.1), run_time=max(self.left() - 0.2, 0.6))

        ## And all three wrestle with the same issue, in different forms. The important thing
        ## lies between the agents: the pairing and timing of actions, the shared grasp and
        ## spacing, the partner's readiness.
        hold_bar, screw_bar = bars[0][0], bars[1][0]
        link1 = VGroup(*[Line([x, screw_bar.get_y(), 0], [x, hold_bar.get_y(), 0]) for x in (screw_bar.get_left()[0], screw_bar.get_right()[0])])
        link2 = VGroup(Line(anchors[0].get_center(), anchors[1].get_center()), *[m.copy() for m in mesh[:2]])
        link3 = links.copy()
        halos = VGroup(glow(link1), glow(link2), glow(link3))
        tags = VGroup(
            Text("pairing and timing of actions", font_size=17),
            Text("shared grasp and spacing", font_size=17),
            Text("the partner's readiness", font_size=17),
        ).set_color(GLOW)
        for t, f in zip(tags, frames):
            t.next_to(f.get_bottom(), UP, buff=0.6)
        between = Text("the important thing lies between the agents", font_size=24).set_color(GLOW).move_to(source)
        same_issue = Text("the same issue, in different forms", font_size=24).set_color(GLOW).move_to(source)
        self.until("the same issue")
        self.play(FadeOut(source), FadeIn(same_issue), run_time=0.6)
        self.play(LaggedStart(*[Indicate(f, color=GLOW, scale_factor=1.02) for f in frames], lag_ratio=0.3), run_time=max(self.time_to("lies between"), 0.8))
        self.play(FadeOut(same_issue), FadeIn(between), run_time=0.5)
        self.until("pairing and timing")
        self.play(FadeIn(halos[0]), FadeIn(tags[0]), FadeOut(how1), run_time=0.7)
        self.until("shared grasp")
        self.play(FadeIn(halos[1]), FadeIn(tags[1]), FadeOut(how2), run_time=0.7)
        self.until("partner's readiness")
        self.play(FadeIn(halos[2]), FadeIn(tags[2]), FadeOut(how3), run_time=0.7)
        self.wait(max(self.left() - 0.3, 0.1))

        ## Each paper finds a way to represent that relation explicitly, rather than hoping
        ## it emerges from two individuals.
        row_y = -3.2
        targets = VGroup()
        for x in xs:
            pin = VGroup(Dot(radius=0.07), Line(LEFT * 0.55, RIGHT * 0.55), Dot(radius=0.07))
            pin[0].move_to(LEFT * 0.62)
            pin[2].move_to(RIGHT * 0.62)
            pin.set_color(GLOW)
            targets.add(VGroup(glow(pin[1]), pin).move_to([x, row_y, 0]))
        explicit = Text("each paper represents the relation explicitly", font_size=24).set_color(GLOW).move_to(between)
        others = VGroup(frames, heads, words, graph, bars, meantime, crate, carriers, floor2, anchors, mesh, team, links, chips, hours, tags)
        self.until("represent that relation")
        self.play(Transform(others, dim(others, 0.3)), *[ReplacementTransform(h, t) for h, t in zip(halos, targets)], FadeOut(between), FadeIn(explicit), run_time=1.0)
        self.until("rather than")
        self.play(LaggedStart(*[Indicate(t, color=WHITE, scale_factor=1.15) for t in targets], lag_ratio=0.2), run_time=max(self.left() - 0.2, 0.6))

        ## The meantime constraint from 2022, holding the tabletop for as long as the leg is
        ## screwed, is the same kind of fact as EgoSwarm's handover rule, releasing only
        ## after the partner holds. One stored it as a symbol; the other learns it inside a
        ## policy.
        self.play(FadeOut(VGroup(others, targets, explicit)), run_time=0.7)
        left = interval_bars([("hold tabletop (assistant)", 0.4, 4.6, HOLD_C), ("screw leg 1 (operator)", 1.1, 3.9, SCREW_C)], width=5.2, height=0.45, gap=0.85)
        right = interval_bars([("A holds the garment", 0.3, 3.4, AGENT_A), ("B grasps it", 2.3, 4.7, AGENT_B)], width=5.2, height=0.45, gap=0.85)
        left.move_to(LEFT * 3.6 + UP * 0.2)
        right.move_to(RIGHT * 3.6 + UP * 0.2)
        titles = VGroup(
            VGroup(Text("2022: the meantime constraint", font_size=24), Text("hold for as long as the leg is screwed", font_size=17).set_color(GREY_A)).arrange(DOWN, buff=0.1).next_to(left, UP, buff=0.5),
            VGroup(Text("2026: EgoSwarm's handover rule", font_size=24), Text("release only after the partner holds", font_size=17).set_color(GREY_A)).arrange(DOWN, buff=0.1).next_to(right, UP, buff=0.5),
        )
        spans = VGroup(
            VGroup(*[DashedLine([left[0][0].get_left()[0] + d, left[0][0].get_bottom()[1], 0], [left[0][0].get_left()[0] + d, left[1][0].get_bottom()[1], 0], dash_length=0.06) for d in (0.0, left[0][0].get_width())]).set_stroke(GLOW, 2),
            VGroup(DashedLine([right[1][0].get_left()[0], right[0][0].get_top()[1], 0], [right[1][0].get_left()[0], right[1][0].get_bottom()[1], 0], dash_length=0.06),
                   DashedLine([right[0][0].get_right()[0], right[0][0].get_top()[1], 0], [right[0][0].get_right()[0], right[1][0].get_bottom()[1], 0], dash_length=0.06)).set_stroke(GLOW, 2),
        )
        overlap = Rectangle(width=right[0][0].get_right()[0] - right[1][0].get_left()[0], height=1.5).set_stroke(width=0).set_fill(GLOW, 0.12)
        overlap.move_to([(right[0][0].get_right()[0] + right[1][0].get_left()[0]) / 2, (right[0][0].get_y() + right[1][0].get_y()) / 2, 0])
        both = Text("both hold here", font_size=16).set_color(GLOW).next_to(overlap, DOWN, buff=0.12)
        same = Text("the same kind of fact", font_size=26).set_color(GLOW).move_to(UP * 3.2)
        symbol = card("stored as a symbol", GREY_A, 22).next_to(left, DOWN, buff=1.0)
        learned = card("learned inside a policy", ROBOT, 22).next_to(right, DOWN, buff=1.0)
        self.play(FadeIn(titles[0], shift=DOWN * 0.1), run_time=0.6)
        self.until("holding the tabletop")
        self.play(GrowFromEdge(left[0][0], LEFT), FadeIn(left[0][1]), run_time=0.7)
        self.play(GrowFromEdge(left[1][0], LEFT), FadeIn(left[1][1]), run_time=0.7)
        self.play(ShowCreation(spans[0]), run_time=0.5)
        self.until("same kind of fact")
        self.play(FadeIn(same, shift=DOWN * 0.1), FadeIn(titles[1], shift=DOWN * 0.1), run_time=0.6)
        self.until("releasing only")
        self.play(GrowFromEdge(right[0][0], LEFT), FadeIn(right[0][1]), run_time=0.7)
        self.play(GrowFromEdge(right[1][0], LEFT), FadeIn(right[1][1]), run_time=0.7)
        self.play(ShowCreation(spans[1]), FadeIn(overlap), FadeIn(both), run_time=0.6)
        self.until("One stored")
        self.play(FadeIn(symbol, shift=UP * 0.1), run_time=0.6)
        self.until("the other learns")
        self.play(FadeIn(learned, shift=UP * 0.1), run_time=0.6)
        self.wait(max(self.left() - 0.3, 0.1))
        # End card, with no narration over it: the three papers of the series
        refs = VGroup(
            Text("You, Ji, Yang & Liu, From human-human collaboration to human-robot collaboration (ICAC 2022)", font_size=17),
            Text("Lin, Du, Wang, Liu, Zhang, Yu, Zhang, Knoll & Chen, CoCarry (arXiv 2610.32460, 2026)", font_size=17),
            Text("Liu, Chen, Li, Li & Yin, EgoSwarm (arXiv 2611.20100, 2026)", font_size=17),
        ).set_color(GREY_B).arrange(DOWN, buff=0.12).to_edge(DOWN, buff=0.35)
        self.play(FadeIn(refs, shift=UP * 0.15), run_time=0.8)
        self.wait(3.0)
