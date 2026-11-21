"""Study series, video 1 of 6: You, Ji, Yang & Liu (ICAC 2022), "From human-human
collaboration to human-robot collaboration: automated generation of assembly task
knowledge model". Cardiff University.

Two people assemble an IKEA LACK table; a camera watches; the system cuts the video into
actions with hand-written rules, finds the order the actions must follow (a task graph),
stores action pairs with timing constraints in a semantic model, and a KUKA arm uses it
to play the assistant.

Paper notes (read visually from the PDF, every number below is in them):
/private/tmp/claude-501/-Users-heejay-Desktop-rollout/58fe4b2b-b78a-471d-934f-1c0bc02250e5/scratchpad/papers/hrc/notes.md

Each class is one clip. Each `##` line is the narration for the beat below it. The voice
sets the timing: a beat lasts at least as long as its line, and self.until("words") cues
an animation to the moment those words are spoken. `# VISUAL:` comments are the plan for
the beat; replace the `self.wait(0.1)` placeholders with the animation.

Render order: intro, setup, parser, states, graph, semantic, robot, outro
"""

from manimlib import *
from raenimgl import *
from narration import Narrated
from random import seed

seed(41)
np.random.seed(41)

_Text = Text


def Text(text, *args, **kwargs):
    """Text, with "$" drawn in Helvetica Neue: Apple SD Gothic Neo's dollar sign comes out
    as a stroke six units tall."""
    if "$" in text:
        kwargs["t2f"] = {**kwargs.get("t2f", {}), "$": "Helvetica Neue"}
    return _Text(text, *args, **kwargs)


def Mono(text, font_size=20, color=WHITE, **kwargs):
    """Monospace, for the semantic model's query results. With t2c, the rest stays white."""
    text_ = _Text(text, font="Menlo", font_size=font_size, **kwargs)
    return text_ if kwargs.get("t2c") else text_.set_color(color)


# Series palette, shared by all six study videos
LEAD = "#FF9F5A"  # warm: the main operator (first person)
ASSIST = "#6FA8FF"  # blue: the assistant (second person)
ROBOT = MINT  # the robot, and anything the system learned
OBJ = "#D4B24C"  # objects: table legs, tabletop
STEEL = "#7D838C"
FAIL = "#E06C6C"
# Action colours, matching the paper's Figure 4
IDLE = "#E06C6C"
GRASP = "#B9DDB0"
MOVE = "#3DBE6B"
HANDOVER = "#A0A0A0"
SCREW = "#C9A227"
HOLD = "#4FD8E8"

ACTION_COLOR = {"idle": IDLE, "grasp": GRASP, "move": MOVE, "handover": HANDOVER, "screw": SCREW, "hold": HOLD}
ACTIONS = ["idle", "grasp", "move", "handover", "screw", "hold"]

# The paper's Figure 4, example 1, in time units of 0 to 100. Each hold spans the
# partner's screw: the assistant steadies the tabletop while the leg goes in.
ASSIST_SEGMENTS = [
    (0, 4, "idle", ""), (4, 9, "grasp", "Leg1"), (9, 17, "move", "Leg1"), (17, 22, "handover", "Leg1"),
    (22, 25, "idle", ""), (25, 44, "hold", "Tabletop"), (44, 50, "idle", ""), (50, 55, "grasp", "Leg2"),
    (55, 63, "move", "Leg2"), (63, 68, "handover", "Leg2"), (68, 71, "idle", ""), (71, 92, "hold", "Tabletop"),
    (92, 100, "idle", ""),
]
LEAD_SEGMENTS = [
    (0, 17, "idle", ""), (17, 22, "handover", "Leg1"), (22, 28, "move", "Leg1"), (28, 42, "screw", "Leg1"),
    (42, 63, "idle", ""), (63, 68, "handover", "Leg2"), (68, 74, "move", "Leg2"), (74, 90, "screw", "Leg2"),
    (90, 100, "idle", ""),
]


# ---------------------------------------------------------------- shared pieces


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


def person(height=1.3, color=GREY_B):
    head = Circle(radius=0.17 * height).set_fill(color, 1).set_stroke(width=0)
    torso = RoundedRectangle(width=0.62 * height, height=0.5 * height, corner_radius=0.2 * height)
    torso.set_fill(color, 1).set_stroke(width=0)
    torso.next_to(head, DOWN, buff=0.05 * height)
    return VGroup(head, torso)


def bot(height=1.3, color=ROBOT):
    """A robot, drawn like person() but with a square head, eyes and an antenna."""
    head = RoundedRectangle(width=0.4 * height, height=0.32 * height, corner_radius=0.06 * height)
    head.set_fill(color, 1).set_stroke(width=0)
    torso = RoundedRectangle(width=0.62 * height, height=0.5 * height, corner_radius=0.08 * height)
    torso.set_fill(color, 1).set_stroke(width=0)
    torso.next_to(head, DOWN, buff=0.05 * height)
    eyes = VGroup(*[Dot(radius=0.035 * height).set_fill(BLACK, 1) for _ in range(2)]).arrange(RIGHT, buff=0.1 * height)
    eyes.move_to(head)
    antenna = Line(head.get_top(), head.get_top() + UP * 0.1 * height).set_stroke(color, 2)
    return VGroup(head, torso, eyes, antenna)


def carry_pair(left_kind, left_color, right_kind, right_color, height=1.7):
    """Two figures facing each other, carrying a box between them."""
    box = Square(side_length=0.36 * height).set_fill(OBJ, 0.9).set_stroke(width=0)
    a = left_kind(height, left_color)
    b = right_kind(height, right_color)
    a.next_to(box, LEFT, buff=0.18 * height)
    b.next_to(box, RIGHT, buff=0.18 * height)
    for fig in (a, b):
        fig.shift(UP * (box.get_center()[1] - fig[1].get_center()[1]))
    arms = VGroup(
        Line(a[1].get_right() + UP * 0.05 * height, box.get_left() + UP * 0.05 * height).set_stroke(left_color, 0.035 * height * 100),
        Line(b[1].get_left() + UP * 0.05 * height, box.get_right() + UP * 0.05 * height).set_stroke(right_color, 0.035 * height * 100),
    )
    return VGroup(arms, a, b, box)


def tip_at(end, toward, color, size=0.16):
    """A small filled arrowhead with its point at `end`, pointing along `toward`."""
    toward = np.array(toward, dtype=float)
    angle = np.arctan2(toward[1], toward[0])
    tri = Triangle().set_fill(color, 1).set_stroke(width=0).set_height(size)
    tri.rotate(angle - PI / 2)
    tri.shift(np.array(end) - tri.get_vertices()[0])
    return tri


def dashed_arrow(start, end, color=GREY_B, buff=0.1, width=2, dash=0.08):
    start, end = np.array(start, dtype=float), np.array(end, dtype=float)
    d = normalize(end - start)
    s, e = start + d * buff, end - d * buff
    line = DashedLine(s, e - d * 0.1, dash_length=dash).set_stroke(color, width)
    return VGroup(line, tip_at(e, d, color, size=0.15))


def counter(value_tracker, font_size=48, color=WHITE, fmt="{:d}"):
    """A number in the video's font that follows a ValueTracker."""
    return always_redraw(lambda: Text(fmt.format(int(round(value_tracker.get_value()))), font_size=font_size).set_color(color))


# ------------------------------------------------------------------ robot arm


def direction(angle):
    return np.array([np.cos(angle), np.sin(angle), 0.0])


def joint_points(base, angles, lengths):
    points = [np.array(base, dtype=float)]
    heading = 0.0
    for angle, length in zip(angles, lengths):
        heading += angle
        points.append(points[-1] + length * direction(heading))
    return points, heading


def near(value, reference):
    return value + TAU * np.round((reference - value) / TAU)


class Arm:
    """A robot arm seen from the side: two long links, a wrist and a two-finger gripper.
    Its joint angles live in ValueTrackers."""

    def __init__(self, base, angles=(1.2, -1.6, -1.2), lengths=(2.0, 1.8, 0.3), scale=1.0,
                 body=STEEL, accent=ROBOT, grip=1.0, mount=True):
        self.base = np.array(base, dtype=float)
        self.lengths = [length * scale for length in lengths]
        self.scale = scale
        self.joints = [ValueTracker(a) for a in angles]
        self.grip = ValueTracker(grip)
        self.body = body
        self.accent = accent
        self.mount = mount
        self.mob = always_redraw(self.draw)

    def angles(self):
        return [j.get_value() for j in self.joints]

    def points(self, angles=None):
        return joint_points(self.base, self.angles() if angles is None else angles, self.lengths)

    def draw(self):
        s = self.scale
        points, heading = self.points()
        width = 15 * s
        parts = VGroup()
        if self.mount:
            plinth = RoundedRectangle(width=0.8 * s, height=0.3 * s, corner_radius=0.08 * s)
            parts.add(plinth.set_fill(self.body, 1).set_stroke(width=0).move_to(self.base + DOWN * 0.12 * s))
        parts.add(*[Line(p, q).set_stroke(self.body, width) for p, q in zip(points[:-1], points[1:])])
        d = direction(heading)
        n = np.array([-d[1], d[0], 0.0])
        tip = points[-1]
        gap = (0.05 + 0.13 * self.grip.get_value()) * s
        parts.add(Line(tip - n * (gap + 0.05 * s), tip + n * (gap + 0.05 * s)).set_stroke(self.body, width * 0.7))
        parts.add(*[Line(tip + k * n * gap, tip + k * n * gap + d * 0.3 * s).set_stroke(self.accent, width * 0.55) for k in (1, -1)])
        parts.add(*[Circle(radius=0.1 * s).set_fill(BLACK, 1).set_stroke(self.accent, 2 + 2 * s).move_to(p) for p in points[:-1]])
        return parts

    def solve(self, target, pitch=-PI / 2, elbow=1):
        l1, l2, l3 = self.lengths
        wrist = np.array(target, dtype=float) - direction(pitch) * (l3 + 0.24 * self.scale)
        v = wrist - self.base
        r = np.clip(np.linalg.norm(v[:2]), abs(l1 - l2) + 1e-3, l1 + l2 - 1e-3)
        bend = elbow * np.arccos(np.clip((r * r - l1 * l1 - l2 * l2) / (2 * l1 * l2), -1, 1))
        shoulder = np.arctan2(v[1], v[0]) - np.arctan2(l2 * np.sin(bend), l1 + l2 * np.cos(bend))
        wrist_angle = pitch - shoulder - bend
        return [near(a, c) for a, c in zip((shoulder, bend, wrist_angle), self.angles())]

    def pose(self, target, pitch=-PI / 2, elbow=1, grip=None):
        for j, v in zip(self.joints, self.solve(target, pitch, elbow)):
            j.set_value(v)
        if grip is not None:
            self.grip.set_value(grip)
        return self

    def to(self, target, pitch=-PI / 2, elbow=1, grip=None):
        anims = [j.animate.set_value(v) for j, v in zip(self.joints, self.solve(target, pitch, elbow))]
        if grip is not None:
            anims.append(self.grip.animate.set_value(grip))
        return anims


def freeze(*mobs):
    """Stop redrawing, so things can be faded or dimmed like any other picture."""
    for mob in mobs:
        mob = getattr(mob, "mob", mob)
        mob.clear_updaters()


def still_arm(base, target, scale=1.0, pitch=-PI / 2, elbow=1, grip=0.6, accent=ROBOT):
    arm = Arm(base, scale=scale, accent=accent).pose(target, pitch=pitch, elbow=elbow, grip=grip)
    freeze(arm)
    return arm.draw()


# ------------------------------------------------------------ side-view workshop


def floor(y, x0=-7.2, x1=7.2):
    top = Line([x0, y, 0], [x1, y, 0]).set_stroke(GREY_C, 3)
    below = Rectangle(width=x1 - x0, height=4.0).set_stroke(width=0).set_fill("#121212", 1)
    below.move_to([(x0 + x1) / 2, y - 2.0, 0])
    return VGroup(below, top)


def slab_and_leg(T, x=-0.3, leg_at=-1.0):
    """The tabletop lying upside down on the platform, with one leg standing in it."""
    slab = Rectangle(width=3.2, height=0.34).set_fill(OBJ, 0.85).set_stroke("#8A7228", 1.5)
    slab.move_to([x, T + 0.17, 0])
    leg = Rectangle(width=0.26, height=1.5).set_fill(OBJ, 1).set_stroke("#8A7228", 1.5)
    leg.next_to(slab, UP, buff=0).set_x(leg_at)
    return slab, leg


def worker(color, at, T, hand, height=2.6):
    """A person standing behind the platform (side view), one arm reaching to `hand`."""
    body = person(height, color)
    body.move_to([at, 0, 0]).align_to([0, T - 0.25, 0], DOWN)
    shoulder = body[1].get_top() + DOWN * 0.18 * height / 2.6 + (RIGHT if hand[0] > at else LEFT) * 0.25 * height / 2.6
    arm = Line(shoulder, hand).set_stroke(color, 13)
    grip = Dot(hand, radius=0.11).set_fill(color, 1)
    return VGroup(arm, body, grip)


def twist_marks(center, radius=0.32, color=LEAD):
    """Two curved arrows around a point: something being screwed in."""
    arcs = VGroup()
    for k in (0, 1):
        arc = Arc(start_angle=0.3 + k * PI, angle=PI * 0.6, radius=radius, arc_center=center)
        arc.set_stroke(color, 3)
        end = arc.get_end()
        arcs.add(VGroup(arc, tip_at(end, arc.get_end() - arc.point_from_proportion(0.9), color, size=0.13)))
    return arcs


def depth_camera(width=1.3):
    body = RoundedRectangle(width=width, height=0.32, corner_radius=0.1).set_fill("#202226", 1).set_stroke(GREY_A, 2)
    lenses = VGroup(*[Circle(radius=0.075).set_fill(GREY_D, 1).set_stroke(GREY_A, 1.2) for _ in range(3)]).arrange(RIGHT, buff=0.22)
    lenses.move_to(body)
    return VGroup(body, lenses)


# ----------------------------------------------------------- actions and bars


def chip(motion, obj="", font_size=18, width=None, height=0.46):
    """An action as a rounded chip in its action colour: 'handover leg1'."""
    color = ACTION_COLOR[motion]
    label = Text(f"{motion} {obj}".strip(), font_size=font_size)
    box = RoundedRectangle(width=width or label.get_width() + 0.36, height=height, corner_radius=0.1)
    box.set_stroke(color, 2).set_fill(color, 0.22)
    label.move_to(box)
    group = VGroup(box, label)
    group.motion, group.obj = motion, obj
    return group


def action_bar(segments, width=12.0, height=0.42, total=100, font_size=14, names=True):
    """Solid blocks in action colours, with the object name on each."""
    bar = VGroup()
    unit = width / total
    for start, end, motion, obj in segments:
        block = Rectangle(width=(end - start) * unit, height=height).set_fill(ACTION_COLOR[motion], 1).set_stroke(BLACK, 1.2)
        block.move_to([(start + end) / 2 * unit - width / 2, 0, 0])
        label = VGroup()
        if obj and names:
            label = Text(obj, font_size=font_size).set_color(BLACK).move_to(block)
            if label.get_width() > block.get_width() - 0.08:
                label.set_width(block.get_width() - 0.1)
        seg = VGroup(block, label)
        seg.start, seg.end, seg.motion = start, end, motion
        bar.add(seg)
    bar.unit = unit
    return bar


def legend(font_size=18):
    items = VGroup()
    for name in ACTIONS:
        swatch = Square(side_length=0.22).set_fill(ACTION_COLOR[name], 1).set_stroke(width=0)
        items.add(VGroup(swatch, Text(name, font_size=font_size).set_color(GREY_A)).arrange(RIGHT, buff=0.12))
    return items.arrange(RIGHT, buff=0.45)


# --------------------------------------------------------- pipeline and cards


def mini_graph(width=1.9, height=0.9, node=(0.3, 0.18)):
    """Begin, two chains of handover-move-screw, Termination."""
    begin = Dot(radius=0.07).set_fill(GREY_A, 1).move_to(LEFT * width / 2)
    end = Dot(radius=0.07).set_fill(GREY_A, 1).move_to(RIGHT * width / 2)
    xs = np.linspace(-width / 2 + width * 0.24, width / 2 - width * 0.24, 3)
    rows = VGroup()
    lines = VGroup()
    for y in (height / 4, -height / 4):
        nodes = VGroup(
            *[
                RoundedRectangle(width=node[0], height=node[1], corner_radius=0.04).set_fill(ACTION_COLOR[m], 1).set_stroke(width=0).move_to([x, y, 0])
                for x, m in zip(xs, ("handover", "move", "screw"))
            ]
        )
        rows.add(nodes)
        points = [begin.get_center()] + [n.get_center() for n in nodes] + [end.get_center()]
        for p, q in zip(points, points[1:]):
            lines.add(Line(p, q))
    lines.set_stroke(GREY_B, 1.5)
    group = VGroup(lines, rows, begin, end)
    group.lines, group.rows = lines, rows
    return group


def demo_icon(h=0.85):
    a = person(h, LEAD).move_to(LEFT * 0.62)
    b = person(h, ASSIST).move_to(RIGHT * 0.62)
    desk = Rectangle(width=0.72, height=0.08).set_fill(GREY_B, 1).set_stroke(width=0).move_to(DOWN * 0.12)
    top = Rectangle(width=0.4, height=0.07).set_fill(OBJ, 1).set_stroke(width=0).next_to(desk, UP, buff=0)
    return VGroup(desk, top, a, b)


def seg_icon(width=1.75):
    one = action_bar([(0, 1, "idle", ""), (1, 2, "grasp", ""), (2, 3.2, "move", ""), (3.2, 4.2, "handover", ""), (4.2, 5, "idle", "")], width=width, height=0.2, total=5)
    two = action_bar([(0, 3.2, "idle", ""), (3.2, 4.2, "handover", ""), (4.2, 5, "idle", "")], width=width, height=0.2, total=5)
    return VGroup(one, two).arrange(DOWN, buff=0.14)


def tree_icon():
    def node(color, width):
        return RoundedRectangle(width=width, height=0.16, corner_radius=0.04).set_fill(color, 1).set_stroke(width=0)

    root = node(GREY_A, 0.55).move_to(UP * 0.48)
    mids = VGroup(node(GREY_A, 0.4).move_to(LEFT * 0.45), node(GREY_A, 0.4).move_to(RIGHT * 0.45))
    leaves = VGroup()
    for mid in mids:
        leaves.add(*[node(ACTION_COLOR[m], 0.22).move_to(mid.get_center() + DOWN * 0.48 + RIGHT * dx) for m, dx in zip(("handover", "move", "screw"), (-0.27, 0, 0.27))])
    lines = VGroup(*[Line(root.get_center(), m.get_center()) for m in mids])
    lines.add(*[Line(mids[k // 3].get_center(), leaf.get_center()) for k, leaf in enumerate(leaves)])
    lines.set_stroke(GREY_B, 1.5)
    return VGroup(lines, root, mids, leaves)


def semantic_icon():
    center = Circle(radius=0.15).set_fill(WHITE, 1).set_stroke(width=0)
    colors = [LEAD, ASSIST, OBJ, GREY_B, GREY_B]
    sats = VGroup(*[Circle(radius=0.11).set_fill(c, 1).set_stroke(width=0).move_to(0.58 * direction(PI / 2 + k * TAU / 5)) for k, c in enumerate(colors)])
    lines = VGroup(*[Line(ORIGIN, s.get_center()).set_stroke(GREY_B, 1.5) for s in sats])
    return VGroup(lines, center, sats)


def hrc_icon():
    T = -0.35
    desk = Line([-0.85, T, 0], [0.85, T, 0]).set_stroke(GREY_B, 3)
    who = person(0.8, LEAD).move_to([-0.55, T + 0.3, 0])
    arm = still_arm([0.6, T, 0], [-0.05, T + 0.25, 0], scale=0.26, elbow=1, grip=0.5)
    return VGroup(desk, who, arm)


def pipeline(numbered=True, box=2.25, buff=0.45):
    names = [("Demonstration",), ("Action", "segmentation"), ("Task graph",), ("Semantic", "model"), ("HRC planning", "& execution")]
    icons = [demo_icon(), seg_icon(), tree_icon(), semantic_icon(), hrc_icon()]
    steps = VGroup()
    for k, (name, icon) in enumerate(zip(names, icons)):
        frame = RoundedRectangle(width=box, height=box, corner_radius=0.18).set_stroke(GREY_B, 1.5).set_fill(GREY_E, 0.35)
        icon.move_to(frame)
        label = VGroup(*[Text(n, font_size=20) for n in name]).arrange(DOWN, buff=0.08).next_to(frame, DOWN, buff=0.18)
        step = VGroup(frame, icon, label)
        if numbered:
            step.add(Text(str(k + 1), font_size=22).set_color(GREY_B).move_to(frame.get_corner(UL) + DR * 0.25))
        steps.add(step)
    steps.arrange(RIGHT, buff=buff, aligned_edge=UP)
    arrows = VGroup(*[Arrow(a[0].get_right(), b[0].get_left(), buff=0.06, stroke_width=3).set_color(GREY_B) for a, b in zip(steps, steps[1:])])
    group = VGroup(steps, arrows)
    group.steps, group.arrows = steps, arrows
    return group


def motion_icon():
    pair = carry_pair(bot, ROBOT, bot, ROBOT, height=1.15)
    return pair


def policy_icon():
    spots = [np.array([-0.85, -0.35, 0]), np.array([0.85, -0.35, 0]), np.array([0, 0.55, 0])]
    rings = VGroup(*[Circle(radius=0.5).move_to(p).set_stroke(ROBOT, 1.5, opacity=0.5).set_fill(ROBOT, 0.06) for p in spots])
    bots = VGroup(*[bot(0.62, ROBOT).move_to(p) for p in spots])
    links = VGroup(
        *[DashedLine(spots[i], spots[j], dash_length=0.07, buff=0.32).set_stroke(GREY_A, 1.5) for i, j in ((0, 1), (1, 2), (2, 0))]
    )
    group = VGroup(rings, links, bots)
    group.rings, group.links, group.bots = rings, links, bots
    return group


def series_cards():
    specs = [
        ("PLAN", ("which steps,", "in what order"), "You et al. (2022)", lambda: mini_graph(2.6, 1.3, node=(0.42, 0.26))),
        ("MOTION", ("how two bodies move", "around one object"), "CoCarry (2026)", motion_icon),
        ("POLICY", ("what each robot does next,", "from what it senses"), "EgoSwarm (2026)", policy_icon),
    ]
    cards = VGroup()
    for title, blurb, cite, icon in specs:
        frame = RoundedRectangle(width=3.8, height=4.6, corner_radius=0.2).set_stroke(GREY_B, 1.5).set_fill(GREY_E, 0.35)
        pic = icon().move_to(frame.get_top() + DOWN * 1.2)
        name = Text(title, font_size=40).move_to(frame.get_center() + DOWN * 0.3)
        words = VGroup(*[Text(b, font_size=20).set_color(GREY_A) for b in blurb]).arrange(DOWN, buff=0.08).next_to(name, DOWN, buff=0.25)
        source = Text(cite, font_size=20).set_color(GREY_B).move_to(frame.get_bottom() + UP * 0.42)
        c = VGroup(frame, pic, name, words, source)
        c.frame, c.pic, c.name, c.words, c.source = frame, pic, name, words, source
        cards.add(c)
    cards.arrange(RIGHT, buff=0.45)
    return cards


def light(card_, on=True):
    """Animations that put one series card forward (or back)."""
    if on:
        return [card_.frame.animate.set_stroke(WHITE, 3).set_fill(GREY_D, 0.45)]
    return [card_.frame.animate.set_stroke(GREY_B, 1.5).set_fill(GREY_E, 0.35)]


# ------------------------------------------------------ the bench, from above


def keyed(keys, t):
    """The value at time t from [(t0, v0), (t1, v1), ...], eased between neighbours."""
    if t <= keys[0][0]:
        return np.array(keys[0][1], dtype=float)
    for (t0, v0), (t1, v1) in zip(keys, keys[1:]):
        if t <= t1:
            a = smooth((t - t0) / (t1 - t0)) if t1 > t0 else 1.0
            v0, v1 = np.array(v0, dtype=float), np.array(v1, dtype=float)
            return v0 + (v1 - v0) * a
    return np.array(keys[-1][1], dtype=float)


def top_person(color, scale=1.0):
    shoulders = RoundedRectangle(width=1.0, height=0.36, corner_radius=0.18).set_fill(color, 0.9).set_stroke(width=0)
    head = Circle(radius=0.2).set_fill(color, 1).set_stroke(BLACK, 2)
    return VGroup(shoulders, head).scale(scale)


class Bench:
    """The demonstration seen from above, driven by one clock. Clock 0 to 100 acts out the
    paper's Figure 4, example 1: leg 1 by 44, leg 2 by 100 (see the SEGMENTS above)."""

    HOLE1 = (-1.6, -0.8)
    HOLE2 = (-1.6, 0.3)
    REST_A = (1.95, 1.35)
    REST_L = (-0.85, -1.35)
    PASS_A = (-0.5, 0.3)
    PASS_L = (-0.5, -0.1)
    HOLD = (-2.5, 0.3)
    LEG1 = (1.4, 0.6)
    LEG2 = (1.4, 0.2)
    LEAD_BODY = (-1.2, -1.75)

    def __init__(self, center=ORIGIN, scale=1.0, tags=True):
        self.center = np.array([*np.array(center, dtype=float)[:2], 0.0])
        self.s = scale
        self.clock = ValueTracker(0)
        s = scale
        platform = Rectangle(width=8.0, height=2.4).set_fill("#1B1E23", 1).set_stroke(GREY_C, 2)
        top = Square(side_length=1.4).set_fill(OBJ, 0.3).set_stroke(OBJ, 2).move_to([-2.2, -0.25, 0])
        holes = VGroup(*[Circle(radius=0.07).set_stroke(OBJ, 1.5).move_to([*p, 0]) for p in (self.HOLE1, self.HOLE2)])
        self.platform, self.top, self.holes = platform, top, holes
        self.static = VGroup(platform, top, holes)
        self.static.scale(s, about_point=ORIGIN).shift(self.center)
        for part in self.static.family_members_with_points():
            part.set_stroke(width=part.get_stroke_width() * max(s, 0.5))
        A, L = ASSIST, LEAD
        self.assist_body = [(0, (1.6, 1.75)), (9, (1.6, 1.75)), (17, (-0.2, 1.75)), (22, (-0.2, 1.75)), (25, (-1.8, 1.75)),
                            (44, (-1.8, 1.75)), (50, (1.6, 1.75)), (55, (1.6, 1.75)), (63, (-0.2, 1.75)), (68, (-0.2, 1.75)),
                            (71, (-1.8, 1.75))]
        self.assist_hand = [(0, self.REST_A), (1, self.REST_A), (4, self.LEG1), (9, self.LEG1), (17, self.PASS_A), (22, self.PASS_A),
                            (25, self.HOLD), (44, self.HOLD), (50, self.LEG2), (55, self.LEG2), (63, self.PASS_A), (68, self.PASS_A),
                            (71, self.HOLD), (92, self.HOLD), (96, (-1.45, 1.35))]
        self.lead_hand = [(0, self.REST_L), (14, self.REST_L), (17, self.PASS_L), (22, self.PASS_L), (28, self.HOLE1), (42, self.HOLE1),
                          (45, self.REST_L), (60, self.REST_L), (63, self.PASS_L), (68, self.PASS_L), (74, self.HOLE2), (90, self.HOLE2),
                          (93, self.REST_L)]
        self.legs = [
            dict(pos=[(9, self.LEG1), (17, self.PASS_A), (19.5, (-0.5, 0.1)), (22, self.PASS_L), (28, self.HOLE1)],
                 length=[(24, 1.5), (28, 0.26)], angle=[(28, 0.0), (42, 3 * PI)],
                 twist=[(27, 0), (28.5, 1), (41, 1), (42.5, 0)], hole=self.HOLE1),
            dict(pos=[(55, self.LEG2), (63, self.PASS_A), (65.5, (-0.5, 0.1)), (68, self.PASS_L), (74, self.HOLE2)],
                 length=[(70, 1.5), (74, 0.26)], angle=[(74, 0.0), (90, 3 * PI)],
                 twist=[(73, 0), (74.5, 1), (89, 1), (90.5, 0)], hole=self.HOLE2),
        ]
        self.hold_ring = [(24, 0), (25.5, 1), (43, 1), (44.5, 0), (70, 0), (71.5, 1), (91, 1), (92.5, 0)]
        self.leg_mobs = [always_redraw(lambda k=k: self.draw_leg(k)) for k in range(2)]
        self.twists = [always_redraw(lambda k=k: self.draw_twist(k)) for k in range(2)]
        self.ring = always_redraw(self.draw_ring)
        self.assist = always_redraw(lambda: self.draw_person(A, self.assist_body, self.assist_hand))
        self.lead = always_redraw(lambda: self.draw_person(L, [(0, self.LEAD_BODY)], self.lead_hand))
        self.dynamic = [*self.leg_mobs, self.ring, *self.twists, self.assist, self.lead]
        self.tags = VGroup()
        if tags:
            self.lead_tag = Text("main operator", font_size=22).set_color(L).next_to(self.P(self.LEAD_BODY), DOWN, buff=0.3 * s + 0.05)
            self.assist_tag = always_redraw(
                lambda: Text("assistant", font_size=22).set_color(A).next_to(self.P(keyed(self.assist_body, self.clock.get_value())), UP, buff=0.3 * s + 0.05)
            )
            self.dynamic.append(self.assist_tag)
            self.tags = VGroup(self.lead_tag, self.assist_tag)

    def P(self, p):
        p = np.array(p, dtype=float)
        return self.center + self.s * np.array([p[0], p[1], 0.0])

    def t(self):
        return self.clock.get_value()

    def draw_person(self, color, body_keys, hand_keys):
        s, t = self.s, self.t()
        body = self.P(keyed(body_keys, t))
        hand = self.P(keyed(hand_keys, t))
        fig = top_person(color, s).move_to(body)
        side = 1 if hand[0] >= body[0] else -1
        shoulder = body + np.array([0.4 * side * s, 0, 0])
        arm = Line(shoulder, hand).set_stroke(color, 7 * s)
        dot = Dot(hand, radius=0.1 * s).set_fill(color, 1).set_stroke(BLACK, 1.5 * s)
        return VGroup(arm, fig, dot)

    def draw_leg(self, k):
        s, t = self.s, self.t()
        leg = self.legs[k]
        pos = self.P(keyed(leg["pos"], t))
        length = float(keyed(leg["length"], t))
        angle = float(keyed(leg["angle"], t))
        rect = Rectangle(width=length * s, height=0.2 * s).set_fill(OBJ, 1).set_stroke(BLACK, 1.5 * s)
        return rect.rotate(angle).move_to(pos)

    def draw_twist(self, k):
        s, t = self.s, self.t()
        leg = self.legs[k]
        op = float(keyed(leg["twist"], t))
        if op < 0.02:
            return VGroup()
        angle = float(keyed(leg["angle"], t))
        center = self.P(leg["hole"])
        marks = VGroup()
        for j in (0, 1):
            arc = Arc(start_angle=angle + j * PI, angle=PI * 0.55, radius=0.3 * s, arc_center=center)
            marks.add(arc.set_stroke(SCREW, 3 * max(s, 0.6), opacity=op))
        return marks

    def draw_ring(self):
        s, t = self.s, self.t()
        op = float(keyed(self.hold_ring, t))
        if op < 0.02:
            return VGroup()
        return Circle(radius=0.24 * s).move_to(self.P(self.HOLD)).set_stroke(HOLD, 3 * max(s, 0.6), opacity=op)

    def group(self):
        return VGroup(self.static, *self.dynamic, *([self.lead_tag] if self.tags else []))

    def freeze(self):
        for m in self.dynamic:
            m.clear_updaters()

    def run(self, to, **kwargs):
        return self.clock.animate.set_value(to).set_anim_args(rate_func=linear, **kwargs)


# ------------------------------------------------------------------------ clips


class intro(Narrated, InteractiveScene, Scene2D):
    def construct(self):
        ## This is a study series on three papers about one question: how can robots learn
        ## to work together, with people or with each other, by watching people work
        ## together?
        series = Text("a study series on three papers", font_size=24).set_color(GREY_B).to_edge(UP, buff=0.5)
        ask = VGroup(
            Text("How can robots learn to work together,", font_size=36),
            Text("by watching people work together?", font_size=36),
        ).arrange(DOWN, buff=0.2).next_to(series, DOWN, buff=0.4)
        people = carry_pair(person, LEAD, person, ASSIST, height=2.0).move_to([-4.2, -1.1, 0])
        watcher = bot(1.6, ROBOT).move_to([0.0, -0.8, 0])
        sight = VGroup(
            DashedLine(watcher[0].get_left(), people.get_corner(UR) + RIGHT * 0.1, dash_length=0.1),
            DashedLine(watcher[0].get_left(), people.get_corner(DR) + RIGHT * 0.1 + UP * 0.4, dash_length=0.1),
        ).set_stroke(ROBOT, 2, opacity=0.7)
        mixed = carry_pair(person, LEAD, bot, ROBOT, height=2.0).move_to([4.2, -1.1, 0])
        robots = carry_pair(bot, ROBOT, bot, ROBOT, height=2.0).move_to(mixed)
        under = lambda m, words, color: Text(words, font_size=22).set_color(color).next_to(m, DOWN, buff=0.45)
        people_label = under(people, "people working together", GREY_A)
        watch_label = under(watcher, "a robot watching", ROBOT).align_to(people_label, UP)
        with_people = under(mixed, "with people", GREY_A).align_to(people_label, UP)
        with_robots = under(mixed, "or with each other", GREY_A).align_to(people_label, UP)
        self.play(FadeIn(series), FadeIn(people, shift=RIGHT * 0.3), FadeIn(people_label), run_time=0.9)
        self.play(people.animate.shift(RIGHT * 0.3), rate_func=there_and_back, run_time=max(self.time_to("how can robots"), 0.8))
        self.play(FadeIn(ask[0], shift=DOWN * 0.15), FadeIn(watcher, shift=LEFT * 0.2), ShowCreation(sight), FadeIn(watch_label), run_time=0.9)
        self.until("with people")
        self.play(FadeIn(mixed, shift=LEFT * 0.3), FadeIn(with_people), run_time=0.7)
        self.until("each other")
        self.play(
            ReplacementTransform(mixed[1], robots[1]), mixed[0][0].animate.set_stroke(ROBOT),
            ReplacementTransform(with_people, with_robots), run_time=0.7,
        )
        self.until("by watching")
        self.play(FadeIn(ask[1], shift=DOWN * 0.15), run_time=0.6)
        self.play(*[ShowPassingFlash(s.copy().set_stroke(ROBOT, 5, opacity=1), time_width=0.5) for s in sight], run_time=max(self.left() - 0.2, 0.6))

        ## The three papers answer it at three levels. The first learns the plan: which
        ## steps a task has, and what order they go in.
        cards = series_cards().move_to(DOWN * 0.15)
        plan, motion, policy = cards
        everything = VGroup(series, ask, people, watcher, sight, mixed[0], mixed[2], mixed[3], robots[1], people_label, watch_label, with_robots)
        self.play(FadeOut(everything), run_time=0.5)
        self.play(LaggedStart(*[FadeIn(VGroup(c.frame, c.pic, c.name, c.words), shift=UP * 0.2) for c in cards], lag_ratio=0.35), run_time=1.4)
        self.until("The first")
        self.play(*light(plan), FadeIn(plan.source, shift=UP * 0.1), run_time=0.6)
        self.until("which steps")
        nodes = [n for row in plan.pic.rows for n in row]
        self.play(LaggedStart(*[Indicate(n, color=WHITE, scale_factor=1.3) for n in nodes], lag_ratio=0.12), run_time=1.1)
        self.until("what order")
        flashes = plan.pic.lines.copy().set_stroke(WHITE, 4)
        self.play(ShowPassingFlash(flashes, time_width=0.6), run_time=max(self.left() - 0.1, 0.8))

        ## The second learns the motion: how two bodies should move around one shared
        ## object. The third learns the policy: what each robot should do next, using only
        ## what it can sense itself.
        self.play(*light(plan, False), *light(motion), FadeIn(motion.source, shift=UP * 0.1), run_time=0.6)
        self.until("how two bodies")
        self.play(motion.pic.animate.shift(RIGHT * 0.35), rate_func=there_and_back, run_time=1.2)
        self.play(Rotate(motion.pic, 0.12), rate_func=there_and_back, run_time=1.0)
        self.until("The third")
        self.play(*light(motion, False), *light(policy), FadeIn(policy.source, shift=UP * 0.1), run_time=0.6)
        self.until("what each robot")
        self.play(*[ShowPassingFlash(l.copy().set_stroke(WHITE, 4), time_width=0.6) for l in policy.pic.links], run_time=1.0)
        self.until("using only")
        self.play(
            LaggedStart(*[r.animate.set_stroke(ROBOT, 3, opacity=1).set_fill(ROBOT, 0.16) for r in policy.pic.rings], lag_ratio=0.2),
            run_time=max(self.left() - 0.1, 0.8),
        )

        ## This video covers the first: a 2022 conference paper from Cardiff University, by
        ## Yingchao You, Ze Ji, Xintong Yang and Ying Liu.
        title = VGroup(
            Text("From human-human collaboration to human-robot collaboration:", font_size=32),
            Text("automated generation of assembly task knowledge model", font_size=32),
        ).arrange(DOWN, buff=0.18)
        authors = Text("Yingchao You, Ze Ji, Xintong Yang, Ying Liu", font_size=28)
        where = Text("Cardiff University · ICAC 2022", font_size=22).set_color(GREY_B)
        paper = VGroup(title, authors, where).arrange(DOWN, buff=0.4).move_to(DOWN * 0.9)
        badge = VGroup(plan.frame, plan.pic, plan.name, plan.words, plan.source)
        self.play(FadeOut(VGroup(motion, policy)), *light(plan, False), run_time=0.5)
        self.play(badge.animate.scale(0.5).move_to(UP * 2.35), run_time=0.8)
        self.until("a 2022")
        self.play(FadeIn(title, shift=UP * 0.2), run_time=0.9)
        self.until("Cardiff")
        self.play(FadeIn(where, shift=UP * 0.2), Indicate(badge, color=WHITE, scale_factor=1.05), run_time=0.9)
        self.until("by Yingchao")
        self.play(FadeIn(authors, shift=UP * 0.2), run_time=0.8)
        self.play(Indicate(authors, color=WHITE, scale_factor=1.03), run_time=max(self.left() - 0.2, 0.6))

        ## Picture a person assembling furniture, with a robot helping. To be useful, the
        ## robot needs task knowledge: which steps the job has, which must come before
        ## which, and what its own part is in each.
        T = -1.9
        ground = floor(T)
        slab, leg = slab_and_leg(T, x=-0.6, leg_at=-1.6)
        hand_at = leg.get_top() + DOWN * 0.25
        lead = worker(LEAD, -4.0, T, hand_at)
        arm = Arm([3.2, T, 0], scale=0.85).pose([2.2, T + 1.6, 0], elbow=1, grip=1.0)
        twist = twist_marks(hand_at, color=LEAD)
        bubble = RoundedRectangle(width=3.6, height=2.6, corner_radius=0.25).set_stroke(ROBOT, 2).set_fill(ROBOT, 0.06)
        bubble.move_to([3.9, 1.85, 0])
        bubble_title = Text("task knowledge", font_size=24).set_color(ROBOT).next_to(bubble.get_top(), DOWN, buff=0.22)
        asks = VGroup(*[Text(w, font_size=28) for w in ("steps?", "order?", "my part?")]).arrange(DOWN, buff=0.18, aligned_edge=LEFT)
        asks.next_to(bubble_title, DOWN, buff=0.25)
        self.play(FadeOut(VGroup(badge, paper)), run_time=0.5)
        self.play(FadeIn(lead), FadeIn(ground), FadeIn(slab), FadeIn(leg), run_time=0.8)
        self.play(FadeIn(twist), Rotate(twist, -PI, about_point=hand_at), run_time=1.0)
        self.until("with a robot")
        self.add(arm.mob)
        self.play(*arm.to([0.7, T + 0.62, 0], elbow=1, grip=0.6), FadeOut(twist), run_time=1.0)
        self.until("the robot needs")
        self.play(FadeIn(bubble), FadeIn(bubble_title), run_time=0.7)
        for word, line in zip(("which steps", "which must", "what its own"), asks):
            self.until(word)
            self.play(FadeIn(line, shift=UP * 0.15), run_time=0.5)
        self.play(*arm.to([0.7, T + 0.55, 0], elbow=1, grip=0.45), Indicate(asks[2], color=ROBOT, scale_factor=1.1), run_time=max(self.left() - 0.1, 0.6))

        ## Usually an expert writes that knowledge by hand, as a task graph and a library of
        ## skills. That's slow, and it has to be redone for every new task.
        freeze(arm)
        expert = VGroup(person(1.6, GREY_B), Text("an expert", font_size=22).set_color(GREY_A))
        expert[1].next_to(expert[0], DOWN, buff=0.2)
        expert.move_to([-5.4, -0.6, 0])
        clock_face = Circle(radius=0.42).set_stroke(GREY_A, 2.5)
        clock_hand = Line(ORIGIN, UP * 0.32).set_stroke(GREY_A, 3)
        clock = VGroup(clock_face, clock_hand).move_to([-5.4, 1.6, 0])
        clock_hand.put_start_and_end_on(clock_face.get_center(), clock_face.get_center() + UP * 0.32)
        board = RoundedRectangle(width=6.2, height=4.4, corner_radius=0.2).set_stroke(GREY_C, 1.5).move_to([-0.3, 0.1, 0])
        board_title = Text("task graph", font_size=22).set_color(GREY_B).next_to(board.get_top(), DOWN, buff=0.2)

        def hand_graph(spots, links):
            boxes = VGroup(*[RoundedRectangle(width=0.9, height=0.5, corner_radius=0.08).set_stroke(GREY_A, 2).move_to(board.get_center() + np.array([x, y, 0])) for x, y in spots])
            arrows = VGroup(*[Arrow(boxes[i].get_right(), boxes[j].get_left(), buff=0.08, stroke_width=3).set_color(GREY_A) for i, j in links])
            return VGroup(boxes, arrows)

        first_graph = hand_graph([(-2.3, -0.2), (-0.8, 0.6), (-0.8, -1.0), (0.7, 0.6), (0.7, -1.0), (2.2, -0.2)], [(0, 1), (0, 2), (1, 3), (2, 4), (3, 5), (4, 5)])
        second_graph = hand_graph([(-2.3, -0.2), (-0.9, -0.2), (0.6, 0.8), (0.6, -0.2), (0.6, -1.2), (2.1, 0.3), (2.1, -1.2)], [(0, 1), (1, 2), (1, 3), (1, 4), (2, 5), (3, 5), (4, 6)])
        skills = VGroup(Text("skills", font_size=22).set_color(GREY_B), *[Mono(w, 20, GREY_A) for w in ("grasp(leg)", "move(leg)", "screw(leg)", "hold(top)")])
        skills.arrange(DOWN, buff=0.22, aligned_edge=LEFT).move_to([4.9, 0.1, 0])
        new_task = card("a new task", FAIL, 20).next_to(board.get_top(), DOWN, buff=0.15).align_to(board, RIGHT).shift(LEFT * 0.2)
        scene5 = VGroup(lead, ground, slab, leg, arm.mob, bubble, bubble_title, asks)
        self.play(FadeOut(scene5), run_time=0.5)
        self.play(FadeIn(expert, shift=RIGHT * 0.2), ShowCreation(board), FadeIn(board_title), run_time=0.7)
        self.until("as a task graph")
        self.play(LaggedStart(*[ShowCreation(b) for b in first_graph[0]], *[GrowArrow(a) for a in first_graph[1]], lag_ratio=0.15), run_time=1.4)
        self.until("a library")
        self.play(LaggedStart(*[FadeIn(s, shift=RIGHT * 0.15) for s in skills], lag_ratio=0.2), run_time=1.0)
        self.until("That's slow")
        self.play(FadeIn(clock), run_time=0.3)
        self.play(Rotate(clock_hand, -TAU * 1.5, about_point=clock_face.get_center()), run_time=1.3, rate_func=linear)
        self.until("redone")
        self.play(FadeIn(new_task, shift=DOWN * 0.1), Uncreate(first_graph), Rotate(clock_hand, -TAU, about_point=clock_face.get_center()), run_time=0.8)
        self.play(LaggedStart(*[ShowCreation(b) for b in second_graph[0]], *[GrowArrow(a) for a in second_graph[1]], lag_ratio=0.12),
                  Rotate(clock_hand, -TAU * 1.5, about_point=clock_face.get_center()), run_time=max(self.left() - 0.1, 1.0))

        ## The paper's idea is to let two people do the task together while a camera
        ## watches, and build the task knowledge from the recording automatically.
        ground = floor(T)
        slab, leg = slab_and_leg(T, x=-0.6, leg_at=-1.6)
        lead = worker(LEAD, -4.0, T, leg.get_top() + DOWN * 0.25)
        assist = worker(ASSIST, 2.6, T, slab.get_corner(UR) + LEFT * 0.35)
        cam = depth_camera().move_to([-0.6, 2.9, 0])
        cone = VGroup(
            DashedLine(cam.get_bottom(), [-3.6, T + 0.3, 0], dash_length=0.1),
            DashedLine(cam.get_bottom(), [2.6, T + 0.3, 0], dash_length=0.1),
        ).set_stroke(GREY_B, 1.5, opacity=0.6)
        knowledge = card("task knowledge", ROBOT, 24, height=0.7).move_to([4.6, 2.9, 0])
        frames = VGroup(*[Rectangle(width=0.42, height=0.3).set_stroke(GREY_A, 1.5).set_fill(GREY_D, 0.6) for _ in range(6)])
        start_x, end_x = cam.get_right()[0] + 0.3, knowledge.get_left()[0] - 0.3
        for f in frames:
            f.move_to([start_x, 2.9, 0])
        auto = Text("automatically", font_size=22).set_color(ROBOT).move_to([(start_x + end_x) / 2, 2.35, 0])
        self.play(FadeOut(VGroup(expert, clock, board, board_title, second_graph, skills, new_task)), run_time=0.5)
        self.until("two people")
        self.play(FadeIn(ground), FadeIn(slab), FadeIn(leg), FadeIn(lead, shift=RIGHT * 0.2), FadeIn(assist, shift=LEFT * 0.2), run_time=0.8)
        self.until("a camera")
        self.play(FadeIn(cam, shift=DOWN * 0.2), ShowCreation(cone), run_time=0.7)
        self.until("build the task")
        self.play(FadeIn(knowledge, shift=LEFT * 0.2), run_time=0.5)
        stream = [f.animate.move_to([end_x, 2.9, 0]).set_opacity(0.0) for f in frames]
        self.play(LaggedStart(*stream, lag_ratio=0.25), FadeIn(auto, time_span=(1.2, 1.8)), run_time=max(self.left() - 0.2, 1.8))
        self.remove(frames)

        ## One person leads, the other assists, and the robot learns to be the assistant.
        lead_tag = Text("main operator", font_size=24).set_color(LEAD).next_to([-4.0, T, 0], DOWN, buff=0.35)
        assist_tag = Text("assistant", font_size=24).set_color(ASSIST).next_to([2.6, T, 0], DOWN, buff=0.35)
        robot_arm = still_arm([3.2, T, 0], slab.get_corner(UR) + LEFT * 0.35 + UP * 0.05, scale=0.85, elbow=1, grip=0.6)
        robot_tag = Text("assistant", font_size=24).set_color(ROBOT).move_to(assist_tag).set_x(3.2)
        self.play(FadeOut(VGroup(cam, cone, knowledge, auto)), FadeIn(lead_tag, shift=UP * 0.1), run_time=0.6)
        self.until("the other assists")
        self.play(FadeIn(assist_tag, shift=UP * 0.1), Indicate(assist, color=ASSIST, scale_factor=1.04), run_time=0.7)
        self.until("the robot learns")
        self.play(ReplacementTransform(assist, robot_arm), ReplacementTransform(assist_tag, robot_tag), run_time=1.1)
        self.play(Indicate(robot_tag, color=ROBOT, scale_factor=1.15), run_time=max(self.left() - 0.1, 0.5))

        ## The system has five steps. Record the two people. Cut the video into small
        ## actions. Find the order those actions must follow, as a graph.
        bright = pipeline().move_to(DOWN * 0.1)
        faint = dim(bright, 0.3)
        self.play(FadeOut(VGroup(ground, slab, leg, lead, robot_arm, lead_tag, robot_tag)), run_time=0.5)
        self.play(FadeIn(faint, lag_ratio=0.05), run_time=0.8)
        for k, cue in enumerate(("Record", "Cut the video", "Find the order")):
            self.until(cue)
            self.play(Transform(faint.steps[k], bright.steps[k]), *([Transform(faint.arrows[k - 1], bright.arrows[k - 1])] if k else []), run_time=0.6)
            if k == 1:
                blocks = [seg for bar_ in faint.steps[1][1] for seg in bar_]
                self.play(LaggedStart(*[Indicate(b, color=WHITE, scale_factor=1.25) for b in blocks], lag_ratio=0.12), run_time=max(self.time_to("Find the order") - 0.1, 0.6))
        third = faint.steps[2][1]
        self.play(ShowPassingFlash(third[0].copy().set_stroke(WHITE, 3), time_width=0.6), run_time=max(self.left() - 0.2, 0.6))

        ## Store each action, and how the two people's actions fit together, in a
        ## structured model. Then use that model to plan the robot's part.
        self.play(Transform(faint.steps[3], bright.steps[3]), Transform(faint.arrows[2], bright.arrows[2]), run_time=0.6)
        sem = faint.steps[3][1]
        self.play(LaggedStart(*[Indicate(s, color=WHITE, scale_factor=1.3) for s in sem[2]], lag_ratio=0.2), run_time=max(self.time_to("fit together") - 0.1, 0.6))
        self.play(LaggedStart(*[Indicate(s, color=WHITE, scale_factor=1.5) for s in sem[2][:2]], lag_ratio=0.4), run_time=0.9)
        self.play(ShowPassingFlash(sem[0].copy().set_stroke(WHITE, 3), time_width=0.6), run_time=max(self.time_to("Then use") - 0.1, 0.6))
        self.until("Then use")
        self.play(Transform(faint.steps[4], bright.steps[4]), Transform(faint.arrows[3], bright.arrows[3]), run_time=0.6)
        self.until("the robot's part")
        self.play(faint.animate.scale(0.5).to_edge(UP, buff=0.35), run_time=max(self.left() - 0.1, 0.7))


class setup(Narrated, InteractiveScene, Scene2D):
    def construct(self):
        ## The test task is an IKEA LACK side table: a square tabletop and four legs that
        ## screw into it. To keep things simple, only two legs are attached, since the
        ## other two repeat the same work.
        heading = Text("IKEA LACK side table", font_size=40).to_edge(UP, buff=0.5)
        depth = np.array([1.0, 0.6, 0])
        y0 = 0.4
        front = Rectangle(width=4.6, height=0.45).set_fill("#9C8235", 1).set_stroke("#6E5B24", 1.5).move_to([-0.5, y0 + 0.225, 0])
        corners = [front.get_corner(UL), front.get_corner(UR), front.get_corner(UR) + depth, front.get_corner(UL) + depth]
        top_face = Polygon(*corners).set_fill(OBJ, 1).set_stroke("#6E5B24", 1.5)
        side_face = Polygon(front.get_corner(UR), front.get_corner(DR), front.get_corner(DR) + depth, front.get_corner(UR) + depth)
        side_face.set_fill("#7E6A2C", 1).set_stroke("#6E5B24", 1.5)
        tabletop = VGroup(side_face, top_face, front)
        leg_h = 2.5
        spots = [front.get_corner(DL) + RIGHT * 0.25, front.get_corner(DR) + LEFT * 0.25,
                 front.get_corner(DL) + RIGHT * 0.25 + depth, front.get_corner(DR) + LEFT * 0.25 + depth]
        legs = VGroup()
        for k, spot in enumerate(spots):
            shade = OBJ if k < 2 else "#A88E3C"
            legs.add(Rectangle(width=0.42, height=leg_h).set_fill(shade, 1).set_stroke("#6E5B24", 1.5).move_to(spot + DOWN * leg_h / 2))
        # Back legs sit behind the tabletop, front legs in front of it
        table_art = VGroup(legs[2], legs[3], tabletop, legs[0], legs[1])
        names = VGroup(*[Text(f"leg {k + 1}", font_size=24).set_color(OBJ).next_to(legs[k], DOWN, buff=0.2) for k in range(2)])
        top_label = Text("tabletop", font_size=24).set_color(OBJ).next_to(top_face, UP, buff=0.15)
        skipped = VGroup(
            Text("legs 3 and 4", font_size=22).set_color(GREY_B),
            Text("repetitive, skipped", font_size=22).set_color(GREY_B),
        ).arrange(DOWN, buff=0.08, aligned_edge=LEFT).next_to(legs[3], RIGHT, buff=0.45).shift(UP * 0.3)
        self.play(Write(heading), run_time=max(self.time_to("a square") - 0.1, 0.8))
        self.until("a square")
        self.play(FadeIn(tabletop, shift=DOWN * 0.2), FadeIn(top_label), run_time=0.7)
        self.until("four legs")
        for leg in legs:
            leg.shift(DOWN * 0.9)
        self.add(legs[2], legs[3])
        self.bring_to_front(tabletop, top_label)
        self.play(LaggedStart(*[FadeIn(legs[k], shift=UP * 0.2) for k in (2, 3, 0, 1)], lag_ratio=0.15), run_time=0.7)
        self.until("screw into")
        joints = [legs[k].get_top() + UP * 0.9 for k in range(4)]
        # Scene.play brings what it animates to the front, so animate in back-to-front order
        self.play(legs[2].animate.shift(UP * 0.9), legs[3].animate.shift(UP * 0.9), Animation(tabletop),
                  legs[0].animate.shift(UP * 0.9), legs[1].animate.shift(UP * 0.9), Animation(top_label), run_time=0.8)
        marks = VGroup(*[twist_marks(j, radius=0.3, color=SCREW) for j in joints[:2]])
        self.play(FadeIn(marks), *[Rotate(m, -PI, about_point=j) for m, j in zip(marks, joints)], run_time=0.8)
        self.play(FadeOut(marks), run_time=0.3)
        self.until("only two legs")
        back = VGroup(legs[2], legs[3])
        self.play(back.animate.set_fill(GREY_D, 0.5).set_stroke(GREY_C, 1.5), Animation(tabletop), Animation(legs[0]), Animation(legs[1]),
                  FadeIn(names), run_time=0.8)
        self.until("since the other")
        self.play(FadeIn(skipped, shift=LEFT * 0.15), run_time=0.6)
        self.play(*[Indicate(n, color=OBJ, scale_factor=1.12) for n in names], run_time=max(self.left() - 0.2, 0.6))

        ## Two people stand on opposite sides of a platform. The main operator stands by the
        ## tabletop, far from the legs, and screws them in.
        bench = Bench(center=DOWN * 0.15)
        platform_label = Text("platform", font_size=20).set_color(GREY_B).next_to(bench.platform, RIGHT, buff=0.2).shift(DOWN * 0.8)
        platform_label.next_to(bench.platform.get_corner(DR), UL, buff=0.12)
        title = Text("seen from above", font_size=24).set_color(GREY_B).to_edge(UP, buff=0.4)
        self.play(FadeOut(VGroup(heading, table_art, top_label, names, skipped)), run_time=0.5)
        self.play(FadeIn(bench.platform), FadeIn(title), run_time=0.6)
        self.until("Two people")
        self.play(FadeIn(bench.lead), FadeIn(bench.assist), run_time=0.6)
        self.until("opposite sides")
        self.play(Indicate(bench.lead, color=LEAD, scale_factor=1.15), Indicate(bench.assist, color=ASSIST, scale_factor=1.15), run_time=0.8)
        self.until("platform")
        self.play(FadeIn(platform_label), ShowPassingFlash(bench.platform.copy().set_fill(opacity=0).set_stroke(WHITE, 4), time_width=0.5), run_time=0.9)
        self.until("The main operator")
        self.play(FadeIn(bench.lead_tag, shift=UP * 0.1), Indicate(bench.lead, color=LEAD, scale_factor=1.1), run_time=0.7)
        self.until("by the tabletop")
        self.play(FadeIn(bench.top), FadeIn(bench.holes), run_time=0.5)
        self.until("far from")
        far = VGroup(
            DashedLine(bench.P((-0.6, -1.4)), bench.P((0.55, 0.4)), dash_length=0.1).set_stroke(GREY_A, 2),
        )
        far_label = Text("far", font_size=22).set_color(GREY_A).next_to(far, RIGHT, buff=0.05).shift(DOWN * 0.3)
        self.play(*[FadeIn(m) for m in bench.leg_mobs], ShowCreation(far), FadeIn(far_label), run_time=0.7)
        self.until("screws them")
        self.play(*[Flash(bench.P(h), color=SCREW, flash_radius=0.25, line_length=0.15) for h in (Bench.HOLE1, Bench.HOLE2)], run_time=0.7)

        ## The assistant hands the legs over, then holds the tabletop steady while the
        ## operator screws.
        self.add(*bench.dynamic)
        self.play(FadeOut(VGroup(far, far_label)), FadeIn(bench.assist_tag), run_time=0.3)
        self.play(bench.run(22), run_time=max(self.time_to("then holds") + 0.1, 1.5))
        self.play(bench.run(44), run_time=max(self.left() - 0.1, 2.0))

        ## Four people took part, and the system recorded eighteen demonstrations, with one
        ## Intel RealSense depth camera.
        bench.freeze()
        scene = VGroup(bench.static, *bench.dynamic, bench.lead_tag, platform_label)
        self.play(FadeOut(title), scene.animate.scale(0.7).move_to([-2.7, -1.0, 0]), run_time=0.8)
        crowd = VGroup(*[person(0.6, GREY_A) for _ in range(4)]).arrange(RIGHT, buff=0.25)
        crowd_label = VGroup(Text("4", font_size=56), Text("people took part", font_size=24).set_color(GREY_A)).arrange(RIGHT, buff=0.25, aligned_edge=DOWN)
        demos = ValueTracker(0)
        demo_number = counter(demos, 56)
        demo_label = Text("demonstrations recorded", font_size=24).set_color(GREY_A)
        tiles = VGroup(*[Rectangle(width=0.34, height=0.24).set_stroke(GREY_A, 1).set_fill(GREY_D, 0.6) for _ in range(18)]).arrange_in_grid(2, 9, buff=0.08)
        right = VGroup(crowd_label, crowd, VGroup(Text("18", font_size=56), demo_label).arrange(RIGHT, buff=0.25, aligned_edge=DOWN), tiles)
        right.arrange(DOWN, buff=0.35, aligned_edge=LEFT).move_to([4.0, 0.2, 0])
        demo_number.add_updater(lambda m: m.move_to(right[2][0], aligned_edge=LEFT))
        cam = depth_camera(1.5).move_to([-2.7, 2.5, 0])
        plat = bench.platform
        cone = VGroup(
            DashedLine(cam.get_bottom(), plat.get_corner(UL), dash_length=0.1),
            DashedLine(cam.get_bottom(), plat.get_corner(UR), dash_length=0.1),
        ).set_stroke(GREY_B, 1.5, opacity=0.7)
        cam_label = VGroup(Text("Intel RealSense D435", font_size=22), Text("depth camera", font_size=20).set_color(GREY_B)).arrange(DOWN, buff=0.08)
        cam_label.next_to(cam, RIGHT, buff=0.3)
        self.play(FadeIn(crowd_label), LaggedStart(*[FadeIn(p, shift=UP * 0.15) for p in crowd], lag_ratio=0.15), run_time=0.9)
        self.until("recorded")
        self.add(demo_number)
        self.play(demos.animate.set_value(18), FadeIn(demo_label), LaggedStart(*[FadeIn(t) for t in tiles], lag_ratio=0.08), run_time=1.4, rate_func=linear)
        self.until("Intel")
        self.play(FadeIn(cam, shift=DOWN * 0.2), ShowCreation(cone), FadeIn(cam_label), run_time=0.8)
        self.play(*[ShowPassingFlash(c.copy().set_stroke(WHITE, 3, opacity=1), time_width=0.5) for c in cone], run_time=max(self.left() - 0.1, 0.6))


# Body keypoints, front view, in the spirit of OpenPose's skeleton: two poses of one person
BODY_EDGES = [("nose", "neck"), ("neck", "rs"), ("neck", "ls"), ("rs", "re"), ("re", "rw"), ("ls", "le"), ("le", "lw"),
              ("neck", "mh"), ("mh", "rh"), ("mh", "lh"), ("rh", "rk"), ("rk", "ra"), ("lh", "lk"), ("lk", "la")]
POSE_A = dict(nose=(0, 1.2), neck=(0, 0.78), rs=(-0.48, 0.72), ls=(0.48, 0.72), re=(-0.72, 0.15), le=(0.82, 0.3),
              rw=(-0.78, -0.38), lw=(1.25, 0.62), mh=(0, -0.32), rh=(-0.27, -0.32), lh=(0.27, -0.32),
              rk=(-0.3, -0.98), lk=(0.3, -0.98), ra=(-0.32, -1.6), la=(0.32, -1.6))
POSE_B = dict(POSE_A, re=(-0.85, 0.3), rw=(-0.62, -0.18), le=(0.9, 0.55), lw=(1.05, 1.08))


def silhouette(kp, center):
    at = lambda k: np.array([*kp[k], 0.0]) + center
    shape = VGroup(Circle(radius=0.27).move_to(at("nose")).set_fill(GREY_D, 1).set_stroke(width=0))
    torso = Polygon(at("rs") + UP * 0.08, at("ls") + UP * 0.08, at("lh") + RIGHT * 0.06, at("rh") + LEFT * 0.06)
    shape.add(torso.set_fill(GREY_D, 1).set_stroke(GREY_D, 14))
    for a, b in (("rs", "re"), ("re", "rw"), ("ls", "le"), ("le", "lw"), ("rh", "rk"), ("rk", "ra"), ("lh", "lk"), ("lk", "la")):
        shape.add(Line(at(a), at(b)).set_stroke(GREY_D, 18))
    return shape


def skeleton(kp, center, color=LEAD):
    at = lambda k: np.array([*kp[k], 0.0]) + center
    bones = VGroup(*[Line(at(a), at(b)).set_stroke(color, 3) for a, b in BODY_EDGES])
    joints = VGroup(*[Dot(at(k), radius=0.065).set_fill(color, 1).set_stroke(BLACK, 1.5) for k in kp])
    group = VGroup(bones, joints)
    group.bones, group.joints = bones, joints
    return group


def hand_points(center, size=1.0, color=LEAD):
    """21 hand keypoints: the wrist, and four along each finger (thumb first)."""
    wrist = np.array(center) + DOWN * 0.9 * size
    chains = [
        [(-0.28, 0.22), (-0.5, 0.42), (-0.66, 0.6), (-0.8, 0.76)],
        [(-0.3, 0.78), (-0.36, 1.05), (-0.4, 1.27), (-0.43, 1.47)],
        [(-0.08, 0.84), (-0.09, 1.14), (-0.1, 1.38), (-0.1, 1.6)],
        [(0.14, 0.8), (0.17, 1.08), (0.19, 1.3), (0.21, 1.49)],
        [(0.34, 0.7), (0.42, 0.92), (0.47, 1.08), (0.52, 1.23)],
    ]
    points = [wrist]
    lines = VGroup()
    for chain in chains:
        previous = wrist
        for x, y in chain:
            q = wrist + size * np.array([x, y, 0])
            points.append(q)
            lines.add(Line(previous, q))
            previous = q
    lines.set_stroke(color, 2.5)
    dots = VGroup(*[Dot(q, radius=0.06).set_fill(color, 1).set_stroke(BLACK, 1.2) for q in points])
    return VGroup(lines, dots)


def april_tag(side=0.5, seed=0):
    rng = np.random.default_rng(seed)
    margin = Square(side_length=side).set_fill(WHITE, 1).set_stroke(width=0)
    border = Square(side_length=side * 0.8).set_fill(BLACK, 1).set_stroke(width=0)
    cell = side * 0.8 / 6
    bits = VGroup()
    for i in range(4):
        for j in range(4):
            if rng.uniform() < 0.5:
                bits.add(Square(side_length=cell).set_fill(WHITE, 1).set_stroke(width=0).move_to(border.get_center() + np.array([(i - 1.5) * cell, (j - 1.5) * cell, 0])))
    return VGroup(margin, border, bits)


def closest_on_segment(p, a, b):
    ab = b - a
    t = np.clip(np.dot(p - a, ab) / np.dot(ab, ab), 0, 1)
    return a + t * ab


class parser(Narrated, InteractiveScene, Scene2D):
    def construct(self):
        ## Step one is turning video into numbers. For the people, a pose tracker called
        ## OpenPose finds the joints of each body in every frame, including the hands, and
        ## the depth camera gives each point a 3D position.
        title = Text("turning video into numbers", font_size=36).to_edge(UP, buff=0.45)
        c = np.array([-3.6, -0.45, 0])
        frame = Rectangle(width=4.4, height=3.9).set_stroke(GREY_B, 2).set_fill("#0E1013", 1).move_to(c)
        behind = VGroup(*[frame.copy().set_stroke(GREY_C, 1.2).set_fill("#0E1013", 1).shift((k + 1) * np.array([0.18, 0.14, 0])) for k in range(2)])
        body = silhouette(POSE_A, c)
        bones = skeleton(POSE_A, c)
        name = Text("OpenPose", font_size=26).set_color(LEAD).next_to(frame, DOWN, buff=0.25)
        every = Text("every frame", font_size=20).set_color(GREY_B).next_to(behind, UP, buff=0.1).align_to(behind, RIGHT)
        self.play(FadeIn(title, shift=DOWN * 0.15), run_time=0.7)
        self.play(FadeIn(frame), FadeIn(body), run_time=0.8)
        self.play(Transform(body, silhouette(POSE_B, c)), rate_func=there_and_back, run_time=max(self.time_to("a pose tracker") - 0.1, 0.8))
        self.until("a pose tracker")
        self.play(body.animate.set_fill(GREY_E).set_stroke(GREY_E), run_time=0.6)
        self.until("finds the joints")
        self.play(LaggedStart(*[GrowFromCenter(j) for j in bones.joints], lag_ratio=0.06), FadeIn(name, shift=UP * 0.1), run_time=0.9)
        self.play(ShowCreation(bones.bones, lag_ratio=0.1), run_time=0.6)
        self.until("in every frame")
        self.add(behind, frame, body, bones)
        self.play(FadeIn(behind, shift=DOWN * 0.1), FadeIn(every), Transform(body, silhouette(POSE_B, c)), Transform(bones, skeleton(POSE_B, c)), run_time=0.8)
        # The hands: a zoomed circle with 21 keypoints
        wrist = np.array([*POSE_B["lw"], 0.0]) + c
        lens = Circle(radius=1.55).set_stroke(GREY_A, 2).set_fill(BLACK, 1).move_to([1.3, -0.2, 0])
        links = VGroup(
            Line(wrist + UP * 0.12, lens.point_at_angle(PI * 0.8)),
            Line(wrist + DOWN * 0.12, lens.point_at_angle(PI * 1.2)),
        ).set_stroke(GREY_A, 1.2, opacity=0.6)
        hand = hand_points(lens.get_center() + DOWN * 0.1 + RIGHT * 0.1, size=1.05)
        hand_label = Text("keypoints on each hand", font_size=20).set_color(LEAD).next_to(lens, DOWN, buff=0.2)
        self.until("including the hands")
        self.play(ShowCreation(links), GrowFromPoint(lens, wrist), run_time=0.6)
        self.play(LaggedStart(*[GrowFromCenter(d) for d in hand[1]], lag_ratio=0.03), ShowCreation(hand[0]), FadeIn(hand_label), run_time=0.8)
        # Depth: every point gets a z
        self.until("the depth camera")
        z_dir = np.array([0.42, 0.3, 0])
        origin = np.array([4.0, -2.4, 0])
        axes = VGroup(
            Arrow(origin, origin + RIGHT * 1.3, buff=0, stroke_width=3),
            Arrow(origin, origin + UP * 1.3, buff=0, stroke_width=3),
            Arrow(origin, origin + z_dir * 2.4, buff=0, stroke_width=3),
        ).set_color(GREY_B)
        axis_names = VGroup(*[Tex(n, font_size=30).set_color(GREY_A) for n in ("x", "y", "z")])
        axis_names[0].next_to(axes[0].get_end(), RIGHT, buff=0.1)
        axis_names[1].next_to(axes[1].get_end(), UP, buff=0.1)
        axis_names[2].next_to(axes[2].get_end(), UR, buff=0.05)
        rng = np.random.default_rng(3)
        depths = dict(zip(POSE_B, rng.uniform(0.15, 0.5, len(POSE_B))))
        popped_kp = {k: tuple(np.array(v) + z_dir[:2] * depths[k]) for k, v in POSE_B.items()}
        ghosts = dim(bones, 0.25)
        popped = skeleton(popped_kp, c)
        stems = VGroup(*[DashedLine(np.array([*POSE_B[k], 0]) + c, np.array([*popped_kp[k], 0]) + c, dash_length=0.04).set_stroke(GREY_A, 1.2) for k in POSE_B])
        xyz = Tex(r"(x, y, z)", font_size=32).set_color(WHITE)
        lw_index = list(POSE_B).index("lw")
        self.add(ghosts, bones)
        self.play(GrowArrow(axes[0]), GrowArrow(axes[1]), GrowArrow(axes[2]), FadeIn(axis_names), run_time=0.6)
        self.play(ShowCreation(stems), Transform(bones, popped), run_time=0.9)
        xyz.next_to(bones.joints[lw_index], UR, buff=0.05)
        self.play(FadeIn(xyz, shift=UP * 0.1), Indicate(bones.joints[lw_index], color=WHITE, scale_factor=1.8), run_time=max(self.left() - 0.1, 0.5))

        ## For the objects, each table leg carries AprilTags, printed markers that a camera
        ## can locate. The leg is then treated as a simple line segment between its two
        ## ends.
        people_stuff = VGroup(frame, behind, body, bones, name, every, lens, links, hand, hand_label, axes, axis_names, ghosts, stems, xyz)
        tilt = 0.22
        length, thick = 5.4, 0.6
        d = np.array([0.22, 0.2, 0])
        front = Rectangle(width=length, height=thick).set_fill(OBJ, 1).set_stroke("#6E5B24", 1.5)
        top = Polygon(front.get_corner(UL), front.get_corner(UR), front.get_corner(UR) + d, front.get_corner(UL) + d).set_fill("#E3C766", 1).set_stroke("#6E5B24", 1.5)
        end_face = Polygon(front.get_corner(UR), front.get_corner(DR), front.get_corner(DR) + d, front.get_corner(UR) + d).set_fill("#9C8235", 1).set_stroke("#6E5B24", 1.5)
        tags = VGroup(april_tag(0.48, 1).move_to(front.get_left() + RIGHT * 0.4), april_tag(0.48, 2).move_to(front.get_right() + LEFT * 0.4))
        leg = VGroup(top, end_face, front, tags).rotate(tilt).move_to([-0.6, -0.5, 0])
        p1 = front.get_left() + (front.get_right() - front.get_left()) * 0.0
        p1, p2 = front.get_left(), front.get_right()
        leg_label = Text("a table leg", font_size=24).set_color(OBJ).next_to(leg, DOWN, buff=0.35)
        tag_label = Text("AprilTags", font_size=24).next_to(tags[1], UP, buff=0.45)
        cam = depth_camera(1.4).move_to([-0.6, 2.6, 0])
        sight = VGroup(*[DashedLine(cam.get_bottom(), t.get_center(), dash_length=0.1, buff=0.3).set_stroke(GREY_B, 1.5) for t in tags])
        boxes = VGroup(*[SurroundingRectangle(t, buff=0.08).set_stroke(ROBOT, 3) for t in tags])
        self.play(FadeOut(people_stuff), title.animate.become(Text("objects: markers, then lines", font_size=36).to_edge(UP, buff=0.45)), run_time=0.6)
        self.until("each table leg")
        self.play(FadeIn(VGroup(top, end_face, front), shift=UP * 0.2), FadeIn(leg_label), run_time=0.7)
        self.until("AprilTags")
        self.play(LaggedStart(*[FadeIn(t, scale=0.6) for t in tags], lag_ratio=0.3), FadeIn(tag_label), run_time=0.8)
        self.until("printed markers")
        self.play(FadeIn(cam, shift=DOWN * 0.2), run_time=0.5)
        self.until("can locate")
        self.play(ShowCreation(sight), ShowCreation(boxes), run_time=0.7)
        segment = Line(p1, p2).set_stroke(OBJ, 8)
        ends = VGroup(Dot(p1, radius=0.09), Dot(p2, radius=0.09)).set_fill(WHITE, 1)
        normal = rotate_vector(normalize(p2 - p1), PI / 2)
        names = VGroup(Tex("p_1", font_size=36).move_to(p1 - normal * 0.4), Tex("p_2", font_size=36).move_to(p2 + normal * 0.4))
        seg_name = Tex(r"l_{p_1 p_2}", font_size=38).set_color(OBJ).move_to(p1 + (p2 - p1) * 0.3 + normal * 0.5)
        self.until("treated as")
        self.play(FadeOut(VGroup(sight, boxes, tag_label)), ReplacementTransform(VGroup(top, end_face, front, tags), segment), run_time=1.0)
        self.until("between its")
        self.play(GrowFromCenter(ends), FadeIn(names), FadeIn(seg_name), run_time=0.6)
        self.play(*[Flash(e.get_center(), color=WHITE, flash_radius=0.25, line_length=0.12) for e in ends], run_time=max(self.left() - 0.1, 0.5))

        ## Two quantities do most of the work. The first is hand speed: how far the wrist
        ## moved between two frames, divided by the time between them.
        seg = VGroup(segment, ends, names, seg_name)
        heads = VGroup(Text("hand speed", font_size=30), Text("hand-to-leg distance", font_size=30))
        heads[0].move_to([-3.6, 2.4, 0])
        heads[1].move_to([3.5, 2.4, 0])
        self.play(FadeOut(VGroup(cam, leg_label)), FadeOut(title), seg.animate.scale(0.72).move_to([3.4, -0.9, 0]), run_time=0.8)
        self.play(FadeIn(heads[0], shift=DOWN * 0.1), FadeIn(dim(heads[1], 0.35), shift=DOWN * 0.1), run_time=0.5)
        faint_head = self.mobjects[-1]
        elbow = np.array([-5.6, -1.4, 0])
        w_j, w_i = np.array([-4.9, 0.1, 0]), np.array([-2.5, 0.75, 0])
        ghost_arm = VGroup(Line(elbow, w_j).set_stroke(LEAD, 10, opacity=0.3), Dot(w_j, radius=0.13).set_fill(LEAD, 0.4))
        live_arm = VGroup(Line(elbow, w_j).set_stroke(LEAD, 10), Dot(w_j, radius=0.13).set_fill(LEAD, 1).set_stroke(BLACK, 2))
        lab_j = Tex(r"w_{t_j}", font_size=36).next_to(w_j, LEFT, buff=0.2)
        lab_i = Tex(r"w_{t_i}", font_size=36).next_to(w_i, UP, buff=0.2)
        stride = DashedLine(w_j, w_i, dash_length=0.1).set_stroke(WHITE, 2)
        stride_label = Tex(r"\mathrm{dis}(w_{t_i}, w_{t_j})", font_size=30).set_color(GREY_A)
        stride_label.move_to((w_j + w_i) / 2 + rotate_vector(normalize(w_i - w_j), PI / 2) * 0.42)
        formula = Tex(r"v_{t_i} \approx \frac{\mathrm{dis}(w_{t_i}, w_{t_j}) \cdot \mathrm{fps}}{t_i - t_j}", font_size=38).move_to([-3.6, -2.0, 0])
        readout = VGroup(Text("for example", font_size=20).set_color(GREY_B), Text("0.2 m/s", font_size=34).set_color(LEAD)).arrange(RIGHT, buff=0.2)
        readout.next_to(formula, DOWN, buff=0.35)
        self.until("hand speed")
        self.play(FadeIn(live_arm), FadeIn(lab_j), run_time=0.5)
        self.until("how far")
        self.add(ghost_arm, live_arm)
        self.play(live_arm[0].animate.put_start_and_end_on(elbow, w_i), live_arm[1].animate.move_to(w_i), run_time=0.8)
        self.play(FadeIn(lab_i), ShowCreation(stride), FadeIn(stride_label), run_time=0.6)
        self.until("divided")
        self.play(FadeIn(formula, shift=UP * 0.15), run_time=0.7)
        denominator = formula[r"t_i - t_j"]
        self.until("the time")
        self.play(Indicate(denominator, color=LEAD, scale_factor=1.2), FadeIn(readout, shift=UP * 0.1), run_time=max(self.left() - 0.1, 0.6))

        ## The second is how close a hand is to a leg: the smallest distance from the
        ## hand's points to the leg's line segment.
        a, b = segment.get_start(), segment.get_end()
        along = normalize(b - a)
        up = rotate_vector(along, PI / 2)
        palm = a + (b - a) * 0.68 + up * 0.95
        offsets = [(-0.35, 0.25), (-0.15, -0.05), (0.1, -0.2), (0.32, -0.1), (0.45, 0.2), (0.0, 0.35), (-0.25, 0.6), (0.25, 0.6)]
        hand_pts = [palm + along * x + up * y for x, y in offsets]
        hand_dots = VGroup(*[Dot(q, radius=0.075).set_fill(LEAD, 1).set_stroke(BLACK, 1.2) for q in hand_pts])
        feet = [closest_on_segment(q, a, b) for q in hand_pts]
        drops = VGroup(*[DashedLine(q, f, dash_length=0.06).set_stroke(GREY_B, 1.5) for q, f in zip(hand_pts, feet)])
        best = int(np.argmin([np.linalg.norm(q - f) for q, f in zip(hand_pts, feet)]))
        h_label = Tex("h_t", font_size=34).set_color(LEAD).next_to(hand_dots, UP, buff=0.15)
        formula2 = Tex(r"d_t = \min\big(\mathrm{dis}(l_{p_1 p_2}, h_t)\big)", font_size=36).move_to([3.4, -2.0, 0])
        readout2 = VGroup(Text("for example", font_size=20).set_color(GREY_B), Text("0.05 m", font_size=34).set_color(ROBOT)).arrange(RIGHT, buff=0.2)
        readout2.next_to(formula2, DOWN, buff=0.35)
        self.play(ReplacementTransform(faint_head, heads[1]), run_time=0.5)
        self.until("how close")
        self.play(LaggedStart(*[GrowFromCenter(d) for d in hand_dots], lag_ratio=0.08), FadeIn(h_label), run_time=0.8)
        self.until("the smallest")
        self.play(ShowCreation(drops, lag_ratio=0.1), run_time=0.8)
        self.play(drops[best].animate.set_stroke(ROBOT, 4), hand_dots[best].animate.set_fill(ROBOT), run_time=0.4)
        self.until("to the leg's")
        self.play(FadeIn(formula2, shift=UP * 0.1), FadeIn(readout2, shift=UP * 0.1), run_time=0.7)
        self.play(Indicate(drops[best], color=ROBOT), run_time=max(self.left() - 0.1, 0.4))


def pill(value, width=1.05, height=0.46, font_size=22):
    """The value of a state variable: true, false, an object's name, or the empty set."""
    if isinstance(value, (bool, np.bool_)):
        value = "true" if value else "false"
    if value == "true":
        color, label = ROBOT, Text("true", font_size=font_size)
    elif value == "false":
        color, label = GREY_C, Text("false", font_size=font_size).set_color(GREY_B)
    elif value == "empty":
        color, label = GREY_C, Tex(r"\emptyset", font_size=font_size + 8).set_color(GREY_A)
    else:
        color, label = OBJ, Text(value, font_size=font_size)
    box = RoundedRectangle(width=width, height=height, corner_radius=height / 2).set_stroke(color, 2).set_fill(color, 0.2)
    return VGroup(box, label.move_to(box))


VAR_NAMES = [r"\mathrm{handmoving}(h)", r"\mathrm{inhand}(h)", r"\mathrm{hand2hand}(h_1, h_2)", r"\mathrm{intouch}(o_1, o_2)"]
RULE_ROWS = [r"\mathrm{handmoving}(h)", r"\mathrm{inhand}(h)", r"\mathrm{hand2hand}(h_1, h_2)", r"\mathrm{intouch}(l, f)", r"\mathrm{intouch}(l, b)"]
# The paper's action classification rules, column by column (rows as in RULE_ROWS)
RULES = {
    "idle": ["-", "empty", "F", "-", "-"],
    "grasp": ["F", "notempty", "F", "T", "-"],
    "move": ["T", "notempty", "F", "F", "F"],
    "handover": ["-", "notempty", "T", "-", "-"],
    "screw": ["-", "notempty", "F", "F", "T"],
    "hold": ["F", "b", "F", "-", "-"],
}


def rule_cell(value):
    if value == "T":
        return Text("T", font_size=28)
    if value == "F":
        return Text("F", font_size=28).set_color(GREY_A)
    if value == "-":
        return Text("–", font_size=28).set_color(GREY_C)
    if value == "empty":
        return Tex(r"\emptyset", font_size=34)
    if value == "notempty":
        return Tex(r"\neg\emptyset", font_size=34)
    return Tex(value, font_size=34)


def pictogram(action):
    """A tiny picture of one action, in its colour."""
    color = ACTION_COLOR[action]
    frame = RoundedRectangle(width=1.25, height=0.92, corner_radius=0.12).set_stroke(color, 1.5).set_fill(color, 0.08)
    ground = Line(LEFT * 0.5, RIGHT * 0.5).set_stroke(GREY_B, 2).move_to(DOWN * 0.3)
    hand = lambda at: Dot(at, radius=0.085).set_fill(color, 1).set_stroke(BLACK, 1.5)
    leg = lambda at, angle=0: Rectangle(width=0.6, height=0.1).set_fill(OBJ, 1).set_stroke(width=0).rotate(angle).move_to(at)
    top = lambda at: Rectangle(width=0.8, height=0.12).set_fill(OBJ, 0.6).set_stroke(OBJ, 1).move_to(at)
    parts = VGroup()
    if action == "idle":
        parts.add(ground, leg([-0.15, -0.25, 0]), hand([0.3, 0.2, 0]))
    elif action == "grasp":
        parts.add(ground, leg([-0.05, -0.25, 0]), hand([-0.05, -0.25, 0]))
    elif action == "move":
        parts.add(ground, leg([0.1, 0.12, 0]), hand([0.1, 0.12, 0]))
        parts.add(*[Line([-0.45, y, 0], [-0.28, y, 0]).set_stroke(GREY_A, 1.5) for y in (0.05, 0.12, 0.19)])
    elif action == "handover":
        parts.add(leg([0, 0.08, 0]), hand([-0.25, 0.08, 0]), hand([0.25, 0.08, 0]))
    elif action == "screw":
        parts.add(top([0, -0.3, 0]), leg([0, -0.0, 0], PI / 2), hand([0, 0.05, 0]))
        arc = Arc(start_angle=-0.4, angle=PI * 0.9, radius=0.2, arc_center=[0, 0.05, 0]).set_stroke(GREY_A, 1.5)
        parts.add(arc)
    elif action == "hold":
        parts.add(ground, top([0, -0.24, 0]), hand([0.15, -0.12, 0]))
    parts.move_to(frame)
    return VGroup(frame, parts)


def lane_trace(spans, x0, unit, height=0.36):
    """A yes/no fact over time: high where true."""
    points = []
    for start, end, value in spans:
        y = height / 2 if value else -height / 2
        points += [[x0 + start * unit, y, 0], [x0 + end * unit, y, 0]]
    return VMobject().set_points_as_corners(points).set_stroke(WHITE, 2.5)


def dial(value_text, name_tex):
    face = Circle(radius=0.55).set_stroke(GREY_A, 2).set_fill(GREY_E, 0.6)
    marks = VGroup(*[Line(0.42 * direction(a), 0.52 * direction(a)).set_stroke(GREY_B, 1.5) for a in np.linspace(-0.25 * PI, 1.25 * PI, 9)])
    pointer = Line(ORIGIN, 0.42 * direction(PI * 0.55)).set_stroke(ROBOT, 4)
    knob = Dot(radius=0.07).set_fill(ROBOT, 1)
    value = Text(value_text, font_size=26).set_color(ROBOT).next_to(face, DOWN, buff=0.18)
    name = Tex(name_tex, font_size=26).set_color(GREY_A).next_to(value, DOWN, buff=0.12)
    group = VGroup(face, marks, pointer, knob, value, name)
    group.pointer, group.face = pointer, face
    return group


class states(Narrated, InteractiveScene, Scene2D):
    def construct(self):
        ## Raw numbers still aren't actions. The paper turns them into a handful of
        ## yes-or-no facts, called state variables, using simple thresholds.
        speed = VGroup(Text("hand speed", font_size=22).set_color(GREY_A), Text("0.2 m/s", font_size=36).set_color(LEAD)).arrange(DOWN, buff=0.12)
        gap = VGroup(Text("hand-to-leg distance", font_size=22).set_color(GREY_A), Text("0.05 m", font_size=36).set_color(ROBOT)).arrange(DOWN, buff=0.12)
        raw = VGroup(speed, gap).arrange(DOWN, buff=0.7).move_to([-4.9, 0.0, 0])
        not_yet = Text("numbers, not actions", font_size=20).set_color(GREY_B).next_to(raw, DOWN, buff=0.45)
        title = Text("state variables", font_size=40).to_edge(UP, buff=0.45)
        rows_y = [1.65, 0.55, -0.55, -1.65]
        names = VGroup(*[Tex(t, font_size=32).move_to([0, y, 0]) for t, y in zip(VAR_NAMES, rows_y)])
        for n in names:
            n.set_x(-1.5, direction=LEFT)
        lights = VGroup(*[pill(v).move_to([3.3, y, 0]) for v, y in zip((False, "empty", False, False), rows_y)])
        limits = VGroup(*[Text(t, font_size=22).set_color(GREY_A).move_to([0, y, 0]) for t, y in zip(("> 0.15 m/s", "< 5 cm", "< 15 cm", "< 3 cm"), rows_y)])
        for m in limits:
            m.set_x(4.2, direction=LEFT)
        brace = Brace(names, LEFT, buff=0.3).set_color(GREY_B)
        feeds = VGroup(*[Arrow(r.get_right(), brace.get_left(), buff=0.2, stroke_width=3).set_color(GREY_B) for r in raw])
        self.play(LaggedStart(*[FadeIn(r, shift=RIGHT * 0.2) for r in raw], lag_ratio=0.3), run_time=0.9)
        self.until("aren't actions")
        self.play(FadeIn(not_yet, shift=UP * 0.1), run_time=0.5)
        self.until("turns them")
        self.play(GrowFromCenter(brace), *[GrowArrow(f) for f in feeds], LaggedStart(*[FadeIn(n, shift=RIGHT * 0.15) for n in names], lag_ratio=0.15), run_time=1.0)
        self.until("yes-or-no")
        self.play(LaggedStart(*[FadeIn(l, scale=0.8) for l in lights], lag_ratio=0.12), run_time=0.6)
        flips = [(0, True), (2, True), (0, False), (3, True), (2, False), (1, "leg1")]
        self.until("called state")
        self.play(FadeIn(title, shift=DOWN * 0.15), run_time=0.5)
        for k, v in flips[:3]:
            self.play(Transform(lights[k], pill(v).move_to(lights[k])), run_time=0.25)
        self.until("using simple")
        self.play(LaggedStart(*[FadeIn(m, shift=LEFT * 0.1) for m in limits], lag_ratio=0.2), run_time=max(self.left() - 0.1, 0.6))

        ## Hand moving: is the hand going faster than fifteen centimetres a second? In hand:
        ## are the fingers wrapped around an object, within five centimetres? That one
        ## names the object.
        table_y = [1.45, 0.35, -0.75, -1.85]
        heads = VGroup(*[Text(t, font_size=20).set_color(GREY_B) for t in ("state variable", "true when", "value", "")])
        heads[0].move_to([-6.3, 2.35, 0], aligned_edge=LEFT)
        heads[1].move_to([-2.5, 2.35, 0], aligned_edge=LEFT)
        heads[2].move_to([2.4, 2.35, 0])
        rule = Line([-6.4, 2.05, 0], [6.6, 2.05, 0]).set_stroke(GREY_D, 1.5)
        rules_text = ["hand speed > 0.15 m/s", "fingers around an object, < 5 cm", "hands < 15 cm apart, one holds an object", "objects < 3 cm apart"]
        rules = VGroup(*[Text(t, font_size=22).set_color(GREY_A).move_to([0, y, 0]) for t, y in zip(rules_text, table_y)])
        for r in rules:
            r.set_x(-2.5, direction=LEFT)
        self.play(
            FadeOut(VGroup(raw, not_yet, brace, feeds, limits)),
            *[n.animate.move_to([0, y, 0]).set_x(-6.3, direction=LEFT) for n, y in zip(names, table_y)],
            *[l.animate.move_to([2.4, y, 0]) for l, y in zip(lights, table_y)],
            run_time=0.8,
        )
        for k, v in enumerate((False, "empty", False, False)):
            lights[k].become(pill(v).move_to([2.4, table_y[k], 0]))
        self.play(FadeIn(heads), ShowCreation(rule), run_time=0.4)
        # Row 1: a hand speeds up past the threshold and the switch flips
        y = table_y[0]
        track = Line([3.5, y, 0], [6.3, y, 0]).set_stroke(GREY_D, 10)
        v = ValueTracker(0.03)
        span = 0.3
        fill = always_redraw(lambda: Line([3.5, y, 0], [3.5 + 2.8 * min(v.get_value(), span) / span, y, 0]).set_stroke(LEAD, 10))
        threshold = VGroup(Line([3.5 + 2.8 * 0.15 / span, y - 0.22, 0], [3.5 + 2.8 * 0.15 / span, y + 0.22, 0]).set_stroke(WHITE, 2),
                           Text("0.15 m/s", font_size=16).set_color(GREY_A).move_to([3.5 + 2.8 * 0.15 / span, y + 0.38, 0]))
        speed_now = always_redraw(lambda: Text(f"{v.get_value():.2f} m/s", font_size=18).set_color(LEAD).move_to([4.9, y - 0.36, 0]))
        switch1 = always_redraw(lambda: pill(v.get_value() > 0.15).move_to([2.4, y, 0]))
        self.until("is the hand")
        self.play(FadeIn(rules[0], shift=RIGHT * 0.1), FadeIn(track), FadeIn(threshold), run_time=0.5)
        self.remove(lights[0])
        self.add(fill, speed_now, switch1)
        self.play(v.animate.set_value(0.26), run_time=max(self.time_to("In hand") - 0.2, 1.5), rate_func=smooth)
        for m in (fill, speed_now, switch1):
            m.clear_updaters()
        lights.submobjects[0] = switch1
        # Row 2: fingers close around a leg, and the value becomes the leg's name
        y = table_y[1]
        stick = Rectangle(width=1.8, height=0.22).set_fill(OBJ, 1).set_stroke(width=0).move_to([4.9, y, 0])
        upper = Arc(start_angle=PI * 0.15, angle=PI * 0.7, radius=0.32).set_stroke(LEAD, 6).move_to([4.9, y + 0.55, 0])
        lower = Arc(start_angle=PI * 1.15, angle=PI * 0.7, radius=0.32).set_stroke(LEAD, 6).move_to([4.9, y - 0.55, 0])
        self.until("are the fingers")
        self.play(FadeIn(rules[1], shift=RIGHT * 0.1), FadeIn(stick), FadeIn(upper), FadeIn(lower), run_time=0.6)
        self.play(upper.animate.move_to([4.9, y + 0.2, 0]), lower.animate.move_to([4.9, y - 0.2, 0]), run_time=max(self.time_to("within five"), 0.8))
        self.play(Transform(lights[1], pill("leg1").move_to([2.4, y, 0])), run_time=0.5)
        grip_note = Text("< 5 cm", font_size=18).set_color(LEAD).next_to(upper, RIGHT, buff=0.15)
        self.play(FadeIn(grip_note, shift=LEFT * 0.1), upper.animate.shift(DOWN * 0.03), lower.animate.shift(UP * 0.03), run_time=max(self.time_to("names the object") - 0.1, 0.5))
        self.until("names the object")
        self.play(Indicate(lights[1], color=OBJ, scale_factor=1.2), run_time=max(self.left() - 0.1, 0.6))

        ## Hand to hand: are two people's hands within fifteen centimetres, with at least
        ## one of them holding something? And in touch: are two objects within three
        ## centimetres of each other, like a leg and the tabletop?
        y = table_y[2]
        piece = Rectangle(width=0.7, height=0.14).set_fill(OBJ, 1).set_stroke(width=0)
        left_hand = Dot([3.7, y, 0], radius=0.13).set_fill(LEAD, 1).set_stroke(BLACK, 1.5)
        right_hand = Dot([6.1, y, 0], radius=0.13).set_fill(ASSIST, 1).set_stroke(BLACK, 1.5)
        piece.next_to(right_hand, LEFT, buff=-0.05)
        self.play(FadeIn(rules[2], shift=RIGHT * 0.1), FadeIn(left_hand), FadeIn(right_hand), FadeIn(piece), run_time=0.6)
        self.until("two people's hands")
        self.play(Indicate(left_hand, color=LEAD, scale_factor=1.5), Indicate(right_hand, color=ASSIST, scale_factor=1.5), run_time=0.7)
        self.until("within fifteen")
        self.play(left_hand.animate.move_to([4.65, y, 0]), right_hand.animate.move_to([5.5, y, 0]), piece.animate.move_to([5.07, y, 0]),
                  run_time=max(self.time_to("holding something") - 0.1, 1.0))
        self.until("holding something")
        self.play(Transform(lights[2], pill(True).move_to([2.4, y, 0])), Indicate(piece, color=OBJ), run_time=0.6)
        y = table_y[3]
        slab = Rectangle(width=1.0, height=0.5).set_fill(OBJ, 0.45).set_stroke(OBJ, 1.5).move_to([6.0, y, 0])
        bar = Rectangle(width=1.3, height=0.18).set_fill(OBJ, 1).set_stroke(width=0).move_to([4.1, y, 0])
        self.until("in touch")
        self.play(FadeIn(rules[3], shift=RIGHT * 0.1), FadeIn(slab), FadeIn(bar), run_time=0.6)
        self.until("within three")
        self.play(bar.animate.next_to(slab, LEFT, buff=0.0), run_time=max(self.time_to("like a leg") - 0.1, 0.8))
        self.play(Transform(lights[3], pill(True).move_to([2.4, y, 0])), Flash(slab.get_left(), color=OBJ, flash_radius=0.25, line_length=0.12), run_time=0.6)
        self.wait(0.2)

        ## Then a table of rules maps each combination of facts to an action. Idle: nothing
        ## in hand. Grasp: holding a leg that still rests on the platform, with the hand
        ## not moving.
        row_y = [0.75, -0.05, -0.85, -1.65, -2.45]
        xs = [-2.0, -0.55, 0.9, 2.35, 3.8, 5.25]
        row_names = VGroup(*[Tex(t, font_size=30).move_to([0, y, 0]) for t, y in zip(RULE_ROWS, row_y)])
        for n in row_names:
            n.set_x(-2.9, direction=RIGHT)
        separators = VGroup(*[Line([-6.5, y - 0.4, 0], [6.0, y - 0.4, 0]).set_stroke(GREY_D, 1) for y in row_y[:-1]])
        separators.add(Line([-6.5, 1.2, 0], [6.0, 1.2, 0]).set_stroke(GREY_C, 1.5))
        heading = VGroup(Text("action", font_size=30), Text("classification rules", font_size=30)).arrange(DOWN, buff=0.1, aligned_edge=LEFT)
        heading.move_to([-6.4, 2.35, 0], aligned_edge=LEFT)
        columns = {}
        for name, x in zip(ACTIONS, xs):
            head = chip(name, font_size=20, width=1.32, height=0.5).move_to([x, 1.6, 0])
            icon = pictogram(name).move_to([x, 2.65, 0])
            cells = VGroup(*[rule_cell(v).move_to([x, y, 0]) for v, y in zip(RULES[name], row_y)])
            columns[name] = VGroup(icon, head, cells)
        demos = VGroup(track, threshold, fill, speed_now, stick, upper, lower, grip_note, left_hand, right_hand, piece, slab, bar)
        last = names[3]
        self.play(FadeOut(VGroup(demos, rules, heads, rule, lights)), FadeOut(title), run_time=0.6)
        self.play(
            *[ReplacementTransform(names[k], row_names[k]) for k in range(3)],
            ReplacementTransform(last, row_names[3]), TransformFromCopy(last, row_names[4]),
            FadeIn(heading, shift=DOWN * 0.1), FadeIn(separators), run_time=1.0,
        )
        focus = SurroundingRectangle(columns["idle"], buff=0.1).set_stroke(IDLE, 2).round_corners(0.12)

        def reveal(name):
            icon, head, cells = columns[name]
            return [FadeIn(icon, shift=DOWN * 0.1), FadeIn(head), FadeOut(faint_heads[ACTIONS.index(name)]),
                    LaggedStart(*[FadeIn(c, shift=DOWN * 0.08) for c in cells], lag_ratio=0.1)]

        def stress(name, row):
            cell = columns[name][2][row]
            return Indicate(cell, color=ACTION_COLOR[name], scale_factor=1.5)

        faint_heads = VGroup(*[dim(columns[n][1], 0.3) for n in ACTIONS])
        self.until("to an action")
        self.play(LaggedStart(*[FadeIn(h, shift=DOWN * 0.1) for h in faint_heads], lag_ratio=0.12), run_time=max(self.time_to("Idle") - 0.1, 0.8))
        self.until("Idle")
        self.play(*reveal("idle"), ShowCreation(focus), run_time=0.8)
        self.until("nothing in hand")
        self.play(stress("idle", 1), run_time=0.7)
        self.until("Grasp")
        self.play(*reveal("grasp"), focus.animate.become(SurroundingRectangle(columns["grasp"], buff=0.1).set_stroke(GRASP, 2).round_corners(0.12)), run_time=0.8)
        for cue, row in (("holding a leg", 1), ("rests on", 3), ("not moving", 0)):
            self.until(cue)
            self.play(stress("grasp", row), run_time=0.6)

        ## Move: the hand is moving, and the leg touches neither the platform nor the
        ## tabletop. Hand over: two people's hands are close together, with an object
        ## between them.
        self.play(*reveal("move"), focus.animate.become(SurroundingRectangle(columns["move"], buff=0.1).set_stroke(MOVE, 2).round_corners(0.12)), run_time=0.8)
        for cue, row in (("is moving", 0), ("neither the platform", 3), ("nor the tabletop", 4)):
            self.until(cue)
            self.play(stress("move", row), run_time=0.5)
        self.until("Hand over")
        self.play(*reveal("handover"), focus.animate.become(SurroundingRectangle(columns["handover"], buff=0.1).set_stroke(HANDOVER, 2).round_corners(0.12)), run_time=0.8)
        for cue, row in (("close together", 2), ("an object between", 1)):
            self.until(cue)
            self.play(stress("handover", row), run_time=0.5)
        self.wait(0.2)

        ## Screw: holding a leg that touches the tabletop. Hold: the hand is still, holding
        ## the tabletop.
        note = Text("l: leg   f: platform   b: tabletop   T: true   F: false   –: doesn't matter", font_size=20).set_color(GREY_B)
        note.to_edge(DOWN, buff=0.3)
        self.play(*reveal("screw"), focus.animate.become(SurroundingRectangle(columns["screw"], buff=0.1).set_stroke(SCREW, 2).round_corners(0.12)), run_time=0.8)
        for cue, row in (("holding a leg", 1), ("touches the tabletop", 4)):
            self.until(cue)
            self.play(stress("screw", row), run_time=0.5)
        self.until("Hold")
        self.play(*reveal("hold"), focus.animate.become(SurroundingRectangle(columns["hold"], buff=0.1).set_stroke(HOLD, 2).round_corners(0.12)), run_time=0.8)
        self.until("is still")
        self.play(stress("hold", 0), run_time=0.5)
        self.until("holding the tabletop")
        self.play(stress("hold", 1), FadeIn(note, shift=UP * 0.1), run_time=max(self.left() - 0.1, 0.6))

        ## Each time the facts change, the action changes, and that's where the video gets
        ## cut. So the recording becomes a sequence of labelled pieces, for each person.
        table = VGroup(row_names, separators, heading, *columns.values(), focus, note)
        x0, x1 = -3.0, 6.4
        unit = (x1 - x0) / 50
        lane_y = [2.45, 1.8, 1.15, 0.5, -0.15]
        lane_names = VGroup(*[Tex(t, font_size=26).move_to([0, y, 0]) for t, y in zip(RULE_ROWS, lane_y)])
        for n in lane_names:
            n.set_x(-3.3, direction=RIGHT)
        bases = VGroup(*[Line([x0, y, 0], [x1, y, 0]).set_stroke(GREY_D, 1) for y in lane_y])
        facts = {
            0: [(0, 9, False), (9, 17, True), (17, 50, False)],
            2: [(0, 17, False), (17, 22, True), (22, 50, False)],
            3: [(0, 9, True), (9, 50, False)],
            4: [(0, 50, False)],
        }
        traces = VGroup()
        for k, spans in facts.items():
            traces.add(lane_trace(spans, x0, unit).shift(UP * lane_y[k]))
        held = VGroup()
        for start, end, obj in ((4, 22, "leg1"), (25, 44, "tabletop")):
            block = Rectangle(width=(end - start) * unit, height=0.42).set_fill(OBJ, 0.35).set_stroke(OBJ, 1.5)
            block.move_to([x0 + (start + end) / 2 * unit, lane_y[1], 0])
            held.add(VGroup(block, Text(obj, font_size=18).move_to(block)))
        for start, end in ((0, 4), (22, 25), (44, 50)):
            held.add(Tex(r"\emptyset", font_size=26).set_color(GREY_B).move_to([x0 + (start + end) / 2 * unit, lane_y[1], 0]))
        first_half = [seg for seg in ASSIST_SEGMENTS if seg[1] <= 50]
        lead_half = [(a, min(b, 50), m, o) for a, b, m, o in LEAD_SEGMENTS if a < 50]
        bar_a = action_bar(first_half, width=x1 - x0, height=0.5, total=50, font_size=16).move_to([(x0 + x1) / 2, -1.15, 0])
        bar_l = action_bar(lead_half, width=x1 - x0, height=0.5, total=50, font_size=16).move_to([(x0 + x1) / 2, -1.95, 0])
        who = VGroup(Text("assistant", font_size=22).set_color(ASSIST), Text("main operator", font_size=22).set_color(LEAD))
        who[0].next_to(bar_a, LEFT, buff=0.3)
        who[1].next_to(bar_l, LEFT, buff=0.3)
        clock = ValueTracker(0)
        cuts = VGroup()
        for t in (4, 9, 17, 22, 25, 44):
            line = DashedLine([x0 + t * unit, lane_y[0] + 0.3, 0], [x0 + t * unit, -1.45, 0], dash_length=0.08).set_stroke(WHITE, 1.5)
            line.when = t
            line.add_updater(lambda m: m.set_stroke(opacity=1.0 if clock.get_value() >= m.when else 0.0))
            cuts.add(line)
        cover = always_redraw(lambda: Rectangle(width=max(x1 - (x0 + clock.get_value() * unit), 0.001) + 0.1, height=4.4).set_fill(BLACK, 1).set_stroke(width=0)
                              .move_to([x1 + 0.05, 0.6, 0], aligned_edge=RIGHT))
        head = always_redraw(lambda: Line([x0 + clock.get_value() * unit, 2.8, 0], [x0 + clock.get_value() * unit, -1.5, 0]).set_stroke(ROBOT, 3))
        self.play(FadeOut(table), run_time=0.5)
        self.play(FadeIn(lane_names), FadeIn(bases), FadeIn(who[0]), run_time=0.5)
        self.add(traces, held, bar_a, cuts, cover, head)
        self.play(clock.animate.set_value(50), rate_func=linear, run_time=max(self.time_to("for each person"), 3.0))
        for m in (*cuts, cover, head):
            m.clear_updaters()
        self.play(FadeOut(head), FadeIn(who[1]), FadeIn(bar_l, shift=UP * 0.1), run_time=max(self.left() - 0.1, 0.6))
        self.remove(cover)

        ## Here's one demonstration. One person grasps a leg, moves it, and hands it over,
        ## then holds the tabletop. The other receives the leg, moves it into place, and
        ## screws it in. Then the same again for the second leg.
        timeline = VGroup(lane_names, bases, traces, held, cuts, bar_a, bar_l, who)
        bench = Bench(center=[0.9, 1.85], scale=0.74, tags=False)
        bx0, bx1 = -4.6, 6.4
        full_a = action_bar(ASSIST_SEGMENTS, width=bx1 - bx0, height=0.5, font_size=15).move_to([(bx0 + bx1) / 2, -0.85, 0])
        full_l = action_bar(LEAD_SEGMENTS, width=bx1 - bx0, height=0.5, font_size=15).move_to([(bx0 + bx1) / 2, -1.65, 0])
        rows = VGroup(Text("assistant", font_size=22).set_color(ASSIST), Text("main operator", font_size=22).set_color(LEAD))
        rows[0].next_to(full_a, LEFT, buff=0.25)
        rows[1].next_to(full_l, LEFT, buff=0.25)
        key = legend().move_to([0.9, -2.6, 0])
        source = Text("schematic of the paper's Figure 4, example 1", font_size=18).set_color(GREY_C).to_edge(DOWN, buff=0.3)
        u = (bx1 - bx0) / 100
        clock = bench.clock
        cover = always_redraw(lambda: Rectangle(width=max(bx1 - (bx0 + clock.get_value() * u), 0.001) + 0.1, height=1.4).set_fill(BLACK, 1).set_stroke(width=0)
                              .move_to([bx1 + 0.05, -1.25, 0], aligned_edge=RIGHT))
        head = always_redraw(lambda: Line([bx0 + clock.get_value() * u, -0.45, 0], [bx0 + clock.get_value() * u, -2.05, 0]).set_stroke(WHITE, 3))
        self.play(FadeOut(timeline), run_time=0.5)
        self.play(FadeIn(bench.static), *[FadeIn(m) for m in bench.dynamic], FadeIn(rows), FadeIn(key), FadeIn(source), run_time=0.6)
        self.add(full_a, full_l, cover, head)
        marks = VGroup()

        def mark(bar, index, color):
            box = SurroundingRectangle(bar[index], buff=0.04).set_stroke(color, 3)
            marks.add(box)
            return ShowCreation(box)

        self.play(bench.run(4), run_time=max(self.time_to("grasps"), 0.6))
        self.play(bench.run(9), mark(full_a, 1, WHITE), run_time=max(self.time_to("moves it"), 0.5))
        self.play(bench.run(17), mark(full_a, 2, WHITE), run_time=max(self.time_to("hands it over"), 0.5))
        self.play(bench.run(25), mark(full_a, 3, WHITE), run_time=max(self.time_to("then holds"), 0.5))
        self.play(bench.run(27), mark(full_a, 5, WHITE), run_time=max(self.time_to("The other"), 0.5))
        self.play(bench.run(28), FadeOut(marks), mark(full_l, 1, WHITE), run_time=max(self.time_to("moves it into"), 0.5))
        self.play(bench.run(31), mark(full_l, 2, WHITE), run_time=max(self.time_to("screws it in"), 0.5))
        self.play(bench.run(44), mark(full_l, 3, WHITE), run_time=max(self.time_to("Then the same"), 0.6))
        self.play(bench.run(100), FadeOut(marks), run_time=max(self.left() + 0.2, 1.5))
        bench.freeze()
        for m in (cover, head):
            m.clear_updaters()
        self.remove(cover, head)

        ## To check the parser, the authors labelled every frame of all eighteen recordings
        ## by hand. The rules matched the hand labels ninety-one percent of the time.
        rules_segments = [
            (0, 5, "idle", ""), (5, 11, "grasp", ""), (11, 16, "move", ""), (16, 22, "handover", ""), (22, 27, "idle", ""),
            (27, 44, "hold", ""), (44, 51, "idle", ""), (51, 55, "grasp", ""), (55, 63, "move", ""), (63, 68, "handover", ""),
            (68, 71, "idle", ""), (71, 80, "hold", ""), (80, 82, "idle", ""), (82, 92, "hold", ""), (92, 100, "idle", ""),
        ]
        cx0, cx1 = -4.4, 6.2
        truth = action_bar([(a, b, m, "") for a, b, m, _ in ASSIST_SEGMENTS], width=cx1 - cx0, height=0.5).move_to([(cx0 + cx1) / 2, 1.6, 0])
        guess = action_bar(rules_segments, width=cx1 - cx0, height=0.5).move_to([(cx0 + cx1) / 2, 0.8, 0])
        labels = VGroup(Text("hand labels", font_size=22), Text("rules", font_size=22))
        labels[0].next_to(truth, LEFT, buff=0.25)
        labels[1].next_to(guess, LEFT, buff=0.25)

        def label_at(segments, k):
            return next(m for a, b, m, _ in segments if a <= k < b)

        cu = (cx1 - cx0) / 100
        ticks_row = VGroup(*[Rectangle(width=cu * 0.8, height=0.32).set_stroke(width=0).set_fill(GREY_D, 1).move_to([cx0 + (k + 0.5) * cu, 0.05, 0]) for k in range(100)])
        same = [label_at(ASSIST_SEGMENTS, k) == label_at(rules_segments, k) for k in range(100)]
        frames_label = Text("each frame", font_size=20).set_color(GREY_B).next_to(ticks_row, LEFT, buff=0.25)
        how = Text("every frame of all 18 recordings, labelled by hand", font_size=22).set_color(GREY_A).next_to(truth, UP, buff=0.35)
        big = Text("91%", font_size=72).set_color(ROBOT).move_to([0.9, -1.55, 0])
        big_label = Text("of frames matched", font_size=24).set_color(GREY_A).next_to(big, DOWN, buff=0.15)
        self.play(FadeOut(VGroup(bench.group(), full_a, full_l, rows, key, source)), run_time=0.5)
        self.until("labelled every")
        self.play(GrowFromEdge(truth, LEFT), FadeIn(labels[0]), FadeIn(how, shift=DOWN * 0.1), run_time=1.0)
        pen = Line(truth.get_corner(UL) + UP * 0.12, truth.get_corner(DL) + DOWN * 0.12).set_stroke(WHITE, 3)
        self.play(FadeIn(pen, run_time=0.2))
        self.play(pen.animate.move_to(truth.get_right()), rate_func=linear, run_time=max(self.time_to("The rules") - 0.5, 0.8))
        self.play(FadeOut(pen), run_time=0.3)
        self.until("The rules")
        self.play(GrowFromEdge(guess, LEFT), FadeIn(labels[1]), FadeIn(ticks_row), FadeIn(frames_label), run_time=0.6)
        self.play(LaggedStart(*[t.animate.set_fill(ROBOT if ok else FAIL, 1) for t, ok in zip(ticks_row, same)], lag_ratio=0.02),
                  run_time=max(self.time_to("ninety-one") + 0.2, 0.8))
        self.play(FadeIn(big, scale=0.8), FadeIn(big_label), run_time=max(self.left() - 0.1, 0.6))

        ## Most errors came from tracking. A leg would block the camera's view of a hand,
        ## and the hand's position came out wrong.
        cam = depth_camera(1.3).rotate(-PI / 2).move_to([-5.6, 0.6, 0])
        hand_at = np.array([2.2, 0.1, 0])
        hand = hand_points(hand_at, size=0.75, color=ASSIST)
        view = DashedLine(cam.get_right(), hand_at, dash_length=0.12).set_stroke(GREY_B, 2)
        blocker = Rectangle(width=0.4, height=3.0).set_fill(OBJ, 1).set_stroke("#6E5B24", 1.5).move_to([-1.4, -3.6, 0])
        wrong = hand.copy().set_color(FAIL).shift(np.array([1.6, 1.1, 0]))
        jump = Arrow(hand_at + UP * 0.2, hand_at + np.array([1.5, 1.0, 0]), buff=0.3, stroke_width=3).set_color(FAIL)
        wrong_label = Text("where the tracker put it", font_size=20).set_color(FAIL).next_to(wrong, UP, buff=0.15)
        mini = action_bar([(0, 40, "grasp", ""), (40, 100, "move", "")], width=4.0, height=0.4).move_to([2.5, -2.6, 0])
        mini_label = Text("label", font_size=20).set_color(GREY_B).next_to(mini, LEFT, buff=0.2)
        tracking = Text("tracking", font_size=30).to_edge(UP, buff=0.45)
        self.play(FadeOut(VGroup(truth, guess, labels, ticks_row, frames_label, how, big, big_label)), run_time=0.5)
        self.play(FadeIn(tracking, shift=DOWN * 0.1), FadeIn(cam), FadeIn(hand), ShowCreation(view), FadeIn(mini), FadeIn(mini_label), run_time=0.8)
        self.until("A leg would")
        self.play(blocker.animate.move_to([-1.4, 0.3, 0]), run_time=1.0)
        self.play(view.animate.set_stroke(FAIL, 2), run_time=0.4)
        wobble = max(self.time_to("came out wrong") - 0.1, 0.4)
        self.play(hand.animate.shift(RIGHT * 0.12 + UP * 0.08), rate_func=wiggle, run_time=wobble)
        self.until("came out wrong")
        self.play(TransformFromCopy(hand, wrong), GrowArrow(jump), FadeIn(wrong_label), run_time=0.7)
        self.play(mini[0][0].animate.set_fill(MOVE), Flash(mini[0].get_center(), color=FAIL, flash_radius=0.35), run_time=max(self.left() - 0.1, 0.5))

        ## Notice what this step doesn't need: training data. The rules come from common
        ## sense about what grasping or handing over looks like. The price is that someone
        ## has to pick the thresholds.
        data = card("training data", GREY_B, 28, width=4.0, height=0.9).move_to([-4.0, 1.7, 0])
        cross = VGroup(Line(data.get_corner(UL), data.get_corner(DR)), Line(data.get_corner(DL), data.get_corner(UR))).set_stroke(FAIL, 5)
        common = card("rules from common sense", WHITE, 26, width=4.6, height=0.9).move_to([-4.0, -0.1, 0])
        icons = VGroup(pictogram("grasp"), pictogram("handover")).arrange(RIGHT, buff=0.4).next_to(common, DOWN, buff=0.35)
        dials = VGroup(*[dial(v, n) for v, n in zip(("0.15 m/s", "5 cm", "15 cm", "3 cm"), (r"\mathrm{handmoving}", r"\mathrm{inhand}", r"\mathrm{hand2hand}", r"\mathrm{intouch}"))])
        dials.arrange_in_grid(2, 2, h_buff=1.2, v_buff=0.6).move_to([3.3, -0.3, 0])
        dial_title = Text("set by hand", font_size=28).next_to(dials, UP, buff=0.4)
        self.play(FadeOut(VGroup(cam, hand, view, blocker, wrong, jump, wrong_label, mini, mini_label, tracking)), run_time=0.5)
        self.until("training data")
        self.play(FadeIn(data), run_time=0.4)
        self.play(ShowCreation(cross), run_time=0.5)
        self.until("The rules come")
        self.play(FadeIn(common, shift=UP * 0.1), run_time=0.6)
        self.until("grasping")
        self.play(FadeIn(icons[0], shift=UP * 0.1), run_time=0.5)
        self.until("handing over")
        self.play(FadeIn(icons[1], shift=UP * 0.1), run_time=0.5)
        self.until("The price")
        self.play(LaggedStart(*[FadeIn(d, shift=UP * 0.1) for d in dials], lag_ratio=0.15), FadeIn(dial_title), run_time=1.0)
        self.until("pick the")
        turns = [0.7, -0.5, 0.9, -0.8]
        self.play(*[Rotate(d.pointer, a, about_point=d.face.get_center()) for d, a in zip(dials, turns)], run_time=0.8)
        self.play(*[Rotate(d.pointer, -a * 0.6, about_point=d.face.get_center()) for d, a in zip(dials, turns)], run_time=max(self.left() - 0.1, 0.6))


TASK = [("handover", "leg1"), ("move", "leg1"), ("screw", "leg1"), ("handover", "leg2"), ("move", "leg2"), ("screw", "leg2")]
DEMO_A = [0, 1, 2, 3, 4, 5]  # leg 1 first
DEMO_B = [3, 4, 5, 0, 1, 2]  # leg 2 first
M_PLUS = ROBOT
M_MINUS = ASSIST


def relation(i, j):
    """The primitive relationship matrix entry for row a_i and column a_j: 1 if a_j came
    before a_i in both demonstrations, -1 for the reverse, 0 if the order varied."""
    if i == j:
        return None
    a = DEMO_A.index(j) < DEMO_A.index(i)
    b = DEMO_B.index(j) < DEMO_B.index(i)
    return 1 if a and b else (-1 if not a and not b else 0)


def demo_row(order, label, width=1.7, font_size=18, buff=0.14):
    chips = VGroup(*[chip(*TASK[k], font_size=font_size, width=width) for k in order]).arrange(RIGHT, buff=buff)
    name = Text(label, font_size=font_size + 2).set_color(GREY_A).next_to(chips, LEFT, buff=0.3)
    row = VGroup(name, chips)
    row.chips, row.name, row.order = chips, name, order
    return row


def node_chip(text, color=GREY_B, font_size=20, width=None, height=0.5):
    label = Text(text, font_size=font_size)
    box = RoundedRectangle(width=width or label.get_width() + 0.4, height=height, corner_radius=0.12)
    box.set_stroke(color, 2).set_fill(color, 0.15)
    return VGroup(box, label.move_to(box))


def faded(c, k):
    """A chip with its outline, fill and words at `k` of their usual strength."""
    t = c.copy()
    t[0].set_stroke(opacity=k).set_fill(opacity=0.22 * k)
    t[1].set_opacity(k)
    return t


def edge(a, b, color=GREY_B, buff=0.08):
    return Arrow(a.get_right() if b.get_x() > a.get_x() + 0.5 else a.get_bottom(), b.get_left() if b.get_x() > a.get_x() + 0.5 else b.get_top(),
                 buff=buff, stroke_width=3).set_color(color)


def mini_matrix(cell=0.16):
    grid = VGroup()
    for i in range(6):
        for j in range(6):
            r = relation(i, j)
            color = {1: M_PLUS, -1: M_MINUS, 0: GREY_C, None: BLACK}[r]
            grid.add(Square(side_length=cell).set_fill(color, 0.9 if r is not None else 0).set_stroke(GREY_D, 1).move_to([j * cell, -i * cell, 0]))
    return grid


class graph(Narrated, InteractiveScene, Scene2D):
    def construct(self):
        ## Step two finds the structure of the task. Across demonstrations, people do the
        ## same actions, but not always in the same order. One pair does the first leg
        ## first; another starts with the second.
        title = Text("finding the task's structure", font_size=36).to_edge(UP, buff=0.45)
        row_a = demo_row(DEMO_A, "demo A").move_to([0, 1.0, 0])
        row_b = demo_row(DEMO_B, "demo B").move_to([0, -0.6, 0])
        row_b.align_to(row_a, LEFT)
        links = VGroup()
        for pos_a, k in enumerate(DEMO_A):
            pos_b = DEMO_B.index(k)
            links.add(Line(row_a.chips[pos_a].get_bottom(), row_b.chips[pos_b].get_top(), buff=0.05).set_stroke(GREY_C, 1.5))
        self.play(Write(title), run_time=max(self.time_to("Across") - 0.1, 0.8))
        self.until("Across")
        self.play(FadeIn(row_a.name), FadeIn(row_b.name), run_time=0.5)
        self.until("people do")
        self.play(LaggedStart(*[FadeIn(c, shift=RIGHT * 0.1) for c in row_a.chips], lag_ratio=0.12), run_time=0.8)
        self.play(LaggedStart(*[FadeIn(c, shift=RIGHT * 0.1) for c in row_b.chips], lag_ratio=0.12), run_time=0.8)
        self.until("not always")
        self.play(ShowCreation(links, lag_ratio=0.1), run_time=1.0)
        self.until("One pair")
        self.play(LaggedStart(*[Indicate(c, color=WHITE, scale_factor=1.1) for c in row_a.chips[:3]], lag_ratio=0.2), run_time=1.0)
        self.until("another starts")
        self.play(LaggedStart(*[Indicate(c, color=WHITE, scale_factor=1.1) for c in row_b.chips[:3]], lag_ratio=0.2), run_time=max(self.left() - 0.1, 0.8))

        ## The order itself carries information. If one action came before another in every
        ## demonstration, it probably has to. If the order varied, the two are probably
        ## independent.
        def arc(row, i, j, color, above=True):
            a, b = row.chips[i], row.chips[j]
            if above:
                return CurvedArrow(a.get_top() + UP * 0.05, b.get_top() + UP * 0.05, angle=-PI / 2.6).set_color(color).set_stroke(width=3)
            return CurvedArrow(a.get_bottom() + DOWN * 0.05, b.get_bottom() + DOWN * 0.05, angle=PI / 2.6).set_color(color).set_stroke(width=3)

        sure = VGroup(arc(row_a, 0, 1, ROBOT), arc(row_b, 3, 4, ROBOT, above=False))
        loose = VGroup(arc(row_a, 1, 3, GREY_A), arc(row_b, 0, 4, GREY_A, above=False))
        sure_label = Text("same order in every demonstration: probably required", font_size=22).set_color(ROBOT).move_to([0, 2.45, 0])
        loose_label = Text("order varied: probably independent", font_size=22).set_color(GREY_A).move_to([0, -2.3, 0])
        self.play(FadeOut(links), run_time=0.5)
        self.play(LaggedStart(*[Indicate(c, color=WHITE, scale_factor=1.08) for c in (*row_a.chips, *row_b.chips)], lag_ratio=0.08),
                  run_time=max(self.time_to("If one action") - 0.1, 0.8))
        self.until("If one action")
        self.play(*[Transform(c, faded(c, 0.35)) for k, c in enumerate(row_a.chips) if k not in (0, 1)],
                  *[Transform(c, faded(c, 0.35)) for k, c in enumerate(row_b.chips) if k not in (3, 4)], run_time=0.5)
        self.until("came before")
        self.play(ShowCreation(sure[0]), run_time=0.6)
        self.until("every demonstration")
        self.play(ShowCreation(sure[1]), run_time=0.6)
        self.play(*[ShowPassingFlash(a.copy().set_stroke(WHITE, 5), time_width=0.6) for a in sure], run_time=max(self.time_to("it probably has") - 0.1, 0.5))
        self.until("it probably has")
        self.play(FadeIn(sure_label, shift=DOWN * 0.1), run_time=0.6)
        self.until("If the order varied")
        self.play(*[Transform(c, faded(c, 1)) for c in (*row_a.chips, *row_b.chips)], FadeOut(sure), sure_label.animate.set_opacity(0.4), run_time=0.4)
        self.play(*[Transform(c, faded(c, 0.35)) for k, c in enumerate(row_a.chips) if k not in (1, 3)],
                  *[Transform(c, faded(c, 0.35)) for k, c in enumerate(row_b.chips) if k not in (0, 4)], ShowCreation(loose[0]), ShowCreation(loose[1]), run_time=0.8)
        self.until("probably independent")
        self.play(FadeIn(loose_label, shift=UP * 0.1), run_time=max(self.left() - 0.1, 0.6))

        ## First, idle segments are dropped. Then each action is written as a motion and an
        ## object, like hand over, leg one.
        rows = VGroup(row_a, row_b)
        tidy = rows.copy()
        for c in (*tidy[0][1], *tidy[1][1]):
            c.become(faded(c, 1))
        tidy.scale(0.6).to_corner(UL, buff=0.4)
        bar = action_bar(LEAD_SEGMENTS, width=11.0, height=0.5, font_size=16).move_to([0.4, 0.5, 0])
        bar_name = Text("main operator, one demonstration", font_size=20).set_color(LEAD).next_to(bar, UP, buff=0.2).align_to(bar, LEFT)
        idles = VGroup(*[seg for seg in bar if seg.motion == "idle"])
        kept = [seg for seg in bar if seg.motion != "idle"]
        squeezed = VGroup(*[chip(*TASK[k], font_size=18, width=1.7) for k in DEMO_A]).arrange(RIGHT, buff=0.14).move_to([0.4, 0.5, 0])
        self.play(FadeOut(VGroup(title, sure_label, loose_label, loose)), Transform(rows, tidy), run_time=0.7)
        self.play(FadeIn(bar), FadeIn(bar_name), run_time=0.5)
        self.until("idle segments")
        self.play(LaggedStart(*[seg.animate.shift(DOWN * 0.8).set_opacity(0) for seg in idles], lag_ratio=0.1), run_time=0.8)
        self.play(*[ReplacementTransform(seg, ch) for seg, ch in zip(kept, squeezed)], run_time=0.8)
        self.remove(idles)
        example = squeezed[0].copy()
        pair = VGroup(node_chip("handover", HANDOVER, 24), node_chip("leg1", OBJ, 24)).arrange(RIGHT, buff=0.5)
        brackets = VGroup(Tex("[", font_size=60), Tex(",", font_size=60), Tex("]", font_size=60))
        brackets[0].next_to(pair[0], LEFT, buff=0.15)
        brackets[1].move_to((pair[0].get_right() + pair[1].get_left()) / 2 + DOWN * 0.15)
        brackets[2].next_to(pair[1], RIGHT, buff=0.15)
        split = VGroup(pair, brackets).move_to([0.4, -1.4, 0])
        words = VGroup(Text("motion", font_size=20).set_color(GREY_A).next_to(pair[0], DOWN, buff=0.2),
                       Text("object", font_size=20).set_color(GREY_A).next_to(pair[1], DOWN, buff=0.2))
        notation = Tex(r"a = [\,\text{motion},\ \text{objects}\,]", font_size=36).move_to([0.4, -3.0, 0])
        self.until("Then each")
        self.play(FadeOut(bar_name), Indicate(squeezed[0], color=WHITE, scale_factor=1.1), run_time=0.6)
        self.until("a motion")
        self.play(TransformFromCopy(example, pair), FadeIn(brackets), run_time=0.8)
        self.play(FadeIn(words, shift=UP * 0.1), FadeIn(notation, shift=UP * 0.1), run_time=0.6)
        self.until("like hand over")
        self.play(Indicate(pair[0], color=HANDOVER, scale_factor=1.15), run_time=0.6)
        self.play(Indicate(pair[1], color=OBJ, scale_factor=1.15), run_time=max(self.left() - 0.1, 0.4))

        ## The paper fills in a table comparing every pair of actions, called the primitive
        ## relationship matrix. For actions A and B, the entry is one if B came before A in
        ## every demonstration. B is then a pre-order action of A.
        cs = 0.78
        mx0, my0 = 1.65, 1.25
        at = lambda i, j: np.array([mx0 + j * cs, my0 - i * cs, 0])
        cells = VGroup(*[Square(side_length=cs).set_stroke(GREY_D, 1.2).move_to(at(i, j)) for i in range(6) for j in range(6)])
        for i in range(6):
            cells[i * 7].set_fill(GREY_E, 1)
        values = {}
        for i in range(6):
            for j in range(6):
                r = relation(i, j)
                if r is None:
                    continue
                color = {1: M_PLUS, -1: M_MINUS, 0: GREY_B}[r]
                values[i, j] = Tex(str(r), font_size=32).set_color(color).move_to(at(i, j))
        row_labels = VGroup(*[chip(*TASK[i], font_size=16, width=1.75, height=0.42).move_to(at(i, 0)).set_x(mx0 - cs / 2 - 0.12, direction=RIGHT) for i in range(6)])
        col_labels = VGroup()
        for j, (motion, obj) in enumerate(TASK):
            words_ = VGroup(Text(motion, font_size=14), Text(obj, font_size=14)).arrange(DOWN, buff=0.04).set_color(ACTION_COLOR[motion])
            col_labels.add(words_.move_to(at(0, j) + UP * (cs / 2 + 0.3)))
        mat_title = Text("primitive relationship matrix", font_size=28).move_to([-3.7, 1.95, 0])
        axes_note = VGroup(Text("row: action A", font_size=20), Text("column: action B", font_size=20)).set_color(GREY_B).arrange(RIGHT, buff=0.5)
        axes_note.next_to(mat_title, DOWN, buff=0.25)
        defs = VGroup()
        for number, color, lines in (
            ("1", M_PLUS, ("B came before A in every demonstration:", "B is a pre-order action of A")),
            ("-1", M_MINUS, ("the reverse:", "B is a post-order action of A")),
            ("0", GREY_B, ("neither: independent,", "they could happen in either order")),
        ):
            num = Tex(number, font_size=36).set_color(color)
            text = VGroup(*[Text(t, font_size=21) for t in lines]).arrange(DOWN, buff=0.08, aligned_edge=LEFT)
            text.next_to(num, RIGHT, buff=0.35)
            num.align_to(text, UP).shift(DOWN * 0.02)
            defs.add(VGroup(num, text))
        defs.arrange(DOWN, buff=0.4, aligned_edge=LEFT).move_to([-3.75, -1.1, 0]).set_x(-6.3, direction=LEFT)
        for d in defs:
            d[0].set_x(-6.0)
        self.play(FadeOut(VGroup(squeezed, split, words, notation)), run_time=0.5)
        self.until("comparing every")
        self.play(FadeIn(cells, lag_ratio=0.01), FadeIn(row_labels, shift=RIGHT * 0.1), FadeIn(col_labels, shift=DOWN * 0.1), run_time=1.0)
        self.until("primitive relationship")
        self.play(FadeIn(mat_title, shift=UP * 0.1), run_time=0.6)
        self.until("For actions")
        row_band = Rectangle(width=6 * cs, height=cs).set_stroke(WHITE, 2).move_to(at(1, 0) + RIGHT * 2.5 * cs)
        col_band = Rectangle(width=cs, height=6 * cs).set_stroke(WHITE, 2).move_to(at(0, 0) + DOWN * 2.5 * cs)
        tag_a = Text("A", font_size=26).next_to(row_labels[1], LEFT, buff=0.15)
        tag_b = Text("B", font_size=26).next_to(col_labels[0], UP, buff=0.1)
        self.play(FadeIn(axes_note), ShowCreation(row_band), ShowCreation(col_band), FadeIn(tag_a), FadeIn(tag_b), run_time=0.8)
        self.until("the entry is one")
        both = VGroup(row_a.chips[0], row_a.chips[1], row_b.chips[3], row_b.chips[4])
        self.play(LaggedStart(*[Indicate(c, color=WHITE, scale_factor=1.15) for c in both], lag_ratio=0.2), run_time=1.0)
        self.play(FadeIn(values[1, 0], scale=1.5), run_time=0.5)
        self.play(FadeIn(defs[0][0]), FadeIn(defs[0][1][0]), run_time=0.5)
        ones = [(i, j) for (i, j), v in values.items() if relation(i, j) == 1 and (i, j) != (1, 0)]
        self.play(LaggedStart(*[FadeIn(values[k], scale=1.4) for k in ones], lag_ratio=0.2), run_time=max(self.time_to("B is then") - 0.1, 0.8))
        self.until("pre-order")
        self.play(FadeIn(defs[0][1][1], shift=UP * 0.1), run_time=max(self.left() - 0.1, 0.5))

        ## Minus one means the reverse: a post-order action. Zero means neither, so the two
        ## are independent, and could happen in either order.
        minus = [k for k in values if relation(*k) == -1]
        zeros = [k for k in values if relation(*k) == 0]
        self.play(FadeOut(VGroup(row_band, col_band, tag_a, tag_b)), run_time=0.3)
        self.play(LaggedStart(*[FadeIn(values[k], scale=1.4) for k in minus], lag_ratio=0.15), FadeIn(defs[1][0]), FadeIn(defs[1][1][0]), run_time=0.9)
        self.until("post-order")
        self.play(FadeIn(defs[1][1][1], shift=UP * 0.1), run_time=0.5)
        self.until("Zero")
        self.play(LaggedStart(*[FadeIn(values[k], scale=1.3) for k in zeros], lag_ratio=0.03), FadeIn(defs[2][0]), FadeIn(defs[2][1][0]), run_time=1.0)
        blocks = VGroup(*[Rectangle(width=3 * cs, height=3 * cs).set_stroke(GREY_A, 2.5).move_to(at(r, c) + (DOWN + RIGHT) * cs) for r, c in ((0, 3), (3, 0))])
        self.until("independent")
        self.play(ShowCreation(blocks), run_time=0.7)
        self.until("either order")
        either = VGroup(row_a.chips[0], row_a.chips[3], row_b.chips[0], row_b.chips[3])
        self.play(FadeIn(defs[2][1][1], shift=UP * 0.1), LaggedStart(*[Indicate(c, color=WHITE, scale_factor=1.15) for c in either], lag_ratio=0.15), run_time=max(self.left() - 0.1, 0.6))

        ## For each action, the set of everything that must come before it is its pre-order
        ## set. An action with an empty pre-order set can start the task.
        phi_screw = Tex(r"\Phi(\text{screw leg1}) = \{\text{handover leg1},\ \text{move leg1}\}", font_size=28)
        phi_note = Text("pre-order set: everything that must come before", font_size=21).set_color(GREY_A)
        phi_h1 = Tex(r"\Phi(\text{handover leg1}) = \emptyset", font_size=28)
        phi_h2 = Tex(r"\Phi(\text{handover leg2}) = \emptyset", font_size=28)
        start_note = Text("empty: it can start the task", font_size=22).set_color(ROBOT)
        phi_panel = VGroup(phi_note, phi_screw, phi_h1, phi_h2, start_note).arrange(DOWN, buff=0.35, aligned_edge=LEFT)
        phi_panel.move_to([-3.6, -0.7, 0]).set_x(-6.4, direction=LEFT)
        row_glow = lambda i: SurroundingRectangle(VGroup(row_labels[i], cells[i * 6 + 5]), buff=0.06).set_stroke(ROBOT, 2.5)
        self.play(FadeOut(VGroup(defs, axes_note, blocks)), run_time=0.4)
        self.until("the set of everything")
        glow = row_glow(2)
        self.play(ShowCreation(glow), FadeIn(phi_note), *[Indicate(values[2, j], color=M_PLUS, scale_factor=1.5) for j in (0, 1)],
                  run_time=max(self.time_to("pre-order set") - 0.1, 0.9))
        self.until("pre-order set")
        self.play(FadeIn(phi_screw, shift=UP * 0.1), run_time=0.6)
        self.until("An action with")
        self.play(Transform(glow, VGroup(row_glow(0), row_glow(3))), run_time=0.6)
        self.play(FadeIn(phi_h1, shift=UP * 0.1), FadeIn(phi_h2, shift=UP * 0.1), run_time=0.6)
        self.until("can start")
        self.play(FadeIn(start_note, shift=UP * 0.1), *[Indicate(row_labels[i], color=ROBOT, scale_factor=1.12) for i in (0, 3)], run_time=max(self.left() - 0.1, 0.6))

        ## And action B immediately follows action A when B's pre-order set is exactly A's
        ## set, plus A itself. Nothing else has to happen in between.
        isa_note = Text("B immediately follows A when", font_size=22).set_color(GREY_A)
        isa = Tex(r"\Phi(B) = \Phi(A) + A", font_size=40)
        paper_form = VGroup(Text("the paper's immediate successor action (ISA):", font_size=18).set_color(GREY_B), Tex(r"\Phi_i = \Phi_j + a_j", font_size=28).set_color(GREY_A)).arrange(RIGHT, buff=0.2)
        ex1 = Tex(r"\Phi(\text{move leg1}) = \{\text{handover leg1}\}", font_size=27)
        ex2 = Tex(r"= \Phi(\text{handover leg1}) + \text{handover leg1}", font_size=27)
        isa_panel = VGroup(isa_note, isa, paper_form, ex1, ex2).arrange(DOWN, buff=0.32, aligned_edge=LEFT)
        ex2.shift(RIGHT * 0.5)
        isa_panel.move_to([-3.6, -0.6, 0]).set_x(-6.4, direction=LEFT)
        self.play(FadeOut(phi_panel), FadeOut(glow), run_time=0.4)
        self.play(FadeIn(isa_note, shift=UP * 0.1), run_time=0.5)
        self.until("when B's")
        self.play(Write(isa), run_time=1.0)
        self.play(FadeIn(paper_form, shift=UP * 0.1), run_time=0.6)
        self.until("plus A itself")
        glow = VGroup(row_glow(1), row_glow(0))
        self.play(FadeIn(ex1, shift=UP * 0.1), ShowCreation(glow[0]), run_time=0.7)
        self.play(FadeIn(ex2, shift=UP * 0.1), ShowCreation(glow[1]), run_time=0.7)
        self.until("Nothing else")
        self.play(Indicate(values[1, 0], color=M_PLUS, scale_factor=1.6), Indicate(ex2, color=WHITE, scale_factor=1.04), run_time=max(self.left() - 0.1, 0.6))

        ## The algorithm then builds the graph layer by layer. Start from the actions with
        ## nothing before them. Draw an edge to each action that immediately follows. Those
        ## become the new front, and repeat until nothing follows.
        algo_lines = [
            ("front ← the actions with nothing before them", 0),
            ("repeat:", 0),
            ("for each action in the front, draw an edge", 1),
            ("to each action that immediately follows it", 1),
            ("front ← those actions", 1),
            ("until nothing follows", 0),
        ]
        algo_text = VGroup(*[Text(t, font_size=22) for t, _ in algo_lines]).arrange(DOWN, buff=0.2, aligned_edge=LEFT)
        for line, (_, indent) in zip(algo_text, algo_lines):
            line.shift(RIGHT * 0.5 * indent)
        algo_head = Text("Algorithm 1, in short", font_size=20).set_color(GREY_B)
        algo = VGroup(algo_head, algo_text).arrange(DOWN, buff=0.25, aligned_edge=LEFT)
        algo_box = SurroundingRectangle(algo, buff=0.3).set_stroke(GREY_C, 1.5).round_corners(0.15)
        algorithm = VGroup(algo_box, algo).move_to([-2.4, 2.05, 0])
        spots = {"begin": (-6.0, -1.6), 0: (-3.6, -0.8), 1: (-0.8, -0.8), 2: (2.0, -0.8), 3: (-3.6, -2.4), 4: (-0.8, -2.4), 5: (2.0, -2.4), "end": (4.9, -1.6)}
        nodes = {k: chip(*TASK[k], font_size=20, width=1.85, height=0.5).move_to([*spots[k], 0]) for k in range(6)}
        nodes["begin"] = node_chip("Begin", GREY_B, 20).move_to([*spots["begin"], 0])
        nodes["end"] = node_chip("Termination", GREY_B, 20).move_to([*spots["end"], 0])

        def link(a, b):
            na, nb = nodes[a], nodes[b]
            return Arrow(na.get_right(), nb.get_left(), buff=0.1, stroke_width=3).set_color(GREY_A)

        marker = lambda line: BackgroundRectangle(line, buff=0.08).set_fill(ROBOT, 0.18)
        front_box = lambda ks: VGroup(*[SurroundingRectangle(nodes[k], buff=0.08).set_stroke(ROBOT, 3).round_corners(0.12) for k in ks])
        front_label = Text("front", font_size=20).set_color(ROBOT)
        matrix_stuff = VGroup(cells, *values.values(), row_labels, col_labels, mat_title, isa_panel, glow, rows)
        self.play(FadeOut(matrix_stuff), run_time=0.6)
        self.play(FadeIn(algorithm, shift=DOWN * 0.15), FadeIn(nodes["begin"]), run_time=0.8)
        self.until("Start from")
        hi = marker(algo_text[0])
        self.play(FadeIn(hi), run_time=0.3)
        edges = VGroup()
        first = [link("begin", 0), link("begin", 3)]
        edges.add(*first)
        front = front_box([0, 3])
        front_label.next_to(front[0], UP, buff=0.1)
        self.play(*[GrowArrow(e) for e in first], FadeIn(nodes[0], shift=RIGHT * 0.2), FadeIn(nodes[3], shift=RIGHT * 0.2), run_time=0.8)
        self.play(ShowCreation(front), FadeIn(front_label), run_time=0.5)
        self.until("Draw an edge")
        self.play(hi.animate.become(marker(VGroup(algo_text[2], algo_text[3]))), run_time=0.4)
        second = [link(0, 1), link(3, 4)]
        edges.add(*second)
        self.play(*[GrowArrow(e) for e in second], FadeIn(nodes[1], shift=RIGHT * 0.2), FadeIn(nodes[4], shift=RIGHT * 0.2), run_time=0.9)
        self.until("Those become")
        new_front = front_box([1, 4])
        self.play(hi.animate.become(marker(algo_text[4])), Transform(front, new_front), front_label.animate.next_to(new_front[0], UP, buff=0.1), run_time=0.7)
        self.until("and repeat")
        self.play(hi.animate.become(marker(VGroup(algo_text[1], algo_text[3]))), run_time=0.3)
        third = [link(1, 2), link(4, 5)]
        edges.add(*third)
        last_front = front_box([2, 5])
        self.play(*[GrowArrow(e) for e in third], FadeIn(nodes[2], shift=RIGHT * 0.2), FadeIn(nodes[5], shift=RIGHT * 0.2),
                  Transform(front, last_front), front_label.animate.next_to(last_front[0], UP, buff=0.1), run_time=0.8)
        self.until("nothing follows")
        fourth = [link(2, "end"), link(5, "end")]
        edges.add(*fourth)
        self.play(hi.animate.become(marker(algo_text[5])), *[GrowArrow(e) for e in fourth], FadeIn(nodes["end"], shift=RIGHT * 0.2), FadeOut(front), FadeOut(front_label),
                  run_time=max(self.left() - 0.1, 0.6))

        ## For the table, two demonstrations were enough, one doing each leg first. The
        ## result is two parallel chains: hand over, move, then screw, once for each leg.
        task_graph = VGroup(*nodes.values(), edges)
        caption = Text("the paper's Figure 5a, redrawn", font_size=18).set_color(GREY_C).to_edge(DOWN, buff=0.35)
        small_rows = VGroup(demo_row(DEMO_A, "demo A", width=1.7), demo_row(DEMO_B, "demo B", width=1.7)).arrange(DOWN, buff=0.15, aligned_edge=LEFT)
        small_rows.scale(0.62).move_to([0, 2.9, 0])
        self.play(FadeOut(VGroup(algorithm, hi)), task_graph.animate.shift(UP * 1.35), run_time=0.8)
        self.until("two demonstrations")
        self.play(FadeIn(small_rows, shift=DOWN * 0.1), FadeIn(caption), run_time=0.7)
        self.until("one doing each")
        self.play(LaggedStart(*[Indicate(r.chips[:3], color=WHITE, scale_factor=1.06) for r in small_rows], lag_ratio=0.6), run_time=max(self.time_to("two parallel") - 0.1, 0.9))
        self.until("two parallel")
        chain1 = VGroup(edges[0], edges[2], edges[4], edges[6]).copy().set_stroke(ROBOT, 6)
        chain2 = VGroup(edges[1], edges[3], edges[5], edges[7]).copy().set_stroke(ROBOT, 6)
        self.play(ShowPassingFlash(chain1, time_width=0.7), ShowPassingFlash(chain2, time_width=0.7), run_time=1.0)
        for cue, pair_ in (("hand over", (0, 3)), ("move", (1, 4)), ("then screw", (2, 5))):
            self.until(cue)
            self.play(*[Indicate(nodes[k], color=WHITE, scale_factor=1.12) for k in pair_], run_time=0.6)
        self.until("once for each")
        names = VGroup(Text("leg 1", font_size=22).set_color(OBJ).next_to(nodes[2], RIGHT, buff=0.25).shift(UP * 0.45),
                       Text("leg 2", font_size=22).set_color(OBJ).next_to(nodes[5], RIGHT, buff=0.25).shift(DOWN * 0.45))
        self.play(FadeIn(names), run_time=max(self.left() - 0.1, 0.5))

        ## That graph converts directly into a hierarchical task model, using an earlier
        ## method by Hayes and Scassellati. Assemble the table by doing leg one and leg two,
        ## in either order. Do each leg by handing over, moving and screwing, in order.
        root = node_chip("Assembly a table", GREY_A, 24, height=0.62).move_to([0, 2.3, 0])
        legs_ = VGroup(node_chip("Leg 1", OBJ, 24, width=1.5, height=0.6).move_to([-3.3, 0.65, 0]),
                       node_chip("Leg 2", OBJ, 24, width=1.5, height=0.6).move_to([3.3, 0.65, 0]))
        leaf_x = [-5.3, -3.3, -1.3, 1.3, 3.3, 5.3]
        leaves = VGroup(*[chip(TASK[k][0], font_size=20, width=1.4, height=0.5).move_to([leaf_x[k], -1.0, 0]) for k in range(6)])
        tree = VGroup(*[Line(root.get_bottom(), l.get_top(), buff=0.05) for l in legs_],
                      *[Line(legs_[k // 3].get_bottom(), leaves[k].get_top(), buff=0.05) for k in range(6)]).set_stroke(GREY_B, 2)
        perp = Tex(r"\perp", font_size=40).next_to(root, DOWN, buff=0.2)
        any_order = Text("any order", font_size=22).set_color(GREY_A).next_to(perp, DOWN, buff=0.12)
        ordered = VGroup(*[dashed_arrow(leaves[k].get_right(), leaves[k + 1].get_left(), color=WHITE, buff=0.06) for k in (0, 1, 3, 4)])
        in_order = VGroup(*[Text("in order", font_size=22).set_color(GREY_A).next_to(VGroup(*leaves[3 * g:3 * g + 3]), DOWN, buff=0.3) for g in (0, 1)])
        credit = Text("the paper's Figure 5b, redrawn · conversion method of Hayes & Scassellati", font_size=18).set_color(GREY_C).to_edge(DOWN, buff=0.35)
        heading = Text("hierarchical task model", font_size=30).to_edge(UP, buff=0.4).set_x(-4.2)
        self.play(FadeOut(VGroup(small_rows, names)), run_time=0.4)
        self.play(*[ReplacementTransform(nodes[k], leaves[k]) for k in range(6)], FadeOut(VGroup(nodes["begin"], nodes["end"], edges)),
                  FadeIn(heading), run_time=1.2)
        self.play(FadeIn(root, shift=DOWN * 0.1), FadeIn(legs_, shift=DOWN * 0.1), ShowCreation(tree), run_time=0.9)
        self.play(ShowPassingFlash(tree.copy().set_stroke(WHITE, 4), time_width=0.5), run_time=max(self.time_to("Hayes") - 0.1, 0.5))
        self.until("Hayes")
        self.play(ReplacementTransform(caption, credit), run_time=0.7)
        self.until("Assemble the table")
        self.play(Indicate(root, color=WHITE, scale_factor=1.08), run_time=0.6)
        self.until("leg one and")
        self.play(*[Indicate(l, color=OBJ, scale_factor=1.12) for l in legs_], run_time=0.7)
        self.until("either order")
        self.play(FadeIn(perp, scale=1.5), FadeIn(any_order), run_time=0.6)
        self.play(Swap(legs_[0], legs_[1]), rate_func=there_and_back, run_time=max(self.time_to("handing over") - 0.1, 0.6))
        self.until("handing over")
        self.play(LaggedStart(*[GrowFromPoint(a, a.get_left()) for a in ordered], lag_ratio=0.25), run_time=1.4)
        self.until("in order")
        self.play(FadeIn(in_order, shift=UP * 0.1), run_time=max(self.left() - 0.05, 0.4))

        ## Why not just look for sequences directly? An earlier method assumed that a
        ## sequence of steps is never interrupted by an unrelated step. With two people
        ## working in parallel, it often is. Comparing every pair of actions avoids that
        ## assumption.
        hierarchy = VGroup(root, legs_, leaves, tree, perp, any_order, ordered, in_order, heading)
        chain = VGroup(*[chip(*TASK[k], font_size=20, width=1.85) for k in (0, 1, 2)]).arrange(RIGHT, buff=0.9).move_to([-1.3, 0.5, 0])
        chain_arrows = VGroup(*[Arrow(chain[k].get_right(), chain[k + 1].get_left(), buff=0.1, stroke_width=3).set_color(GREY_A) for k in (0, 1)])
        assumption = VGroup(
            Text("an earlier method (Cheng et al.) assumed:", font_size=22).set_color(GREY_A),
            Text("a sequence is never interrupted by an unrelated step", font_size=26),
        ).arrange(DOWN, buff=0.15).move_to([0, 2.5, 0])
        intruder = chip("handover", "leg2", font_size=20, width=1.85).move_to([0, 2.0, 0])
        cross = Line(assumption[1].get_left(), assumption[1].get_right()).set_stroke(FAIL, 4)
        grid = mini_matrix(0.22).move_to([0, -2.1, 0])
        grid_label = Text("instead: compare every pair of actions", font_size=24).set_color(ROBOT).next_to(grid, LEFT, buff=0.4)
        self.play(FadeOut(VGroup(hierarchy, credit)), run_time=0.5)
        self.play(FadeIn(chain, lag_ratio=0.2), FadeIn(chain_arrows), run_time=0.8)
        unbroken = Brace(chain, DOWN, buff=0.2).set_color(GREY_B)
        unbroken_label = Text("one unbroken sequence", font_size=20).set_color(GREY_B).next_to(unbroken, DOWN, buff=0.12)
        self.until("An earlier")
        self.play(FadeIn(assumption[0], shift=DOWN * 0.1), run_time=0.6)
        self.until("a sequence of steps")
        self.play(FadeIn(assumption[1], shift=DOWN * 0.1), ShowPassingFlash(chain_arrows.copy().set_stroke(WHITE, 6), time_width=0.6), run_time=0.9)
        self.until("never interrupted")
        self.play(GrowFromCenter(unbroken), FadeIn(unbroken_label), run_time=0.7)
        self.until("an unrelated")
        self.play(FadeIn(intruder, shift=DOWN * 0.2), run_time=0.5)
        self.until("With two people")
        self.play(FadeOut(VGroup(unbroken, unbroken_label)), chain[2].animate.shift(RIGHT * 2.8), chain_arrows[1].animate.set_color(FAIL).set_opacity(0.4),
                  intruder.animate.move_to(chain[2].get_center() + RIGHT * 0.15), run_time=0.9)
        self.until("it often is")
        self.play(ShowCreation(cross), run_time=0.6)
        self.until("Comparing every")
        self.play(FadeIn(grid, lag_ratio=0.02), FadeIn(grid_label, shift=RIGHT * 0.1), run_time=1.0)
        self.play(Indicate(grid, color=ROBOT, scale_factor=1.06), run_time=max(self.left() - 0.1, 0.5))

        ## How many demonstrations does a task need? Every choice of order has to show up at
        ## least once. The paper gives a formula from the number of independent branches at
        ## each level. Here the only choice is which leg comes first, so two were enough.
        self.play(FadeOut(VGroup(chain, chain_arrows, assumption, intruder, cross, grid, grid_label)), run_time=0.5)
        small_tree = hierarchy.copy()
        small_tree.remove(small_tree[-1])
        small_tree.scale(0.6).move_to([-3.0, 1.9, 0])
        question = Text("how many demonstrations?", font_size=30).move_to([3.4, 2.9, 0])
        count_head = Text("the paper's count", font_size=22).set_color(GREY_A)
        count = Tex(r"\prod_{p}^{q} \max\left(c_{i_p}\right)", font_size=44)
        count_note = VGroup(Text("for each level p: the most children", font_size=18), Text("of any node whose children are independent", font_size=18)).set_color(GREY_B).arrange(DOWN, buff=0.06)
        formula = VGroup(count_head, count, count_note).arrange(DOWN, buff=0.25).move_to([3.6, 1.0, 0])
        equals = Tex(r"= 2", font_size=44).set_color(ROBOT).next_to(count, RIGHT, buff=0.25)
        orders = VGroup(demo_row(DEMO_A, "leg 1 first", width=1.7), demo_row(DEMO_B, "leg 2 first", width=1.7)).arrange(DOWN, buff=0.18, aligned_edge=LEFT)
        orders.scale(0.72).move_to([0.2, -2.1, 0])
        self.play(FadeIn(small_tree), FadeIn(question, shift=DOWN * 0.1), run_time=0.8)
        self.until("Every choice")
        perp_small = small_tree[4]
        self.play(Indicate(perp_small, color=ROBOT, scale_factor=1.6), Indicate(small_tree[5], color=ROBOT), run_time=0.8)
        self.play(FadeIn(orders, lag_ratio=0.1), run_time=0.8)
        self.until("The paper gives")
        self.play(FadeIn(formula, shift=UP * 0.1), run_time=0.8)
        self.until("independent branches")
        self.play(Indicate(perp_small, color=WHITE, scale_factor=1.6), Indicate(count_note, color=WHITE, scale_factor=1.04), run_time=0.8)
        self.until("each level")
        self.play(Indicate(count, color=WHITE, scale_factor=1.06), run_time=0.6)
        self.until("the only choice")
        ring = SurroundingRectangle(VGroup(small_tree[0], small_tree[1], small_tree[4]), buff=0.12).set_stroke(ROBOT, 2.5).round_corners(0.15)
        self.play(ShowCreation(ring), run_time=0.7)
        self.play(LaggedStart(*[Indicate(r.chips[:3], color=WHITE, scale_factor=1.06) for r in orders], lag_ratio=0.6), run_time=max(self.time_to("so two") - 0.1, 0.6))
        self.until("so two")
        self.play(FadeIn(equals, shift=LEFT * 0.1), *[Indicate(r.name, color=ROBOT, scale_factor=1.1) for r in orders], run_time=max(self.left() - 0.1, 0.6))

        ## The algorithm's cost grows with the square of the number of demonstrations, times
        ## the square of the number of actions. That's small for a task like this.
        big = Tex(r"O(m^2 n^2)", font_size=84).move_to([0, 0.9, 0])
        m_note = VGroup(Tex("m", font_size=40), Text("the number of demonstrations", font_size=26)).arrange(RIGHT, buff=0.3)
        n_note = VGroup(Tex("n", font_size=40), Text("the number of action primitives", font_size=26)).arrange(RIGHT, buff=0.3)
        notes = VGroup(m_note, n_note).arrange(DOWN, buff=0.3, aligned_edge=LEFT).next_to(big, DOWN, buff=0.6)
        here = Text("here: m = 2, n = 6", font_size=28).set_color(ROBOT).next_to(notes, DOWN, buff=0.5)
        cost = Text("cost", font_size=26).set_color(GREY_B).next_to(big, UP, buff=0.3)
        self.play(FadeOut(VGroup(small_tree, question, formula, equals, orders, ring)), run_time=0.5)
        self.play(FadeIn(big, scale=0.9), FadeIn(cost), run_time=0.7)
        self.until("number of demonstrations")
        self.play(FadeIn(m_note, shift=UP * 0.1), Indicate(big["m^2"], color=ROBOT), run_time=0.8)
        self.until("times the square")
        self.play(FadeIn(n_note, shift=UP * 0.1), run_time=0.7)
        self.until("number of actions")
        self.play(Indicate(big["n^2"], color=ROBOT), Indicate(n_note, color=ROBOT, scale_factor=1.05), run_time=0.8)
        self.until("small")
        self.play(FadeIn(here, shift=UP * 0.1), run_time=0.6)
        self.play(Indicate(big, color=ROBOT, scale_factor=1.05), run_time=max(self.left() - 0.1, 0.5))


def onto_node(name, color=GREY_A, font_size=24, height=0.6):
    label = Text(name, font_size=font_size)
    box = RoundedRectangle(width=label.get_width() + 0.55, height=height, corner_radius=height / 2)
    box.set_stroke(color, 2.5).set_fill(color, 0.14)
    return VGroup(box, label.move_to(box))


def query_card(prompt, lines, width=None, accent=GREY_B, font_size=20, t2c=None):
    """A query and its result, in monospace, as the paper prints them."""
    ask = Mono(prompt, font_size, GREY_A)
    rows = VGroup(*[Mono(line, font_size, WHITE, t2c=t2c or {}) for line in lines]).arrange(DOWN, buff=0.17, aligned_edge=LEFT)
    body = VGroup(ask, rows).arrange(DOWN, buff=0.3, aligned_edge=LEFT)
    frame = RoundedRectangle(width=width or body.get_width() + 0.7, height=body.get_height() + 0.6, corner_radius=0.15)
    frame.set_stroke(accent, 1.5).set_fill("#101214", 1)
    body.move_to(frame).align_to(frame, LEFT).shift(RIGHT * 0.35)
    rule = Line(frame.get_left(), frame.get_right()).set_stroke(GREY_D, 1).move_to([frame.get_x(), (ask.get_bottom()[1] + rows.get_top()[1]) / 2, 0])
    group = VGroup(frame, rule, ask, rows)
    group.ask, group.rows, group.frame = ask, rows, frame
    return group


class semantic(Narrated, InteractiveScene, Scene2D):
    def construct(self):
        ## Step three stores what the robot needs in order to act: the semantic model. It's
        ## an ontology, a graph of concepts joined by named relations, like the knowledge
        ## bases robots use for reasoning.
        title = Text("what the robot needs in order to act", font_size=34).to_edge(UP, buff=0.45).set_x(1.6)
        title2 = Text("the semantic model", font_size=36).move_to(title).set_x(2.2)
        action = onto_node("action", WHITE, 30, 0.72).move_to([0.3, 0.3, 0])
        props = {name: onto_node(name, color).move_to([-4.0, y, 0]) for name, color, y in (("motion", GREY_A, 1.6), ("object", OBJ, 0.0), ("trajectory", GREY_A, -1.6))}
        main = onto_node("mainAction", LEAD).move_to([4.5, 1.4, 0])
        helper = onto_node("assistiveAction", ASSIST).move_to([4.5, -0.9, 0])
        thing = onto_node("Thing", GREY_B).move_to([-4.0, 2.95, 0])
        has = {}
        for name, node in props.items():
            arrow = Arrow(action.get_left(), node.get_right(), buff=0.1, stroke_width=3).set_color(GREY_D)
            words = Text(f"has_for_{name}", font_size=18).set_color(GREY_C)
            words.move_to(arrow.get_center() + UP * 0.28).rotate(arrow.get_angle() - PI if abs(arrow.get_angle()) > PI / 2 else arrow.get_angle())
            has[name] = VGroup(arrow, words)
        kinds = VGroup(*[dashed_arrow(n.get_left(), action.get_right(), GREY_D, buff=0.1) for n in (main, helper)])
        kinds_label = Text("kinds of action", font_size=18).set_color(GREY_C).move_to([2.95, 0.3, 0]).shift(RIGHT * 0.15)
        spine_x = -6.1
        to_thing = VGroup(
            Line(props["motion"].get_top(), thing.get_bottom()),
            VMobject().set_points_as_corners([props["object"].get_left(), [spine_x, 0.0, 0], [spine_x, 2.95, 0], thing.get_left()]),
            VMobject().set_points_as_corners([props["trajectory"].get_left(), [spine_x, -1.6, 0], [spine_x, 0.0, 0]]),
            VMobject().set_points_as_corners([action.get_top(), [0.3, 2.95, 0], thing.get_right()]),
        ).set_stroke(GREY_D, 1.5)
        is_a = Text("is a", font_size=16).set_color(GREY_C).next_to([0.3, 2.3, 0], RIGHT, buff=0.1)
        knowrob = Text("like KnowRob, a knowledge base for robots", font_size=20).set_color(GREY_B).to_edge(DOWN, buff=0.4)
        self.play(FadeIn(title, shift=DOWN * 0.1), run_time=0.7)
        self.until("what the robot")
        self.play(FadeIn(action, scale=0.8), run_time=0.6)
        self.play(Indicate(action, color=WHITE, scale_factor=1.1), run_time=max(self.time_to("the semantic model") - 0.1, 0.5))
        self.play(ReplacementTransform(title, title2), run_time=0.6)
        self.until("an ontology")
        self.play(LaggedStart(*[FadeIn(n, scale=0.9) for n in (*props.values(), main, helper, thing)], lag_ratio=0.1), run_time=1.2)
        self.until("joined by")
        self.play(*[GrowArrow(h[0]) for h in has.values()], *[ShowCreation(k) for k in kinds], ShowCreation(to_thing, lag_ratio=0.2), run_time=1.0)
        self.play(*[FadeIn(h[1]) for h in has.values()], FadeIn(is_a), FadeIn(kinds_label), run_time=0.5)
        self.until("like the knowledge")
        self.play(FadeIn(knowrob, shift=UP * 0.1), run_time=max(self.left() - 0.1, 0.6))

        ## Every action has a motion, an object and a trajectory. And every action is
        ## either a main action, done by the operator, or an assistive action, done by the
        ## assistant.
        def light_up(name):
            arrow, words = has[name]
            color = props[name][0].get_stroke_color()
            return [arrow.animate.set_color(color), words.animate.set_color(color), Indicate(props[name], color=color, scale_factor=1.1)]

        self.play(FadeOut(knowrob), Indicate(action, color=WHITE, scale_factor=1.08), run_time=0.5)
        for cue, name in (("a motion", "motion"), ("an object", "object"), ("a trajectory", "trajectory")):
            self.until(cue)
            self.play(*light_up(name), run_time=0.6)
        who_main = VGroup(person(0.55, LEAD), Text("operator", font_size=20).set_color(LEAD)).arrange(RIGHT, buff=0.15).next_to(main, UP, buff=0.2)
        who_help = VGroup(person(0.55, ASSIST), Text("assistant", font_size=20).set_color(ASSIST)).arrange(RIGHT, buff=0.15).next_to(helper, DOWN, buff=0.2)
        self.until("main action")
        self.play(kinds[0].animate.set_color(LEAD), Indicate(main, color=LEAD, scale_factor=1.1), run_time=0.6)
        self.until("done by the operator")
        self.play(FadeIn(who_main, shift=DOWN * 0.1), run_time=0.5)
        self.until("an assistive")
        self.play(kinds[1].animate.set_color(ASSIST), Indicate(helper, color=ASSIST, scale_factor=1.1), run_time=0.6)
        self.until("done by the assistant")
        self.play(FadeIn(who_help, shift=UP * 0.1), run_time=max(self.left() - 0.1, 0.5))

        ## The key addition is the action pair: a main action, and the assistive action that
        ## goes with it, when both work on the same object.
        bottom = action.get_bottom()
        loop = ArcBetweenPoints(bottom + LEFT * 0.4, bottom + RIGHT * 0.4, angle=PI * 1.4).set_stroke(ROBOT, 3)
        loop.add_tip(width=0.16, length=0.16)
        loop.set_color(ROBOT)
        loop_label = Text("has_for_assistiveAction", font_size=20).set_color(ROBOT).next_to(loop, DOWN, buff=0.12)
        pair = Tex(r"p = [\,a_m,\ a_a\,]", font_size=44)
        pair[r"a_m"].set_color(LEAD)
        pair[r"a_a"].set_color(ASSIST)
        pair_label = Text("an action pair", font_size=22).set_color(GREY_A)
        pair_group = VGroup(pair, pair_label).arrange(DOWN, buff=0.15).move_to([3.4, -2.75, 0])
        self.until("the action pair")
        self.play(ShowCreation(loop), FadeIn(loop_label), run_time=0.8)
        self.until("a main action")
        self.play(FadeIn(pair[r"p = [\,a_m"]), FadeIn(pair_label), Indicate(main, color=LEAD), run_time=0.6)
        self.until("the assistive action")
        self.play(FadeIn(pair[r",\ a_a\,]"]), Indicate(helper, color=ASSIST), run_time=0.6)
        self.until("goes with it")
        self.play(ShowPassingFlash(loop.copy().set_stroke(WHITE, 6), time_width=0.6), Indicate(loop_label, color=ROBOT, scale_factor=1.06), run_time=max(self.time_to("same object") - 0.1, 0.6))
        self.until("same object")
        self.play(Indicate(props["object"], color=OBJ, scale_factor=1.2), has["object"][0].animate.set_stroke(width=6), run_time=max(self.left() - 0.1, 0.5))

        ## Each pair carries a timing constraint, of one of two kinds. Prior: the assistive
        ## action is finished before the main action, the way a part is handed over before
        ## it gets used.
        ontology = VGroup(action, *props.values(), main, helper, thing, *has.values(), kinds, kinds_label, to_thing, is_a, who_main, who_help, loop, loop_label, title2)
        x0, x1 = -2.4, 6.2
        heads = VGroup(Text("prior", font_size=34), Text("meantime", font_size=34)).set_color(WHITE)
        heads[0].move_to([-5.2, 2.0, 0])
        heads[1].move_to([-5.2, -1.15, 0])
        def rows_for(y_top):
            return VGroup(Text("assistant", font_size=20).set_color(ASSIST).move_to([-2.9, y_top, 0], aligned_edge=RIGHT),
                          Text("main operator", font_size=20).set_color(LEAD).move_to([-2.9, y_top - 0.8, 0], aligned_edge=RIGHT))

        def span(a, b, y, color, label, fill=0.25):
            bar = Rectangle(width=b - a, height=0.5).set_stroke(color, 2).set_fill(color, fill).move_to([(a + b) / 2, y, 0])
            return VGroup(bar, label.move_to(bar))

        prior_rows = rows_for(2.4)
        prior_aa = span(-2.2, 0.8, 2.4, ASSIST, Tex("a_a", font_size=30))
        prior_am = span(1.6, 5.2, 1.6, LEAD, Tex("a_m", font_size=30))
        gap = VGroup(DashedLine([0.8, 2.75, 0], [0.8, 1.25, 0], dash_length=0.06), DashedLine([1.6, 2.75, 0], [1.6, 1.25, 0], dash_length=0.06)).set_stroke(GREY_A, 1.5)
        prior_note = Text("finished before the main action starts, like handing a part over before it is used", font_size=20).set_color(GREY_A).move_to([1.9, 0.8, 0])
        axis = lambda y: VGroup(Arrow([x0, y, 0], [x1, y, 0], buff=0, stroke_width=2).set_color(GREY_C), Text("time", font_size=16).set_color(GREY_C).move_to([x1 - 0.2, y + 0.2, 0]))
        prior_axis = axis(1.15)
        self.play(FadeOut(ontology), pair_group.animate.scale(0.8).to_corner(UR, buff=0.4), run_time=0.7)
        self.until("timing constraint")
        self.play(FadeIn(prior_rows), FadeIn(prior_axis), run_time=0.6)
        self.until("two kinds")
        self.play(FadeIn(heads[0], shift=RIGHT * 0.1), FadeIn(dim(heads[1], 0.35), shift=RIGHT * 0.1), run_time=0.6)
        faint_head = self.mobjects[-1]
        self.until("Prior")
        self.play(Indicate(heads[0], color=WHITE, scale_factor=1.1), run_time=0.5)
        self.until("the assistive action")
        self.play(GrowFromEdge(prior_aa, LEFT), run_time=0.8)
        self.until("before the main")
        self.play(GrowFromEdge(prior_am, LEFT), ShowCreation(gap), run_time=0.8)
        self.until("the way a part")
        self.play(FadeIn(prior_note, shift=UP * 0.1), run_time=max(self.left() - 0.1, 0.6))

        ## Meantime: the assistive action spans the main one. It starts before and ends
        ## after, like holding the tabletop steady for the whole time a leg is being
        ## screwed in.
        mean_rows = rows_for(-0.75)
        mean_aa = span(-2.2, 5.6, -0.75, ASSIST, Tex("a_a", font_size=30))
        mean_am = span(-0.2, 3.6, -1.55, LEAD, Tex("a_m", font_size=30))
        hold_bar = span(-2.2, 5.6, -0.75, HOLD, Text("hold tabletop", font_size=20).set_color(BLACK), fill=1)
        screw_bar = span(-0.2, 3.6, -1.55, SCREW, Text("screw leg1", font_size=20).set_color(BLACK), fill=1)
        marks = VGroup(*[DashedLine([x, -0.4, 0], [x, -1.95, 0], dash_length=0.06).set_stroke(GREY_A, 1.5) for x in (-2.2, -0.2, 3.6, 5.6)])
        mean_axis = axis(-2.05)
        rule = Tex(r"t^l_{a_a} \le t^l_{a_m} < t^r_{a_m} \le t^r_{a_a}", font_size=36).move_to([1.7, -2.75, 0])
        typo = VGroup(Text("paper prints", font_size=18), Tex(r"t^r_{a_m}", font_size=24), Text("in the 2nd slot, a typo", font_size=18)).arrange(RIGHT, buff=0.12)
        typo.set_color(GREY_C).next_to(rule, DOWN, buff=0.2)
        self.play(ReplacementTransform(faint_head, heads[1]), FadeIn(mean_rows), FadeIn(mean_axis), run_time=0.6)
        self.until("the assistive action spans")
        self.play(GrowFromEdge(mean_aa, LEFT), run_time=0.7)
        self.play(GrowFromEdge(mean_am, LEFT), run_time=0.6)
        self.until("It starts before")
        self.play(ShowCreation(marks[:2]), run_time=0.5)
        self.until("ends after")
        self.play(ShowCreation(marks[2:]), FadeIn(rule, shift=UP * 0.1), FadeIn(typo), run_time=0.7)
        self.until("like holding")
        self.play(ReplacementTransform(mean_aa, hold_bar), run_time=0.7)
        self.until("a leg is being")
        self.play(ReplacementTransform(mean_am, screw_bar), run_time=0.7)
        self.play(Indicate(hold_bar, color=HOLD, scale_factor=1.03), run_time=max(self.left() - 0.1, 0.4))

        ## The model can then answer queries. Ask for the action called hold table top, and
        ## it returns: an assistive action, with motion hold, object tabletop, and its
        ## trajectory.
        colours = {"'hold_table_top'": HOLD, "'assistive action'": ASSIST, "'main action'": LEAD, "'screw_table_leg1'": SCREW, "'meantime'": ROBOT}
        q1 = query_card(
            "find: motion 'hold', object 'table_top'",
            ["action:     (name: 'hold_table_top', type: 'assistive action')", "motion:     [name: 'hold']", "object:     [name: 'table_top']", "trajectory: [list]"],
            accent=ASSIST, t2c=colours,
        ).move_to([0, 0.3, 0])
        timing = VGroup(heads, prior_rows, prior_aa, prior_am, gap, prior_note, prior_axis, mean_rows, hold_bar, screw_bar, marks, mean_axis, rule, typo, pair_group)
        query_title = Text("asking the model", font_size=32).to_edge(UP, buff=0.4)
        self.play(FadeOut(timing), FadeIn(query_title, shift=DOWN * 0.1), run_time=0.7)
        self.until("Ask for")
        self.play(FadeIn(q1.frame), FadeIn(q1.ask, shift=RIGHT * 0.1), run_time=0.7)
        self.until("it returns")
        self.play(FadeIn(q1[1]), FadeIn(q1.rows[0], shift=DOWN * 0.1), run_time=0.6)
        self.until("an assistive")
        self.play(Indicate(q1.rows[0]["'assistive action'"], color=ASSIST, scale_factor=1.1), run_time=0.6)
        for cue, k in (("motion hold", 1), ("object", 2), ("its trajectory", 3)):
            self.until(cue)
            self.play(FadeIn(q1.rows[k], shift=DOWN * 0.1), run_time=0.45)
        self.wait(0.1)

        ## Or ask what should go with the operator's action, screw table leg one. The answer
        ## is hold table top, during it: a meantime constraint.
        q2 = query_card(
            "find the assistive action for 'screw_table_leg1'",
            ["action:          (name: 'screw_table_leg1', type: 'main action')", "motion:          [name: 'screw']", "object:          [name: 'table_leg1']",
             "trajectory:      [list]", "assistiveType:   [type: 'meantime']", "assistiveAction: [action: 'hold_table_top']"],
            accent=LEAD, t2c=colours,
        )
        q2.move_to([0, -1.55, 0])
        self.play(FadeOut(query_title), q1.animate.scale(0.75).move_to([0, 2.55, 0]), run_time=0.7)
        self.play(FadeIn(q2.frame), FadeIn(q2.ask, shift=RIGHT * 0.1), FadeIn(q2[1]), run_time=0.6)
        self.until("screw table")
        self.play(LaggedStart(*[FadeIn(r, shift=DOWN * 0.08) for r in q2.rows[:4]], lag_ratio=0.15), run_time=0.8)
        self.until("The answer")
        self.play(FadeIn(q2.rows[5], shift=DOWN * 0.08), run_time=0.5)
        self.play(Indicate(q2.rows[5]["'hold_table_top'"], color=HOLD, scale_factor=1.1), run_time=0.6)
        self.until("during it")
        self.play(FadeIn(q2.rows[4], shift=DOWN * 0.08), run_time=0.5)
        self.until("meantime constraint")
        self.play(Indicate(q2.rows[4]["'meantime'"], color=ROBOT, scale_factor=1.15), run_time=max(self.left() - 0.1, 0.5))


def mini_scene(stage, w=2.8, h=1.75):
    """One drawn frame of the robot helping: 0 waiting, 1 reaching, 2 holding while the
    person screws, 3 done."""
    frame = Rectangle(width=w, height=h).set_fill("#15181C", 1).set_stroke(GREY_B, 1.5)
    T = frame.get_bottom()[1] + 0.35
    ground = Line([frame.get_left()[0], T, 0], [frame.get_right()[0], T, 0]).set_stroke(GREY_C, 2)
    slab = Rectangle(width=1.1, height=0.12).set_fill(OBJ, 0.85).set_stroke(width=0).move_to([frame.get_x() - 0.15, T + 0.06, 0])
    leg_at = slab.get_left()[0] + 0.18
    standing = stage >= 2
    leg = Rectangle(width=0.09, height=0.55).set_fill(OBJ, 1).set_stroke(width=0)
    if standing:
        leg.next_to(slab, UP, buff=0).set_x(leg_at)
    else:
        leg.rotate(0.6).move_to([leg_at - 0.2, T + 0.55, 0])
    who = person(0.9, LEAD).move_to([frame.get_left()[0] + 0.4, T + 0.3, 0])
    targets = {0: (0.9, 0.85), 1: (0.6, 0.45), 2: (0.35, 0.2), 3: (0.75, 0.8)}
    dx, dy = targets[stage]
    arm = still_arm([frame.get_right()[0] - 0.4, T, 0], [frame.get_x() + dx - 0.5, T + dy, 0], scale=0.32, grip=0.4 if stage == 2 else 0.9)
    reach = Line(who[1].get_right() + UP * 0.05, leg.get_top() + DOWN * 0.08).set_stroke(LEAD, 4)
    holes = VGroup(*[Circle(radius=0.04).set_fill(BLACK, 1).set_stroke(GREY_C, 1).move_to(frame.get_corner(corner) + np.array([dx_, dy_, 0])) for corner, dx_, dy_ in
                     ((UL, 0.12, -0.1), (DL, 0.12, 0.1), (UR, -0.12, -0.1), (DR, -0.12, 0.1))])
    return VGroup(frame, ground, slab, leg, who, reach, arm, holes)


class robot(Narrated, InteractiveScene, Scene2D):
    def construct(self):
        ## Step four puts it on a robot, a KUKA arm. It uses an existing task planner, by
        ## Stramandinoli and colleagues, that decides what to do next from a task graph.
        T = -2.6
        ground = floor(T)
        slab, leg = slab_and_leg(T, x=-0.7, leg_at=-1.7)
        hand_at = leg.get_top() + DOWN * 0.25
        lead = worker(LEAD, -4.3, T, hand_at, height=2.3)
        arm = Arm([3.4, T, 0], scale=0.85).pose([2.6, T + 1.5, 0], elbow=1, grip=1.0)
        arm_label = Text("KUKA iiwa LBR", font_size=22).set_color(ROBOT).next_to([3.4, T, 0], DOWN, buff=0.35)
        planner = RoundedRectangle(width=12.4, height=2.9, corner_radius=0.2).set_stroke(GREY_B, 1.5).set_fill("#101214", 1).move_to([0, 1.95, 0])
        planner_label = Text("task planner (Stramandinoli et al., 2019)", font_size=22).set_color(GREY_A).next_to(planner.get_corner(UL), DR, buff=0.2)
        graph_ = mini_graph(4.6, 1.5, node=(0.6, 0.3)).move_to([-2.9, 1.65, 0])
        stops = [graph_[2], graph_.rows[0][0], graph_.rows[0][1], graph_.rows[0][2]]
        cursor = Circle(radius=0.3).set_stroke(WHITE, 3).move_to(stops[0])
        self.play(FadeIn(ground), FadeIn(slab), FadeIn(leg), FadeIn(lead), run_time=0.7)
        self.until("a robot")
        self.add(arm.mob)
        self.play(*arm.to([1.6, T + 1.0, 0], elbow=1), run_time=0.9)
        self.until("KUKA")
        self.play(FadeIn(arm_label, shift=UP * 0.1), run_time=0.5)
        self.until("an existing")
        self.play(FadeIn(planner), FadeIn(planner_label), run_time=0.7)
        self.until("Stramandinoli")
        self.play(FadeIn(graph_, lag_ratio=0.05), run_time=0.8)
        self.until("decides what")
        self.play(FadeIn(cursor), run_time=0.3)
        each = max((self.left() - 0.2) / 3, 0.35)
        for stop in stops[1:]:
            self.play(cursor.animate.move_to(stop).set_width(max(stop.get_width(), 0.4) + 0.25, stretch=True), run_time=each)

        ## That planner originally chose the robot's assisting action with a Bayesian
        ## model. Here, that's replaced by a query to the semantic model.
        slot_at = np.array([3.4, 1.6, 0])
        bayes = VGroup(RoundedRectangle(width=3.6, height=1.3, corner_radius=0.15).set_stroke(GREY_B, 2).set_fill(GREY_D, 0.5),
                       Text("Bayesian model", font_size=24).set_color(GREY_A)).move_to(slot_at)
        bayes[1].move_to(bayes[0])
        sem = VGroup(RoundedRectangle(width=3.6, height=1.3, corner_radius=0.15).set_stroke(ROBOT, 2).set_fill(ROBOT, 0.12),
                     semantic_icon().scale(0.75), Text("semantic model", font_size=24).set_color(ROBOT))
        sem[1].move_to(sem[0]).shift(LEFT * 1.1)
        sem[2].move_to(sem[0]).shift(RIGHT * 0.45)
        sem.move_to(slot_at)
        choose = Text("chooses the robot's assisting action", font_size=18).set_color(GREY_B).next_to(bayes, DOWN, buff=0.12)
        self.until("chose the robot's")
        self.play(FadeOut(cursor), FadeIn(bayes, shift=LEFT * 0.3), FadeIn(choose), run_time=0.7)
        picks = dashed_arrow(bayes.get_bottom() + DOWN * 0.3, [2.4, T + 2.1, 0], GREY_B)
        self.until("Bayesian")
        self.play(GrowFromPoint(picks, bayes.get_bottom()), Indicate(bayes, color=WHITE, scale_factor=1.05), run_time=0.8)
        self.until("replaced")
        self.play(bayes.animate.shift(RIGHT * 4.0).set_opacity(0), FadeOut(picks), run_time=0.7)
        self.until("semantic model")
        self.play(FadeIn(sem, shift=LEFT * 0.6), run_time=max(self.left() - 0.1, 0.6))
        self.remove(bayes)

        ## See the person's main action, look up its partner action and its timing, and do
        ## it.
        seen = chip("screw", "leg1", font_size=20).next_to(lead, UP, buff=0.25).shift(RIGHT * 0.9)
        answer = chip("hold", "tabletop · meantime", font_size=20)
        answer.move_to([1.6, -0.15, 0])
        twist = twist_marks(hand_at, color=SCREW)
        up = Arrow(seen.get_top(), sem.get_left() + DOWN * 0.3, buff=0.1, stroke_width=3).set_color(GREY_A)
        self.play(FadeIn(seen, shift=UP * 0.1), FadeIn(twist), Rotate(twist, -PI / 2, about_point=hand_at), run_time=0.8)
        self.until("look up")
        self.play(GrowArrow(up), Indicate(sem, color=ROBOT, scale_factor=1.05), run_time=0.7)
        self.play(TransformFromCopy(sem[2], answer), run_time=0.7)
        self.until("do it")
        self.play(*arm.to(slab.get_corner(UR) + LEFT * 0.4 + UP * 0.02, elbow=1, grip=0.35), Rotate(twist, -PI, about_point=hand_at),
                  answer.animate.next_to([3.4, T + 2.3, 0], UP, buff=0.1), run_time=max(self.left() - 0.05, 0.8))

        ## The paper shows this with photos and a video of the robot assisting a person
        ## assembling the table, rather than with measured results.
        freeze(arm)
        scene = VGroup(ground, slab, leg, lead, arm.mob, arm_label, planner, planner_label, graph_, sem, choose, seen, answer, twist, up)
        frames = VGroup(*[mini_scene(k) for k in range(4)]).arrange(RIGHT, buff=0.25).move_to([0, 0.4, 0])
        strip = VGroup(
            Rectangle(width=frames.get_width() + 0.5, height=2.45).set_fill("#0B0B0B", 1).set_stroke(GREY_C, 1.5).move_to(frames),
            *[Square(side_length=0.12).set_fill(GREY_D, 1).set_stroke(width=0).move_to([x, frames.get_y() + y, 0])
              for x in np.linspace(frames.get_left()[0], frames.get_right()[0], 26) for y in (1.06, -1.06)],
        )
        caption = Text("photos and a video: a qualitative demonstration", font_size=24).set_color(GREY_A).next_to(strip, DOWN, buff=0.45)
        no_numbers = Text("no measured success rate", font_size=26).set_color(FAIL).next_to(caption, DOWN, buff=0.25)
        self.play(FadeOut(scene), run_time=0.5)
        self.play(FadeIn(strip), LaggedStart(*[FadeIn(f, shift=LEFT * 0.2) for f in frames], lag_ratio=0.25), run_time=1.3)
        self.until("of the robot")
        self.play(FadeIn(caption, shift=UP * 0.1), run_time=0.6)
        self.play(LaggedStart(*[ShowPassingFlash(f[0].copy().set_fill(opacity=0).set_stroke(WHITE, 4), time_width=0.5) for f in frames], lag_ratio=0.3),
                  run_time=max(self.time_to("measured") - 0.1, 1.4))
        self.until("measured")
        self.play(FadeIn(no_numbers, shift=UP * 0.1), run_time=max(self.left() - 0.05, 0.5))


class outro(Narrated, InteractiveScene, Scene2D):
    def construct(self):
        ## So what did the paper show? A pipeline from two people's video to a task graph
        ## and a skill model, a parser that's ninety-one percent accurate, and a working
        ## demonstration on a real robot.
        bright = pipeline().move_to(DOWN * 0.1)
        faint = dim(bright, 0.3)
        accuracy = Text("91% of frames", font_size=26).set_color(ROBOT).next_to(bright.steps[1][2], DOWN, buff=0.3)
        real = Text("on a real KUKA arm", font_size=22).set_color(ROBOT).next_to(bright.steps[4][2], DOWN, buff=0.3)
        heading = Text("what the paper showed", font_size=36).to_edge(UP, buff=0.5)
        self.play(FadeIn(heading, shift=DOWN * 0.1), FadeIn(faint, lag_ratio=0.05), run_time=0.9)
        self.until("A pipeline")
        self.play(LaggedStart(*[Transform(faint.steps[k], bright.steps[k]) for k in range(4)], *[Transform(faint.arrows[k], bright.arrows[k]) for k in range(3)],
                              lag_ratio=0.15), run_time=max(self.time_to("a parser") - 0.1, 1.5))
        self.until("ninety-one")
        self.play(FadeIn(accuracy, shift=UP * 0.1), Indicate(faint.steps[1][0], color=ROBOT, scale_factor=1.05), run_time=0.7)
        self.until("a working")
        self.play(Transform(faint.steps[4], bright.steps[4]), Transform(faint.arrows[3], bright.arrows[3]), run_time=0.7)
        self.play(FadeIn(real, shift=UP * 0.1), run_time=max(self.left() - 0.1, 0.5))

        ## And what are its limits? One task, two legs, four people and eighteen
        ## recordings. The thresholds are set by hand. And the robot part is shown, not
        ## measured: there's no success rate for the human-robot assembly.
        title = Text("the limits", font_size=40).to_edge(UP, buff=0.55)
        sizes = VGroup(*[Text(t, font_size=30) for t in ("1 task", "2 legs", "4 people", "18 recordings")]).arrange(RIGHT, buff=0.6)
        hand_set = Text("thresholds set by hand: 0.15 m/s, 5 cm, 15 cm, 3 cm", font_size=30)
        shown = Text("the robot part is shown, not measured", font_size=30)
        no_rate = Text("no success rate for the human-robot assembly", font_size=24).set_color(GREY_A)
        points = VGroup(sizes, hand_set, VGroup(shown, no_rate).arrange(DOWN, buff=0.15, aligned_edge=LEFT)).arrange(DOWN, buff=0.7, aligned_edge=LEFT)
        points.move_to([0.3, -0.1, 0])
        bullets = VGroup(*[Dot(radius=0.07).set_fill(GREY_B, 1).next_to(p[0] if isinstance(p, VGroup) and p is not sizes else p, LEFT, buff=0.35) for p in points])
        bullets[0].next_to(sizes, LEFT, buff=0.35)
        bullets[2].next_to(shown, LEFT, buff=0.35)
        self.play(FadeOut(VGroup(faint, accuracy, real, heading)), FadeIn(title, shift=DOWN * 0.1), run_time=0.7)
        self.until("One task")
        self.play(FadeIn(bullets[0]), FadeIn(sizes[0], shift=UP * 0.1), run_time=0.4)
        for cue, k in (("two legs", 1), ("four people", 2), ("recordings", 3)):
            self.until(cue)
            self.play(FadeIn(sizes[k], shift=UP * 0.1), run_time=0.4)
        self.until("The thresholds")
        self.play(FadeIn(bullets[1]), FadeIn(hand_set, shift=UP * 0.1), run_time=0.6)
        self.until("the robot part")
        self.play(FadeIn(bullets[2]), FadeIn(shown, shift=UP * 0.1), run_time=0.6)
        self.until("not measured")
        self.play(Indicate(shown, color=FAIL, scale_factor=1.05), run_time=0.9)
        self.until("no success")
        self.play(FadeIn(no_rate, shift=UP * 0.1), run_time=max(self.left() - 0.1, 0.6))

        ## One detail for careful readers: in the segmentation figure, the role labels
        ## appear swapped compared with the text. The person who hands over and holds is
        ## the assistant.
        detail = Text("a detail in Figure 4", font_size=34).to_edge(UP, buff=0.55)
        x0, x1 = -3.4, 6.2
        top_bar = action_bar(ASSIST_SEGMENTS, width=x1 - x0, height=0.5, font_size=14).move_to([(x0 + x1) / 2, 0.9, 0])
        low_bar = action_bar(LEAD_SEGMENTS, width=x1 - x0, height=0.5, font_size=14).move_to([(x0 + x1) / 2, -0.1, 0])
        as_drawn = VGroup(Text("main operator", font_size=22).set_color(LEAD), Text("assistant", font_size=22).set_color(ASSIST))
        as_drawn[0].next_to(top_bar, LEFT, buff=0.3)
        as_drawn[1].next_to(low_bar, LEFT, buff=0.3)
        fixed = VGroup(Text("assistant", font_size=22).set_color(ASSIST), Text("main operator", font_size=22).set_color(LEAD))
        fixed[0].next_to(top_bar, LEFT, buff=0.3)
        fixed[1].next_to(low_bar, LEFT, buff=0.3)
        figure_says = Text("labels as printed in the figure", font_size=20).set_color(GREY_B).next_to(VGroup(top_bar, as_drawn), UP, buff=0.35).align_to(as_drawn, LEFT)
        text_says = Text("by the roles in the text", font_size=20).set_color(ROBOT).move_to(figure_says, aligned_edge=LEFT)
        swap = VGroup(
            CurvedArrow(as_drawn[0].get_left() + LEFT * 0.1, as_drawn[1].get_left() + LEFT * 0.1, angle=PI / 2),
            CurvedArrow(as_drawn[1].get_right() + RIGHT * 0.05 + DOWN * 0.3, as_drawn[0].get_right() + RIGHT * 0.05 + UP * 0.3, angle=0),
        ).set_color(FAIL)
        swap.remove(swap[1])
        hands_hold = VGroup(*[seg for seg in top_bar if seg.motion in ("handover", "hold")])
        self.play(FadeOut(VGroup(title, points, bullets)), FadeIn(detail, shift=DOWN * 0.1), run_time=0.7)
        self.until("in the segmentation")
        self.play(FadeIn(top_bar), FadeIn(low_bar), FadeIn(as_drawn), FadeIn(figure_says), run_time=0.8)
        self.until("role labels")
        self.play(*[Indicate(l, color=WHITE, scale_factor=1.15) for l in as_drawn], run_time=0.8)
        self.until("swapped")
        self.play(ShowCreation(swap), *[l.animate.set_color(FAIL) for l in as_drawn], run_time=0.8)
        self.until("The person who")
        self.play(LaggedStart(*[Indicate(seg, color=WHITE, scale_factor=1.15) for seg in hands_hold], lag_ratio=0.15), run_time=1.0)
        self.until("is the assistant")
        self.play(FadeOut(swap), ReplacementTransform(as_drawn, fixed), ReplacementTransform(figure_says, text_says), run_time=max(self.left() - 0.05, 0.6))

        ## The lasting idea is the split between what to do and when. The graph orders the
        ## steps, and the action pairs, with their timing, say how two agents' actions
        ## interlock.
        left = mini_graph(4.4, 1.8, node=(0.62, 0.32)).move_to([-3.4, 0.4, 0])
        left_title = Text("what to do", font_size=32).next_to(left, UP, buff=0.6)
        left_note = Text("the graph orders the steps", font_size=22).set_color(GREY_A).next_to(left, DOWN, buff=0.45)
        r0 = 3.4
        hold_ = Rectangle(width=4.2, height=0.45).set_fill(HOLD, 1).set_stroke(BLACK, 1).move_to([r0, 0.75, 0])
        screw_ = Rectangle(width=2.6, height=0.45).set_fill(SCREW, 1).set_stroke(BLACK, 1).move_to([r0 + 0.1, 0.05, 0])
        hold_label = Text("hold tabletop", font_size=18).set_color(BLACK).move_to(hold_)
        screw_label = Text("screw leg1", font_size=18).set_color(BLACK).move_to(screw_)
        right = VGroup(hold_, screw_, hold_label, screw_label)
        right_title = Text("and when", font_size=32).next_to(right, UP, buff=0.6).align_to(left_title, UP)
        right_note = Text("action pairs and their timing", font_size=22).set_color(GREY_A).next_to(right, DOWN, buff=0.45).align_to(left_note, UP)
        plus = Tex("+", font_size=60).move_to([0.1, 0.4, 0])
        together = Text("how two agents' actions interlock", font_size=26).set_color(ROBOT).to_edge(DOWN, buff=0.9)
        self.play(FadeOut(VGroup(detail, top_bar, low_bar, fixed, text_says)), run_time=0.6)
        self.until("what to do")
        self.play(FadeIn(left_title, shift=DOWN * 0.1), FadeIn(left), run_time=0.7)
        self.until("and when")
        self.play(FadeIn(right_title, shift=DOWN * 0.1), FadeIn(right), FadeIn(plus), run_time=0.7)
        self.until("The graph orders")
        self.play(FadeIn(left_note, shift=UP * 0.1), ShowPassingFlash(left.lines.copy().set_stroke(WHITE, 4), time_width=0.6), run_time=0.9)
        self.until("the action pairs")
        self.play(FadeIn(right_note, shift=UP * 0.1), Indicate(right, color=WHITE, scale_factor=1.04), run_time=0.9)
        self.until("say how")
        self.play(FadeIn(together, shift=UP * 0.1), run_time=max(self.left() - 0.1, 0.6))

        ## Next in the series is CoCarry, where two humanoid robots carry one box. There,
        ## the question isn't the order of the steps, but how two bodies move together
        ## around a shared object.
        cards = series_cards().move_to(DOWN * 0.1)
        plan, motion, policy = cards
        for c in cards:
            c.frame.set_stroke(GREY_B, 1.5)
        plan.frame.set_stroke(WHITE, 3).set_fill(GREY_D, 0.45)
        series = Text("the series", font_size=26).set_color(GREY_B).to_edge(UP, buff=0.45)
        self.play(FadeOut(VGroup(left, left_title, left_note, right, right_title, right_note, plus, together)), run_time=0.5)
        self.play(FadeIn(cards, lag_ratio=0.1), FadeIn(series), run_time=0.9)
        self.until("where two")
        self.play(*light(plan, False), Transform(plan, dim(plan, 0.45)), *light(motion), run_time=0.7)
        self.until("carry one")
        self.play(motion.pic.animate.shift(RIGHT * 0.35), rate_func=there_and_back, run_time=1.2)
        self.until("isn't the order")
        self.play(ShowPassingFlash(plan.pic.lines.copy().set_stroke(WHITE, 4), time_width=0.6), run_time=1.0)
        self.until("how two bodies")
        self.play(motion.pic.animate.shift(LEFT * 0.35), rate_func=there_and_back, run_time=1.2)
        self.play(Rotate(motion.pic, 0.1), rate_func=there_and_back, run_time=max(self.left() - 0.1, 0.6))
        source = Text("You, Ji, Yang & Liu, From human-human collaboration to human-robot collaboration: automated generation of assembly task knowledge model (ICAC 2022)",
                      font_size=16).set_color(GREY_B)
        source.set_width(min(source.get_width(), 13.0)).to_edge(DOWN, buff=0.35)
        self.playw(FadeIn(source, shift=UP * 0.1), wait=1.5)
