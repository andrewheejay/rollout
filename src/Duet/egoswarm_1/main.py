"""Study series, video 4 of 6: EgoSwarm, part 1 (the problem, the capture rig, and turning
recordings into training data).
Liu, Chen, Li, Li & Yin, "EgoSwarm: Learning Decentralized Robot Swarm Intelligence from
Human Swarm Demonstrations", arXiv 2611.20100 (15 Nov 2026), Huazhong University of
Science and Technology. Project page: https://xitong-c.github.io/EgoSwarm_Page/

Paper text: /private/tmp/claude-501/-Users-heejay-Desktop-rollout/58fe4b2b-b78a-471d-934f-1c0bc02250e5/scratchpad/papers/x2611/plain.txt
(appendix starts at "A Hardware and Data Collection Details"; PDF: .../x2611/paper.pdf)

Each class is one clip. Each `##` line is the narration for the beat below it. The voice
sets the timing: a beat lasts at least as long as its line, and self.until("words") cues
an animation to the moment those words are spoken. `# VISUAL:` comments are the plan for
the beat; replace the `self.wait(0.1)` placeholders with the animation.

Render order: intro, decentral, hardware, sync, windows, annotate, packets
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
# Three agents A, B, C, used as accents (badges, rings, message colours)
AGENT_A = "#FF9F5A"
AGENT_B = "#6FA8FF"
AGENT_C = "#C792EA"
RADIO = "#8FD3FF"  # ultra-wideband ranges and messages
AGENT = {"A": AGENT_A, "B": AGENT_B, "C": AGENT_C}
INK = "#15191F"  # dark fill: robot bodies, the rig's band, camera panels
IR = "#F0A0A0"  # infrared cameras, markers and their rays (hardware and windows only)
TEACHER = "#F2C94C"  # the teacher that sees more, as in part 2


# ---------------------------------------------------------------- EgoSwarm drawing spec
# The same people, robots, head rig, messages, objects and timelines are drawn in parts
# 1, 2 and 3, so the three videos look like one series.


def badge(letter, radius=0.17):
    """An agent's badge: a disc in its colour with the white letter."""
    disc = Circle(radius=radius).set_fill(AGENT[letter], 1).set_stroke(BLACK, 2)
    mark = Text(letter, font_size=round(radius * 130), weight=BOLD).set_color(WHITE)
    mark.move_to(disc)
    return VGroup(disc, mark)


def head_rig(r):
    """The SwarmEgo sensing head, on a head of radius r: a dark band with one lens."""
    band = RoundedRectangle(width=2.3 * r, height=0.62 * r, corner_radius=0.25 * r)
    band.set_fill(INK, 1).set_stroke(GREY_B, 1.5)
    lens = Circle(radius=0.17 * r).set_fill(RADIO, 1).set_stroke(width=0)
    return VGroup(band, lens)


def human(letter=None, height=1.4, rig=True, color=HUMAN):
    """A person from the front: head and rounded torso in HUMAN, the head rig, a badge above.

    .head, .torso, .rig and .badge are the parts; .hand(side) is where a held thing sits
    (side -1 for the viewer's left, 1 for the right)."""
    head = Circle(radius=0.17 * height).set_fill(color, 1).set_stroke(width=0)
    torso = RoundedRectangle(width=0.62 * height, height=0.5 * height, corner_radius=0.2 * height)
    torso.set_fill(color, 1).set_stroke(width=0).next_to(head, DOWN, buff=0.05 * height)
    fig = VGroup(head, torso)
    fig.head, fig.torso = head, torso
    if rig:
        fig.rig = head_rig(0.17 * height).move_to(head).shift(UP * 0.03 * height)
        fig.add(fig.rig)
    if letter:
        fig.badge = badge(letter, 0.12 * height).next_to(head, UP, buff=0.06 * height)
        fig.add(fig.badge)
    fig.hand = lambda side=1: torso.get_center() + np.array([side * 0.4 * height, -0.06 * height, 0])
    return fig


def robot(letter=None, at=ORIGIN, scale=1.0, left=(22, -6), right=(22, -6), grip=0.7, lift=0.0):
    """A robot from the front, outlined in ROBOT on a dark fill: a wide base on two wheels, a
    lift column, a torso, the same head rig as the people, and two arms of two links, each
    with a two-finger gripper. `at` is the middle of the floor under it.

    `left` and `right` are each arm's two link angles in degrees, measured from hanging
    straight down, positive swinging away from the body (90 is straight out sideways).
    `lift` raises the torso. .hands holds a point at each gripper (viewer's left, right)."""
    s = scale
    edge = 2.2 * s

    def part(m):
        return m.set_fill(INK, 1).set_stroke(ROBOT, edge)

    wheels = VGroup(*[part(Circle(radius=0.13)).move_to([x, 0.13, 0]) for x in (-0.42, 0.42)])
    base = part(RoundedRectangle(width=1.3, height=0.3, corner_radius=0.1)).move_to([0, 0.36, 0])
    column = part(Rectangle(width=0.12, height=0.6 + lift)).move_to([0, 0.51 + (0.6 + lift) / 2, 0])
    bottom = 1.11 + lift
    torso = part(RoundedRectangle(width=0.8, height=0.58, corner_radius=0.08)).move_to([0, bottom + 0.29, 0])
    head = part(Circle(radius=0.2)).move_to([0, bottom + 0.84, 0])
    rig = head_rig(0.2).move_to(head)
    arms, hands = VGroup(), VGroup()
    for side, (a1, a2) in ((-1, left), (1, right)):
        shoulder = np.array([side * 0.36, bottom + 0.48, 0])
        d1 = np.array([side * np.sin(np.radians(a1)), -np.cos(np.radians(a1)), 0])
        elbow = shoulder + 0.5 * d1
        d2 = np.array([side * np.sin(np.radians(a2)), -np.cos(np.radians(a2)), 0])
        wrist = elbow + 0.45 * d2
        n = np.array([-d2[1], d2[0], 0])
        gap = 0.04 + 0.07 * grip
        outline = VGroup(Line(shoulder, elbow), Line(elbow, wrist)).set_stroke(ROBOT, 7.5 * s)
        core = VGroup(Line(shoulder, elbow), Line(elbow, wrist)).set_stroke(INK, 3.5 * s)
        joint = Dot(elbow, radius=0.045).set_fill(ROBOT, 1)
        palm = Line(wrist - n * (gap + 0.035), wrist + n * (gap + 0.035)).set_stroke(ROBOT, 3 * s)
        fingers = VGroup(*[Line(wrist + k * n * gap, wrist + k * n * gap + d2 * 0.14) for k in (1, -1)]).set_stroke(ROBOT, 3 * s)
        arms.add(VGroup(outline, core, joint, palm, fingers))
        hands.add(Dot(wrist + d2 * 0.09, radius=0.01).set_opacity(0))
    bot = VGroup(wheels, column, base, torso, arms, head, rig, hands)
    bot.wheels, bot.base, bot.column, bot.torso, bot.arms, bot.head, bot.rig, bot.hands = (
        wheels, base, column, torso, arms, head, rig, hands)
    if letter:
        bot.badge = badge(letter, 0.17).move_to([0, bottom + 0.84 + 0.2 + 0.1 + 0.17, 0])
        bot.add(bot.badge)
    bot.scale(s, about_point=ORIGIN).shift(at)
    return bot


def hand_of(fig, side=1):
    """Where a robot's or person's hand is now (side -1 viewer's left, 1 right)."""
    if hasattr(fig, "hands"):
        return fig.hands[0 if side < 0 else 1].get_center()
    return fig.hand(side)


def span_arrow(a, b, color=WHITE, width=2.5, tip=0.16, buff=0.0):
    """A line with a small arrowhead at each end."""
    a, b = np.array(a, dtype=float), np.array(b, dtype=float)
    d = normalize(b - a)
    a, b = a + d * buff, b - d * buff
    n = np.array([-d[1], d[0], 0])
    heads = VGroup(*[
        Polygon(end, end - k * d * tip + n * tip * 0.55, end - k * d * tip - n * tip * 0.55)
        for end, k in ((b, 1), (a, -1))
    ]).set_fill(color, 1).set_stroke(width=0)
    shaft = Line(a + d * tip * 0.8, b - d * tip * 0.8).set_stroke(color, width)
    return VGroup(shaft, heads)


def link(a, b, width=2.0, opacity=0.85):
    """A radio link: a dashed RADIO line."""
    return DashedLine(a, b, dash_length=0.1).set_stroke(RADIO, width, opacity=opacity)


def envelope(size=0.3, color=RADIO):
    """A tiny envelope: one message."""
    body = Rectangle(width=size, height=0.66 * size).set_fill(INK, 1).set_stroke(color, 1.5)
    flap = VMobject().set_points_as_corners(
        [body.get_corner(UL), body.get_center() + DOWN * 0.06 * size, body.get_corner(UR)]
    ).set_stroke(color, 1.5)
    return VGroup(body, flap)


def uwb_range(a, b, label=None, width=1.5, font_size=22):
    """An ultra-wideband range: a thin RADIO line with its distance label."""
    line = Line(a, b).set_stroke(RADIO, width)
    group = VGroup(line)
    if label:
        d = normalize(np.array(b) - np.array(a))
        n = np.array([-d[1], d[0], 0])
        if n[1] < 0:
            n = -n
        tag = Tex(label, font_size=font_size).set_color(RADIO).move_to(line.get_center() + n * 0.25)
        group.add(tag)
    return group


def garment(width=1.0, height=0.65, wobble=0.04, color=OBJ):
    """A garment: a soft, wavy quadrilateral."""
    corners = [np.array(p) for p in ([-width / 2, -height / 2, 0], [width / 2, -height / 2, 0],
                                     [width / 2, height / 2, 0], [-width / 2, height / 2, 0])]
    points = []
    for k in range(4):
        a, b = corners[k], corners[(k + 1) % 4]
        d = b - a
        n = np.array([d[1], -d[0], 0]) / np.linalg.norm(d)
        for t in np.linspace(0, 1, 7)[:-1]:
            points.append(a + t * d + n * wobble * np.sin(t * TAU))
    points.append(points[0])
    shape = VMobject().set_points_smoothly(points)
    return shape.set_stroke(color, 2.5).set_fill(color, 0.35)


def box_obj(width=1.2, height=0.7, color=OBJ):
    """A box: a rectangle, with a strip of tape."""
    body = Rectangle(width=width, height=height).set_stroke(color, 2.5).set_fill(color, 0.3)
    tape = Line(body.get_top(), body.get_top() + DOWN * 0.3 * height).set_stroke(color, 2)
    return VGroup(body, tape)


def harness(points, color=OBJ, width=9):
    """A wire harness: a thick, smooth curve through points."""
    return VMobject().set_points_smoothly([np.array(p, dtype=float) for p in points]).set_stroke(color, width)


def timeline(x0, x1, y=0.0, color=GREY_B, start=None, step=0.5, tick=0.18, width=1.5):
    """A device's or agent's timeline: a thin line with ticks every `step`, from `start`."""
    line = Line([x0, y, 0], [x1, y, 0]).set_stroke(color, width)
    first = x0 if start is None else start
    xs = [x for x in np.arange(first, x1 + 1e-6, step) if x >= x0 - 1e-6]
    ticks = VGroup(*[Line([x, y - tick / 2, 0], [x, y + tick / 2, 0]) for x in xs]).set_stroke(color, width)
    group = VGroup(line, ticks)
    group.line, group.ticks = line, ticks
    return group


# ---------------------------------------------------------------- other shared pieces


def card(text, color, font_size=24, width=None, height=0.56):
    """A rounded label in one of the colours."""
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
    columns = VGroup(
        *[VGroup(*[Dot(radius=0.05) for _ in range(k)]).arrange(DOWN, buff=0.14) for k in (4, 5, 2)]
    ).arrange(RIGHT, buff=0.38)
    columns.set_color(color).move_to(box)
    wires = VGroup(
        *[Line(a.get_center(), b.get_center()).set_stroke(color, 1, opacity=0.35)
          for first, second in zip(columns, columns[1:]) for a in first for b in second]
    )
    return VGroup(box, wires, columns)


def check(size=0.3, color=ROBOT, width=5):
    mark = VMobject().set_points_as_corners([[-0.5, 0.0, 0], [-0.15, -0.35, 0], [0.5, 0.4, 0]])
    return mark.set_stroke(color, width).scale(size)


def xmark(size=0.3, color=FAIL, width=5):
    return VGroup(Line(UL, DR), Line(UR, DL)).set_stroke(color, width).scale(size * 0.5)


def cross_out(mob, color=FAIL, width=5, pad=0.12):
    """Two red strokes across a picture."""
    lines = VGroup(
        Line(mob.get_corner(UL) + (UL * pad), mob.get_corner(DR) + (DR * pad)),
        Line(mob.get_corner(UR) + (UR * pad), mob.get_corner(DL) + (DL * pad)),
    )
    return lines.set_stroke(color, width)


def server(color=GREY_A, scale=1.0):
    """A rack server: three stacked units with status lights."""
    units = VGroup()
    for k in range(3):
        unit = RoundedRectangle(width=1.1, height=0.32, corner_radius=0.06).set_fill(INK, 1).set_stroke(color, 2)
        lights = VGroup(*[Dot(radius=0.035) for _ in range(2)]).arrange(RIGHT, buff=0.06).set_fill(color, 1)
        lights.move_to(unit.get_right() + LEFT * 0.2)
        slot = Line(LEFT * 0.3, RIGHT * 0.1).set_stroke(color, 2).move_to(unit.get_center() + LEFT * 0.18)
        units.add(VGroup(unit, lights, slot))
    units.arrange(DOWN, buff=0.06)
    return units.scale(scale)


def clock(angle=PI / 3, radius=0.3, color=GREY_A):
    face = Circle(radius=radius).set_fill(INK, 1).set_stroke(color, 2)
    hour = Line(ORIGIN, 0.5 * radius * direction(PI / 2 - angle / 12)).set_stroke(color, 2.5)
    minute = Line(ORIGIN, 0.8 * radius * direction(PI / 2 - angle)).set_stroke(color, 2)
    group = VGroup(face, hour, minute)
    hour.shift(face.get_center()), minute.shift(face.get_center())
    return group


def direction(angle):
    return np.array([np.cos(angle), np.sin(angle), 0.0])


def eye(width=1.0, color=GREY_A):
    """An eye: two arcs and a pupil."""
    top = ArcBetweenPoints(LEFT * width / 2, RIGHT * width / 2, angle=-PI / 2.2)
    bottom = ArcBetweenPoints(LEFT * width / 2, RIGHT * width / 2, angle=PI / 2.2)
    outline = VGroup(top, bottom).set_stroke(color, 3)
    pupil = Circle(radius=0.17 * width).set_fill(color, 1).set_stroke(width=0)
    return VGroup(outline, pupil)


def log_file(color, lines=5, width=1.1, height=1.4):
    """A log file: a page with a folded corner and lines of text."""
    fold = 0.25
    page = Polygon(
        [-width / 2, -height / 2, 0], [width / 2, -height / 2, 0], [width / 2, height / 2 - fold, 0],
        [width / 2 - fold, height / 2, 0], [-width / 2, height / 2, 0],
    ).set_fill(INK, 1).set_stroke(color, 2)
    rows = VGroup(*[Line(LEFT * (width / 2 - 0.15), RIGHT * (width / 2 - 0.15 - (0.25 if k % 2 else 0)))
                    for k in range(lines)]).arrange(DOWN, buff=0.16).set_stroke(color, 2, opacity=0.6)
    rows.move_to(page).shift(DOWN * 0.08)
    return VGroup(page, rows)


def signal_bars(level, total=4, color=RADIO, height=0.3):
    """Link quality as signal bars: `level` of `total` lit."""
    bars = VGroup(*[Rectangle(width=0.06, height=height * (k + 1) / total) for k in range(total)])
    bars.arrange(RIGHT, buff=0.04, aligned_edge=DOWN)
    for k, bar in enumerate(bars):
        bar.set_stroke(color, 1).set_fill(color, 1 if k < level else 0.0)
    return bars


def snowflake(radius=0.25, color=RADIO):
    spokes = VGroup()
    for k in range(6):
        d = direction(k * PI / 3 + PI / 2)
        n = direction(k * PI / 3 + PI / 2 + PI / 2)
        spokes.add(Line(ORIGIN, d * radius))
        tip = d * radius * 0.62
        spokes.add(Line(tip, tip + 0.25 * radius * (d + n)), Line(tip, tip + 0.25 * radius * (d - n)))
    return spokes.set_stroke(color, 2)


def ruler(width=1.0, color=GREY_A):
    body = Rectangle(width=width, height=0.22).set_fill(INK, 1).set_stroke(color, 2)
    marks = VGroup(*[Line(UP * 0.0, DOWN * (0.09 if k % 2 else 0.05)) for k in range(9)]).arrange(RIGHT, buff=width / 10 - 0.0)
    marks.set_stroke(color, 1.5).move_to(body.get_top(), aligned_edge=UP)
    return VGroup(body, marks).rotate(PI / 8)


def magnifier(radius=0.25, color=GREY_A):
    glass = Circle(radius=radius).set_fill(INK, 1).set_stroke(color, 3)
    handle = Line(glass.point_at_angle(-PI / 4), glass.point_at_angle(-PI / 4) + 0.35 * direction(-PI / 4)).set_stroke(color, 6)
    return VGroup(handle, glass)


def chip(label, color=GREY_A, size=0.6):
    """A microchip with pins and a label on it."""
    body = Square(side_length=size).set_fill(INK, 1).set_stroke(color, 2)
    pins = VGroup()
    for k in range(4):
        for t in np.linspace(-0.3, 0.3, 4) * size:
            pins.add(Line(ORIGIN, RIGHT * 0.09).shift(RIGHT * (size / 2)).shift(UP * t).rotate(k * PI / 2, about_point=ORIGIN))
    pins.set_stroke(color, 2)
    text = Text(label, font_size=16).set_color(color)
    if text.get_width() > size * 0.85:
        text.set_width(size * 0.85)
    return VGroup(pins, body, text)


def view_panel(width=2.6, height=1.7, color=GREY_B, label=None):
    """A camera picture: a dark frame, with an optional caption above."""
    frame = RoundedRectangle(width=width, height=height, corner_radius=0.08).set_fill(INK, 1).set_stroke(color, 2)
    group = VGroup(frame)
    group.frame = frame
    if label:
        group.label = Text(label, font_size=20).set_color(color).next_to(frame, UP, buff=0.12)
        group.add(group.label)
    return group


def travel(mob, a, b, **kwargs):
    """Move mob from a to b, fading in at the start and out at the end."""
    a, b = np.array(a, dtype=float), np.array(b, dtype=float)

    def update(m, alpha):
        m.move_to(interpolate(a, b, alpha))
        m.set_opacity(min(1.0, 5 * min(alpha, 1 - alpha)))

    return UpdateFromAlphaFunc(mob, update, **kwargs)


def chatter(scene, pairs, seconds, period=1.1, radius=0.06):
    """Little RADIO dots running along each (start, end) pair, back and forth, for about `seconds`."""
    rounds = max(int(seconds // period), 1)
    for k in range(rounds):
        dots = [Dot(radius=radius).set_fill(RADIO, 1).set_stroke(width=0) for _ in pairs]
        scene.add(*dots)
        scene.play(
            *[travel(d, *(p if k % 2 == 0 else p[::-1])) for d, p in zip(dots, pairs)],
            run_time=period, rate_func=linear,
        )
        scene.remove(*dots)


def retitle(title, new):
    """Cross-fade a title to new words. Afterwards `title` itself shows the new words."""
    old = title.copy()
    title.become(new).set_opacity(0).shift(DOWN * 0.15)
    return AnimationGroup(FadeOut(old, shift=UP * 0.15), title.animate.set_opacity(1).shift(UP * 0.15))


def spare(scene, slack=0.3, least=0.5):
    """Time left in the line, less a little, but never too short to play."""
    return max(scene.left() - slack, least)


class intro(Narrated, InteractiveScene, Scene2D):
    def construct(self):
        ## The third paper is EgoSwarm, from Huazhong University of Science and Technology,
        ## posted in November 2026. It's the most ambitious of the three, so it gets three
        ## videos.
        # VISUAL: title card "EgoSwarm: Learning Decentralized Robot Swarm Intelligence from
        # Human Swarm Demonstrations", "Liu, Chen, Li, Li, Yin · arXiv 2611.20100 · 2026";
        # "part 1 of 3".
        title = Text("EgoSwarm", font_size=72)
        subtitle = VGroup(
            Text("Learning Decentralized Robot Swarm Intelligence", font_size=32),
            Text("from Human Swarm Demonstrations", font_size=32),
        ).arrange(DOWN, buff=0.14).set_color(GREY_A)
        where = Text("Huazhong University of Science and Technology", font_size=24).set_color(GREY_B)
        who = Text("Liu, Chen, Li, Li, Yin · arXiv 2611.20100 · 2026", font_size=24).set_color(GREY_B)
        VGroup(title, subtitle, where, who).arrange(DOWN, buff=0.32).move_to(UP * 1.1)
        slots = VGroup(*[RoundedRectangle(width=1.6, height=0.52, corner_radius=0.1).set_stroke(GREY_D, 2) for _ in range(3)])
        slots.arrange(RIGHT, buff=0.25).move_to(DOWN * 2.3)
        slot_names = VGroup(*[Text(f"part {k}", font_size=22).set_color(GREY_C).move_to(s) for k, s in zip((1, 2, 3), slots)])
        self.play(Write(title), run_time=1.0)
        self.play(FadeIn(subtitle, shift=UP * 0.15), run_time=0.8)
        self.until("Huazhong")
        self.play(FadeIn(where, shift=UP * 0.15), run_time=0.7)
        self.until("posted in")
        self.play(FadeIn(who, shift=UP * 0.15), run_time=0.7)
        self.until("most ambitious")
        self.play(LaggedStart(*[FadeIn(VGroup(s, n), shift=UP * 0.15) for s, n in zip(slots, slot_names)], lag_ratio=0.25), run_time=1.0)
        self.until("three videos")
        self.play(slots[0].animate.set_stroke(WHITE, 2.5).set_fill(WHITE, 0.12), slot_names[0].animate.set_color(WHITE), run_time=0.6)

        ## The goal is a team of robots that collaborate, handing things to each other and
        ## carrying things together, with no central computer. Each robot decides for
        ## itself, from its own cameras and short messages from its neighbours.
        # VISUAL: three mobile two-armed robots (ROBOT, badges A/B/C) around a table; small
        # message pulses between them; a crossed-out central server icon.
        self.play(FadeOut(VGroup(title, subtitle, where, who, slots, slot_names), shift=UP * 0.3), run_time=0.6)
        floor_y, S = -3.3, 1.1
        xs = (-4.3, 0.0, 4.3)
        spots = [np.array([x, floor_y, 0]) for x in xs]
        bots = VGroup(*[robot(l, at=p, scale=S) for l, p in zip("ABC", spots)])
        floor = Line([-6.8, floor_y, 0], [6.8, floor_y, 0]).set_stroke(GREY_D, 2)
        self.play(ShowCreation(floor), LaggedStart(*[FadeIn(b, shift=UP * 0.2) for b in bots], lag_ratio=0.2), run_time=1.0)
        out = (70, 95)
        self.until("handing things")
        self.play(Transform(bots[0], robot("A", at=spots[0], scale=S, right=out)),
                  Transform(bots[1], robot("B", at=spots[1], scale=S, left=out)), run_time=0.7)
        cloth = garment(0.75, 0.5).move_to(hand_of(bots[0], 1))
        self.play(FadeIn(cloth, scale=0.7), run_time=0.4)
        self.play(cloth.animate.move_to(hand_of(bots[1], -1)), run_time=0.9)
        self.play(Transform(bots[0], robot("A", at=spots[0], scale=S)), run_time=0.5)
        crate = box_obj(1.25, 0.55)
        self.until("carrying things")
        self.play(Transform(bots[1], robot("B", at=spots[1], scale=S, left=out, right=out)),
                  Transform(bots[2], robot("C", at=spots[2], scale=S, left=out)), run_time=0.7)
        crate.move_to(midpoint(hand_of(bots[1], 1), hand_of(bots[2], -1)))
        self.play(FadeIn(crate, shift=UP * 0.1), run_time=0.4)
        self.play(Transform(bots[1], robot("B", at=spots[1], scale=S, left=out, right=out, lift=0.22)),
                  Transform(bots[2], robot("C", at=spots[2], scale=S, left=out, lift=0.22)),
                  crate.animate.shift(UP * 0.22 * S), cloth.animate.shift(UP * 0.22 * S), run_time=0.8)
        hub = server(scale=0.8).move_to([0, 2.6, 0])
        hub_name = Text("central computer", font_size=22).set_color(GREY_B).next_to(hub, RIGHT, buff=0.3)
        strike = cross_out(hub)
        self.until("no central")
        self.play(FadeIn(hub, shift=DOWN * 0.15), FadeIn(hub_name), run_time=0.5)
        self.play(ShowCreation(strike), run_time=0.4)
        brains = VGroup(*[network().scale(0.42).next_to(b.badge, UP, buff=0.2) for b in bots])
        brain_note = Text("each decides for itself", font_size=20).set_color(ROBOT).next_to(brains[0], UP, buff=0.15)
        self.until("decides for itself")
        self.play(FadeOut(VGroup(hub, hub_name, strike), shift=UP * 0.2),
                  LaggedStart(*[FadeIn(b, scale=0.8) for b in brains], lag_ratio=0.2), FadeIn(brain_note), run_time=0.9)
        fovs = VGroup()
        for b in bots:
            lens = b.rig[1].get_center()
            fovs.add(Polygon(lens, hand_of(b, -1) + DOWN * 0.45 + LEFT * 0.3, hand_of(b, 1) + DOWN * 0.45 + RIGHT * 0.3)
                     .set_stroke(width=0).set_fill(WHITE, 0.07))
        self.until("own cameras")
        self.play(FadeIn(fovs), *[Flash(b.rig[1].get_center(), color=RADIO, flash_radius=0.2, line_length=0.12) for b in bots], run_time=0.7)
        heads = [b.head.get_center() for b in bots]
        pairs = [(heads[0] + RIGHT * 0.4, heads[1] + LEFT * 0.4), (heads[1] + RIGHT * 0.4, heads[2] + LEFT * 0.4)]
        links = VGroup(*[link(a, b) for a, b in pairs])
        self.until("short messages")
        self.play(ShowCreation(links), run_time=0.5)
        chatter(self, pairs, spare(self), period=1.0)

        ## Robot learning has made big progress on single robots, with
        ## vision-language-action models, or VLAs: networks that take camera images and an
        ## instruction, and output motor commands.
        # VISUAL: one robot; images + "pick up the cloth" → [VLA] → action arrows.
        self.play(FadeOut(VGroup(bots, cloth, crate, brains, brain_note, fovs, links, floor)), run_time=0.6)


        def camera_picture(k):
            """What a robot's camera sees: the table, a cloth, its two grippers coming in."""
            pic = view_panel(2.1, 1.3)
            c = pic.frame.get_center()
            table_top = Line(c + LEFT * 1.0 + DOWN * 0.15, c + RIGHT * 1.0 + DOWN * 0.15).set_stroke(GREY_D, 2)
            rag = garment(0.7, 0.32, wobble=0.03).move_to(c + DOWN * 0.38 + RIGHT * (0.25 if k else -0.2))
            fingers = VGroup(
                Line(c + LEFT * 1.0 + UP * 0.6, c + LEFT * 0.45 + UP * 0.05),
                Line(c + RIGHT * 1.0 + UP * 0.6, c + RIGHT * 0.45 + UP * 0.05),
            ).set_stroke(ROBOT, 4)
            pic.add(table_top, rag, fingers)
            return pic


        one = Text("one robot", font_size=26).set_color(GREY_B).to_corner(UL, buff=0.5)
        pics = VGroup(camera_picture(0), camera_picture(1)).arrange(DOWN, buff=0.3).move_to([-5.1, 1.0, 0])
        pics_label = Text("camera images", font_size=20).set_color(GREY_A).next_to(pics, UP, buff=0.15)
        order = card("“pick up the cloth”", GREY_A, 22).move_to([-5.1, -1.7, 0])
        order_label = Text("an instruction", font_size=20).set_color(GREY_A).next_to(order, DOWN, buff=0.15)
        vla = network().move_to([-0.9, 0.0, 0])
        vla_name = Text("VLA", font_size=40).set_color(ROBOT).next_to(vla, UP, buff=0.25)
        vla_full = Text("vision-language-action model", font_size=22).set_color(GREY_A).next_to(vla, DOWN, buff=0.25)
        solo_at = np.array([4.6, -3.2, 0])
        solo = robot(at=solo_at, scale=1.3)
        feeds = VGroup(
            Arrow(pics.get_right(), vla.get_left() + UP * 0.25, buff=0.2),
            Arrow(order.get_right(), vla.get_left() + DOWN * 0.3, buff=0.2),
        ).set_color(GREY_B)
        command = Arrow(vla.get_right(), solo.torso.get_left() + LEFT * 0.75, buff=0.25).set_color(ROBOT)
        command_label = Text("motor commands", font_size=22).set_color(ROBOT).next_to(command, UP, buff=0.15)
        self.play(FadeIn(one), FadeIn(solo, shift=UP * 0.2), run_time=0.7)
        self.until("vision-language-action")
        self.play(FadeIn(vla, scale=0.9), FadeIn(vla_full), run_time=0.8)
        self.until("or VLAs")
        self.play(Write(vla_name), run_time=0.6)
        self.until("camera images")
        self.play(FadeIn(pics, lag_ratio=0.2), FadeIn(pics_label), GrowArrow(feeds[0]), run_time=0.8)
        self.until("an instruction")
        self.play(FadeIn(order, shift=RIGHT * 0.2), FadeIn(order_label), GrowArrow(feeds[1]), run_time=0.7)
        self.until("output motor")
        self.play(GrowArrow(command), FadeIn(command_label), run_time=0.6)
        poses = [dict(right=(40, 75), left=(30, 10)), dict(right=(55, 100), left=(45, 60)), dict()]
        step = max((self.left() - 0.1) / len(poses), 0.4)
        for pose in poses:
            self.play(Transform(solo, robot(at=solo_at, scale=1.3, **pose)),
                      ShowPassingFlash(command.copy().set_stroke(WHITE, 6), time_width=0.6), run_time=step)

        ## Those models learn from demonstrations, usually a person teleoperating one robot.
        ## For a team, you'd need people teleoperating several robots at once, in sync, with
        ## all the hardware set up again in each new place. That doesn't scale.
        # VISUAL: one operator with a robot (fine); then three operators, three robots,
        # cables, a clock, and a "new location" sign: scaling arrow crossed out.
        self.play(FadeOut(VGroup(pics, pics_label, order, order_label, vla, vla_name, vla_full, feeds, command, command_label, solo, one)), run_time=0.6)
        ground = -1.0


        def teleop_pair(x, height=1.0, scale=0.62, gap=1.15):
            """A person at a small controller, wired to the robot they drive."""
            op = human(height=height, rig=False).move_to([x, ground, 0], aligned_edge=DOWN)
            pad = RoundedRectangle(width=0.34 * height / 1.0, height=0.2, corner_radius=0.05).set_fill(INK, 1).set_stroke(GREY_A, 2)
            pad.move_to(op.hand(1) + RIGHT * 0.12 * height)
            bot = robot(at=[x + gap, ground, 0], scale=scale)
            a = pad.get_bottom()
            b = bot.base.get_left()
            wire = VMobject().set_points_smoothly([a, a + DOWN * 0.35 + RIGHT * 0.1, b + LEFT * 0.25 + DOWN * 0.1, b]).set_stroke(GREY_B, 2)
            return VGroup(op, pad, wire, bot)


        single = teleop_pair(-5.7, height=1.3, scale=0.85, gap=1.7)
        single_head = Text("one robot", font_size=24).set_color(GREY_B).move_to([-4.85, 2.9, 0])
        ok = check(0.45).move_to([-4.85, 1.9, 0])
        divider = DashedLine([-2.9, 3.2, 0], [-2.9, -1.4, 0], dash_length=0.1).set_stroke(GREY_D, 1.5)
        team = VGroup(*[teleop_pair(x) for x in (-1.6, 1.0, 3.6)])
        team_head = Text("a team", font_size=24).set_color(GREY_B).move_to([2.25, 2.9, 0])
        sync_clock = clock(angle=PI * 0.6, radius=0.32).move_to([0.2, 1.75, 0])
        sync_label = Text("in sync", font_size=20).set_color(GREY_A).next_to(sync_clock, RIGHT, buff=0.15)
        sync_lines = VGroup(*[DashedLine(sync_clock.get_bottom(), pair[0].head.get_top() + UP * 0.05, dash_length=0.07) for pair in team]).set_stroke(GREY_C, 1.2)
        post = Line([5.9, -0.9, 0], [5.9, 1.4, 0]).set_stroke(GREY_B, 3)
        board = Polygon([5.25, 1.15, 0], [6.45, 1.15, 0], [6.75, 1.5, 0], [6.45, 1.85, 0], [5.25, 1.85, 0]).set_fill(INK, 1).set_stroke(GREY_A, 2)
        sign_text = VGroup(Text("new", font_size=16), Text("location", font_size=16)).arrange(DOWN, buff=0.04).move_to(board).shift(LEFT * 0.12)
        sign = VGroup(post, board, sign_text)
        again = Text("set everything up again", font_size=18).set_color(GREY_A).next_to(board, UP, buff=0.15).set_x(5.4)
        grow = Arrow([-6.2, -2.4, 0], [6.2, -2.4, 0], buff=0, thickness=0.06).set_color(GREY_B)
        grow_label = Text("more robots, more places", font_size=22).set_color(GREY_A).next_to(grow, UP, buff=0.12)
        nope = Text("doesn't scale", font_size=30).set_color(FAIL).next_to(grow, DOWN, buff=0.3)
        grow_x = xmark(0.9, width=7).move_to(grow.get_center() + UP * 0.1)
        self.play(FadeIn(single_head), FadeIn(single, lag_ratio=0.1), run_time=0.9)
        self.until("one robot")
        self.play(ShowCreation(ok), run_time=0.5)
        self.until("For a team")
        self.play(ShowCreation(divider), FadeIn(team_head), LaggedStart(*[FadeIn(p, shift=UP * 0.15) for p in team], lag_ratio=0.25), run_time=1.2)
        self.until("in sync")
        self.play(FadeIn(sync_clock, scale=0.8), FadeIn(sync_label), ShowCreation(sync_lines), run_time=0.6)
        self.play(Rotate(sync_clock[2], -PI, about_point=sync_clock[0].get_center()), run_time=0.8)
        self.until("each new place")
        self.play(FadeIn(sign, shift=UP * 0.2), FadeIn(again), run_time=0.7)
        self.until("doesn't scale")
        self.play(GrowArrow(grow), FadeIn(grow_label), run_time=0.6)
        self.play(ShowCreation(grow_x), FadeIn(nope, shift=UP * 0.1), run_time=0.6)

        ## People, though, collaborate all the time. EgoSwarm records groups of people
        ## working together, each wearing a head-mounted sensor rig, with no robots in the
        ## room. The paper calls these human swarm demonstrations.
        # VISUAL: three people (HUMAN, badges A/B/C) with head rigs, passing a garment.
        self.play(FadeOut(VGroup(single, single_head, ok, divider, team, team_head, sync_clock, sync_label, sync_lines, sign, again, grow, grow_label, nope, grow_x)), run_time=0.6)
        crowd = VGroup(*[human(l, height=2.0) for l in "ABC"])
        for fig, x in zip(crowd, (-4.2, 0.0, 4.2)):
            fig.move_to([x, -3.0, 0], aligned_edge=DOWN)
        self.play(LaggedStart(*[FadeIn(f, shift=UP * 0.2) for f in crowd], lag_ratio=0.2), run_time=1.0)
        cloth = garment(0.9, 0.6).move_to(crowd[0].hand(1))
        self.until("working together")
        self.play(FadeIn(cloth, scale=0.7), run_time=0.4)
        self.play(cloth.animate(path_arc=-0.5).move_to(crowd[1].hand(-1)), run_time=1.0)
        rig_note = Text("head-mounted sensor rig", font_size=22).set_color(GREY_A).move_to([-1.6, 1.9, 0])
        rig_arrow = Arrow(rig_note.get_left() + LEFT * 0.05, crowd[0].rig.get_right() + RIGHT * 0.05, buff=0.1).set_color(GREY_A)
        self.until("head-mounted")
        self.play(FadeIn(rig_note), GrowArrow(rig_arrow), *[Indicate(f.rig, color=RADIO, scale_factor=1.25) for f in crowd], run_time=0.9)
        no_bot = robot(scale=0.5).move_to([5.4, 2.4, 0])
        no_bot_x = cross_out(no_bot, width=4)
        no_bot_label = Text("no robots in the room", font_size=20).set_color(GREY_A).next_to(no_bot, DOWN, buff=0.15)
        self.until("no robots")
        self.play(FadeIn(no_bot), FadeIn(no_bot_label), run_time=0.4)
        self.play(ShowCreation(no_bot_x), cloth.animate.move_to(crowd[1].hand(1)), run_time=0.5)
        name = Text("human swarm demonstrations", font_size=40).set_color(HUMAN).move_to(UP * 3.1)
        self.until("human swarm")
        self.play(Write(name), FadeOut(VGroup(rig_note, rig_arrow)), run_time=0.9)
        self.play(cloth.animate(path_arc=-0.5).move_to(crowd[2].hand(-1)), run_time=max(self.left() - 0.2, 0.8))

        ## There are two catches. First, what matters for teamwork happens between people:
        ## who's holding the object, and whether the partner is ready. That information is
        ## spread across different people's recordings, and has to be reconstructed.
        # VISUAL: each person's camera view as a separate panel, each seeing only part of
        # the handover; the relation (an arrow between A's hand and B's hand) lives in no
        # single panel.
        self.play(FadeOut(VGroup(name, no_bot, no_bot_x, no_bot_label)),
                  *[f.animate.scale(0.6).move_to([x, -3.5, 0], aligned_edge=DOWN) for f, x in zip(crowd, (-4.4, 0.0, 4.4))],
                  run_time=0.8)
        cloth.generate_target()
        cloth.target.scale(0.7).move_to(midpoint(crowd[0].hand(1), crowd[1].hand(-1)) + LEFT * 0.9)
        self.play(MoveToTarget(cloth), run_time=0.5)
        hand_a, hand_b = cloth.get_center(), crowd[1].hand(-1) + LEFT * 0.1
        relation = span_arrow(hand_a + RIGHT * 0.45, hand_b, WHITE, 3, tip=0.24, buff=0.05)
        q1 = Text("who's holding it?", font_size=22).next_to(relation, UP, buff=0.55).shift(LEFT * 0.3)
        q2 = Text("is B ready?", font_size=22).next_to(q1, DOWN, buff=0.1)
        self.until("between people")
        self.play(GrowFromCenter(relation), run_time=0.6)
        self.until("who's holding")
        self.play(FadeIn(q1, shift=UP * 0.1), run_time=0.5)
        self.until("whether the partner")
        self.play(FadeIn(q2, shift=UP * 0.1), run_time=0.5)


        def own_view(letter, at):
            """What one person's camera sees of the handover."""
            pic = view_panel(3.8, 2.3, AGENT[letter], f"{letter}'s view")
            pic.move_to(at)
            c = pic.frame.get_center()
            hands = VGroup(*[RoundedRectangle(width=0.42, height=0.75, corner_radius=0.18).set_fill(HUMAN, 1).set_stroke(width=0) for _ in range(2)])
            if letter == "A":
                hands[0].move_to(c + LEFT * 0.75 + DOWN * 0.72).rotate(-0.35)
                hands[1].move_to(c + RIGHT * 0.35 + DOWN * 0.72).rotate(0.35)
                held = garment(2.4, 0.9).move_to(c + RIGHT * 0.62 + DOWN * 0.1)
                pic.add(held, hands)
            elif letter == "B":
                hands[0].move_to(c + LEFT * 0.35 + DOWN * 0.7).rotate(-0.5)
                hands[1].move_to(c + RIGHT * 0.55 + DOWN * 0.72).rotate(0.3)
                edge = garment(1.0, 0.85).move_to(c + LEFT * 1.35 + UP * 0.05)
                pic.add(edge, hands)
            else:
                far = human(height=0.85, rig=True).move_to(c + RIGHT * 0.7 + DOWN * 0.3)
                piece = garment(0.6, 0.35, wobble=0.03).move_to(c + LEFT * 1.55 + DOWN * 0.28)
                pic.add(piece, far)
            return pic


        views = VGroup(*[own_view(l, [x, 1.3, 0]) for l, x in zip("ABC", (-4.45, 0.0, 4.45))])
        nowhere = Text("in no single recording", font_size=22).set_color(GREY_A).move_to([0, -0.35, 0])
        self.until("spread across")
        self.play(LaggedStart(*[FadeIn(v, shift=DOWN * 0.15) for v in views], lag_ratio=0.25), run_time=1.2)
        self.play(FadeIn(nowhere), run_time=0.5)
        rebuild = Text("has to be reconstructed", font_size=24).set_color(HUMAN).next_to(nowhere, DOWN, buff=0.12)
        self.until("reconstructed")
        self.play(FadeIn(rebuild, shift=UP * 0.1), ShowPassingFlash(relation.copy().set_stroke(HUMAN, 6), time_width=0.5), run_time=0.8)

        ## Second, offline, you can merge everyone's recordings into one global view. But a
        ## deployed robot never has that view. It has its own sensors, its own history, and
        ## a few messages.
        # VISUAL: panels merge into a god's-eye view (offline); then that view is crossed
        # out for a robot, which keeps only its own panel plus small message envelopes.
        merged = view_panel(5.6, 3.3, GREY_A, "offline: everyone's recordings, merged").move_to([0, 1.0, 0])
        mc = merged.frame.get_center()
        spots = {"A": mc + np.array([-1.6, -0.5, 0]), "B": mc + np.array([0.5, -0.6, 0]), "C": mc + np.array([1.8, 0.7, 0])}
        discs = VGroup(*[badge(l, 0.24).move_to(spots[l]) for l in "ABC"])
        top_cloth = garment(0.55, 0.38, wobble=0.03).move_to(midpoint(spots["A"], spots["B"]) + UP * 0.1)
        top_links = VGroup(
            Line(spots["A"], spots["B"], buff=0.3), Line(spots["B"], spots["C"], buff=0.3), Line(spots["A"], spots["C"], buff=0.3),
        ).set_stroke(WHITE, 2, opacity=0.6)
        god = VGroup(top_links, top_cloth, discs)
        self.until("merge everyone's")
        self.play(FadeOut(VGroup(q1, q2, nowhere, rebuild)), ReplacementTransform(views, merged), run_time=1.0)
        self.play(FadeIn(god, lag_ratio=0.15), run_time=0.8)
        deployed = robot("A", at=[-5.2, -3.5, 0], scale=1.0)
        self.until("But a deployed")
        self.play(FadeOut(VGroup(crowd, cloth, relation)), FadeIn(deployed, shift=UP * 0.2), run_time=0.7)
        banned = cross_out(merged.frame, width=6)
        banned_label = Text("never available to a deployed robot", font_size=22).set_color(FAIL).next_to(merged.frame, DOWN, buff=0.2)
        self.until("never has")
        self.play(ShowCreation(banned), FadeIn(banned_label), run_time=0.7)
        mine = view_panel(1.7, 1.05, ROBOT).move_to([-2.4, -2.2, 0])
        mine.add(garment(0.55, 0.3, wobble=0.03).move_to(mine.frame.get_center() + DOWN * 0.15))
        mine_label = Text("its own sensors", font_size=20).set_color(ROBOT).next_to(mine, DOWN, buff=0.15)
        past = timeline(-0.8, 2.0, y=-2.2, color=ROBOT, step=0.25)
        now_mark = Line([2.0, -2.5, 0], [2.0, -1.9, 0]).set_stroke(WHITE, 3)
        past_label = Text("its own history", font_size=20).set_color(ROBOT).next_to(past, DOWN, buff=0.3)
        mail = VGroup(envelope(0.42), envelope(0.42)).arrange(RIGHT, buff=0.2).move_to([4.1, -2.2, 0])
        mail_label = Text("a few messages", font_size=20).set_color(RADIO).next_to(mail, DOWN, buff=0.22)
        self.play(FadeOut(banned_label), merged.animate.set_opacity(0.35), god.animate.set_opacity(0.35), banned.animate.set_stroke(opacity=0.5), run_time=0.5)
        self.until("own sensors")
        self.play(FadeIn(mine, shift=RIGHT * 0.2), FadeIn(mine_label), run_time=0.6)
        self.until("own history")
        self.play(ShowCreation(past), FadeIn(now_mark), FadeIn(past_label), run_time=0.7)
        self.until("a few messages")
        self.play(LaggedStart(*[FadeIn(m, shift=LEFT * 0.6) for m in mail], lag_ratio=0.3), FadeIn(mail_label), run_time=0.8)

        ## Training on information a robot won't have at deployment teaches it to rely on
        ## something that won't be there.
        # VISUAL: training (global view → policy) vs deployment (local view → same policy,
        # with a gap where the global input was).
        self.play(FadeOut(VGroup(merged, god, banned, deployed, mine, mine_label, past, now_mark, past_label, mail, mail_label)), run_time=0.6)
        rows_y = (1.5, -1.5)
        heads = VGroup(Text("training", font_size=26), Text("deployment", font_size=26)).set_color(GREY_A)
        for h, y in zip(heads, rows_y):
            h.move_to([-5.6, y, 0])


        def global_icon():
            frame = RoundedRectangle(width=2.0, height=1.3, corner_radius=0.08).set_fill(INK, 1).set_stroke(GREY_A, 2)
            dots = VGroup(*[badge(l, 0.13) for l in "ABC"]).arrange(RIGHT, buff=0.35).move_to(frame)
            dots[2].shift(UP * 0.3)
            return VGroup(frame, dots)


        full = global_icon().move_to([-2.9, rows_y[0], 0])
        full_label = Text("global view", font_size=18).set_color(GREY_A).next_to(full, UP, buff=0.12)
        policies = VGroup(*[network().scale(0.7).move_to([1.6, y, 0]) for y in rows_y])
        policy_label = Text("policy", font_size=20).set_color(ROBOT).next_to(policies[0], UP, buff=0.12)
        same_label = Text("same policy", font_size=20).set_color(ROBOT).next_to(policies[1], UP, buff=0.12)
        gap = RoundedRectangle(width=2.0, height=1.3, corner_radius=0.08).set_stroke(FAIL, 2).move_to([-2.9, rows_y[1], 0])
        gap = DashedVMobject(gap, num_dashes=40)
        gap_mark = Text("?", font_size=48).set_color(FAIL).move_to(gap)
        local = view_panel(1.1, 0.75, ROBOT).move_to([-0.95, rows_y[1] - 0.15, 0])
        local_label = Text("local view", font_size=18).set_color(ROBOT).next_to(local, DOWN, buff=0.12)
        arrows = VGroup(
            Arrow(full.get_right(), policies[0].get_left(), buff=0.2),
            Arrow(local.get_right(), policies[1].get_left(), buff=0.2),
            Arrow(gap.get_right() + UP * 0.35, policies[1].get_left() + UP * 0.3, buff=0.2).set_color(FAIL),
        ).set_color(GREY_B)
        arrows[2].set_color(FAIL)
        moves = VGroup(*[Arrow(p.get_right(), p.get_right() + RIGHT * 1.3, buff=0.2).set_color(ROBOT) for p in policies])
        moves_labels = VGroup(*[Text("actions", font_size=18).set_color(ROBOT).next_to(m, RIGHT, buff=0.1) for m in moves])
        rely = Text("it learned to rely on something that isn't there", font_size=24).set_color(FAIL).move_to([0, -3.3, 0])
        self.play(FadeIn(heads[0]), FadeIn(full), FadeIn(full_label), GrowArrow(arrows[0]), FadeIn(policies[0]), FadeIn(policy_label), GrowArrow(moves[0]), FadeIn(moves_labels[0]), run_time=1.0)
        self.until("at deployment")
        self.play(FadeIn(heads[1]), FadeIn(local), FadeIn(local_label), GrowArrow(arrows[1]), FadeIn(policies[1]), FadeIn(same_label), GrowArrow(moves[1]), FadeIn(moves_labels[1]), run_time=0.9)
        self.play(ShowCreation(gap), FadeIn(gap_mark), GrowArrow(arrows[2]), run_time=0.7)
        self.until("rely on")
        self.play(FadeIn(rely, shift=UP * 0.1), Indicate(gap_mark, color=FAIL, scale_factor=1.3), run_time=0.8)

        ## So the challenge is to recover the relations between agents from distributed
        ## recordings, and turn them into training signals that only use what a robot can
        ## actually know when it acts.
        # VISUAL: "distributed recordings → relations → local supervision".
        self.play(FadeOut(VGroup(heads, full, full_label, policies, policy_label, same_label, gap, gap_mark, local, local_label, arrows, moves, moves_labels, rely)), run_time=0.6)
        steps = VGroup(
            card("distributed recordings", HUMAN, 26, height=0.7),
            card("relations between agents", WHITE, 26, height=0.7),
            card("local supervision", ROBOT, 26, height=0.7),
        ).arrange(RIGHT, buff=1.0).move_to(UP * 0.2)
        joins = VGroup(*[Arrow(a.get_right(), b.get_left(), buff=0.15).set_color(GREY_B) for a, b in zip(steps, steps[1:])])
        icons = VGroup(
            VGroup(*[view_panel(0.7, 0.45, AGENT[l]) for l in "ABC"]).arrange(RIGHT, buff=0.12),
            VGroup(badge("A", 0.17), badge("B", 0.17)).arrange(RIGHT, buff=1.4),
            robot(scale=0.55),
        )
        for icon, step in zip(icons, steps):
            icon.next_to(step, UP, buff=0.35)
        pair_arrow = span_arrow(icons[1][0].get_right(), icons[1][1].get_left(), WHITE, 2.5, tip=0.16, buff=0.1)
        icons[1].add(pair_arrow)
        only = Text("using only what a robot can know when it acts", font_size=22).set_color(ROBOT).next_to(steps[2], DOWN, buff=0.35)
        only.set_x(min(only.get_x(), 6.6 - only.get_width() / 2))
        self.until("recover the relations")
        self.play(FadeIn(steps[1], shift=UP * 0.15), FadeIn(icons[1]), run_time=0.7)
        self.until("from distributed")
        self.play(FadeIn(steps[0], shift=RIGHT * 0.2), FadeIn(icons[0], lag_ratio=0.2), GrowArrow(joins[0]), run_time=0.8)
        self.until("training signals")
        self.play(GrowArrow(joins[1]), FadeIn(steps[2], shift=RIGHT * 0.2), FadeIn(icons[2]), run_time=0.8)
        self.until("only use")
        self.play(FadeIn(only, shift=UP * 0.1), run_time=0.7)
        self.play(ShowPassingFlash(Underline(only).set_stroke(ROBOT, 4), time_width=0.6), run_time=max(self.left() - 0.2, 0.6))

        ## The system has three parts. EgoSwarm Capture, for recording. Interaction packets
        ## and tokens, for turning recordings into training data. And SwarmVLA, the robot
        ## policy. This video covers the first two.
        # VISUAL: three blocks: EgoSwarm Capture → SIP / SIT → SwarmVLA; the first two lit.
        self.play(FadeOut(VGroup(steps, joins, icons, only)), run_time=0.6)
        blocks = VGroup()
        for name, sub, color in (("EgoSwarm Capture", "recording", HUMAN), ("SIP / SIT", "interaction packets and tokens", WHITE), ("SwarmVLA", "the robot policy", ROBOT)):
            box = RoundedRectangle(width=3.7, height=1.7, corner_radius=0.15).set_stroke(color, 2).set_fill(color, 0.1)
            words = VGroup(Text(name, font_size=30), Text(sub, font_size=20).set_color(GREY_A)).arrange(DOWN, buff=0.18).move_to(box)
            blocks.add(VGroup(box, words))
        blocks.arrange(RIGHT, buff=0.75).move_to(UP * 0.5)
        flows = VGroup(*[Arrow(a.get_right(), b.get_left(), buff=0.1).set_color(GREY_B) for a, b in zip(blocks, blocks[1:])])
        self.until("three parts")
        self.play(FadeIn(Text("the system", font_size=24).set_color(GREY_B).move_to(UP * 2.6)), run_time=0.4)
        self.until("EgoSwarm Capture")
        self.play(FadeIn(blocks[0], shift=UP * 0.15), run_time=0.6)
        self.until("Interaction packets")
        self.play(GrowArrow(flows[0]), FadeIn(blocks[1], shift=UP * 0.15), run_time=0.6)
        self.until("And SwarmVLA")
        self.play(GrowArrow(flows[1]), FadeIn(blocks[2], shift=UP * 0.15), run_time=0.6)
        brace = Brace(VGroup(blocks[0], blocks[1]), DOWN, buff=0.25).set_color(WHITE)
        brace_label = Text("this video", font_size=26).next_to(brace, DOWN, buff=0.15)
        later = Text("next video", font_size=22).set_color(GREY_B).next_to(blocks[2], DOWN, buff=0.5)
        self.until("This video")
        self.play(GrowFromCenter(brace), FadeIn(brace_label), blocks[2].animate.set_opacity(0.35), flows[1].animate.set_opacity(0.35), FadeIn(later), run_time=0.8)


class decentral(Narrated, InteractiveScene, Scene2D):
    def construct(self):
        ## First, some background on decentralized teams. A centralized controller sees
        ## everything and commands every robot. That's simple, but it needs global
        ## information, and a link to every robot, and it fails if those links fail.
        # VISUAL: a hub with links to three robots; one link breaks and all robots freeze.
        xs = (-4.2, 0.0, 4.2)
        fy, S = -3.4, 0.95
        spots = [np.array([x, fy, 0]) for x in xs]
        bots = VGroup(*[robot(l, at=p, scale=S) for l, p in zip("ABC", spots)])
        hub = server(scale=0.9).move_to([0, 2.35, 0])
        hub_name = Text("centralized controller", font_size=24).next_to(hub, UP, buff=0.2)
        wires = VGroup(*[Line(hub.get_bottom(), b.badge.get_top() + UP * 0.12) for b in bots]).set_stroke(GREY_B, 2)
        self.play(FadeIn(hub, shift=DOWN * 0.15), FadeIn(hub_name), LaggedStart(*[FadeIn(b, shift=UP * 0.15) for b in bots], lag_ratio=0.2), run_time=1.0)
        sight = eye(0.75, GREY_A).next_to(hub, RIGHT, buff=0.35)
        sight_label = Text("sees everything", font_size=20).set_color(GREY_A).next_to(sight, RIGHT, buff=0.2)
        self.until("sees everything")
        self.play(ShowCreation(wires), FadeIn(sight, scale=0.8), FadeIn(sight_label), run_time=0.7)


        def along(wire_list, up=False, color=WHITE):
            dots = [Dot(radius=0.07).set_fill(color, 1) for _ in wire_list]
            self.add(*dots)
            ends = [(w.get_end(), w.get_start()) if up else (w.get_start(), w.get_end()) for w in wire_list]
            self.play(*[travel(d, a, b) for d, (a, b) in zip(dots, ends)], run_time=0.9, rate_func=linear)
            self.remove(*dots)


        self.until("commands every")
        along(wires)
        along(wires)
        info = Text("global information", font_size=20).set_color(GREY_A).move_to([-2.9, 1.5, 0])
        self.until("global information")
        self.play(FadeIn(info), run_time=0.3)
        along(wires, up=True, color=GREY_A)
        self.until("a link to every")
        self.play(*[ShowPassingFlash(w.copy().set_stroke(WHITE, 5), time_width=0.5) for w in wires], run_time=0.8)
        cut = wires[2]
        half_a = Line(cut.get_start(), interpolate(cut.get_start(), cut.get_end(), 0.45)).set_stroke(FAIL, 2)
        half_b = Line(interpolate(cut.get_start(), cut.get_end(), 0.6), cut.get_end()).set_stroke(FAIL, 2)
        spark = xmark(0.3).move_to(interpolate(cut.get_start(), cut.get_end(), 0.525))
        pauses = VGroup()
        for b in bots:
            bars = VGroup(*[Rectangle(width=0.09, height=0.32).set_fill(FAIL, 1).set_stroke(width=0) for _ in range(2)]).arrange(RIGHT, buff=0.09)
            pauses.add(bars.move_to(b.torso))
        bright = bots.copy()
        self.until("it fails if")
        self.play(ReplacementTransform(cut, VGroup(half_a, half_b)), FadeIn(spark, scale=1.5), run_time=0.5)
        self.play(Transform(bots, dim(bots, 0.35)), FadeIn(pauses), hub.animate.set_color(FAIL), run_time=0.7)

        ## A decentralized team runs one policy on each robot. Each acts on local
        ## information. That scales, and it's robust, but each robot has to infer what the
        ## others are doing.
        # VISUAL: three robots each with its own small policy box and local field of view;
        # thought bubbles "is B ready?".
        self.play(FadeOut(VGroup(hub, hub_name, wires[:2], half_a, half_b, spark, sight, sight_label, info, pauses)), Transform(bots, bright), run_time=0.7)
        own = VGroup(*[card("policy", ROBOT, 18, height=0.4).next_to(b.badge, UP, buff=0.18) for b in bots])
        bubbles = VGroup(*[Circle(radius=1.35).move_to(b.torso.get_center() + DOWN * 0.15).set_stroke(ROBOT, 1.5, opacity=0.5).set_fill(ROBOT, 0.06) for b in bots])
        self.until("one policy")
        self.play(LaggedStart(*[FadeIn(o, shift=DOWN * 0.1) for o in own], lag_ratio=0.2), run_time=0.8)
        self.until("local information")
        self.play(LaggedStart(*[GrowFromCenter(c) for c in bubbles], lag_ratio=0.15), run_time=0.8)
        perks = VGroup(card("scales", ROBOT, 22), card("robust", ROBOT, 22)).arrange(RIGHT, buff=0.3).move_to(UP * 3.0)
        self.until("That scales")
        self.play(FadeIn(perks[0], shift=UP * 0.1), run_time=0.4)
        self.until("robust")
        self.play(FadeIn(perks[1], shift=UP * 0.1), run_time=0.4)


        def thought(text, tail_to, at):
            words = Text(text, font_size=20)
            cloud = RoundedRectangle(width=words.get_width() + 0.4, height=0.55, corner_radius=0.25).set_fill(INK, 1).set_stroke(GREY_A, 1.5)
            words.move_to(cloud)
            group = VGroup(cloud, words).move_to(at)
            start = group.get_bottom()
            puffs = VGroup(*[Circle(radius=r).set_fill(INK, 1).set_stroke(GREY_A, 1.5).move_to(interpolate(start, tail_to, t))
                             for r, t in ((0.07, 0.35), (0.045, 0.7))])
            return VGroup(puffs, group)


        think = VGroup(
            thought("is B ready?", own[0].get_top() + UP * 0.05, [-3.2, 1.35, 0]),
            thought("where is C going?", own[1].get_top() + UP * 0.05, [1.3, 1.35, 0]),
        )
        self.until("has to infer")
        self.play(FadeIn(think[0], shift=UP * 0.1), run_time=0.5)
        self.play(FadeIn(think[1], shift=UP * 0.1), run_time=0.5)

        ## The standard compromise in multi-agent learning is centralized training with
        ## decentralized execution, or C T D E. Use all the information you have while
        ## training, but produce policies that need only local information to run.
        # VISUAL: left half "training: everything visible"; right half "execution: local
        # only"; label CTDE.
        self.play(FadeOut(VGroup(bots, own, bubbles, perks, think)), run_time=0.6)
        ctde = Text("CTDE", font_size=52).move_to(UP * 3.05)
        ctde_full = Text("centralized training, decentralized execution", font_size=24).set_color(GREY_A).next_to(ctde, DOWN, buff=0.15)
        divider = DashedLine([0, 1.7, 0], [0, -3.4, 0], dash_length=0.1).set_stroke(GREY_D, 1.5)
        left_head = Text("training: everything visible", font_size=24).set_color(TEACHER).move_to([-3.5, 1.3, 0])
        right_head = Text("execution: local only", font_size=24).set_color(ROBOT).move_to([3.5, 1.3, 0])
        minis_l = VGroup(*[robot(l, at=[x, -3.2, 0], scale=0.6) for l, x in zip("ABC", (-5.3, -3.5, -1.7))])
        minis_r = VGroup(*[robot(l, at=[x, -3.2, 0], scale=0.6) for l, x in zip("ABC", (1.7, 3.5, 5.3))])
        big_eye = eye(1.3, TEACHER).move_to([-3.5, 0.15, 0])
        rays = VGroup(*[DashedLine(big_eye.get_bottom(), m.badge.get_top() + UP * 0.05, dash_length=0.08) for m in minis_l]).set_stroke(TEACHER, 1.5)
        little = VGroup(*[eye(0.42, ROBOT).next_to(m.badge, UP, buff=0.15) for m in minis_r])
        rings = VGroup(*[Circle(radius=0.85).move_to(m.torso.get_center() + DOWN * 0.05).set_stroke(ROBOT, 1.2, opacity=0.5).set_fill(ROBOT, 0.06) for m in minis_r])
        compromise = Text("the standard compromise in multi-agent learning", font_size=24).set_color(GREY_A).move_to(UP * 2.4)
        self.play(ShowCreation(divider), FadeIn(minis_l, lag_ratio=0.1), FadeIn(minis_r, lag_ratio=0.1), FadeIn(compromise), run_time=0.9)
        self.until("centralized training")
        self.play(Write(ctde), FadeIn(ctde_full), FadeOut(compromise), run_time=0.9)
        self.until("Use all")
        self.play(FadeIn(left_head), FadeIn(big_eye, scale=0.8), ShowCreation(rays), run_time=0.8)
        self.until("produce policies")
        self.play(FadeIn(right_head), LaggedStart(*[FadeIn(e, scale=0.8) for e in little], lag_ratio=0.2), LaggedStart(*[GrowFromCenter(r) for r in rings], lag_ratio=0.2), run_time=0.9)
        self.play(*[Indicate(e, color=ROBOT, scale_factor=1.2) for e in little], run_time=max(self.left() - 0.3, 0.6))

        ## EgoSwarm follows this pattern, with a teacher that sees more, and a student that
        ## sees only what a robot would.
        # VISUAL: teacher (large eye icon) and student (small eye) with an arrow "distill".
        teacher = eye(2.3, TEACHER).move_to([-3.6, -0.6, 0])
        student = eye(0.9, ROBOT).move_to([3.6, -0.6, 0])
        teacher_label = VGroup(Text("teacher", font_size=30).set_color(TEACHER), Text("sees more", font_size=22).set_color(GREY_A)).arrange(DOWN, buff=0.12).next_to(teacher, DOWN, buff=0.45)
        student_label = VGroup(Text("student", font_size=30).set_color(ROBOT), Text("sees only what a robot would", font_size=22).set_color(GREY_A)).arrange(DOWN, buff=0.12).next_to(student, DOWN, buff=0.45)
        distill = Arrow(teacher.get_right() + RIGHT * 0.3, student.get_left() + LEFT * 0.3, buff=0.1).set_color(GREY_A)
        distill_label = Text("distill", font_size=24).next_to(distill, UP, buff=0.15)
        self.until("follows this pattern")
        self.play(FadeOut(VGroup(minis_l, minis_r, rays, rings, divider, left_head, right_head)),
                  ReplacementTransform(big_eye, teacher), ReplacementTransform(little, student), run_time=0.9)
        self.until("with a teacher")
        self.play(FadeIn(teacher_label, shift=UP * 0.1), run_time=0.5)
        self.until("and a student")
        self.play(FadeIn(student_label, shift=UP * 0.1), GrowArrow(distill), FadeIn(distill_label), run_time=0.7)
        self.play(ShowPassingFlash(distill.copy().set_stroke(WHITE, 6), time_width=0.6), run_time=max(self.left() - 0.2, 0.6))


class hardware(Narrated, InteractiveScene, Scene2D):
    def construct(self):
        ## Now the hardware. Each person wears a SwarmEgo sensing head, with six cameras.
        ## Four are colour cameras, which record the hands, partners and shared objects, and
        ## also track the head's own motion.
        # VISUAL: a stylized head rig (front view) with four colour-camera lenses labelled
        # "RGB × 4: hands, partners, objects; visual-inertial tracking".
        wearer = human("A", height=1.6).move_to([-5.7, 1.1, 0])
        band_c = np.array([1.0, 1.7, 0])
        band = RoundedRectangle(width=7.6, height=1.5, corner_radius=0.45).set_fill(INK, 1).set_stroke(GREY_B, 3).move_to(band_c)
        title = Text("SwarmEgo sensing head", font_size=30).move_to([1.0, 3.15, 0])


        def rgb_lens():
            return VGroup(
                Circle(radius=0.34).set_fill("#0B0E12", 1).set_stroke(GREY_A, 3),
                Circle(radius=0.17).set_fill("#2A3440", 1).set_stroke(width=0),
                Dot(radius=0.05).set_fill(WHITE, 0.9).shift(UL * 0.08),
            )


        def ir_lens():
            return VGroup(
                Circle(radius=0.25).set_fill("#160C0E", 1).set_stroke(IR, 3),
                Circle(radius=0.1).set_fill(IR, 0.6).set_stroke(width=0),
            )


        offsets = (-3.0, -1.8, -0.6, 0.6, 1.8, 3.0)
        lenses = VGroup(*[(ir_lens() if k in (1, 4) else rgb_lens()).move_to(band_c + RIGHT * dx) for k, dx in enumerate(offsets)])
        rgb = VGroup(*[lenses[k] for k in (0, 2, 3, 5)])
        irs = VGroup(lenses[1], lenses[4])
        six = Text("6 cameras", font_size=24).set_color(GREY_A).next_to(band, UP, buff=0.12).align_to(band, RIGHT)
        self.play(FadeIn(wearer, shift=UP * 0.15), FadeIn(title), run_time=0.6)
        self.play(TransformFromCopy(wearer.rig[0], band), run_time=0.9)
        self.until("six cameras")
        self.play(LaggedStart(*[FadeIn(l, scale=0.6) for l in lenses], lag_ratio=0.12), FadeIn(six), run_time=0.9)
        rgb_text = VGroup(
            Text("4 colour cameras (RGB)", font_size=24),
            Text("record hands, partners, shared objects", font_size=20).set_color(GREY_A),
            Text("and track the head's own motion", font_size=20).set_color(GREY_A),
        ).arrange(DOWN, buff=0.12, aligned_edge=LEFT).move_to([-1.6, -0.35, 0])
        leaders = VGroup(*[Line(l.get_bottom(), rgb_text[0].get_top() + UP * 0.08 + RIGHT * (0.6 * k - 0.9), buff=0.05) for k, l in enumerate(rgb)]).set_stroke(GREY_A, 1.2, opacity=0.6)
        self.until("Four are colour")
        self.play(*[Indicate(l, color=WHITE, scale_factor=1.15) for l in rgb], FadeIn(rgb_text[0]), ShowCreation(leaders), run_time=0.8)
        self.until("which record")
        self.play(FadeIn(rgb_text[1], shift=UP * 0.1), run_time=0.5)
        trail_pts = [wearer.get_center() + np.array(p) for p in ([0, 0, 0], [0.25, -0.5, 0], [0.0, -1.1, 0], [0.35, -1.6, 0])]
        trail = DashedVMobject(VMobject().set_points_smoothly(trail_pts), num_dashes=18).set_stroke(GREY_A, 2)
        self.until("also track")
        self.play(FadeIn(rgb_text[2], shift=UP * 0.1), run_time=0.5)
        self.play(ShowCreation(trail), MoveAlongPath(wearer, VMobject().set_points_smoothly(trail_pts)), run_time=max(self.left() - 0.2, 1.0))

        ## Two are infrared cameras, which work with infrared markers to measure where
        ## nearby partners are, at short range.
        # VISUAL: two IR lenses; dashed IR rays to a marker on another person's rig.
        partner = human("B", height=1.4).move_to([5.3, -3.4, 0], aligned_edge=DOWN)
        marker = VGroup(Circle(radius=0.09).set_fill(IR, 1).set_stroke(WHITE, 1), Circle(radius=0.17).set_stroke(IR, 1.5)).move_to(partner.rig[0].get_left() + RIGHT * 0.1)
        marker_label = Text("infrared marker", font_size=18).set_color(IR).next_to(partner, LEFT, buff=0.25).shift(UP * 0.3)
        ir_text = VGroup(
            Text("2 infrared cameras", font_size=24),
            Text("with infrared markers: where nearby", font_size=20).set_color(GREY_A),
            Text("partners are, at short range", font_size=20).set_color(GREY_A),
        ).arrange(DOWN, buff=0.12, aligned_edge=LEFT).move_to([0.9, -2.75, 0])
        beams = VGroup(*[DashedLine(l.get_bottom(), marker.get_center(), dash_length=0.12, buff=0.05) for l in irs]).set_stroke(IR, 2)
        self.play(*[Indicate(l, color=IR, scale_factor=1.25) for l in irs], FadeIn(ir_text[0]), run_time=0.8)
        self.until("infrared markers")
        self.play(FadeIn(partner, shift=LEFT * 0.2), FadeIn(marker, scale=0.6), FadeIn(marker_label), run_time=0.6)
        self.play(ShowCreation(beams), FadeIn(ir_text[1]), run_time=0.7)
        self.until("short range")
        self.play(FadeIn(ir_text[2]), *[ShowPassingFlash(b.copy().set_stroke(WHITE, 4), time_width=0.4) for b in beams], run_time=0.8)

        ## There's also an inertial measurement unit, and an ultra-wideband radio tag.
        ## Ultra-wideband, or U W B, measures the distance between radios from the travel
        ## time of radio pulses. Anchors placed around the room complete the setup.
        # VISUAL: IMU chip icon; UWB tag; pulses travelling between tags and room anchors
        # (corners), distance = time × speed of light.
        self.play(FadeOut(VGroup(rgb_text, leaders, trail, ir_text, beams, partner, marker, marker_label)), run_time=0.5)
        imu = chip("IMU", GREY_A, 0.75).move_to([-0.9, -0.15, 0])
        imu_label = Text("inertial measurement unit", font_size=20).set_color(GREY_A).next_to(imu, DOWN, buff=0.2)


        def antenna(color=RADIO, h=0.55):
            mast = Line(ORIGIN, UP * h).set_stroke(color, 3)
            tip = Dot(UP * h, radius=0.06).set_fill(color, 1)
            waves = VGroup(*[Arc(radius=r, start_angle=-PI / 4, angle=PI / 2).move_arc_center_to(UP * h) for r in (0.18, 0.3)]).set_stroke(color, 2)
            waves.add(*[w.copy().rotate(PI, about_point=UP * h) for w in waves])
            return VGroup(mast, tip, waves)


        tag = VGroup(RoundedRectangle(width=0.75, height=0.45, corner_radius=0.08).set_fill(INK, 1).set_stroke(RADIO, 2), Text("UWB", font_size=16).set_color(RADIO))
        tag[1].move_to(tag[0])
        tag.add(antenna().next_to(tag[0], UP, buff=0))
        tag.move_to([3.0, -0.25, 0])
        tag_label = Text("ultra-wideband radio tag", font_size=20).set_color(RADIO).next_to(tag, DOWN, buff=0.2)
        self.until("inertial measurement")
        imu_lead = Line(band.get_bottom() + LEFT * 1.9, imu.get_top(), buff=0.1).set_stroke(GREY_A, 1.2)
        self.play(FadeIn(imu, scale=0.8), ShowCreation(imu_lead), FadeIn(imu_label), run_time=0.7)
        self.until("ultra-wideband radio")
        self.play(FadeIn(tag, scale=0.8), FadeIn(tag_label), run_time=0.7)
        # The room: two people with tags, pulses between them, then anchors in the corners
        self.until("measures the distance")
        room = Rectangle(width=12.6, height=5.6).set_stroke(GREY_D, 2).move_to([0, -0.75, 0])
        pa = human("A", height=1.4).move_to([-2.6, -3.2, 0], aligned_edge=DOWN)
        pb = human("B", height=1.4).move_to([2.6, -3.2, 0], aligned_edge=DOWN)
        self.play(FadeOut(VGroup(wearer, title, band, lenses, six, imu, imu_lead, imu_label, tag, tag_label)), run_time=0.5)
        self.play(ShowCreation(room), FadeIn(pa), FadeIn(pb), run_time=0.7)
        ta, tb = pa.rig[1].get_center(), pb.rig[1].get_center()


        def pulse(a, b, color=RADIO):
            ring = Circle(radius=0.12).set_stroke(color, 2).move_to(a)
            dot = Dot(radius=0.07).set_fill(color, 1)
            self.add(dot)
            self.play(travel(dot, a, b), ring.animate.scale(4).set_stroke(opacity=0), run_time=0.8, rate_func=linear)
            self.remove(dot, ring)


        pulse(ta, tb)
        pulse(tb, ta)
        span = uwb_range(ta, tb, r"d")
        rule = Text("distance = travel time × speed of light", font_size=26).move_to([0, 2.85, 0])
        self.until("travel time")
        self.play(ShowCreation(span[0]), FadeIn(span[1]), FadeIn(rule, shift=UP * 0.1), run_time=0.7)
        pulse(ta, tb)
        corners = [room.get_corner(c) + np.array([-0.45 * c[0], -0.5 * c[1], 0]) for c in (UL, UR, DL, DR)]
        anchors = VGroup()
        for p in corners:
            stand = Triangle().set_fill(INK, 1).set_stroke(RADIO, 2).scale(0.16).move_to(p)
            anchors.add(VGroup(stand, antenna(h=0.3).scale(0.8).next_to(stand, UP, buff=0)))
        anchor_label = Text("anchors", font_size=22).set_color(RADIO).next_to(anchors[0], RIGHT, buff=0.3)
        self.until("Anchors placed")
        self.play(LaggedStart(*[FadeIn(a, scale=0.6) for a in anchors], lag_ratio=0.15), FadeIn(anchor_label), run_time=0.8)
        spokes = VGroup(*[Line(ta, a[0].get_center(), buff=0.25) for a in anchors]).set_stroke(RADIO, 1, opacity=0.5)
        self.play(ShowCreation(spokes), *[ShowPassingFlash(s.copy().set_stroke(WHITE, 3), time_width=0.4) for s in spokes], run_time=max(self.left() - 0.2, 0.8))

        ## Ultra-wideband gives the distances between people, and the quality of each radio
        ## link, which helps to find when people are interacting.
        # VISUAL: three people with range lines between them; one link drawn thin (poor
        # quality).
        pc = human("C", height=1.4).move_to([0.0, 0.0, 0], aligned_edge=DOWN)
        self.play(FadeOut(VGroup(rule, spokes, span)), FadeIn(pc, shift=DOWN * 0.15), run_time=0.6)
        ppl = {"A": pa, "B": pb, "C": pc}
        pairs = (("A", "B", 4), ("B", "C", 3), ("A", "C", 1))


        def ranges():
            group = VGroup()
            for p, q, level in pairs:
                a, b = ppl[p].rig[1].get_center(), ppl[q].rig[1].get_center()
                line = Line(a, b, buff=0.3).set_stroke(RADIO, 2.5 if level > 2 else 1.0)
                if level <= 1:
                    line = DashedLine(a, b, buff=0.3, dash_length=0.08).set_stroke(RADIO, 1.0)
                mid = line.get_center()
                d = normalize(b - a)
                n = np.array([-d[1], d[0], 0])
                if n[1] < 0:
                    n = -n
                name = Tex(f"d_{{{p}{q}}}", font_size=26).set_color(RADIO).move_to(mid + n * 0.3)
                bars = signal_bars(level).move_to(mid - n * 0.32)
                group.add(VGroup(line, name, bars))
            return group


        nets = ranges()
        self.until("distances between")
        self.play(LaggedStart(*[ShowCreation(n[0]) for n in nets], lag_ratio=0.2), LaggedStart(*[FadeIn(n[1]) for n in nets], lag_ratio=0.2), run_time=0.9)
        self.until("quality of each")
        self.play(LaggedStart(*[FadeIn(n[2], shift=UP * 0.1) for n in nets], lag_ratio=0.2), run_time=0.7)
        weak_note = Text("weak link", font_size=18).set_color(GREY_A).next_to(nets[2][2], LEFT, buff=0.15)
        self.play(Indicate(nets[2][2], color=FAIL), FadeIn(weak_note), run_time=0.6)
        nets_live = always_redraw(ranges)
        self.remove(nets)
        self.add(nets_live)
        self.until("find when")
        self.play(pa.animate.shift(RIGHT * 1.3), pb.animate.shift(LEFT * 1.3), FadeOut(weak_note), run_time=1.0)
        nets_live.clear_updaters()
        together = Ellipse(width=4.6, height=2.6).set_stroke(WHITE, 2).move_to(midpoint(pa.get_center(), pb.get_center()) + UP * 0.1)
        together_label = Text("close, for a while: interacting?", font_size=22).next_to(together, DOWN, buff=0.15)
        self.play(ShowCreation(together), FadeIn(together_label), run_time=max(min(self.left() - 0.2, 1.0), 0.6))

        ## Each device logs everything with its own timestamps. Nothing is merged while
        ## recording.
        # VISUAL: three separate log files, each with its own clock icon.
        self.play(FadeOut(VGroup(room, pa, pb, pc, nets_live, together, together_label, anchors, anchor_label)), run_time=0.6)
        logs = VGroup()
        for k, l in enumerate("ABC"):
            page = log_file(AGENT[l], lines=6, width=1.6, height=2.0)
            tick = clock(angle=PI * (0.3 + 0.55 * k), radius=0.34, color=AGENT[l]).move_to(page.get_corner(DR) + np.array([-0.05, 0.05, 0]))
            name = VGroup(badge(l, 0.2), Text(f"head {l} log", font_size=22).set_color(AGENT[l])).arrange(RIGHT, buff=0.15)
            name.next_to(page, UP, buff=0.25)
            stamps = Text("own timestamps", font_size=18).set_color(GREY_A).next_to(page, DOWN, buff=0.3)
            logs.add(VGroup(page, tick, name, stamps))
        logs.arrange(RIGHT, buff=1.5).move_to(UP * 0.4)
        self.play(LaggedStart(*[FadeIn(g, shift=UP * 0.15) for g in logs], lag_ratio=0.2), run_time=1.0)
        apart = Text("nothing merged while recording", font_size=26).set_color(GREY_A).move_to(DOWN * 2.7)
        hands = [g[1][2] for g in logs]
        centres = [g[1][0].get_center() for g in logs]
        self.until("Nothing is merged")
        self.play(FadeIn(apart, shift=UP * 0.1), *[Rotate(h, -TAU * r, about_point=c) for h, c, r in zip(hands, centres, (1.0, 1.08, 0.93))], run_time=1.2)
        self.play(*[Rotate(h, -TAU * r, about_point=c) for h, c, r in zip(hands, centres, (1.0, 1.08, 0.93))], run_time=max(self.left() - 0.2, 0.6), rate_func=linear)

        ## The robots wear the same head. Each robot is a mobile platform with two arms, of
        ## seven joints each, with grippers, a base that can drive in any direction, and a
        ## lift with a three-hundred-millimetre stroke.
        # VISUAL: robot side view: identical head, dual 7-DoF arms, grippers, omni base,
        # lift arrow "300 mm".
        self.play(FadeOut(VGroup(logs, apart)), run_time=0.5)
        R_at, RS = np.array([-1.8, -3.55, 0]), 2.25
        bot = robot(at=R_at, scale=RS)
        self.play(FadeIn(bot, shift=UP * 0.2), run_time=0.7)
        notes_x = 1.4


        def note(text, y, target, color=WHITE):
            label = Text(text, font_size=24).set_color(color)
            label.move_to([notes_x, y, 0], aligned_edge=LEFT)
            lead = Line(label.get_left() + LEFT * 0.12, target, buff=0.06).set_stroke(GREY_B, 1.2)
            return VGroup(lead, label)


        same = note("the same head as the people", 1.0, bot.head.get_right() + RIGHT * 0.05)
        self.until("same head")
        self.play(Indicate(bot.rig, color=RADIO, scale_factor=1.2), ShowCreation(same[0]), FadeIn(same[1]), run_time=0.8)
        right_arm = bot.arms[1][0]
        joints = VGroup()
        for arm in bot.arms:
            a, b = arm[0][0].get_start(), arm[0][0].get_end()
            c = arm[0][1].get_end()
            for t in np.linspace(0, 1, 7):
                p = interpolate(a, b, t * 2) if t <= 0.5 else interpolate(b, c, t * 2 - 1)
                joints.add(Dot(p, radius=0.06).set_fill(WHITE, 1))
        arms_note = note("two arms, seven joints each", 0.1, right_arm[0].get_center() + RIGHT * 0.08)
        self.until("two arms")
        self.play(ShowCreation(arms_note[0]), FadeIn(arms_note[1]), LaggedStart(*[FadeIn(j, scale=0.5) for j in joints], lag_ratio=0.05), run_time=1.0)
        grip_note = note("grippers", -0.8, bot.hands[1].get_center() + RIGHT * 0.15)
        self.until("with grippers")
        self.play(ShowCreation(grip_note[0]), FadeIn(grip_note[1]), FadeOut(joints), *[Indicate(a[3:], color=WHITE, scale_factor=1.3) for a in bot.arms], run_time=0.7)
        base_note = note("a base that drives in any direction", -2.7, bot.base.get_right() + RIGHT * 0.05)
        compass = VGroup(*[Arrow(ORIGIN, 0.6 * direction(k * PI / 4), buff=0, thickness=0.045).set_color(ROBOT) for k in range(8)], Dot(radius=0.06).set_fill(ROBOT, 1)).move_to(R_at + LEFT * 2.75 + UP * 0.75)
        self.until("drive in any")
        self.play(ShowCreation(base_note[0]), FadeIn(base_note[1]), FadeIn(compass, scale=0.6), run_time=0.7)
        self.play(bot.animate.shift(LEFT * 0.25), run_time=0.35)
        self.play(bot.animate.shift(RIGHT * 0.25), run_time=0.35)
        col_x = R_at[0] + 0.38
        stroke_arrow = span_arrow([col_x, R_at[1] + 0.75 * RS, 0], [col_x, R_at[1] + 0.75 * RS + 0.3 * RS, 0], WHITE, 2.5, tip=0.14)
        lift_note = note("a lift with a 300 mm stroke", -1.8, stroke_arrow.get_right() + RIGHT * 0.05)
        lifted = robot(at=R_at, scale=RS, lift=0.3)
        lowered = robot(at=R_at, scale=RS)
        self.until("a lift")
        self.play(ShowCreation(lift_note[0]), FadeIn(lift_note[1]), GrowFromCenter(stroke_arrow), run_time=0.6)
        self.play(Transform(bot, lifted), run_time=0.8)
        self.play(Transform(bot, lowered), run_time=0.8)

        ## On board, there's an NVIDIA AGX Thor computer for perception, the policy and
        ## messaging, and a microcontroller for the motors. There's no central server.
        # VISUAL: labels "NVIDIA AGX Thor" and "STM32 controller" inside the base.
        self.play(FadeOut(VGroup(same, arms_note, grip_note, base_note, lift_note, compass, stroke_arrow)), run_time=0.5)
        inside = VGroup(Text("NVIDIA AGX Thor", font_size=18).set_color(ROBOT), Text("STM32 controller", font_size=18).set_color(GREY_A))
        inside.arrange(DOWN, buff=0.08).move_to(bot.base)
        thor_note = VGroup(Text("NVIDIA AGX Thor", font_size=26).set_color(ROBOT), Text("perception, the policy, messaging", font_size=20).set_color(GREY_A)).arrange(DOWN, buff=0.1, aligned_edge=LEFT)
        thor_note.move_to([notes_x, -0.4, 0], aligned_edge=LEFT)
        stm_note = VGroup(Text("STM32 microcontroller", font_size=26), Text("the motors", font_size=20).set_color(GREY_A)).arrange(DOWN, buff=0.1, aligned_edge=LEFT)
        stm_note.move_to([notes_x, -2.0, 0], aligned_edge=LEFT)
        thor_lead = Line(thor_note.get_left() + LEFT * 0.12, inside[0].get_right() + RIGHT * 0.05).set_stroke(GREY_B, 1.2)
        stm_lead = Line(stm_note.get_left() + LEFT * 0.12, inside[1].get_right() + RIGHT * 0.05).set_stroke(GREY_B, 1.2)
        self.until("NVIDIA")
        self.play(FadeIn(inside[0]), ShowCreation(thor_lead), FadeIn(thor_note[0]), run_time=0.7)
        self.until("for perception")
        self.play(FadeIn(thor_note[1], shift=UP * 0.1), run_time=0.5)
        self.until("microcontroller")
        self.play(FadeIn(inside[1]), ShowCreation(stm_lead), FadeIn(stm_note), run_time=0.7)
        no_hub = server(scale=0.7).move_to([4.6, 2.3, 0])
        no_hub_x = cross_out(no_hub, width=4)
        no_hub_label = Text("no central server", font_size=22).set_color(GREY_A).next_to(no_hub, LEFT, buff=0.3)
        self.until("no central server")
        self.play(FadeIn(no_hub), FadeIn(no_hub_label), run_time=0.4)
        self.play(ShowCreation(no_hub_x), run_time=0.4)

        ## Using the same head on people and robots means each robot sees the world through
        ## the same sensors the training data came from. That shrinks the gap between
        ## demonstration and deployment.
        # VISUAL: the head lifts off a person and lands on a robot; "same sensors".
        self.play(FadeOut(VGroup(inside, thor_note, stm_note, thor_lead, stm_lead, no_hub, no_hub_x, no_hub_label)), run_time=0.5)
        demo = human("A", height=2.0).move_to([-4.6, -3.0, 0], aligned_edge=DOWN)
        bot_at = np.array([3.4, -3.3, 0])
        self.play(FadeIn(demo, shift=RIGHT * 0.2), Transform(bot, robot(at=bot_at, scale=1.6)), run_time=0.8)
        bot.rig.set_opacity(0)
        flying = demo.rig.copy()
        self.until("same head on")
        self.play(flying.animate(path_arc=-PI / 3).move_to(bot.head.get_center()).set_width(bot.rig.get_width()), run_time=1.3)
        bot.rig.set_opacity(1)
        self.remove(flying)
        same_label = card("same sensors", RADIO, 26).move_to([-0.6, 2.4, 0])
        same_links = VGroup(
            DashedLine(same_label.get_left(), demo.rig.get_top() + UP * 0.1, dash_length=0.08),
            DashedLine(same_label.get_right(), bot.rig.get_top() + UP * 0.1, dash_length=0.08),
        ).set_stroke(RADIO, 1.5)
        self.until("the same sensors")
        self.play(FadeIn(same_label, shift=DOWN * 0.1), ShowCreation(same_links), run_time=0.7)
        tags = VGroup(Text("demonstration", font_size=22).set_color(HUMAN), Text("deployment", font_size=22).set_color(ROBOT))
        tags[0].next_to(demo, DOWN, buff=0.12)
        tags[1].next_to(bot_at, DOWN, buff=0.12)
        gap_line = always_redraw(lambda: span_arrow(demo.get_right() + RIGHT * 0.25 + UP * 0.2, bot.get_left() + LEFT * 0.25 + UP * 0.2, GREY_A, 2.5, tip=0.2))
        gap_label = always_redraw(lambda: Text("gap", font_size=22).set_color(GREY_A).next_to(gap_line, UP, buff=0.12))
        self.until("That shrinks")
        self.play(FadeIn(tags), FadeIn(gap_line), FadeIn(gap_label), run_time=0.6)
        self.play(FadeOut(same_links), VGroup(demo, tags[0]).animate.shift(RIGHT * 2.1), VGroup(bot, tags[1]).animate.shift(LEFT * 2.1), run_time=max(self.left() - 0.3, 1.0))
        gap_line.clear_updaters()
        gap_label.clear_updaters()

        ## With this rig, the authors collected more than fifty hours of group collaboration,
        ## across thirty kinds of scenarios, including natural events like waiting,
        ## interrupted handovers, changing roles, and recovering from failures.
        # VISUAL: counters "50+ hours", "30 scenario categories"; event chips.
        self.play(FadeOut(VGroup(demo, bot, tags, gap_line, gap_label, same_label)), run_time=0.5)
        hours = ValueTracker(0)
        hours_num = always_redraw(lambda: Text(f"{int(round(hours.get_value()))}", font_size=96).set_color(HUMAN).move_to([-3.4, 1.4, 0], aligned_edge=RIGHT))
        plus = Text("+", font_size=96).set_color(HUMAN).next_to([-3.4, 1.4, 0], RIGHT, buff=0.05)
        hours_label = Text("hours of group collaboration", font_size=24).set_color(GREY_A).move_to([-3.4, 0.2, 0])
        kinds = ValueTracker(0)
        kinds_num = always_redraw(lambda: Text(f"{int(round(kinds.get_value()))}", font_size=96).set_color(WHITE).move_to([3.4, 1.4, 0]))
        kinds_label = Text("scenario categories", font_size=24).set_color(GREY_A).move_to([3.4, 0.2, 0])
        self.until("more than fifty")
        self.add(hours_num)
        self.play(hours.animate.set_value(50), FadeIn(hours_label), run_time=1.2)
        self.play(FadeIn(plus, scale=0.6), run_time=0.3)
        self.until("thirty kinds")
        self.add(kinds_num)
        self.play(kinds.animate.set_value(30), FadeIn(kinds_label), run_time=1.0)
        hours_num.clear_updaters()
        kinds_num.clear_updaters()
        chips = VGroup(*[card(t, GREY_A, 22) for t in ("waiting", "interrupted handovers", "changing roles", "recovering from failures")])
        chips.arrange(RIGHT, buff=0.3).move_to(DOWN * 2.0)
        chips_head = Text("natural events, including", font_size=22).set_color(GREY_B).next_to(chips, UP, buff=0.3)
        self.until("natural events")
        self.play(FadeIn(chips_head), run_time=0.4)
        for chip_mob, cue in zip(chips, ("waiting", "interrupted", "changing roles", "recovering")):
            self.until(cue)
            self.play(FadeIn(chip_mob, shift=UP * 0.15), run_time=0.4)


class sync(Narrated, InteractiveScene, Scene2D):
    def construct(self):
        ## Raw recordings from several heads don't line up. Each device has its own clock.
        ## The clocks start at different times, an offset, and tick at slightly different
        ## rates, a drift.
        # VISUAL: three timelines with tick marks: shifted (offset) and stretched (drift)
        # relative to each other.
        X0, X1 = -4.4, 6.3
        ys = {"A": 1.7, "B": 0.4, "C": -0.9}
        title = Text("each device has its own clock", font_size=30).move_to(UP * 3.1)
        names = VGroup(*[VGroup(badge(l, 0.2), Text(f"head {l}", font_size=22).set_color(AGENT[l])).arrange(RIGHT, buff=0.15).move_to([-5.6, ys[l], 0]) for l in "ABC"])
        clocks = {"A": (X0, 0.55), "B": (X0, 0.55), "C": (X0, 0.55)}
        lines = {l: timeline(X0, X1, ys[l], AGENT[l], start=X0, step=0.55) for l in "ABC"}
        MARK = 8


        def marked(l, start, step):
            """The tick where this clock reads the same number, drawn tall and white."""
            x = start + MARK * step
            return Line([x, ys[l] - 0.22, 0], [x, ys[l] + 0.22, 0]).set_stroke(WHITE, 3)


        marks = {l: marked(l, X0, 0.55) for l in "ABC"}
        self.play(FadeIn(title), LaggedStart(*[FadeIn(VGroup(names[k], lines[l])) for k, l in enumerate("ABC")], lag_ratio=0.2), run_time=1.0)
        self.until("its own clock")
        self.play(*[FadeIn(marks[l]) for l in "ABC"], run_time=0.5)
        same_reading = Text("same reading on each clock", font_size=18).set_color(GREY_A).next_to(marks["A"], UP, buff=0.1)
        self.play(FadeIn(same_reading), run_time=0.4)
        setting = {"A": (X0, 0.55), "B": (X0 + 0.45, 0.55), "C": (X0 - 0.3, 0.55)}
        self.until("start at different")
        self.play(*[Transform(lines[l].ticks, timeline(X0, X1, ys[l], AGENT[l], start=setting[l][0], step=0.55).ticks) for l in "BC"],
                  *[Transform(marks[l], marked(l, *setting[l])) for l in "BC"], run_time=0.9)
        off = span_arrow([X0, ys["B"] + 0.4, 0], [X0 + 0.45, ys["B"] + 0.4, 0], WHITE, 2, tip=0.1)
        off_label = Text("offset", font_size=22).next_to(off, UP, buff=0.08)
        self.until("an offset")
        self.play(GrowFromCenter(off), FadeIn(off_label), run_time=0.5)
        setting = {"A": (X0, 0.55), "B": (X0 + 0.45, 0.6), "C": (X0 - 0.3, 0.51)}
        self.until("tick at slightly")
        self.play(*[Transform(lines[l].ticks, timeline(X0, X1, ys[l], AGENT[l], start=setting[l][0], step=setting[l][1]).ticks) for l in "BC"],
                  *[Transform(marks[l], marked(l, *setting[l])) for l in "BC"], FadeOut(VGroup(off, off_label)), run_time=1.0)
        drift_label = Text("drift: the gap grows", font_size=22).move_to([4.2, -1.75, 0])
        self.until("a drift")
        self.play(FadeIn(drift_label), *[Indicate(marks[l], color=WHITE) for l in "ABC"], run_time=0.7)

        ## A few milliseconds matter. In a handover, the order of one person's grasp and the
        ## other's release decides success.
        # VISUAL: grasp event (B) and release event (A) on two misaligned timelines: with
        # misalignment, release appears before grasp (red); aligned, grasp first (mint).
        self.play(FadeOut(VGroup(names[2], lines["C"], marks["C"], drift_label, same_reading, *[marks[l] for l in "AB"])), retitle(title, Text("a few milliseconds matter", font_size=30).move_to(UP * 3.1)), run_time=0.6)


        def event(l, x, text, y_shift):
            pin = VGroup(Line([x, ys[l] - 0.25, 0], [x, ys[l] + 0.25, 0]).set_stroke(AGENT[l], 4), Dot([x, ys[l], 0], radius=0.09).set_fill(AGENT[l], 1))
            label = Text(text, font_size=22).set_color(AGENT[l]).next_to(pin, UP if y_shift > 0 else DOWN, buff=0.12)
            return VGroup(pin, label)


        rel = event("A", 1.3, "A releases", 1)
        grab = event("B", 2.0, "B grasps", -1)
        self.until("In a handover")
        self.play(FadeIn(rel, shift=DOWN * 0.1), FadeIn(grab, shift=UP * 0.1), run_time=0.7)
        guides = VGroup(*[DashedLine([x, ys["A"] + 0.3, 0], [x, -1.6, 0], dash_length=0.08) for x in (1.3, 2.0)]).set_stroke(GREY_C, 1.2)
        wrong = VGroup(Text("release, then grasp:", font_size=24), Text("it falls", font_size=24).set_color(FAIL)).arrange(RIGHT, buff=0.15).move_to([0.4, -2.2, 0])
        wrong_x = xmark(0.35).next_to(wrong, LEFT, buff=0.3)
        self.until("the order")
        self.play(ShowCreation(guides), FadeIn(wrong), FadeIn(wrong_x), run_time=0.7)
        self.until("decides success")
        self.play(Transform(lines["B"].ticks, timeline(X0, X1, ys["B"], AGENT_B, start=X0, step=0.55).ticks),
                  grab.animate.shift(LEFT * 1.3), guides[1].animate.shift(LEFT * 1.3), run_time=0.9)
        right = VGroup(Text("grasp, then release:", font_size=24), Text("handover", font_size=24).set_color(ROBOT)).arrange(RIGHT, buff=0.15).move_to([0.4, -3.0, 0])
        right_ok = check(0.4).next_to(right, LEFT, buff=0.3)
        self.play(FadeIn(right), ShowCreation(right_ok), wrong.animate.set_opacity(0.4), wrong_x.animate.set_opacity(0.4), run_time=0.6)

        ## EgoSwarm maps each device's timestamps onto one session timeline, in the style of
        ## a method called TICSync, which accounts for each clock's offset and drift.
        # VISUAL: each device's local time t_i maps to session time via a line (offset =
        # intercept, drift = slope); the three timelines snap into alignment.
        self.play(FadeOut(VGroup(rel, grab, guides, wrong, wrong_x, right, right_ok, title, names, lines["A"], lines["B"])), run_time=0.5)
        TX0, TX1 = 0.6, 6.4
        tys = {"A": 1.6, "B": 0.6, "C": -0.4}
        skew = {"A": (TX0, 0.42), "B": (TX0 + 0.35, 0.46), "C": (TX0 - 0.2, 0.39)}
        tls = {l: timeline(TX0, TX1, tys[l], AGENT[l], start=skew[l][0], step=skew[l][1]) for l in "ABC"}
        tl_names = VGroup(*[badge(l, 0.2).move_to([TX0 - 0.45, tys[l], 0]) for l in "ABC"])
        axes = Axes(x_range=(0, 10, 2), y_range=(0, 10, 2), width=4.6, height=4.2, axis_config=dict(include_tip=True, stroke_color=GREY_B))
        axes.move_to([-3.6, -0.7, 0])
        x_name = VGroup(Text("local time", font_size=20).set_color(GREY_A), Tex(r"t_i", font_size=26).set_color(GREY_A)).arrange(RIGHT, buff=0.1).next_to(axes.x_axis, DOWN, buff=0.2)
        y_name = Text("session time", font_size=20).set_color(GREY_A).rotate(PI / 2).next_to(axes.y_axis, LEFT, buff=0.2)
        fits = {"A": (0.0, 1.0), "B": (2.2, 0.86), "C": (1.0, 1.1)}
        graphs = VGroup(*[axes.get_graph(lambda t, a=a, b=b: a + b * t, x_range=(0, min(9.5, (9.5 - a) / b))).set_stroke(AGENT[l], 3) for l, (a, b) in fits.items()])
        self.play(LaggedStart(*[FadeIn(VGroup(tl_names[k], tls[l])) for k, l in enumerate("ABC")], lag_ratio=0.15), run_time=0.8)
        self.until("maps each")
        self.play(ShowCreation(axes), FadeIn(x_name), FadeIn(y_name), run_time=0.8)
        self.play(LaggedStart(*[ShowCreation(g) for g in graphs], lag_ratio=0.2), run_time=0.9)
        session = Text("one session timeline", font_size=24).move_to([3.5, -1.4, 0])
        self.until("one session")
        self.play(*[Transform(tls[l].ticks, timeline(TX0, TX1, tys[l], AGENT[l], start=TX0, step=0.42).ticks) for l in "BC"], FadeIn(session, shift=UP * 0.1), run_time=1.0)
        tic = Text("TICSync-style mapping", font_size=28).move_to([0, 3.15, 0])
        self.until("TICSync")
        self.play(FadeIn(tic, shift=DOWN * 0.1), run_time=0.6)
        a_b, b_b = fits["B"]
        icpt = Dot(axes.c2p(0, a_b), radius=0.08).set_fill(AGENT_B, 1)
        icpt_label = Text("offset = intercept", font_size=20).set_color(AGENT_B).next_to(icpt, RIGHT, buff=0.15).shift(UP * 0.3)
        t1, t2 = 4.5, 7.0
        run_line = Line(axes.c2p(t1, a_b + b_b * t1), axes.c2p(t2, a_b + b_b * t1)).set_stroke(WHITE, 2)
        rise_line = Line(axes.c2p(t2, a_b + b_b * t1), axes.c2p(t2, a_b + b_b * t2)).set_stroke(WHITE, 2)
        slope_label = Text("drift = slope", font_size=20).set_color(AGENT_B).next_to(run_line, DOWN, buff=0.12)
        self.until("offset and drift")
        self.play(graphs[0].animate.set_stroke(opacity=0.25), graphs[2].animate.set_stroke(opacity=0.25), FadeIn(icpt, scale=1.5), FadeIn(icpt_label), run_time=0.5)
        self.play(ShowCreation(run_line), ShowCreation(rise_line), FadeIn(slope_label), run_time=0.6)

        ## They tested it on a hundred hardware-triggered events, seen by three heads and an
        ## independent recorder, events not used for fitting. Mean error, zero point two one
        ## milliseconds. Ninety-fifth percentile, zero point four seven. Worst case, one
        ## point oh eight.
        # VISUAL: stat cards: mean 0.21 ms · P95 0.47 ms · max 1.08 ms.
        self.play(FadeOut(VGroup(axes, x_name, y_name, graphs, icpt, icpt_label, run_line, rise_line, slope_label, session, tic, tl_names, *tls.values())), run_time=0.5)
        bolt = Polygon([0.1, 0.45, 0], [-0.25, -0.05, 0], [0.0, -0.05, 0], [-0.15, -0.45, 0], [0.3, 0.1, 0], [0.05, 0.1, 0]).set_fill(WHITE, 1).set_stroke(width=0)
        bolt.scale(1.4).move_to([-5.3, 1.3, 0])
        bolt_label = Text("hardware trigger", font_size=18).set_color(GREY_A).next_to(bolt, DOWN, buff=0.15)
        watchers = VGroup()
        for l in "ABC":
            w = VGroup(head_rig(0.4), badge(l, 0.17))
            w[1].next_to(w[0], UP, buff=0.08)
            watchers.add(w)
        recorder = VGroup(RoundedRectangle(width=0.9, height=0.55, corner_radius=0.08).set_fill(INK, 1).set_stroke(GREY_A, 2), Dot(radius=0.08).set_fill(FAIL, 1))
        recorder[1].move_to(recorder[0])
        watchers.add(recorder)
        watchers.arrange(RIGHT, buff=0.9).move_to([0.6, 1.3, 0])
        watch_labels = VGroup(Text("three heads", font_size=18).set_color(GREY_A).next_to(watchers[:3], DOWN, buff=0.25),
                              Text("independent recorder", font_size=18).set_color(GREY_A).next_to(watchers[3], DOWN, buff=0.25))
        strip = VGroup(*[Line(UP * 0.16, DOWN * 0.16) for _ in range(100)]).arrange(RIGHT, buff=0.1).set_stroke(WHITE, 1.5)
        strip.set_width(11.5).move_to(UP * 3.15)
        strip_label = Text("100 events", font_size=20).set_color(GREY_A).next_to(strip, DOWN, buff=0.12)
        self.until("a hundred")
        self.play(ShowCreation(strip, lag_ratio=0.5), FadeIn(strip_label), run_time=1.0)
        self.until("seen by three")
        self.play(FadeIn(bolt), FadeIn(bolt_label), LaggedStart(*[FadeIn(w, shift=UP * 0.1) for w in watchers], lag_ratio=0.15), FadeIn(watch_labels), run_time=0.9)
        for _ in range(2):
            self.play(Flash(bolt.get_center(), color=WHITE, flash_radius=0.5, line_length=0.2),
                      *[Indicate(w, color=WHITE, scale_factor=1.1) for w in watchers], run_time=0.6)
        held = card("not used for fitting", GREY_B, 20).next_to(strip_label, DOWN, buff=0.2)
        self.until("not used")
        self.play(FadeIn(held, shift=UP * 0.1), run_time=0.5)
        stats = VGroup()
        for head, value in (("mean error", "0.21 ms"), ("95th percentile", "0.47 ms"), ("worst case", "1.08 ms")):
            box = RoundedRectangle(width=3.6, height=1.7, corner_radius=0.15).set_stroke(GREY_A, 1.5).set_fill(GREY_E, 0.4)
            words = VGroup(Text(head, font_size=22).set_color(GREY_A), Text(value, font_size=44)).arrange(DOWN, buff=0.2).move_to(box)
            stats.add(VGroup(box, words))
        stats.arrange(RIGHT, buff=0.45).move_to(DOWN * 2.55)
        ms0, ms_w = -5.0, 10.0 / 1.2  # x of 0 ms, units per ms
        ms_axis = Line([ms0, -0.55, 0], [ms0 + 1.2 * ms_w, -0.55, 0]).set_stroke(GREY_B, 2)
        ms_ticks = VGroup(*[VGroup(Line([ms0 + v * ms_w, -0.65, 0], [ms0 + v * ms_w, -0.45, 0]).set_stroke(GREY_B, 2),
                                   Text(t, font_size=18).set_color(GREY_B).move_to([ms0 + v * ms_w, -0.9, 0]))
                            for v, t in ((0, "0"), (0.5, "0.5 ms"), (1.0, "1 ms"))])
        ms_name = Text("timestamp error", font_size=18).set_color(GREY_A).next_to(ms_axis, LEFT, buff=0.2)
        pins = VGroup(*[VGroup(Line([ms0 + v * ms_w, -0.55, 0], [ms0 + v * ms_w, 0.05, 0]).set_stroke(WHITE, 3),
                               Dot([ms0 + v * ms_w, 0.05, 0], radius=0.07).set_fill(WHITE, 1)) for v in (0.21, 0.47, 1.08)])
        self.until("Mean error")
        self.play(ShowCreation(ms_axis), FadeIn(ms_ticks), FadeIn(ms_name), FadeIn(stats[0], shift=UP * 0.15), run_time=0.6)
        self.play(GrowFromEdge(pins[0], DOWN), run_time=0.5)
        self.until("Ninety-fifth")
        self.play(FadeIn(stats[1], shift=UP * 0.15), GrowFromEdge(pins[1], DOWN), run_time=0.6)
        self.until("Worst case")
        self.play(FadeIn(stats[2], shift=UP * 0.15), run_time=0.6)
        self.play(GrowFromEdge(pins[2], DOWN), run_time=max(min(self.left() - 0.3, 1.2), 0.5))


class windows(Narrated, InteractiveScene, Scene2D):
    def construct(self):
        ## Next, space. Each person's head builds its own map with visual-inertial SLAM, so
        ## each person's path is in their own coordinates, with its own origin and
        ## orientation.
        # VISUAL: three local maps, each with its own axes and a trajectory curve,
        # misaligned.
        # One handover, drawn in A's frame (the reference): where each head started, which way its
        # map's axes point, and the path it walked. Each local map sees the same path in its own axes.
        world = {
            "A": [(-2.1, -0.9), (-1.5, -0.75), (-0.95, -0.2), (-0.45, 0.05)],
            "B": [(2.0, 1.25), (1.45, 1.1), (0.95, 0.45), (0.45, 0.12)],
            "C": [(1.5, -1.75), (0.95, -1.55), (0.55, -1.0), (0.1, -0.55)],
        }
        frames = {"A": ((-2.1, -0.9), 0.0), "B": ((2.0, 1.25), 2.6), "C": ((1.5, -1.75), 1.75)}


        def local_map(l):
            """Agent l's own map: its axes at its origin, and its path in its own coordinates."""
            (ox, oy), th = frames[l]
            c, s = np.cos(-th), np.sin(-th)
            pts = []
            for x, y in world[l]:
                dx, dy = x - ox, y - oy
                pts.append(np.array([c * dx - s * dy, c * dy + s * dx, 0]))
            axes_l = VGroup(
                Arrow(ORIGIN, RIGHT * 0.95, buff=0, thickness=0.05),
                Arrow(ORIGIN, UP * 0.95, buff=0, thickness=0.05),
            ).set_color(AGENT[l])
            origin = Dot(ORIGIN, radius=0.07).set_fill(WHITE, 1)
            path = VMobject().set_points_smoothly(pts).set_stroke(AGENT[l], 4)
            walker = badge(l, 0.17).move_to(pts[-1])
            group = VGroup(axes_l, path, origin, walker)
            group.origin = origin
            return group


        panels = VGroup(*[view_panel(4.0, 4.3, AGENT[l], f"{l}'s own map") for l in "ABC"]).arrange(RIGHT, buff=0.3).move_to(DOWN * 0.45)
        maps = {}
        for l, p in zip("ABC", panels):
            m = local_map(l)
            m.move_to(p.frame)
            maps[l] = m
        title = Text("each head builds its own map (visual-inertial SLAM)", font_size=28).move_to(UP * 3.15)
        self.play(FadeIn(title), LaggedStart(*[FadeIn(p) for p in panels], lag_ratio=0.15), run_time=0.9)
        self.until("its own map")
        self.play(*[GrowArrow(a) for l in "ABC" for a in maps[l][0]], *[FadeIn(maps[l][2], scale=0.5) for l in "ABC"], run_time=0.8)
        self.until("each person's path")
        self.play(LaggedStart(*[ShowCreation(maps[l][1]) for l in "ABC"], lag_ratio=0.25), *[FadeIn(maps[l][3]) for l in "ABC"], run_time=1.2)
        self.until("own coordinates")
        self.play(*[Indicate(maps[l][0], color=WHITE, scale_factor=1.15) for l in "ABC"], run_time=0.8)
        origin_label = Text("its own origin", font_size=18).set_color(GREY_A).next_to(maps["B"].origin, DOWN, buff=0.15)
        self.until("own origin")
        self.play(*[Flash(maps[l].origin.get_center(), color=WHITE, flash_radius=0.25, line_length=0.12) for l in "ABC"], FadeIn(origin_label), run_time=0.7)
        self.until("and orientation")
        self.play(*[Indicate(maps[l][0], color=WHITE, scale_factor=1.2) for l in "ABC"], run_time=max(self.left() - 0.2, 0.6))

        ## First, find when people are interacting. Ultra-wideband proximity, how long it
        ## lasts, and link quality mark candidate interaction windows. A window is kept only
        ## if it's confirmed by overlapping camera views, a shared object, or contact.
        # VISUAL: a timeline of A-B distance from UWB; stretches below a threshold become
        # candidate windows; some confirmed (check), some rejected.
        saved_maps = VGroup(*[maps[l] for l in "ABC"])
        self.play(FadeOut(VGroup(panels, saved_maps, origin_label)), retitle(title, Text("when are A and B interacting?", font_size=28).move_to(UP * 3.15)), run_time=0.6)
        PX0, PX1, BASE = -5.6, 6.2, -1.3
        y_axis = Arrow([PX0, BASE, 0], [PX0, 2.4, 0], buff=0, thickness=0.025).set_color(GREY_B)
        x_axis = Arrow([PX0, BASE, 0], [PX1, BASE, 0], buff=0, thickness=0.025).set_color(GREY_B)
        y_name = Text("A–B distance (UWB)", font_size=20).set_color(RADIO).next_to(y_axis, UP, buff=0.1).shift(RIGHT * 0.9)
        x_name = Text("time", font_size=20).set_color(GREY_B).next_to(x_axis, DOWN, buff=0.1).align_to(x_axis, RIGHT)


        def flat_bump(x, c, w):
            return np.exp(-(((x - c) / w) ** 4))


        dips = ((-3.6, 0.85), (-1.2, 0.18), (1.0, 0.85), (4.3, 0.95))


        def dist(x):
            return 2.8 - 2.2 * sum(flat_bump(x, c, w) for c, w in dips) + 0.12 * np.sin(2.3 * x)


        xs_ = np.linspace(PX0 + 0.1, PX1 - 0.3, 240)
        curve = VMobject().set_points_smoothly([np.array([x, BASE + dist(x), 0]) for x in xs_]).set_stroke(RADIO, 3)
        THRESH = 1.0
        thresh = DashedLine([PX0, BASE + THRESH, 0], [PX1 - 0.3, BASE + THRESH, 0], dash_length=0.12).set_stroke(GREY_A, 1.5)
        thresh_name = Text("close", font_size=18).set_color(GREY_A).next_to(thresh, RIGHT, buff=0.1).shift(LEFT * 0.75 + UP * 0.2)
        self.play(GrowArrow(y_axis), GrowArrow(x_axis), FadeIn(y_name), FadeIn(x_name), run_time=0.6)
        self.until("Ultra-wideband proximity")
        self.play(ShowCreation(curve, rate_func=linear), ShowCreation(thresh), FadeIn(thresh_name), run_time=1.2)
        # Where the pair is close, and for how long
        below = xs_[np.array([dist(x) < THRESH for x in xs_])]
        runs, start = [], below[0]
        for a, b in zip(below, below[1:]):
            if b - a > 0.1:
                runs.append((start, a))
                start = b
        runs.append((start, below[-1]))
        bands = VGroup()
        for a, b in runs:
            band = Rectangle(width=b - a, height=3.6).set_stroke(width=0).set_fill(WHITE, 0.1).move_to([(a + b) / 2, BASE + 1.8, 0])
            bands.add(band)
        short = [k for k, (a, b) in enumerate(runs) if b - a < 0.6]
        quality = VGroup(*[Square(side_length=0.2).set_stroke(width=0).set_fill(RADIO, 0.25 + 0.6 * (0.5 + 0.5 * np.sin(0.7 * x + 1))) for x in np.arange(PX0 + 0.2, PX1 - 0.3, 0.24)])
        quality.arrange(RIGHT, buff=0.04).move_to([(PX0 + PX1) / 2 - 0.1, BASE - 0.55, 0])
        quality_name = Text("link quality", font_size=18).set_color(RADIO).next_to(quality, LEFT, buff=0.12)
        quality_name.set_x(max(quality_name.get_x(), -6.6 + quality_name.get_width() / 2))
        self.until("how long it lasts")
        self.play(*[FadeIn(b) for b in bands], run_time=0.6)
        brief = Text("too brief", font_size=18).set_color(GREY_A).move_to(bands[short[0]].get_top() + DOWN * 0.22) if short else VGroup()
        self.play(*[bands[k].animate.set_fill(opacity=0.03) for k in short], FadeIn(brief), run_time=0.5)
        self.until("link quality")
        self.play(FadeIn(quality, lag_ratio=0.02), FadeIn(quality_name), run_time=0.7)
        keep = [k for k in range(len(runs)) if k not in short]
        cand = VGroup(*[Text("candidate", font_size=18).move_to(bands[k].get_top() + DOWN * 0.22) for k in keep])
        self.until("candidate interaction")
        self.play(LaggedStart(*[FadeIn(c, shift=DOWN * 0.1) for c in cand], lag_ratio=0.2), run_time=0.7)
        evidence = VGroup(Text("confirmed by:", font_size=20).set_color(GREY_A), card("overlapping views", WHITE, 20, height=0.46),
                          card("a shared object", OBJ, 20, height=0.46), card("contact", WHITE, 20, height=0.46)).arrange(RIGHT, buff=0.25)
        evidence.move_to(DOWN * 3.15)
        self.until("confirmed by")
        self.play(FadeIn(evidence[0]), FadeIn(evidence[1], shift=UP * 0.1), run_time=0.5)
        self.until("a shared object")
        self.play(FadeIn(evidence[2], shift=UP * 0.1), run_time=0.4)
        self.until("or contact")
        self.play(FadeIn(evidence[3], shift=UP * 0.1), run_time=0.4)
        verdicts = VGroup()
        for k, ok in zip(keep, (True, False, True)):
            mark = check(0.32) if ok else xmark(0.3)
            verdicts.add(mark.move_to(bands[k].get_center() + UP * 0.9))
        self.play(LaggedStart(*[FadeIn(v, scale=1.4) for v in verdicts], lag_ratio=0.25), bands[keep[1]].animate.set_fill(FAIL, 0.08), run_time=0.8)

        ## Within each window, one person's map becomes the reference. The method then
        ## solves for each other person's map transform, Y, and a small leftover time
        ## offset, delta.
        # VISUAL: reference axes fixed (Y_r = I, δ_r = 0); other maps rotate/translate into
        # place via Y_i and slide in time by δ_i.
        win = bands[keep[2]]
        self.play(Indicate(win, color=WHITE, scale_factor=1.0), run_time=0.6)
        self.play(FadeOut(VGroup(y_axis, x_axis, y_name, x_name, curve, thresh, thresh_name, bands, brief, quality, quality_name, cand, evidence, verdicts)),
                  retitle(title, Text("inside one window: one shared frame", font_size=28).move_to(UP * 3.15)), run_time=0.6)
        M = np.array([-1.3, -0.35, 0])  # where A's frame puts the point (0, 0)
        K = 1.2  # screen units per map unit in the merged picture
        for l, p in zip("ABC", panels):
            maps[l].move_to(p.frame)
        self.play(FadeIn(panels), FadeIn(saved_maps), run_time=0.6)


        def placed(l):
            """Agent l's map moved by its transform Y into the reference frame."""
            (ox, oy), th = frames[l]
            target = maps[l].copy()
            o = target.origin.get_center()
            target.rotate(th, about_point=o).scale(K, about_point=o)
            target.shift(M + K * np.array([ox, oy, 0]) - o)
            target[3].rotate(-th)  # badges stay upright
            return target


        ref_label = VGroup(Text("reference: A's map", font_size=22).set_color(AGENT_A), Tex(r"Y_A = I,\ \ \delta_A = 0", font_size=28).set_color(AGENT_A)).arrange(DOWN, buff=0.12)
        ref_label.move_to([4.2, 2.1, 0])
        self.until("becomes the reference")
        self.play(FadeOut(panels), Transform(maps["A"], placed("A")), FadeOut(VGroup(maps["B"], maps["C"])), FadeIn(ref_label, shift=UP * 0.1), run_time=1.0)
        for l in "BC":
            maps[l].move_to([4.2, -0.4 if l == "B" else -2.2, 0])
        y_labels = VGroup(*[Tex(f"Y_{l}", font_size=34).set_color(AGENT[l]).next_to(maps[l], LEFT, buff=0.2) for l in "BC"])
        self.play(FadeIn(maps["B"]), FadeIn(maps["C"]), run_time=0.5)
        self.until("map transform")
        self.play(FadeIn(y_labels), run_time=0.4)
        self.play(Transform(maps["B"], placed("B")), y_labels[0].animate.move_to(M + K * np.array([2.3, 1.75, 0])), run_time=1.1)
        self.play(Transform(maps["C"], placed("C")), y_labels[1].animate.move_to(M + K * np.array([1.95, -2.2, 0])), run_time=1.1)
        # The leftover time offset: B's and C's clocks slide a little
        TL0, TL1 = 1.9, 6.3
        strips = {l: timeline(TL0, TL1, y, AGENT[l], start=TL0 + {"A": 0, "B": 0.1, "C": -0.08}[l] + 0.06, step=0.32) for l, y in zip("ABC", (-0.6, -1.25, -1.9))}
        strip_names = VGroup(*[badge(l, 0.16).move_to([TL0 - 0.35, y, 0]) for l, y in zip("ABC", (-0.6, -1.25, -1.9))])
        deltas = VGroup(Tex(r"\delta_B", font_size=30).set_color(AGENT_B), Tex(r"\delta_C", font_size=30).set_color(AGENT_C))
        deltas[0].next_to(strips["B"], RIGHT, buff=0.12)
        deltas[1].next_to(strips["C"], RIGHT, buff=0.12)
        deltas.set_x(6.55)
        self.until("time offset")
        self.play(*[FadeIn(VGroup(strips[l])) for l in "ABC"], FadeIn(strip_names), FadeIn(deltas), run_time=0.6)
        self.play(strips["B"].ticks.animate.shift(LEFT * 0.1), strips["C"].ticks.animate.shift(RIGHT * 0.08), run_time=0.8)

        ## It minimizes a sum of residuals, from every kind of evidence: matching visual
        ## features, infrared marker sightings, ultra-wideband ranges, shared-object
        ## constraints, and contact constraints.
        # VISUAL: Tex (Ŷ^k, δ̂^k) = argmin_{Y,δ} Σ_{ℓ∈F^k} ρ_ℓ( ||r_ℓ(Y, δ)||²_{Σ_ℓ^{-1}} ),
        # Y_r = I, δ_r = 0; the five evidence types as coloured springs between maps.
        EQ = (r"(\hat{Y}^k, \hat{\delta}^k) = \arg\min_{Y,\,\delta} \sum_{\ell \in \mathcal{F}^k} \rho_\ell\Big( \lVert r_\ell(Y, \delta) \rVert^2_{\Sigma_\ell^{-1}} \Big),"
              r" \qquad Y_r = I,\ \ \delta_r = 0")
        eq = Tex(EQ, isolate=[r"\rho_\ell", r"\Sigma_\ell^{-1}", r"\sum_{\ell \in \mathcal{F}^k}"], font_size=36)
        eq.set_width(min(eq.get_width(), 12.5)).move_to(UP * 2.95)
        scene_now = VGroup(maps["A"], maps["B"], maps["C"], y_labels)
        self.play(FadeOut(VGroup(title, ref_label, *strips.values(), strip_names, deltas)), run_time=0.5)
        self.play(Write(eq), scene_now.animate.shift(LEFT * 0.9 + DOWN * 0.35), run_time=1.2)
        M = M + LEFT * 0.9 + DOWN * 0.35


        def at(l, k):
            """A point on agent l's path, in the merged picture."""
            x, y = world[l][k]
            return M + K * np.array([x, y, 0])


        def spring(a, b, color, width=2.5, coils=7, amp=0.09):
            a, b = np.array(a, dtype=float), np.array(b, dtype=float)
            d = b - a
            n = normalize(np.array([-d[1], d[0], 0]))
            pts = [a, a + d * 0.12]
            for k in range(2 * coils):
                t = 0.12 + 0.76 * (k + 0.5) / (2 * coils)
                pts.append(a + d * t + n * amp * (1 if k % 2 == 0 else -1))
            pts += [a + d * 0.88, b]
            return VMobject().set_points_as_corners(pts).set_stroke(color, width)


        shared = garment(0.45, 0.3, wobble=0.025).move_to(midpoint(at("A", 3), at("B", 3)) + UP * 0.35)
        kinds = (
            ("matching visual features", GREY_B, [spring(at("A", 1), at("B", 1), GREY_B), spring(at("A", 2), at("C", 1), GREY_B)]),
            ("infrared marker sightings", IR, [spring(at("A", 3) + UP * 0.2, at("B", 3) + UP * 0.2, IR)]),
            ("ultra-wideband ranges", RADIO, [spring(at("A", 2), at("B", 2), RADIO), spring(at("B", 2), at("C", 2), RADIO)]),
            ("shared-object constraints", OBJ, [spring(at("A", 3), shared.get_left(), OBJ, coils=3), spring(at("B", 3), shared.get_right(), OBJ, coils=3)]),
            ("contact constraints", WHITE, [spring(at("B", 3), at("C", 3), WHITE, coils=4)]),
        )
        legend = VGroup()
        springs = VGroup()
        for name, color, group in kinds:
            row = VGroup(spring(LEFT * 0.35, RIGHT * 0.35, color, coils=4, amp=0.07), Text(name, font_size=20).set_color(color)).arrange(RIGHT, buff=0.2)
            legend.add(row)
            springs.add(VGroup(*group))
        legend.arrange(DOWN, buff=0.28, aligned_edge=LEFT).move_to([4.5, -0.6, 0])
        sum_box = SurroundingRectangle(eq.get_part_by_tex(r"\sum_{\ell \in \mathcal{F}^k}"), buff=0.06).set_stroke(WHITE, 1.5)
        self.until("sum of residuals")
        self.play(ShowCreation(sum_box), run_time=0.5)
        cues = ("matching visual", "infrared marker", "ultra-wideband ranges", "shared-object", "contact constraints")
        for k, cue in enumerate(cues):
            self.until(cue)
            extra = [FadeIn(shared, scale=0.7)] if k == 3 else []
            self.play(FadeIn(legend[k], shift=LEFT * 0.1), *[ShowCreation(s) for s in springs[k]], *extra, run_time=0.5)
        self.play(FadeOut(sum_box), run_time=0.3)

        ## Each residual is weighted by how uncertain its measurement is, and passed through
        ## a robust loss, so a few bad measurements can't drag the solution away.
        # VISUAL: Σ^{-1} weighting shown as spring stiffness; ρ as a curve that flattens for
        # large errors (an outlier spring goes slack).
        sig = eq.get_part_by_tex(r"\Sigma_\ell^{-1}")
        rho = eq.get_part_by_tex(r"\rho_\ell")
        sig_box = SurroundingRectangle(sig, buff=0.05).set_stroke(TEACHER, 2)
        sig_note = Text("weight: how certain", font_size=20).set_color(TEACHER).next_to(sig_box, DOWN, buff=0.12)
        self.until("weighted by")
        self.play(ShowCreation(sig_box), FadeIn(sig_note), run_time=0.6)
        widths = (5, 2, 1.2, 5, 4)  # sure measurements pull hard, unsure ones gently
        self.play(*[s.animate.set_stroke(width=w) for group, w in zip(springs, widths) for s in group], run_time=0.8)
        rho_box = SurroundingRectangle(rho, buff=0.05).set_stroke(TEACHER, 2)
        plot_c = np.array([4.5, -1.0, 0])
        p_axes = VGroup(
            Arrow(plot_c + np.array([-1.7, -1.2, 0]), plot_c + np.array([1.9, -1.2, 0]), buff=0, thickness=0.02),
            Arrow(plot_c + np.array([-1.7, -1.2, 0]), plot_c + np.array([-1.7, 1.5, 0]), buff=0, thickness=0.02),
        ).set_color(GREY_B)
        p_x = Text("error", font_size=18).set_color(GREY_B).next_to(p_axes[0], DOWN, buff=0.08).align_to(p_axes[0], RIGHT)
        p_y = Text("cost", font_size=18).set_color(GREY_B).next_to(p_axes[1], LEFT, buff=0.08).align_to(p_axes[1], UP)
        o = plot_c + np.array([-1.7, -1.2, 0])
        square_curve = VMobject().set_points_smoothly([o + np.array([x, 0.9 * x * x, 0]) for x in np.linspace(0, 1.65, 30)]).set_stroke(GREY_B, 2)
        square_curve = DashedVMobject(square_curve, num_dashes=20)
        robust_curve = VMobject().set_points_smoothly([o + np.array([x, 2.1 * x * x / (1 + 1.3 * x * x), 0]) for x in np.linspace(0, 3.4, 50)]).set_stroke(TEACHER, 3)
        sq_name = Text("squared", font_size=16).set_color(GREY_B).next_to(square_curve, LEFT, buff=0.08).shift(UP * 0.6 + RIGHT * 0.4)
        rho_name = Tex(r"\rho", font_size=30).set_color(TEACHER).next_to(robust_curve.get_end(), UP, buff=0.12)
        self.until("robust loss")
        self.play(FadeOut(legend), ShowCreation(rho_box), run_time=0.5)
        self.play(GrowArrow(p_axes[0]), GrowArrow(p_axes[1]), FadeIn(p_x), FadeIn(p_y), ShowCreation(square_curve), ShowCreation(robust_curve), FadeIn(sq_name), FadeIn(rho_name), run_time=0.9)
        bad_end = M + K * np.array([-0.2, 2.0, 0])
        bad = spring(at("C", 3), bad_end, RADIO, width=3, coils=9)
        bad_dot = Dot(bad_end, radius=0.07).set_fill(FAIL, 1)
        bad_label = Text("a bad range", font_size=18).set_color(FAIL).next_to(bad_dot, UP, buff=0.1)
        self.until("bad measurements")
        self.play(ShowCreation(bad), FadeIn(bad_dot), FadeIn(bad_label), run_time=0.6)
        slack = VMobject().set_points_smoothly([interpolate(at("C", 3), bad_end, t) + RIGHT * 0.12 * np.sin(t * TAU * 2.5) for t in np.linspace(0, 1, 30)])
        slack = DashedVMobject(slack.set_stroke(RADIO, 1.2, opacity=0.5), num_dashes=24)
        runner = Dot(radius=0.07).set_fill(FAIL, 1).move_to(o)
        self.add(runner)
        self.play(Transform(bad, slack), MoveAlongPath(runner, robust_curve), run_time=max(self.left() - 0.2, 1.0))

        ## Checked against a hundred-and-twenty-hertz optical motion capture system, on
        ## thirty interaction segments: four point eight millimetres of position error, and
        ## two point six degrees of rotation error, with valid output ninety-two point seven
        ## percent of the time.
        # VISUAL: stat cards: translation RMSE 4.8 mm · rotation RMSE 2.6° · valid 92.7%.
        self.play(FadeOut(VGroup(eq, scene_now, springs, shared, sig_box, sig_note, rho_box, p_axes, p_x, p_y, square_curve, robust_curve, sq_name, rho_name, bad, bad_dot, bad_label, runner)), run_time=0.6)
        mocap = VGroup()
        for k in range(6):
            cam = VGroup(RoundedRectangle(width=0.5, height=0.3, corner_radius=0.06).set_fill(INK, 1).set_stroke(GREY_A, 2),
                         Circle(radius=0.08).set_fill(FAIL, 0.8).set_stroke(width=0))
            cam[1].move_to(cam[0])
            mocap.add(cam)
        mocap.arrange(RIGHT, buff=0.55).move_to(UP * 3.0)
        ref = Text("checked against 120 Hz optical motion capture", font_size=26).next_to(mocap, DOWN, buff=0.3)
        segs = Text("30 interaction segments", font_size=22).set_color(GREY_A).next_to(ref, DOWN, buff=0.15)
        self.until("Checked against")
        self.play(LaggedStart(*[FadeIn(c, shift=DOWN * 0.1) for c in mocap], lag_ratio=0.1), FadeIn(ref), run_time=0.9)
        self.until("thirty interaction")
        self.play(FadeIn(segs, shift=UP * 0.1), run_time=0.5)
        stats = VGroup()
        for head, value in (("position error (RMSE)", "4.8 mm"), ("rotation error (RMSE)", "2.6°"), ("valid output", "92.7%")):
            box = RoundedRectangle(width=3.8, height=1.8, corner_radius=0.15).set_stroke(GREY_A, 1.5).set_fill(GREY_E, 0.4)
            words = VGroup(Text(head, font_size=22).set_color(GREY_A), Text(value, font_size=48)).arrange(DOWN, buff=0.22).move_to(box)
            stats.add(VGroup(box, words))
        stats.arrange(RIGHT, buff=0.4).move_to(DOWN * 1.2)
        valid_frame = Rectangle(width=3.0, height=0.16).set_stroke(GREY_B, 1).move_to(stats[2][0].get_bottom() + UP * 0.3)
        stats[2][1].shift(UP * 0.12)
        valid_bar = Rectangle(width=3.0 * 0.927, height=0.16).set_stroke(width=0).set_fill(WHITE, 0.9).move_to(valid_frame, aligned_edge=LEFT)
        stats[2].add(valid_frame)
        for card_mob, cue in zip(stats, ("four point eight", "two point six", "valid output")):
            self.until(cue)
            self.play(FadeIn(card_mob, shift=UP * 0.15), run_time=0.6)
        self.play(GrowFromEdge(valid_bar, LEFT), run_time=max(min(self.left() - 0.3, 2.0), 0.6))
        stats[2].add(valid_bar)

        ## That's about sixty-four percent less position error, and sixty-eight percent less
        ## rotation error, than simply fusing visual-inertial odometry with ultra-wideband
        ## ranges.
        # VISUAL: bars: "VIO + UWB fusion" vs "SIP reconstruction", −63.6% and −67.9%.
        self.play(FadeOut(VGroup(mocap, segs)), ref.animate.move_to(UP * 3.1), stats.animate.scale(0.6).move_to(UP * 2.15), run_time=0.7)
        H = 3.0
        groups = VGroup()
        for name, cut in (("position error", 63.6), ("rotation error", 67.9)):
            base_bar = Rectangle(width=1.0, height=H).set_stroke(width=0).set_fill(GREY_B, 0.85)
            ours = Rectangle(width=1.0, height=H * (100 - cut) / 100).set_stroke(width=0).set_fill(HUMAN, 0.95)
            pair = VGroup(base_bar, ours).arrange(RIGHT, buff=0.3, aligned_edge=DOWN)
            drop = Text(f"−{cut}%", font_size=32).set_color(HUMAN).next_to(ours, UP, buff=0.15)
            label = Text(name, font_size=22).set_color(GREY_A).next_to(pair, DOWN, buff=0.2)
            groups.add(VGroup(pair, drop, label))
        groups.arrange(RIGHT, buff=2.0).move_to(DOWN * 1.7)
        legend = VGroup(
            VGroup(Square(side_length=0.25).set_stroke(width=0).set_fill(GREY_B, 0.85), Text("VIO + UWB fusion", font_size=20)).arrange(RIGHT, buff=0.15),
            VGroup(Square(side_length=0.25).set_stroke(width=0).set_fill(HUMAN, 0.95), Text("SIP reconstruction", font_size=20)).arrange(RIGHT, buff=0.15),
        ).arrange(DOWN, buff=0.18, aligned_edge=LEFT).move_to([5.2, -1.0, 0])
        scale_note = Text("bars relative to the baseline", font_size=16).set_color(GREY_C).next_to(legend, DOWN, buff=0.2)
        self.play(*[GrowFromEdge(g[0][0], DOWN) for g in groups], *[FadeIn(g[2]) for g in groups], FadeIn(legend[0]), run_time=0.8)
        self.until("sixty-four")
        self.play(GrowFromEdge(groups[0][0][1], DOWN), FadeIn(groups[0][1], shift=UP * 0.1), FadeIn(legend[1]), FadeIn(scale_note), run_time=0.7)
        self.until("sixty-eight")
        self.play(GrowFromEdge(groups[1][0][1], DOWN), FadeIn(groups[1][1], shift=UP * 0.1), run_time=0.7)
        spelled = VGroup(Text("VIO: visual-inertial odometry", font_size=18), Text("UWB: ultra-wideband ranges", font_size=18)).set_color(GREY_A)
        spelled.arrange(DOWN, buff=0.1, aligned_edge=LEFT).next_to(scale_note, DOWN, buff=0.35).align_to(legend, LEFT)
        self.until("simply fusing")
        self.play(Indicate(legend[0], color=WHITE), run_time=0.8)
        self.until("visual-inertial odometry")
        self.play(FadeIn(spelled[0], shift=UP * 0.1), run_time=0.5)
        self.until("ultra-wideband ranges")
        self.play(FadeIn(spelled[1], shift=UP * 0.1), run_time=0.5)


class annotate(Narrated, InteractiveScene, Scene2D):
    def construct(self):
        ## Each reconstructed relation gets labels for validity, uncertainty, and how much
        ## evidence supports it. Relations with too little evidence are downgraded or masked
        ## out, rather than guessed.
        # VISUAL: relation arrows between agents, each with a small tag (valid / uncertainty
        # bar / evidence level); a weak one greys out with a mask icon.
        title = Text("labelling each relation", font_size=30).move_to(UP * 3.15)
        trio = VGroup(*[human(l, height=1.3) for l in "ABC"])
        trio[0].move_to([-4.0, -3.2, 0], aligned_edge=DOWN)
        trio[1].move_to([4.0, -3.2, 0], aligned_edge=DOWN)
        trio[2].move_to([0.0, 0.6, 0], aligned_edge=DOWN)
        spot = {l: f.torso.get_center() for l, f in zip("ABC", trio)}


        def tag(valid, unsure, level):
            """A relation's labels: valid or not, an uncertainty bar, and evidence as filled dots."""
            ok = check(0.22) if valid else xmark(0.2)
            bar_frame = Rectangle(width=0.7, height=0.12).set_stroke(GREY_A, 1)
            bar = Rectangle(width=0.7 * unsure, height=0.12).set_stroke(width=0).set_fill(TEACHER, 0.9).align_to(bar_frame, LEFT)
            dots = VGroup(*[Circle(radius=0.06).set_stroke(WHITE, 1).set_fill(WHITE, 1 if k < level else 0) for k in range(3)]).arrange(RIGHT, buff=0.06)
            body = VGroup(ok, VGroup(bar_frame, bar), dots).arrange(RIGHT, buff=0.18)
            box = RoundedRectangle(width=body.get_width() + 0.3, height=0.5, corner_radius=0.1).set_fill(INK, 1).set_stroke(GREY_B, 1.2)
            body.move_to(box)
            return VGroup(box, body)


        rels = VGroup(*[span_arrow(spot[p], spot[q], WHITE, 2.5, tip=0.22, buff=0.75) for p, q in ("AB", "BC", "AC")])
        tags = VGroup(tag(True, 0.2, 3), tag(True, 0.45, 2), tag(True, 0.85, 1))
        for t, r, shift in zip(tags, rels, (DOWN * 0.45, RIGHT * 0.9 + UP * 0.1, LEFT * 0.9 + UP * 0.1)):
            t.move_to(r.get_center() + shift)
        key = VGroup(Text("valid", font_size=16), Text("uncertainty", font_size=16), Text("evidence", font_size=16)).set_color(GREY_A)
        for k, (word, part) in enumerate(zip(key, tags[0][1])):
            word.next_to(part, DOWN, buff=0.32)
        self.play(FadeIn(title), LaggedStart(*[FadeIn(f, shift=UP * 0.1) for f in trio], lag_ratio=0.15), run_time=0.8)
        self.until("reconstructed relation")
        self.play(LaggedStart(*[GrowFromCenter(r) for r in rels], lag_ratio=0.2), run_time=0.8)
        self.until("labels for validity")
        self.play(LaggedStart(*[FadeIn(t, scale=0.8) for t in tags], lag_ratio=0.2), FadeIn(key[0]), run_time=0.8)
        self.until("uncertainty")
        self.play(FadeIn(key[1]), Indicate(VGroup(*[t[1][1] for t in tags]), color=TEACHER), run_time=0.6)
        self.until("how much evidence")
        self.play(FadeIn(key[2]), Indicate(VGroup(*[t[1][2] for t in tags]), color=WHITE), run_time=0.6)
        weak = VGroup(rels[2], tags[2])
        mask = card("masked", GREY_B, 18, height=0.4).next_to(tags[2], UP, buff=0.15)
        self.until("too little evidence")
        self.play(Indicate(tags[2], color=FAIL), run_time=0.6)
        self.until("downgraded or masked")
        self.play(weak.animate.set_opacity(0.25), FadeIn(mask, shift=DOWN * 0.1), run_time=0.7)
        guess = Text("not guessed", font_size=22).set_color(GREY_A).next_to(mask, UP, buff=0.12)
        self.until("rather than guessed")
        self.play(FadeIn(guess), run_time=0.5)

        ## From relative motion, changes in who holds an object, and changes in contact, the
        ## system detects interaction events: waiting, handovers, joint manipulation,
        ## failures, and recoveries.
        # VISUAL: a timeline of A and B with event markers: waiting, handover, joint
        # manipulation, failure, recovery.
        self.play(FadeOut(VGroup(trio, rels, tags, key, mask, guess)), retitle(title, Text("finding interaction events", font_size=30).move_to(UP * 3.15)), run_time=0.6)
        EX0, EX1 = -4.6, 6.4
        rows = {"motion": 1.0, "holder": -0.3, "contact": -1.3}
        row_names = VGroup(
            Text("A–B distance", font_size=20).set_color(RADIO).move_to([-5.7, rows["motion"], 0]),
            Text("who holds it", font_size=20).set_color(OBJ).move_to([-5.7, rows["holder"], 0]),
            Text("contact", font_size=20).set_color(WHITE).move_to([-5.7, rows["contact"], 0]),
        )
        gap_d = lambda x: 0.45 + 0.4 * np.tanh(-(x + 2.0)) + 0.25 * np.exp(-((x - 3.9) / 0.5) ** 2)
        motion = VMobject().set_points_smoothly([np.array([x, rows["motion"] - 0.4 + gap_d(x), 0]) for x in np.linspace(EX0, EX1, 120)]).set_stroke(RADIO, 3)


        def strip(a, b, color, y, opacity=0.85):
            return Rectangle(width=b - a, height=0.36).set_stroke(width=0).set_fill(color, opacity).move_to([(a + b) / 2, y, 0])


        holder = VGroup(
            strip(EX0, -1.2, AGENT_A, rows["holder"]), strip(-1.2, 0.3, AGENT_B, rows["holder"]),
            strip(0.3, 3.0, AGENT_A, rows["holder"] + 0.09).stretch(0.5, 1), strip(0.3, 3.0, AGENT_B, rows["holder"] - 0.09).stretch(0.5, 1),
            strip(4.6, EX1, AGENT_B, rows["holder"]),
        )
        holder_frame = Rectangle(width=EX1 - EX0, height=0.36).set_stroke(GREY_D, 1).move_to([(EX0 + EX1) / 2, rows["holder"], 0])
        contact = VGroup(strip(-1.5, -0.9, WHITE, rows["contact"], 0.8), strip(0.3, 3.0, WHITE, rows["contact"], 0.8), strip(4.6, 5.4, WHITE, rows["contact"], 0.8))
        contact_frame = Rectangle(width=EX1 - EX0, height=0.36).set_stroke(GREY_D, 1).move_to([(EX0 + EX1) / 2, rows["contact"], 0])
        self.until("relative motion")
        self.play(FadeIn(row_names[0]), ShowCreation(motion), run_time=0.8)
        self.until("who holds")
        self.play(FadeIn(row_names[1]), FadeIn(holder_frame), LaggedStart(*[GrowFromEdge(h, LEFT) for h in holder], lag_ratio=0.15), run_time=0.9)
        self.until("changes in contact")
        self.play(FadeIn(row_names[2]), FadeIn(contact_frame), LaggedStart(*[GrowFromEdge(c, LEFT) for c in contact], lag_ratio=0.15), run_time=0.8)
        marks = VGroup()
        for x, word, color in ((-3.2, "waiting", GREY_A), (-1.2, "handover", WHITE), (1.65, "joint manipulation", WHITE), (3.8, "failure", FAIL), (5.2, "recovery", ROBOT)):
            pin = DashedLine([x, 2.0, 0], [x, -1.6, 0], dash_length=0.07).set_stroke(color, 1.5)
            label = Text(word, font_size=20).set_color(color).next_to([x, 2.0, 0], UP, buff=0.1)
            marks.add(VGroup(pin, label))
        marks[2][1].shift(UP * 0.0)
        for mark, cue in zip(marks, ("waiting", "handovers", "joint manipulation", "failures", "recoveries")):
            self.until(cue)
            self.play(ShowCreation(mark[0]), FadeIn(mark[1], shift=DOWN * 0.1), run_time=0.45)

        ## A frozen annotation model labels roles, task stages, shared objects, and contact
        ## states. Its labels are checked against the geometry, and spot-checked by hand.
        # VISUAL: a model box with a snowflake ("frozen") emitting labels; a ruler icon
        # (geometry check) and a magnifier (manual spot checks).
        self.play(FadeOut(VGroup(row_names, motion, holder, holder_frame, contact, contact_frame, marks)), retitle(title, Text("labels from a frozen model, then checked", font_size=30).move_to(UP * 3.15)), run_time=0.6)
        model = network(GREY_A, width=2.4, height=1.7).move_to([-3.6, 0.4, 0])
        frost = snowflake(0.35).move_to(model.get_corner(UR) + np.array([-0.05, 0.05, 0]))
        model_name = Text("frozen annotation model", font_size=22).set_color(GREY_A).next_to(model, DOWN, buff=0.25)
        self.until("frozen annotation")
        self.play(FadeIn(model, scale=0.9), FadeIn(model_name), run_time=0.6)
        self.play(FadeIn(frost, scale=0.5), Rotate(frost, PI / 3), run_time=0.6)
        outs = VGroup(*[card(t, WHITE, 22) for t in ("roles", "task stages", "shared objects", "contact states")]).arrange(DOWN, buff=0.22, aligned_edge=LEFT)
        outs.move_to([1.0, 0.4, 0], aligned_edge=LEFT)
        outs_arrows = VGroup(*[Arrow(model.get_right(), o.get_left(), buff=0.15, thickness=0.02).set_color(GREY_B) for o in outs])
        for o, a, cue in zip(outs, outs_arrows, ("labels roles", "task stages", "shared objects", "contact states")):
            self.until(cue)
            self.play(GrowArrow(a), FadeIn(o, shift=RIGHT * 0.2), run_time=0.45)
        checks = VGroup(
            VGroup(ruler(0.9), Text("checked against the geometry", font_size=20).set_color(GREY_A)).arrange(RIGHT, buff=0.25),
            VGroup(magnifier(0.2), Text("spot-checked by hand", font_size=20).set_color(GREY_A)).arrange(RIGHT, buff=0.3),
        ).arrange(RIGHT, buff=1.0).move_to(DOWN * 2.6)
        ticks_ok = VGroup(*[check(0.22).next_to(o, RIGHT, buff=0.15) for o in outs])
        self.until("checked against")
        self.play(FadeIn(checks[0], shift=UP * 0.1), LaggedStart(*[ShowCreation(t) for t in ticks_ok], lag_ratio=0.15), run_time=0.8)
        self.until("spot-checked")
        self.play(FadeIn(checks[1], shift=UP * 0.1), checks[1][0].animate.shift(RIGHT * 0.15), run_time=0.6)
        self.play(checks[1][0].animate.shift(LEFT * 0.15), run_time=max(self.left() - 0.2, 0.4))

        ## Human actions become robot actions through hand keypoints. They define a virtual
        ## gripper, its pose and how open it is, which is mapped to targets for the robot's
        ## gripper.
        # VISUAL: hand keypoints → a two-finger virtual gripper (pose + aperture) → robot
        # end-effector target.
        self.play(FadeOut(VGroup(model, frost, model_name, outs, outs_arrows, checks, ticks_ok)), retitle(title, Text("from hand to gripper", font_size=30).move_to(UP * 3.15)), run_time=0.6)
        wrist = np.array([-4.6, -2.9, 0])
        HS = 1.8  # hand scale
        chains = [
            [(0.0, 0.0), (0.45, 0.35), (0.85, 0.7), (1.15, 0.95)],    # thumb
            [(0.0, 0.0), (0.15, 0.95), (0.4, 1.45), (0.72, 1.62)],    # index
            [(0.0, 0.0), (-0.12, 0.95), (-0.05, 1.45), (0.12, 1.62)],  # middle
            [(0.0, 0.0), (-0.38, 0.85), (-0.36, 1.25), (-0.25, 1.4)],  # ring
            [(0.0, 0.0), (-0.6, 0.7), (-0.62, 1.0), (-0.55, 1.15)],   # little
        ]
        bones, joints_ = VGroup(), VGroup()
        for chain in chains:
            pts = [wrist + HS * np.array([x, y, 0]) for x, y in chain]
            bones.add(VMobject().set_points_as_corners(pts).set_stroke(HUMAN, 3))
            joints_.add(*[Dot(p, radius=0.06).set_fill(HUMAN, 1) for p in pts[1:]])
        joints_.add(Dot(wrist, radius=0.08).set_fill(HUMAN, 1))
        hand_name = Text("hand keypoints", font_size=22).set_color(HUMAN).next_to(wrist, LEFT, buff=0.3).shift(UP * 0.3)
        self.play(FadeIn(bones.set_stroke(opacity=0.25), lag_ratio=0.1), run_time=0.6)
        thumb_tip = wrist + HS * np.array([1.15, 0.95, 0])
        index_tip = wrist + HS * np.array([0.72, 1.62, 0])
        self.until("hand keypoints")
        self.play(bones.animate.set_stroke(opacity=1), FadeIn(joints_, lag_ratio=0.05), FadeIn(hand_name), run_time=1.0)
        # The virtual gripper: two fingers through the thumb and index tips
        mid = midpoint(thumb_tip, index_tip)
        span_dir = normalize(index_tip - thumb_tip)
        reach = normalize(np.array([span_dir[1], -span_dir[0], 0]))
        if reach[1] < 0:
            reach = -reach
        virtual = VGroup(
            Line(thumb_tip - reach * 0.5, thumb_tip + reach * 0.05), Line(index_tip - reach * 0.5, index_tip + reach * 0.05),
            Line(thumb_tip - reach * 0.5, index_tip - reach * 0.5),
        ).set_stroke(WHITE, 4)
        pose_axes = VGroup(Arrow(mid - reach * 0.5, mid - reach * 0.5 + reach * 0.6, buff=0, thickness=0.025).set_color(RADIO),
                           Arrow(mid - reach * 0.5, mid - reach * 0.5 + span_dir * 0.45, buff=0, thickness=0.025).set_color(RADIO))
        aperture = span_arrow(thumb_tip + reach * 0.25, index_tip + reach * 0.25, TEACHER, 2.5, tip=0.13)
        v_name = VGroup(Text("virtual gripper", font_size=22), Text("pose", font_size=18).set_color(RADIO), Text("how open: aperture", font_size=18).set_color(TEACHER))
        v_name.arrange(DOWN, buff=0.08).next_to(VGroup(virtual, aperture), UP, buff=0.3)
        self.until("virtual gripper")
        self.play(ShowCreation(virtual), FadeIn(v_name[0]), bones.animate.set_stroke(opacity=0.4), run_time=0.8)
        self.until("its pose")
        self.play(GrowArrow(pose_axes[0]), GrowArrow(pose_axes[1]), FadeIn(v_name[1]), run_time=0.6)
        self.until("how open")
        self.play(GrowFromCenter(aperture), FadeIn(v_name[2]), run_time=0.6)
        arm_bot = robot(at=[4.4, -3.4, 0], scale=1.5, right=(30, 60), left=(55, 80), grip=0.6)
        goal = arm_bot.hands[0].get_center()
        ghost = VGroup(Circle(radius=0.28).set_stroke(ROBOT, 2), Dot(radius=0.05).set_fill(ROBOT, 1)).move_to(goal)
        map_arrow = Arrow(virtual.get_right() + RIGHT * 0.2, ghost.get_left() + LEFT * 0.1, buff=0.1, path_arc=-0.4).set_color(GREY_A)
        target_name = Text("robot gripper target", font_size=22).set_color(ROBOT).next_to(ghost, UP, buff=0.5).shift(LEFT * 0.4)
        self.until("mapped to")
        self.play(FadeIn(arm_bot, shift=LEFT * 0.2), run_time=0.5)
        self.play(GrowArrow(map_arrow), FadeIn(ghost, scale=1.5), FadeIn(target_name), run_time=0.7)
        self.play(Transform(arm_bot, robot(at=[4.4, -3.4, 0], scale=1.5, right=(30, 60), left=(55, 80), grip=0.25)), run_time=max(self.left() - 0.2, 0.5))


class packets(Narrated, InteractiveScene, Scene2D):
    def construct(self):
        ## All of this is packed into a Swarm Interaction Packet, or SIP, one for each valid
        ## interaction window. Its fields are split three ways, by when they can be used.
        # VISUAL: a packet (envelope/box) labelled SIP opening into three compartments.
        # A recording with its valid interaction windows; each becomes a packet
        RX0, RX1, RY = -6.0, 6.0, 2.4
        rec = timeline(RX0, RX1, RY, GREY_B, step=0.4)
        rec_name = Text("a recording", font_size=20).set_color(GREY_B).next_to(rec, UP, buff=0.15).align_to(rec, LEFT)
        spans = ((-4.6, -2.9), (-0.4, 1.3), (2.7, 4.5))
        wins = VGroup(*[Rectangle(width=b - a, height=0.5).set_stroke(WHITE, 1.5).set_fill(WHITE, 0.12).move_to([(a + b) / 2, RY, 0]) for a, b in spans])


        def packet(width=1.4, height=0.9, label=True):
            body = RoundedRectangle(width=width, height=height, corner_radius=0.1).set_fill(INK, 1).set_stroke(GREY_A, 2)
            lid = Line(body.get_corner(UL) + DOWN * 0.22 * height, body.get_corner(UR) + DOWN * 0.22 * height).set_stroke(GREY_A, 1.5)
            group = VGroup(body, lid)
            if label:
                group.add(Text("SIP", font_size=round(26 * height / 0.9)).move_to(body.get_center() + DOWN * 0.1 * height))
            return group


        small = VGroup(*[packet().move_to([(a + b) / 2, 1.1, 0]) for a, b in spans])
        self.play(ShowCreation(rec), FadeIn(rec_name), run_time=0.7)
        name = VGroup(Text("Swarm Interaction Packet", font_size=36), Text("SIP", font_size=36).set_color(GREY_A)).arrange(RIGHT, buff=0.4).move_to(UP * 3.3)
        self.until("Swarm Interaction Packet")
        self.play(FadeIn(name[0], shift=DOWN * 0.1), run_time=0.6)
        self.until("or SIP")
        self.play(FadeIn(name[1]), run_time=0.4)
        self.until("one for each")
        self.play(LaggedStart(*[FadeIn(w) for w in wins], lag_ratio=0.2), run_time=0.6)
        self.play(LaggedStart(*[TransformFromCopy(w, p) for w, p in zip(wins, small)], lag_ratio=0.2), run_time=0.9)
        # The middle packet opens into three compartments
        W, Hc = 4.15, 4.6
        comp_x = (-4.35, 0.0, 4.35)
        comps = VGroup()
        for x in comp_x:
            comps.add(RoundedRectangle(width=W, height=Hc, corner_radius=0.15).set_fill(INK, 1).set_stroke(GREY_A, 2).move_to([x, -1.0, 0]))
        self.until("split three ways")
        self.play(FadeOut(VGroup(small[0], small[2])), FadeOut(VGroup(rec, rec_name, wins)), small[1].animate.scale(1.5).move_to(UP * 1.0), run_time=0.6)
        self.play(ReplacementTransform(VGroup(small[1].copy(), small[1].copy(), small[1]), comps), run_time=0.9)
        when = Text("split by when each field can be used", font_size=22).set_color(GREY_A).move_to(UP * 1.75)
        self.play(FadeIn(when), run_time=max(min(self.left() - 0.2, 0.6), 0.4))

        ## Observable interaction fields: relative geometry, distances, shared objects,
        ## contact states, and how valid and reliable each relation is. A robot can measure
        ## these itself at deployment, so they become policy inputs.
        # VISUAL: compartment 1 (ROBOT colour) "observable → policy input (becomes SIT)".
        def fill(k, header, items, color, foot):
            box = comps[k]
            head = VGroup(*[Text(h, font_size=24).set_color(color) for h in header]).arrange(DOWN, buff=0.06)
            head.move_to(box.get_top() + DOWN * 0.55)
            rows = VGroup(*[Text(t, font_size=20) for t in items]).arrange(DOWN, buff=0.17, aligned_edge=LEFT)
            rows.next_to(head, DOWN, buff=0.35).set_x(box.get_x())
            end = Text(foot, font_size=20).set_color(color)
            end.move_to(box.get_bottom() + UP * 0.4)
            return head, rows, end


        obs_head, obs_rows, obs_end = fill(0, ("observable", "interaction fields"),
                                           ("relative geometry", "distances", "shared objects", "contact states", "validity and reliability"),
                                           ROBOT, "→ policy inputs (become SITs)")
        self.play(comps[0].animate.set_stroke(ROBOT, 2.5).set_fill(ROBOT, 0.08), FadeIn(obs_head), run_time=0.6)
        for row, cue in zip(obs_rows, ("relative geometry", "distances", "shared objects", "contact states", "how valid")):
            self.until(cue)
            self.play(FadeIn(row, shift=RIGHT * 0.15), run_time=0.4)
        mini = robot(scale=0.45).next_to(obs_end, UP, buff=0.12).shift(RIGHT * 1.35)
        self.until("A robot can measure")
        self.play(FadeIn(mini, shift=UP * 0.1), run_time=0.5)
        self.until("policy inputs")
        self.play(FadeIn(obs_end, shift=UP * 0.1), run_time=0.5)

        ## Offline supervision fields: action targets, roles, task stages, interaction
        ## events, and quality, for the whole window. These come from hindsight. They're
        ## used only to make training targets and to select samples, never as inputs.
        # VISUAL: compartment 2 (HUMAN colour) "offline supervision → training only".
        off_head, off_rows, off_end = fill(1, ("offline", "supervision fields"),
                                           ("action targets", "roles", "task stages", "interaction events", "quality"),
                                           HUMAN, "→ training only")
        whole = Text("for the whole window", font_size=18).set_color(GREY_A).next_to(off_rows, DOWN, buff=0.25)
        self.play(comps[1].animate.set_stroke(HUMAN, 2.5).set_fill(HUMAN, 0.08), FadeIn(off_head), run_time=0.6)
        for row, cue in zip(off_rows, ("action targets", "roles", "task stages", "interaction events", "and quality")):
            self.until(cue)
            self.play(FadeIn(row, shift=RIGHT * 0.15), run_time=0.4)
        self.until("whole window")
        self.play(FadeIn(whole), run_time=0.4)
        hindsight = card("hindsight", HUMAN, 20, height=0.44).next_to(off_end, UP, buff=0.2)
        self.until("from hindsight")
        self.play(FadeIn(hindsight, scale=0.9), run_time=0.5)
        self.until("used only")
        self.play(FadeIn(off_end, shift=UP * 0.1), run_time=0.5)
        never = Text("never an input", font_size=20).set_color(FAIL).next_to(comps[1], DOWN, buff=0.15)
        self.until("never as inputs")
        self.play(FadeIn(never, shift=UP * 0.1), Indicate(off_end, color=FAIL), run_time=0.6)

        ## And a causal training prefix. Each training sample has a decision time. Its inputs
        ## may only use local history, neighbour messages, and relation quality from before
        ## that time. The rest of the window is used only for labels.
        # VISUAL: a timeline with a vertical "decision time" line; inputs shaded only to its
        # left; the right side feeds labels.
        pre_head = VGroup(*[Text(h, font_size=24).set_color(WHITE) for h in ("causal", "training prefix")]).arrange(DOWN, buff=0.06)
        pre_head.move_to(comps[2].get_top() + DOWN * 0.55)
        self.play(comps[2].animate.set_stroke(WHITE, 2.5).set_fill(WHITE, 0.05), FadeIn(pre_head), run_time=0.6)
        # Then the compartment opens out into a timeline across the screen
        left_parts = VGroup(comps[0], obs_head, obs_rows, obs_end, mini)
        mid_parts = VGroup(comps[1], off_head, off_rows, off_end, whole, hindsight, never)
        self.until("decision time")
        big_frame = RoundedRectangle(width=13.0, height=5.9, corner_radius=0.2).set_stroke(WHITE, 1.5, opacity=0.6).move_to(DOWN * 0.45)
        self.play(FadeOut(VGroup(left_parts, mid_parts, when, name)), ReplacementTransform(comps[2], big_frame),
                  pre_head.animate.arrange(RIGHT, buff=0.15).scale(1.2).move_to(UP * 3.15), run_time=0.8)
        TX0, TX1, TY, DT = -5.8, 6.0, 0.2, 1.4
        window_line = timeline(TX0, TX1, TY, GREY_B, step=0.4)
        window_name = Text("one interaction window", font_size=20).set_color(GREY_B).next_to(window_line, DOWN, buff=0.2).align_to(window_line, LEFT)
        decide = DashedLine([DT, TY + 1.6, 0], [DT, TY - 1.2, 0], dash_length=0.1).set_stroke(WHITE, 2.5)
        decide_name = Text("decision time", font_size=24).next_to(decide, UP, buff=0.12)
        self.play(ShowCreation(window_line), FadeIn(window_name), run_time=0.6)
        self.play(ShowCreation(decide), FadeIn(decide_name), run_time=0.5)
        past = Rectangle(width=DT - TX0, height=1.2).set_stroke(width=0).set_fill(ROBOT, 0.18).move_to([(TX0 + DT) / 2, TY, 0])
        future = Rectangle(width=TX1 - DT, height=1.2).set_stroke(width=0).set_fill(HUMAN, 0.12).move_to([(DT + TX1) / 2, TY, 0])
        inputs = VGroup(*[Text(t, font_size=20).set_color(ROBOT) for t in ("local history", "neighbour messages", "relation quality")]).arrange(DOWN, buff=0.12)
        inputs.move_to([(TX0 + DT) / 2, TY - 2.1, 0])
        to_inputs = Text("→ inputs", font_size=24).set_color(ROBOT).next_to(inputs, DOWN, buff=0.2)
        labels_only = VGroup(Text("the rest of the window", font_size=20).set_color(HUMAN), Text("→ labels only", font_size=24).set_color(HUMAN)).arrange(DOWN, buff=0.15)
        labels_only.move_to([(DT + TX1) / 2, TY - 2.3, 0])
        self.until("may only use")
        self.play(FadeIn(past), run_time=0.5)
        for row, cue in zip(inputs, ("local history", "neighbour messages", "relation quality")):
            self.until(cue)
            self.play(FadeIn(row, shift=UP * 0.1), run_time=0.4)
        feed_in = Arrow(past.get_bottom(), inputs.get_top(), buff=0.12).set_color(ROBOT)
        feed_out = Arrow(future.get_bottom(), labels_only.get_top(), buff=0.12).set_color(HUMAN)
        self.until("before that time")
        self.play(FadeIn(to_inputs), GrowArrow(feed_in), Indicate(decide_name), run_time=0.6)
        self.until("The rest")
        self.play(FadeIn(future), GrowArrow(feed_out), FadeIn(labels_only, shift=UP * 0.1), run_time=0.7)
        self.play(ShowPassingFlash(feed_in.copy().set_stroke(WHITE, 6), time_width=0.6),
                  ShowPassingFlash(feed_out.copy().set_stroke(WHITE, 6), time_width=0.6), run_time=max(min(self.left() - 0.3, 1.5), 0.5))

        ## Why so strict? Suppose the policy could see the whole window. It might learn to
        ## release a garment because the future shows the partner's grasp succeeding. At
        ## deployment, there's no future to look at.
        # VISUAL: a policy peeking past the decision line at "B grasps ✓" and releasing;
        # at deployment the right side is blank and the garment drops (illustration).
        note = Text("illustration", font_size=16).set_color(GREY_C).to_corner(DL, buff=0.4)
        policy = network().scale(0.6).move_to([-2.3, 1.85, 0])
        policy_name = Text("policy", font_size=20).set_color(ROBOT).next_to(policy, LEFT, buff=0.2)
        peek_eye = eye(0.55, ROBOT).next_to(policy, RIGHT, buff=0.2)
        grasp_at = np.array([3.8, TY, 0])
        grasp = VGroup(Dot(grasp_at, radius=0.1).set_fill(AGENT_B, 1), Text("B grasps", font_size=20).set_color(AGENT_B).next_to(grasp_at, UP, buff=0.18))
        grasp_ok = check(0.22).next_to(grasp[1], RIGHT, buff=0.1)
        self.play(FadeOut(VGroup(inputs, to_inputs, labels_only, feed_in, feed_out)), FadeIn(note), FadeIn(policy), FadeIn(policy_name), run_time=0.6)
        self.until("see the whole")
        self.play(FadeIn(peek_eye, scale=0.7), FadeIn(grasp), FadeIn(grasp_ok), run_time=0.6)
        sight = DashedLine(peek_eye.get_right(), grasp[1].get_top() + UP * 0.05, dash_length=0.1).set_stroke(FAIL, 2)
        self.play(ShowCreation(sight), run_time=0.6)
        cloth = garment(0.8, 0.5).move_to([-0.6, -2.2, 0])
        release = card("release the garment", ROBOT, 20).move_to([-3.8, -2.2, 0])
        self.until("release a garment")
        self.play(FadeIn(cloth, scale=0.8), FadeIn(release, shift=UP * 0.1), run_time=0.6)
        because = Text("because the future shows the grasp", font_size=20).set_color(FAIL).move_to([4.1, 1.55, 0])
        self.until("because the future")
        self.play(FadeIn(because), ShowPassingFlash(sight.copy().set_stroke(WHITE, 4), time_width=0.5), run_time=0.8)
        self.until("At deployment")
        blank = Rectangle(width=TX1 - DT, height=1.25).set_stroke(width=0).set_fill(BLACK, 1).move_to(future)
        nothing = Text("no future to look at", font_size=22).set_color(GREY_A).move_to(future).shift(UP * 0.0)
        self.play(FadeIn(blank), FadeOut(VGroup(grasp, grasp_ok, because)), sight.animate.set_stroke(opacity=0.3), FadeIn(nothing), run_time=0.7)
        self.play(cloth.animate.shift(DOWN * 0.75).rotate(0.6).set_stroke(FAIL).set_fill(FAIL, 0.3), run_time=0.6, rate_func=rush_into)

        ## Segments without valid evidence of interaction aren't thrown away. They become
        ## Human Individual Operation data, used to learn ordinary one-person manipulation.
        # VISUAL: unmatched segments flow into a bin labelled "Human Individual Operation".
        self.play(FadeOut(VGroup(note, policy, policy_name, peek_eye, sight, cloth, release, blank, nothing, past, future, decide, decide_name, window_line, window_name, big_frame, pre_head)), run_time=0.6)
        SY = 2.0
        segs = ((-6.0, -4.6, False), (-4.6, -3.0, True), (-3.0, -1.6, False), (-1.6, 0.2, True), (0.2, 2.3, False), (2.3, 3.9, True), (3.9, 6.0, False))
        pieces = VGroup()
        for a, b, valid in segs:
            color = WHITE if valid else GREY_C
            piece = Rectangle(width=b - a - 0.06, height=0.5).set_stroke(color, 1.5).set_fill(color, 0.18 if valid else 0.08).move_to([(a + b) / 2, SY, 0])
            piece.valid = valid
            pieces.add(piece)
        pieces_name = Text("a recording", font_size=20).set_color(GREY_B).next_to(pieces, UP, buff=0.15).align_to(pieces, LEFT)
        self.play(FadeIn(pieces, lag_ratio=0.1), FadeIn(pieces_name), run_time=0.7)
        valid_pieces = VGroup(*[p for p in pieces if p.valid])
        rest = VGroup(*[p for p in pieces if not p.valid])
        packed = VGroup(*[packet(1.1, 0.7).move_to([p.get_x(), SY - 1.2, 0]) for p in valid_pieces])
        self.play(LaggedStart(*[TransformFromCopy(p, q) for p, q in zip(valid_pieces, packed)], lag_ratio=0.15), run_time=0.7)
        no_ev = Text("no valid evidence of interaction", font_size=20).set_color(GREY_A).next_to(pieces, DOWN, buff=0.25).shift(LEFT * 3.3)
        bin_c = np.array([0.0, -2.2, 0])
        bin_shape = VMobject().set_points_as_corners([bin_c + np.array(p) for p in ([-2.2, 0.7, 0], [-1.9, -0.8, 0], [1.9, -0.8, 0], [2.2, 0.7, 0])]).set_stroke(HUMAN, 3)
        bin_name = VGroup(Text("Human Individual Operation", font_size=26).set_color(HUMAN), Text("ordinary one-person manipulation", font_size=20).set_color(GREY_A)).arrange(DOWN, buff=0.1)
        bin_name.next_to(bin_shape, DOWN, buff=0.2)
        self.until("aren't thrown away")
        self.play(Indicate(rest, color=WHITE, scale_factor=1.05), FadeIn(no_ev), run_time=0.7)
        self.until("Human Individual")
        self.play(ShowCreation(bin_shape), FadeIn(bin_name[0]), run_time=0.6)
        landing = [bin_c + np.array([x, -0.55 + 0.0 * k, 0]) for k, x in enumerate((-1.3, -0.45, 0.45, 1.3))]
        self.play(*[p.animate(path_arc=0.3).scale(0.6).move_to(q) for p, q in zip(rest, landing)], FadeOut(no_ev), run_time=1.0)
        solo = human(height=1.5).move_to([4.4, -3.3, 0], aligned_edge=DOWN)
        solo_cloth = garment(0.6, 0.4).move_to(solo.hand(1) + RIGHT * 0.1)
        self.until("used to learn")
        self.play(FadeIn(solo, shift=LEFT * 0.2), FadeIn(solo_cloth), run_time=0.6)
        self.until("ordinary")
        self.play(FadeIn(bin_name[1], shift=UP * 0.1), run_time=0.5)
        self.play(Rotate(solo_cloth, 0.5), rate_func=there_and_back, run_time=max(self.left() - 0.2, 0.5))

        ## So a SIP is aligned in time and space, labels the interaction explicitly, and only
        ## lets past, local information into the inputs. The next video covers the policy
        ## that learns from it: SwarmVLA.
        # VISUAL: SIP packet summary; arrow to "part 2: SwarmVLA".
        self.play(FadeOut(VGroup(pieces, pieces_name, packed, bin_shape, bin_name, solo, solo_cloth)), run_time=0.6)
        big = packet(3.0, 2.0).move_to([-4.2, 0.4, 0])
        points = VGroup(
            VGroup(check(0.3), Text("aligned in time and space", font_size=26)).arrange(RIGHT, buff=0.25),
            VGroup(check(0.3), Text("labels the interaction explicitly", font_size=26)).arrange(RIGHT, buff=0.25),
            VGroup(check(0.3), Text("inputs: only past, local information", font_size=26)).arrange(RIGHT, buff=0.25),
        ).arrange(DOWN, buff=0.4, aligned_edge=LEFT).move_to([1.6, 0.9, 0])
        self.play(FadeIn(big, scale=0.8), run_time=0.6)
        for p, cue in zip(points, ("aligned in time", "labels the interaction", "only lets past")):
            self.until(cue)
            self.play(ShowCreation(p[0]), FadeIn(p[1], shift=RIGHT * 0.15), run_time=0.6)
        nxt = card("part 2: SwarmVLA", ROBOT, 28, height=0.7).move_to([2.6, -2.4, 0])
        nxt_arrow = Arrow(big.get_bottom() + DOWN * 0.1, nxt.get_left(), buff=0.15, path_arc=0.5).set_color(GREY_A)
        self.until("The next video")
        self.play(GrowArrow(nxt_arrow), FadeIn(nxt, shift=RIGHT * 0.2), run_time=0.8)
        self.until("SwarmVLA")
        self.play(Indicate(nxt, color=ROBOT, scale_factor=1.1), run_time=max(min(self.left() - 0.1, 0.9), 0.4))
