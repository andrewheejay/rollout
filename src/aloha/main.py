"""ALOHA and ACT (Zhao, Kumar, Levine and Finn, 2023), explained: how two pairs of cheap
arms learned millimetre work from ten minutes of demonstrations.

Each class is one clip. Each `##` line is the narration for the beat below it.
The voice sets the timing: a beat lasts at least as long as its line, and
self.until("words") cues an animation to the moment those words are spoken.

Render order: intro, puppet, drift, chunks, ensemble, style, results, outro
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
    as a stroke six units tall, which also throws off anything aligned to the text."""
    if "$" in text:
        kwargs["t2f"] = {**kwargs.get("t2f", {}), "$": "Helvetica Neue"}
    return _Text(text, *args, **kwargs)

# Two colours carry the whole video, as in the DAgger video before it.
EXPERT = "#FF9F5A"  # warm: the person, their hands on the leader arms, and every demonstration
COPY = MINT  # cool: the learned policy, and the arms when it is the one moving them
STEEL = "#7D838C"  # the arms themselves
GOLD = "#D4B24C"  # the battery
FAIL = "#E06C6C"


# ---------------------------------------------------------------- shared pieces


def direction(angle):
    return np.array([np.cos(angle), np.sin(angle), 0.0])


def joint_points(base, angles, lengths):
    """Where each joint of a planar arm sits, and the heading of its last link."""
    points = [np.array(base, dtype=float)]
    heading = 0.0
    for angle, length in zip(angles, lengths):
        heading += angle
        points.append(points[-1] + length * direction(heading))
    return points, heading


def near(value, reference):
    """value moved by whole turns to sit closest to reference, so a joint never spins the long way."""
    return value + TAU * np.round((reference - value) / TAU)


class Arm:
    """A robot arm seen from the side: two long links, a wrist and a two-finger gripper.

    Its joint angles live in ValueTrackers, so arms can share them: a follower made with
    the leader's trackers turns every joint to the same angle as the leader.
    """

    def __init__(self, base, angles=(1.2, -1.6, -1.2), lengths=(2.0, 1.8, 0.3), scale=1.0,
                 body=STEEL, accent=COPY, grip=1.0, mount=True, joints=None, grip_tracker=None):
        self.base = np.array(base, dtype=float)
        self.lengths = [length * scale for length in lengths]
        self.scale = scale
        self.joints = joints or [ValueTracker(a) for a in angles]
        self.grip = grip_tracker or ValueTracker(grip)
        self.body = body
        self.accent = accent
        self.mount = mount
        self.mob = always_redraw(self.draw)

    def angles(self):
        return [j.get_value() for j in self.joints]

    def points(self, angles=None):
        return joint_points(self.base, self.angles() if angles is None else angles, self.lengths)

    def hand(self, angles=None):
        """The point between the fingertips, where a held object sits."""
        points, heading = self.points(angles)
        return points[-1] + direction(heading) * 0.24 * self.scale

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
        """Joint angles that put the hand at target with the gripper pointing along pitch."""
        l1, l2, l3 = self.lengths
        wrist = np.array(target, dtype=float) - direction(pitch) * (l3 + 0.24 * self.scale)
        v = wrist - self.base
        r = np.clip(np.linalg.norm(v[:2]), abs(l1 - l2) + 1e-3, l1 + l2 - 1e-3)
        bend = elbow * np.arccos(np.clip((r * r - l1 * l1 - l2 * l2) / (2 * l1 * l2), -1, 1))
        shoulder = np.arctan2(v[1], v[0]) - np.arctan2(l2 * np.sin(bend), l1 + l2 * np.cos(bend))
        wrist_angle = pitch - shoulder - bend
        return [near(a, c) for a, c in zip((shoulder, bend, wrist_angle), self.angles())]

    def pose(self, target, pitch=-PI / 2, elbow=1, grip=None):
        """Jump straight to a pose, for setting up a scene."""
        for j, v in zip(self.joints, self.solve(target, pitch, elbow)):
            j.set_value(v)
        if grip is not None:
            self.grip.set_value(grip)
        return self

    def to(self, target, pitch=-PI / 2, elbow=1, grip=None):
        """Animations that move the arm to a pose, joint by joint."""
        anims = [j.animate.set_value(v) for j, v in zip(self.joints, self.solve(target, pitch, elbow))]
        if grip is not None:
            anims.append(self.grip.animate.set_value(grip))
        return anims


def freeze(*arms):
    """Stop redrawing, so the arms can be faded or dimmed like any other picture."""
    for arm in arms:
        arm.mob.clear_updaters()


def carry(thing, arm):
    thing.add_updater(lambda m: m.move_to(arm.hand()))
    return thing


def card(text, color, font_size=24, width=None, height=0.56):
    """A rounded label in one of the two colours."""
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


def table(y, x0=-7.2, x1=7.2):
    top = Line([x0, y, 0], [x1, y, 0]).set_stroke(GREY_C, 3)
    below = Rectangle(width=x1 - x0, height=4.0).set_stroke(width=0).set_fill("#121212", 1)
    below.move_to([(x0 + x1) / 2, y - 2.0, 0])
    return VGroup(below, top)


def tv_remote(width=2.4, height=0.32, slot_at=0.5, slot_w=0.36):
    """A TV remote lying on the table, seen from the side, with an open battery slot."""
    body = RoundedRectangle(width=width, height=height, corner_radius=0.1).set_fill("#2B2F36", 1).set_stroke(GREY_B, 1.5)
    recess = Rectangle(width=slot_w, height=0.22).set_fill("#090909", 1).set_stroke(GREY_C, 1)
    recess.move_to(body.get_top() + DOWN * 0.11 + RIGHT * slot_at)
    buttons = VGroup(
        *[RoundedRectangle(width=0.16, height=0.06, corner_radius=0.03).set_fill(GREY_B, 1).set_stroke(width=0) for _ in range(4)]
    ).arrange(RIGHT, buff=0.12)
    buttons.move_to(body.get_top() + UP * 0.03 + LEFT * 0.5)
    return VGroup(body, recess, buttons)


def battery(radius=0.13):
    """A battery seen end-on."""
    can = Circle(radius=radius).set_fill(GOLD, 1).set_stroke("#8A7228", 1.5)
    cap = Circle(radius=radius * 0.45).set_fill("#8A7228", 1).set_stroke(width=0)
    return VGroup(can, cap)


def webcam(color=GREY_A):
    body = RoundedRectangle(width=0.5, height=0.3, corner_radius=0.08).set_fill("#1A1A1A", 1).set_stroke(color, 2)
    lens = Circle(radius=0.09).set_fill(color, 0.6).set_stroke(color, 1.5).move_to(body)
    stand = Line(body.get_bottom(), body.get_bottom() + DOWN * 0.14).set_stroke(color, 2)
    return VGroup(body, lens, stand)


def view_thumb(w=1.3, h=0.8, seed=0):
    """A camera picture of the workspace: table, an object or two, the grippers coming in."""
    rng = np.random.default_rng(seed)
    frame = Rectangle(width=w, height=h).set_fill("#10151A", 1).set_stroke(GREY_B, 1.5)
    top = Rectangle(width=w, height=h * 0.48).set_fill("#2A2A2A", 1).set_stroke(width=0)
    top.align_to(frame, DOWN).align_to(frame, LEFT)
    things = VGroup()
    for color in (GREY_B, GOLD):
        thing = RoundedRectangle(width=w * rng.uniform(0.1, 0.18), height=h * rng.uniform(0.1, 0.16), corner_radius=0.02)
        thing.set_fill(color, 1).set_stroke(width=0)
        things.add(thing.move_to(frame.get_center() + np.array([w * rng.uniform(-0.3, 0.3), -h * rng.uniform(0.08, 0.3), 0])))
    reach = rng.uniform(0.25, 0.45)
    arms = VGroup(
        Line(frame.get_corner(UL) + DOWN * h * 0.15, frame.get_center() + np.array([-w * 0.12, h * (0.3 - reach), 0])),
        Line(frame.get_corner(UR) + DOWN * h * 0.15, frame.get_center() + np.array([w * 0.12, h * (0.3 - reach), 0])),
    ).set_stroke(STEEL, 4)
    return VGroup(frame, top, things, arms)


def cameras_grid(w=1.3, h=0.8, labels=True):
    views = VGroup(*[view_thumb(w, h, seed=k) for k in range(4)]).arrange_in_grid(2, 2, buff=0.18)
    group = VGroup(views)
    if labels:
        names = VGroup(
            *[Text(name, font_size=16).set_color(GREY_B).next_to(v, DOWN, buff=0.06) for v, name in zip(views, ("top", "front", "left wrist", "right wrist"))]
        )
        group.add(names)
    return group


def network(color=COPY, width=1.7, height=1.2):
    """A small neural network in a box."""
    box = RoundedRectangle(width=width, height=height, corner_radius=0.15)
    box.set_stroke(color, 2).set_fill(color, 0.08)
    columns = VGroup(
        *[VGroup(*[Dot(radius=0.05) for _ in range(k)]).arrange(DOWN, buff=0.14) for k in (4, 5, 2)]
    ).arrange(RIGHT, buff=0.38)
    columns.set_color(color).move_to(box)
    wires = VGroup(
        *[
            Line(a.get_center(), b.get_center()).set_stroke(color, 1, opacity=0.35)
            for first, second in zip(columns, columns[1:])
            for a in first
            for b in second
        ]
    )
    return VGroup(box, wires, columns)


def cells(n, color, side=0.16, buff=0.03, direction=DOWN, opacity=0.8):
    """A column (or row) of n small squares: a vector of numbers."""
    group = VGroup(*[Square(side_length=side) for _ in range(n)]).arrange(direction, buff=buff)
    return group.set_stroke(color, 1).set_fill(color, opacity)


def ticks(n, width, height=0.3, color=GREY_B, stroke=1.2):
    """n thin marks spread across `width`: one per decision."""
    xs = np.linspace(-width / 2, width / 2, n)
    return VGroup(*[Line([x, -height / 2, 0], [x, height / 2, 0]) for x in xs]).set_stroke(color, stroke)


def schematic_note(text):
    return Text(text, font_size=16).set_color(GREY_C)


def shirt(color=GREY_B, scale=1.0):
    """A shirt laid flat, with a button placket."""
    outline = Polygon(
        [-0.35, 0.6, 0], [-0.95, 0.3, 0], [-0.75, -0.05, 0], [-0.5, 0.08, 0], [-0.5, -0.8, 0],
        [0.5, -0.8, 0], [0.5, 0.08, 0], [0.75, -0.05, 0], [0.95, 0.3, 0], [0.35, 0.6, 0],
        [0.15, 0.45, 0], [-0.15, 0.45, 0],
    ).set_stroke(color, 3).set_fill(color, 0.1)
    placket = Line([0, 0.45, 0], [0, -0.8, 0]).set_stroke(color, 2)
    buttons = VGroup(*[Circle(radius=0.035).set_fill(color, 1).set_stroke(width=0).move_to([0.06, y, 0]) for y in (0.3, 0.05, -0.2, -0.45)])
    return VGroup(outline, placket, buttons).scale(scale)


def zip_tie(color=GREY_A):
    strap = RoundedRectangle(width=1.5, height=0.08, corner_radius=0.04).set_fill(color, 1).set_stroke(width=0)
    head = Square(side_length=0.2).set_fill(color, 1).set_stroke(width=0).next_to(strap, RIGHT, buff=0)
    hole = Rectangle(width=0.05, height=0.1).set_fill(BLACK, 1).set_stroke(width=0).move_to(head)
    return VGroup(strap, head, hole).rotate(0.25)


def ram_stick():
    board = Rectangle(width=1.5, height=0.42).set_fill("#2F5D46", 1).set_stroke(GREY_B, 1)
    chips = VGroup(*[Rectangle(width=0.22, height=0.2).set_fill("#151515", 1).set_stroke(width=0) for _ in range(4)]).arrange(RIGHT, buff=0.1)
    chips.move_to(board).shift(UP * 0.04)
    pins = VGroup(*[Rectangle(width=0.03, height=0.07).set_fill(GOLD, 1).set_stroke(width=0) for _ in range(22)]).arrange(RIGHT, buff=0.03)
    pins.next_to(board.get_bottom(), UP, buff=0.0)
    return VGroup(board, chips, pins)


def paddle():
    blade = Circle(radius=0.32).set_fill("#B54A4A", 1).set_stroke(width=0)
    handle = RoundedRectangle(width=0.1, height=0.42, corner_radius=0.04).set_fill("#8A6A48", 1).set_stroke(width=0)
    handle.next_to(blade, DOWN, buff=-0.04)
    ball = Circle(radius=0.07).set_fill(WHITE, 1).set_stroke(width=0).move_to(blade.get_top() + UP * 0.45 + RIGHT * 0.08)
    return VGroup(handle, blade, ball).rotate(-0.3)


def wheeled_base(width=2.6):
    deck = RoundedRectangle(width=width, height=0.5, corner_radius=0.08).set_fill("#26292E", 1).set_stroke(GREY_B, 2)
    wheels = VGroup(*[Circle(radius=0.2).set_fill("#111111", 1).set_stroke(GREY_B, 2) for _ in range(2)]).arrange(RIGHT, buff=width - 0.9)
    wheels.next_to(deck, DOWN, buff=-0.12)
    column = Rectangle(width=0.18, height=1.6).set_fill(STEEL, 1).set_stroke(width=0).next_to(deck, UP, buff=0).shift(LEFT * 0.6)
    tray = RoundedRectangle(width=1.8, height=0.12, corner_radius=0.04).set_fill(STEEL, 1).set_stroke(width=0)
    tray.next_to(column, UP, buff=0).shift(RIGHT * 0.5)
    return VGroup(column, tray, deck, wheels)


def bars_chart(values, labels, colors, height=3.0, width=0.62, buff=0.55, top=25):
    """Vertical bars, out of `top`, with a label under each and the value above."""
    group = VGroup()
    for value, label, color in zip(values, labels, colors):
        frame = Rectangle(width=width, height=height).set_stroke(GREY_D, 1).set_fill(GREY_E, 0.4)
        bar = Rectangle(width=width, height=max(height * value / top, 0.001)).set_stroke(width=0).set_fill(color, 0.9)
        bar.align_to(frame, DOWN)
        name = Text(label, font_size=18).set_color(GREY_A).next_to(frame, DOWN, buff=0.18)
        number = Text(str(value), font_size=26).set_color(color).next_to(bar, UP, buff=0.1)
        column = VGroup(frame, bar, name, number)
        column.bar, column.number, column.name = bar, number, name
        group.add(column)
    group.arrange(RIGHT, buff=buff, aligned_edge=DOWN)
    return group


# ------------------------------------------------------------------------ clips


class intro(Narrated, InteractiveScene, Scene2D):
    def construct(self):
        T = -2.3
        floor = table(T)
        slot_x = 0.7
        remote = tv_remote(slot_at=slot_x - 0.2).move_to([0.2, T + 0.16, 0])
        cell = battery().move_to([2.5, T + 0.13, 0])
        left = Arm([-3.5, T, 0]).pose([-2.3, T + 1.7, 0], elbow=-1, grip=0.3)
        right = Arm([4.0, T, 0]).pose([3.0, T + 1.7, 0], elbow=1, grip=1.0)
        names = VGroup(
            Text("battery", font_size=20).set_color(GREY_B).next_to(cell, DOWN, buff=0.35),
            Text("TV remote", font_size=20).set_color(GREY_B).next_to(remote, DOWN, buff=0.35),
        )

        ## Two robot arms pick up a battery, set it in the slot of a TV remote, and push it
        ## in. One arm holds the remote down while the other presses.
        self.play(FadeIn(floor), FadeIn(remote), FadeIn(cell), FadeIn(names), run_time=0.8)
        self.add(left.mob, right.mob)
        self.play(*right.to([2.5, T + 0.75, 0]), run_time=0.9)
        self.play(*right.to([2.5, T + 0.13, 0]), run_time=0.5)
        self.play(right.grip.animate.set_value(0.62), FadeOut(names[0]), run_time=0.3)
        carry(cell, right)
        self.play(*right.to([1.9, T + 1.25, 0]), run_time=0.7)
        self.play(*right.to([slot_x, T + 0.95, 0]), run_time=0.7)
        self.until("set it in")
        self.play(*right.to([slot_x, T + 0.4, 0]), run_time=0.6)
        self.play(right.grip.animate.set_value(1.0), run_time=0.25)
        cell.clear_updaters()
        self.play(*right.to([slot_x, T + 1.0, 0], grip=0.0), run_time=0.5)
        self.until("One arm")
        self.play(*left.to([-0.6, T + 0.85, 0], elbow=-1, grip=0.0), run_time=0.7)
        self.play(*left.to([-0.6, T + 0.39, 0], elbow=-1), remote.animate.shift(DOWN * 0.01), run_time=0.4)
        self.until("the other presses")
        self.play(*right.to([slot_x, T + 0.55, 0]), run_time=0.45)
        self.play(*right.to([slot_x, T + 0.42, 0]), cell.animate.move_to([slot_x, T + 0.23, 0]), run_time=0.45)
        self.playw(Flash(cell.get_center(), color=COPY, flash_radius=0.3, line_length=0.18), run_time=0.6, wait=0.2)

        ## Nobody is controlling them. A neural network watches through four webcams and
        ## moves both arms, and in the paper's tests it got this right twenty-four times out
        ## of twenty-five.
        net = network().scale(0.85).move_to(UP * 1.45 + LEFT * 0.9)
        net_label = Text("neural network", font_size=20).set_color(COPY).next_to(net, LEFT, buff=0.3)
        cams = VGroup(*[webcam() for _ in range(4)]).arrange(RIGHT, buff=0.45).move_to(UP * 3.25 + LEFT * 0.9)
        cams_label = Text("4 webcams", font_size=20).set_color(GREY_A).next_to(cams, LEFT, buff=0.35)
        feeds = VGroup(*[Line(c.get_bottom() + DOWN * 0.02, net.get_top(), buff=0.05).set_stroke(GREY_B, 1.5, opacity=0.7) for c in cams])
        commands = VGroup(
            DashedLine(net.get_bottom(), left.points()[0][1], dash_length=0.08),
            DashedLine(net.get_bottom(), right.points()[0][1], dash_length=0.08),
        ).set_stroke(COPY, 2, opacity=0.8)
        tally = VGroup(*[Square(side_length=0.24) for _ in range(25)]).arrange_in_grid(5, 5, buff=0.07)
        tally.set_stroke(GREY_C, 1).set_fill(GREY_E, 1).move_to(RIGHT * 5.0 + UP * 2.0)
        tally_label = VGroup(
            Text("24 of 25", font_size=36).set_color(COPY),
            Text("in the paper's tests", font_size=18).set_color(GREY_B),
        ).arrange(DOWN, buff=0.1).next_to(tally, DOWN, buff=0.3)
        self.until("A neural network")
        self.play(FadeIn(net, scale=0.9), FadeIn(net_label), run_time=0.7)
        self.until("four webcams")
        self.play(LaggedStart(*[FadeIn(c, shift=DOWN * 0.15) for c in cams], lag_ratio=0.15), FadeIn(cams_label), ShowCreation(feeds), run_time=0.9)
        self.until("moves both arms")
        self.play(ShowCreation(commands), run_time=0.6)
        self.until("twenty-four")
        self.add(tally)
        self.play(
            LaggedStart(*[t.animate.set_fill(COPY, 1).set_stroke(COPY) for t in tally[:24]], lag_ratio=0.03),
            tally[24].animate.set_stroke(WHITE, 1.5),
            FadeIn(tally_label, shift=UP * 0.15),
            run_time=1.3,
        )
        self.wait(0.3)

        ## That's surprising, because the arms are cheap. On the spec sheet, the arms doing
        ## the work are accurate to only five to eight millimetres, and the paper notes that
        ## millimetres of error would mean failure.
        self.play(FadeOut(VGroup(net, net_label, cams, cams_label, feeds, commands, tally, tally_label)), run_time=0.6)
        cheap = Text("cheap arms", font_size=40).move_to(UP * 2.6 + LEFT * 4.3)
        self.play(FadeIn(cheap, shift=UP * 0.2))
        spot = np.array([slot_x, T + 0.23, 0])
        ring = Circle(radius=0.36).move_to(spot).set_stroke(GREY_A, 2)
        inset_center = np.array([1.6, 1.55, 0])
        lens = Circle(radius=1.45).move_to(inset_center).set_stroke(GREY_A, 2).set_fill(BLACK, 1)
        links = VGroup(
            Line(ring.point_at_angle(PI * 0.75), lens.point_at_angle(PI * 1.2)),
            Line(ring.point_at_angle(PI * 0.25), lens.point_at_angle(PI * 1.8)),
        ).set_stroke(GREY_A, 1.5, opacity=0.6)
        zoom = 4.0  # the battery's 14.5 mm becomes 1.04 units: 1 mm is about 0.072 units
        mm = 0.13 * 2 * zoom / 14.5
        walls = Rectangle(width=0.36 * zoom, height=0.22 * zoom).set_fill("#090909", 1).set_stroke(GREY_C, 2)
        walls.move_to(inset_center + DOWN * 0.25)
        big_cell = battery(0.13 * zoom).move_to(walls.get_center() + UP * (0.13 * zoom - 0.11 * zoom))
        miss = Annulus(inner_radius=5 * mm, outer_radius=8 * mm).set_fill(COPY, 0.3).set_stroke(COPY, 1.5)
        miss.move_to(big_cell)
        cross = VGroup(Line(LEFT * 0.15, RIGHT * 0.15), Line(DOWN * 0.15, UP * 0.15)).set_stroke(WHITE, 2).move_to(big_cell)
        spec = VGroup(
            Text("accuracy on the spec sheet", font_size=20).set_color(GREY_A),
            Text("5–8 mm", font_size=40).set_color(COPY),
        ).arrange(DOWN, buff=0.12).move_to(RIGHT * 5.0 + UP * 2.2)
        scale_bar = VGroup(Line(LEFT * 2.5 * mm, RIGHT * 2.5 * mm).set_stroke(WHITE, 3), Text("5 mm", font_size=16).set_color(GREY_A))
        scale_bar[1].next_to(scale_bar[0], DOWN, buff=0.08)
        scale_bar.next_to(lens, DOWN, buff=-0.62).shift(RIGHT * 0.75)
        quote = VGroup(
            Text("“Millimeters of error would", font_size=22),
            Text("lead to task failure.”", font_size=22),
            Text("Zhao et al., 2023", font_size=16).set_color(GREY_B),
        ).arrange(DOWN, buff=0.1).move_to(RIGHT * 5.0 + UP * 0.75)
        self.until("On the spec sheet")
        self.play(ShowCreation(ring), run_time=0.4)
        self.play(GrowFromPoint(lens, spot), ShowCreation(links), run_time=0.7)
        self.play(FadeIn(walls), FadeIn(big_cell), FadeIn(cross), run_time=0.5)
        self.until("five to eight")
        self.play(FadeIn(miss, scale=0.6), FadeIn(spec, shift=LEFT * 0.2), FadeIn(scale_bar), run_time=0.8)
        self.until("millimetres of error")
        self.playw(FadeIn(quote, shift=UP * 0.15), wait=0.3)

        ## The whole system, with four arms, four webcams and a few 3D-printed parts, cost
        ## less than twenty thousand dollars. The authors put one high-end two-handed system
        ## at four hundred thousand or more.
        freeze(left, right)
        workshop = VGroup(floor, remote, names[1], cell, left.mob, right.mob, ring, links, lens, walls, big_cell, miss, cross, scale_bar)
        self.play(FadeOut(VGroup(cheap, spec, quote)), Transform(workshop, dim(workshop, 0.15)), run_time=0.7)
        rows = [
            ("2 follower arms (ViperX)", "about $5,600 each"),
            ("2 leader arms (WidowX)", "$3,300 each"),
            ("4 webcams, 3D-printed parts, a frame", ""),
        ]
        items = VGroup()
        for name, price in rows:
            items.add(VGroup(Text(name, font_size=26), Text(price, font_size=26).set_color(GREY_A)))
        items.arrange(DOWN, buff=0.3, aligned_edge=LEFT)
        for item in items:
            item[1].move_to([2.0, item[0].get_y(), 0], aligned_edge=LEFT)
        rule = Line(LEFT * 3.6, RIGHT * 4.8).set_stroke(GREY_C, 1.5)
        total = VGroup(Text("the whole system", font_size=30), Text("under $20,000", font_size=40).set_color(COPY))
        items.move_to(UP * 1.9, aligned_edge=LEFT).set_x(-3.6, direction=LEFT)
        rule.next_to(items, DOWN, buff=0.35).set_x(-3.6, direction=LEFT)
        total[0].next_to(rule, DOWN, buff=0.4).set_x(-3.6, direction=LEFT)
        total[1].move_to([2.0, total[0].get_y(), 0], aligned_edge=LEFT)
        self.until("four arms")
        self.play(LaggedStart(*[FadeIn(i, shift=UP * 0.15) for i in items], lag_ratio=0.35), run_time=1.6)
        self.until("less than")
        self.play(ShowCreation(rule), FadeIn(total, shift=UP * 0.15), run_time=0.7)
        # Then the same money as a bar, against a top-end two-handed system
        unit = 11.0 / 400_000
        cheap_bar = Rectangle(width=20_000 * unit, height=0.45).set_stroke(width=0).set_fill(COPY, 1)
        dear_bar = Rectangle(width=400_000 * unit, height=0.45).set_stroke(width=0).set_fill(GREY_B, 1)
        VGroup(cheap_bar, dear_bar).arrange(DOWN, buff=0.85, aligned_edge=LEFT).move_to([-6.0, -0.7, 0], aligned_edge=LEFT)
        cheap_label = Text("ALOHA: under $20,000", font_size=22).set_color(COPY).next_to(cheap_bar, RIGHT, buff=0.25)
        dear_label = Text("a high-end two-handed system: $400,000 or more", font_size=22).set_color(GREY_A)
        dear_label.next_to(dear_bar, UP, buff=0.15).align_to(dear_bar, LEFT)
        source = Text("the authors' estimate for the Shadow Teleoperation System", font_size=16).set_color(GREY_C)
        source.next_to(dear_bar, DOWN, buff=0.15).align_to(dear_bar, LEFT)
        self.until("The authors put")
        self.play(FadeOut(VGroup(items, rule)), total.animate.move_to(UP * 2.3), run_time=0.5)
        self.play(GrowFromEdge(cheap_bar, LEFT), FadeIn(cheap_label), run_time=0.6)
        self.until("four hundred")
        self.playw(GrowFromEdge(dear_bar, LEFT), FadeIn(dear_label), FadeIn(source), run_time=1.2, wait=0.4)

        ## It comes from a 2023 paper by Tony Zhao, Vikash Kumar, Sergey Levine and Chelsea
        ## Finn. The hardware is called ALOHA, and the learning method is ACT.
        title = VGroup(
            Text("Learning Fine-Grained Bimanual Manipulation", font_size=36),
            Text("with Low-Cost Hardware", font_size=36),
        ).arrange(DOWN, buff=0.16)
        authors = Text("Tony Z. Zhao, Vikash Kumar, Sergey Levine, Chelsea Finn", font_size=26)
        where = Text("Stanford · UC Berkeley · Meta · 2023", font_size=22).set_color(GREY_B)
        paper = VGroup(title, authors, where).arrange(DOWN, buff=0.35).move_to(UP * 1.6)
        aloha = VGroup(
            Text("ALOHA", font_size=72).set_color(EXPERT),
            Text("the hardware", font_size=22).set_color(GREY_A),
        ).arrange(DOWN, buff=0.2)
        act = VGroup(
            Text("ACT", font_size=72).set_color(COPY),
            Text("the learning method", font_size=22).set_color(GREY_A),
        ).arrange(DOWN, buff=0.2)
        VGroup(aloha, act).arrange(RIGHT, buff=2.6).move_to(DOWN * 1.5)
        self.play(FadeOut(VGroup(workshop, total, cheap_bar, dear_bar, cheap_label, dear_label, source)), run_time=0.6)
        self.play(FadeIn(title, shift=UP * 0.2), run_time=0.8)
        self.until("Tony Zhao")
        self.play(FadeIn(authors, shift=UP * 0.2), FadeIn(where, shift=UP * 0.2))
        self.until("called ALOHA")
        self.play(Write(aloha[0]), FadeIn(aloha[1]), run_time=0.8)
        self.until("is ACT")
        self.playw(Write(act[0]), FadeIn(act[1]), run_time=0.8, wait=0.3)

        ## Cheap hardware for collecting demonstrations, and a simple idea for learning from
        ## them. Both spread through robot learning, so let's see how they work.
        ideas = VGroup(
            Text("cheap hardware for", font_size=26), Text("collecting demonstrations", font_size=26),
        ).arrange(DOWN, buff=0.12).set_color(EXPERT)
        learn = VGroup(
            Text("a simple idea for", font_size=26), Text("learning from them", font_size=26),
        ).arrange(DOWN, buff=0.12).set_color(COPY)
        self.play(FadeOut(paper, shift=UP * 0.3), VGroup(aloha, act).animate.move_to(UP * 0.9), run_time=0.8)
        ideas.next_to(aloha, DOWN, buff=0.6)
        learn.next_to(act, DOWN, buff=0.6)
        spread = Text("both spread through robot learning", font_size=28).set_color(GREY_A)
        self.play(FadeOut(aloha[1]), FadeIn(ideas, shift=UP * 0.2))
        self.until("a simple idea")
        self.play(FadeOut(act[1]), FadeIn(learn, shift=UP * 0.2))
        spread.next_to(VGroup(ideas, learn), DOWN, buff=0.9)
        self.until("Both spread")
        self.play(FadeIn(spread, shift=UP * 0.2))
        self.until("how they work")
        self.play(FadeOut(VGroup(aloha[0], act[0], ideas, learn, spread), shift=UP * 0.3), run_time=1.0)


class puppet(Narrated, InteractiveScene, Scene2D):
    def construct(self):
        T = -2.6
        floor = table(T)
        lead_base = np.array([-4.4, T, 0])
        leader = Arm(lead_base, scale=0.75, body=GREY_B, accent=EXPERT).pose(lead_base + np.array([1.4, 0.9, 0]), elbow=-1, grip=0.6)
        follower = Arm([0.2, T, 0], scale=1.35, accent=EXPERT, joints=leader.joints, grip_tracker=leader.grip)
        who = person(1.1, EXPERT).move_to([-6.4, -1.0, 0])
        hold = always_redraw(
            lambda: DashedLine(who[1].get_right() + UP * 0.1, leader.points()[0][-1], dash_length=0.08).set_stroke(EXPERT, 2, opacity=0.8)
        )
        leader_name = Text("leader", font_size=24).set_color(EXPERT).next_to(lead_base, DOWN, buff=0.35)
        pair_note = Text("one of two, one for each hand", font_size=16).set_color(GREY_B).next_to(leader_name, DOWN, buff=0.1)
        follower_name = Text("follower", font_size=24).set_color(GREY_A).next_to([0.2, T, 0], DOWN, buff=0.35)
        moves = [lead_base + np.array(offset) for offset in ([1.2, 1.4, 0], [0.7, 1.8, 0], [1.5, 0.8, 0], [1.0, 1.2, 0])]

        ## First, the demonstrations. A person holds two small arms, the leaders, and moves
        ## them by hand.
        self.play(FadeIn(floor), run_time=0.5)
        self.until("A person")
        self.add(leader.mob)
        self.play(FadeIn(who, shift=RIGHT * 0.2), FadeIn(leader_name), FadeIn(pair_note), run_time=0.7)
        self.add(hold)
        self.until("moves them")
        self.play(*leader.to(moves[0], elbow=-1, pitch=-PI / 2 + 0.3), run_time=1.0)
        self.play(*leader.to(moves[1], elbow=-1, pitch=-PI / 2 - 0.2), run_time=1.0)

        ## Two bigger arms, the followers, copy them joint by joint. Fifty times a second,
        ## each follower joint turns to the same angle as the matching leader joint.
        self.add(follower.mob)
        self.play(FadeIn(follower_name), run_time=0.5)
        self.play(*leader.to(moves[2], elbow=-1, pitch=-PI / 2 + 0.4, grip=0.2), run_time=1.1)
        self.play(*leader.to(moves[3], elbow=-1, pitch=-PI / 2, grip=0.8), run_time=1.0)

        def angle_marks(arm):
            points, _ = arm.points()
            a1, a2, _ = arm.angles()
            s = arm.scale
            shoulder = Arc(start_angle=0, angle=a1, radius=0.55 * s, arc_center=points[0]).set_stroke(EXPERT, 4)
            elbow = Arc(start_angle=a1, angle=a2, radius=0.45 * s, arc_center=points[1]).set_stroke(EXPERT, 4)
            base_line = DashedLine(points[0], points[0] + RIGHT * 0.8 * s, dash_length=0.05).set_stroke(GREY_B, 1.5)
            reach = DashedLine(points[1], points[1] + direction(a1) * 0.7 * s, dash_length=0.05).set_stroke(GREY_B, 1.5)
            return VGroup(base_line, reach, shoulder, elbow)

        marks = VGroup(always_redraw(lambda: angle_marks(leader)), always_redraw(lambda: angle_marks(follower)))
        same = Text("same angles", font_size=26).set_color(EXPERT).move_to(UP * 3.0 + LEFT * 2.0)
        rate = Text("50 times a second", font_size=22).set_color(GREY_A).next_to(same, DOWN, buff=0.15)
        self.until("Fifty times")
        self.add(marks)
        self.play(FadeIn(same, shift=DOWN * 0.15), FadeIn(rate), run_time=0.6)
        self.play(*leader.to(moves[0], elbow=-1, pitch=-PI / 2 + 0.3), run_time=1.2)
        self.play(*leader.to(moves[2], elbow=-1, pitch=-PI / 2 + 0.4), run_time=max(self.left() - 0.3, 1.2))

        ## Many systems instead track a person's hand and solve for joint angles that put the
        ## robot's hand in the same place. Near awkward poses, that step often fails. Copying
        ## the angles skips it.
        for m in marks:
            m.clear_updaters()
        hold.clear_updaters()
        freeze(leader, follower)
        rig = VGroup(floor, leader.mob, follower.mob, who, hold, marks, leader_name, pair_note, follower_name)
        self.play(FadeOut(VGroup(same, rate)), Transform(rig, dim(rig, 0.25)), run_time=0.6)
        other = VGroup(
            card("track the hand", GREY_B, 24),
            Arrow(LEFT * 0.4, RIGHT * 0.4).set_color(GREY_B),
            card("solve for joint angles", GREY_B, 24),
            Arrow(LEFT * 0.4, RIGHT * 0.4).set_color(GREY_B),
            card("often fails near awkward poses", FAIL, 24),
        ).arrange(RIGHT, buff=0.2)
        ours = VGroup(
            card("copy each joint's angle", EXPERT, 24),
            Arrow(LEFT * 0.4, RIGHT * 0.4).set_color(GREY_B),
            card("nothing to solve", EXPERT, 24),
        ).arrange(RIGHT, buff=0.2)
        heads = VGroup(Text("many systems", font_size=20).set_color(GREY_B), Text("ALOHA", font_size=20).set_color(EXPERT))
        VGroup(other, ours).arrange(DOWN, buff=0.85, aligned_edge=LEFT).move_to(UP * 1.7)
        heads[0].next_to(other, UP, buff=0.15).align_to(other, LEFT)
        heads[1].next_to(ours, UP, buff=0.15).align_to(ours, LEFT)
        self.play(FadeIn(heads[0]), FadeIn(other[0], shift=RIGHT * 0.2))
        self.until("solve for")
        self.play(GrowArrow(other[1]), FadeIn(other[2], shift=RIGHT * 0.2))
        self.until("Near awkward")
        self.play(GrowArrow(other[3]), FadeIn(other[4], shift=RIGHT * 0.2))
        self.until("Copying the angles")
        self.playw(FadeIn(heads[1]), FadeIn(ours[0], shift=RIGHT * 0.2), GrowArrow(ours[1]), FadeIn(ours[2], shift=RIGHT * 0.2), wait=0.3)

        ## With it, a person can thread a zip tie, plug memory into a computer, even juggle a
        ## ping-pong ball. As far as the authors knew, no teleoperation system costing five
        ## to ten times as much could do these.
        skills = VGroup()
        for picture, words in ((zip_tie(), "thread a zip tie"), (ram_stick(), "insert computer memory"), (paddle(), "juggle a ping-pong ball")):
            frame = RoundedRectangle(width=3.3, height=2.3, corner_radius=0.15).set_stroke(EXPERT, 1.5).set_fill(EXPERT, 0.06)
            picture.move_to(frame).shift(UP * 0.25)
            label = Text(words, font_size=22).next_to(frame.get_bottom(), UP, buff=0.25)
            skills.add(VGroup(frame, picture, label))
        skills.arrange(RIGHT, buff=0.4).move_to(UP * 0.6)
        caveat = Text("as far as the authors knew, not shown by systems costing 5–10× as much", font_size=22).set_color(GREY_A)
        caveat.next_to(skills, DOWN, buff=0.5)
        self.play(FadeOut(VGroup(rig, other, ours, heads)), run_time=0.5)
        self.play(FadeIn(skills[0], shift=UP * 0.2))
        self.until("plug memory")
        self.play(FadeIn(skills[1], shift=UP * 0.2))
        self.until("even juggle")
        self.play(FadeIn(skills[2], shift=UP * 0.2))
        self.until("As far as")
        self.play(FadeIn(caveat, shift=UP * 0.15))
        ball = skills[2][1][2]
        for _ in range(max(int((self.left() - 0.2) // 0.7), 1)):
            self.play(ball.animate.shift(UP * 0.35), rate_func=there_and_back, run_time=0.7)

        ## Each demonstration records what the four cameras see, and where the person held
        ## the leader arms, fifty times a second.
        views = cameras_grid(1.6, 1.0).move_to(LEFT * 3.6 + DOWN * 0.1)
        views_label = Text("what the four cameras see", font_size=22).set_color(GREY_A).next_to(views, UP, buff=0.3)
        box = Rectangle(width=5.4, height=3.0).set_stroke(GREY_C, 1.5).move_to(RIGHT * 2.9 + DOWN * 0.1)
        rng = np.random.default_rng(7)
        traces = VGroup()
        for k in range(14):
            y0 = box.get_top()[1] - 0.2 - k * 0.2
            phase, speed, size = rng.uniform(0, TAU), rng.uniform(0.6, 1.6), rng.uniform(0.04, 0.09)
            xs = np.linspace(box.get_left()[0] + 0.1, box.get_right()[0] - 0.1, 80)
            traces.add(VMobject().set_points_smoothly([[x, y0 + size * np.sin(speed * x + phase), 0] for x in xs]))
        traces.set_stroke(EXPERT, 2)
        traces_label = Text("where the leader arms were: 14 numbers", font_size=22).set_color(EXPERT).next_to(box, UP, buff=0.3)
        tempo = Text("50 times a second", font_size=22).set_color(GREY_A).next_to(box, DOWN, buff=0.3)
        self.play(FadeOut(VGroup(skills, caveat)), run_time=0.5)
        self.play(FadeIn(views, lag_ratio=0.1), FadeIn(views_label), run_time=0.8)
        self.until("where the person")
        self.play(ShowCreation(box), FadeIn(traces_label), run_time=0.4)
        self.play(ShowCreation(traces, lag_ratio=0, rate_func=linear), run_time=max(self.time_to("fifty times"), 1.2))
        self.playw(FadeIn(tempo, shift=UP * 0.15), wait=0.3)

        ## Fifty demonstrations of a task, each eight to fourteen seconds long, add up to
        ## about ten minutes of data.
        one = VGroup(views, box, traces)
        tiles = VGroup()
        for k in range(50):
            tile = VGroup(
                Rectangle(width=0.9, height=0.42).set_stroke(EXPERT, 1).set_fill(EXPERT, 0.08),
                VMobject().set_points_smoothly([[x, 0.08 * np.sin(3 * x + k), 0] for x in np.linspace(-0.38, 0.38, 12)]).set_stroke(EXPERT, 1.5),
            )
            tiles.add(tile)
        tiles.arrange_in_grid(5, 10, buff=0.12).move_to(UP * 0.4)
        count = Text("50 demonstrations × 8–14 seconds", font_size=28).next_to(tiles, DOWN, buff=0.45)
        total = Text("about 10 minutes of data", font_size=40).set_color(EXPERT).next_to(count, DOWN, buff=0.3)
        self.play(FadeOut(VGroup(views_label, traces_label, tempo)), ReplacementTransform(one, tiles[0]), run_time=0.8)
        self.play(LaggedStart(*[FadeIn(t, scale=0.8) for t in tiles[1:]], lag_ratio=0.04), FadeIn(count), run_time=1.6)
        self.until("about ten")
        self.playw(FadeIn(total, shift=UP * 0.2), wait=0.5)


class drift(Narrated, InteractiveScene, Scene2D):
    def construct(self):
        ## Then a network learns to copy. Given the camera views and the arm positions right
        ## now, it outputs where the arms should go next. That's behaviour cloning.
        title = Text("behaviour cloning", font_size=44).to_edge(UP, buff=0.55)
        views = cameras_grid(1.2, 0.75, labels=False).move_to(LEFT * 4.6 + UP * 0.2)
        joints = VGroup(cells(14, GREY_B, side=0.12, buff=0.02, direction=RIGHT), Text("arm positions now", font_size=18).set_color(GREY_B))
        joints[1].next_to(joints[0], DOWN, buff=0.1)
        joints.next_to(views, DOWN, buff=0.45)
        net = network().move_to(RIGHT * 0.2 + UP * 0.0)
        out = VGroup(cells(14, COPY, side=0.16, buff=0.03), Text("where the arms go next", font_size=20).set_color(COPY))
        out[1].next_to(out[0], DOWN, buff=0.15)
        out.move_to(RIGHT * 4.3)
        arrows = VGroup(
            Arrow(views.get_right(), net.get_left() + UP * 0.2, buff=0.2),
            Arrow(joints.get_right(), net.get_left() + DOWN * 0.3, buff=0.2),
            Arrow(net.get_right(), out[0].get_left(), buff=0.25),
        ).set_color(GREY_B)
        self.play(Write(title), run_time=0.8)
        self.until("Given the camera")
        self.play(FadeIn(views, lag_ratio=0.1), GrowArrow(arrows[0]), FadeIn(net, scale=0.9), run_time=0.9)
        self.until("arm positions")
        self.play(FadeIn(joints, shift=UP * 0.15), GrowArrow(arrows[1]), run_time=0.6)
        self.until("it outputs")
        self.play(GrowArrow(arrows[2]), FadeIn(out, shift=RIGHT * 0.2))
        flows = VGroup(*[a.copy().set_stroke(COPY, 6) for a in arrows])
        for _ in range(max(int((self.left() - 0.2) // 1.0), 1)):
            self.play(*[ShowPassingFlash(f, time_width=0.6) for f in flows], run_time=1.0)

        ## Its weakness is compounding error. A small mistake puts the arm somewhere the
        ## demonstrations never went, where its next guess is worse. That was the subject of
        ## our video on Dagger.
        xs = np.linspace(-6.4, 6.4, 120)
        middle = lambda x: 0.35 * np.sin(0.55 * x) - 0.3
        top = [np.array([x, middle(x) + 0.35, 0]) for x in xs]
        bottom = [np.array([x, middle(x) - 0.35, 0]) for x in xs[::-1]]
        band = Polygon(*top, *bottom).set_stroke(width=0).set_fill(EXPERT, 0.22)
        band_label = Text("where the demonstrations went", font_size=22).set_color(EXPERT).move_to(LEFT * 3.6 + UP * 0.75)
        at = -2.2
        path_xs = xs[xs <= 1.9]  # by here it is 2.5 units off, near the top of the frame
        route = VMobject().set_points_smoothly(
            [np.array([x, middle(x) + 0.05 * np.sin(2.3 * x) + 0.05 * (np.exp(0.95 * max(x - at, 0)) - 1), 0]) for x in path_xs]
        ).set_stroke(COPY, 4)
        hand = Dot(radius=0.1).set_fill(COPY, 1)
        hand.add_updater(lambda m: m.move_to(route.get_end()))
        copy_label = Text("the copy", font_size=22).set_color(COPY)
        axis = Arrow(LEFT * 6.4 + DOWN * 2.4, RIGHT * 6.4 + DOWN * 2.4, buff=0).set_color(GREY_C)
        axis_label = Text("time", font_size=18).set_color(GREY_C).next_to(axis.get_end(), UP, buff=0.1).shift(LEFT * 0.3)
        self.play(FadeOut(VGroup(title, views, joints, net, out, arrows)), run_time=0.5)
        self.play(FadeIn(band), FadeIn(band_label), GrowArrow(axis), FadeIn(axis_label), run_time=0.7)
        self.until("A small mistake")
        self.add(hand)
        self.play(ShowCreation(route, rate_func=linear), run_time=max(self.time_to("That was") - 0.2, 2.5))
        hand.clear_updaters()
        copy_label.next_to(hand, UP, buff=0.2)
        self.play(Flash(hand.get_center(), color=COPY, flash_radius=0.35, line_length=0.2), FadeIn(copy_label), run_time=0.6)
        see = card("more in our DAgger video", COPY, 22).to_corner(DR, buff=0.5).shift(UP * 0.5)
        self.playw(FadeIn(see, shift=UP * 0.15), wait=0.3)

        ## Fine manipulation makes this worse. A few millimetres off on the first grasp can
        ## become more than a centimetre by the time a velcro strap has to go through a
        ## three-millimetre loop.
        mm = 0.1  # one millimetre on screen, in this picture only
        loop = Rectangle(width=25 * mm, height=3 * mm).set_stroke(GREY_A, 3).move_to(RIGHT * 4.2 + DOWN * 0.2)
        loop_label = Text("loop: 3 mm × 25 mm", font_size=22).set_color(GREY_A).next_to(loop, DOWN, buff=0.35)
        aim = DashedLine(LEFT * 6.0 + DOWN * 0.2, loop.get_left(), dash_length=0.12).set_stroke(EXPERT, 2)
        aim_label = Text("where the strap should go", font_size=20).set_color(EXPERT).next_to(aim, DOWN, buff=0.2).align_to(aim, LEFT)
        stages = [(-4.4, 0.3, "first grasp: a few mm off"), (-0.6, 0.6, "second grasp, mid-air"), (loop.get_left()[0], 1.1, "more than 10 mm off")]
        points = [np.array([-6.0, -0.2, 0])] + [np.array([x, -0.2 + off, 0]) for x, off, _ in stages]
        strap = VMobject().set_points_smoothly(points).set_stroke("#3C3C3C", 12)
        edge = strap.copy().set_stroke(GREY_B, 2)
        gaps = VGroup()
        notes = VGroup()
        for x, off, words in stages:
            low, high = np.array([x, -0.2, 0]), np.array([x, -0.2 + off, 0])
            gaps.add(VGroup(Line(low, high), Line(low + LEFT * 0.1, low + RIGHT * 0.1), Line(high + LEFT * 0.1, high + RIGHT * 0.1)).set_stroke(COPY, 3))
            notes.add(Text(words, font_size=20).set_color(COPY).next_to([x, -0.2 + off, 0], UP, buff=0.2))
        self.play(FadeOut(VGroup(band, band_label, route, hand, copy_label, axis, axis_label, see)), run_time=0.5)
        self.play(ShowCreation(loop), FadeIn(loop_label), ShowCreation(aim), FadeIn(aim_label), run_time=0.8)
        self.until("A few millimetres")
        self.play(ShowCreation(strap, rate_func=linear), ShowCreation(edge, rate_func=linear), run_time=max(self.time_to("loop") - 0.3, 2.0))
        self.play(LaggedStart(*[AnimationGroup(GrowFromCenter(g), FadeIn(n)) for g, n in zip(gaps, notes)], lag_ratio=0.4), run_time=1.4)
        self.wait(0.3)

        ## And at fifty decisions a second, a ten-second task is five hundred decisions: five
        ## hundred chances to drift.
        marks = ticks(500, 12.0, height=0.5, color=GREY_B, stroke=1).move_to(DOWN * 0.2)
        span = VGroup(Line(LEFT * 6, RIGHT * 6).set_stroke(GREY_C, 1.5), Text("10 seconds", font_size=22).set_color(GREY_A))
        span[1].next_to(span[0], DOWN, buff=0.15)
        span.next_to(marks, DOWN, buff=0.35)
        heading = Text("500 decisions", font_size=48).next_to(marks, UP, buff=0.7)
        self.play(FadeOut(VGroup(loop, loop_label, aim, aim_label, strap, edge, gaps, notes)), run_time=0.5)
        self.play(ShowCreation(marks, lag_ratio=1, rate_func=linear), FadeIn(span), run_time=1.5)
        self.until("five hundred decisions")
        self.play(FadeIn(heading, shift=UP * 0.2))
        self.until("chances")
        lit = VGroup(*[marks[k] for k in range(0, 500, 7)])
        self.playw(LaggedStart(*[m.animate.set_stroke(COPY, 2) for m in lit], lag_ratio=0.02), run_time=1.0, wait=0.3)

        ## Human demonstrations bring a second problem: people pause. From the present moment
        ## alone, a network can't tell whether it's time to wait or to move, and the paper
        ## saw robots pause indefinitely.
        axes = Axes(x_range=(0, 10, 1), y_range=(-1, 1, 1), width=10, height=2.2, axis_config=dict(include_tip=False, stroke_color=GREY_C, tick_size=0.03))
        axes.move_to(DOWN * 1.6)
        def motion(t):
            if t < 3.5:
                return 0.7 * np.sin(0.9 * t)
            if t < 6.0:
                return 0.7 * np.sin(0.9 * 3.5)
            return 0.7 * np.sin(0.9 * (t - 2.5))
        trace = axes.get_graph(motion, x_range=(0, 10, 0.02)).set_stroke(EXPERT, 3)
        trace_label = Text("one joint, during one demonstration", font_size=20).set_color(EXPERT).next_to(axes, UP, buff=0.1).align_to(axes, LEFT)
        pause = Text("the person pauses", font_size=20).set_color(GREY_A).next_to(axes.c2p(4.75, motion(4.75)), UP, buff=0.25)
        moments = [3.9, 5.6]
        frames = VGroup(*[view_thumb(1.7, 1.05, seed=3) for _ in moments])
        for f, t in zip(frames, moments):
            f.move_to([axes.c2p(t, 0)[0] + (t - 4.75) * 1.0, 1.7, 0])
        pins = VGroup(*[DashedLine(axes.c2p(t, motion(t)), f.get_bottom(), dash_length=0.07).set_stroke(GREY_B, 1.5) for f, t in zip(frames, moments)])
        asks = VGroup(Text("wait?", font_size=24).set_color(COPY), Text("move?", font_size=24).set_color(COPY))
        for a, f in zip(asks, frames):
            a.next_to(f, UP, buff=0.15)
        same = Text("the same picture", font_size=20).set_color(GREY_A).move_to(VGroup(frames).get_center())
        stuck = Text("robots trained this way could pause indefinitely", font_size=24).set_color(COPY).to_edge(UP, buff=0.4)
        self.play(FadeOut(VGroup(marks, span, heading)), run_time=0.5)
        self.play(FadeIn(axes), FadeIn(trace_label), ShowCreation(trace, rate_func=linear), run_time=1.5)
        self.until("people pause")
        self.play(FadeIn(pause, shift=DOWN * 0.1))
        self.until("From the present")
        self.play(FadeIn(frames, lag_ratio=0.3), ShowCreation(pins), FadeIn(same), run_time=0.9)
        self.until("time to wait")
        self.play(FadeIn(asks[0], shift=UP * 0.1), run_time=0.4)
        self.until("to move")
        self.play(FadeIn(asks[1], shift=UP * 0.1), run_time=0.4)
        self.until("pause indefinitely")
        self.playw(FadeIn(stuck, shift=DOWN * 0.15), wait=0.3)

        ## Four earlier imitation learning methods were tested on the real robot. None of
        ## them completed a task even once.
        methods = VGroup()
        for name in ("BC-ConvMLP", "BeT", "RT-1", "VINN"):
            frame = RoundedRectangle(width=2.7, height=1.7, corner_radius=0.15).set_stroke(GREY_B, 1.5).set_fill(GREY_E, 0.4)
            label = Text(name, font_size=28).move_to(frame.get_center() + UP * 0.35)
            score = Text("0 completed", font_size=22).set_color(FAIL).move_to(frame.get_center() + DOWN * 0.35)
            methods.add(VGroup(frame, label, score))
        methods.arrange(RIGHT, buff=0.35).move_to(UP * 0.2)
        note = Text("on the real tasks they were tested on, 25 tries each", font_size=20).set_color(GREY_B).next_to(methods, DOWN, buff=0.45)
        self.play(FadeOut(VGroup(axes, trace, trace_label, pause, frames, pins, asks, same, stuck)), run_time=0.5)
        self.play(LaggedStart(*[FadeIn(VGroup(m[0], m[1]), shift=UP * 0.2) for m in methods], lag_ratio=0.15), run_time=1.0)
        self.until("None of them")
        self.playw(LaggedStart(*[FadeIn(m[2]) for m in methods], lag_ratio=0.15), FadeIn(note), run_time=0.9, wait=0.4)


class chunks(Narrated, InteractiveScene, Scene2D):
    def construct(self):
        ## ACT's main idea comes from psychology: action chunking. People group actions into
        ## chunks, like grasping a corner of a wrapper, and carry out each chunk as one unit.
        title = Text("action chunking", font_size=52).set_color(COPY).move_to(UP * 2.4)
        origin = Text("an idea from psychology", font_size=24).set_color(GREY_A).next_to(title, DOWN, buff=0.25)
        steps = VGroup(*[Arrow(LEFT * 0.3, RIGHT * 0.3, buff=0, stroke_width=4).rotate(r) for r in np.random.default_rng(2).uniform(-0.6, 0.6, 12)])
        steps.set_color(GREY_A).arrange(RIGHT, buff=0.32).move_to(DOWN * 0.2)
        groups = [VGroup(*steps[i:i + 4]) for i in (0, 4, 8)]
        braces = VGroup(*[Brace(g, DOWN, buff=0.2).set_color(COPY) for g in groups])
        frames = VGroup(*[SurroundingRectangle(g, buff=0.15).set_stroke(COPY, 2).round_corners(0.1) for g in groups])
        example = Text("grasp a corner of a wrapper", font_size=22).set_color(COPY).next_to(braces[0], DOWN, buff=0.15)
        unit = Text("each chunk runs as one unit", font_size=22).set_color(GREY_A).next_to(braces[2], DOWN, buff=0.15)
        self.play(Write(title), run_time=0.9)
        self.play(FadeIn(origin, shift=UP * 0.15))
        self.until("People group")
        self.play(LaggedStart(*[GrowArrow(s) for s in steps], lag_ratio=0.08), run_time=1.2)
        self.until("into chunks")
        self.play(ShowCreation(frames, lag_ratio=0.3), GrowFromCenter(braces), run_time=0.9)
        self.until("grasping a corner")
        self.play(FadeIn(example, shift=UP * 0.1))
        self.until("as one unit")
        self.playw(FadeIn(unit, shift=UP * 0.1), *[g.animate.set_color(COPY) for g in groups], wait=0.3)

        ## So instead of predicting the next position, the network predicts the next hundred.
        ## That's two seconds of motion at once.
        net = network().move_to(LEFT * 4.6)
        single = cells(14, COPY, side=0.16, buff=0.03).move_to(LEFT * 1.8)
        single_label = Text("the next position", font_size=20).set_color(COPY).next_to(single, DOWN, buff=0.2)
        arrow = Arrow(net.get_right(), single.get_left(), buff=0.25).set_color(GREY_B)
        grid_w, grid_h = 6.6, single.get_height()
        block = Rectangle(width=grid_w, height=grid_h).set_stroke(COPY, 1.5).set_fill(COPY, 0.25)
        block.move_to(single.get_left(), aligned_edge=LEFT)
        rows = VGroup(*[Line(block.get_left() + UP * (grid_h / 2 - k * grid_h / 14), block.get_right() + UP * (grid_h / 2 - k * grid_h / 14)) for k in range(1, 14)])
        cols = VGroup(*[Line(block.get_top() + RIGHT * (-grid_w / 2 + k * grid_w / 100), block.get_bottom() + RIGHT * (-grid_w / 2 + k * grid_w / 100)) for k in range(1, 100)])
        lines = VGroup(rows, cols).set_stroke(BLACK, 0.8, opacity=0.8)
        hundred = VGroup(block, lines)
        hundred_label = Text("the next 100 positions", font_size=24).set_color(COPY).next_to(hundred, DOWN, buff=0.25)
        seconds = Text("2 seconds of motion, at 50 a second", font_size=22).set_color(GREY_A).next_to(hundred_label, DOWN, buff=0.15)
        self.play(FadeOut(VGroup(title, origin, steps, braces, frames, example, unit)), run_time=0.5)
        self.play(FadeIn(net), GrowArrow(arrow), FadeIn(single), FadeIn(single_label), run_time=0.8)
        self.until("the next hundred")
        self.play(ReplacementTransform(single, hundred), ReplacementTransform(single_label, hundred_label), run_time=1.0)
        self.until("two seconds")
        self.playw(FadeIn(seconds, shift=UP * 0.15), wait=0.3)

        ## The five-hundred-step task becomes five decisions. Fewer decisions leave fewer
        ## chances for errors to compound. The paper calls it a k-fold reduction in the
        ## effective horizon.
        marks = ticks(500, 12.0, height=0.5, color=GREY_B, stroke=1).move_to(UP * 0.6)
        before = Text("500 decisions", font_size=36).next_to(marks, UP, buff=0.4)
        pieces = VGroup(*[Rectangle(width=12.0 / 5 - 0.08, height=0.5) for _ in range(5)]).arrange(RIGHT, buff=0.08)
        pieces.set_stroke(COPY, 2).set_fill(COPY, 0.3).move_to(DOWN * 1.2)
        after = Text("5 decisions", font_size=36).set_color(COPY).next_to(pieces, DOWN, buff=0.4)
        quote = VGroup(
            Text("“a k-fold reduction in the effective horizon”", font_size=24),
            Text("Zhao et al., 2023 · here k = 100", font_size=16).set_color(GREY_B),
        ).arrange(DOWN, buff=0.1).to_edge(DOWN, buff=0.25)
        self.play(FadeOut(VGroup(net, arrow, hundred, hundred_label, seconds)), run_time=0.5)
        self.play(FadeIn(marks), FadeIn(before), run_time=0.6)
        self.play(
            LaggedStart(*[TransformFromCopy(VGroup(*marks[100 * k:100 * (k + 1)]), pieces[k]) for k in range(5)], lag_ratio=0.15),
            run_time=1.4,
        )
        self.play(FadeIn(after, shift=UP * 0.15))
        self.until("The paper calls")
        self.play(after.animate.shift(UP * 0.15), FadeIn(quote, shift=UP * 0.15))
        self.play(LaggedStart(*[Indicate(p, color=WHITE, scale_factor=1.04) for p in pieces], lag_ratio=0.25), run_time=max(self.left() - 0.3, 1.2))

        ## Chunks help with pauses too. A pause inside a chunk is just part of the plan, so
        ## there's no single frame where the network has to guess.
        self.play(FadeOut(VGroup(marks, before, quote, after)), pieces.animate.move_to(DOWN * 0.2), run_time=0.7)
        chosen = pieces[2]
        inside = chosen.get_width()
        def plan(t):
            if t < 0.35:
                return 0.18 * np.sin(5 * t)
            if t < 0.7:
                return 0.18 * np.sin(5 * 0.35)
            return 0.18 * np.sin(5 * (t - 0.35))
        xs = np.linspace(0, 1, 60)
        curve = VMobject().set_points_smoothly([chosen.get_left() + RIGHT * (0.08 + x * (inside - 0.16)) + UP * plan(x) for x in xs]).set_stroke(WHITE, 3)
        flat = Text("a pause, inside the plan", font_size=24).set_color(COPY).next_to(chosen, UP, buff=0.35)
        decided = Text("decided together with the motion around it", font_size=20).set_color(GREY_A).next_to(chosen, DOWN, buff=0.35)
        self.until("A pause inside")
        self.play(chosen.animate.set_fill(COPY, 0.5), ShowCreation(curve), run_time=0.9)
        self.play(FadeIn(flat, shift=DOWN * 0.1))
        self.until("no single frame")
        self.playw(FadeIn(decided, shift=UP * 0.1), wait=0.3)

        ## In simulation, chunking alone took average success from one percent, one step at a
        ## time, to forty-four percent with chunks of a hundred. Much longer chunks, closer to
        ## moving blind, did slightly worse.
        axes = Axes(x_range=(0, 4, 1), y_range=(0, 50, 12.5), width=7.0, height=4.2, axis_config=dict(include_tip=False, stroke_color=GREY_B, tick_size=0.04))
        axes.move_to(DOWN * 0.1 + LEFT * 0.6)
        ks = ["1", "10", "100", "200", "400"]
        x_names = VGroup(*[Text(k, font_size=20).set_color(GREY_B).next_to(axes.c2p(i, 0), DOWN, buff=0.15) for i, k in enumerate(ks)])
        x_title = Text("chunk size k", font_size=20).set_color(GREY_B).next_to(x_names, DOWN, buff=0.2)
        y_names = VGroup(*[Text(f"{v}%", font_size=18).set_color(GREY_B).next_to(axes.c2p(0, v), LEFT, buff=0.15) for v in (0, 25, 50)])
        y_title = Text("success", font_size=20).set_color(GREY_B).next_to(axes.c2p(0, 50), UP, buff=0.2)
        # Values traced by eye from Figure 8(a); 1% and 44% are the paper's own numbers
        act_values = [1, 23, 44, 42, 41]
        act_dots = VGroup(*[Dot(axes.c2p(i, v), radius=0.07).set_fill(COPY, 1) for i, v in enumerate(act_values)])
        first = Text("1%", font_size=26).set_color(COPY).next_to(axes.c2p(0, 1), UP, buff=0.2).shift(RIGHT * 0.2)
        peak = Text("44%", font_size=32).set_color(COPY).next_to(axes.c2p(2, 44), UP, buff=0.2)
        source = schematic_note("average of 4 simulated settings, without temporal ensembling · traced from Figure 8(a)")
        source.to_edge(DOWN, buff=0.2)
        blind = Text("close to moving blind", font_size=20).set_color(GREY_A).next_to(axes.c2p(3.5, 41), UP, buff=0.45)
        chart = VGroup(axes, x_names, x_title, y_names, y_title)
        self.play(FadeOut(VGroup(pieces, curve, flat, decided)), run_time=0.5)
        self.play(FadeIn(chart), FadeIn(source), run_time=0.7)
        self.until("one percent")
        self.play(FadeIn(act_dots[0], scale=0.5), FadeIn(first), run_time=0.5)
        rise = VMobject().set_points_as_corners([axes.c2p(i, v) for i, v in enumerate(act_values[:3])]).set_stroke(COPY, 4)
        self.play(ShowCreation(rise, rate_func=linear), FadeIn(act_dots[1:3], lag_ratio=0.6), run_time=max(self.time_to("forty-four") + 0.3, 1.0))
        self.play(FadeIn(peak, shift=UP * 0.1), run_time=0.4)
        self.until("Much longer")
        fall = VMobject().set_points_as_corners([axes.c2p(i, v) for i, v in enumerate(act_values) if i >= 2]).set_stroke(COPY, 4)
        self.play(ShowCreation(fall, rate_func=linear), FadeIn(act_dots[3:], lag_ratio=0.5), run_time=1.2)
        self.playw(FadeIn(blind), wait=0.2)

        ## Two of the earlier methods improved when they were given chunking, too.
        act_line = VGroup(rise, fall)
        others = {"BC-ConvMLP": ([0, 6, 24, 25, 19], GREY_A), "VINN": ([1, 7, 24, 27, 35], GREY_C)}
        drawn = VGroup()
        for name, (values, color) in others.items():
            line = VMobject().set_points_as_corners([axes.c2p(i, v) for i, v in enumerate(values)]).set_stroke(color, 3)
            label = Text(f"{name} + chunking", font_size=18).set_color(color).next_to(axes.c2p(4, values[-1]), RIGHT, buff=0.15)
            drawn.add(VGroup(line, label))
        self.play(LaggedStart(*[AnimationGroup(ShowCreation(d[0]), FadeIn(d[1])) for d in drawn], lag_ratio=0.4), run_time=max(self.left() - 0.3, 1.6))
        self.wait(0.5)


class ensemble(Narrated, InteractiveScene, Scene2D):
    def construct(self):
        ## But a chunk is carried out without looking. For two seconds the arm ignores the
        ## cameras, then switches suddenly to a new plan, and the motion comes out jerky.
        axes = Axes(x_range=(0, 10, 2), y_range=(-1.2, 1.2, 1), width=11, height=3.4, axis_config=dict(include_tip=False, stroke_color=GREY_C, tick_size=0.03))
        axes.move_to(DOWN * 0.4)
        smooth = lambda t: 0.8 * np.sin(0.7 * t)
        wanted = DashedVMobject(axes.get_graph(smooth, x_range=(0, 10, 0.05)), num_dashes=70).set_stroke(GREY_B, 2)
        wanted_label = Text("the motion it should make", font_size=20).set_color(GREY_B).next_to(axes.c2p(0.2, smooth(0.2)), UP, buff=0.4).align_to(axes, LEFT)
        rng = np.random.default_rng(5)
        pieces = VGroup()
        jumps = []
        for k in range(5):
            start, end = 2 * k, 2 * k + 2
            off = (0.32 + rng.uniform(0, 0.15)) * (1 if k % 2 else -1) if k else 0.0
            tilt = rng.uniform(-0.12, 0.12)
            piece = axes.get_graph(lambda t, a=start, o=off, s=tilt: smooth(t) + o + s * (t - a), x_range=(start, end, 0.05)).set_stroke(COPY, 4)
            pieces.add(piece)
            jumps.append(axes.c2p(start, smooth(start) + off))
        blind = VGroup()
        for k in range(5):
            span = Line(axes.c2p(2 * k + 0.08, 1.15), axes.c2p(2 * k + 1.92, 1.15)).set_stroke(GREY_C, 3)
            blind.add(span)
        blind_label = Text("each chunk runs without looking at the cameras", font_size=20).set_color(GREY_A).next_to(blind, UP, buff=0.2)
        jolt = Text("a jolt every two seconds", font_size=22).set_color(COPY).to_edge(DOWN, buff=0.45)
        self.play(FadeIn(axes), ShowCreation(wanted), FadeIn(wanted_label), run_time=0.8)
        self.until("For two seconds")
        self.play(ShowCreation(blind, lag_ratio=0.3), FadeIn(blind_label), run_time=0.8)
        self.until("then switches")
        for k, piece in enumerate(pieces):
            self.play(ShowCreation(piece, rate_func=linear), run_time=0.35)
            if k < 4:
                self.play(Flash(jumps[k + 1], color=COPY, flash_radius=0.25, line_length=0.15), run_time=0.25)
        self.until("jerky")
        self.playw(FadeIn(jolt, shift=UP * 0.15), wait=0.3)

        ## So ACT asks for a new chunk at every step anyway. The chunks overlap, and every
        ## moment ends up with several predictions.
        side = 0.75
        k = 4
        grid = VGroup()
        for row in range(5):
            row_cells = VGroup(*[Square(side_length=side - 0.06) for _ in range(k)]).arrange(RIGHT, buff=0.06)
            row_cells.set_stroke(COPY, 1.5).set_fill(COPY, 0.25)
            row_cells.move_to([-4.2 + side * (row + (k - 1) / 2), 1.6 - row * (side + 0.05), 0])
            grid.add(row_cells)
        row_names = VGroup(*[Text(f"chunk asked for at step {r}", font_size=16).set_color(GREY_B).next_to(grid[r], LEFT, buff=0.25) for r in range(5)])
        for name in row_names:
            name.align_to(row_names[0], RIGHT)
        steps = VGroup(*[Text(str(t), font_size=18).set_color(GREY_B).move_to([-4.2 + side * t, -2.25, 0]) for t in range(8)])
        steps_title = Text("step", font_size=18).set_color(GREY_B).next_to(steps, LEFT, buff=0.3)
        column = 3
        picked = VGroup(*[grid[r][column - r] for r in range(4)])
        stripe = Rectangle(width=side, height=4 * (side + 0.05) + 0.25).set_stroke(WHITE, 2)
        stripe.move_to([-4.2 + side * column, VGroup(*picked).get_center()[1], 0])
        several = Text("4 predictions for step 3", font_size=22).set_color(COPY).next_to(stripe, RIGHT, buff=0.35)
        small_k = schematic_note("chunks of 4 here; 100 in the paper").to_edge(DOWN, buff=0.3)
        self.play(FadeOut(VGroup(axes, wanted, wanted_label, pieces, blind, blind_label, jolt)), run_time=0.5)
        self.play(FadeIn(steps), FadeIn(steps_title), FadeIn(small_k), run_time=0.4)
        self.play(LaggedStart(*[AnimationGroup(FadeIn(g, shift=RIGHT * 0.15), FadeIn(n)) for g, n in zip(grid, row_names)], lag_ratio=0.25), run_time=max(self.time_to("The chunks overlap"), 1.5))
        self.until("several predictions")
        self.playw(ShowCreation(stripe), FadeIn(several, shift=LEFT * 0.1), *[c.animate.set_fill(COPY, 0.8) for c in picked], wait=0.3)

        ## It averages them, weighting older predictions more, and the motion comes out
        ## smooth. The paper calls this a temporal ensemble, and it costs nothing extra to
        ## train.
        weights = np.exp(-0.5 * np.arange(4))
        weights = weights / weights.sum()
        bars = VGroup()
        numbers = VGroup()
        for cell, w in zip(picked, weights):
            bar = Rectangle(width=4.0 * w, height=side * 0.55).set_stroke(width=0).set_fill(COPY, 0.85)
            bar.move_to([1.9, cell.get_y(), 0], aligned_edge=LEFT)
            bars.add(bar)
            numbers.add(Text(f"{w:.2f}", font_size=20).set_color(GREY_A).next_to(bar, RIGHT, buff=0.15))
        ends = VGroup(
            Text("oldest", font_size=18).set_color(GREY_B).next_to(numbers[0], RIGHT, buff=0.3),
            Text("newest", font_size=18).set_color(GREY_B).next_to(numbers[3], RIGHT, buff=0.3),
        )
        weight_title = Text("how much each prediction counts", font_size=22).next_to(bars, UP, buff=0.45).set_x(1.9, direction=LEFT)
        rule = Text("falling off exponentially from the oldest", font_size=18).set_color(GREY_A).next_to(weight_title, DOWN, buff=0.1).set_x(1.9, direction=LEFT)
        action = Square(side_length=side - 0.06).set_stroke(WHITE, 2).set_fill(WHITE, 0.9).move_to([2.3, grid[4].get_y(), 0])
        action_label = Text("one action for step 3", font_size=22).next_to(action, RIGHT, buff=0.3)
        panel = VGroup(bars, numbers, ends, weight_title, rule, action, action_label)
        self.play(FadeOut(several), run_time=0.3)
        self.play(*[TransformFromCopy(c, b) for c, b in zip(picked, bars)], FadeIn(weight_title), run_time=0.9)
        self.until("weighting older")
        self.play(FadeIn(numbers, lag_ratio=0.2), FadeIn(ends), FadeIn(rule, shift=DOWN * 0.1), run_time=0.8)
        self.play(*[TransformFromCopy(b, action) for b in bars], FadeIn(action_label), run_time=0.8)
        # The result, back on the motion plot: one smooth path
        axes2 = Axes(x_range=(0, 10, 2), y_range=(-1.2, 1.2, 1), width=11, height=2.6, axis_config=dict(include_tip=False, stroke_color=GREY_C, tick_size=0.03))
        axes2.move_to(DOWN * 0.5)
        smooth_path = axes2.get_graph(lambda t: 0.8 * np.sin(0.7 * t) + 0.04 * np.sin(2.1 * t), x_range=(0, 10, 0.05)).set_stroke(COPY, 4)
        name = Text("temporal ensemble", font_size=44).set_color(COPY).to_edge(UP, buff=0.6)
        free = Text("no extra training: only a little more computing while it runs", font_size=22).set_color(GREY_A).next_to(name, DOWN, buff=0.25)
        self.until("comes out")
        self.play(FadeOut(VGroup(grid, row_names, steps, steps_title, stripe, small_k, panel)), run_time=0.5)
        self.play(FadeIn(axes2), ShowCreation(smooth_path, rate_func=linear), run_time=1.2)
        self.until("temporal ensemble")
        self.play(FadeIn(name, shift=DOWN * 0.15))
        self.until("nothing extra")
        self.playw(FadeIn(free, shift=UP * 0.1), wait=0.4)


class style(Narrated, InteractiveScene, Scene2D):
    def construct(self):
        ## One more problem: people never do a task exactly the same way twice. In the tape
        ## task, the hand-off between the arms happens somewhere different every time.
        T = -2.6
        floor = table(T)
        left = Arm([-4.2, T, 0], accent=EXPERT).pose([-0.7, 0.5, 0], pitch=0.0, elbow=-1, grip=1.0)
        right = Arm([4.2, T, 0], accent=EXPERT).pose([0.6, 0.6, 0], pitch=PI, elbow=1, grip=0.2)
        tape = Rectangle(width=0.5, height=0.05).set_fill("#C9D6DF", 0.9).set_stroke(width=0)
        carry(tape, right)
        rng = np.random.default_rng(11)
        spots = [np.array([rng.uniform(-1.2, 1.2), rng.uniform(-0.2, 1.4), 0]) for _ in range(11)]
        marks = VGroup(*[Dot(p, radius=0.08).set_fill(EXPERT, 0.9) for p in spots])
        caption = Text("where the hand-off happened, one dot per demonstration", font_size=22).set_color(EXPERT).to_edge(UP, buff=0.45)
        self.play(FadeIn(floor), run_time=0.5)
        self.add(left.mob, right.mob, tape)
        self.play(*right.to(spots[0] + RIGHT * 0.15, pitch=PI, elbow=1), *left.to(spots[0] + LEFT * 0.15, pitch=0.0, elbow=-1), run_time=1.0)
        self.until("In the tape task")
        self.add(marks[0])
        each = max((self.left() - 1.2) / 5, 0.45)
        for p, dot in zip(spots[1:6], marks[1:6]):
            self.play(*right.to(p + RIGHT * 0.15, pitch=PI, elbow=1), *left.to(p + LEFT * 0.15, pitch=0.0, elbow=-1), run_time=each)
            self.add(dot)
        self.play(FadeIn(marks[6:], lag_ratio=0.2), FadeIn(caption), run_time=0.8)
        self.wait(0.2)

        ## A network that copies all of these at once gets pulled between different ways of
        ## doing the same thing.
        tape.clear_updaters()
        freeze(left, right)
        rig = VGroup(floor, left.mob, right.mob, tape)
        self.play(Transform(rig, dim(rig, 0.2)), run_time=0.5)
        middle = np.mean(spots, axis=0)
        grab = Dot(middle, radius=0.13).set_fill(COPY, 1)
        pulls = VGroup(*[Arrow(middle, p, buff=0.15, stroke_width=3, max_tip_length_to_length_ratio=0.2).set_color(COPY) for p in spots[::2]])
        self.play(FadeIn(grab, scale=0.5), LaggedStart(*[GrowArrow(a) for a in pulls], lag_ratio=0.1), run_time=0.9)
        for k in range(max(int((self.left() - 0.2) // 0.5), 3)):
            self.play(grab.animate.shift(0.2 * (spots[(2 * k + 1) % len(spots)] - middle)), rate_func=there_and_back, run_time=0.5)

        ## So ACT is trained as a conditional variational autoencoder. During training, a
        ## second network reads the demonstrated actions and sums up their style in
        ## thirty-two numbers, and the policy is told that style.
        name = Text("conditional variational autoencoder", font_size=36).to_edge(UP, buff=0.5)
        acts = VGroup(
            Rectangle(width=2.2, height=0.7).set_stroke(EXPERT, 1.5).set_fill(EXPERT, 0.2),
            Text("demonstrated actions", font_size=18).set_color(EXPERT),
        )
        acts[1].next_to(acts[0], DOWN, buff=0.12)
        acts.move_to(LEFT * 5.2 + UP * 0.9)
        reader = VGroup(network(GREY_B, 1.4, 1.0), Text("style reader", font_size=18).set_color(GREY_A))
        reader[1].next_to(reader[0], DOWN, buff=0.12)
        reader.move_to(LEFT * 2.6 + UP * 0.9)
        z = VGroup(*[Square(side_length=0.16) for _ in range(32)]).arrange_in_grid(4, 8, buff=0.04)
        z.set_stroke(EXPERT, 1)
        rng2 = np.random.default_rng(4)
        for sq in z:
            sq.set_fill(EXPERT, float(rng2.uniform(0.15, 1.0)))
        z_label = Text("style: 32 numbers", font_size=18).set_color(EXPERT).next_to(z, DOWN, buff=0.15)
        z_group = VGroup(z, z_label).move_to(RIGHT * 0.1 + UP * 0.9)
        policy = VGroup(network(COPY, 1.6, 1.1), Text("the policy", font_size=20).set_color(COPY))
        policy[1].next_to(policy[0], DOWN, buff=0.12)
        policy.move_to(RIGHT * 2.9 + DOWN * 0.4)
        sees = VGroup(cameras_grid(0.7, 0.44, labels=False), Text("cameras and arm positions", font_size=16).set_color(GREY_B))
        sees[1].next_to(sees[0], DOWN, buff=0.1)
        sees.move_to(LEFT * 0.2 + DOWN * 2.2)
        out = VGroup(cells(14, COPY, side=0.12, buff=0.02), Text("actions", font_size=18).set_color(COPY))
        out[1].next_to(out[0], DOWN, buff=0.12)
        out.move_to(RIGHT * 5.6 + DOWN * 0.4)
        wires = VGroup(
            Arrow(acts.get_right(), reader[0].get_left(), buff=0.15),
            Arrow(reader[0].get_right(), z.get_left(), buff=0.15),
            Arrow(z.get_bottom() + DOWN * 0.3, policy[0].get_left() + UP * 0.2, buff=0.1),
            Arrow(sees.get_right(), policy[0].get_left() + DOWN * 0.25, buff=0.15),
            Arrow(policy[0].get_right(), out[0].get_left(), buff=0.15),
        ).set_color(GREY_B)
        training = VGroup(acts, reader, wires[0], wires[1])
        bracket = Brace(training, UP, buff=0.15).set_color(GREY_B)
        bracket_label = Text("training only", font_size=18).set_color(GREY_B).next_to(bracket, UP, buff=0.1)
        self.play(FadeOut(VGroup(rig, marks, caption, grab, pulls)), run_time=0.5)
        self.play(FadeIn(name, shift=DOWN * 0.15), run_time=0.7)
        self.until("a second network")
        self.play(FadeIn(acts, shift=RIGHT * 0.2), GrowArrow(wires[0]), FadeIn(reader), run_time=0.9)
        self.until("thirty-two")
        self.play(GrowArrow(wires[1]), FadeIn(z, lag_ratio=0.03), FadeIn(z_label), run_time=0.9)
        self.until("the policy is told")
        self.play(FadeIn(policy), FadeIn(sees), GrowArrow(wires[2]), GrowArrow(wires[3]), GrowArrow(wires[4]), FadeIn(out), run_time=1.0)
        self.playw(GrowFromCenter(bracket), FadeIn(bracket_label), wait=0.3)

        ## At test time, the style is set to zero, the average, so the robot does the task
        ## one consistent way.
        gone = VGroup(acts, reader, wires[0], wires[1], bracket, bracket_label)
        zero_label = Text("style = 0, the average", font_size=20).set_color(GREY_A).move_to(z_label)
        self.play(Transform(gone, dim(gone, 0.15)), run_time=0.6)
        self.until("set to zero")
        self.play(*[sq.animate.set_fill(GREY_D, 1).set_stroke(GREY_B) for sq in z], ReplacementTransform(z_label, zero_label), run_time=0.8)
        self.until("one consistent")
        self.playw(Indicate(policy, color=COPY, scale_factor=1.08), wait=0.3)

        ## Learning from human demonstrations in simulation, taking this part out dropped
        ## success from thirty-five percent to two.
        chart = bars_chart([35.3, 2], ["with the style", "without it"], [COPY, GREY_B], height=3.2, width=1.1, buff=1.2, top=40)
        for column, text in zip(chart, ("35.3%", "2%")):
            column.number.become(Text(text, font_size=30).set_color(column.bar.get_fill_color()).next_to(column.bar, UP, buff=0.12))
        chart.move_to(DOWN * 0.2)
        context = Text("simulated tasks, learning from human demonstrations", font_size=20).set_color(GREY_B).next_to(chart, UP, buff=0.5)
        self.play(FadeOut(VGroup(name, gone, z, zero_label, policy, sees, wires[2:], out)), run_time=0.5)
        self.play(FadeIn(context), *[FadeIn(VGroup(c[0], c[2])) for c in chart], run_time=0.5)
        self.play(GrowFromEdge(chart[0].bar, DOWN), FadeIn(chart[0].number), run_time=0.7)
        self.until("to two")
        self.playw(GrowFromEdge(chart[1].bar, DOWN), FadeIn(chart[1].number), wait=0.5)


class results(Narrated, InteractiveScene, Scene2D):
    def construct(self):
        tasks = [
            ("Slot Battery", "push a battery into a remote", 50, 24),
            ("Put On Shoe", "onto a mannequin foot, then strap it", 50, 23),
            ("Slide Ziploc", "open a ziploc bag", 50, 22),
            ("Open Cup", "tip, lift and pry open a condiment cup", 50, 21),
            ("Prep Tape", "cut tape, hand it over, hang it on a box", 50, 16),
            ("Thread Velcro", "thread a strap through its loop in mid-air", 100, 5),
        ]

        ## Put together, ACT learned six real tasks from fifty demonstrations each, and a
        ## hundred for the hardest.
        boxes = VGroup()
        for name, what, demos, _ in tasks:
            frame = RoundedRectangle(width=4.2, height=1.5, corner_radius=0.15).set_stroke(GREY_B, 1.5).set_fill(GREY_E, 0.4)
            title = Text(name, font_size=28).move_to(frame.get_center() + UP * 0.33)
            line = Text(what, font_size=17).set_color(GREY_A).move_to(frame.get_center() + DOWN * 0.08)
            count = Text(f"{demos} demonstrations", font_size=17).set_color(EXPERT).move_to(frame.get_center() + DOWN * 0.45)
            boxes.add(VGroup(frame, title, line, count))
        boxes.arrange_in_grid(2, 3, buff=0.3).move_to(DOWN * 0.1)
        heading = Text("six real tasks", font_size=40).to_edge(UP, buff=0.45)
        self.play(FadeIn(heading, shift=DOWN * 0.15))
        self.play(LaggedStart(*[FadeIn(VGroup(b[0], b[1], b[2]), shift=UP * 0.15) for b in boxes], lag_ratio=0.12), run_time=1.5)
        self.until("fifty demonstrations")
        self.play(*[FadeIn(b[3]) for b in boxes[:5]], run_time=0.5)
        self.until("a hundred")
        self.playw(FadeIn(boxes[5][3]), Indicate(boxes[5][3], color=EXPERT), wait=0.3)

        ## Out of twenty-five tries, it slotted the battery twenty-four times, put on the shoe
        ## twenty-three, opened the ziploc bag twenty-two, and opened the condiment cup
        ## twenty-one.
        names = ["battery", "shoe", "ziploc", "cup", "tape", "velcro"]
        chart = bars_chart([t[3] for t in tasks], names, [COPY] * 6, height=3.4, width=0.85, buff=0.7)
        chart.move_to(DOWN * 0.35)
        top_line = DashedLine(chart[0][0].get_corner(UL) + LEFT * 0.3, chart[-1][0].get_corner(UR) + RIGHT * 0.3, dash_length=0.1).set_stroke(GREY_B, 1.5)
        top_label = Text("25 tries", font_size=18).set_color(GREY_B).next_to(top_line, RIGHT, buff=0.15)
        new_heading = Text("successes out of 25 tries", font_size=36).to_edge(UP, buff=0.45)
        self.play(FadeOut(boxes), ReplacementTransform(heading, new_heading), run_time=0.6)
        self.play(*[FadeIn(VGroup(c[0], c[2])) for c in chart], ShowCreation(top_line), FadeIn(top_label), run_time=0.6)
        for column, cue in zip(chart[:4], ("twenty-four", "twenty-three", "twenty-two", "twenty-one")):
            self.until(cue)
            self.play(GrowFromEdge(column.bar, DOWN), FadeIn(column.number, shift=UP * 0.1), run_time=0.45)
        self.wait(0.2)

        ## Hanging tape: sixteen. Threading the velcro strap through its loop: only five. The
        ## earlier methods it was compared with had managed none.
        self.until("sixteen")
        self.play(GrowFromEdge(chart[4].bar, DOWN), FadeIn(chart[4].number, shift=UP * 0.1), run_time=0.45)
        self.until("only five")
        self.play(GrowFromEdge(chart[5].bar, DOWN), FadeIn(chart[5].number, shift=UP * 0.1), run_time=0.45)
        zeros = VGroup(*[Text("0", font_size=22).set_color(FAIL).next_to(c[0], UP, buff=0.12).shift(RIGHT * 0.28) for c in chart])
        for zero, column in zip(zeros, chart):
            zero.next_to(column.name, DOWN, buff=0.15)
        zeros_label = Text("the earlier methods it was compared with: 0 on every task", font_size=20).set_color(FAIL).next_to(zeros, DOWN, buff=0.2)
        self.until("The earlier methods")
        self.playw(FadeIn(zeros, lag_ratio=0.1), FadeIn(zeros_label), run_time=0.8, wait=0.4)

        ## Each policy has about eighty million parameters, and trained in about five hours
        ## on a single gaming graphics card.
        size = VGroup(Text("about 80 million", font_size=44).set_color(COPY), Text("parameters per policy", font_size=24).set_color(GREY_A)).arrange(DOWN, buff=0.15)
        time = VGroup(Text("about 5 hours", font_size=44).set_color(COPY), Text("of training on one RTX 2080 Ti", font_size=24).set_color(GREY_A)).arrange(DOWN, buff=0.15)
        VGroup(size, time).arrange(RIGHT, buff=1.6).move_to(UP * 0.1)
        self.play(FadeOut(VGroup(chart, top_line, top_label, new_heading, zeros, zeros_label)), run_time=0.5)
        self.play(FadeIn(size, shift=UP * 0.2))
        self.until("five hours")
        self.playw(FadeIn(time, shift=UP * 0.2), wait=0.5)


class outro(Narrated, InteractiveScene, Scene2D):
    def construct(self):
        ## The limits are real. Every task needs its own demonstrations and its own model,
        ## trained from scratch, and some tasks are out of reach. The paper's example is
        ## buttoning a shirt.
        heading = Text("the limits", font_size=40).to_edge(UP, buff=0.55)
        points = VGroup(
            Text("its own demonstrations for every task", font_size=28),
            Text("its own model, trained from scratch", font_size=28),
            Text("some tasks out of reach", font_size=28),
        ).arrange(DOWN, buff=0.45, aligned_edge=LEFT).move_to(LEFT * 1.8 + UP * 0.2)
        bullets = VGroup(*[Dot(radius=0.06).set_fill(GREY_B, 1).next_to(p, LEFT, buff=0.3) for p in points])
        top = shirt(GREY_B, 1.4).move_to(RIGHT * 4.3 + DOWN * 0.1)
        top_label = Text("buttoning a shirt", font_size=22).set_color(GREY_A).next_to(top, DOWN, buff=0.3)
        self.play(FadeIn(heading, shift=DOWN * 0.15))
        self.until("Every task")
        self.play(FadeIn(points[0], shift=RIGHT * 0.15), FadeIn(bullets[0]))
        self.until("its own model")
        self.play(FadeIn(points[1], shift=RIGHT * 0.15), FadeIn(bullets[1]))
        self.until("out of reach")
        self.play(FadeIn(points[2], shift=RIGHT * 0.15), FadeIn(bullets[2]))
        self.until("buttoning")
        self.playw(FadeIn(top, shift=LEFT * 0.2), FadeIn(top_label), wait=0.3)

        ## But the recipe spread. Within a year, Mobile ALOHA put the arms on a wheeled base
        ## for thirty-two thousand dollars, and learned to cook shrimp and call an elevator
        ## from fifty demonstrations or fewer per task.
        cart = wheeled_base().move_to(LEFT * 3.4 + DOWN * 1.2)
        deck_top = cart[1].get_top()
        arm_l = Arm(deck_top + LEFT * 0.6, scale=0.55, accent=COPY, mount=True).pose(deck_top + LEFT * 0.0 + UP * 0.9, pitch=-PI / 2, elbow=-1)
        arm_r = Arm(deck_top + RIGHT * 0.6, scale=0.55, accent=COPY, mount=True).pose(deck_top + RIGHT * 1.3 + UP * 0.9, pitch=-PI / 2, elbow=-1)
        freeze(arm_l, arm_r)
        robot = VGroup(cart, arm_l.mob, arm_r.mob).scale(1.45, about_edge=DOWN).shift(LEFT * 0.3)
        name = VGroup(Text("Mobile ALOHA", font_size=40).set_color(COPY), Text("Fu, Zhao & Finn, January 2024", font_size=18).set_color(GREY_B))
        name.arrange(DOWN, buff=0.12, aligned_edge=LEFT).move_to(RIGHT * 1.8 + UP * 2.2, aligned_edge=LEFT).shift(LEFT * 1.5)
        facts = VGroup(
            Text("$32,000, power and computer on board", font_size=24),
            Text("cooks shrimp, calls an elevator", font_size=24),
            Text("50 demonstrations or fewer per task", font_size=24),
        ).set_color(GREY_A).arrange(DOWN, buff=0.35, aligned_edge=LEFT).next_to(name, DOWN, buff=0.6).align_to(name, LEFT)
        self.play(FadeOut(VGroup(heading, points, bullets, top, top_label)), run_time=0.5)
        self.until("Mobile ALOHA")
        self.play(FadeIn(robot, shift=RIGHT * 0.3), FadeIn(name, shift=UP * 0.15), run_time=0.9)
        self.until("thirty-two")
        self.play(FadeIn(facts[0], shift=UP * 0.1))
        self.until("cook shrimp")
        self.play(FadeIn(facts[1], shift=UP * 0.1))
        self.until("fifty demonstrations")
        self.playw(FadeIn(facts[2], shift=UP * 0.1), robot.animate.shift(RIGHT * 0.6), run_time=0.9, wait=0.3)

        ## ALOHA 2 refined the hardware, and ACT ships as one of the built-in policies in
        ## Hugging Face's LeRobot library. Predicting chunks of actions caught on too:
        ## Diffusion Policy does it, and so does pi zero.
        heirs = VGroup(
            card("ALOHA 2: refined, open-source hardware (2024)", EXPERT, 22, width=6.4, height=0.7),
            card("LeRobot (Hugging Face): ACT built in", COPY, 22, width=6.4, height=0.7),
            card("Diffusion Policy: predicts sequences of actions", COPY, 22, width=6.4, height=0.7),
            card("π0: predicts chunks of 50 actions", COPY, 22, width=6.4, height=0.7),
        ).arrange(DOWN, buff=0.3).move_to(DOWN * 0.1)
        self.play(FadeOut(VGroup(robot, name, facts)), run_time=0.5)
        self.play(FadeIn(heirs[0], shift=UP * 0.15))
        self.until("LeRobot")
        self.play(FadeIn(heirs[1], shift=UP * 0.15))
        self.until("Diffusion Policy")
        self.play(FadeIn(heirs[2], shift=UP * 0.15))
        self.until("pi zero")
        self.playw(FadeIn(heirs[3], shift=UP * 0.15), wait=0.4)

        ## Precision doesn't have to come from the hardware. Arms rated to five millimetres
        ## at best, given good demonstrations and a policy that plans two seconds ahead, did
        ## millimetre work.
        first = Text("Precision doesn't have to come from the hardware.", font_size=44)
        second = VGroup(
            Text("Arms rated to 5 mm at best", font_size=34).set_color(GREY_A),
            Text("+ good demonstrations", font_size=34).set_color(EXPERT),
            Text("+ a policy that plans 2 seconds ahead", font_size=34).set_color(COPY),
            Text("= millimetre work", font_size=40),
        ).arrange(DOWN, buff=0.25, aligned_edge=LEFT)
        VGroup(first, second).arrange(DOWN, buff=0.6).move_to(UP * 0.5)
        self.play(FadeOut(heirs), run_time=0.5)
        self.play(FadeIn(first, shift=UP * 0.2))
        self.until("Arms rated")
        self.play(FadeIn(second[0], shift=UP * 0.15))
        self.until("good demonstrations")
        self.play(FadeIn(second[1], shift=UP * 0.15))
        self.until("a policy")
        self.play(FadeIn(second[2], shift=UP * 0.15))
        self.until("millimetre work")
        self.play(FadeIn(second[3], shift=UP * 0.15))
        self.wait(1.0)
        # End card, with no narration over it: where the ideas come from
        sources = VGroup(
            Text("Zhao, Kumar, Levine & Finn, Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware (2023)", font_size=18),
            Text("Fu, Zhao & Finn, Mobile ALOHA (2024) · ALOHA 2 Team (2024) · Chi et al., Diffusion Policy (2023) · Black et al., π0 (2024)", font_size=18),
        ).set_color(GREY_B).arrange(DOWN, buff=0.14).to_edge(DOWN, buff=0.45)
        self.playw(FadeIn(sources, shift=UP * 0.2), wait=3)
