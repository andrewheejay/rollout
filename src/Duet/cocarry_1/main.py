"""Study series, video 2 of 6: CoCarry, part 1 (the problem and the data).
Lin, Du, Wang, Liu, Zhang, Yu, Zhang, Knoll & Chen, "CoCarry: Contact-Support-Structured
Retargeting for Dual-Humanoid Cooperative Carrying", arXiv 2610.32460 (23 Oct 2026).

Paper text: /private/tmp/claude-501/-Users-heejay-Desktop-rollout/58fe4b2b-b78a-471d-934f-1c0bc02250e5/scratchpad/papers/chi2610/plain.txt
(layout version with tables: .../chi2610/paper.txt; PDF: .../chi2610/paper.pdf)

Each class is one clip. Each `##` line is the narration for the beat below it. The voice
sets the timing: a beat lasts at least as long as its line, and self.until("words") cues
an animation to the moment those words are spoken. `# VISUAL:` comments are the plan for
the beat; replace the `self.wait(0.1)` placeholders with the animation.

Render order: intro, retarget, failures, dataset, priors
"""

from manimlib import *
from raenimgl import *
from narration import Narrated
from random import seed
from scipy.spatial import Delaunay

seed(41)
np.random.seed(41)

_Text = Text


def Text(text, *args, **kwargs):
    """Text, with "$" drawn in Helvetica Neue: Apple SD Gothic Neo's dollar sign comes out
    as a stroke six units tall."""
    if "$" in text:
        kwargs["t2f"] = {**kwargs.get("t2f", {}), "$": "Helvetica Neue"}
    return _Text(text, *args, **kwargs)


# Series palette, shared by all six study videos
LEAD = "#FF9F5A"  # warm: human carrier 1, and human motion in general
ASSIST = "#6FA8FF"  # blue: human carrier 2
ROBOT = MINT  # robots / retargeted motion
OBJ = "#D4B24C"  # the shared box
STEEL = "#7D838C"
FAIL = "#E06C6C"
GMR_C = "#9AA0A6"  # baseline GMR
OMNI_C = "#B48EDB"  # baseline OmniRetarget
BASE = GREY_B  # robots retargeted one at a time, as the baselines do
# The paper's Figure 5 markers
PEN = "#F0524F"  # penetration
MISS = "#F5A23A"  # missing contact
MISOR = "#3D7BF0"  # misoriented contact
GOOD = "#7ED957"  # correctly preserved contact


# ------------------------------------------------- shared pieces (also in cocarry_2)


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


def note(text, size=16):
    return Text(text, font_size=size).set_color(GREY_C)


def ground(y, x0=-7.2, x1=7.2):
    top = Line([x0, y, 0], [x1, y, 0]).set_stroke(GREY_C, 3)
    below = Rectangle(width=x1 - x0, height=4.0).set_stroke(width=0).set_fill("#121212", 1)
    below.move_to([(x0 + x1) / 2, y - 2.0, 0])
    return VGroup(below, top)


def box_side(width, height, opacity=0.3, color=OBJ):
    """The shared box seen from the side."""
    return Rectangle(width=width, height=height).set_fill(color, opacity).set_stroke(color, 3)


def ring(point, color, radius=0.22, width=4):
    """A contact marker in the paper's Figure 5 style."""
    return Circle(radius=radius).set_stroke(color, width).move_to(point)


def check_mark(color=GOOD, size=0.36, width=7):
    return VMobject().set_points_as_corners([[-0.5, 0.05, 0], [-0.15, -0.35, 0], [0.55, 0.45, 0]]).scale(size).set_stroke(color, width)


def cross_mark(color=PEN, size=0.3, width=7):
    return VGroup(Line(UL, DR), Line(DL, UR)).scale(size / 2).set_stroke(color, width)


def legend_markers(font_size=18):
    """The paper's Figure 5 colour code."""
    items = VGroup()
    for color, words in ((PEN, "penetration"), (MISS, "missing contact"), (MISOR, "misoriented contact"), (GOOD, "correct contact")):
        items.add(VGroup(Circle(radius=0.11).set_stroke(color, 3), Text(words, font_size=font_size).set_color(GREY_A)).arrange(RIGHT, buff=0.12))
    return items.arrange(RIGHT, buff=0.45)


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


class Crate:
    """The box drawn in an oblique view: front, top and left faces visible, the others
    seen through. Box coordinates run from -1 to 1 along length (x), height (y) and
    depth (z, -1 at the front)."""

    def __init__(self, center=ORIGIN, size=(3.0, 1.2, 1.4), slant=(-0.45, 0.3), color=OBJ):
        self.center = np.array(center, dtype=float)
        self.size = size
        self.slant = np.array([slant[0], slant[1], 0.0])
        self.color = color

    def at(self, x, y, z):
        w, h, d = self.size
        return self.center + np.array([x * w / 2, y * h / 2, 0.0]) + self.slant * (z * d / 2)

    def corners(self, axis, sign):
        k = "xyz".index(axis)
        others = [i for i in range(3) if i != k]
        points = []
        for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
            v = [0, 0, 0]
            v[k], v[others[0]], v[others[1]] = sign, a, b
            points.append(self.at(*v))
        return points

    def mob(self, fill=1.0):
        c = self.color
        faces = VGroup(
            Polygon(*self.corners("x", -1)).set_fill(c, 0.12 * fill),
            Polygon(*self.corners("y", 1)).set_fill(c, 0.32 * fill),
            Polygon(*self.corners("z", -1)).set_fill(c, 0.2 * fill),
        ).set_stroke(c, 2.5)
        hidden = VGroup(*[DashedLine(self.at(1, -1, 1), self.at(*p), dash_length=0.07) for p in ((-1, -1, 1), (1, 1, 1), (1, -1, -1))])
        hidden.set_stroke(c, 1.5, opacity=0.55)
        return VGroup(hidden, faces)


def anchor_dot(point, color, radius=0.09):
    return Dot(point, radius=radius).set_fill(color, 1).set_stroke(BLACK, 1.5)


def normal_arrow(point, direction, color, length=0.7):
    return Arrow(point, point + unit(direction) * length, buff=0.06, thickness=2.5, max_tip_length_to_length_ratio=0.3).set_color(color)


def stream(width, color, seed_value, amp=0.18, n=90):
    """A wavy track: one recorded motion over time."""
    rng = np.random.default_rng(seed_value)
    xs = np.linspace(-width / 2, width / 2, n)
    a, b, p1, p2 = rng.uniform(1.0, 2.2), rng.uniform(2.5, 4.0), rng.uniform(0, TAU), rng.uniform(0, TAU)
    ys = amp * (0.7 * np.sin(a * xs + p1) + 0.3 * np.sin(b * xs + p2))
    return VMobject().set_points_smoothly([np.array([x, y, 0]) for x, y in zip(xs, ys)]).set_stroke(color, 3)


def mesh_edges(points, max_len):
    """Delaunay edges among 2D points, without the long ones."""
    pts = np.array(points)[:, :2]
    edges = set()
    for tri in Delaunay(pts).simplices:
        for i, j in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[0], tri[2])):
            if np.linalg.norm(pts[i] - pts[j]) <= max_len:
                edges.add((min(i, j), max(i, j)))
    return sorted(edges)


def laplacian(n, edges):
    """Uniform graph Laplacian: L v_i = v_i - average of its neighbours."""
    A = np.zeros((n, n))
    for i, j in edges:
        A[i, j] = A[j, i] = 1.0
    return np.eye(n) - A / np.maximum(A.sum(axis=1, keepdims=True), 1)


def neighbours(i, edges):
    return [b if a == i else a for a, b in edges if i in (a, b)]


def freeze(*mobs):
    for m in mobs:
        m.clear_updaters()


# ------------------------------------------------------------------------ clips


class intro(Narrated, InteractiveScene, Scene2D):
    def construct(self):
        G = -3.25
        r1, r2 = Figure("robot", ROBOT, 2.8, 1), Figure("robot", ROBOT, 2.8, -1)
        walk = ValueTracker(0.0)
        pair = always_redraw(lambda: pair_picture(r1, r2, [-2.6 + walk.get_value(), G + 1.4, 0], (2.4, 0.95), G, walked=walk.get_value()))
        floor = ground(G)
        name = Text("CoCarry", font_size=64)
        full = VGroup(
            Text("Contact–Support-Structured Retargeting", font_size=28),
            Text("for Dual-Humanoid Cooperative Carrying", font_size=28),
        ).arrange(DOWN, buff=0.12)
        byline = Text("Lin, Du et al. · Tongji University and collaborators · arXiv 2610.32460 · October 2026", font_size=20).set_color(GREY_B)
        VGroup(name, full, byline).arrange(DOWN, buff=0.28).to_edge(UP, buff=0.45)

        ## The second paper in this series is CoCarry, from Tongji University and
        ## collaborators, posted in October 2026. Its subject is two humanoid robots
        ## carrying one box together.
        self.play(Write(name), FadeIn(floor), FadeIn(pair), run_time=1.0)
        self.play(FadeIn(full, shift=UP * 0.15), walk.animate.set_value(0.5), rate_func=linear, run_time=0.9)
        self.play(walk.animate.set_value(1.6), rate_func=linear, run_time=max(self.time_to("Tongji"), 0.5))
        self.play(FadeIn(byline, shift=UP * 0.1), walk.animate.set_value(2.4), rate_func=linear, run_time=max(self.time_to("two humanoid robots"), 0.8))
        self.play(walk.animate.set_value(4.8), FlashAround(pair, color=ROBOT, time_width=0.5), rate_func=linear, run_time=max(self.left() - 0.2, 2.0))

        ## Humanoids have gotten good at moving like people, by copying people. The recipe
        ## has three steps. Record a person with motion capture. Convert that motion to the
        ## robot's body. Then train a controller to follow it, in a physics simulator.
        freeze(pair)
        self.play(FadeOut(VGroup(name, full, byline, pair, floor)), run_time=0.6)
        person = Figure("human", LEAD, 3.4, 1)
        bot = Figure("robot", ROBOT, 3.0, 1)
        G2 = -2.6
        stride = ValueTracker(0.0)
        walkers = always_redraw(lambda: VGroup(
            person.draw(person.pose_at(-2.6, G2, walked=stride.get_value())),
            bot.draw(bot.pose_at(2.6, G2, walked=stride.get_value())),
        ))
        copy_arrow = Arrow(LEFT * 1.1, RIGHT * 1.1, buff=0).set_color(GREY_B).move_to([0, G2 + 2.0, 0])
        copy_word = Text("copy", font_size=24).set_color(GREY_A).next_to(copy_arrow, UP, buff=0.12)
        floor2 = Line([-5.5, G2, 0], [5.5, G2, 0]).set_stroke(GREY_C, 2)
        self.play(FadeIn(walkers), ShowCreation(floor2), run_time=0.6)
        self.play(stride.animate.set_value(1.6), GrowArrow(copy_arrow), FadeIn(copy_word), rate_func=linear, run_time=max(self.time_to("The recipe") - 0.6, 1.2))
        freeze(walkers)
        self.play(FadeOut(VGroup(walkers, copy_arrow, copy_word, floor2)), run_time=0.5)

        frames = VGroup(*[RoundedRectangle(width=4.0, height=3.9, corner_radius=0.15).set_stroke(GREY_B, 1.5).set_fill(GREY_E, 0.25) for _ in range(3)])
        frames.arrange(RIGHT, buff=0.55).move_to(DOWN * 0.2)
        names = VGroup(
            Text("1  motion capture", font_size=24).set_color(LEAD),
            Text("2  retargeting", font_size=24),
            Text("3  motion imitation", font_size=24).set_color(ROBOT),
        )
        for n, fr in zip(names, frames):
            n.next_to(fr, DOWN, buff=0.25)
        arrows = VGroup(*[Arrow(frames[k].get_right(), frames[k + 1].get_left(), buff=0.08).set_color(GREY_B) for k in range(2)])
        heading = Text("the recipe", font_size=36).to_edge(UP, buff=0.5)
        # 1: a person in a capture suit, markers on the joints, two cameras
        c0 = frames[0].get_center()
        actor = Figure("human", LEAD, 2.4, 1)
        a_lm = actor.pose_at(c0[0] - 0.1, c0[1] - 1.55, hands=(c0 + np.array([0.7, -0.05, 0]), c0 + np.array([0.35, 0.3, 0])), walked=0.25)
        markers = VGroup(*[Dot(a_lm[k], radius=0.055).set_fill(WHITE, 1) for k in ("head", "shoulder", "elbow_n", "hand_n", "pelvis", "knee_n", "ankle_n", "knee_f", "hand_f")])
        cams = VGroup()
        for corner, angle in ((frames[0].get_corner(UL) + np.array([0.45, -0.35, 0]), -0.5), (frames[0].get_corner(UR) + np.array([-0.45, -0.35, 0]), 0.5)):
            body = RoundedRectangle(width=0.42, height=0.26, corner_radius=0.06).set_fill("#1A1A1A", 1).set_stroke(GREY_A, 1.5)
            lens = Circle(radius=0.07).set_fill(GREY_A, 0.6).set_stroke(GREY_A, 1)
            cams.add(VGroup(body, lens).rotate(angle).move_to(corner))
        panel1 = VGroup(actor.draw(a_lm), markers, cams)
        # 2: the same pose, on a robot
        c1 = frames[1].get_center()
        small_h = Figure("human", LEAD, 2.2, 1)
        small_r = Figure("robot", ROBOT, 2.0, 1)
        h_lm = small_h.pose_at(c1[0] - 1.15, c1[1] - 1.45, hands=(c1 + np.array([-0.55, -0.1, 0]), c1 + np.array([-0.8, 0.25, 0])), walked=0.25)
        r_lm = small_r.pose_at(c1[0] + 0.95, c1[1] - 1.45, hands=(c1 + np.array([1.4, -0.25, 0]), c1 + np.array([1.2, 0.05, 0])), walked=0.22)
        to_robot = Arrow(c1 + LEFT * 0.35, c1 + RIGHT * 0.45, buff=0).set_color(GREY_B)
        panel2 = VGroup(small_h.draw(h_lm, opacity=0.8), to_robot, small_r.draw(r_lm))
        # 3: a robot learning to follow, in a physics scene
        c2 = frames[2].get_center()
        G3 = c2[1] - 1.45
        sim_floor = VGroup(
            Line([c2[0] - 1.8, G3, 0], [c2[0] + 1.8, G3, 0]),
            *[Line([c2[0] + x, G3, 0], [c2[0] + 1.5 * x, G3 - 0.35, 0]) for x in np.linspace(-1.6, 1.6, 9)],
            Line([c2[0] - 2.0, G3 - 0.35, 0], [c2[0] + 2.0, G3 - 0.35, 0]),
        ).set_stroke(GREY_D, 1.5)
        gravity = VGroup(Arrow(UP * 0.3, DOWN * 0.3, buff=0).set_color(GREY_B), Text("gravity", font_size=16).set_color(GREY_B))
        gravity[1].next_to(gravity[0], RIGHT, buff=0.08)
        gravity.move_to(c2 + np.array([1.2, 1.25, 0]))
        sim_label = Text("physics simulator", font_size=16).set_color(GREY_B).move_to(c2 + np.array([-0.95, 1.6, 0]))
        learner = Figure("robot", ROBOT, 2.0, 1)
        trot = ValueTracker(0.0)
        reference = learner.draw(learner.pose_at(c2[0] - 0.1, G3, walked=0.0), opacity=0.25)
        live_learner = always_redraw(lambda: learner.draw(learner.pose_at(c2[0] - 0.1, G3, walked=trot.get_value())))
        ctrl = card("controller", ROBOT, 18, height=0.42).move_to(c2 + np.array([-0.95, 1.15, 0]))
        self.play(FadeIn(heading, shift=DOWN * 0.15), LaggedStart(*[FadeIn(fr) for fr in frames], lag_ratio=0.2), run_time=0.8)
        self.until("Record a person")
        self.play(FadeIn(panel1[0]), FadeIn(cams, lag_ratio=0.3), FadeIn(names[0], shift=UP * 0.1), run_time=0.7)
        self.play(LaggedStart(*[GrowFromCenter(m) for m in markers], lag_ratio=0.08), run_time=0.8)
        self.until("Convert that motion")
        self.play(GrowArrow(arrows[0]), FadeIn(panel2[0]), FadeIn(names[1], shift=UP * 0.1), run_time=0.6)
        self.play(GrowArrow(to_robot), FadeIn(panel2[2], shift=RIGHT * 0.15), run_time=0.7)
        self.until("Then train")
        self.play(GrowArrow(arrows[1]), FadeIn(sim_floor), FadeIn(names[2], shift=UP * 0.1), FadeIn(reference), FadeIn(live_learner), run_time=0.6)
        self.play(FadeIn(ctrl), FadeIn(gravity), FadeIn(sim_label), run_time=0.5)
        self.play(trot.animate.set_value(0.9), rate_func=linear, run_time=max(self.left() - 0.2, 1.2))

        ## The middle step is called retargeting. A robot's limbs have different lengths,
        ## and different joints, from a person's, so a recorded pose can't be copied
        ## directly. It has to be translated.
        freeze(live_learner)
        everything = VGroup(frames, names, arrows, panel1, panel2, sim_floor, gravity, sim_label, reference, live_learner, ctrl)
        self.play(FadeOut(VGroup(*[m for m in everything if m not in (frames[1], names[1])])), FadeOut(panel2), heading.animate.become(Text("retargeting", font_size=44).to_edge(UP, buff=0.5)), run_time=0.7)
        self.play(FadeOut(frames[1]), FadeOut(names[1]), run_time=0.3)
        G4 = -3.1
        big_h = Figure("human", LEAD, 3.3, 1)
        big_r = Figure("robot", ROBOT, 2.7, 1)
        hx, rx = -3.4, 2.8
        reach = lambda fig, x: (np.array([x + 0.33 * fig.H, G4 + 0.62 * fig.H, 0]), np.array([x + 0.25 * fig.H, G4 + 0.72 * fig.H, 0]))
        lm_h = big_h.pose_at(hx, G4, hands=reach(big_h, hx), walked=0.3, lean=0.05)
        lm_r = big_r.pose_at(rx, G4, hands=reach(big_r, rx), walked=0.3 * 2.7 / 3.3, lean=0.05)
        human_mob, robot_mob = big_h.draw(lm_h), big_r.draw(lm_r)
        floor4 = Line([-6.6, G4, 0], [6.6, G4, 0]).set_stroke(GREY_C, 2)
        tags = VGroup(Text("person", font_size=24).set_color(LEAD).next_to(lm_h["head"], UP, buff=0.35), Text("humanoid robot", font_size=24).set_color(ROBOT).next_to(lm_r["head"], UP, buff=0.35))
        self.play(ShowCreation(floor4), FadeIn(human_mob), FadeIn(robot_mob), FadeIn(tags), run_time=0.8)

        def limb_marks(lm, color):
            return VGroup(
                Line(lm["shoulder"], lm["elbow_n"]), Line(lm["elbow_n"], lm["hand_n"]),
                Line(lm["pelvis"], lm["knee_n"]), Line(lm["knee_n"], lm["ankle_n"]),
            ).set_stroke(color, 5)

        def length_bars(lm, color, x):
            parts = [("upper arm", "shoulder", "elbow_n"), ("forearm", "elbow_n", "hand_n"), ("thigh", "pelvis", "knee_n"), ("shin", "knee_n", "ankle_n")]
            return VGroup(*[Line(ORIGIN, RIGHT * np.linalg.norm(lm[b] - lm[a])).set_stroke(color, 6) for _, a, b in parts])

        h_bars, r_bars = length_bars(lm_h, LEAD, 0), length_bars(lm_r, ROBOT, 0)
        rows = VGroup()
        for k, words in enumerate(("upper arm", "forearm", "thigh", "shin")):
            label = Text(words, font_size=20).set_color(GREY_A)
            hb, rb = h_bars[k].set_stroke(width=9), r_bars[k].set_stroke(width=9)
            VGroup(hb, rb).arrange(DOWN, buff=0.08, aligned_edge=LEFT)
            rows.add(VGroup(label, VGroup(hb, rb)).arrange(RIGHT, buff=0.25))
        rows.arrange(DOWN, buff=0.25, aligned_edge=RIGHT).move_to([-0.1, 1.5, 0])
        rows_key = VGroup(Text("person", font_size=18).set_color(LEAD), Text("robot", font_size=18).set_color(ROBOT)).arrange(RIGHT, buff=0.4).next_to(rows, UP, buff=0.2)
        rows.add(rows_key)
        for r in rows[:4]:
            r[1].align_to(rows[0][1], LEFT)
        self.until("different lengths")
        self.play(*[ShowPassingFlash(m, time_width=0.8) for m in (limb_marks(lm_h, WHITE), limb_marks(lm_r, WHITE))], LaggedStart(*[FadeIn(r, shift=RIGHT * 0.1) for r in rows], lag_ratio=0.15), run_time=1.0)
        self.until("different joints")
        joints_h = VGroup(*[Circle(radius=0.16).set_stroke(WHITE, 2.5).move_to(lm_h[k]) for k in ("shoulder", "elbow_n", "pelvis", "knee_n")])
        joints_r = VGroup(*[Square(side_length=0.3).set_stroke(WHITE, 2.5).move_to(lm_r[k]) for k in ("shoulder", "elbow_n", "pelvis", "knee_n")])
        self.play(FadeIn(joints_h, scale=1.4), FadeIn(joints_r, scale=1.4), run_time=0.6)
        self.play(FadeOut(joints_h), FadeOut(joints_r), run_time=0.4)
        self.until("can't be copied")
        shift = lm_r["pelvis"] - lm_h["pelvis"]
        ghost = big_h.draw({k: (v + shift if k != "up" else v) for k, v in lm_h.items()}, opacity=0.45)
        no = cross_mark(PEN, 0.4).next_to(lm_r["head"], UP, buff=0.95).shift(RIGHT * 0.9)
        no_label = Text("copied as is", font_size=20).set_color(PEN).next_to(no, RIGHT, buff=0.15)
        self.play(FadeOut(rows), TransformFromCopy(human_mob, ghost), run_time=0.9)
        self.play(FadeIn(no, scale=0.6), FadeIn(no_label), run_time=0.4)
        self.until("translated")
        pairs = ("head", "hand_n", "elbow_n", "pelvis", "knee_n", "ankle_n")
        maps = VGroup(*[Arrow(lm_h[k], lm_r[k], buff=0.12, path_arc=-0.35, thickness=2).set_color(GREY_A) for k in pairs])
        translated = Text("translated, joint by joint", font_size=22).set_color(ROBOT).move_to([0, 2.35, 0])
        self.play(FadeOut(VGroup(ghost, no, no_label)), LaggedStart(*[GrowArrow(m) for m in maps], lag_ratio=0.1), FadeIn(translated), run_time=max(self.left() - 0.3, 0.9))

        ## For one robot alone, good retargeting is mostly about looking like the person:
        ## similar joint directions, feet on the floor, hands in roughly the right place.
        self.play(FadeOut(VGroup(maps, translated, human_mob, robot_mob, tags)), run_time=0.5)
        step = ValueTracker(0.0)
        walk_h = always_redraw(lambda: big_h.draw(big_h.pose_at(hx, G4, walked=step.get_value(), hands=None)))
        walk_r = always_redraw(lambda: big_r.draw(big_r.pose_at(rx, G4, walked=step.get_value() * 2.7 / 3.3, hands=None)))
        self.add(walk_h, walk_r)
        self.play(FadeIn(tags), step.animate.set_value(0.6), rate_func=linear, run_time=1.0)

        def direction_marks():
            out = VGroup()
            for fig, x, scale in ((big_h, hx, 1.0), (big_r, rx, 2.7 / 3.3)):
                lm = fig.pose_at(x, G4, walked=step.get_value() * scale)
                for a, b in (("pelvis", "knee_n"), ("pelvis", "knee_f"), ("shoulder", "elbow_n")):
                    out.add(Line(lm[a], lm[b]).set_stroke(WHITE, 4, opacity=0.9))
            return out

        dirs = always_redraw(direction_marks)
        checks = VGroup()
        feet_check = VGroup(check_mark().move_to([hx, G4 - 0.45, 0]), check_mark().move_to([rx, G4 - 0.45, 0]))
        hand_check = VGroup(check_mark().move_to([hx + 1.05, G4 + 1.4, 0]), check_mark().move_to([rx + 0.95, G4 + 1.15, 0]))
        words = VGroup(Text("similar joint directions", font_size=22), Text("feet on the floor", font_size=22), Text("hands roughly in place", font_size=22))
        words.set_color(GREY_A).arrange(DOWN, buff=0.18, aligned_edge=LEFT).move_to([0.0, 1.9, 0])
        self.until("similar joint")
        self.add(dirs)
        self.play(step.animate.set_value(1.4), FadeIn(words[0], shift=RIGHT * 0.1), rate_func=linear, run_time=max(self.time_to("feet on the floor"), 0.8))
        self.play(step.animate.set_value(2.0), FadeIn(feet_check), FadeIn(words[1], shift=RIGHT * 0.1), FadeOut(dirs), rate_func=linear, run_time=max(self.time_to("hands in"), 0.7))
        self.play(step.animate.set_value(3.2), FadeIn(hand_check), FadeIn(words[2], shift=RIGHT * 0.1), rate_func=linear, run_time=max(self.left() - 0.1, 1.0))

        ## With two robots carrying a box, that's not enough. The four hands have to grip
        ## the same box, at compatible places, while the box moves along one path.
        freeze(walk_h, walk_r)
        self.remove(dirs)
        self.play(FadeOut(VGroup(walk_h, walk_r, tags, feet_check, hand_check, words, heading)), run_time=0.5)
        h1, h2 = Figure("human", LEAD, 3.0, 1), Figure("human", ASSIST, 3.0, -1)
        R1, R2 = Figure("robot", ROBOT, 2.8, 1), Figure("robot", ROBOT, 2.8, -1)
        move = ValueTracker(0.0)
        glow = ValueTracker(0.0)
        BOX = (2.5, 0.95)
        start_x = -2.4

        def robots_carrying():
            s = move.get_value()
            box, a, b = carried(R1, R2, [start_x + s, G4 + 1.4, 0], BOX, G4, walked=s)
            out = VGroup(box, R1.draw(a), R2.draw(b))
            if glow.get_value() > 0:
                for lm in (a, b):
                    for tag in "nf":
                        out.add(Dot(lm["hand_" + tag], radius=0.14).set_fill(OBJ, 0.35 * glow.get_value()).set_stroke(WHITE, 2.5, opacity=glow.get_value()))
            return out

        humans = pair_picture(h1, h2, [start_x, G4 + 1.5, 0], BOX, G4)
        human_tags = VGroup(Text("people", font_size=24).set_color(GREY_A).next_to(humans, UP, buff=0.3))
        self.play(FadeIn(humans), FadeIn(human_tags), run_time=0.7)
        robots = always_redraw(robots_carrying)
        robot_tag = Text("two robots", font_size=24).set_color(ROBOT).move_to(human_tags)
        self.play(FadeOut(humans), FadeIn(robots), ReplacementTransform(human_tags, robot_tag), run_time=0.8)
        self.until("The four hands")
        self.play(glow.animate.set_value(1.0), run_time=0.6)
        four = Text("4 hands, one box", font_size=24).next_to(robot_tag, DOWN, buff=0.15)
        self.play(FadeIn(four), run_time=0.4)
        path = DashedLine([start_x, G4 + 1.4, 0], [start_x + 5.0, G4 + 1.4, 0], dash_length=0.12).set_stroke(OBJ, 2.5)
        self.until("moves along")
        self.add(path, robots)
        self.play(ShowCreation(path), run_time=0.4)
        self.play(move.animate.set_value(2.2), rate_func=linear, run_time=max(self.left() - 0.2, 1.5))

        ## The two bodies have to keep the right distance from each other. And both have to
        ## stay supported on the ground.
        def spacing():
            s = move.get_value()
            _, a, b = carried(R1, R2, [start_x + s, G4 + 1.4, 0], BOX, G4, walked=s)
            y = a["head"][1] + 0.55
            p, q = np.array([a["pelvis"][0], y, 0]), np.array([b["pelvis"][0], y, 0])
            bar = VGroup(Line(p, q), Line(p + UP * 0.15, p + DOWN * 0.15), Line(q + UP * 0.15, q + DOWN * 0.15)).set_stroke(WHITE, 3)
            return bar

        bracket = always_redraw(spacing)
        dist_label = Text("the right distance", font_size=24).move_to([0.5, G4 + 3.75, 0])
        self.play(FadeOut(path), FadeOut(four), FadeOut(robot_tag), glow.animate.set_value(0.0), FadeIn(bracket), FadeIn(dist_label), run_time=0.7)
        self.play(move.animate.set_value(3.0), rate_func=linear, run_time=max(self.time_to("And both") - 0.1, 0.8))

        def soles():
            s = move.get_value()
            _, a, b = carried(R1, R2, [start_x + s, G4 + 1.4, 0], BOX, G4, walked=s)
            out = VGroup()
            for lm in (a, b):
                for tag in "nf":
                    if lm["ankle_" + tag][1] < G4 + 0.15:
                        x = (lm["ankle_" + tag][0] + lm["toe_" + tag][0]) / 2
                        out.add(Line([x - 0.2, G4 - 0.08, 0], [x + 0.2, G4 - 0.08, 0]).set_stroke(GOOD, 6))
            return out

        support = always_redraw(soles)
        support_label = Text("supported on the ground", font_size=24).set_color(GOOD).move_to([0.5, G4 - 0.45, 0])
        self.add(support)
        self.play(FadeIn(support_label), move.animate.set_value(3.6), rate_func=linear, run_time=max(self.left() - 0.1, 1.0))

        ## The paper's point fits in one sentence: good individual retargeting does not
        ## imply good cooperative retargeting.
        freeze(robots, bracket, support)
        self.play(FadeOut(VGroup(robots, bracket, support, dist_label, support_label, floor4)), run_time=0.6)
        line1 = Text("Good individual retargeting", font_size=44)
        line2 = Text("does not imply", font_size=44).set_color(GREY_B)
        line3 = Text("good cooperative retargeting.", font_size=44)
        claim = VGroup(line1, line2, line3).arrange(DOWN, buff=0.25).move_to(UP * 1.4)
        solo = Figure("robot", ROBOT, 2.2, 1)
        solo_pic = solo.draw(solo.pose_at(-4.2, -3.2))
        duo = pair_picture(Figure("robot", BASE, 2.2, 1), Figure("robot", BASE, 2.2, -1), [2.2, -3.2 + 1.1, 0], (1.9, 0.75), -3.2)
        solo_tag = VGroup(Text("individual", font_size=26), check_mark()).arrange(RIGHT, buff=0.2).next_to(solo_pic, RIGHT, buff=0.5)
        duo_tag = VGroup(Text("cooperative", font_size=26), cross_mark()).arrange(RIGHT, buff=0.2).next_to(duo, RIGHT, buff=0.4)
        self.play(FadeIn(line1, shift=UP * 0.2), run_time=0.7)
        self.until("does not imply")
        self.play(FadeIn(line2, shift=UP * 0.2), run_time=0.5)
        self.play(FadeIn(line3, shift=UP * 0.2), run_time=0.6)
        self.play(FadeIn(solo_pic), FadeIn(solo_tag), run_time=0.5)
        self.play(FadeIn(duo), FadeIn(duo_tag), run_time=max(self.left() - 0.2, 0.5))

        ## This video covers retargeting, what goes wrong when the two carriers are handled
        ## separately, and the CoCarry dataset. The next video covers the method, and the
        ## results.
        self.play(FadeOut(VGroup(claim, solo_pic, solo_tag, duo, duo_tag)), run_time=0.5)
        chips = VGroup(
            card("retargeting", ROBOT, 26, width=3.6, height=0.8),
            card("what goes wrong", PEN, 26, width=3.6, height=0.8),
            card("the CoCarry dataset", OBJ, 26, width=3.6, height=0.8),
            card("the method & results", GREY_B, 26, width=3.6, height=0.8),
        ).arrange(DOWN, buff=0.3).move_to(LEFT * 0.8 + DOWN * 0.1)
        part = VGroup(
            Text("this video", font_size=22).set_color(GREY_A).next_to(VGroup(*chips[:3]), RIGHT, buff=0.6),
            Text("part 2", font_size=22).set_color(GREY_B).next_to(chips[3], RIGHT, buff=0.6),
        )
        brace = Brace(VGroup(*chips[:3]), RIGHT, buff=0.2).set_color(GREY_A)
        part[0].next_to(brace, RIGHT, buff=0.2)
        self.play(FadeIn(chips[0], shift=UP * 0.15), run_time=0.5)
        self.until("what goes wrong")
        self.play(FadeIn(chips[1], shift=UP * 0.15), run_time=0.5)
        self.until("the CoCarry dataset")
        self.play(FadeIn(chips[2], shift=UP * 0.15), GrowFromCenter(brace), FadeIn(part[0]), run_time=0.6)
        self.until("The next video")
        self.play(FadeIn(dim(chips[3], 0.55), shift=UP * 0.15), FadeIn(part[1]), run_time=0.6)
        self.play(Indicate(chips[0], color=ROBOT, scale_factor=1.06), run_time=max(self.left() - 0.2, 0.6))
        self.wait(0.3)


class retarget(Narrated, InteractiveScene, Scene2D):
    def construct(self):
        G = -3.0
        human = Figure("human", LEAD, 3.2, 1)
        bot = Figure("robot", ROBOT, 2.6, 1)
        hx, rx = -4.7, -0.7
        scale = bot.H / human.H
        h_targets = dict(pelvis=None, hands=(np.array([hx + 0.95, G + 2.05, 0]), np.array([hx + 0.55, G + 1.25, 0])), feet=None)
        lm_h = human.pose_at(hx, G, hands=h_targets["hands"], walked=0.45, lean=0.12)

        ## First, how retargeting works. A human pose is a set of joint positions and
        ## rotations. A robot pose is a list of joint angles, each with limits.
        floor = Line([-6.8, G, 0], [1.4, G, 0]).set_stroke(GREY_C, 2)
        human_mob = human.draw(lm_h)
        human_tag = Text("human pose", font_size=24).set_color(LEAD).move_to([hx, 2.9, 0])
        human_sub = Text("joint positions and rotations", font_size=18).set_color(GREY_A).next_to(human_tag, DOWN, buff=0.12)
        spots = VGroup(*[Dot(lm_h[k], radius=0.06).set_fill(WHITE, 1) for k in ("head", "shoulder", "elbow_n", "hand_n", "pelvis", "knee_n", "ankle_n", "hand_f", "knee_f", "ankle_f")])
        spins = VGroup()
        for k, r in (("shoulder", 0.3), ("elbow_n", 0.26), ("pelvis", 0.3), ("knee_n", 0.26)):
            spins.add(Arc(start_angle=0.3, angle=4.6, radius=r, arc_center=lm_h[k]).set_stroke(LEAD, 2.5).add_tip(length=0.12, width=0.12))
        self.play(ShowCreation(floor), FadeIn(human_mob), FadeIn(human_tag), run_time=0.7)
        self.until("joint positions")
        self.play(FadeIn(human_sub), LaggedStart(*[GrowFromCenter(s) for s in spots], lag_ratio=0.05), run_time=0.7)
        self.play(LaggedStart(*[ShowCreation(s) for s in spins], lag_ratio=0.15), run_time=0.8)

        neutral = bot.pose_at(rx, G)
        start = dict(pelvis=neutral["pelvis"], hands=(neutral["hand_n"], neutral["hand_f"]), feet=(neutral["ankle_n"], neutral["ankle_f"]))
        ground_pt = np.array([hx, G, 0])
        to_robot = lambda p: (np.array(p) - ground_pt) * scale + np.array([rx, G, 0])
        goal = dict(pelvis=to_robot(lm_h["pelvis"]), hands=(to_robot(lm_h["hand_n"]), to_robot(lm_h["hand_f"])), feet=(to_robot(lm_h["ankle_n"]), to_robot(lm_h["ankle_f"])))
        mix = ValueTracker(0.0)

        def robot_lm():
            a = mix.get_value()
            pelvis = interpolate(start["pelvis"], goal["pelvis"], a)
            hands = [interpolate(s, g, a) for s, g in zip(start["hands"], goal["hands"])]
            feet = [interpolate(s, g, a) for s, g in zip(start["feet"], goal["feet"])]
            return bot.solve(pelvis, hands, feet, lean=0.12 * a)

        def angles(lm):
            f = bot.facing
            down = -lm["up"]

            def ang(a, b):
                return f * np.arctan2(a[0] * b[1] - a[1] * b[0], a[0] * b[0] + a[1] * b[1])

            return [
                ang(down, lm["knee_n"] - lm["pelvis"]), ang(lm["knee_n"] - lm["pelvis"], lm["ankle_n"] - lm["knee_n"]),
                ang(down, lm["elbow_n"] - lm["shoulder"]), ang(lm["elbow_n"] - lm["shoulder"], lm["hand_n"] - lm["elbow_n"]),
                ang(down, lm["knee_f"] - lm["pelvis"]), ang(lm["knee_f"] - lm["pelvis"], lm["ankle_f"] - lm["knee_f"]),
            ]

        limits = [(-0.7, 2.0), (-2.4, 0.1), (-1.0, 2.8), (-0.1, 2.6), (-0.7, 2.0), (-2.4, 0.1)]
        centers = [np.array([2.65 + 1.3 * (k % 3), 1.05 - 1.55 * (k // 3), 0]) for k in range(6)]
        dial_faces = VGroup()
        for k, (c, (lo, hi)) in enumerate(zip(centers, limits)):
            dial_faces.add(VGroup(
                Circle(radius=0.48).move_to(c).set_stroke(GREY_C, 1.5),
                AnnularSector(angle=hi - lo, start_angle=PI / 2 + lo, inner_radius=0.2, outer_radius=0.48, arc_center=c, fill_color=ROBOT, fill_opacity=0.25),
                Tex(rf"q_{k + 1}", font_size=30).set_color(ROBOT).next_to(c + DOWN * 0.48, DOWN, buff=0.1),
            ))
        needles = always_redraw(lambda: VGroup(*[
            Line(c, c + 0.44 * np.array([np.cos(PI / 2 + a), np.sin(PI / 2 + a), 0])).set_stroke(WHITE, 3) for c, a in zip(centers, angles(robot_lm()))
        ]))
        robot_mob = always_redraw(lambda: bot.draw(robot_lm()))
        robot_tag = Text("robot pose", font_size=24).set_color(ROBOT).move_to([3.95, 2.9, 0])
        robot_sub = Text("joint angles, each with limits", font_size=18).set_color(GREY_A).next_to(robot_tag, DOWN, buff=0.12)
        limit_note = note("shaded: the range each joint allows").next_to(dial_faces, DOWN, buff=0.3)
        self.until("A robot pose")
        self.play(FadeIn(robot_mob), FadeIn(robot_tag), FadeIn(robot_sub), run_time=0.6)
        self.play(LaggedStart(*[FadeIn(VGroup(d, nd)) for d, nd in zip(dial_faces, needles)], lag_ratio=0.1), run_time=max(self.time_to("each with limits"), 0.8))
        self.add(needles)
        self.play(LaggedStart(*[Indicate(d[1], color=ROBOT, scale_factor=1.08) for d in dial_faces], lag_ratio=0.08), FadeIn(limit_note), run_time=max(self.left() - 0.2, 0.8))

        ## Retargeting searches for the robot joint angles that best match the human pose.
        ## Key points like the hands, feet and pelvis should land near where the person's
        ## were, scaled to the robot's size, without breaking joint limits.
        keys = ("hand_n", "hand_f", "ankle_n", "ankle_f", "pelvis")
        human_keys = VGroup(*[Dot(lm_h[k], radius=0.11).set_fill(LEAD, 1).set_stroke(WHITE, 2) for k in keys])
        target_pts = [goal["hands"][0], goal["hands"][1], goal["feet"][0], goal["feet"][1], goal["pelvis"]]
        targets = VGroup(*[Circle(radius=0.13).set_stroke(LEAD, 3).move_to(p) for p in target_pts])
        first_mismatch = sum(np.linalg.norm(robot_lm()[k] - p) for k, p in zip(keys, target_pts))
        gauge_frame = Rectangle(width=3.0, height=0.26).set_stroke(GREY_C, 1.5).move_to([3.95, -2.55, 0])
        gauge = always_redraw(lambda: Rectangle(width=max(3.0 * sum(np.linalg.norm(robot_lm()[k] - p) for k, p in zip(keys, target_pts)) / first_mismatch, 0.01), height=0.26)
                              .set_stroke(width=0).set_fill(LEAD, 0.85).move_to(gauge_frame.get_left(), aligned_edge=LEFT))
        gauge_label = Text("mismatch with the scaled human points", font_size=18).set_color(GREY_A).next_to(gauge_frame, UP, buff=0.12)
        self.play(FadeOut(VGroup(spots, spins, human_sub, limit_note)), run_time=0.4)
        self.play(LaggedStart(*[GrowFromCenter(d) for d in human_keys], lag_ratio=0.1), run_time=0.6)
        self.until("scaled to")
        self.play(*[TransformFromCopy(d, t) for d, t in zip(human_keys, targets)], FadeIn(gauge_frame), FadeIn(gauge), FadeIn(gauge_label), run_time=0.9)
        self.play(mix.animate.set_value(1.0), run_time=max(self.time_to("without breaking") - 0.1, 1.2))
        self.play(LaggedStart(*[Indicate(d[1], color=WHITE, scale_factor=1.1) for d in dial_faces], lag_ratio=0.08), run_time=max(self.left() - 0.2, 0.8))

        ## Run that for every frame, starting each search from the previous frame's answer,
        ## and a human motion becomes a robot motion. A recent general-purpose method of
        ## this kind is GMR, short for General Motion Retargeting. It's the starting point
        ## in this paper.
        freeze(robot_mob, needles, gauge)
        self.play(FadeOut(VGroup(human_mob, human_keys, targets, robot_mob, needles, dial_faces, gauge, gauge_frame, gauge_label, human_tag, robot_tag, robot_sub, floor)), run_time=0.6)
        tiny_h, tiny_r = Figure("human", LEAD, 1.45, 1), Figure("robot", ROBOT, 1.25, 1)
        strip_h, strip_r, boxes_h, boxes_r = VGroup(), VGroup(), VGroup(), VGroup()
        for i in range(6):
            x = -5.55 + 2.22 * i
            boxes_h.add(Rectangle(width=1.95, height=1.75).set_stroke(GREY_C, 1.5).move_to([x, 1.75, 0]))
            boxes_r.add(Rectangle(width=1.95, height=1.75).set_stroke(GREY_C, 1.5).move_to([x, -0.75, 0]))
            strip_h.add(tiny_h.draw(tiny_h.pose_at(x - 0.1, 1.75 - 0.78, walked=0.22 * i)))
            strip_r.add(tiny_r.draw(tiny_r.pose_at(x - 0.1, -0.75 - 0.78, walked=0.19 * i)))
        row_names = VGroup(Text("human, frame by frame", font_size=20).set_color(LEAD).next_to(boxes_h, UP, buff=0.18).align_to(boxes_h, LEFT),
                           Text("robot", font_size=20).set_color(ROBOT).next_to(boxes_r, UP, buff=0.18).align_to(boxes_r, LEFT))
        hops = VGroup(*[CurvedArrow(boxes_r[i].get_bottom() + RIGHT * 0.3 + DOWN * 0.08, boxes_r[i + 1].get_bottom() + LEFT * 0.3 + DOWN * 0.08, angle=PI / 2.4).set_color(ROBOT) for i in range(5)])
        hop_label = Text("each search starts from the last answer", font_size=20).set_color(GREY_A).next_to(hops, DOWN, buff=0.15)
        self.play(FadeIn(boxes_h), FadeIn(boxes_r), FadeIn(strip_h, lag_ratio=0.1), FadeIn(row_names), run_time=0.8)
        for i in range(6):
            anims = [FadeIn(strip_r[i], shift=DOWN * 0.1)]
            if i:
                anims.append(ShowCreation(hops[i - 1]))
            if i == 1:
                anims.append(FadeIn(hop_label))
            self.play(*anims, run_time=max(min(self.time_to("A recent") / max(6 - i, 1), 0.7), 0.3))
        gmr = VGroup(
            Text("GMR", font_size=44).set_color(GMR_C),
            Text("General Motion Retargeting", font_size=24),
            Text("Araujo, Ze, Xu, Wu & Liu, 2025", font_size=18).set_color(GREY_B),
        ).arrange(DOWN, buff=0.12)
        start_here = Text("the starting point in this paper", font_size=22).set_color(GREY_A)
        self.until("GMR")
        self.play(FadeOut(VGroup(boxes_h, strip_h, row_names, hops, hop_label)), VGroup(boxes_r, strip_r).animate.scale(0.75).to_edge(DOWN, buff=0.6), run_time=0.6)
        gmr.move_to(UP * 1.6)
        start_here.next_to(gmr, DOWN, buff=0.35)
        self.play(FadeIn(gmr[0], scale=0.9), run_time=0.4)
        self.until("short for")
        self.play(FadeIn(gmr[1:], shift=UP * 0.1), run_time=0.6)
        self.until("starting point")
        self.play(FadeIn(start_here, shift=UP * 0.1), run_time=max(self.left() - 0.2, 0.5))

        ## Matching body points one at a time ignores the world around the body. If a
        ## person's hand rests on a box, the robot's shorter arm may end up inside the box,
        ## or hovering above it.
        self.play(FadeOut(VGroup(gmr, start_here, boxes_r, strip_r)), run_time=0.5)
        G = -3.0
        floor = Line([-6.8, G, 0], [6.8, G, 0]).set_stroke(GREY_C, 2)
        person = Figure("human", LEAD, 2.8, 1)
        px = -5.1
        box_w, box_h = 1.4, 1.25
        on_top = lambda x: np.array([x + 0.9, G + box_h + 0.04, 0])
        crate_h = box_side(box_w, box_h).move_to([px + 0.45 + box_w / 2, G + box_h / 2, 0])
        lm_p = person.pose_at(px, G, hands=(on_top(px), on_top(px) + np.array([0.03, 0.1, 0])), lean=0.42, crouch=0.04)
        hand_spot = lm_p["hand_n"]
        rel = (hand_spot - np.array([px, G, 0]))
        small = Figure("robot", BASE, 2.3, 1)
        ax, bx = -1.0, 3.2
        crate_a = box_side(box_w, box_h).move_to([ax + 0.45 + box_w / 2, G + box_h / 2, 0])
        crate_b = box_side(box_w, box_h).move_to([bx + 0.62 + box_w / 2, G + box_h / 2, 0])
        sunk = np.array([ax, G, 0]) + rel * small.H / person.H
        lm_a = small.pose_at(ax, G, hands=(sunk, sunk + np.array([0.03, 0.09, 0])), lean=0.42, crouch=0.04)
        lm_b = small.pose_at(bx, G, hands=(on_top(bx + 0.17), on_top(bx + 0.17)), lean=0.25)
        tag_p = Text("person", font_size=22).set_color(LEAD).next_to(lm_p["head"], UP, buff=0.35)
        tag_a = Text("robot: scaled hand point", font_size=20).set_color(GREY_A).next_to(lm_a["head"], UP, buff=0.35).shift(RIGHT * 0.4)
        tag_b = Text("robot: same hand point", font_size=20).set_color(GREY_A).next_to(lm_b["head"], UP, buff=0.35).shift(RIGHT * 0.4)
        rest = VGroup(ring(hand_spot, GOOD, 0.24), Text("rests on the box", font_size=20).set_color(GOOD))
        rest[1].next_to(crate_h, UP, buff=0.6).shift(RIGHT * 0.5)
        inside = VGroup(ring(lm_a["hand_n"], PEN, 0.26), Text("inside the box", font_size=20).set_color(PEN))
        inside[1].next_to(crate_a, DOWN, buff=-0.5).shift(DOWN * 0.95)
        above = VGroup(ring(lm_b["hand_n"], MISS, 0.26), Text("hovering above it", font_size=20).set_color(MISS))
        above[1].next_to(crate_b, DOWN, buff=-0.5).shift(DOWN * 0.95)
        one_at_a_time = Text("each body point matched on its own, nothing about the world", font_size=24).set_color(GREY_A).to_edge(UP, buff=0.5)
        person_mob, a_mob, b_mob = person.draw(lm_p), small.draw(lm_a), small.draw(lm_b)
        VGroup(floor, person_mob, a_mob, b_mob, crate_h, crate_a, crate_b, tag_p, tag_a, tag_b, rest, inside, above).scale(1.22, about_point=np.array([0, G, 0])).shift(UP * 0.45)
        self.play(ShowCreation(floor), FadeIn(person_mob), FadeIn(crate_h), FadeIn(tag_p), run_time=0.7)
        self.play(FadeIn(one_at_a_time, shift=DOWN * 0.1), run_time=0.5)
        self.until("hand rests")
        self.play(ShowCreation(rest[0]), FadeIn(rest[1]), run_time=0.5)
        self.until("shorter arm")
        self.play(FadeIn(a_mob), FadeIn(crate_a), FadeIn(tag_a), run_time=0.6)
        self.until("inside the box")
        self.play(ShowCreation(inside[0]), FadeIn(inside[1]), run_time=0.5)
        self.until("hovering")
        self.play(FadeIn(b_mob), FadeIn(crate_b), FadeIn(tag_b), ShowCreation(above[0]), FadeIn(above[1]), run_time=max(self.left() - 0.2, 0.6))

        ## Interaction-aware methods fix this by preserving relations, not just positions.
        ## A classic idea, from Ho, Komura and Tai in 2010, is the interaction mesh.
        self.play(*[FadeOut(m) for m in self.mobjects], run_time=0.5)
        # A close-up of one arm and the box it rests on
        body_pts = {"neck": np.array([-4.3, 2.75, 0]), "chest": np.array([-4.5, 0.9, 0]), "shoulder": np.array([-3.9, 2.45, 0])}
        top_y = 0.0
        hand_at = np.array([1.2, top_y + 0.1, 0])
        elbow, _ = two_link(body_pts["shoulder"], hand_at, 2.95, 2.75, DOWN)
        arm_pts = [body_pts["shoulder"], interpolate(body_pts["shoulder"], elbow, 0.5), elbow, interpolate(elbow, hand_at, 0.5), hand_at]
        box_pts = [np.array([x, top_y, 0]) for x in (0.2, 2.0, 3.6, 5.2)] + [np.array([0.2, -1.6, 0]), np.array([2.8, -1.7, 0]), np.array([0.2, -3.2, 0]), np.array([4.6, -2.0, 0])]
        names_pts = ["neck", "chest"]
        points = [body_pts["neck"], body_pts["chest"]] + arm_pts + box_pts
        n = len(points)
        HAND = 6  # index of the hand
        FIXED_BODY = [0, 1, 2]
        BOX_IDX = list(range(7, n))
        edges = mesh_edges(points, 3.4)
        big_box = Rectangle(width=5.6, height=3.6).set_fill(OBJ, 0.22).set_stroke(OBJ, 3).move_to([2.9, -1.8, 0])
        arm_mob = VGroup(Line(body_pts["neck"], body_pts["chest"]).set_stroke(LEAD, 16, opacity=0.35),
                         Line(body_pts["shoulder"], elbow).set_stroke(LEAD, 16, opacity=0.35), Line(elbow, hand_at).set_stroke(LEAD, 16, opacity=0.35))
        dots = VGroup(*[Dot(p, radius=0.09).set_fill(LEAD if i < 7 else OBJ, 1).set_stroke(BLACK, 1.5) for i, p in enumerate(points)])
        hand_label = Text("hand", font_size=20).set_color(LEAD).next_to(hand_at, UP, buff=0.25).shift(LEFT * 0.25)
        self.play(FadeIn(big_box), FadeIn(arm_mob), run_time=0.6)
        pos_dot = Dot(hand_at, radius=0.12).set_fill(LEAD, 1)
        pos_label = Text("a position", font_size=22).set_color(GREY_A).next_to(hand_at, UP, buff=0.6).shift(LEFT * 1.4)
        rel_lines = VGroup(*[Line(hand_at, points[j]).set_stroke(WHITE, 2.5) for j in (7, 8, 11, 4)])
        rel_label = Text("relations: where it sits relative to things around it", font_size=22).set_color(WHITE).move_to([0.5, 2.0, 0])
        self.play(FadeIn(pos_dot, scale=0.5), FadeIn(pos_label), run_time=0.5)
        self.until("not just positions")
        self.play(ShowCreation(rel_lines, lag_ratio=0.2), FadeIn(rel_label), run_time=0.8)
        cite = VGroup(Text("interaction mesh", font_size=34), Text("Ho, Komura & Tai, 2010", font_size=20).set_color(GREY_B)).arrange(DOWN, buff=0.12)
        cite.to_corner(UR, buff=0.5)
        self.until("Ho, Komura")
        self.play(FadeOut(rel_label), FadeOut(pos_label), FadeIn(cite[1], shift=DOWN * 0.1), run_time=0.5)
        self.until("interaction mesh")
        self.play(FadeIn(cite[0], shift=DOWN * 0.1), run_time=max(self.left() - 0.2, 0.5))

        ## Connect body points, and nearby points on the object, into a mesh. Then, for
        ## each point, record where it sits relative to its neighbours: the point minus the
        ## average of its neighbours. These are called Laplacian coordinates.
        edge_mob = VGroup(*[Line(points[i], points[j]).set_stroke(GREY_B, 1.8) for i, j in edges])
        self.add(edge_mob, dots)
        self.play(FadeOut(rel_lines), FadeOut(pos_dot), FadeIn(dots, lag_ratio=0.05), run_time=0.8)
        self.until("into a mesh")
        self.play(ShowCreation(edge_mob, lag_ratio=0.03), run_time=1.0)
        nbrs = neighbours(HAND, edges)
        avg = np.mean([points[j] for j in nbrs], axis=0)
        focus = ring(hand_at, WHITE, 0.2, 3)
        nbr_lines = VGroup(*[Line(points[HAND], points[j]).set_stroke(WHITE, 3.5) for j in nbrs])
        nbr_rings = VGroup(*[ring(points[j], WHITE, 0.15, 2.5) for j in nbrs])
        self.until("for each point")
        self.play(ShowCreation(focus), FadeIn(hand_label), run_time=0.4)
        self.until("relative to its neighbours")
        self.play(ShowCreation(nbr_lines), FadeIn(nbr_rings), run_time=0.6)
        gather = VGroup(*[DashedLine(points[j], avg, dash_length=0.07).set_stroke(GREY_A, 1.5) for j in nbrs])
        hollow = Circle(radius=0.12).set_stroke(WHITE, 3).set_fill(BLACK, 1).move_to(avg)
        hollow_label = Text("average of its neighbours", font_size=18).set_color(GREY_A).next_to(hollow, DOWN, buff=0.15).shift(LEFT * 0.4)
        delta = Arrow(avg, hand_at, buff=0.08, thickness=3, max_tip_length_to_length_ratio=0.35).set_color(LEAD)
        formula = Tex(r"\delta_i = v_i - \frac{1}{|N_i|}\sum_{j \in N_i} v_j", isolate=[r"\delta_i =", "v_i", r"- \frac{1}{|N_i|}\sum_{j \in N_i} v_j"], font_size=44)
        formula.move_to([-3.2, -1.6, 0])
        board = SurroundingRectangle(formula, buff=0.25).set_stroke(GREY_D, 1).set_fill(BLACK, 0.9)
        self.until("the point minus")
        self.add(board)
        self.play(FadeIn(board), FadeIn(formula["v_i"]), run_time=0.5)
        self.until("the average")
        self.play(ShowCreation(gather), FadeIn(hollow), FadeIn(hollow_label), FadeIn(formula[r"- \frac{1}{|N_i|}\sum_{j \in N_i} v_j"]), run_time=0.8)
        self.play(GrowArrow(delta), run_time=0.5)
        lap_name = Text("Laplacian coordinate", font_size=22).set_color(LEAD).next_to(board, UP, buff=0.2)
        self.until("Laplacian coordinates")
        self.play(FadeIn(formula[r"\delta_i ="]), FadeIn(lap_name, shift=UP * 0.1), run_time=max(self.left() - 0.2, 0.5))

        ## If the robot keeps the same Laplacian coordinates as the human, every point keeps
        ## its place relative to its neighbours. A hand stays at the same spot on the box,
        ## even though the arm is shorter.
        # The robot's body is smaller: its neck, chest and shoulder sit lower and closer.
        # The arm points are solved so that L V stays as close as possible to the human's,
        # with the body points and the box points held where they are.
        L = laplacian(n, edges)
        V = np.array(points)[:, :2]
        target = L @ V
        moved = V.copy()
        body_shift = np.array([1.15, -0.75])
        for i in FIXED_BODY:
            moved[i] = V[i] + body_shift
        free = [i for i in range(n) if i not in FIXED_BODY and i not in BOX_IDX]
        held = [i for i in range(n) if i not in free]
        solution, *_ = np.linalg.lstsq(L[:, free], target - L[:, held] @ moved[held], rcond=None)
        moved[free] = solution
        R = [np.array([p[0], p[1], 0.0]) for p in moved]
        avg_r = np.mean([R[j] for j in nbrs], axis=0)
        human_ghost = VGroup(arm_mob.copy(), edge_mob.copy(), dots.copy())
        robot_arm = VGroup(Line(R[0], R[1]).set_stroke(ROBOT, 16, opacity=0.35), Line(R[2], R[4]).set_stroke(ROBOT, 16, opacity=0.35), Line(R[4], R[6]).set_stroke(ROBOT, 16, opacity=0.35))
        robot_edges = VGroup(*[Line(R[i], R[j]).set_stroke(GREY_B, 1.8) for i, j in edges])
        robot_dots = VGroup(*[Dot(p, radius=0.09).set_fill(ROBOT if i < 7 else OBJ, 1).set_stroke(BLACK, 1.5) for i, p in enumerate(R)])
        robot_delta = Arrow(avg_r, R[HAND], buff=0.08, thickness=3, max_tip_length_to_length_ratio=0.35).set_color(ROBOT)
        robot_hollow = Circle(radius=0.12).set_stroke(WHITE, 3).set_fill(BLACK, 1).move_to(avg_r)
        self.play(FadeOut(VGroup(gather, hollow_label, nbr_rings, nbr_lines, focus, hand_label)), run_time=0.4)
        self.add(dim(human_ghost, 0.25))
        rule = Tex(r"\delta_i^{\,\mathrm{robot}} \approx \delta_i^{\,\mathrm{human}}", font_size=40).next_to(board, DOWN, buff=0.3)
        self.until("keeps the same")
        self.play(
            Transform(arm_mob, robot_arm), Transform(edge_mob, robot_edges), Transform(dots, robot_dots),
            Transform(delta, robot_delta), Transform(hollow, robot_hollow), FadeIn(rule, shift=UP * 0.1), run_time=1.6,
        )
        # The two offsets side by side, for comparison
        pair_view = VGroup(
            Arrow(ORIGIN, hand_at - avg, buff=0, thickness=3).set_color(LEAD),
            Arrow(ORIGIN, R[HAND] - avg_r, buff=0, thickness=3).set_color(ROBOT),
        )
        pair_view[0].move_to([-5.6, 0.0, 0])
        pair_view[1].next_to(pair_view[0], RIGHT, buff=0.7)
        pair_names = VGroup(Text("human", font_size=18).set_color(LEAD).next_to(pair_view[0], UP, buff=0.12), Text("robot", font_size=18).set_color(ROBOT).next_to(pair_view[1], UP, buff=0.12))
        self.until("every point keeps")
        self.play(TransformFromCopy(delta, pair_view[1]), FadeIn(pair_view[0]), FadeIn(pair_names), run_time=0.8)
        stays = VGroup(ring(R[HAND], GOOD, 0.24), Text("same spot on the box", font_size=22).set_color(GOOD))
        stays[1].next_to(R[HAND], UP, buff=0.45).shift(RIGHT * 0.9)
        self.until("A hand stays")
        self.play(ShowCreation(stays[0]), FadeIn(stays[1]), run_time=0.6)
        short = Text("shorter arm", font_size=22).set_color(ROBOT).next_to(R[3], UP, buff=0.5)
        self.until("even though")
        self.play(FadeIn(short, shift=DOWN * 0.1), Indicate(arm_mob, color=ROBOT, scale_factor=1.02), run_time=max(self.left() - 0.2, 0.6))

        ## OmniRetarget, from 2025, builds on this idea for a humanoid interacting with
        ## objects and terrain. It's the second baseline here.
        self.play(*[FadeOut(m) for m in self.mobjects], run_time=0.5)
        G = -2.6
        omni_bot = Figure("robot", BASE, 2.4, 1)
        steps = VGroup(*[Rectangle(width=1.0, height=0.3 * (k + 1)).set_stroke(GREY_B, 2).set_fill(GREY_E, 1) for k in range(3)]).arrange(RIGHT, buff=0, aligned_edge=DOWN)
        steps.move_to([1.6, G, 0], aligned_edge=DL)
        crate = box_side(1.1, 0.75).move_to([0.25, G + 1.15, 0])
        lm_o = omni_bot.pose_at(-0.75, G, hands=(crate.get_left() + RIGHT * 0.02, crate.get_left() + UP * 0.1), lean=0.1)
        o_pts = [lm_o[k] for k in ("hand_n", "elbow_n", "shoulder", "pelvis", "knee_n", "ankle_n", "toe_n")] + [crate.get_corner(UL), crate.get_corner(DL), crate.get_corner(UR), steps[0].get_corner(UL), steps[0].get_corner(UR), np.array([-1.6, G, 0]), np.array([0.6, G, 0])]
        o_edges = mesh_edges(o_pts, 1.8)
        o_mesh = VGroup(*[Line(o_pts[i], o_pts[j]).set_stroke(WHITE, 1.5, opacity=0.6) for i, j in o_edges])
        o_floor = Line([-3.2, G, 0], [5.0, G, 0]).set_stroke(GREY_C, 2)
        omni_scene = VGroup(o_floor, steps, crate, omni_bot.draw(lm_o), o_mesh)
        omni_scene.scale(1.45, about_point=np.array([0.9, G, 0])).shift(DOWN * 0.45)
        omni_name = VGroup(Text("OmniRetarget", font_size=40).set_color(OMNI_C), Text("Yang et al., 2025", font_size=18).set_color(GREY_B)).arrange(DOWN, buff=0.1)
        omni_name.to_edge(UP, buff=0.55)
        scope = Text("interaction meshes with objects and terrain", font_size=22).set_color(GREY_A).next_to(omni_name, DOWN, buff=0.25)
        self.play(FadeIn(omni_name, shift=DOWN * 0.1), run_time=0.6)
        self.until("builds on")
        self.play(FadeIn(VGroup(o_floor, steps, crate, omni_scene[3])), run_time=0.5)
        self.play(ShowCreation(o_mesh, lag_ratio=0.05), FadeIn(scope), run_time=0.9)
        baselines = VGroup(card("GMR", GMR_C, 26, width=3.2, height=0.7), card("OmniRetarget", OMNI_C, 26, width=3.2, height=0.7)).arrange(RIGHT, buff=0.5)
        base_label = Text("the two baselines", font_size=24).set_color(GREY_A)
        self.until("second baseline")
        self.play(FadeOut(VGroup(omni_scene, scope)), omni_name.animate.scale(0.0001).set_opacity(0), run_time=0.5)
        VGroup(base_label, baselines).arrange(DOWN, buff=0.35).move_to(ORIGIN)
        self.play(FadeIn(baselines[0], shift=UP * 0.1), FadeIn(baselines[1], shift=UP * 0.1), FadeIn(base_label), run_time=max(self.left() - 0.2, 0.6))
        self.wait(0.4)


def palm_under_box(center):
    """Close-up: a robot hand under the box, palm facing down, so the box rests on the back of the hand."""
    c = np.array(center, dtype=float)
    crate = Rectangle(width=2.6, height=0.8).set_fill(OBJ, 0.3).set_stroke(OBJ, 3).move_to(c + UP * 0.55)
    forearm = Polygon(c + np.array([-2.0, -0.32, 0]), c + np.array([-0.55, -0.32, 0]), c + np.array([-0.55, 0.0, 0]), c + np.array([-2.0, 0.0, 0]))
    forearm.set_fill(BASE, 1).set_stroke(BLACK, 1)
    hand = RoundedRectangle(width=1.1, height=0.3, corner_radius=0.12).set_fill(BASE, 1).set_stroke(BLACK, 1).move_to(c + np.array([0.05, -0.0, 0]))
    hand.align_to(crate, DOWN).shift(DOWN * 0.3)
    palm = Line(hand.get_corner(DL) + RIGHT * 0.12, hand.get_corner(DR) + LEFT * 0.12).set_stroke(WHITE, 5)
    normal = Arrow(palm.get_center(), palm.get_center() + DOWN * 0.7, buff=0.02, thickness=2.5).set_color(WHITE)
    words = Text("palm", font_size=18).set_color(WHITE).next_to(normal, RIGHT, buff=0.1)
    return VGroup(crate, forearm, hand, palm, normal, words)


class failures(Narrated, InteractiveScene, Scene2D):
    def construct(self):
        G_top, G = 0.55, -3.3
        h1, h2 = Figure("human", LEAD, 2.0, 1), Figure("human", ASSIST, 2.0, -1)
        BOX = (1.5, 0.62)
        HR = 2.6
        DY = 0.535 * HR
        r1, r2 = Figure("robot", BASE, HR, 1), Figure("robot", BASE, HR, -1)

        def alone(fig, x, walked=0.0, lean=0.12, reach=0.2 * HR, dy=DY, feet=None):
            f = fig.facing
            hand = np.array([x + f * reach, G + dy, 0])
            return fig.pose_at(x, G, hands=(hand, hand + np.array([f * 0.03, 0.09, 0])), walked=walked, lean=lean, feet=feet)

        ## Now take two people carrying a box, and retarget each person on their own. Each
        ## result can look fine alone.
        floor_top = Line([-2.4, G_top, 0], [2.4, G_top, 0]).set_stroke(GREY_C, 2)
        humans = pair_picture(h1, h2, [0, G_top + 1.02, 0], BOX, G_top)
        title = Text("two people, one box", font_size=26).set_color(GREY_A).next_to(humans, UP, buff=0.3)
        floor = Line([-6.8, G, 0], [6.8, G, 0]).set_stroke(GREY_C, 2)
        x1s, x2s = -4.3, 4.3
        solo1, solo2 = r1.draw(alone(r1, x1s)), r2.draw(alone(r2, x2s))
        links = VGroup(
            Arrow([-0.9, G_top - 0.1, 0], [x1s + 0.2, G + 2.4, 0], buff=0.1, path_arc=0.4).set_color(LEAD),
            Arrow([0.9, G_top - 0.1, 0], [x2s - 0.2, G + 2.4, 0], buff=0.1, path_arc=-0.4).set_color(ASSIST),
        )
        link_words = VGroup(Text("retargeted alone", font_size=20).set_color(GREY_A).next_to(links[0], LEFT, buff=0.1).shift(UP * 0.3),
                            Text("retargeted alone", font_size=20).set_color(GREY_A).next_to(links[1], RIGHT, buff=0.1).shift(UP * 0.3))
        oks = VGroup(check_mark().next_to(solo1, RIGHT, buff=0.3).shift(UP * 0.4), check_mark().next_to(solo2, LEFT, buff=0.3).shift(UP * 0.4))
        self.play(ShowCreation(floor_top), FadeIn(humans), FadeIn(title), run_time=0.8)
        self.until("retarget each")
        self.play(ShowCreation(links[0]), FadeIn(link_words[0]), ShowCreation(floor), FadeIn(solo1, shift=DOWN * 0.2), run_time=0.8)
        self.play(ShowCreation(links[1]), FadeIn(link_words[1]), FadeIn(solo2, shift=DOWN * 0.2), run_time=0.8)
        self.until("look fine")
        self.play(FadeIn(oks, scale=0.6, lag_ratio=0.3), run_time=max(self.left() - 0.2, 0.6))

        ## Put them together, and problems appear. One robot's hands sink into the box.
        ## Another's hover beside it, not touching. A palm faces the wrong way, so the box
        ## rests on the back of a hand.
        x1e, x2e = -1.22, 1.82
        u = ValueTracker(0.0)
        live = always_redraw(lambda: VGroup(
            r1.draw(alone(r1, interpolate(x1s, x1e, u.get_value()), walked=(x1e - x1s) * u.get_value())),
            r2.draw(alone(r2, interpolate(x2s, x2e, u.get_value()), walked=(x2e - x2s) * u.get_value())),
        ))
        shared = box_side(1.9, 0.75).move_to([0, G + DY, 0])
        self.play(FadeOut(VGroup(humans, title, floor_top, links, link_words, oks)), run_time=0.5)
        self.remove(solo1, solo2)
        self.add(live)
        self.play(u.animate.set_value(1.0), run_time=1.4)
        freeze(live)
        self.play(FadeIn(shared), run_time=0.4)
        self.add(live)
        legend = legend_markers().to_edge(UP, buff=0.35)
        lm1, lm2 = alone(r1, x1e), alone(r2, x2e)
        sink = VGroup(ring((lm1["hand_n"] + lm1["hand_f"]) / 2, PEN, 0.3), Text("hands inside the box", font_size=22).set_color(PEN))
        sink[1].next_to(sink[0], UP, buff=0.75).shift(LEFT * 1.4)
        hover = VGroup(ring((lm2["hand_n"] + lm2["hand_f"]) / 2, MISS, 0.3), Text("not touching", font_size=22).set_color(MISS))
        hover[1].next_to(hover[0], UP, buff=0.75).shift(RIGHT * 1.2)
        self.until("sink into")
        self.play(FadeIn(legend), ShowCreation(sink[0]), FadeIn(sink[1]), run_time=0.6)
        self.until("Another's hover")
        self.play(ShowCreation(hover[0]), FadeIn(hover[1]), run_time=0.6)
        inset_frame = RoundedRectangle(width=4.6, height=2.7, corner_radius=0.15).set_stroke(GREY_B, 1.5).set_fill(BLACK, 1).move_to([4.3, 1.45, 0])
        closeup = palm_under_box(inset_frame.get_center() + UP * 0.15).scale(0.85)
        wrong = ring(closeup[2].get_center(), MISOR, 0.55)
        wrong_words = Text("the box on the back of the hand", font_size=20).set_color(MISOR).next_to(inset_frame, DOWN, buff=0.15)
        self.until("A palm")
        self.play(FadeIn(inset_frame), FadeIn(closeup[:4]), run_time=0.6)
        self.play(GrowArrow(closeup[4]), FadeIn(closeup[5]), run_time=0.5)
        self.until("rests on")
        self.play(ShowCreation(wrong), FadeIn(wrong_words), run_time=max(self.left() - 0.2, 0.6))

        ## Bodies get distorted to reach. The distance between the two carriers changes.
        ## And a foot that should stay planted slides across the floor.
        self.play(FadeOut(VGroup(sink, hover, inset_frame, closeup, wrong, wrong_words)), run_time=0.5)
        bend = ValueTracker(0.0)
        sway = ValueTracker(0.0)
        slip = ValueTracker(0.0)
        foot0 = alone(r2, x2e)["ankle_n"]

        def strained():
            b = bend.get_value()
            reach_pt = np.array([shared.get_left()[0], G + DY - 0.1 * b, 0])
            lm_a = r1.pose_at(x1e - 0.25 * b, G, hands=(reach_pt, reach_pt + np.array([0.03, 0.09, 0])), lean=0.12 + 0.75 * b, crouch=0.08 * b)
            x2 = x2e + sway.get_value()
            planted = alone(r2, x2)
            feet = (foot0 + RIGHT * slip.get_value(), planted["ankle_f"])
            return VGroup(r1.draw(lm_a), r2.draw(alone(r2, x2, feet=feet))), lm_a, alone(r2, x2, feet=feet)

        bodies = always_redraw(lambda: strained()[0])

        def spacing():
            _, a, b = strained()
            y = G + 2.95
            p, q = np.array([a["pelvis"][0], y, 0]), np.array([b["pelvis"][0], y, 0])
            return VGroup(Line(p, q), Line(p + UP * 0.15, p + DOWN * 0.15), Line(q + UP * 0.15, q + DOWN * 0.15)).set_stroke(WHITE, 3)

        def trail():
            s = slip.get_value()
            start = np.array([foot0[0], G - 0.12, 0])
            return Arrow(start, start + RIGHT * max(s, 1e-3), buff=0, thickness=3).set_color(WHITE).set_opacity(0.9 if s > 0.05 else 0)

        bracket, skid = always_redraw(spacing), always_redraw(trail)
        self.remove(live)
        self.add(bodies)
        distort_words = Text("distorted to reach", font_size=24).set_color(GREY_A).move_to([-3.9, 0.2, 0])
        self.play(bend.animate.set_value(1.0), FadeIn(distort_words), run_time=max(self.time_to("The distance") - 0.1, 1.0))
        distance_words = Text("their distance changes", font_size=24).set_color(GREY_A).move_to([0.3, G + 3.4, 0])
        self.add(bracket)
        self.play(FadeIn(distance_words), run_time=0.3)
        self.play(sway.animate.set_value(0.6), run_time=0.7)
        self.play(sway.animate.set_value(-0.15), run_time=max(self.time_to("And a foot") - 0.1, 0.6))
        slide_words = Text("a planted foot slides", font_size=24).set_color(GREY_A).move_to([4.2, G + 0.45, 0])
        self.add(skid)
        self.play(slip.animate.set_value(0.75), FadeIn(slide_words), run_time=max(self.left() - 0.2, 1.0))

        ## The paper's figure collects failures like these from both baselines: penetration,
        ## missing contact, body distortion, and carrying on the backs of the hands. Each
        ## robot is roughly right alone, but the pair is wrong.
        freeze(bodies, bracket, skid)
        self.play(FadeOut(VGroup(bodies, bracket, skid, shared, floor, distort_words, distance_words, slide_words)), run_time=0.5)
        heading = Text("failures from both baselines, redrawn from the paper's Figure 5", font_size=24).to_edge(UP, buff=0.35)
        self.play(legend.animate.next_to(heading, DOWN, buff=0.2), FadeIn(heading), run_time=0.5)
        frames = VGroup(*[RoundedRectangle(width=5.9, height=2.55, corner_radius=0.12).set_stroke(GREY_C, 1.5) for _ in range(4)])
        frames.arrange_in_grid(2, 2, h_buff=0.4, v_buff=0.3).move_to(DOWN * 0.75)
        panels = VGroup()
        small1, small2 = Figure("robot", BASE, 1.85, 1), Figure("robot", BASE, 1.85, -1)
        cases = ("penetration", "missing contact", "body distortion", "back-hand carrying")
        for k, (frame, words) in enumerate(zip(frames, cases)):
            c = frame.get_center()
            g0 = c[1] - 1.05
            bw, bh = 1.45, 0.55
            bc = np.array([c[0] + 0.55, g0 + 0.99, 0])
            crate = box_side(bw, bh).move_to(bc)
            left_pt, right_pt = bc + LEFT * bw / 2, bc + RIGHT * bw / 2
            marks = VGroup()
            kw1, kw2 = {}, {}
            if k == 0:
                left_pt, right_pt = left_pt + RIGHT * 0.3, right_pt + LEFT * 0.3
                marks.add(ring(left_pt, PEN, 0.22), ring(right_pt, PEN, 0.22))
            elif k == 1:
                right_pt = right_pt + RIGHT * 0.3
                kw2 = dict(gap=0.09 * 1.85)
                marks.add(ring(right_pt + UP * 0.03, MISS, 0.24))
            elif k == 2:
                kw1 = dict(lean=0.9, crouch=0.1, gap=0.3)
            else:
                left_pt, right_pt = left_pt + np.array([0.18, -bh / 2 - 0.06, 0]), right_pt + np.array([-0.18, -bh / 2 - 0.06, 0])
                marks.add(ring(left_pt, MISOR, 0.22), ring(right_pt, MISOR, 0.22))
            a = small1.holding(left_pt, g0, **kw1)
            b = small2.holding(right_pt, g0, **kw2)
            scene_k = VGroup(Line([c[0] - 1.4, g0, 0], [c[0] + 2.6, g0, 0]).set_stroke(GREY_C, 1.5), crate, small1.draw(a), small2.draw(b), marks)
            if k == 2:
                scene_k.add(DashedVMobject(Ellipse(width=0.75, height=0.95).rotate(-0.6).move_to((a["pelvis"] + a["neck"]) / 2), num_dashes=16).set_stroke(WHITE, 2))
            label = Text(words, font_size=22).move_to(frame.get_corner(UL) + np.array([1.35, -0.35, 0]))
            panels.add(VGroup(frame, scene_k, label))
        cues = ("penetration", "missing contact", "body distortion", "backs of the hands")
        for k, cue in enumerate(cues):
            self.until(cue)
            self.play(FadeIn(panels[k], shift=UP * 0.1), run_time=0.5)
        verdict = Text("each robot roughly right alone · the pair wrong", font_size=26).to_edge(DOWN, buff=0.3)
        self.until("Each robot")
        self.play(frames.animate.shift(UP * 0.0), FadeIn(verdict, shift=UP * 0.1), run_time=max(self.left() - 0.2, 0.6))

        ## Fixing this needs data that keeps the two people and the box together, on one
        ## clock. That's the dataset.
        self.play(FadeOut(VGroup(panels, verdict, heading, legend)), run_time=0.5)
        width = 8.6
        tracks = VGroup(stream(width, LEAD, 1), stream(width, ASSIST, 2), stream(width, OBJ, 3, amp=0.12))
        for k, t in enumerate(tracks):
            t.move_to([0.9, 1.3 - 1.05 * k, 0])
        names = VGroup(Text("person 1", font_size=22).set_color(LEAD), Text("person 2", font_size=22).set_color(ASSIST), Text("the box", font_size=22).set_color(OBJ))
        for nm, t in zip(names, tracks):
            nm.next_to(t, LEFT, buff=0.4)
        axis = Arrow([0.9 - width / 2, -1.75, 0], [0.9 + width / 2 + 0.3, -1.75, 0], buff=0).set_color(GREY_C)
        clock_words = Text("one clock", font_size=22).set_color(GREY_A).next_to(axis, DOWN, buff=0.15)
        head = ValueTracker(0.0)
        playhead = always_redraw(lambda: Line([0.9 - width / 2 + width * head.get_value(), 1.85, 0], [0.9 - width / 2 + width * head.get_value(), -1.75, 0]).set_stroke(WHITE, 2))
        self.play(LaggedStart(*[AnimationGroup(ShowCreation(t), FadeIn(nm)) for t, nm in zip(tracks, names)], lag_ratio=0.25), run_time=0.9)
        self.until("on one")
        self.play(GrowArrow(axis), FadeIn(clock_words), FadeIn(playhead), run_time=0.4)
        dataset_name = Text("the CoCarry dataset", font_size=40).to_edge(UP, buff=0.5)
        self.play(head.animate.set_value(0.55), rate_func=linear, run_time=max(self.time_to("the dataset") - 0.1, 0.5))
        self.play(FadeIn(dataset_name, shift=DOWN * 0.15), head.animate.set_value(1.0), rate_func=linear, run_time=max(self.left() - 0.2, 0.5))


def family_cards():
    names = (("Pickup /", "Placement"), ("Route /", "Orientation"), ("Terrain",), ("Interaction", "transition"), ("Height", "transition"))
    cards = VGroup()
    for lines in names:
        frame = RoundedRectangle(width=2.45, height=0.85, corner_radius=0.12).set_stroke(GREY_B, 1.5).set_fill(GREY_E, 0.5)
        words = VGroup(*[Text(l, font_size=20) for l in lines]).arrange(DOWN, buff=0.06).move_to(frame)
        cards.add(VGroup(frame, words))
    return cards.arrange(RIGHT, buff=0.17)


def panel_frames(n=4, width=3.05, height=4.7, y=-0.75):
    frames = VGroup(*[RoundedRectangle(width=width, height=height, corner_radius=0.12).set_stroke(GREY_D, 1.5) for _ in range(n)])
    return frames.arrange(RIGHT, buff=0.18).move_to([0, y, 0])


class dataset(Narrated, InteractiveScene, Scene2D):
    def construct(self):
        ## CoCarry has two hundred and twenty sequences of two people carrying one box,
        ## about sixty-one minutes in all. Motion capture recorded them at a hundred and
        ## twenty frames a second, four hundred and forty thousand frames in total.
        title = Text("the CoCarry dataset", font_size=40).to_edge(UP, buff=0.5)
        i1, i2 = Figure("human", LEAD, 1.7, 1), Figure("human", ASSIST, 1.7, -1)
        stroll = ValueTracker(0.0)
        icon = always_redraw(lambda: pair_picture(i1, i2, [-2.0 + stroll.get_value(), 0.6 + 0.88, 0], (1.2, 0.5), 0.6, walked=stroll.get_value()))
        icon_floor = Line([-4.0, 0.6, 0], [4.0, 0.6, 0]).set_stroke(GREY_C, 2)
        stats = VGroup()
        specs = ((220, 0, "", "sequences"), (61.1, 1, " min", "of motion"), (120, 0, "", "frames a second"), (440, 0, "K", "frames in total"))
        for value, places, suffix, words in specs:
            number = DecimalNumber(0, num_decimal_places=places, font_size=60, group_with_commas=False)
            tail = Text(suffix, font_size=36) if suffix else VGroup()
            caption = Text(words, font_size=22).set_color(GREY_A)
            stats.add(VGroup(number, tail, caption))
        xs = (-4.9, -1.65, 1.65, 4.9)
        for (number, tail, caption), x, (value, *_ ) in zip(stats, xs, specs):
            number.move_to([x, -1.2, 0])
            caption.move_to([x, -2.1, 0])
        def place_tail(group):
            number, tail, _ = group
            if len(tail):
                tail.next_to(number, RIGHT, buff=0.08, aligned_edge=DOWN)
        for s in stats:
            s[1].add_updater((lambda grp: (lambda m: place_tail(grp)))(s))
        source = note("raw motion capture; resampled later for the robots").next_to(stats[2][2], DOWN, buff=0.15)
        self.play(FadeIn(title, shift=DOWN * 0.15), FadeIn(icon), FadeIn(icon_floor), run_time=0.8)
        cues = ("two hundred and twenty", "sixty-one", "a hundred and twenty frames", "four hundred and forty")
        pace = 4.0 / max(self.left(), 4.0)
        for k, cue in enumerate(cues):
            gap = self.time_to(cue)
            if gap > 0.05:
                self.play(stroll.animate.increment_value(pace * gap), rate_func=linear, run_time=gap)
            value = specs[k][0]
            self.add(stats[k])
            self.play(ChangeDecimalToValue(stats[k][0], value), FadeIn(stats[k][2], shift=UP * 0.1), stroll.animate.increment_value(pace * 0.9), rate_func=linear, run_time=0.9)
        self.play(stroll.animate.increment_value(pace * max(self.left() - 0.2, 0.3)), rate_func=linear, run_time=max(self.left() - 0.2, 0.3))

        ## The sequences cover twenty-one carrying schemes, in five families.
        for s in stats:
            s[1].clear_updaters()
        freeze(icon)
        self.play(FadeOut(VGroup(stats, icon, icon_floor)), run_time=0.5)
        big = VGroup(Text("21", font_size=80), Text("carrying schemes", font_size=30).set_color(GREY_A)).arrange(RIGHT, buff=0.3, aligned_edge=DOWN).move_to(UP * 1.2)
        five = Text("in 5 families", font_size=30).set_color(GREY_A).next_to(big, DOWN, buff=0.3)
        cards = family_cards().move_to(DOWN * 1.2)
        self.play(FadeIn(big, shift=UP * 0.15), run_time=0.6)
        self.until("five families")
        self.play(FadeIn(five), LaggedStart(*[FadeIn(c, shift=UP * 0.15) for c in cards], lag_ratio=0.12), run_time=max(self.left() - 0.2, 0.9))

        def focus(k):
            return [c.animate.set_opacity(1.0 if i == k else 0.35) for i, c in enumerate(cards)] + [cards[k][0].animate.set_stroke(OBJ, 2.5)]

        ## Pickup and placement: lifting and carrying at different heights, the paper shows
        ## zero, forty-five and eighty centimetres, and setting the box down on a surface.
        self.play(FadeOut(VGroup(big, five, title)), cards.animate.to_edge(UP, buff=0.3), run_time=0.6)
        self.play(*focus(0), run_time=0.3)
        frames = panel_frames()
        M = 1.42  # screen units per metre, in these panels
        H = 1.75 * M
        hgt = ValueTracker(0.0)
        panels = []
        for k, (frame, (h_m, words)) in enumerate(zip(frames, ((0.0, "low · 0 m"), (0.45, "mid · 0.45 m"), (0.80, "high · 0.80 m"), (0.60, "placement · 0.60 m")))):
            c = frame.get_center()
            g0 = frame.get_bottom()[1] + 0.55
            f1, f2 = Figure("human", LEAD, H, 1), Figure("human", ASSIST, H, -1)
            label = Text(words, font_size=20).set_color(GREY_A).next_to(frame.get_bottom(), UP, buff=0.12)
            floor_k = Line([c[0] - 1.4, g0, 0], [c[0] + 1.4, g0, 0]).set_stroke(GREY_C, 2)
            stand = VGroup()
            if h_m > 0 and k < 3:
                stand = Rectangle(width=0.7, height=h_m * M).set_stroke(GREY_B, 1.5).set_fill(GREY_E, 1).move_to([c[0], g0 + h_m * M / 2, 0])
            if k == 3:
                top = Rectangle(width=1.1, height=0.07).set_fill(GREY_B, 1).set_stroke(width=0).move_to([c[0], g0 + h_m * M - 0.035, 0])
                legs = VGroup(*[Line([c[0] + s * 0.45, g0, 0], [c[0] + s * 0.38, g0 + h_m * M - 0.07, 0]).set_stroke(GREY_B, 3) for s in (-1, 1)])
                stand = VGroup(top, legs)
            bw, bh = 0.9, 0.42

            def draw_panel(c=c, g0=g0, h_m=h_m, k=k, f1=f1, f2=f2):
                lift = hgt.get_value()
                if k < 3:
                    y = g0 + h_m * M + bh / 2 + 0.25 * lift
                else:
                    y = g0 + interpolate(0.95, h_m, lift) * M + bh / 2
                low = max(0.0, (0.55 * H - (y - g0)) / H)  # how far below a comfortable carry the box is
                kw = dict(crouch=min(0.55 * low, 0.2), lean=0.1 + 1.6 * low)
                return pair_picture(f1, f2, [c[0], y, 0], (bw, bh), g0, kw1=kw, kw2=kw)

            panels.append(dict(frame=frame, still=VGroup(floor_k, stand, label), draw=draw_panel))
        lives = []
        cues = ("zero", "forty-five", "eighty", "setting the box")
        for k, cue in enumerate(cues):
            self.until(cue)
            pic = always_redraw(panels[k]["draw"])
            lives.append(pic)
            self.play(FadeIn(panels[k]["frame"]), FadeIn(panels[k]["still"]), FadeIn(pic), run_time=0.5)
        self.play(hgt.animate.set_value(1.0), run_time=max(self.left() - 0.2, 0.8))

        ## Route and orientation: straight lines, S-shaped paths, and turns of ninety and a
        ## hundred and eighty degrees, which the two carriers have to coordinate.
        freeze(*lives)
        self.play(FadeOut(VGroup(*lives, *[p["still"] for p in panels])), *focus(1), run_time=0.5)

        def route(k):
            if k == 0:
                return [np.array([0, -1.05 + 2.1 * t, 0]) for t in np.linspace(0, 1, 60)]
            if k == 1:
                return [np.array([0.55 * np.sin(TAU * t), -1.05 + 2.1 * t, 0]) for t in np.linspace(0, 1, 80)]
            if k == 2:
                pts = [np.array([-0.55, y, 0]) for y in np.linspace(-1.2, 0.05, 25)]
                pts += [np.array([0.05 - 0.6 * np.cos(a), 0.05 + 0.6 * np.sin(a), 0]) for a in np.linspace(0, PI / 2, 25)[1:]]
                pts += [np.array([x, 0.65, 0]) for x in np.linspace(0.05, 0.85, 20)[1:]]
                return pts
            pts = [np.array([-0.55, y, 0]) for y in np.linspace(-1.1, 0.25, 25)]
            pts += [np.array([-0.55 * np.cos(a), 0.25 + 0.55 * np.sin(a), 0]) for a in np.linspace(0, PI, 40)[1:]]
            pts += [np.array([0.55, y, 0]) for y in np.linspace(0.25, -1.1, 25)[1:]]
            return pts

        travel = [ValueTracker(0.0) for _ in range(4)]
        route_mobs, movers = [], []
        names = ("straight", "S-shaped", "90° turn", "180° turn")
        for k, frame in enumerate(frames):
            c = frame.get_center() + UP * 0.25
            path = VMobject().set_points_as_corners([c + p for p in route(k)])
            dashed = DashedVMobject(path.copy(), num_dashes=30).set_stroke(GREY_B, 2)
            label = Text(names[k], font_size=20).set_color(GREY_A).next_to(frame.get_bottom(), UP, buff=0.12)

            def top_view(path=path, tr=travel[k]):
                t = np.clip(tr.get_value(), 0, 1)
                p = path.point_from_proportion(t)
                q = path.point_from_proportion(min(t + 0.01, 1)) - path.point_from_proportion(max(t - 0.01, 0))
                d = unit(q)
                angle = np.arctan2(d[1], d[0])
                crate = Rectangle(width=0.7, height=0.34).set_fill(OBJ, 0.5).set_stroke(OBJ, 2.5).rotate(angle).move_to(p)
                return VGroup(crate, Dot(p - d * 0.52, radius=0.13).set_fill(LEAD, 1), Dot(p + d * 0.52, radius=0.13).set_fill(ASSIST, 1))

            route_mobs.append(VGroup(dashed, label))
            movers.append(always_redraw(top_view))
        view_note = note("seen from above: the box, and one dot per person").next_to(frames, DOWN, buff=0.12)
        cues = ("straight lines", "S-shaped", "turns of ninety", "a hundred and eighty")
        for k, cue in enumerate(cues):
            self.until(cue)
            self.play(FadeIn(route_mobs[k]), FadeIn(movers[k]), *([FadeIn(view_note)] if k == 0 else []), run_time=0.4)
            self.play(travel[k].animate.set_value(1.0), run_time=max(min(self.time_to(cues[k + 1]) if k < 3 else 1.6, 1.8), 0.9))
        self.until("coordinate")
        for tr in travel:
            tr.set_value(0.0)
        self.play(*[tr.animate.set_value(1.0) for tr in travel], run_time=max(self.left() - 0.2, 1.2))

        ## Terrain: up and down ramps, and stairs, climbed head-on or sideways.
        freeze(*movers)
        self.play(FadeOut(VGroup(*movers, *route_mobs, view_note)), *focus(2), run_time=0.5)
        Hs = 1.6
        terrain_walk = ValueTracker(0.0)
        terrain = []
        for k, frame in enumerate(frames):
            c = frame.get_center()
            base = frame.get_bottom()[1] + 1.0
            left, right = c[0] - 1.45, c[0] + 1.45
            if k == 0:
                g = lambda x, c=c, base=base: base + 0.32 * (x - (c[0] - 1.45))
            elif k == 1:
                g = lambda x, c=c, base=base: base + 0.32 * ((c[0] + 1.45) - x)
            elif k == 2:
                g = lambda x, c=c, base=base: base + 0.17 * np.clip(np.floor((x - (c[0] - 1.1)) / 0.36) + 1, 0, 7)
            else:
                g = None
            words = ("uphill ramp", "downhill ramp", "stairs, head-on", "stairs, sideways")[k]
            label = Text(words, font_size=20).set_color(GREY_A).next_to(frame.get_bottom(), UP, buff=0.12)
            if g is not None:
                xs = np.linspace(left, right, 200)
                surface = VMobject().set_points_as_corners([[x, g(x), 0] for x in xs]).set_stroke(GREY_B, 2.5)
                fill = Polygon(*[[x, g(x), 0] for x in xs], [right, base - 0.45, 0], [left, base - 0.45, 0]).set_stroke(width=0).set_fill(GREY_E, 1)
                f1, f2 = Figure("human", LEAD, Hs, 1), Figure("human", ASSIST, Hs, -1)

                def draw_slope(g=g, c=c, f1=f1, f2=f2, k=k):
                    s = terrain_walk.get_value()
                    bx = c[0] - 0.75 + 1.1 * s
                    tilt = np.arctan2(g(bx + 0.4) - g(bx - 0.4), 0.8) * (0.8 if k == 2 else 1.0)
                    y = (g(bx - 0.55) + g(bx + 0.55)) / 2 + 0.52 * Hs
                    return pair_picture(f1, f2, [bx, y, 0], (0.75, 0.32), g, tilt=tilt, walked=1.1 * s)

                terrain.append((VGroup(fill, surface, label), always_redraw(draw_slope)))
            else:
                # Seen from the front of the staircase: both carriers on the same step, moving up together
                treads = VGroup(*[Rectangle(width=2.6, height=0.26).set_fill(interpolate_color(GREY_E, GREY_D, j / 5), 1).set_stroke(GREY_B, 1.5) for j in range(5)])
                treads.arrange(UP, buff=0).move_to([c[0], base + 0.25, 0])
                f1, f2 = Figure("human", LEAD, Hs * 0.85, 1), Figure("human", ASSIST, Hs * 0.85, -1)

                def draw_front(c=c, base=base, f1=f1, f2=f2, treads=treads):
                    s = terrain_walk.get_value()
                    level = base - 0.38 + 0.26 * smooth(np.clip(s * 1.5, 0, 1)) + 0.26 * smooth(np.clip(s * 1.5 - 0.5, 0, 1))
                    return pair_picture(f1, f2, [c[0], level + 0.5 * f1.H, 0], (0.6, 0.28), level)

                arrow_up = Arrow([c[0] + 1.25, base - 0.2, 0], [c[0] + 1.25, base + 0.6, 0], buff=0).set_color(GREY_B)
                terrain.append((VGroup(treads, arrow_up, label, note("from the front", 14).next_to(treads, UP, buff=0.1)), always_redraw(draw_front)))
        cues = ("up and down", "down ramps", "stairs", "sideways")
        for k, cue in enumerate(cues):
            self.until(cue)
            self.play(FadeIn(terrain[k][0]), FadeIn(terrain[k][1]), run_time=0.4)
        self.play(terrain_walk.animate.set_value(1.0), run_time=max(self.left() - 0.2, 0.8))

        ## Interaction transitions, where who's carrying changes. A second person joins, one
        ## leaves, the box is handed over, or it's set down and lifted again.
        freeze(*[t[1] for t in terrain])
        self.play(FadeOut(VGroup(*[VGroup(*t) for t in terrain])), *focus(3), run_time=0.5)
        Hi = 2.3
        change = [ValueTracker(0.0) for _ in range(4)]
        acts = []
        for k, frame in enumerate(frames):
            c = frame.get_center()
            g0 = frame.get_bottom()[1] + 0.75
            f1, f2 = Figure("human", LEAD, Hi, 1), Figure("human", ASSIST, Hi, -1)
            bw, bh = 0.7, 0.36
            y0 = g0 + 0.52 * Hi

            def draw_act(c=c, g0=g0, f1=f1, f2=f2, k=k, tr=change[k]):
                u = tr.get_value()
                bc = np.array([c[0] - 0.35, y0, 0])
                left_pt = bc + LEFT * bw / 2
                hold1 = f1.holding(left_pt, g0)
                x2_hold = bc[0] + bw / 2 + 0.2 * Hi
                if k in (0, 1):
                    v = u if k == 0 else 1 - u
                    walk = smooth(np.clip(v * 1.6, 0, 1))
                    grip = smooth(np.clip(v * 2.5 - 1.5, 0, 1))
                    x2 = interpolate(c[0] + 1.2, x2_hold, walk)
                    lm2 = f2.pose_at(x2, g0, hands=(bc + RIGHT * bw / 2, bc + RIGHT * bw / 2 + UP * 0.08), grip=grip, walked=-(x2 - (c[0] + 1.2)))
                    return VGroup(box_side(bw, bh).move_to(bc), f1.draw(hold1), f2.draw(lm2))
                if k == 2:
                    shift = 0.7 * smooth(np.clip(u * 1.5 - 0.25, 0, 1))
                    bc2 = bc + RIGHT * shift
                    g1 = 1 - smooth(np.clip(u * 2 - 0.9, 0, 1))
                    g2 = smooth(np.clip(u * 2.5 - 0.2, 0, 1))
                    lm1 = f1.pose_at(left_pt[0] - 0.2 * Hi, g0, hands=(bc2 + LEFT * bw / 2, bc2 + LEFT * bw / 2 + UP * 0.08), grip=g1)
                    lm2 = f2.pose_at(x2_hold + 0.7 * 0.99, g0, hands=(bc2 + RIGHT * bw / 2, bc2 + RIGHT * bw / 2 + UP * 0.08), grip=g2)
                    return VGroup(box_side(bw, bh).move_to(bc2), f1.draw(lm1), f2.draw(lm2))
                down = smooth(np.clip(u * 3.0, 0, 1)) - smooth(np.clip(u * 3.0 - 2.0, 0, 1))
                letgo = smooth(np.clip(u * 6 - 2.0, 0, 1)) - smooth(np.clip(u * 6 - 3.2, 0, 1))
                y = interpolate(y0, g0 + bh / 2, down)
                bc3 = np.array([bc[0], y, 0])
                low = max(0.0, (0.52 * Hi - (y - g0)) / Hi)
                kw = dict(crouch=min(0.6 * low, 0.2), lean=0.1 + 1.6 * low, grip=1 - letgo)
                b, l1, l2 = carried(f1, f2, bc3, (bw, bh), g0, kw1=kw, kw2=kw)
                return VGroup(b, f1.draw(l1), f2.draw(l2))

            words = ("join", "leave", "handover", "re-lift")[k]
            label = Text(words, font_size=20).set_color(GREY_A).next_to(frame.get_bottom(), UP, buff=0.12)
            floor_k = Line([c[0] - 1.4, g0, 0], [c[0] + 1.4, g0, 0]).set_stroke(GREY_C, 2)
            acts.append((VGroup(floor_k, label), always_redraw(draw_act)))
        cues = ("A second person", "one leaves", "handed over", "set down")
        for k, cue in enumerate(cues):
            self.until(cue)
            self.play(FadeIn(acts[k][0]), FadeIn(acts[k][1]), run_time=0.3)
            self.play(change[k].animate.set_value(1.0), run_time=max(min(self.time_to(cues[k + 1]) - 0.35 if k < 3 else self.left() - 0.2, 2.2), 0.9))

        ## And height transitions: raising the box from low to high while carrying, or
        ## lowering it.
        freeze(*[a[1] for a in acts])
        self.play(FadeOut(VGroup(*[VGroup(*a) for a in acts], frames)), *focus(4), run_time=0.5)
        wide = panel_frames(2, width=6.2, height=4.7)
        raise_t = ValueTracker(0.0)
        hts = []
        for k, frame in enumerate(wide):
            c = frame.get_center()
            g0 = frame.get_bottom()[1] + 0.6
            f1, f2 = Figure("human", LEAD, 2.2, 1), Figure("human", ASSIST, 2.2, -1)

            def draw_height(c=c, g0=g0, f1=f1, f2=f2, k=k):
                u = raise_t.get_value()
                v = u if k == 0 else 1 - u
                y = g0 + interpolate(0.3, 0.68, smooth(v)) * 2.2
                low = max(0.0, (0.5 * 2.2 - (y - g0)) / 2.2)
                kw = dict(crouch=min(0.5 * low, 0.15), lean=0.1 + 1.2 * low)
                return pair_picture(f1, f2, [c[0] - 1.0 + 1.6 * u, y, 0], (1.05, 0.42), g0, walked=1.6 * u, kw1=kw, kw2=kw)

            arrow = Arrow(UP * (-0.6 if k == 0 else 0.6), UP * (0.6 if k == 0 else -0.6), buff=0).set_color(OBJ).move_to([c[0] + 2.55, c[1] + 0.4, 0])
            label = Text(("low → high", "high → low")[k], font_size=22).set_color(GREY_A).next_to(frame.get_bottom(), UP, buff=0.12)
            floor_k = Line([c[0] - 2.9, g0, 0], [c[0] + 2.9, g0, 0]).set_stroke(GREY_C, 2)
            hts.append((VGroup(frame, floor_k, arrow, label), always_redraw(draw_height)))
        self.play(FadeIn(hts[0][0]), FadeIn(hts[0][1]), run_time=0.4)
        self.until("or")
        self.play(FadeIn(hts[1][0]), FadeIn(hts[1][1]), run_time=0.4)
        self.play(raise_t.animate.set_value(1.0), run_time=max(self.left() - 0.1, 0.9))

        ## The five families have six, five, four, four and two schemes, with sixty, sixty,
        ## forty, forty and twenty sequences.
        freeze(*[h[1] for h in hts])
        self.play(FadeOut(VGroup(*[VGroup(*h) for h in hts])), *[c.animate.set_opacity(1.0) for c in cards], *[c[0].animate.set_stroke(GREY_B, 1.5) for c in cards], run_time=0.5)
        self.play(cards.animate.move_to([0, -2.95, 0]), run_time=0.6)
        schemes = (6, 5, 4, 4, 2)
        seqs = (60, 60, 40, 40, 20)
        scale = 3.5 / 60
        scheme_tags = VGroup(*[Text(f"{s} schemes", font_size=20).set_color(GREY_A).next_to(c, UP, buff=0.15) for s, c in zip(schemes, cards)])
        bars = VGroup()
        numbers = VGroup()
        for v, tag_k in zip(seqs, scheme_tags):
            bar = Rectangle(width=1.5, height=v * scale).set_stroke(width=0).set_fill(LEAD, 0.85)
            bar.next_to(tag_k, UP, buff=0.12)
            bars.add(bar)
            numbers.add(Text(str(v), font_size=28).set_color(LEAD).next_to(bar, UP, buff=0.1))
        chart_title = Text("sequences per family", font_size=26).to_edge(UP, buff=0.35)
        totals = Text("21 schemes · 220 sequences", font_size=22).set_color(GREY_A).next_to(chart_title, DOWN, buff=0.12)
        self.play(FadeIn(chart_title), run_time=0.4)
        self.until("six")
        self.play(LaggedStart(*[FadeIn(t, shift=UP * 0.1) for t in scheme_tags], lag_ratio=0.3), run_time=max(self.time_to("with sixty") - 0.1, 1.0))
        self.play(LaggedStart(*[AnimationGroup(GrowFromEdge(b, DOWN), FadeIn(nm, shift=UP * 0.1)) for b, nm in zip(bars, numbers)], lag_ratio=0.3), run_time=max(self.left() - 0.8, 1.2))
        self.play(FadeIn(totals), run_time=0.4)

        ## Five box shapes, of different sizes and proportions, change how far apart the
        ## carriers stand, how far their arms reach, and how four hands can share the box.
        self.play(FadeOut(VGroup(bars, numbers, scheme_tags, cards, chart_title, totals)), run_time=0.5)
        shapes = (("small", (0.75, 0.55, 0.6)), ("medium", (1.05, 0.7, 0.8)), ("large", (1.45, 0.95, 1.0)), ("long", (2.2, 0.5, 0.6)), ("flat", (1.5, 0.22, 1.0)))
        crates = VGroup()
        for name, size in shapes:
            cr = Crate(ORIGIN, size).mob()
            crates.add(VGroup(cr, Text(name, font_size=20).set_color(GREY_A)))
        for cr in crates:
            cr[1].next_to(cr[0], DOWN, buff=0.18)
        crates.arrange(RIGHT, buff=0.55, aligned_edge=DOWN).move_to(UP * 2.1)
        shape_note = note("drawn schematically; the paper gives the shapes, not their sizes").next_to(crates, DOWN, buff=0.15)
        self.play(LaggedStart(*[FadeIn(c, shift=UP * 0.15) for c in crates], lag_ratio=0.15), FadeIn(shape_note), run_time=1.2)
        G = -3.2
        p1, p2 = Figure("human", LEAD, 2.3, 1), Figure("human", ASSIST, 2.3, -1)
        morph = ValueTracker(0.0)
        sizes = [(1.25, 0.84), (2.65, 0.6), (1.75, 1.15)]

        def current_size():
            u = morph.get_value()
            k = int(min(np.floor(u), len(sizes) - 2))
            a = smooth(np.clip(u - k, 0, 1))
            return tuple(interpolate(np.array(sizes[k]), np.array(sizes[k + 1]), a))

        def draw_shape():
            w, h = current_size()
            return pair_picture(p1, p2, [0, G + 1.2, 0], (w, h), G)

        def separation():
            w, h = current_size()
            _, a, b = carried(p1, p2, [0, G + 1.2, 0], (w, h), G)
            y = G - 0.3
            p, q = np.array([a["pelvis"][0], y, 0]), np.array([b["pelvis"][0], y, 0])
            return VGroup(Line(p, q), Line(p + UP * 0.12, p + DOWN * 0.12), Line(q + UP * 0.12, q + DOWN * 0.12)).set_stroke(WHITE, 3)

        shape_pair = always_redraw(draw_shape)
        floor = Line([-6.6, G, 0], [6.6, G, 0]).set_stroke(GREY_C, 2)
        self.play(ShowCreation(floor), FadeIn(shape_pair), run_time=0.5)
        apart = always_redraw(separation)
        apart_words = Text("how far apart they stand", font_size=20).set_color(GREY_A).move_to([4.6, G + 2.6, 0])
        self.until("how far apart")
        self.play(FadeIn(apart), FadeIn(apart_words), Indicate(crates[3], color=OBJ), run_time=0.4)
        self.play(morph.animate.set_value(1.0), run_time=max(self.time_to("how far their arms") - 0.1, 0.8))
        reach_words = Text("how far their arms reach", font_size=20).set_color(GREY_A).next_to(apart_words, DOWN, buff=0.2)
        self.play(morph.animate.set_value(2.0), FadeIn(reach_words), Indicate(crates[2], color=OBJ), run_time=max(self.time_to("how four hands") - 0.1, 0.8))
        _, a, b = carried(p1, p2, [0, G + 1.2, 0], sizes[2], G)
        hands4 = VGroup(*[ring(lm["hand_" + t], WHITE, 0.16, 3) for lm in (a, b) for t in "nf"])
        share_words = Text("how four hands share it", font_size=20).set_color(GREY_A).next_to(reach_words, DOWN, buff=0.2)
        self.play(FadeIn(hands4, lag_ratio=0.2), FadeIn(share_words), run_time=max(self.left() - 0.2, 0.6))

        ## Each sequence is stored as one synchronized interaction: two people, with their
        ## identities kept, and one box trajectory, on a shared timeline, resampled to fifty
        ## frames a second for the robots.
        freeze(shape_pair, apart)
        self.play(FadeOut(VGroup(crates, shape_note, shape_pair, apart, apart_words, reach_words, share_words, hands4, floor)), run_time=0.5)
        width = 9.0
        x0 = -3.6
        cx = x0 + width / 2
        tracks = VGroup(stream(width, LEAD, 11), stream(width, ASSIST, 12), stream(width, OBJ, 13, amp=0.12))
        for k, t in enumerate(tracks):
            t.move_to([cx, 2.0 - 0.95 * k, 0])
        names = VGroup(Text("carrier 1", font_size=22).set_color(LEAD), Text("carrier 2", font_size=22).set_color(ASSIST), Text("box trajectory", font_size=22).set_color(OBJ))
        for nm, t in zip(names, tracks):
            nm.next_to(t, LEFT, buff=0.35)
        heading = Text("one synchronized interaction", font_size=30).to_edge(UP, buff=0.35)
        self.play(FadeIn(heading, shift=DOWN * 0.1), run_time=0.5)
        self.until("two people")
        self.play(ShowCreation(tracks[0]), ShowCreation(tracks[1]), FadeIn(names[:2]), run_time=0.7)
        self.until("one box")
        self.play(ShowCreation(tracks[2]), FadeIn(names[2]), run_time=0.6)
        axis = Line([x0, -0.9, 0], [x0 + width, -0.9, 0]).set_stroke(GREY_C, 2)
        dense = VGroup(*[Line([x, -0.9, 0], [x, -0.72, 0]) for x in np.linspace(x0, x0 + width, 121)]).set_stroke(GREY_A, 1.2)
        sparse = VGroup(*[Line([x, -0.9, 0], [x, -0.66, 0]) for x in np.linspace(x0, x0 + width, 51)]).set_stroke(ROBOT, 2)
        span = Text("one second", font_size=18).set_color(GREY_B).next_to(axis, DOWN, buff=0.15)
        rate1 = Text("captured at 120 frames a second", font_size=22).set_color(GREY_A).move_to([cx, -1.95, 0])
        rate2 = Text("resampled to 50 frames a second, for the robots", font_size=22).set_color(ROBOT).move_to(rate1)
        sync = VGroup(*[Line([x, 2.4, 0], [x, -0.9, 0]).set_stroke(WHITE, 1, opacity=0.35) for x in np.linspace(x0, x0 + width, 6)])
        self.until("shared timeline")
        self.play(ShowCreation(axis), FadeIn(span), ShowCreation(sync, lag_ratio=0.1), run_time=0.6)
        self.play(ShowCreation(dense, lag_ratio=0.5), FadeIn(rate1), run_time=0.8)
        self.until("resampled")
        self.play(ReplacementTransform(dense, sparse), ReplacementTransform(rate1, rate2), run_time=max(self.left() - 0.2, 0.9))
        self.wait(0.3)


class priors(Narrated, InteractiveScene, Scene2D):
    def construct(self):
        crate = Crate([0.3, -0.2, 0], (4.4, 1.6, 2.2))
        box_mob = crate.mob()
        spots = [(-1, 0.1, -0.55), (-1, 0.1, 0.55), (1, 0.1, -0.55), (1, 0.1, 0.55)]
        colors = (LEAD, LEAD, ASSIST, ASSIST)
        points = [crate.at(*s) for s in spots]
        outward = (LEFT, LEFT, RIGHT, RIGHT)

        ## On top of the motion, CoCarry provides hints about contact, called interaction
        ## priors. There are four of them, one for each hand.
        title = Text("interaction priors", font_size=44).to_edge(UP, buff=0.5)
        sub = Text("hints about contact, one for each hand", font_size=24).set_color(GREY_A).next_to(title, DOWN, buff=0.2)
        hands = VGroup(*[RoundedRectangle(width=0.22, height=0.42, corner_radius=0.1).set_fill(c, 0.9).set_stroke(BLACK, 1.5).move_to(p + o * 0.16)
                         for p, c, o in zip(points, colors, outward)])
        whose = VGroup(
            VGroup(Dot(radius=0.09).set_fill(LEAD, 1), Text("carrier 1's hands", font_size=20).set_color(LEAD)).arrange(RIGHT, buff=0.12),
            VGroup(Dot(radius=0.09).set_fill(ASSIST, 1), Text("carrier 2's hands", font_size=20).set_color(ASSIST)).arrange(RIGHT, buff=0.12),
        ).arrange(RIGHT, buff=0.8).to_edge(DOWN, buff=0.6)
        self.play(FadeIn(box_mob), FadeIn(title, shift=DOWN * 0.15), run_time=0.7)
        self.until("hints about contact")
        self.play(FadeIn(sub), Indicate(box_mob, color=OBJ, scale_factor=1.03), run_time=0.8)
        self.until("four of them")
        self.play(LaggedStart(*[FadeIn(h, scale=0.6) for h in hands], lag_ratio=0.2), FadeIn(whose), run_time=max(self.left() - 0.2, 0.9))

        ## Each is an anchor: a point on the box's surface where that hand grips, together
        ## with the surface's outward direction, its normal.
        anchors = VGroup(*[anchor_dot(p, c, 0.1) for p, c in zip(points, colors)])
        normals = VGroup(*[normal_arrow(p, o, c, 0.9) for p, c, o in zip(points, colors, outward)])
        a_label = Tex(r"a_h", font_size=36).set_color(LEAD).next_to(points[0], DR, buff=0.08)
        nu_label = Tex(r"\nu_h", font_size=36).set_color(LEAD).next_to(normals[0].get_end(), DOWN, buff=0.12)
        a_words = VGroup(Tex(r"a_h", font_size=30), Text("anchor: where the hand grips", font_size=20)).arrange(RIGHT, buff=0.2)
        nu_words = VGroup(Tex(r"\nu_h", font_size=30), Text("normal: the face's outward direction", font_size=20)).arrange(RIGHT, buff=0.2)
        defs = VGroup(a_words, nu_words).arrange(DOWN, buff=0.2, aligned_edge=LEFT).next_to(box_mob, DOWN, buff=0.45)
        self.play(FadeOut(whose), run_time=0.3)
        self.until("a point")
        self.play(*[ReplacementTransform(h, a) for h, a in zip(hands, anchors)], FadeIn(a_label), FadeIn(a_words), run_time=0.8)
        self.until("outward direction")
        self.play(LaggedStart(*[GrowArrow(n) for n in normals], lag_ratio=0.15), FadeIn(nu_label), FadeIn(nu_words), run_time=max(self.left() - 0.2, 0.9))

        ## And each anchor has an activation that changes over time, between zero and one:
        ## whether that hand is gripping right now.
        group = VGroup(box_mob, anchors, normals, a_label, nu_label)
        self.play(FadeOut(VGroup(defs, sub)), title.animate.scale(0.7).to_corner(UL, buff=0.45), group.animate.scale(0.55).move_to([-4.3, 0.9, 0]), run_time=0.8)

        def ramp(t, a, b):
            return smooth(np.clip((t - a) / (b - a), 0, 1))

        alphas = [
            lambda t: ramp(t, 0.6, 1.2) - ramp(t, 8.8, 9.4),
            lambda t: ramp(t, 0.7, 1.3) - ramp(t, 8.9, 9.5),
            lambda t: ramp(t, 0.9, 1.5) - ramp(t, 3.6, 4.2) + ramp(t, 5.6, 6.2) - ramp(t, 9.0, 9.6),
            lambda t: ramp(t, 1.0, 1.6) - ramp(t, 3.7, 4.3) + ramp(t, 5.7, 6.3) - ramp(t, 9.1, 9.7),
        ]
        X0, X1 = -1.2, 6.2
        to_x = lambda t: X0 + (X1 - X0) * t / 10
        rows_y = (2.15, 1.2, 0.25, -0.7)
        rows = VGroup()
        curves = VGroup()
        for k, (fn, c, y) in enumerate(zip(alphas, colors, rows_y)):
            base = Line([X0, y, 0], [X1, y, 0]).set_stroke(GREY_D, 1.5)
            top = DashedLine([X0, y + 0.6, 0], [X1, y + 0.6, 0], dash_length=0.06).set_stroke(GREY_D, 1)
            ticks01 = VGroup(Text("0", font_size=14).set_color(GREY_C).next_to([X0, y, 0], LEFT, buff=0.08), Text("1", font_size=14).set_color(GREY_C).next_to([X0, y + 0.6, 0], LEFT, buff=0.08))
            name = Text(f"hand {k + 1}", font_size=18).set_color(c).next_to([X0, y + 0.3, 0], LEFT, buff=0.35)
            curve = VMobject().set_points_as_corners([[to_x(t), y + 0.6 * fn(t), 0] for t in np.linspace(0, 10, 200)]).set_stroke(c, 3)
            rows.add(VGroup(base, top, ticks01, name))
            curves.add(curve)
        time_axis = Arrow([X0, -1.15, 0], [X1 + 0.2, -1.15, 0], buff=0).set_color(GREY_C)
        time_word = Text("time", font_size=18).set_color(GREY_C).next_to(time_axis, DOWN, buff=0.08).align_to(time_axis, RIGHT)
        alpha_tex = Tex(r"\alpha_h(t) \in [0, 1]", font_size=40).move_to([2.5, 3.3, 0])
        self.until("an activation")
        self.play(FadeIn(rows, lag_ratio=0.1), GrowArrow(time_axis), FadeIn(time_word), run_time=0.7)
        self.until("between zero and one")
        self.play(ShowCreation(curves, lag_ratio=0.15), FadeIn(alpha_tex), run_time=max(self.time_to("whether") - 0.1, 0.9))
        meaning = VGroup(Text("1: gripping", font_size=20), Text("0: not", font_size=20)).set_color(GREY_A).arrange(RIGHT, buff=0.5).next_to(alpha_tex, DOWN, buff=0.12)
        self.play(FadeIn(meaning), run_time=max(self.left() - 0.2, 0.5))

        ## Activations let one description cover a whole sequence: hands taking hold,
        ## carrying, a person joining or leaving, a handover, setting the box down, and
        ## letting go. There's no assumption that all four hands grip all the time.
        clock_t = ValueTracker(0.0)
        playhead = always_redraw(lambda: Line([to_x(clock_t.get_value()), 2.9, 0], [to_x(clock_t.get_value()), -1.15, 0]).set_stroke(WHITE, 2))
        for dot, fn in zip(anchors, alphas):
            dot.add_updater((lambda g: (lambda m: m.set_opacity(0.15 + 0.85 * g(clock_t.get_value()))))(fn))
        for arrow, fn in zip(normals, alphas):
            arrow.add_updater((lambda g: (lambda m: m.set_opacity(0.1 + 0.9 * g(clock_t.get_value()))))(fn))
        chips = VGroup(*[card(w, GREY_B, 18, height=0.46) for w in ("take hold", "carry", "join or leave", "handover", "set down", "let go")]).arrange(RIGHT, buff=0.15)
        chips.move_to([0.0, -2.2, 0])
        self.add(playhead)
        self.play(FadeOut(meaning), FadeIn(chips), run_time=0.4)
        cues = ("taking hold", "carrying", "joining", "a handover", "setting the box", "letting go")
        stops = (1.4, 3.4, 6.4, 7.4, 8.6, 10.0)
        for k, (cue, stop) in enumerate(zip(cues, stops)):
            self.until(cue)
            self.play(chips[k][0].animate.set_stroke(WHITE, 2.5).set_fill(GREY_B, 0.35), clock_t.animate.set_value(stop), rate_func=linear,
                      run_time=max(min(self.time_to(cues[k + 1]) if k < 5 else 0.8, 2.0), 0.4))
        no_need = Text("no assumption that all four hands grip all the time", font_size=24).to_edge(DOWN, buff=0.45)
        self.until("no assumption")
        gaps = VGroup(*[SurroundingRectangle(VGroup(curves[k]), buff=0.0).set_opacity(0) for k in (2,)])
        leave_box = Rectangle(width=to_x(6.0) - to_x(3.8), height=1.6).set_stroke(WHITE, 2).move_to([(to_x(3.8) + to_x(6.0)) / 2, (rows_y[2] + rows_y[3]) / 2 + 0.3, 0])
        self.play(FadeIn(no_need, shift=UP * 0.1), ShowCreation(leave_box), run_time=max(self.left() - 0.2, 0.7))

        ## These are kinematic hints, worked out from where the hands and the box were.
        ## Nobody measured forces.
        for m in (*anchors, *normals):
            m.clear_updaters()
        playhead.clear_updaters()
        self.play(FadeOut(VGroup(rows, curves, time_axis, time_word, alpha_tex, playhead, chips, no_need, leave_box)), anchors.animate.set_opacity(1), normals.animate.set_opacity(1), run_time=0.5)
        self.play(group.animate.scale(1 / 0.55).move_to([0.3, 0.1, 0]), run_time=0.7)
        traces = VGroup()
        rng = np.random.default_rng(3)
        for p, c, o in zip([a.get_center() for a in anchors], colors, outward):
            pts = [p + o * 0.25 + np.array([rng.normal(0, 0.06), rng.normal(0, 0.06), 0]) - np.array([0.25 * j, 0.04 * j, 0]) for j in range(6)]
            traces.add(VGroup(*[Dot(q, radius=0.04).set_fill(c, 0.7) for q in pts]))
        box_trace = DashedLine(LEFT * 6.4 + DOWN * 2.6, RIGHT * 6.4 + DOWN * 2.6, dash_length=0.12).set_stroke(OBJ, 2)
        kin = VGroup(Text("kinematic hints", font_size=34), Text("from where the hands and the box were", font_size=22).set_color(GREY_A)).arrange(DOWN, buff=0.15).to_edge(UP, buff=0.35)
        self.until("kinematic")
        self.play(FadeIn(kin, shift=DOWN * 0.1), FadeIn(traces, lag_ratio=0.1), run_time=0.9)
        force = VGroup(Arrow(DOWN * 0.9, UP * 0.2, buff=0, thickness=5).set_color(WHITE), Tex("F", font_size=40))
        force[1].next_to(force[0], LEFT, buff=0.12)
        force.next_to(box_mob, DOWN, buff=0.1).shift(RIGHT * 0.4)
        nope = cross_mark(PEN, 0.8, 9).move_to(force[0])
        nobody = Text("no forces measured", font_size=24).set_color(PEN).next_to(force, RIGHT, buff=0.5)
        self.until("Nobody")
        self.play(GrowArrow(force[0]), FadeIn(force[1]), run_time=0.4)
        self.play(ShowCreation(nope), FadeIn(nobody), run_time=max(self.left() - 0.2, 0.5))

        ## Anchors are stored in the box's own frame of reference. To bring a point from the
        ## world into the box's frame, subtract the box's position, then undo its rotation.
        self.play(FadeOut(VGroup(group, traces, kin, force, nope, nobody, title)), run_time=0.5)
        origin = np.array([-6.0, -3.1, 0])
        world_axes = VGroup(Arrow(origin, origin + RIGHT * 1.3, buff=0, thickness=2.5), Arrow(origin, origin + UP * 1.3, buff=0, thickness=2.5)).set_color(GREY_A)
        world_name = Text("world", font_size=20).set_color(GREY_A).next_to(world_axes, RIGHT, buff=0.15).shift(DOWN * 0.35)
        theta = 0.45
        o = np.array([-1.7, 0.35, 0])
        slab = box_side(3.0, 1.2).rotate(theta).move_to(o)
        box_axes = VGroup(Arrow(o, o + turn(RIGHT, theta) * 1.0, buff=0, thickness=2.5), Arrow(o, o + turn(UP, theta) * 1.0, buff=0, thickness=2.5)).set_color(OBJ)
        o_dot = Dot(o, radius=0.08).set_fill(OBJ, 1)
        local = np.array([-1.5, 0.15, 0])
        xw = o + turn(local, theta)
        x_dot = anchor_dot(xw, LEAD, 0.11)
        frame_name = Text("the box's frame", font_size=20).set_color(OBJ).next_to(o + turn(UP, theta) * 1.0, UP, buff=0.1)
        to_o = Arrow(origin, o, buff=0.05, thickness=2.5).set_color(GREY_B)
        to_x = Arrow(origin, xw, buff=0.05, thickness=2.5).set_color(WHITE)
        o_label = Tex("o", font_size=36).set_color(GREY_B).next_to(to_o.get_center(), RIGHT, buff=0.12)
        xw_label = Tex("x^{W}", font_size=36).next_to(to_x.get_center(), LEFT, buff=0.15)
        self.play(FadeIn(world_axes), FadeIn(world_name), FadeIn(slab), run_time=0.6)
        self.until("box's own frame")
        self.play(GrowArrow(box_axes[0]), GrowArrow(box_axes[1]), FadeIn(o_dot), FadeIn(frame_name), run_time=0.7)
        formula = Tex(r"x^{O} = R^{\top} ( x^{W} - o )", isolate=[r"x^{O} =", r"R^{\top}", "(", r"x^{W}", "- o", ")"], font_size=54).move_to([3.9, 1.6, 0])
        self.until("bring a point")
        self.play(FadeIn(x_dot, scale=0.5), GrowArrow(to_x), FadeIn(xw_label), FadeIn(formula[r"x^{W}"]), run_time=0.8)
        rel = Arrow(o, xw, buff=0.05, thickness=3).set_color(LEAD)
        step1 = Text("subtract the box's position", font_size=22).set_color(GREY_A).next_to(formula, DOWN, buff=0.5)
        self.until("subtract")
        self.play(GrowArrow(to_o), FadeIn(o_label), run_time=0.5)
        self.play(GrowArrow(rel), FadeOut(to_x), FadeOut(xw_label), FadeIn(formula["("]), FadeIn(formula["- o"]), FadeIn(formula[")"]), FadeIn(step1), run_time=0.7)
        step2 = Text("then undo its rotation", font_size=22).set_color(GREY_A).next_to(step1, DOWN, buff=0.2)
        turning = VGroup(slab, box_axes, rel, x_dot)
        self.until("undo its rotation")
        self.play(FadeOut(frame_name), run_time=0.2)
        self.play(Rotate(turning, -theta, about_point=o), FadeIn(formula[r"R^{\top}"]), FadeIn(step2), run_time=1.0)
        self.play(FadeIn(formula[r"x^{O} ="]), Indicate(formula, color=LEAD, scale_factor=1.04), run_time=max(self.left() - 0.2, 0.6))

        ## In the box's frame, an anchor stays put as the box moves, turns or tilts. A hand
        ## on one end is always at the same box coordinates, wherever the box goes.
        self.play(FadeOut(VGroup(world_axes, world_name, turning, o_dot, to_o, o_label, step1, step2)), formula.animate.scale(0.7).to_corner(UR, buff=0.4), run_time=0.6)
        world_frame = RoundedRectangle(width=7.4, height=5.6, corner_radius=0.15).set_stroke(GREY_D, 1.5).move_to([-2.9, -0.55, 0])
        inset = RoundedRectangle(width=4.6, height=3.6, corner_radius=0.15).set_stroke(OBJ, 1.5).move_to([4.3, -1.0, 0])
        world_tag = Text("in the world", font_size=22).set_color(GREY_A).next_to(world_frame, UP, buff=0.12).align_to(world_frame, LEFT)
        inset_tag = Text("in the box's frame", font_size=22).set_color(OBJ).next_to(inset, UP, buff=0.12).align_to(inset, LEFT)
        ends = [np.array([-1.5, 0.1, 0]), np.array([1.5, 0.1, 0])]
        trip = ValueTracker(0.0)

        def box_in_world():
            u = trip.get_value()
            o_t = np.array([-5.0 + 4.2 * u, -1.6 + 1.3 * np.sin(PI * u) + 0.4 * u, 0])
            th = 0.55 * np.sin(TAU * u) + 0.25 * u
            b = box_side(3.0, 1.2).scale(0.75).rotate(th).move_to(o_t)
            dots = VGroup(*[anchor_dot(o_t + turn(e * 0.75, th), c, 0.1) for e, c in zip(ends, (LEAD, ASSIST))])
            return VGroup(b, dots)

        moving = always_redraw(box_in_world)
        ic = inset.get_center() + DOWN * 0.1
        fixed_box = box_side(3.0, 1.2).scale(0.75).move_to(ic)
        fixed_axes = VGroup(Arrow(ic, ic + RIGHT * 1.6, buff=0, thickness=2), Arrow(ic, ic + UP * 1.2, buff=0, thickness=2)).set_color(OBJ)
        fixed_dots = VGroup(*[anchor_dot(ic + e * 0.75, c, 0.1) for e, c in zip(ends, (LEAD, ASSIST))])
        guides = VGroup(DashedLine(ic + ends[0] * 0.75, ic + np.array([ends[0][0] * 0.75, 0, 0]), dash_length=0.05), DashedLine(ic + ends[0] * 0.75, ic + np.array([0, ends[0][1] * 0.75, 0]), dash_length=0.05)).set_stroke(LEAD, 1.5)
        self.play(FadeIn(world_frame), FadeIn(world_tag), FadeIn(moving), FadeIn(inset), FadeIn(inset_tag), FadeIn(fixed_box), FadeIn(fixed_axes), FadeIn(fixed_dots), run_time=0.7)
        self.play(trip.animate.set_value(0.55), run_time=max(self.time_to("A hand") - 0.1, 1.2))
        same = Text("same box coordinates", font_size=22).set_color(LEAD).next_to(inset, DOWN, buff=0.2)
        self.play(ShowCreation(guides), FadeIn(same), Indicate(fixed_dots[0], color=LEAD, scale_factor=1.4), trip.animate.set_value(1.0), run_time=max(self.left() - 0.2, 1.2))

        ## Synchronized motion, five box shapes, varied tasks and terrain, and contact
        ## anchors that switch on and off. That's the input. The next video shows how the
        ## method turns it into motion for two robots, and how well that works.
        freeze(moving)
        self.play(FadeOut(VGroup(world_frame, world_tag, moving, inset, inset_tag, fixed_box, fixed_axes, fixed_dots, guides, same, formula)), run_time=0.5)
        icons = VGroup()
        sync_icon = VGroup(*[stream(1.9, c, 20 + k, amp=0.1) for k, c in enumerate((LEAD, ASSIST, OBJ))]).arrange(DOWN, buff=0.22)
        shapes_icon = VGroup(*[Crate(ORIGIN, s).mob() for s in ((0.35, 0.3, 0.3), (0.5, 0.36, 0.4), (0.7, 0.45, 0.5), (1.0, 0.25, 0.3), (0.7, 0.12, 0.5))]).arrange(RIGHT, buff=0.12, aligned_edge=DOWN)
        stairs = VGroup(*[Rectangle(width=0.4, height=0.2 * (k + 1)).set_fill(GREY_E, 1).set_stroke(GREY_B, 1.5) for k in range(4)]).arrange(RIGHT, buff=0, aligned_edge=DOWN)
        ramp_icon = Polygon(ORIGIN, RIGHT * 1.2, RIGHT * 1.2 + UP * 0.55).set_fill(GREY_E, 1).set_stroke(GREY_B, 1.5)
        terrain_icon = VGroup(ramp_icon, stairs).arrange(RIGHT, buff=0.25, aligned_edge=DOWN)
        small_crate = Crate(ORIGIN, (1.2, 0.5, 0.6))
        anchor_icon = VGroup(small_crate.mob(), anchor_dot(small_crate.at(-1, 0.1, -0.4), LEAD, 0.08),
                             VMobject().set_points_as_corners([[0.9, -0.1, 0], [1.2, -0.1, 0], [1.3, 0.3, 0], [1.7, 0.3, 0], [1.8, -0.1, 0], [2.1, -0.1, 0]]).set_stroke(LEAD, 3))
        labels = ("synchronized motion", "five box shapes", "varied tasks and terrain", "contact anchors, on and off")
        for ic_, words in zip((sync_icon, shapes_icon, terrain_icon, anchor_icon), labels):
            ic_.set_height(min(ic_.get_height(), 1.2)).set_width(min(ic_.get_width(), 2.6))
            icons.add(VGroup(ic_, Text(words, font_size=20).set_color(GREY_A)).arrange(DOWN, buff=0.3))
        icons.arrange(RIGHT, buff=0.6).scale(1.15).move_to(UP * 2.3)
        brace = Brace(icons, DOWN, buff=0.25).set_color(GREY_A)
        the_input = Text("the input", font_size=30).next_to(brace, DOWN, buff=0.15)
        nxt = card("next video: the method, and how well it works", ROBOT, 24, height=0.7).move_to(DOWN * 0.75)
        arrow = Arrow(the_input.get_bottom(), nxt.get_top(), buff=0.12).set_color(GREY_B)
        q1, q2 = Figure("robot", ROBOT, 2.2, 1), Figure("robot", ROBOT, 2.2, -1)
        trek = ValueTracker(0.0)
        duo = always_redraw(lambda: pair_picture(q1, q2, [-4.2 + trek.get_value(), -3.4 + 1.15, 0], (1.7, 0.7), -3.4, walked=trek.get_value()))
        duo_floor = Line([-6.4, -3.4, 0], [0.4, -3.4, 0]).set_stroke(GREY_C, 2)
        mini = VGroup(*[Rectangle(width=0.5, height=h).set_stroke(width=0).set_fill(c, 0.9) for h, c in ((0.8, GMR_C), (1.25, OMNI_C), (1.7, ROBOT))]).arrange(RIGHT, buff=0.18, aligned_edge=DOWN)
        mini.add(Line(mini.get_corner(DL) + LEFT * 0.15, mini.get_corner(DR) + RIGHT * 0.15).set_stroke(GREY_C, 2))
        mini.move_to([3.8, -2.5, 0])
        cues = ("Synchronized", "five box shapes", "varied tasks", "contact")
        for k, cue in enumerate(cues):
            self.until(cue)
            self.play(FadeIn(icons[k], shift=UP * 0.15), run_time=0.5)
        self.until("That's the input")
        self.play(GrowFromCenter(brace), FadeIn(the_input), run_time=0.6)
        self.until("The next video")
        self.play(GrowArrow(arrow), FadeIn(nxt, shift=UP * 0.1), run_time=0.7)
        self.until("motion for two robots")
        self.play(FadeIn(duo), FadeIn(duo_floor), trek.animate.set_value(0.6), rate_func=linear, run_time=0.8)
        self.play(trek.animate.set_value(0.6 + 0.9 * max(self.time_to("how well") - 0.1, 0.4)), rate_func=linear, run_time=max(self.time_to("how well") - 0.1, 0.4))
        self.play(LaggedStart(*[GrowFromEdge(b, DOWN) for b in mini[:3]], lag_ratio=0.25), FadeIn(mini[3]), trek.animate.increment_value(0.9 * 1.0), rate_func=linear, run_time=1.0)
        self.play(trek.animate.increment_value(0.9 * max(self.left() - 0.2, 0.3)), rate_func=linear, run_time=max(self.left() - 0.2, 0.3))
        freeze(duo)
        self.wait(0.6)
