"""Study series, video 3 of 6: CoCarry, part 2 (the method and the results).
Lin, Du, Wang, Liu, Zhang, Yu, Zhang, Knoll & Chen, "CoCarry: Contact-Support-Structured
Retargeting for Dual-Humanoid Cooperative Carrying", arXiv 2610.32460 (23 Oct 2026).

Paper text: /private/tmp/claude-501/-Users-heejay-Desktop-rollout/58fe4b2b-b78a-471d-934f-1c0bc02250e5/scratchpad/papers/chi2610/plain.txt
(layout version with tables: .../chi2610/paper.txt; PDF: .../chi2610/paper.pdf)

Table I (CoCarry -> two AgiBot A3, all 220 sequences):
  method              contact  pen.dur  pen.depth(m)  slide.dur  max toe slide(m/s)  success%
  GMR                 0.7633   0.5840   0.1055        0.1458     0.2978              100.00
  OmniRetarget        0.9910   0.6640   0.0505        0.2047     0.1504               97.73
  Ours w/o anchors    0.9994   0.6638   0.0501        0.2242     0.0603              100.00
  Ours w/o decomp.    0.9993   0.2026   0.0453        0.3600     0.0632               99.55
  Ours                0.9995   0.1925   0.0451        0.1913     0.0827              100.00
Table II (CORE4D -> two Unitree G1, 200 shared-success sequences):
  method        contact  pen.dur  pen.depth(m)  slide.dur  max toe speed(m/s)
  GMR           0.6908   0.8386   0.0802        0.1519     0.0115
  OmniRetarget  0.7337   0.0008   0.0004        0.0242     0.0019
  Ours          0.9906   0.0167   0.0039        0.0000     0.0000

Each class is one clip. Each `##` line is the narration for the beat below it. The voice
sets the timing: a beat lasts at least as long as its line, and self.until("words") cues
an animation to the moment those words are spoken. `# VISUAL:` comments are the plan for
the beat; replace the `self.wait(0.1)` placeholders with the animation.

Render order: setup, anchors, meshes, optimize, metrics, results, ablations, transfer, physical, outro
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


UPPER_C = "#F2D58A"  # the upper object-interaction mesh, which lives in the box's frame
LOWER_C = "#C9CED6"  # the lower support mesh, which lives in the world frame
METHODS = (("GMR", GMR_C), ("OmniRetarget", OMNI_C), ("this method", ROBOT))


def lock_icon(color=GREY_A, size=0.4):
    body = RoundedRectangle(width=size, height=size * 0.8, corner_radius=size * 0.12).set_fill(color, 1).set_stroke(width=0)
    shackle = Arc(start_angle=0, angle=PI, radius=size * 0.3).set_stroke(color, size * 12)
    shackle.move_to(body.get_top() + UP * size * 0.15)
    hole = Dot(body.get_center(), radius=size * 0.08).set_fill(BLACK, 1)
    return VGroup(shackle, body, hole)


def vector_cells(n, color, opacity=0.8, side=0.2):
    return VGroup(*[Square(side_length=side) for _ in range(n)]).arrange(DOWN, buff=0.03).set_stroke(color, 1).set_fill(color, opacity)


def hbars(rows, top, width=6.5, height=0.48, buff=0.28, fmt="{:.4f}", unit="", font_size=22):
    """Horizontal bars, one per (name, value, colour), scaled so `top` fills `width`."""
    group = VGroup()
    for k, (name, value, color) in enumerate(rows):
        frame = Rectangle(width=width, height=height).set_stroke(GREY_D, 1).set_fill(GREY_E, 0.3)
        frame.move_to([0, -k * (height + buff), 0], aligned_edge=LEFT)
        bar = Rectangle(width=max(width * value / top, 0.006), height=height).set_stroke(width=0).set_fill(color, 0.9)
        bar.move_to(frame, aligned_edge=LEFT)
        label = Text(name, font_size=font_size).set_color(GREY_A).next_to(frame, LEFT, buff=0.25) if name else VGroup()
        number = Text(fmt.format(value) + unit, font_size=font_size + 2).set_color(color).next_to(bar, RIGHT, buff=0.15)
        row = VGroup(frame, bar, label, number)
        row.frame, row.bar, row.label, row.number = frame, bar, label, number
        group.add(row)
    return group


def method_chart(values, top, title, width=6.5, fmt="{:.4f}", unit="", height=0.48):
    chart = hbars([(name, v, c) for (name, c), v in zip(METHODS, values)], top, width=width, fmt=fmt, unit=unit, height=height)
    heading = Text(title, font_size=26).next_to(chart, UP, buff=0.3).align_to(chart[0].frame, LEFT)
    return VGroup(heading, chart)


def grow_rows(chart, rows=None):
    rows = rows if rows is not None else list(chart)
    return [AnimationGroup(GrowFromEdge(r.bar, LEFT), FadeIn(r.number, shift=RIGHT * 0.1)) for r in rows]


def method_legend(font_size=20):
    return VGroup(*[VGroup(Square(side_length=0.22).set_fill(c, 0.9).set_stroke(width=0), Text(n, font_size=font_size).set_color(GREY_A)).arrange(RIGHT, buff=0.12) for n, c in METHODS]).arrange(RIGHT, buff=0.5)


def spring(a, b, color=WHITE, coils=7, width=0.12):
    a, b = np.array(a, dtype=float), np.array(b, dtype=float)
    d = b - a
    n = np.array([-d[1], d[0], 0.0]) / max(np.linalg.norm(d), 1e-6)
    pts = [a]
    for k in range(1, 2 * coils):
        pts.append(a + d * k / (2 * coils) + n * width * (1 if k % 2 else -1))
    pts.append(b)
    return VMobject().set_points_as_corners(pts).set_stroke(color, 2.5)


def palm(center, angle, color=ROBOT, length=0.55, thick=0.2):
    """A robot palm seen from the side: a block with its palm face marked and its outward normal."""
    c = np.array(center, dtype=float)
    block = Rectangle(width=thick, height=length).set_fill(color, 0.9).set_stroke(BLACK, 1).rotate(angle).move_to(c)
    n = turn(RIGHT, angle)
    face = Line(c + n * thick / 2 + turn(UP, angle) * length / 2, c + n * thick / 2 - turn(UP, angle) * length / 2).set_stroke(WHITE, 4)
    arrow = Arrow(c + n * thick / 2, c + n * (thick / 2 + 0.6), buff=0, thickness=2.5).set_color(WHITE)
    return VGroup(block, face, arrow)


def upper_nodes(lm1, lm2, box):
    pts = dict(
        s1=lm1["shoulder"], e1=lm1["elbow_n"], h1=lm1["hand_n"], s2=lm2["shoulder"], e2=lm2["elbow_n"], h2=lm2["hand_n"],
        tl=box.get_corner(UL), tr=box.get_corner(UR), bl=box.get_corner(DL), br=box.get_corner(DR), tm=box.get_top(), bm=box.get_bottom(),
    )
    edges = [("s1", "e1"), ("e1", "h1"), ("s2", "e2"), ("e2", "h2"), ("h1", "tl"), ("h1", "bl"), ("e1", "bl"), ("s1", "tl"), ("s1", "tm"),
             ("h2", "tr"), ("h2", "br"), ("e2", "br"), ("s2", "tr"), ("s2", "tm"), ("s1", "s2"), ("tl", "tm"), ("tm", "tr"), ("bl", "bm"), ("bm", "br"),
             ("tl", "bl"), ("tr", "br"), ("tm", "bm"), ("tl", "bm"), ("tr", "bm"), ("e1", "tl"), ("e2", "tr")]
    return pts, edges


def lower_nodes(lm1, lm2, ground_fn):
    g = as_fn(ground_fn)
    pts = dict(p1=lm1["pelvis"], kn1=lm1["knee_n"], kf1=lm1["knee_f"], an1=lm1["ankle_n"], af1=lm1["ankle_f"],
               p2=lm2["pelvis"], kn2=lm2["knee_n"], kf2=lm2["knee_f"], an2=lm2["ankle_n"], af2=lm2["ankle_f"])
    for key in ("an1", "af1", "an2", "af2"):
        x = pts[key][0]
        pts["g" + key] = np.array([x, g(x), 0.0])
    mid = (lm1["pelvis"][0] + lm2["pelvis"][0]) / 2
    pts["gm"] = np.array([mid, g(mid), 0.0])
    edges = [("p1", "kn1"), ("p1", "kf1"), ("kn1", "an1"), ("kf1", "af1"), ("p2", "kn2"), ("p2", "kf2"), ("kn2", "an2"), ("kf2", "af2"),
             ("an1", "gan1"), ("af1", "gaf1"), ("an2", "gan2"), ("af2", "gaf2"), ("gaf1", "gan1"), ("gan1", "gm"), ("gm", "gaf2"), ("gaf2", "gan2"),
             ("p1", "p2"), ("kn1", "kf2"), ("p1", "gm"), ("p2", "gm")]
    return pts, edges


def draw_mesh(pts, edges, color, width=2.0, dot=0.06, opacity=1.0):
    lines = VGroup(*[Line(pts[a], pts[b]).set_stroke(color, width, opacity=0.8 * opacity) for a, b in edges])
    dots = VGroup(*[Dot(p, radius=dot).set_fill(color, opacity) for p in pts.values()])
    return VGroup(lines, dots)


def card_focus(cards, k):
    """Light card k and dim the others (k=None: all lit, k=-1: all dimmed)."""
    anims = []
    for i, c in enumerate(cards):
        on = k is None or i == k
        anims += [c[0].animate.set_stroke(opacity=1.0 if on else 0.3).set_fill(opacity=0.14 if on else 0.04), c[1].animate.set_opacity(1.0 if on else 0.35)]
    return anims


def series_cards():
    """The three papers of the study series, as cards: PLAN, MOTION, POLICY."""
    cards = VGroup()
    for name, who, color in (("PLAN", "You et al. (2022)", GREY_A), ("MOTION", "CoCarry (2026)", ROBOT), ("POLICY", "EgoSwarm (2026)", ASSIST)):
        frame = RoundedRectangle(width=3.6, height=3.1, corner_radius=0.18).set_stroke(color, 2).set_fill(color, 0.08)
        title = Text(name, font_size=34).set_color(color).move_to(frame.get_top() + DOWN * 0.45)
        sub = Text(who, font_size=20).set_color(GREY_A).move_to(frame.get_bottom() + UP * 0.35)
        cards.add(VGroup(frame, title, sub))
    cards.arrange(RIGHT, buff=0.8)
    # PLAN: a small task graph
    c = cards[0][0].get_center() + DOWN * 0.1
    nodes = [c + np.array(p) for p in ((-0.9, 0.3, 0), (-0.2, 0.55, 0), (-0.2, -0.05, 0), (0.6, 0.25, 0), (1.1, -0.25, 0))]
    graph = VGroup(*[Arrow(nodes[a], nodes[b], buff=0.14, thickness=2).set_color(GREY_B) for a, b in ((0, 1), (0, 2), (1, 3), (2, 3), (3, 4))],
                   *[Dot(p, radius=0.11).set_fill(GREY_A, 1) for p in nodes])
    cards[0].add(graph)
    # MOTION: two bodies around a box
    c = cards[1][0].get_center()
    duo = pair_picture(Figure("human", LEAD, 1.3, 1), Figure("human", ASSIST, 1.3, -1), [c[0], c[1] - 0.55 + 0.7, 0], (0.8, 0.32), c[1] - 0.55)
    cards[1].add(duo)
    # POLICY: robots exchanging messages
    c = cards[2][0].get_center() + DOWN * 0.05
    bots = [c + np.array(p) for p in ((-0.9, -0.35, 0), (0.0, 0.4, 0), (0.9, -0.3, 0))]
    msgs = VGroup(*[DashedLine(bots[a], bots[b], dash_length=0.08).set_stroke(ASSIST, 2) for a, b in ((0, 1), (1, 2), (0, 2))])
    cards[2].add(msgs, *[VGroup(Circle(radius=0.2).set_fill(BLACK, 1).set_stroke(ASSIST, 3), Dot(radius=0.06).set_fill(ASSIST, 1)).move_to(p) for p in bots])
    return cards


# ------------------------------------------------------------------------ clips


class setup(Narrated, InteractiveScene, Scene2D):
    def construct(self):
        G = -2.9
        HR = 2.6
        DY = 0.535 * HR
        r1, r2 = Figure("robot", BASE, HR, 1), Figure("robot", BASE, HR, -1)

        def alone(fig, x):
            f = fig.facing
            hand = np.array([x + f * 0.2 * HR, G + DY, 0])
            return fig.pose_at(x, G, hands=(hand, hand + np.array([f * 0.03, 0.09, 0])), lean=0.12)

        ## In the last video, we saw why retargeting two carriers separately breaks their
        ## cooperation, and we met the CoCarry dataset. Now for the method,
        ## Contact-Support-Structured Retargeting.
        lm1, lm2 = alone(r1, -2.45), alone(r2, 0.6)
        shared = box_side(1.9, 0.75).move_to([-1.23, G + DY, 0])
        floor = Line([-6.4, G, 0], [2.6, G, 0]).set_stroke(GREY_C, 2)
        bodies = VGroup(r1.draw(lm1), r2.draw(lm2))
        rings = VGroup(ring((lm1["hand_n"] + lm1["hand_f"]) / 2, PEN, 0.3), ring((lm2["hand_n"] + lm2["hand_f"]) / 2, MISS, 0.3))
        recap_tag = Text("retargeted separately", font_size=26).set_color(GREY_A).move_to([-1.23, G + HR + 0.55, 0])
        notes = VGroup(Text("hands inside the box", font_size=20).set_color(PEN), Text("not touching", font_size=20).set_color(MISS))
        notes[0].move_to([-2.9, G - 0.4, 0])
        notes[1].move_to([1.0, G - 0.4, 0])
        tracks = VGroup(*[stream(2.8, c, 30 + k, amp=0.12) for k, c in enumerate((LEAD, ASSIST, OBJ))]).arrange(DOWN, buff=0.3)
        data_icon = VGroup(tracks, Text("the CoCarry dataset", font_size=24), Text("220 synchronized sequences", font_size=18).set_color(GREY_B)).arrange(DOWN, buff=0.25)
        data_icon.move_to([4.6, -0.6, 0])
        self.play(ShowCreation(floor), FadeIn(shared), FadeIn(bodies), FadeIn(recap_tag), run_time=0.8)
        self.until("breaks their")
        self.play(ShowCreation(rings), FadeIn(notes), run_time=0.7)
        self.until("we met")
        self.play(FadeIn(data_icon, shift=LEFT * 0.2), ShowCreation(tracks, lag_ratio=0.2), run_time=0.9)
        title = Text("Contact–Support-Structured Retargeting", font_size=44)
        sub = Text("the method", font_size=26).set_color(GREY_A).next_to(title, UP, buff=0.35)
        self.until("Now for the method")
        self.play(FadeOut(VGroup(floor, shared, bodies, rings, notes, recap_tag, data_icon)), run_time=0.5)
        self.play(FadeIn(sub, shift=DOWN * 0.1), run_time=0.4)
        self.play(Write(title), run_time=max(self.left() - 0.2, 1.0))

        ## Here's the setup. At each moment, there are two human poses, a box of known
        ## shape, and the box's position and rotation. We want the joint angles of both
        ## robots together, stacked into one vector.
        header = Text("the setup, at each moment t", font_size=34).to_edge(UP, buff=0.4)
        self.play(FadeOut(sub), ReplacementTransform(title, header), run_time=0.7)
        rows = VGroup()
        p1, p2 = Figure("human", LEAD, 1.05, 1), Figure("human", ASSIST, 1.05, -1)
        icon1 = p1.draw(p1.pose_at(0, -0.5, hands=(np.array([0.3, 0.05, 0]), np.array([0.25, 0.1, 0]))))
        icon2 = p2.draw(p2.pose_at(0, -0.5, hands=(np.array([-0.3, 0.05, 0]), np.array([-0.25, 0.1, 0]))))
        crate_icon = Crate(ORIGIN, (1.0, 0.45, 0.55)).mob()
        slab = box_side(1.0, 0.42).rotate(0.3)
        frame_axes = VGroup(Arrow(ORIGIN, turn(RIGHT, 0.3) * 0.7, buff=0, thickness=2), Arrow(ORIGIN, turn(UP, 0.3) * 0.55, buff=0, thickness=2)).set_color(WHITE)
        pose_icon = VGroup(slab, frame_axes)
        specs = (
            (icon1, r"H^{1}_t", "person 1's pose", LEAD),
            (icon2, r"H^{2}_t", "person 2's pose", ASSIST),
            (crate_icon, r"B", "the box's mesh: its shape", OBJ),
            (pose_icon, r"T_t = (R_t, o_t)", "the box's rotation and position", OBJ),
        )
        for icon, sym, words, color in specs:
            icon.set_height(min(icon.get_height(), 0.8))
            symbol = Tex(sym, font_size=38).set_color(color)
            text = Text(words, font_size=20).set_color(GREY_A)
            row = VGroup(icon, symbol, text).arrange(RIGHT, buff=0.35)
            rows.add(row)
        rows.arrange(DOWN, buff=0.45, aligned_edge=LEFT).move_to([-3.4, -0.3, 0])
        for row in rows:
            row[1].move_to([-4.6, row.get_y(), 0], aligned_edge=LEFT)
            row[0].move_to([-5.6, row.get_y(), 0])
            row[2].next_to(row[1], RIGHT, buff=0.3)
        inputs = Text("given", font_size=24).set_color(GREY_B).next_to(rows, UP, buff=0.35).align_to(rows, LEFT)
        top_half, bottom_half = vector_cells(8, ROBOT, 0.85), vector_cells(8, ROBOT, 0.4)
        column = VGroup(top_half, bottom_half).arrange(DOWN, buff=0.12).move_to([3.4, -0.7, 0])
        q_tex = Tex(r"q_t = (q^{1}_t,\, q^{2}_t)", font_size=40).set_color(ROBOT).next_to(column, UP, buff=0.3)
        braces = VGroup(Brace(top_half, RIGHT, buff=0.12), Brace(bottom_half, RIGHT, buff=0.12)).set_color(GREY_A)
        brace_words = VGroup(
            VGroup(Tex(r"q^{1}_t", font_size=32), Text("robot 1's joint angles", font_size=18)).arrange(DOWN, buff=0.08, aligned_edge=LEFT),
            VGroup(Tex(r"q^{2}_t", font_size=32), Text("robot 2's joint angles", font_size=18)).arrange(DOWN, buff=0.08, aligned_edge=LEFT),
        )
        for w, b in zip(brace_words, braces):
            w.next_to(b, RIGHT, buff=0.15)
        wanted = Text("wanted", font_size=24).set_color(GREY_B).next_to(q_tex, UP, buff=0.25)
        link = Arrow(rows.get_right() + RIGHT * 0.1, column.get_left() + LEFT * 0.1, buff=0.1).set_color(GREY_B)
        self.play(FadeIn(inputs), run_time=0.4)
        self.until("two human poses")
        self.play(FadeIn(rows[0], shift=RIGHT * 0.1), FadeIn(rows[1], shift=RIGHT * 0.1), run_time=0.7)
        self.until("a box of known")
        self.play(FadeIn(rows[2], shift=RIGHT * 0.1), run_time=0.5)
        self.until("position and rotation")
        self.play(FadeIn(rows[3], shift=RIGHT * 0.1), run_time=0.5)
        self.until("We want")
        self.play(GrowArrow(link), FadeIn(wanted), FadeIn(column, lag_ratio=0.05), run_time=0.9)
        self.until("stacked")
        self.play(FadeIn(q_tex, shift=DOWN * 0.1), GrowFromCenter(braces[0]), GrowFromCenter(braces[1]), FadeIn(brace_words), run_time=max(self.left() - 0.2, 0.8))

        ## The box's path is fixed. It comes from the recording, and both robots are fitted
        ## around it. That's what makes it a shared reference.
        self.play(FadeOut(VGroup(header, rows, inputs, column, q_tex, braces, brace_words, wanted, link)), run_time=0.5)
        G = -3.0
        R1, R2 = Figure("robot", ROBOT, 2.7, 1), Figure("robot", ROBOT, 2.7, -1)
        path_fn = lambda s: np.array([-3.0 + s, G + 1.45 + 0.35 * np.sin(0.6 * s), 0])
        travel = ValueTracker(0.0)
        route = DashedVMobject(VMobject().set_points_smoothly([path_fn(s) for s in np.linspace(0, 6.0, 60)]), num_dashes=50).set_stroke(OBJ, 2.5)
        lock = lock_icon(OBJ, 0.45).next_to(path_fn(6.0), UP, buff=0.35)
        fixed = Text("the recorded box path: fixed", font_size=24).set_color(OBJ).to_edge(UP, buff=0.6)
        lone_box = always_redraw(lambda: box_side(2.3, 0.9).move_to(path_fn(travel.get_value())))
        floor = Line([-6.6, G, 0], [6.6, G, 0]).set_stroke(GREY_C, 2)
        self.play(ShowCreation(floor), ShowCreation(route), FadeIn(lone_box), run_time=0.7)
        self.play(FadeIn(lock, scale=0.7), FadeIn(fixed), travel.animate.set_value(1.0), run_time=0.7)
        robots = always_redraw(lambda: VGroup(*[f.draw(lm) for f, lm in zip((R1, R2), carried(R1, R2, path_fn(travel.get_value()), (2.3, 0.9), G, walked=travel.get_value())[1:])]))
        fitted = Text("both robots fitted around it", font_size=24).set_color(ROBOT).next_to(fixed, DOWN, buff=0.2)
        self.until("both robots")
        self.play(FadeIn(robots), FadeIn(fitted), travel.animate.set_value(1.8), rate_func=linear, run_time=0.9)
        shared_words = Text("a shared reference", font_size=30).next_to(fitted, DOWN, buff=0.3)
        self.until("shared reference")
        self.play(FadeIn(shared_words, shift=UP * 0.1), travel.animate.set_value(3.2), rate_func=linear, run_time=max(self.left() - 0.2, 0.8))

        ## Step zero is to run GMR on each person separately. That gives two nominal robot
        ## motions: a sensible starting point, and a prior to stay close to.
        freeze(lone_box, robots)
        self.play(FadeOut(VGroup(route, lock, fixed, fitted, shared_words, lone_box, robots, floor)), run_time=0.5)
        G = -2.6
        h1, h2 = Figure("human", LEAD, 2.4, 1), Figure("human", ASSIST, 2.4, -1)
        humans = pair_picture(h1, h2, [-4.3, G + 1.25, 0], (1.4, 0.56), G)
        ghost1, ghost2 = Figure("robot", ROBOT, 2.2, 1), Figure("robot", ROBOT, 2.2, -1)
        g1 = ghost1.draw(ghost1.pose_at(0.4, G, hands=(np.array([0.85, G + 1.15, 0]), np.array([0.88, G + 1.24, 0])), lean=0.12), opacity=0.4)
        g2 = ghost2.draw(ghost2.pose_at(4.4, G, hands=(np.array([3.95, G + 1.15, 0]), np.array([3.92, G + 1.24, 0])), lean=0.12), opacity=0.4)
        floor = Line([-6.6, G, 0], [6.6, G, 0]).set_stroke(GREY_C, 2)
        arrows = VGroup(
            Arrow([-4.9, G + 2.7, 0], [0.2, G + 2.55, 0], buff=0.1, path_arc=-0.35).set_color(LEAD),
            Arrow([-3.7, G + 2.7, 0], [4.2, G + 2.55, 0], buff=0.1, path_arc=-0.45).set_color(ASSIST),
        )
        gmr_tags = VGroup(Text("GMR", font_size=22).set_color(GMR_C).move_to([-2.3, G + 3.55, 0]), Text("GMR", font_size=22).set_color(GMR_C).move_to([1.3, G + 4.35, 0]))
        formula = Tex(r"\bar{q}^{\,i}_t = \mathrm{GMR}(H^{i}_t), \quad i \in \{1, 2\}", font_size=42).to_edge(UP, buff=0.35)
        nominal = VGroup(Text("nominal", font_size=22).set_color(ROBOT).next_to(g1, DOWN, buff=0.3), Text("nominal", font_size=22).set_color(ROBOT).next_to(g2, DOWN, buff=0.3))
        self.play(ShowCreation(floor), FadeIn(humans), run_time=0.6)
        self.until("on each person")
        self.play(ShowCreation(arrows[0]), FadeIn(gmr_tags[0]), FadeIn(g1), run_time=0.7)
        self.play(ShowCreation(arrows[1]), FadeIn(gmr_tags[1]), FadeIn(g2), FadeIn(formula, shift=DOWN * 0.1), run_time=0.7)
        self.until("two nominal")
        self.play(FadeIn(nominal), run_time=0.5)
        uses = VGroup(Text("a starting point", font_size=24), Text("a prior to stay close to", font_size=24)).set_color(GREY_A).arrange(RIGHT, buff=1.2).move_to([2.4, 2.45, 0])
        self.until("a sensible")
        self.play(FadeIn(uses[0], shift=UP * 0.1), run_time=0.5)
        self.until("a prior")
        self.play(FadeIn(uses[1], shift=UP * 0.1), run_time=max(self.left() - 0.2, 0.5))

        ## Then three ingredients refine both robots jointly: hand anchors, an upper-body
        ## structure around the box, and a lower-body structure on the ground.
        self.play(FadeOut(VGroup(humans, arrows, gmr_tags, nominal, uses, floor)), VGroup(g1, g2).animate.scale(0.6).arrange(RIGHT, buff=0.4).move_to([-4.6, 1.8, 0]), formula.animate.scale(0.7).move_to([-4.6, 3.2, 0]), run_time=0.7)
        chips = VGroup(
            card("hand anchors", LEAD, 26, width=4.6, height=0.75),
            card("upper object-interaction mesh", UPPER_C, 26, width=4.6, height=0.75),
            card("lower support mesh", LOWER_C, 26, width=4.6, height=0.75),
        ).arrange(DOWN, buff=0.45).move_to([-2.2, -1.2, 0])
        joint = VGroup(RoundedRectangle(width=4.0, height=2.0, corner_radius=0.2).set_stroke(ROBOT, 2.5).set_fill(ROBOT, 0.1),
                       VGroup(Text("joint optimization", font_size=28), Text("both robots together", font_size=20).set_color(GREY_A)).arrange(DOWN, buff=0.15))
        joint[1].move_to(joint[0])
        joint.move_to([4.0, -1.2, 0])
        feeds = VGroup(*[Arrow(c.get_right(), joint[0].get_left(), buff=0.1).set_color(GREY_B) for c in chips])
        start = Arrow([-4.6, 1.0, 0], joint[0].get_top() + LEFT * 0.8, buff=0.15, path_arc=-0.5).set_color(ROBOT)
        for k, cue in enumerate(("hand anchors", "an upper-body", "a lower-body")):
            self.until(cue)
            self.play(FadeIn(chips[k], shift=RIGHT * 0.15), GrowArrow(feeds[k]), *([FadeIn(joint), ShowCreation(start)] if k == 0 else []), run_time=0.6)
        self.play(Indicate(joint, color=ROBOT, scale_factor=1.04), run_time=max(self.left() - 0.2, 0.5))


class anchors(Narrated, InteractiveScene, Scene2D):
    def construct(self):
        crate = Crate([1.6, -1.1, 0], (4.0, 1.9, 2.4), slant=(-0.75, 0.45))
        box_mob = crate.mob()
        rng = np.random.default_rng(5)
        cloud_box = [np.array([-1.0 - 0.2 - abs(rng.normal(0, 0.06)), 0.15 + rng.normal(0, 0.16), -0.35 + rng.normal(0, 0.2)]) for _ in range(26)]
        med = np.median(np.array(cloud_box), axis=0)
        anchor_box = np.array([-1.0, med[1], med[2]])
        cloud = VGroup(*[Dot(crate.at(*p), radius=0.05).set_fill(LEAD, 0.8) for p in cloud_box])
        med_dot = Circle(radius=0.12).set_stroke(WHITE, 3).set_fill(BLACK, 1).move_to(crate.at(*med))
        a_dot = anchor_dot(crate.at(*anchor_box), LEAD, 0.12)
        o = crate.center
        axes = VGroup(Arrow(o, o + RIGHT * 1.2, buff=0, thickness=2), Arrow(o, o + UP * 1.1, buff=0, thickness=2), Arrow(o, o + unit(crate.slant) * 0.9, buff=0, thickness=2)).set_color(OBJ)
        frame_word = Text("the box's frame", font_size=20).set_color(OBJ).next_to(axes, RIGHT, buff=0.2).shift(UP * 0.5)

        ## Hand anchors first. For each hand, during a carrying window, take where the hand
        ## was in the box's frame, frame by frame, and take the median. Then project that
        ## point onto the face of the box the hand was on.
        title = Text("hand anchors", font_size=40).to_edge(UP, buff=0.4)
        formula = Tex(r"a_h = \Pi_{B,h}\big( \mathrm{med}_{t \in W} \; h^{O}_{t,h} \big)", isolate=[r"a_h =", r"\Pi_{B,h}\big(", r"\mathrm{med}_{t \in W}", r"h^{O}_{t,h}", r"\big)"], font_size=46)
        formula.move_to([-3.4, 1.0, 0])
        timeline = Line([-6.3, 2.2, 0], [-0.6, 2.2, 0]).set_stroke(GREY_C, 2)
        window = Rectangle(width=2.8, height=0.3).set_stroke(LEAD, 2).set_fill(LEAD, 0.2).move_to([-3.2, 2.2, 0])
        window_word = Text("W: a carrying window", font_size=18).set_color(LEAD).next_to(window, UP, buff=0.1)
        time_word = Text("time", font_size=16).set_color(GREY_C).next_to(timeline, RIGHT, buff=0.1)
        self.play(FadeIn(title, shift=DOWN * 0.1), FadeIn(box_mob), run_time=0.7)
        self.until("during a carrying")
        self.play(ShowCreation(timeline), FadeIn(time_word), FadeIn(window), FadeIn(window_word), run_time=0.6)
        self.until("in the box's frame")
        self.play(GrowArrow(axes[0]), GrowArrow(axes[1]), GrowArrow(axes[2]), FadeIn(frame_word), run_time=0.5)
        self.play(LaggedStart(*[FadeIn(d, scale=0.5) for d in cloud], lag_ratio=0.12), FadeIn(formula[r"h^{O}_{t,h}"]), run_time=max(self.time_to("take the median") - 0.1, 1.0))
        self.play(FadeIn(med_dot, scale=0.5), cloud.animate.set_opacity(0.35), FadeIn(formula[r"\mathrm{med}_{t \in W}"]), run_time=0.7)
        self.until("project")
        projection = Arrow(med_dot.get_center(), a_dot.get_center(), buff=0.12, thickness=2.5, max_tip_length_to_length_ratio=0.4).set_color(WHITE)
        self.play(GrowArrow(projection), FadeIn(formula[r"\Pi_{B,h}\big("]), FadeIn(formula[r"\big)"]), run_time=0.7)
        self.play(FadeIn(a_dot, scale=0.5), FadeIn(formula[r"a_h ="]), run_time=max(self.left() - 0.2, 0.5))

        ## That keeps where along the face, and how high, the person held it, and it gives
        ## the anchor that face's outward normal.
        face = Polygon(*crate.corners("x", -1)).set_stroke(LEAD, 3).set_fill(LEAD, 0.08)
        along = DashedLine(crate.at(-1, anchor_box[1], -1), crate.at(-1, anchor_box[1], 1), dash_length=0.08).set_stroke(GREY_A, 2)
        high = DashedLine(crate.at(-1, -1, anchor_box[2]), crate.at(-1, 1, anchor_box[2]), dash_length=0.08).set_stroke(GREY_A, 2)
        along_word = Text("along the face", font_size=18).set_color(GREY_A).next_to(crate.at(-1, anchor_box[1], 1), UP, buff=0.1)
        high_word = Text("how high", font_size=18).set_color(GREY_A).next_to(crate.at(-1, -1, anchor_box[2]), DOWN, buff=0.1)
        nu = normal_arrow(a_dot.get_center(), LEFT, LEAD, 1.1)
        nu_tex = Tex(r"\nu_h", font_size=40).set_color(LEAD).next_to(nu.get_end(), UP, buff=0.12)
        nu_word = Text("outward normal", font_size=20).set_color(LEAD).next_to(nu.get_end(), DOWN, buff=0.15)
        self.play(FadeOut(VGroup(cloud, med_dot, projection)), FadeIn(face), run_time=0.5)
        self.play(ShowCreation(along), FadeIn(along_word), run_time=0.5)
        self.until("how high")
        self.play(ShowCreation(high), FadeIn(high_word), run_time=0.5)
        self.until("outward normal")
        self.play(GrowArrow(nu), FadeIn(nu_tex), FadeIn(nu_word), run_time=max(self.left() - 0.2, 0.6))

        ## But each hand's anchor can't be chosen alone. Four anchors that each look
        ## plausible can still make an inconsistent grasp. So candidate sets of four anchors
        ## are scored together.
        self.play(FadeOut(VGroup(box_mob, axes, frame_word, timeline, window, window_word, time_word, face, along, high, along_word, high_word, nu, nu_tex, nu_word, a_dot, formula)), run_time=0.6)

        def candidate(center, spots):
            cr = Crate(center, (2.8, 1.1, 1.5), slant=(-0.6, 0.38))
            dots = VGroup(*[anchor_dot(cr.at(*s), c, 0.1) for s, c in zip(spots, (LEAD, LEAD, ASSIST, ASSIST))])
            normals = VGroup(*[normal_arrow(cr.at(*s), LEFT if s[0] < 0 else RIGHT, c, 0.5) for s, c in zip(spots, (LEAD, LEAD, ASSIST, ASSIST))])
            return VGroup(cr.mob(), normals, dots)

        good = candidate([-3.2, 0.3, 0], [(-1, 0.1, -0.6), (-1, 0.1, 0.6), (1, 0.1, -0.6), (1, 0.1, 0.6)])
        bad = candidate([3.4, 0.3, 0], [(-1, 0.1, -0.6), (-1, 0.1, 0.6), (1, 0.6, -0.85), (1, 0.45, -0.55)])
        oks = VGroup(*[check_mark(GOOD, 0.22, 5).next_to(d, UR, buff=0.02) for d in bad[2]])
        crowd = ring(bad[2][2:].get_center(), PEN, 0.42)
        verdict = Text("each one plausible, together inconsistent", font_size=22).set_color(PEN).next_to(bad, DOWN, buff=0.45)
        scores = VGroup(*[card("scored as a set of four", GREY_B, 20, height=0.5).next_to(g, DOWN, buff=1.15) for g in (good, bad)])
        self.until("Four anchors")
        self.play(FadeIn(good), FadeIn(bad), run_time=0.7)
        self.play(LaggedStart(*[FadeIn(c, scale=0.5) for c in oks], lag_ratio=0.15), run_time=0.6)
        self.until("inconsistent")
        self.play(FadeOut(oks), ShowCreation(crowd), FadeIn(verdict), run_time=0.6)
        self.until("scored together")
        self.play(FadeIn(scores, shift=UP * 0.1), run_time=max(self.left() - 0.2, 0.5))

        ## The score adds three parts. A prior part: how close the demonstrated hand was to
        ## the surface, plus, at a tenth of the weight, how close the GMR robot's palm is to
        ## the anchor. The human gives the main cue; the robot gives a weaker check that the
        ## anchor is reachable.
        self.play(FadeOut(VGroup(good, bad, crowd, verdict, scores)), run_time=0.5)
        P1 = [r"S_{\mathrm{prior}} =", r"S_{\mathrm{surf}}", r"+", r"0.1", r"\, S_{\mathrm{prior\text{-}pos}}"]
        P2 = [r"S_{\mathrm{stability}} =", r"2", r"\, S_{\mathrm{static}}", r"+", r"0.05", r"\, S_{\mathrm{prior\text{-}norm}}"]
        P3 = [r"S_{\mathrm{coop}} =", r"0.5", r"\, S_{\mathrm{pair}}", r"+", r"0.25", r"\, S_{\mathrm{balance}}"]
        part = lambda line, keys: VGroup(*[line[k] for k in keys])
        total = Tex(r"S = S_{\mathrm{prior}} + S_{\mathrm{stability}} + S_{\mathrm{coop}}", font_size=40).move_to([3.0, 2.7, 0])
        lines = VGroup(
            Tex(" ".join(P1), isolate=P1, font_size=36),
            Tex(" ".join(P2), isolate=P2, font_size=36),
            Tex(" ".join(P3), isolate=P3, font_size=36),
        ).arrange(DOWN, buff=0.55, aligned_edge=LEFT).next_to(total, DOWN, buff=0.65).align_to(total, LEFT).shift(RIGHT * 0.3)
        lower = Text("lower is better", font_size=20).set_color(GREY_B).next_to(total, UP, buff=0.18)
        # A side view of the box's left end, for the pictures
        side_box = Rectangle(width=3.0, height=2.0).set_fill(OBJ, 0.25).set_stroke(OBJ, 3).move_to([-2.5, -0.9, 0])
        fx = side_box.get_left()[0]
        anchor_pt = np.array([fx, -0.7, 0])
        pic_anchor = anchor_dot(anchor_pt, LEAD, 0.11)
        human_hand = Dot([fx - 0.55, -0.45, 0], radius=0.11).set_fill(LEAD, 1)
        surf_gap = VGroup(DashedLine(human_hand.get_center(), [fx, -0.45, 0], dash_length=0.06).set_stroke(LEAD, 2))
        surf_word = Text("hand to surface", font_size=18).set_color(LEAD).next_to(human_hand, UP, buff=0.15)
        robot_palm = Square(side_length=0.22).set_fill(ROBOT, 0.45).set_stroke(ROBOT, 2).move_to([fx - 1.6, -1.6, 0])
        palm_gap = DashedLine(robot_palm.get_center(), anchor_pt, dash_length=0.06).set_stroke(ROBOT, 2)
        palm_word = Text("GMR palm to anchor", font_size=18).set_color(ROBOT).next_to(robot_palm, DOWN, buff=0.15)
        self.play(FadeIn(total, shift=DOWN * 0.1), FadeIn(lower), FadeIn(side_box), FadeIn(pic_anchor), run_time=0.7)
        self.until("A prior part")
        self.play(FadeIn(part(lines[0], P1[:1])), run_time=0.4)
        self.until("how close the demonstrated")
        self.play(FadeIn(human_hand, scale=0.5), ShowCreation(surf_gap), FadeIn(surf_word), FadeIn(part(lines[0], P1[1:2])), run_time=0.7)
        self.until("a tenth")
        self.play(FadeIn(part(lines[0], P1[2:])), run_time=0.5)
        self.play(Indicate(lines[0]["0.1"], color=ROBOT, scale_factor=1.5), FadeIn(robot_palm), ShowCreation(palm_gap), FadeIn(palm_word), run_time=0.8)
        cue_h = Text("the human: the main cue", font_size=22).set_color(LEAD).move_to([-2.6, 1.7, 0])
        cue_r = Text("the robot: a weaker reachability check", font_size=22).set_color(ROBOT).next_to(cue_h, DOWN, buff=0.15)
        self.until("The human gives")
        self.play(FadeIn(cue_h, shift=UP * 0.1), run_time=0.5)
        self.until("the robot gives")
        self.play(FadeIn(cue_r, shift=UP * 0.1), run_time=max(self.left() - 0.2, 0.5))

        ## A stability part: twice how much the hand slides along the surface, plus a small
        ## term for how the palm faces the surface. A good anchor is one the hand stays on.
        self.play(FadeOut(VGroup(human_hand, surf_gap, surf_word, robot_palm, palm_gap, palm_word, cue_h, cue_r)), run_time=0.4)
        drift = VGroup(*[Dot([fx - 0.18, -0.2 - 0.17 * k, 0], radius=0.07).set_fill(LEAD, 0.3 + 0.12 * k) for k in range(6)])
        drift_arrow = Arrow([fx - 0.45, -0.15, 0], [fx - 0.45, -1.15, 0], buff=0, thickness=2.5).set_color(LEAD)
        drift_word = Text("slides along the face", font_size=18).set_color(LEAD).next_to(drift_arrow, LEFT, buff=0.15)
        tilted = palm([fx - 0.45, -2.0 + 0.4, 0], 0.5, LEAD)
        tilt_word = Text("palm not quite facing it", font_size=18).set_color(LEAD).next_to(tilted, LEFT, buff=0.15)
        self.until("A stability part")
        self.play(FadeIn(part(lines[1], P2[:1])), run_time=0.4)
        self.until("twice")
        self.play(LaggedStart(*[FadeIn(d) for d in drift], lag_ratio=0.2), GrowArrow(drift_arrow), FadeIn(drift_word), FadeIn(part(lines[1], P2[1:3])), run_time=0.9)
        self.play(Indicate(lines[1]["2"], color=LEAD, scale_factor=1.5), run_time=0.5)
        self.until("a small term")
        self.play(FadeIn(tilted), FadeIn(tilt_word), FadeIn(part(lines[1], P2[3:])), run_time=0.7)
        stays = Text("a good anchor: one the hand stays on", font_size=22).set_color(GREY_A).move_to([-2.6, 1.7, 0])
        self.until("A good anchor")
        self.play(FadeIn(stays, shift=UP * 0.1), run_time=max(self.left() - 0.2, 0.5))

        ## And a cooperation part: half a term for each carrier's two-hand layout, plus a
        ## quarter of a term for balance, meaning the two carriers' anchors fit together as
        ## a whole.
        self.play(FadeOut(VGroup(side_box, pic_anchor, drift, drift_arrow, drift_word, tilted, tilt_word, stays)), run_time=0.4)
        cr = Crate([-2.8, -0.9, 0], (3.2, 1.2, 1.7), slant=(-0.6, 0.38))
        four = [cr.at(-1, 0.1, -0.6), cr.at(-1, 0.1, 0.6), cr.at(1, 0.1, -0.6), cr.at(1, 0.1, 0.6)]
        coop_box = VGroup(cr.mob(), *[anchor_dot(p, c, 0.1) for p, c in zip(four, (LEAD, LEAD, ASSIST, ASSIST))])
        pair1 = Line(four[0], four[1]).set_stroke(LEAD, 5)
        pair2 = Line(four[2], four[3]).set_stroke(ASSIST, 5)
        pair_word = Text("each carrier's two hands", font_size=18).set_color(GREY_A).next_to(cr.at(-1, 1, 1), UP, buff=0.2)
        quad = Polygon(four[0], four[2], four[3], four[1]).set_stroke(WHITE, 2).set_fill(WHITE, 0.08)
        balance_word = Text("all four together", font_size=18).set_color(GREY_A).next_to(cr.at(0, -1, -1), DOWN, buff=0.25)
        self.play(FadeIn(coop_box), run_time=0.5)
        self.until("a cooperation part")
        self.play(FadeIn(part(lines[2], P3[:1])), run_time=0.4)
        self.until("half a term")
        self.play(ShowCreation(pair1), ShowCreation(pair2), FadeIn(pair_word), FadeIn(part(lines[2], P3[1:3])), run_time=0.7)
        self.until("a quarter")
        self.play(FadeIn(part(lines[2], P3[3:])), run_time=0.5)
        self.until("for balance")
        self.play(ShowCreation(quad), FadeIn(balance_word), run_time=0.7)
        self.play(Indicate(lines[2], color=WHITE, scale_factor=1.03), run_time=max(self.left() - 0.2, 0.5))

        ## Lower is better. The lowest-scoring valid set of four becomes the anchors.
        self.play(FadeOut(VGroup(coop_box, pair1, pair2, pair_word, quad, balance_word)), VGroup(total, lower, lines).animate.scale(0.75).to_corner(UR, buff=0.4), run_time=0.5)
        layouts = [
            [(-1, 0.6, -0.85), (-1, 0.5, -0.5), (1, 0.1, -0.6), (1, 0.1, 0.6)],
            [(-1, 0.1, -0.6), (-1, 0.1, 0.6), (1, 0.1, -0.6), (1, 0.1, 0.6)],
            [(-1, -0.6, -0.6), (-1, 0.6, 0.6), (1, 0.1, -0.6), (1, -0.5, 0.2)],
            [(-1, 0.1, -0.6), (-1, 0.1, 0.6), (1, 0.6, -0.85), (1, 0.45, -0.55)],
        ]
        sizes = [2.6, 0.7, 1.8, 3.2]
        rows = VGroup()
        for spots, size in zip(layouts, sizes):
            cr = Crate(ORIGIN, (1.3, 0.5, 0.7), slant=(-0.55, 0.35))
            mini = VGroup(cr.mob(), *[anchor_dot(cr.at(*s), c, 0.06) for s, c in zip(spots, (LEAD, LEAD, ASSIST, ASSIST))])
            bar = Rectangle(width=size, height=0.32).set_stroke(width=0).set_fill(GREY_B, 0.8)
            rows.add(VGroup(mini, bar))
        for k, row in enumerate(rows):
            row[0].move_to([-4.4, 1.6 - 1.25 * k, 0])
            row[1].move_to([-3.2, 1.6 - 1.25 * k, 0], aligned_edge=LEFT)
        score_word = Text("score S, schematic", font_size=18).set_color(GREY_B).next_to(rows[0][1], UP, buff=0.2).align_to(rows[0][1], LEFT)
        self.play(LaggedStart(*[FadeIn(r, shift=RIGHT * 0.1) for r in rows], lag_ratio=0.15), FadeIn(score_word), run_time=0.9)
        order = np.argsort(sizes)
        targets = [np.array([0, 1.6 - 1.25 * rank, 0]) for rank in range(len(rows))]
        self.until("lowest-scoring")
        self.play(*[rows[i].animate.set_y(targets[rank][1]) for rank, i in enumerate(order)], run_time=0.7)
        best = rows[order[0]]
        glow = SurroundingRectangle(best, buff=0.15).set_stroke(ROBOT, 3)
        chosen = Text("the anchors", font_size=24).set_color(ROBOT).next_to(glow, RIGHT, buff=0.3)
        self.play(ShowCreation(glow), FadeIn(chosen), best[1].animate.set_fill(ROBOT, 0.9), *[Transform(rows[i], dim(rows[i], 0.35)) for i in order[1:]], run_time=max(self.left() - 0.2, 0.6))

        ## Next: when is each anchor active? At every frame, the anchor's world position is
        ## compared with the person's real hand, and with the GMR palm. Those two distances
        ## decide whether that hand is in contact.
        self.play(FadeOut(VGroup(rows, score_word, glow, chosen, total, lower, lines, title)), run_time=0.5)
        heading = Text("when is each anchor active?", font_size=34).to_edge(UP, buff=0.4)
        aw = Tex(r"a^{W}_{t,h} = o_t + R_t\, a_h", font_size=40).move_to([3.6, 1.6, 0])
        dh = Tex(r"d^{H}_{t,h} = \lVert h^{W}_{t,h} - a^{W}_{t,h} \rVert_2", font_size=36).set_color(LEAD)
        dg = Tex(r"d^{G}_{t,h} = \lVert g^{W}_{t,h} - a^{W}_{t,h} \rVert_2", font_size=36).set_color(ROBOT)
        VGroup(dh, dg).arrange(DOWN, buff=0.35, aligned_edge=LEFT).next_to(aw, DOWN, buff=0.5).align_to(aw, LEFT)
        theta = 0.18
        o = np.array([-2.4, -0.9, 0])
        slab = box_side(3.0, 1.2).rotate(theta).move_to(o)
        a_world = o + turn(np.array([-1.5, 0.0, 0]), theta)
        anchor_w = anchor_dot(a_world, LEAD, 0.11)
        approach = ValueTracker(0.0)
        hand_pos = lambda: interpolate(a_world + np.array([-1.6, 1.2, 0]), a_world + np.array([-0.12, 0.05, 0]), smooth(approach.get_value()))
        palm_pos = lambda: interpolate(a_world + np.array([-1.3, -1.5, 0]), a_world + np.array([-0.15, -0.08, 0]), smooth(approach.get_value()))
        hand_dot = always_redraw(lambda: Dot(hand_pos(), radius=0.11).set_fill(LEAD, 1))
        palm_sq = always_redraw(lambda: Square(side_length=0.22).set_fill(ROBOT, 0.45).set_stroke(ROBOT, 2).move_to(palm_pos()))
        lines_d = always_redraw(lambda: VGroup(DashedLine(hand_pos(), a_world, dash_length=0.06).set_stroke(LEAD, 2), DashedLine(palm_pos(), a_world, dash_length=0.06).set_stroke(ROBOT, 2)))
        light = always_redraw(lambda: VGroup(Circle(radius=0.28).set_stroke(GREY_B, 2).set_fill(GOOD if approach.get_value() > 0.85 else GREY_E, 1), Text("contact", font_size=20).set_color(GOOD if approach.get_value() > 0.85 else GREY_C)).arrange(RIGHT, buff=0.2).move_to([-2.3, 1.6, 0]))
        labels = VGroup(Text("the person's hand", font_size=18).set_color(LEAD), Text("the GMR palm", font_size=18).set_color(ROBOT))
        labels[0].next_to(a_world + np.array([-1.6, 1.2, 0]), UP, buff=0.18)
        labels[1].next_to(a_world + np.array([-1.3, -1.5, 0]), DOWN, buff=0.18)
        self.play(FadeIn(heading, shift=DOWN * 0.1), FadeIn(slab), FadeIn(anchor_w), run_time=0.6)
        self.until("world position")
        self.play(FadeIn(aw, shift=UP * 0.1), Indicate(anchor_w, color=LEAD, scale_factor=1.5), run_time=0.7)
        self.until("the person's real hand")
        self.play(FadeIn(hand_dot), FadeIn(labels[0]), FadeIn(dh), FadeIn(lines_d), run_time=0.6)
        self.until("with the GMR palm")
        self.play(FadeIn(palm_sq), FadeIn(labels[1]), FadeIn(dg), run_time=0.6)
        self.until("Those two distances")
        self.add(light)
        self.play(approach.animate.set_value(1.0), run_time=max(self.left() - 0.3, 1.0))

        ## While the box is carried off the ground, each hand gets its own decision, so one
        ## hand can let go while the others hold on.
        for m in (hand_dot, palm_sq, lines_d, light):
            m.clear_updaters()
        self.play(FadeOut(VGroup(slab, anchor_w, hand_dot, palm_sq, lines_d, light, labels, aw, dh, dg)), run_time=0.5)
        cr = Crate([-1.2, -0.6, 0], (3.6, 1.3, 1.8), slant=(-0.6, 0.38))
        four = [cr.at(-1, 0.1, -0.6), cr.at(-1, 0.1, 0.6), cr.at(1, 0.1, -0.6), cr.at(1, 0.1, 0.6)]
        lift_floor = Line([-5.5, -2.6, 0], [3.5, -2.6, 0]).set_stroke(GREY_C, 2)
        up_arrow = Arrow([2.8, -2.4, 0], [2.8, -1.2, 0], buff=0).set_color(GREY_B)
        off = Text("off the ground", font_size=20).set_color(GREY_B).next_to(up_arrow, RIGHT, buff=0.15)
        dots4 = VGroup(*[anchor_dot(p, c, 0.1) for p, c in zip(four, (LEAD, LEAD, ASSIST, ASSIST))])
        lamps = VGroup()
        for k, c in enumerate((LEAD, LEAD, ASSIST, ASSIST)):
            lamps.add(VGroup(Circle(radius=0.22).set_stroke(c, 2).set_fill(GOOD, 1), Text(f"hand {k + 1}", font_size=18).set_color(c)).arrange(DOWN, buff=0.1))
        lamps.arrange(RIGHT, buff=0.5).move_to([4.3, 1.3, 0])
        crate9 = cr.mob()
        self.play(FadeIn(crate9), FadeIn(dots4), ShowCreation(lift_floor), GrowArrow(up_arrow), FadeIn(off), run_time=0.6)
        self.until("each hand gets")
        self.play(LaggedStart(*[FadeIn(l, scale=0.7) for l in lamps], lag_ratio=0.15), run_time=0.7)
        self.until("let go")
        self.play(lamps[2][0].animate.set_fill(GREY_E, 1), dots4[2].animate.set_opacity(0.2), run_time=0.5)
        hold = Text("the other three hold on", font_size=20).set_color(GREY_A).next_to(lamps, DOWN, buff=0.3)
        self.play(FadeIn(hold), *[Indicate(lamps[k][0], color=GOOD) for k in (0, 1, 3)], run_time=max(self.left() - 0.2, 0.5))

        ## Switching on and off is smoothed over five frames, so contacts don't snap. The
        ## result is a weight, alpha, between zero and one, for each hand at each frame.
        self.play(FadeOut(VGroup(crate9, dots4, lift_floor, up_arrow, off, lamps, hold)), run_time=0.5)
        ax0 = np.array([-5.0, -1.8, 0])
        unit_x, unit_y = 0.9, 2.6
        step = VMobject().set_points_as_corners([ax0, ax0 + RIGHT * 3 * unit_x, ax0 + RIGHT * 3 * unit_x + UP * unit_y, ax0 + RIGHT * 10 * unit_x + UP * unit_y]).set_stroke(GREY_B, 3)
        step = DashedVMobject(step, num_dashes=45)
        ramp_pts = [ax0 + RIGHT * x * unit_x + UP * unit_y * smooth(np.clip((x - 0.5) / 5.0, 0, 1)) for x in np.linspace(0, 10, 120)]
        ramp = VMobject().set_points_as_corners(ramp_pts).set_stroke(LEAD, 4)
        axis = Arrow(ax0, ax0 + RIGHT * 10.4 * unit_x, buff=0).set_color(GREY_C)
        level = VGroup(Text("0", font_size=18).set_color(GREY_C).next_to(ax0, LEFT, buff=0.15), Text("1", font_size=18).set_color(GREY_C).next_to(ax0 + UP * unit_y, LEFT, buff=0.15))
        frames_ticks = VGroup(*[Line(ax0 + RIGHT * (0.5 + k) * unit_x + DOWN * 0.12, ax0 + RIGHT * (0.5 + k) * unit_x + UP * 0.12).set_stroke(WHITE, 2) for k in range(6)])
        five = Brace(VGroup(frames_ticks[0], frames_ticks[5]), DOWN, buff=0.15).set_color(WHITE)
        five_word = Text("5 frames", font_size=22).next_to(five, DOWN, buff=0.1)
        snap = Text("a switch that snaps", font_size=20).set_color(GREY_B).next_to(ax0 + RIGHT * 3 * unit_x + UP * unit_y, UL, buff=0.1)
        alpha = Tex(r"\alpha^{h}_{t} \in [0, 1]", font_size=46).set_color(LEAD).move_to([3.4, 1.9, 0])
        alpha_word = Text("a weight for each hand at each frame", font_size=22).set_color(GREY_A).next_to(alpha, DOWN, buff=0.2)
        self.play(GrowArrow(axis), FadeIn(level), ShowCreation(step), FadeIn(snap), run_time=0.8)
        self.until("smoothed")
        self.play(ShowCreation(ramp), run_time=0.9)
        self.until("five frames")
        self.play(FadeIn(frames_ticks, lag_ratio=0.15), GrowFromCenter(five), FadeIn(five_word), run_time=0.7)
        self.until("The result")
        self.play(FadeIn(alpha, shift=UP * 0.1), run_time=0.6)
        self.play(FadeIn(alpha_word), Indicate(ramp, color=LEAD, scale_factor=1.02), run_time=max(self.left() - 0.2, 0.6))

        ## The hand objective then pulls each active palm toward its anchor, in the box's
        ## frame, and turns the palm to face the box: the palm's normal should point
        ## opposite to the surface normal. Weighted by alpha, an inactive hand feels no
        ## pull.
        self.play(FadeOut(VGroup(axis, level, step, ramp, frames_ticks, five, five_word, snap, alpha, alpha_word, heading)), run_time=0.5)
        e_hand = Tex(r"E_{\mathrm{hand}}(q_t) = \sum_{h=1}^{4} \alpha^{h}_{t} \Big( \lambda_p \lVert p^{O}_{h}(q_t) - a_h \rVert_2^2 + \lambda_n \lVert n^{O}_{h}(q_t) + \nu_h \rVert_2^2 \Big)",
                     isolate=[r"E_{\mathrm{hand}}(q_t) =", r"\sum_{h=1}^{4} \alpha^{h}_{t}", r"\Big(", r"\lambda_p \lVert p^{O}_{h}(q_t) - a_h \rVert_2^2", r"+ \lambda_n \lVert n^{O}_{h}(q_t) + \nu_h \rVert_2^2", r"\Big)"], font_size=40)
        e_hand.set_width(min(e_hand.get_width(), 12.5)).to_edge(UP, buff=0.5)
        wall = Rectangle(width=3.2, height=3.4).set_fill(OBJ, 0.25).set_stroke(OBJ, 3).move_to([2.0, -1.3, 0])
        wx = wall.get_left()[0]
        a_pt = np.array([wx, -1.0, 0])
        a_mark = anchor_dot(a_pt, LEAD, 0.12)
        a_tex = Tex("a_h", font_size=34).set_color(LEAD).next_to(a_pt, DR, buff=0.1)
        nu_arrow = normal_arrow(a_pt, LEFT, LEAD, 1.0)
        nu_label = Tex(r"\nu_h", font_size=34).set_color(LEAD).next_to(nu_arrow.get_end(), DOWN, buff=0.12)
        pull = ValueTracker(0.0)
        start_c, end_c = np.array([-3.4, 0.4, 0]), a_pt + LEFT * 0.1
        start_angle, end_angle = 2.4, 0.0
        palm_live = always_redraw(lambda: palm(interpolate(start_c, end_c, smooth(pull.get_value())), interpolate(start_angle, end_angle, smooth(pull.get_value()))))
        spring_on = ValueTracker(1.0)
        spring_live = always_redraw(lambda: spring(interpolate(start_c, end_c, smooth(pull.get_value())), a_pt, WHITE).set_opacity(spring_on.get_value()))
        n_label = Tex("n^{O}_{h}", font_size=34).set_color(WHITE)
        n_label.add_updater(lambda m: m.next_to(palm_live[2].get_end(), UP, buff=0.08))
        self.play(FadeIn(wall), FadeIn(a_mark), FadeIn(a_tex), FadeIn(e_hand[r"E_{\mathrm{hand}}(q_t) ="]), run_time=0.6)
        self.add(spring_live, palm_live, n_label)
        self.play(FadeIn(palm_live), FadeIn(n_label), ShowCreation(spring_live), FadeIn(e_hand[r"\lambda_p \lVert p^{O}_{h}(q_t) - a_h \rVert_2^2"]), run_time=0.8)
        self.play(pull.animate.set_value(0.55), run_time=max(self.time_to("turns the palm") - 0.1, 0.8))
        self.play(GrowArrow(nu_arrow), FadeIn(nu_label), FadeIn(e_hand[r"+ \lambda_n \lVert n^{O}_{h}(q_t) + \nu_h \rVert_2^2"]), FadeIn(e_hand[r"\Big("]), FadeIn(e_hand[r"\Big)"]), run_time=0.7)
        facing = Tex(r"n^{O}_{h}(q_t) \approx -\nu_h", font_size=36).move_to([-3.6, -2.6, 0])
        self.until("opposite")
        self.play(pull.animate.set_value(1.0), FadeIn(facing, shift=UP * 0.1), run_time=max(self.time_to("Weighted") - 0.1, 0.9))
        self.play(FadeIn(e_hand[r"\sum_{h=1}^{4} \alpha^{h}_{t}"]), run_time=0.5)
        zero = Tex(r"\alpha^{h}_{t} = 0", font_size=36).set_color(GREY_A).move_to([-3.6, 1.6, 0])
        self.until("an inactive hand")
        self.play(FadeIn(zero), spring_on.animate.set_value(0.0), pull.animate.set_value(0.55), run_time=max(self.left() - 0.2, 0.8))
        n_label.clear_updaters()
        freeze(palm_live, spring_live)
        self.wait(0.2)


class meshes(Narrated, InteractiveScene, Scene2D):
    def construct(self):
        G = -3.1
        HR = 2.9
        R1, R2 = Figure("robot", ROBOT, HR, 1), Figure("robot", ROBOT, HR, -1)
        BOX = (2.4, 0.95)
        centre = np.array([0.0, G + 0.535 * HR, 0])
        sway = ValueTracker(0.0)

        def pose_pair(s=0.0):
            kw1 = dict(lean=0.1 + 0.25 * np.sin(s * TAU), crouch=0.04 * (1 + np.sin(s * TAU + 1.0)))
            kw2 = dict(lean=0.1 + 0.25 * np.sin(s * TAU + 2.0), crouch=0.04 * (1 + np.sin(s * TAU + 2.5)))
            return carried(R1, R2, centre, BOX, G, kw1=kw1, kw2=kw2)

        ## Anchors control the palms, but not the rest of the body. For that, the method
        ## builds two relation structures, in the spirit of interaction meshes.
        floor = Line([-6.6, G, 0], [6.6, G, 0]).set_stroke(GREY_C, 2)

        def scene_now():
            box, a, b = pose_pair(sway.get_value())
            pins = VGroup(*[ring(lm["hand_n"], GOOD, 0.17, 3) for lm in (a, b)])
            return VGroup(box, R1.draw(a), R2.draw(b), pins)

        live = always_redraw(scene_now)
        pinned = Text("palms held by the anchors", font_size=22).set_color(GOOD).move_to([0, G + HR + 0.5, 0])
        loose = Text("the rest of each body: free to drift", font_size=22).set_color(GREY_A).next_to(pinned, DOWN, buff=0.15)
        self.play(ShowCreation(floor), FadeIn(live), FadeIn(pinned), run_time=0.7)
        self.until("not the rest")
        self.play(sway.animate.set_value(1.0), FadeIn(loose), run_time=max(self.time_to("For that") - 0.1, 1.2))
        two = VGroup(card("upper object-interaction mesh", UPPER_C, 22), card("lower support mesh", LOWER_C, 22)).arrange(RIGHT, buff=0.5).to_edge(UP, buff=0.4)
        self.play(FadeIn(two[0], shift=DOWN * 0.1), FadeIn(two[1], shift=DOWN * 0.1), sway.animate.set_value(1.5), run_time=max(self.left() - 0.2, 0.8))

        ## The upper object-interaction mesh joins the shoulders, elbows and hands of both
        ## carriers, plus sample points on the box's surface. It lives in the box's frame.
        self.play(sway.animate.set_value(2.0), FadeOut(VGroup(pinned, loose)), run_time=0.6)
        freeze(live)
        box, lm1, lm2 = pose_pair(0.0)
        still = VGroup(box, R1.draw(lm1), R2.draw(lm2))
        self.remove(live)
        self.add(still)
        up_pts, up_edges = upper_nodes(lm1, lm2, box)
        body_keys = ("s1", "e1", "h1", "s2", "e2", "h2")
        body_dots = VGroup(*[Dot(up_pts[k], radius=0.09).set_fill(UPPER_C, 1).set_stroke(BLACK, 1) for k in body_keys])
        box_dots = VGroup(*[Dot(up_pts[k], radius=0.09).set_fill(OBJ, 1).set_stroke(BLACK, 1) for k in ("tl", "tr", "bl", "br", "tm", "bm")])
        up_lines = VGroup(*[Line(up_pts[a], up_pts[b]).set_stroke(UPPER_C, 2, opacity=0.85) for a, b in up_edges])
        box_axes = VGroup(Arrow(box.get_center(), box.get_center() + RIGHT * 0.8, buff=0, thickness=2), Arrow(box.get_center(), box.get_center() + UP * 0.8, buff=0, thickness=2)).set_color(OBJ)
        frame_tag = Text("in the box's frame", font_size=22).set_color(OBJ).move_to([0, G + HR + 0.65, 0])
        self.play(Transform(still, dim(still, 0.45)), FadeOut(two[1]), two[0].animate.move_to([0, 3.4, 0]), run_time=0.5)
        self.until("the shoulders")
        self.play(LaggedStart(*[GrowFromCenter(d) for d in body_dots], lag_ratio=0.12), run_time=0.8)
        self.until("sample points")
        self.play(LaggedStart(*[GrowFromCenter(d) for d in box_dots], lag_ratio=0.1), ShowCreation(up_lines, lag_ratio=0.05), run_time=1.0)
        self.until("box's frame")
        self.play(GrowArrow(box_axes[0]), GrowArrow(box_axes[1]), FadeIn(frame_tag), run_time=max(self.left() - 0.2, 0.6))

        ## So it keeps the arms arranged around the box, and the two carriers arranged
        ## around each other, however the box moves.
        rigid = VGroup(box.copy(), up_lines, body_dots, box_dots, box_axes)
        self.play(FadeOut(still), FadeIn(rigid[0]), run_time=0.4)
        self.until("however the box moves")
        self.play(Rotate(rigid, 0.35, about_point=centre), rigid.animate.shift(UP * 0.4 + RIGHT * 0.8), run_time=0.7)
        self.play(Rotate(rigid, -0.6, about_point=rigid[0].get_center()), run_time=0.6)
        self.play(Rotate(rigid, 0.25, about_point=rigid[0].get_center()), rigid.animate.shift(DOWN * 0.4 + LEFT * 0.8), run_time=max(self.left() - 0.2, 0.4))

        ## The lower support mesh joins both carriers' pelvis, legs and feet, plus reference
        ## points on the ground. It lives in the world frame, because support is about the
        ## ground, not the box.
        self.play(FadeOut(rigid), FadeOut(frame_tag), FadeIn(still), run_time=0.5)
        low_pts, low_edges = lower_nodes(lm1, lm2, G)
        legs = VGroup(*[Dot(low_pts[k], radius=0.09).set_fill(LOWER_C, 1).set_stroke(BLACK, 1) for k in low_pts if not k.startswith("g")])
        grounds = VGroup(*[Dot(low_pts[k], radius=0.09).set_fill(GREY_B, 1).set_stroke(BLACK, 1) for k in low_pts if k.startswith("g")])
        low_lines = VGroup(*[Line(low_pts[a], low_pts[b]).set_stroke(LOWER_C, 2, opacity=0.85) for a, b in low_edges])
        world_axes = VGroup(Arrow([-6.2, G - 0.45, 0], [-5.2, G - 0.45, 0], buff=0, thickness=2), Arrow([-6.2, G - 0.45, 0], [-6.2, G + 0.55, 0], buff=0, thickness=2)).set_color(GREY_A)
        world_tag = Text("in the world frame", font_size=22).set_color(LOWER_C).move_to([-4.0, G + 0.55, 0])
        self.play(Transform(two[0], dim(two[0], 0.4)), FadeIn(two[1].move_to([0, 2.7, 0])), run_time=0.4)
        self.until("pelvis, legs")
        self.play(LaggedStart(*[GrowFromCenter(d) for d in legs], lag_ratio=0.08), run_time=0.8)
        self.until("reference points")
        self.play(LaggedStart(*[GrowFromCenter(d) for d in grounds], lag_ratio=0.1), ShowCreation(low_lines, lag_ratio=0.04), run_time=0.9)
        self.until("world frame")
        self.play(GrowArrow(world_axes[0]), GrowArrow(world_axes[1]), FadeIn(world_tag), run_time=0.6)
        ground_word = Text("support is about the ground", font_size=22).set_color(GREY_A).next_to(world_tag, DOWN, buff=0.15)
        self.until("because support")
        self.play(FadeIn(ground_word), Indicate(grounds, color=WHITE), run_time=max(self.left() - 0.2, 0.6))

        ## It keeps the stance coordinated while carrying, turning, on ramps and on stairs.
        self.play(FadeOut(VGroup(still, legs, grounds, low_lines, world_axes, world_tag, ground_word, floor, two)), run_time=0.5)
        Gw = -2.8
        H2 = 2.3
        W1, W2 = Figure("robot", ROBOT, H2, 1), Figure("robot", ROBOT, H2, -1)

        def terrain(x):
            if x < -1.8:
                return Gw
            if x < 1.2:
                return Gw + 0.2 * (x + 1.8)
            return Gw + 0.6 + 0.2 * np.clip(np.floor((x - 1.2) / 0.55) + 1, 0, 6)

        xs = np.linspace(-7.2, 7.2, 400)
        ground_line = VMobject().set_points_as_corners([[x, terrain(x), 0] for x in xs]).set_stroke(GREY_C, 2.5)
        ground_fill = Polygon(*[[x, terrain(x), 0] for x in xs], [7.2, -4.2, 0], [-7.2, -4.2, 0]).set_stroke(width=0).set_fill("#121212", 1)
        go = ValueTracker(0.0)

        def walking():
            s = go.get_value()
            bx = -4.6 + s
            tilt = np.arctan2(terrain(bx + 0.6) - terrain(bx - 0.6), 1.2) * 0.8
            y = (terrain(bx - 0.9) + terrain(bx + 0.9)) / 2 + 0.53 * H2
            box, a, b = carried(W1, W2, [bx, y, 0], (1.8, 0.72), terrain, tilt=tilt, walked=s)
            pts, edges = lower_nodes(a, b, terrain)
            return VGroup(box, W1.draw(a), W2.draw(b), draw_mesh(pts, edges, LOWER_C, 2, 0.07))

        walkers = always_redraw(walking)
        stages = VGroup(*[Text(w, font_size=20).set_color(GREY_A) for w in ("carrying", "ramp", "stairs")])
        for st, x in zip(stages, (-4.6, -0.3, 3.6)):
            st.move_to([x, 2.6, 0])
        self.play(FadeIn(ground_fill), ShowCreation(ground_line), FadeIn(walkers), FadeIn(stages[0]), go.animate.set_value(0.5), rate_func=linear, run_time=0.6)
        self.play(go.animate.set_value(2.0), rate_func=linear, run_time=max(self.time_to("on ramps"), 0.3))
        self.play(go.animate.set_value(4.3), FadeIn(stages[1]), rate_func=linear, run_time=max(self.time_to("on stairs") - 0.1, 0.8))
        self.play(go.animate.set_value(7.6), FadeIn(stages[2]), rate_func=linear, run_time=max(self.left() - 0.1, 0.8))

        ## Both use the same tool, the graph Laplacian. For each point, take its position
        ## minus the weighted average of its neighbours. Do that for the human points and
        ## for the matching robot points, and penalize the difference.
        freeze(walkers)
        self.play(FadeOut(VGroup(walkers, ground_line, ground_fill, stages)), run_time=0.5)
        name = Text("the graph Laplacian", font_size=36).to_edge(UP, buff=0.4)
        # The same arm-and-box close-up as in part 1, once for the person and once for a robot
        body = [np.array([-4.3, 2.75, 0]), np.array([-4.5, 0.9, 0]), np.array([-3.9, 2.45, 0])]
        hand_at = np.array([1.2, 0.1, 0])
        elbow, _ = two_link(body[2], hand_at, 2.95, 2.75, DOWN)
        arm = [body[2], interpolate(body[2], elbow, 0.5), elbow, interpolate(elbow, hand_at, 0.5), hand_at]
        box_pts = [np.array([x, 0.0, 0]) for x in (0.2, 2.0, 3.6, 5.2)] + [np.array([0.2, -1.6, 0]), np.array([2.8, -1.7, 0]), np.array([0.2, -3.2, 0]), np.array([4.6, -2.0, 0])]
        human_pts = body[:2] + arm + box_pts
        HAND = 6
        edges = mesh_edges(human_pts, 3.4)
        # The robot before any fixing: a smaller body, its arm points simply scaled down, so the hand misses the box
        shrink = 0.78
        anchor_pt = np.array([-4.4, -3.2, 0])
        robot_pts = [anchor_pt + (p - anchor_pt) * shrink for p in human_pts[:7]] + box_pts

        def panel(points, color, where):
            group = VGroup(
                Rectangle(width=5.6, height=3.7).set_fill(OBJ, 0.2).set_stroke(OBJ, 2).move_to([2.8, -1.7, 0]),
                VGroup(*[Line(points[i], points[j]).set_stroke(GREY_B, 1.5) for i, j in edges]),
                VGroup(*[Dot(p, radius=0.1).set_fill(color if k < 7 else OBJ, 1).set_stroke(BLACK, 1.5) for k, p in enumerate(points)]),
            )
            nb = neighbours(HAND, edges)
            avg = np.mean([points[j] for j in nb], axis=0)
            hollow = Circle(radius=0.13).set_stroke(WHITE, 3).set_fill(BLACK, 1).move_to(avg)
            delta = Arrow(avg, points[HAND], buff=0.06, thickness=4, max_tip_length_to_length_ratio=0.35).set_color(color)
            spokes = VGroup(*[DashedLine(points[j], avg, dash_length=0.07).set_stroke(GREY_A, 1.5) for j in nb])
            whole = VGroup(group, spokes, hollow, delta)
            whole.scale(0.6, about_point=ORIGIN).move_to(where)
            return whole, delta

        left_panel, d_h = panel(human_pts, LEAD, [-3.55, 0.55, 0])
        right_panel, d_r = panel(robot_pts, ROBOT, [3.55, 0.55, 0])
        tags = VGroup(Text("human points", font_size=22).set_color(LEAD).next_to(left_panel, UP, buff=0.15), Text("matching robot points", font_size=22).set_color(ROBOT).next_to(right_panel, UP, buff=0.15))
        self.play(FadeIn(name, shift=DOWN * 0.1), FadeIn(left_panel[0]), FadeIn(tags[0]), run_time=0.7)
        self.until("For each point")
        self.play(ShowCreation(left_panel[1]), FadeIn(left_panel[2]), run_time=0.6)
        self.until("weighted average")
        self.play(GrowArrow(left_panel[3]), run_time=0.6)
        self.until("matching robot points")
        self.play(FadeIn(right_panel[0]), FadeIn(tags[1]), run_time=0.5)
        self.play(ShowCreation(right_panel[1]), FadeIn(right_panel[2]), GrowArrow(right_panel[3]), run_time=0.7)
        base = np.array([-1.2, -3.1, 0])
        v_h = d_h.get_end() - d_h.get_start()
        v_r = d_r.get_end() - d_r.get_start()
        cmp_h = Arrow(base, base + v_h * 3.0, buff=0, thickness=4).set_color(LEAD)
        cmp_r = Arrow(base, base + v_r * 3.0, buff=0, thickness=4).set_color(ROBOT)
        diff = Arrow(base + v_h * 3.0, base + v_r * 3.0, buff=0, thickness=3, max_tip_length_to_length_ratio=0.3).set_color(PEN)
        diff_word = Text("penalize the difference", font_size=22).set_color(PEN).next_to(VGroup(cmp_h, cmp_r, diff), RIGHT, buff=0.4)
        self.until("penalize")
        self.play(TransformFromCopy(d_h, cmp_h), TransformFromCopy(d_r, cmp_r), run_time=0.7)
        self.play(GrowArrow(diff), FadeIn(diff_word), run_time=max(self.left() - 0.2, 0.5))

        ## Written out, the error for each structure is the weighted squared length of L
        ## times the robot points, minus L times the human points.
        error = Tex(r"E_g(q_t) = \big\lVert W_g^{1/2} \big( L_g V^{g}_{R}(q_t) - L_g V^{g}_{H} \big) \big\rVert^2, \quad g \in \{U, L\}",
                    isolate=[r"E_g(q_t) =", r"\big\lVert W_g^{1/2} \big(", r"L_g V^{g}_{R}(q_t)", r"- L_g V^{g}_{H}", r"\big) \big\rVert^2", r", \quad g \in \{U, L\}"], font_size=48)
        error.set_width(min(error.get_width(), 12.0)).move_to(UP * 1.2)
        notes = VGroup(
            Text("L V: each point minus the average of its neighbours", font_size=22).set_color(GREY_A),
            Text("W: weights on selected relations", font_size=22).set_color(GREY_A),
            Text("U: the upper mesh · L: the lower mesh", font_size=22).set_color(GREY_A),
        ).arrange(DOWN, buff=0.22).next_to(error, DOWN, buff=0.7)
        self.play(FadeOut(VGroup(left_panel, right_panel, tags, cmp_h, cmp_r, diff, diff_word)), run_time=0.5)
        self.play(FadeIn(error[r"E_g(q_t) ="]), run_time=0.4)
        self.until("weighted squared")
        self.play(FadeIn(error[r"\big\lVert W_g^{1/2} \big("]), FadeIn(error[r"\big) \big\rVert^2"]), FadeIn(notes[1]), run_time=0.6)
        self.until("L times the robot")
        self.play(FadeIn(error[r"L_g V^{g}_{R}(q_t)"]), FadeIn(notes[0]), run_time=0.6)
        self.until("minus L times")
        self.play(FadeIn(error[r"- L_g V^{g}_{H}"]), run_time=0.5)
        self.play(FadeIn(error[r", \quad g \in \{U, L\}"]), FadeIn(notes[2]), run_time=max(self.left() - 0.2, 0.5))

        ## Why two meshes, and not one for the whole body? Arms relate to the box; legs
        ## relate to the ground. One mesh would mix the two frames. An ablation later tests
        ## exactly this.
        self.play(FadeOut(VGroup(error, notes, name)), run_time=0.5)
        floor = Line([-6.6, G, 0], [6.6, G, 0]).set_stroke(GREY_C, 2)
        both = VGroup(floor, box.copy(), R1.draw(lm1, opacity=0.5), R2.draw(lm2, opacity=0.5))
        up_mesh = draw_mesh(up_pts, up_edges, UPPER_C, 2, 0.08)
        low_mesh = draw_mesh(low_pts, low_edges, LOWER_C, 2, 0.08)
        both.shift(LEFT * 2.2)
        up_mesh.shift(LEFT * 2.2)
        low_mesh.shift(LEFT * 2.2)
        up_tag = Text("arms → the box's frame", font_size=22).set_color(UPPER_C).move_to([-2.2, G + HR + 0.6, 0])
        low_tag = Text("legs → the world frame", font_size=22).set_color(LOWER_C).move_to([-2.2, G - 0.45, 0])
        merged = VGroup(*[Dot(radius=0.07).set_fill(GREY_B, 1).move_to(p) for p in np.random.default_rng(2).uniform([-0.9, -1.2, 0], [0.9, 1.2, 0], (9, 3)) * np.array([1, 1, 0])])
        merged_edges = VGroup(*[Line(merged[i].get_center(), merged[j].get_center()).set_stroke(GREY_B, 1.5) for i, j in mesh_edges([m.get_center() for m in merged], 1.6)])
        merged_icon = VGroup(merged_edges, merged).move_to([4.6, 0.6, 0])
        merged_tag = Text("one whole-body mesh", font_size=22).set_color(GREY_A).next_to(merged_icon, UP, buff=0.25)
        nope = cross_mark(PEN, 1.6, 8).move_to(merged_icon)
        later = Text("tested in an ablation later", font_size=20).set_color(GREY_A).next_to(merged_icon, DOWN, buff=0.35)
        self.play(FadeIn(both), run_time=0.5)
        self.until("Arms relate")
        self.play(FadeIn(up_mesh), FadeIn(up_tag), run_time=0.6)
        self.until("legs relate")
        self.play(FadeIn(low_mesh), FadeIn(low_tag), run_time=0.6)
        self.until("One mesh")
        self.play(FadeIn(merged_icon), FadeIn(merged_tag), run_time=0.6)
        self.play(ShowCreation(nope), run_time=0.4)
        self.until("An ablation")
        self.play(FadeIn(later, shift=UP * 0.1), run_time=max(self.left() - 0.2, 0.5))

        ## Notice what's missing: forces, friction and contact dynamics. Everything here is
        ## geometry.
        self.play(FadeOut(VGroup(both, up_mesh, low_mesh, up_tag, low_tag, merged_icon, merged_tag, nope, later)), run_time=0.5)
        force_icon = VGroup(Square(side_length=0.9).set_fill(OBJ, 0.3).set_stroke(OBJ, 2), Arrow(LEFT * 1.3, LEFT * 0.48, buff=0, thickness=4).set_color(WHITE), Tex("F", font_size=36).move_to(LEFT * 0.9 + UP * 0.35))
        rub = VGroup(Line(LEFT * 1.0, RIGHT * 1.0).set_stroke(GREY_B, 3), *[Line([x, 0, 0], [x - 0.15, -0.15, 0]).set_stroke(GREY_B, 2) for x in np.linspace(-0.9, 0.9, 9)],
                     Square(side_length=0.6).set_fill(GREY_D, 1).set_stroke(GREY_B, 2).move_to(UP * 0.3), Arrow(RIGHT * 0.3 + UP * 0.3, RIGHT * 1.2 + UP * 0.3, buff=0, thickness=3).set_color(WHITE))
        dyn = Tex(r"F = m\,a", font_size=48)
        items = VGroup()
        for icon, words in ((force_icon, "forces"), (rub, "friction"), (dyn, "contact dynamics")):
            icon.set_height(min(icon.get_height(), 1.1))
            items.add(VGroup(icon, Text(words, font_size=24).set_color(GREY_A)).arrange(DOWN, buff=0.35))
        items.arrange(RIGHT, buff=1.4).move_to(UP * 0.6)
        crosses = VGroup(*[cross_mark(PEN, 1.0, 7).move_to(it[0]) for it in items])
        only = Text("everything here is geometry", font_size=36).move_to(DOWN * 2.2)
        missing = Text("what's missing", font_size=28).set_color(GREY_A).to_edge(UP, buff=0.6)
        self.play(FadeIn(missing), run_time=0.4)
        for k, cue in enumerate(("forces", "friction", "contact dynamics")):
            self.until(cue)
            self.play(FadeIn(items[k], shift=UP * 0.1), ShowCreation(crosses[k]), run_time=0.5)
        self.until("Everything here")
        self.play(FadeIn(only, shift=UP * 0.15), run_time=max(self.left() - 0.2, 0.5))


class optimize(Narrated, InteractiveScene, Scene2D):
    def construct(self):
        ## Now put it all together. At each frame, both robots are updated jointly, by a
        ## small change, delta q, to the stacked joint angles.
        G = -1.6
        R1, R2 = Figure("robot", ROBOT, 2.2, 1), Figure("robot", ROBOT, 2.2, -1)
        nudge = ValueTracker(0.0)
        pair = always_redraw(lambda: pair_picture(R1, R2, [-3.3, G + 1.18, 0], (1.7, 0.68), G,
                                                  kw1=dict(lean=0.1 + 0.18 * nudge.get_value()), kw2=dict(lean=0.1 + 0.12 * nudge.get_value(), crouch=0.03 * nudge.get_value())))
        floor = Line([-6.0, G, 0], [-0.6, G, 0]).set_stroke(GREY_C, 2)
        q_col = VGroup(vector_cells(10, ROBOT, 0.85, 0.22), vector_cells(10, ROBOT, 0.4, 0.22)).arrange(DOWN, buff=0.1)
        dq_col = VGroup(vector_cells(10, WHITE, 0.15, 0.22), vector_cells(10, WHITE, 0.08, 0.22)).arrange(DOWN, buff=0.1)
        plus = Tex("+", font_size=48)
        stack = VGroup(q_col, plus, dq_col).arrange(RIGHT, buff=0.35).move_to([3.2, -0.6, 0])
        q_name = Tex(r"q_t", font_size=40).set_color(ROBOT).next_to(q_col, UP, buff=0.2)
        dq_name = Tex(r"\Delta q", font_size=40).next_to(dq_col, UP, buff=0.2)
        dq_def = Tex(r"\Delta q = (\Delta q^{1}, \Delta q^{2})", font_size=40).move_to([3.2, 3.0, 0])
        halves = VGroup(Text("robot 1", font_size=18).set_color(GREY_A).next_to(dq_col[0], RIGHT, buff=0.25), Text("robot 2", font_size=18).set_color(GREY_A).next_to(dq_col[1], RIGHT, buff=0.25))
        title = Text("both robots, updated together", font_size=28).move_to([-3.3, 2.2, 0])
        self.play(ShowCreation(floor), FadeIn(pair), FadeIn(title), run_time=0.7)
        self.until("At each frame")
        self.play(FadeIn(q_col), FadeIn(q_name), run_time=0.6)
        self.until("a small change")
        self.play(FadeIn(plus), FadeIn(dq_col, lag_ratio=0.03), FadeIn(dq_name), run_time=0.7)
        self.until("delta q")
        self.play(FadeIn(dq_def, shift=DOWN * 0.1), FadeIn(halves), run_time=0.6)
        self.play(nudge.animate.set_value(1.0), *[Indicate(c, color=WHITE, scale_factor=1.0) for c in dq_col[0][::3]], run_time=max(self.left() - 0.2, 0.8))

        ## The objective adds the upper and lower mesh terms, the hand term, a foot term, a
        ## term to stay near the GMR motion, a term to stay near the previous frame, and a
        ## penalty on a slack variable.
        freeze(pair)
        self.play(FadeOut(VGroup(pair, floor, title, q_col, dq_col, plus, q_name, dq_name, halves)), dq_def.animate.scale(0.75).to_corner(UR, buff=0.4), run_time=0.5)
        t1 = [r"\min_{\Delta q,\; s \ge 0}", r"\lambda_U E_U", r"+ \lambda_L E_L", r"+ E_{\mathrm{hand}}", r"+ E_{\mathrm{foot}}"]
        t2 = [r"+ \lambda_{\mathrm{nom}} \lVert q_t + \Delta q - \bar{q}_t \rVert_2^2", r"+ \lambda_{\mathrm{tmp}} \lVert q_t + \Delta q - q_{t-1} \rVert_2^2", r"+ \lambda_s \lVert s \rVert_2^2"]
        row1 = Tex(" ".join(t1), isolate=t1, font_size=44)
        row2 = Tex(" ".join(t2), isolate=t2, font_size=44)
        VGroup(row1, row2).arrange(DOWN, buff=1.1, aligned_edge=LEFT).move_to([0, 0.9, 0])
        row2.shift(RIGHT * 0.9)
        names1 = ("", "upper mesh", "lower mesh", "hands", "feet")
        names2 = ("stay near GMR", "stay near the last frame", "slack penalty")
        under = {}
        for row, terms, names in ((row1, t1, names1), (row2, t2, names2)):
            for term, nm in zip(terms, names):
                if nm:
                    under[term] = Text(nm, font_size=18).set_color(GREY_A).next_to(row[term], DOWN, buff=0.2)
        heading = Text("the objective", font_size=30).to_edge(UP, buff=0.45)
        self.play(FadeIn(heading), FadeIn(row1[t1[0]]), run_time=0.5)
        cues = [("upper and lower", [t1[1], t1[2]]), ("the hand term", [t1[3]]), ("a foot term", [t1[4]]), ("near the GMR", [t2[0]]), ("previous frame", [t2[1]]), ("a penalty", [t2[2]])]
        for cue, terms in cues:
            self.until(cue)
            anims = []
            for term in terms:
                row = row1 if term in t1 else row2
                anims += [FadeIn(row[term], shift=UP * 0.1), FadeIn(under[term])]
            self.play(*anims, run_time=0.5)
        self.play(LaggedStart(*[Indicate(row1[t], color=WHITE, scale_factor=1.06) for t in t1[1:]], *[Indicate(row2[t], color=WHITE, scale_factor=1.06) for t in t2], lag_ratio=0.15), run_time=max(self.left() - 0.2, 0.4))

        ## It's subject to constraints. Joint limits. A bound on how far each robot can move
        ## in one step. And distances to the box and the ground of at least minus a small
        ## epsilon, so there's almost no penetration.
        objective = VGroup(row1, row2, *under.values())
        self.play(objective.animate.scale(0.6).to_edge(UP, buff=0.35), FadeOut(heading), FadeOut(dq_def), run_time=0.6)
        st = Text("subject to", font_size=26).set_color(GREY_B).move_to([-5.2, 0.6, 0])
        cons = VGroup(
            Tex(r"q_{\min} \le q_t + \Delta q \le q_{\max}", font_size=40),
            Tex(r"\lVert \Delta q^{i} \rVert_2 \le \rho_i, \quad i \in \{1, 2\}", font_size=40),
            Tex(r"d_{\mathrm{obj/gnd}}(q_t + \Delta q) \ge -\epsilon", font_size=40),
        ).arrange(DOWN, buff=0.55, aligned_edge=LEFT).move_to([-1.6, -0.9, 0])
        cons_words = VGroup(Text("joint limits", font_size=20), Text("each robot moves only a little per step", font_size=20), Text("almost no penetration of box or ground", font_size=20))
        for c, w in zip(cons, cons_words):
            w.set_color(GREY_A).next_to(c, RIGHT, buff=0.5)
        dial = VGroup(Circle(radius=0.35).set_stroke(GREY_C, 1.5), AnnularSector(angle=2.6, start_angle=-0.3, inner_radius=0.15, outer_radius=0.35, fill_color=ROBOT, fill_opacity=0.3))
        dial.next_to(cons[0], LEFT, buff=0.5)
        reach = VGroup(Circle(radius=0.32).set_stroke(GREY_C, 1.5).set_fill(GREY_E, 0.4), Dot(radius=0.06).set_fill(ROBOT, 1), Arrow(ORIGIN, RIGHT * 0.3, buff=0, thickness=2).set_color(ROBOT)).next_to(cons[1], LEFT, buff=0.5)
        surf = VGroup(Rectangle(width=0.8, height=0.5).set_fill(OBJ, 0.3).set_stroke(OBJ, 2), Line(LEFT * 0.4, RIGHT * 0.4).set_stroke(PEN, 4).shift(UP * 0.2)).next_to(cons[2], LEFT, buff=0.5)
        self.play(FadeIn(st), run_time=0.4)
        for k, cue in enumerate(("Joint limits", "A bound", "distances to the box")):
            self.until(cue)
            self.play(FadeIn(cons[k], shift=RIGHT * 0.1), FadeIn(cons_words[k]), FadeIn((dial, reach, surf)[k]), run_time=0.6)
        eps = Text("ε: a small tolerance", font_size=20).set_color(GREY_A).next_to(cons_words[2], DOWN, buff=0.2).align_to(cons_words[2], LEFT)
        self.until("epsilon")
        self.play(FadeIn(eps), Indicate(cons[2], color=WHITE, scale_factor=1.03), run_time=max(self.left() - 0.2, 0.6))

        ## And the distance between the two robots, plus the slack, must be at least a
        ## margin, m. The slack lets that constraint bend when it can't be met, at a cost.
        self.play(FadeOut(VGroup(cons_words, dial, reach, surf, eps)), VGroup(st, cons).animate.scale(0.6).to_corner(UL, buff=0.4).shift(DOWN * 1.5), run_time=0.6)
        sep = Tex(r"d_{12}(q_t + \Delta q) + s \ge m", font_size=46).move_to([2.6, 0.5, 0])
        Gd = -3.1
        D1, D2 = Figure("robot", ROBOT, 2.2, 1), Figure("robot", ROBOT, 2.2, -1)
        squeeze = ValueTracker(0.0)
        margin = 2.4
        base_x = -2.4

        def apart():
            gap = 2.7 - 1.0 * squeeze.get_value()
            x1, x2 = base_x - gap / 2, base_x + gap / 2
            a = D1.pose_at(x1, Gd, hands=(np.array([x1 + 0.45, Gd + 1.15, 0]), np.array([x1 + 0.48, Gd + 1.24, 0])))
            b = D2.pose_at(x2, Gd, hands=(np.array([x2 - 0.45, Gd + 1.15, 0]), np.array([x2 - 0.48, Gd + 1.24, 0])))
            y = Gd + 2.55
            d_bar = VGroup(Line([x1, y, 0], [x2, y, 0]).set_stroke(WHITE, 3), Tex("d_{12}", font_size=30).move_to([base_x, y + 0.3, 0]))
            m_line = DashedLine([base_x - margin / 2, y - 0.35, 0], [base_x + margin / 2, y - 0.35, 0], dash_length=0.08).set_stroke(GREY_A, 2)
            m_word = Tex("m", font_size=30).set_color(GREY_A).next_to(m_line, LEFT, buff=0.12)
            short = max(margin - gap, 0)
            slack = Line([x2, y, 0], [x2 + short, y, 0]).set_stroke(PEN, 6)
            return VGroup(D1.draw(a), D2.draw(b), d_bar, m_line, m_word, slack)

        scene_d = always_redraw(apart)
        floor_d = Line([-6.4, Gd, 0], [1.0, Gd, 0]).set_stroke(GREY_C, 2)
        cost_frame = Rectangle(width=3.2, height=0.32).set_stroke(GREY_C, 1.5).move_to([3.4, -1.9, 0])
        cost = always_redraw(lambda: Rectangle(width=max(3.2 * min(max(margin - (2.7 - squeeze.get_value()), 0) / 0.3, 1) ** 2, 0.01), height=0.32).set_stroke(width=0).set_fill(PEN, 0.85).move_to(cost_frame.get_left(), aligned_edge=LEFT))
        cost_tex = Tex(r"\lambda_s \lVert s \rVert_2^2", font_size=36).set_color(PEN).next_to(cost_frame, UP, buff=0.2)
        s_word = Text("s: slack, the shortfall", font_size=20).set_color(PEN).next_to(sep, DOWN, buff=0.35)
        self.play(ShowCreation(floor_d), FadeIn(scene_d), run_time=0.6)
        self.until("plus the slack")
        self.play(FadeIn(sep, shift=UP * 0.1), run_time=0.6)
        self.until("bend")
        self.play(FadeIn(s_word), FadeIn(cost_frame), FadeIn(cost), FadeIn(cost_tex), run_time=0.4)
        self.play(squeeze.animate.set_value(0.55), run_time=max(self.time_to("at a cost") - 0.1, 0.8))
        self.play(squeeze.animate.set_value(0.6), Indicate(cost_tex, color=PEN), run_time=max(self.left() - 0.2, 0.5))

        ## The geometric terms are linearized around the current pose, and the problem is
        ## solved frame by frame, each frame warm-started from the last.
        for m in (scene_d, cost):
            m.clear_updaters()
        self.play(FadeOut(VGroup(scene_d, floor_d, cost_frame, cost, cost_tex, s_word, sep, st, cons, objective)), run_time=0.5)
        axes = Axes(x_range=(0, 4, 1), y_range=(0, 3, 1), width=5.0, height=3.2, axis_config=dict(include_tip=False, stroke_color=GREY_C, include_ticks=False)).move_to([-3.4, -0.2, 0])
        fn = lambda x: 0.35 * (x - 2.6) ** 2 + 0.5 + 0.15 * np.sin(2.5 * x)
        curve = axes.get_graph(fn, x_range=(0.1, 3.9, 0.02)).set_stroke(UPPER_C, 3)
        x0 = 1.2
        slope = (fn(x0 + 1e-3) - fn(x0 - 1e-3)) / 2e-3
        tangent = Line(axes.c2p(x0 - 0.55, fn(x0) - 0.55 * slope), axes.c2p(x0 + 0.55, fn(x0) + 0.55 * slope)).set_stroke(WHITE, 3)
        here = Dot(axes.c2p(x0, fn(x0)), radius=0.09).set_fill(ROBOT, 1)
        lin_word = Text("linearized around the current pose", font_size=22).set_color(GREY_A).next_to(axes, UP, buff=0.3)
        here_word = Text("current pose", font_size=18).set_color(ROBOT).next_to(here, RIGHT, buff=0.25)
        frames = VGroup(*[RoundedRectangle(width=0.9, height=1.1, corner_radius=0.08).set_stroke(GREY_B, 1.5) for _ in range(6)]).arrange(RIGHT, buff=0.35).move_to([3.4, 0.4, 0])
        hops = VGroup(*[CurvedArrow(frames[i].get_bottom() + RIGHT * 0.15, frames[i + 1].get_bottom() + LEFT * 0.15, angle=PI / 2).set_color(ROBOT) for i in range(5)])
        hop_word = Text("each frame starts from the last answer", font_size=20).set_color(GREY_A).next_to(hops, DOWN, buff=0.25)
        ticks = VGroup(*[Text(f"t{'' if i == 0 else '+' + str(i)}", font_size=16).set_color(GREY_B).move_to(f) for i, f in enumerate(frames)])
        self.play(FadeIn(axes), ShowCreation(curve), run_time=0.7)
        self.until("linearized")
        self.play(FadeIn(here, scale=0.5), FadeIn(here_word), GrowFromCenter(tangent), FadeIn(lin_word), run_time=0.8)
        self.until("frame by frame")
        self.play(LaggedStart(*[FadeIn(f) for f in frames], lag_ratio=0.12), FadeIn(ticks, lag_ratio=0.12), run_time=0.8)
        self.until("warm-started")
        self.play(LaggedStart(*[ShowCreation(h) for h in hops], lag_ratio=0.25), FadeIn(hop_word), run_time=max(self.left() - 0.2, 0.9))

        ## The key word is stacked. The anchors, the meshes and the separation all act on
        ## both robots in one problem, rather than in two problems solved apart.
        self.play(FadeOut(VGroup(axes, curve, tangent, here, here_word, lin_word, frames, hops, hop_word, ticks)), run_time=0.5)
        stacked = Text("stacked", font_size=56).set_color(ROBOT).to_edge(UP, buff=0.5)
        apart_boxes = VGroup(
            VGroup(RoundedRectangle(width=3.4, height=1.6, corner_radius=0.15).set_stroke(GREY_B, 2), Text("problem for robot 1", font_size=22)),
            VGroup(RoundedRectangle(width=3.4, height=1.6, corner_radius=0.15).set_stroke(GREY_B, 2), Text("problem for robot 2", font_size=22)),
        )
        for b in apart_boxes:
            b[1].move_to(b[0])
        apart_boxes.arrange(RIGHT, buff=1.4).move_to(DOWN * 0.3)
        one = VGroup(RoundedRectangle(width=8.4, height=3.4, corner_radius=0.2).set_stroke(ROBOT, 3).set_fill(ROBOT, 0.08), Text("one problem: both robots", font_size=28).set_color(ROBOT))
        one.move_to(DOWN * 0.3)
        one[1].move_to(one[0].get_top() + DOWN * 0.45)
        inside = VGroup(card("anchors", LEAD, 22), card("meshes", UPPER_C, 22), card("separation", WHITE, 22)).arrange(RIGHT, buff=0.4).move_to(one[0].get_center() + UP * 0.05)
        vec = VGroup(vector_cells(6, ROBOT, 0.85, 0.16), vector_cells(6, ROBOT, 0.4, 0.16)).arrange(RIGHT, buff=0.05)
        for col in vec:
            col.arrange(RIGHT, buff=0.03)
        vec.arrange(RIGHT, buff=0.08).move_to(one[0].get_center() + DOWN * 1.0)
        acts = VGroup(*[Arrow(c.get_bottom(), vec.get_top(), buff=0.08, thickness=2).set_color(GREY_B) for c in inside])
        self.play(Write(stacked), run_time=0.7)
        self.play(FadeIn(apart_boxes[0]), FadeIn(apart_boxes[1]), run_time=0.5)
        self.until("The anchors")
        self.play(ReplacementTransform(VGroup(apart_boxes[0][0], apart_boxes[1][0]), one[0]), FadeOut(VGroup(apart_boxes[0][1], apart_boxes[1][1])), FadeIn(one[1]), run_time=0.9)
        self.play(LaggedStart(*[FadeIn(c, shift=DOWN * 0.1) for c in inside], lag_ratio=0.25), FadeIn(vec), run_time=0.8)
        self.play(LaggedStart(*[GrowArrow(a) for a in acts], lag_ratio=0.2), run_time=0.6)
        crossed = Text("not two problems solved apart", font_size=22).set_color(GREY_A).next_to(one, DOWN, buff=0.35)
        self.until("rather than")
        self.play(FadeIn(crossed), run_time=max(self.left() - 0.2, 0.5))


class metrics(Narrated, InteractiveScene, Scene2D):
    def construct(self):
        ## How do you measure cooperative retargeting? The paper uses three groups of
        ## metrics.
        heads = VGroup(card("interaction", LEAD, 26, width=3.0, height=0.7), card("clearance", PEN, 26, width=3.0, height=0.7), card("support", LOWER_C, 26, width=3.0, height=0.7))
        heads.arrange(RIGHT, buff=0.5).to_edge(UP, buff=0.5)
        question = Text("How do you measure cooperative retargeting?", font_size=34).move_to(UP * 0.4)
        self.play(FadeIn(question, shift=UP * 0.1), run_time=0.7)
        self.until("three groups")
        self.play(LaggedStart(*[FadeIn(h, shift=DOWN * 0.15) for h in heads], lag_ratio=0.25), run_time=max(self.left() - 0.2, 0.9))

        def focus(k):
            return card_focus(heads, k)

        ## Contact preservation. When a human hand is within ten centimetres of the box,
        ## while the box moves faster than three centimetres a second, that hand counts as
        ## in contact. The robot's hand must then be within two centimetres of the surface.
        M = 9.0  # screen units per metre, in this picture
        self.play(FadeOut(question), *focus(0), run_time=0.5)
        name = Text("contact preservation", font_size=30).next_to(heads, DOWN, buff=0.4)
        hb = Rectangle(width=2.4, height=2.6).set_fill(OBJ, 0.25).set_stroke(OBJ, 3).move_to([-2.4, -1.3, 0])
        band = Rectangle(width=0.10 * M, height=2.6).set_fill(LEAD, 0.18).set_stroke(LEAD, 1.5).next_to(hb, LEFT, buff=0)
        band_word = Text("within 0.10 m", font_size=20).set_color(LEAD).next_to(band, UP, buff=0.12)
        h_hand = Dot(band.get_center() + LEFT * 0.15 + DOWN * 0.3, radius=0.13).set_fill(LEAD, 1)
        speed = VGroup(Arrow(hb.get_top() + UP * 0.25 + LEFT * 0.6, hb.get_top() + UP * 0.25 + RIGHT * 0.9, buff=0, thickness=3).set_color(OBJ), Text("box faster than 0.03 m/s", font_size=20).set_color(OBJ))
        speed[1].next_to(speed[0], UP, buff=0.1)
        counts = Text("this hand counts as in contact", font_size=22).set_color(LEAD).next_to(hb, DOWN, buff=0.25)
        rb = Rectangle(width=2.4, height=2.6).set_fill(OBJ, 0.25).set_stroke(OBJ, 3).move_to([4.6, -1.3, 0])
        rband = Rectangle(width=0.02 * M, height=2.6).set_fill(ROBOT, 0.35).set_stroke(ROBOT, 1.5).next_to(rb, LEFT, buff=0)
        rband_word = Text("within 0.02 m", font_size=20).set_color(ROBOT).next_to(rband, UP, buff=0.12)
        r_hand = Square(side_length=0.2).set_fill(ROBOT, 1).set_stroke(BLACK, 1).move_to(rband.get_center() + DOWN * 0.3)
        keep = VGroup(Text("the robot's hand must stay", font_size=22).set_color(ROBOT), check_mark(GOOD, 0.3, 6)).arrange(RIGHT, buff=0.2).next_to(rb, DOWN, buff=0.25)
        h_tag = Text("human", font_size=22).set_color(LEAD).next_to(band, LEFT, buff=0.4)
        r_tag = Text("robot", font_size=22).set_color(ROBOT).next_to(rband, LEFT, buff=0.4)
        self.play(FadeIn(name), FadeIn(hb), FadeIn(h_tag), run_time=0.5)
        self.until("within ten")
        self.play(FadeIn(band), FadeIn(band_word), FadeIn(h_hand, scale=0.5), run_time=0.6)
        self.until("while the box")
        self.play(GrowArrow(speed[0]), FadeIn(speed[1]), VGroup(hb, band, h_hand).animate.shift(RIGHT * 0.25), run_time=0.8)
        self.until("counts as")
        self.play(FadeIn(counts), run_time=0.5)
        self.until("The robot's hand")
        self.play(FadeIn(rb), FadeIn(rband), FadeIn(rband_word), FadeIn(r_tag), run_time=0.6)
        self.play(FadeIn(r_hand, scale=0.5), run_time=0.4)
        self.play(FadeIn(keep), run_time=max(self.left() - 0.2, 0.5))

        ## Clearance. Penetration duration is the fraction of frames where a robot goes
        ## inside the box or the ground. Penetration depth is how deep it goes, at worst.
        self.play(FadeOut(VGroup(name, hb, band, band_word, h_hand, speed, counts, rb, rband, rband_word, r_hand, keep, h_tag, r_tag)), *focus(1), run_time=0.5)
        rng = np.random.default_rng(8)
        bad = rng.random(30) < 0.3
        cells_row = VGroup(*[Square(side_length=0.3).set_stroke(GREY_C, 1).set_fill(PEN if b else GREY_E, 0.9 if b else 0.6) for b in bad]).arrange(RIGHT, buff=0.06).move_to([0, 0.4, 0])
        dur_word = Text("penetration duration: the fraction of frames that penetrate", font_size=22).next_to(cells_row, UP, buff=0.35)
        frames_word = Text("frames", font_size=18).set_color(GREY_B).next_to(cells_row, DOWN, buff=0.12)
        depth_box = Rectangle(width=3.0, height=1.4).set_fill(OBJ, 0.25).set_stroke(OBJ, 3).move_to([1.2, -2.3, 0])
        sunk = Square(side_length=0.26).set_fill(GREY_B, 1).set_stroke(BLACK, 1).move_to(depth_box.get_left() + RIGHT * 0.45)
        gauge = VGroup(Line(depth_box.get_left() + UP * 0.35, depth_box.get_left() + UP * 0.35 + RIGHT * 0.58), Line(depth_box.get_left() + UP * 0.25, depth_box.get_left() + UP * 0.45),
                       Line(depth_box.get_left() + UP * 0.25 + RIGHT * 0.58, depth_box.get_left() + UP * 0.45 + RIGHT * 0.58)).set_stroke(PEN, 3)
        depth_word = Text("penetration depth: how deep, at worst", font_size=22).next_to(depth_box, LEFT, buff=0.5)
        self.until("Penetration duration")
        self.play(FadeIn(dur_word), FadeIn(cells_row, lag_ratio=0.03), FadeIn(frames_word), run_time=0.9)
        self.until("inside the box")
        self.play(LaggedStart(*[Indicate(c, color=PEN, scale_factor=1.2) for c, b in zip(cells_row, bad) if b], lag_ratio=0.1), run_time=1.0)
        self.until("Penetration depth")
        self.play(FadeIn(depth_box), FadeIn(sunk), run_time=0.5)
        self.play(ShowCreation(gauge), FadeIn(depth_word), run_time=max(self.left() - 0.2, 0.6))

        ## Support. Frames where the human's toe barely moves, under one centimetre a
        ## second, are support frames. Sliding duration is the fraction of those where the
        ## robot's toe moves anyway. And there's the fastest toe slide.
        self.play(FadeOut(VGroup(cells_row, dur_word, frames_word, depth_box, sunk, gauge, depth_word)), *focus(2), run_time=0.5)
        axes_h = Axes(x_range=(0, 10, 1), y_range=(0, 1, 0.5), width=10.5, height=1.5, axis_config=dict(include_tip=False, stroke_color=GREY_C, include_ticks=False)).move_to([0.3, 0.6, 0])
        axes_r = Axes(x_range=(0, 10, 1), y_range=(0, 1, 0.5), width=10.5, height=1.5, axis_config=dict(include_tip=False, stroke_color=GREY_C, include_ticks=False)).move_to([0.3, -2.0, 0])
        human_speed = lambda t: 0.75 * max(np.sin(1.25 * t), 0) ** 2 + 0.02
        robot_speed = lambda t: 0.75 * max(np.sin(1.25 * t), 0) ** 2 + (0.35 * np.exp(-((t - 2.6) ** 2) / 0.05) + 0.6 * np.exp(-((t - 7.6) ** 2) / 0.03)) + 0.02
        h_curve = axes_h.get_graph(human_speed, x_range=(0, 10, 0.02)).set_stroke(LEAD, 3)
        r_curve = axes_r.get_graph(robot_speed, x_range=(0, 10, 0.02)).set_stroke(ROBOT, 3)
        thresh = DashedLine(axes_h.c2p(0, 0.08), axes_h.c2p(10, 0.08), dash_length=0.08).set_stroke(WHITE, 1.5)
        thresh_word = Text("under 0.01 m/s", font_size=18).set_color(WHITE).next_to(thresh, RIGHT, buff=0.1)
        h_word = Text("human toe speed", font_size=20).set_color(LEAD).next_to(axes_h, UP, buff=0.1).align_to(axes_h, LEFT)
        r_word = Text("robot toe speed", font_size=20).set_color(ROBOT).next_to(axes_r, UP, buff=0.1).align_to(axes_r, LEFT)
        spans = []
        t_grid = np.linspace(0, 10, 501)
        still = [human_speed(t) < 0.08 for t in t_grid]
        k = 0
        while k < len(t_grid):
            if still[k]:
                j = k
                while j < len(t_grid) and still[j]:
                    j += 1
                spans.append((t_grid[k], t_grid[j - 1]))
                k = j
            else:
                k += 1
        shades = VGroup(*[Rectangle(width=axes_h.c2p(b, 0)[0] - axes_h.c2p(a, 0)[0], height=4.2).set_stroke(width=0).set_fill(WHITE, 0.07).move_to([(axes_h.c2p(a, 0)[0] + axes_h.c2p(b, 0)[0]) / 2, -0.7, 0]) for a, b in spans if b - a > 0.1])
        support_word = Text("support frames", font_size=18).set_color(GREY_A).next_to(shades[0], DOWN, buff=0.05).shift(UP * 0.1)
        slips = VGroup(*[ring(axes_r.c2p(t, robot_speed(t)), PEN, 0.2, 3) for t in (2.6, 7.6)])
        slip_word = Text("sliding duration: the fraction of support frames where the robot's toe moves", font_size=20).set_color(PEN).to_edge(DOWN, buff=0.25)
        peak = VGroup(Arrow(axes_r.c2p(8.6, 0.95), axes_r.c2p(7.75, robot_speed(7.6)), buff=0.08, thickness=2).set_color(WHITE), Text("fastest toe slide", font_size=18).next_to(axes_r.c2p(8.6, 0.95), RIGHT, buff=0.08))
        self.until("Frames where")
        self.play(FadeIn(axes_h), ShowCreation(h_curve), FadeIn(h_word), run_time=0.8)
        self.until("under one")
        self.play(ShowCreation(thresh), FadeIn(thresh_word), run_time=0.5)
        self.until("are support frames")
        self.play(FadeIn(shades), FadeIn(support_word), run_time=0.5)
        self.until("Sliding duration")
        self.play(FadeIn(axes_r), ShowCreation(r_curve), FadeIn(r_word), run_time=0.8)
        self.until("moves anyway")
        self.play(ShowCreation(slips), FadeIn(slip_word), run_time=0.6)
        self.until("fastest")
        self.play(GrowArrow(peak[0]), FadeIn(peak[1]), run_time=max(self.left() - 0.2, 0.5))

        ## Plus the success rate: the percentage of sequences that produce a complete, valid
        ## trajectory.
        output = card("output", GREY_A, 26, width=3.0, height=0.7)
        row = VGroup(*[h.copy() for h in heads], output).arrange(RIGHT, buff=0.25).to_edge(UP, buff=0.5)
        self.play(FadeOut(VGroup(axes_h, axes_r, h_curve, r_curve, thresh, thresh_word, h_word, r_word, shades, support_word, slips, slip_word, peak)), *focus(-1), run_time=0.5)
        self.play(*[h.animate.move_to(r) for h, r in zip(heads, row)], run_time=0.4)
        succ = VGroup(Text("success rate (%)", font_size=34), Text("sequences that give a complete, valid trajectory", font_size=22).set_color(GREY_A)).arrange(DOWN, buff=0.25).move_to(DOWN * 0.2)
        self.play(FadeIn(output, shift=DOWN * 0.15), run_time=0.5)
        self.play(FadeIn(succ, shift=UP * 0.1), run_time=max(self.left() - 0.2, 0.6))


class results(Narrated, InteractiveScene, Scene2D):
    def construct(self):
        ## On all two hundred and twenty sequences, retargeted to two AgiBot A3 humanoids,
        ## here's the comparison.
        header = VGroup(Text("all 220 CoCarry sequences", font_size=30), Tex(r"\rightarrow", font_size=40), Text("two AgiBot A3 humanoids", font_size=30)).arrange(RIGHT, buff=0.3).to_edge(UP, buff=0.4)
        legend = method_legend().next_to(header, DOWN, buff=0.35)
        G = -3.0
        R1, R2 = Figure("robot", ROBOT, 2.6, 1), Figure("robot", ROBOT, 2.6, -1)
        trot = ValueTracker(0.0)
        a3 = always_redraw(lambda: pair_picture(R1, R2, [-1.2 + trot.get_value(), G + 1.39, 0], (2.1, 0.85), G, walked=trot.get_value()))
        floor = Line([-6.4, G, 0], [6.4, G, 0]).set_stroke(GREY_C, 2)
        self.play(FadeIn(header[0], shift=DOWN * 0.1), ShowCreation(floor), run_time=0.6)
        self.until("two AgiBot")
        self.play(FadeIn(header[1:]), FadeIn(a3), trot.animate.set_value(0.6), rate_func=linear, run_time=0.9)
        self.until("comparison")
        self.play(FadeIn(legend, shift=UP * 0.1), trot.animate.set_value(1.4), rate_func=linear, run_time=max(self.left() - 0.2, 0.6))

        ## Contact preservation: GMR, zero point seven six. OmniRetarget, zero point nine
        ## nine one. The full method, zero point nine nine nine five.
        freeze(a3)
        self.play(FadeOut(VGroup(a3, floor)), run_time=0.4)
        contact = method_chart((0.7633, 0.9910, 0.9995), 1.0, "contact preservation ↑ (higher is better)", width=7.0).move_to([0.8, 0.0, 0])
        self.play(FadeIn(contact[0]), *[FadeIn(VGroup(r.frame, r.label)) for r in contact[1]], run_time=0.5)
        for k, cue in enumerate(("GMR", "OmniRetarget", "The full method")):
            self.until(cue)
            self.play(*grow_rows(contact[1], [contact[1][k]]), run_time=0.6)
        self.play(Indicate(contact[1][2].number, color=ROBOT, scale_factor=1.2), run_time=max(self.left() - 0.2, 0.5))

        ## Penetration duration: GMR, point five eight. OmniRetarget, point six six. The
        ## method, point one nine. That's sixty-seven and seventy-one percent less. The
        ## deepest penetration falls to four and a half centimetres.
        self.play(FadeOut(contact), run_time=0.4)
        duration = method_chart((0.5840, 0.6640, 0.1925), 0.7, "penetration duration ↓ (lower is better)", width=6.0, height=0.42).move_to([0.2, 1.1, 0])
        depth = method_chart((0.1055, 0.0505, 0.0451), 0.12, "penetration max. depth (m) ↓", width=6.0, height=0.42).move_to([0.2, -2.0, 0])
        self.play(FadeIn(duration[0]), *[FadeIn(VGroup(r.frame, r.label)) for r in duration[1]], run_time=0.5)
        for k, cue in enumerate(("GMR", "OmniRetarget", "The method")):
            self.until(cue)
            self.play(*grow_rows(duration[1], [duration[1][k]]), run_time=0.6)
        less = VGroup(Text("−67.0% vs GMR", font_size=22), Text("−71.0% vs OmniRetarget", font_size=22)).set_color(ROBOT).arrange(DOWN, buff=0.12, aligned_edge=LEFT)
        less.next_to(duration[1][2].frame, RIGHT, buff=0.3)
        self.until("sixty-seven")
        self.play(FadeIn(less[0], shift=LEFT * 0.1), run_time=0.5)
        self.play(FadeIn(less[1], shift=LEFT * 0.1), run_time=0.5)
        self.until("The deepest")
        self.play(FadeIn(depth[0]), *[FadeIn(VGroup(r.frame, r.label)) for r in depth[1]], run_time=0.4)
        self.play(LaggedStart(*grow_rows(depth[1]), lag_ratio=0.3), run_time=max(self.time_to("four and a half") + 0.4, 0.9))
        cm = Text("about 4.5 cm", font_size=22).set_color(ROBOT).next_to(depth[1][2].number, RIGHT, buff=0.4)
        self.play(FadeIn(cm), run_time=max(self.left() - 0.2, 0.4))

        ## Sliding is subtler. GMR has the lowest sliding duration, point one five, against
        ## point one nine for the method. But GMR loses contact and penetrates more, and its
        ## fastest toe slide is the worst.
        self.play(FadeOut(VGroup(duration, depth, less, cm)), run_time=0.4)
        sliding = method_chart((0.1458, 0.2047, 0.1913), 0.25, "sliding duration ↓", width=6.0, height=0.42).move_to([0.2, 1.1, 0])
        toe = method_chart((0.2978, 0.1504, 0.0827), 0.35, "max. toe sliding velocity (m/s) ↓", width=6.0, height=0.42).move_to([0.2, -2.0, 0])
        self.play(FadeIn(sliding[0]), *[FadeIn(VGroup(r.frame, r.label)) for r in sliding[1]], run_time=0.5)
        self.until("GMR has")
        self.play(*grow_rows(sliding[1], [sliding[1][0]]), run_time=0.6)
        lowest = Text("lowest", font_size=22).set_color(GMR_C).next_to(sliding[1][0].number, RIGHT, buff=0.4)
        self.play(FadeIn(lowest), run_time=0.3)
        self.until("against point one nine")
        self.play(*grow_rows(sliding[1], sliding[1][1:]), run_time=0.7)
        reminder = Text("but GMR: contact 0.7633 · penetration duration 0.5840", font_size=22).set_color(GMR_C).move_to([0.6, -0.45, 0])
        self.until("But GMR")
        self.play(FadeIn(reminder, shift=DOWN * 0.1), run_time=0.5)
        self.until("fastest toe slide")
        self.play(FadeIn(toe[0]), *[FadeIn(VGroup(r.frame, r.label)) for r in toe[1]], run_time=0.4)
        self.play(LaggedStart(*grow_rows(toe[1]), lag_ratio=0.25), run_time=0.8)
        worst = Text("worst", font_size=22).set_color(GMR_C).next_to(toe[1][0].number, RIGHT, buff=0.4)
        self.play(FadeIn(worst), run_time=max(self.left() - 0.2, 0.3))

        ## Feet that don't slide don't make a valid carry if the hands are inside the box.
        self.play(FadeOut(VGroup(sliding, toe, lowest, worst, reminder)), run_time=0.4)
        G = -2.8
        g1, g2 = Figure("robot", GMR_C, 2.7, 1), Figure("robot", GMR_C, 2.7, -1)
        bc = np.array([0, G + 1.45, 0])
        crate = box_side(2.2, 0.9).move_to(bc)
        a = g1.holding(bc + LEFT * 0.7, G)
        b = g2.holding(bc + RIGHT * 0.7, G)
        floor = Line([-6, G, 0], [6, G, 0]).set_stroke(GREY_C, 2)
        soles = VGroup(*[Line([lm["ankle_" + t][0] - 0.15, G - 0.08, 0], [lm["toe_" + t][0] + 0.05 * np.sign(lm["toe_" + t][0] - lm["ankle_" + t][0]), G - 0.08, 0]).set_stroke(GOOD, 6) for lm in (a, b) for t in "nf"])
        inside = VGroup(ring((a["hand_n"] + a["hand_f"]) / 2, PEN, 0.3), ring((b["hand_n"] + b["hand_f"]) / 2, PEN, 0.3))
        tag = Text("GMR's output", font_size=26).set_color(GMR_C).move_to([-4.3, 0.6, 0])
        feet_ok = VGroup(Text("feet planted", font_size=24).set_color(GOOD), check_mark(GOOD, 0.3, 6)).arrange(RIGHT, buff=0.2).move_to([-3.8, G - 0.55, 0])
        hands_bad = VGroup(Text("hands inside the box", font_size=24).set_color(PEN), cross_mark(PEN, 0.3, 6)).arrange(RIGHT, buff=0.2).move_to([0, G + 3.3, 0])
        self.play(ShowCreation(floor), FadeIn(crate), FadeIn(g1.draw(a)), FadeIn(g2.draw(b)), FadeIn(tag), run_time=0.6)
        self.until("don't slide")
        self.play(ShowCreation(soles), FadeIn(feet_ok), run_time=0.6)
        self.until("hands are inside")
        self.play(ShowCreation(inside), FadeIn(hands_bad), run_time=max(self.left() - 0.2, 0.5))

        ## Success: the method and GMR produce valid output for all two hundred and twenty
        ## sequences. OmniRetarget does for about ninety-eight percent.
        self.play(*[FadeOut(m) for m in self.mobjects], run_time=0.4)
        success = method_chart((100.0, 97.73, 100.0), 100.0, "success rate (%) ↑", width=7.0, fmt="{:.2f}", unit="%").move_to([0.6, 0.2, 0])
        self.play(FadeIn(success[0]), *[FadeIn(VGroup(r.frame, r.label)) for r in success[1]], run_time=0.5)
        self.until("the method and GMR")
        self.play(*grow_rows(success[1], [success[1][0], success[1][2]]), run_time=0.8)
        all220 = Text("all 220 sequences", font_size=22).set_color(GREY_A).next_to(success, DOWN, buff=0.4)
        self.play(FadeIn(all220), run_time=0.4)
        self.until("OmniRetarget does")
        self.play(*grow_rows(success[1], [success[1][1]]), run_time=max(self.left() - 0.2, 0.6))

        ## The gains hold across conditions. Contact loss stays under one in a thousand in
        ## every task family, while GMR loses ten to twenty-nine percent. And penetration
        ## stays lower for every box shape.
        self.play(FadeOut(VGroup(success, all220)), run_time=0.4)
        heading = Text("across conditions (after the paper's Figure 4)", font_size=26).to_edge(UP, buff=0.35)
        families = ("pickup /\nheight", "route /\norientation", "terrain /\nsupport", "interaction\ntransition", "height\ntransition")
        gmr_loss = (0.25, 0.28, 0.2911, 0.1002, 0.22)
        omni_loss = (0.004, 0.003, 0.0366, 0.003, 0.004)
        ours_loss = (0.0008,) * 5

        def grouped(values_by_method, top, height, x0, width, names):
            group = VGroup()
            gw = width / len(names)
            base = Line([x0, 0, 0], [x0 + width, 0, 0]).set_stroke(GREY_C, 2)
            group.add(base)
            bars = VGroup()
            labels = VGroup()
            for j, name in enumerate(names):
                cx = x0 + gw * (j + 0.5)
                for i, (vals, (_, color)) in enumerate(zip(values_by_method, METHODS)):
                    h = max(height * vals[j] / top, 0.02)
                    bars.add(Rectangle(width=gw * 0.22, height=h).set_stroke(width=0).set_fill(color, 0.9).move_to([cx + (i - 1) * gw * 0.25, h / 2, 0]))
                lines = VGroup(*[Text(l, font_size=15).set_color(GREY_A) for l in name.split("\n")]).arrange(DOWN, buff=0.04)
                labels.add(lines.move_to([cx, -0.35, 0]))
            group.add(bars, labels)
            group.bars, group.labels = bars, labels
            return group

        left = grouped((gmr_loss, omni_loss, ours_loss), 0.3, 2.6, -6.4, 6.0, families).shift(DOWN * 1.2)
        left_title = Text("contact loss by task family ↓", font_size=22).next_to(left, UP, buff=0.25).align_to(left, LEFT).shift(UP * 0.1)
        legend = method_legend(18).next_to(heading, DOWN, buff=0.25)
        notes_l = VGroup(Text("this method: under 0.001 everywhere", font_size=18).set_color(ROBOT), Text("GMR: 0.1002 to 0.2911", font_size=18).set_color(GMR_C),
                         Text("OmniRetarget: up to 0.0366 (terrain / support)", font_size=18).set_color(OMNI_C)).arrange(DOWN, buff=0.08, aligned_edge=LEFT)
        notes_l.next_to(left, DOWN, buff=0.7).align_to(left, LEFT)
        shapes = ("small", "medium", "large", "long", "flat")
        right = grouped(((0.62, 0.55, 0.6, 0.53, 0.62), (0.65, 0.66, 0.66, 0.65, 0.65), (0.28, 0.3, 0.06, 0.2, 0.09)), 0.7, 2.6, 0.6, 5.8, shapes).shift(DOWN * 1.2)
        right_title = Text("penetration duration by box shape ↓", font_size=22).next_to(right, UP, buff=0.25).align_to(right, LEFT).shift(UP * 0.1)
        notes_r = Text("this method lowest for every shape (heights schematic)", font_size=18).set_color(ROBOT).next_to(right, DOWN, buff=0.7).align_to(right, LEFT)
        self.play(FadeIn(heading), FadeIn(legend), run_time=0.5)
        self.until("Contact loss")
        self.play(FadeIn(left[0]), FadeIn(left.labels), FadeIn(left_title), run_time=0.4)
        self.play(LaggedStart(*[GrowFromEdge(b, DOWN) for b in left.bars], lag_ratio=0.04), run_time=0.9)
        self.play(FadeIn(notes_l[0]), run_time=0.4)
        self.until("while GMR")
        self.play(FadeIn(notes_l[1:]), run_time=0.5)
        self.until("penetration stays")
        self.play(FadeIn(right[0]), FadeIn(right.labels), FadeIn(right_title), run_time=0.4)
        self.play(LaggedStart(*[GrowFromEdge(b, DOWN) for b in right.bars], lag_ratio=0.04), FadeIn(notes_r), run_time=max(self.left() - 0.2, 0.9))


class ablations(Narrated, InteractiveScene, Scene2D):
    def construct(self):
        ## Two ablations show what each ingredient does. Remove the hand anchors, and
        ## contact preservation barely changes: zero point nine nine nine four. But
        ## penetration jumps, from point one nine to point six six.
        title = Text("ablations: take one ingredient out", font_size=32).to_edge(UP, buff=0.4)
        first = card("without the hand anchors", LEAD, 24, height=0.6).next_to(title, DOWN, buff=0.35)
        variants = (("full method", ROBOT), ("without anchors", GREY_A))
        contact = hbars([(n, v, c) for (n, c), v in zip(variants, (0.9995, 0.9994))], 1.0, width=4.2, height=0.45)
        pen = hbars([(n, v, c) for (n, c), v in zip(variants, (0.1925, 0.6638))], 0.7, width=4.2, height=0.45)
        pen[1].bar.set_fill(PEN, 0.9)
        pen[1].number.set_color(PEN)
        contact_t = Text("contact preservation ↑", font_size=22).next_to(contact, UP, buff=0.3).align_to(contact, LEFT)
        pen_t = Text("penetration duration ↓", font_size=22).next_to(pen, UP, buff=0.3).align_to(pen, LEFT)
        VGroup(contact_t, contact).move_to([0.9, 0.5, 0])
        VGroup(pen_t, pen).move_to([0.9, -2.1, 0])
        self.play(FadeIn(title, shift=DOWN * 0.1), run_time=0.6)
        self.until("Remove the hand")
        self.play(FadeIn(first, shift=DOWN * 0.1), run_time=0.5)
        self.until("contact preservation")
        self.play(FadeIn(contact_t), *[FadeIn(VGroup(r.frame, r.label)) for r in contact], run_time=0.4)
        self.play(LaggedStart(*grow_rows(contact), lag_ratio=0.3), run_time=0.8)
        same = Text("≈ the same", font_size=22).set_color(GREY_A).next_to(contact, RIGHT, buff=0.5)
        self.play(FadeIn(same), run_time=0.4)
        self.until("But penetration")
        self.play(FadeIn(pen_t), *[FadeIn(VGroup(r.frame, r.label)) for r in pen], run_time=0.4)
        self.play(*grow_rows(pen, [pen[0]]), run_time=0.5)
        self.until("point six six")
        self.play(*grow_rows(pen, [pen[1]]), run_time=0.6)
        jump = Text("jumps", font_size=24).set_color(PEN).next_to(pen[1].number, RIGHT, buff=0.4)
        self.play(FadeIn(jump), run_time=max(self.left() - 0.2, 0.3))

        ## That exposes a weakness in the contact metric. A hand inside the box is still
        ## within two centimetres of the surface. Being close isn't the same as touching
        ## properly. The anchors steer each hand to the right face, facing the right way.
        self.play(FadeOut(VGroup(contact, pen, contact_t, pen_t, same, jump, first)), run_time=0.5)
        M = 40.0  # screen units per metre, in this close-up
        surface_x = -0.5
        inside = Rectangle(width=5.2, height=4.2).set_fill(OBJ, 0.22).set_stroke(width=0).move_to([surface_x + 2.6, -0.9, 0])
        surface = Line([surface_x, 1.2, 0], [surface_x, -3.0, 0]).set_stroke(OBJ, 4)
        band = Rectangle(width=0.02 * M, height=4.2).set_fill(ROBOT, 0.18).set_stroke(ROBOT, 1.5).move_to([surface_x - 0.01 * M, -0.9, 0])
        band_word = Text("counts as contact: within 0.02 m of the surface", font_size=20).set_color(ROBOT).move_to([-3.6, 1.6, 0])
        box_word = Text("inside the box", font_size=20).set_color(OBJ).move_to([3.2, 1.5, 0])
        sunk_at = np.array([surface_x + 0.015 * M, -0.4, 0])
        sunk_palm = palm(sunk_at, PI / 2 + 0.3, BASE)
        depth = VGroup(Line([surface_x, -1.2, 0], [surface_x + 0.015 * M, -1.2, 0]).set_stroke(PEN, 3), Text("1.5 cm inside", font_size=20).set_color(PEN))
        depth[1].next_to(depth[0], DOWN, buff=0.12)
        verdict = check_mark(GOOD, 0.45, 7).move_to([sunk_at[0] + 1.3, 0.4, 0])
        doubt = Text("?", font_size=60).set_color(PEN).move_to(verdict)
        self.play(FadeIn(inside), ShowCreation(surface), FadeIn(box_word), run_time=0.6)
        self.until("A hand inside")
        self.play(FadeIn(band), FadeIn(band_word), FadeIn(sunk_palm), FadeIn(depth), run_time=0.8)
        self.until("still within")
        self.play(FadeIn(verdict, scale=0.6), run_time=0.5)
        self.until("Being close")
        self.play(ReplacementTransform(verdict, doubt), run_time=0.6)
        good_palm = palm([surface_x - 0.12, -2.0, 0], 0.0, ROBOT)
        good_ring = ring(good_palm[0].get_center(), GOOD, 0.45)
        good_word = Text("with anchors: on the right face, facing it", font_size=20).set_color(GOOD).move_to([-3.6, -2.7, 0])
        self.until("The anchors steer")
        self.play(FadeIn(good_palm, shift=RIGHT * 0.3), ShowCreation(good_ring), FadeIn(good_word), run_time=max(self.left() - 0.2, 0.8))

        ## Replace the upper and lower meshes with one whole-body mesh, and contact and
        ## penetration stay about the same. But sliding nearly doubles, from point one nine
        ## to point three six. Splitting the two frames cuts sliding by forty-seven percent.
        self.play(FadeOut(VGroup(inside, surface, band, band_word, box_word, sunk_palm, depth, doubt, good_palm, good_ring, good_word)), run_time=0.5)
        second = card("one whole-body mesh instead of two", UPPER_C, 24, height=0.6).next_to(title, DOWN, buff=0.35)
        variants = (("full method", ROBOT), ("one mesh", GREY_A))
        charts = VGroup()
        for k, (name, vals, top) in enumerate((("contact ↑", (0.9995, 0.9993), 1.0), ("penetration duration ↓", (0.1925, 0.2026), 0.7), ("sliding duration ↓", (0.1913, 0.3600), 0.45))):
            chart = hbars([(n if k == 0 else "", v, c) for (n, c), v in zip(variants, vals)], top, width=2.3, height=0.4, font_size=18)
            head = Text(name, font_size=20).next_to(chart, UP, buff=0.25).align_to(chart[0].frame, LEFT)
            charts.add(VGroup(head, chart))
        charts.arrange(RIGHT, buff=1.2).move_to([0.0, -0.5, 0])
        charts[2][1][1].bar.set_fill(PEN, 0.9)
        charts[2][1][1].number.set_color(PEN)
        self.play(FadeIn(second, shift=DOWN * 0.1), run_time=0.5)
        self.until("contact and")
        for ch in charts[:2]:
            self.play(FadeIn(ch[0]), *[FadeIn(VGroup(r.frame, r.label)) for r in ch[1]], LaggedStart(*grow_rows(ch[1]), lag_ratio=0.3), run_time=0.7)
        about = Text("about the same", font_size=20).set_color(GREY_A).next_to(VGroup(charts[0], charts[1]), DOWN, buff=0.4)
        self.play(FadeIn(about), run_time=0.3)
        self.until("But sliding")
        self.play(FadeIn(charts[2][0]), *[FadeIn(VGroup(r.frame, r.label)) for r in charts[2][1]], run_time=0.4)
        self.play(*grow_rows(charts[2][1], [charts[2][1][0]]), run_time=0.5)
        self.until("point three six")
        self.play(*grow_rows(charts[2][1], [charts[2][1][1]]), run_time=0.6)
        cut = Text("splitting the frames: −46.9% sliding", font_size=26).set_color(ROBOT).next_to(charts, DOWN, buff=1.0)
        self.until("Splitting")
        self.play(FadeIn(cut, shift=UP * 0.1), run_time=max(self.left() - 0.2, 0.5))


class transfer(Narrated, InteractiveScene, Scene2D):
    def construct(self):
        ## Does it work beyond its own dataset? The authors converted CORE4D, another
        ## dataset of two people moving objects together, and retargeted it to two Unitree
        ## G1 humanoids, a different and smaller robot.
        question = Text("Does it work beyond its own dataset?", font_size=34).to_edge(UP, buff=0.5)
        core = VGroup(Text("CORE4D", font_size=40).set_color(ASSIST), Text("two people moving objects together", font_size=20).set_color(GREY_A)).arrange(DOWN, buff=0.15).move_to([-3.6, 1.3, 0])
        arrow = Arrow([-1.2, 1.3, 0], [1.0, 1.3, 0], buff=0).set_color(GREY_B)
        g1_name = VGroup(Text("2 × Unitree G1", font_size=36).set_color(ROBOT), Text("a different, smaller robot", font_size=20).set_color(GREY_A)).arrange(DOWN, buff=0.15).move_to([3.6, 1.3, 0])
        G = -3.2
        a3 = Figure("robot", ROBOT, 2.7, 1)
        g1 = Figure("robot", ROBOT, 1.95, 1)
        g1.body = dict(ROBOT_BODY, torso=0.27, upper=0.15, fore=0.14)
        a3_mob = a3.draw(a3.pose_at(1.9, G))
        g1_mob = g1.draw(g1.pose_at(4.6, G))
        names = VGroup(Text("AgiBot A3", font_size=20).set_color(GREY_A).next_to(a3_mob, DOWN, buff=0.2), Text("Unitree G1", font_size=20).set_color(GREY_A).next_to(g1_mob, DOWN, buff=0.2))
        floor = Line([0.6, G, 0], [6.0, G, 0]).set_stroke(GREY_C, 2)
        self.play(FadeIn(question, shift=DOWN * 0.1), run_time=0.7)
        self.until("converted CORE4D")
        self.play(FadeIn(core, shift=RIGHT * 0.1), run_time=0.6)
        self.until("retargeted it")
        self.play(GrowArrow(arrow), FadeIn(g1_name), run_time=0.7)
        self.until("a different")
        self.play(ShowCreation(floor), FadeIn(a3_mob), FadeIn(g1_mob), FadeIn(names), run_time=max(self.left() - 0.2, 0.7))

        ## They compared on two hundred sequences where all three methods produced valid
        ## output, with buckets, boxes, desks, chairs and sticks.
        self.play(FadeOut(VGroup(question, core, arrow, a3_mob, g1_mob, names, floor)), g1_name.animate.to_edge(UP, buff=0.4), run_time=0.6)
        count = VGroup(Text("200", font_size=72), Text("shared-success sequences", font_size=26).set_color(GREY_A), Text("all three methods produced valid output", font_size=20).set_color(GREY_B)).arrange(DOWN, buff=0.2).move_to(UP * 0.9)
        bucket = VGroup(Polygon([-0.35, 0.35, 0], [0.35, 0.35, 0], [0.27, -0.35, 0], [-0.27, -0.35, 0]).set_stroke(GREY_A, 3), Arc(start_angle=0, angle=PI, radius=0.33).set_stroke(GREY_A, 2).shift(UP * 0.35))
        crate = Crate(ORIGIN, (0.8, 0.55, 0.5)).mob()
        desk = VGroup(Rectangle(width=1.1, height=0.08).set_fill(GREY_A, 1).set_stroke(width=0).shift(UP * 0.3), *[Line([x, 0.26, 0], [x, -0.4, 0]).set_stroke(GREY_A, 3) for x in (-0.45, 0.45)])
        chair = VGroup(Line([-0.25, 0.6, 0], [-0.25, -0.4, 0]), Line([-0.25, 0.0, 0], [0.3, 0.0, 0]), Line([0.3, 0.0, 0], [0.3, -0.4, 0])).set_stroke(GREY_A, 3)
        stick = Line([-0.6, -0.3, 0], [0.6, 0.35, 0]).set_stroke(GREY_A, 6)
        objects = VGroup()
        for icon, words in ((bucket, "bucket"), (crate, "box"), (desk, "desk"), (chair, "chair"), (stick, "stick")):
            objects.add(VGroup(icon.set_height(min(icon.get_height(), 0.9)), Text(words, font_size=20).set_color(GREY_A)).arrange(DOWN, buff=0.2))
        objects.arrange(RIGHT, buff=0.9, aligned_edge=DOWN).move_to(DOWN * 2.1)
        self.play(FadeIn(count[0], scale=0.8), FadeIn(count[1]), run_time=0.7)
        self.until("all three methods")
        self.play(FadeIn(count[2]), run_time=0.5)
        cues = ("buckets", "boxes", "desks", "chairs", "sticks")
        for k, cue in enumerate(cues):
            self.until(cue)
            self.play(FadeIn(objects[k], shift=UP * 0.15), run_time=0.35)
        self.wait(0.2)

        ## Contact preservation: zero point nine nine one, against zero point six nine for
        ## GMR, and zero point seven three for OmniRetarget. And sliding went to zero.
        self.play(FadeOut(VGroup(count, objects)), run_time=0.4)
        contact = method_chart((0.6908, 0.7337, 0.9906), 1.0, "contact preservation ↑", width=6.0, height=0.42).move_to([0.2, 1.0, 0])
        slide = method_chart((0.1519, 0.0242, 0.0000), 0.2, "sliding duration ↓", width=6.0, height=0.42).move_to([0.2, -2.0, 0])
        self.play(FadeIn(contact[0]), *[FadeIn(VGroup(r.frame, r.label)) for r in contact[1]], run_time=0.4)
        self.play(*grow_rows(contact[1], [contact[1][2]]), run_time=0.6)
        self.until("against")
        self.play(*grow_rows(contact[1], [contact[1][0]]), run_time=0.6)
        self.until("seven three")
        self.play(*grow_rows(contact[1], [contact[1][1]]), run_time=0.6)
        self.until("sliding went")
        self.play(FadeIn(slide[0]), *[FadeIn(VGroup(r.frame, r.label)) for r in slide[1]], run_time=0.4)
        self.play(LaggedStart(*grow_rows(slide[1]), lag_ratio=0.25), run_time=0.8)
        zero = Text("zero", font_size=24).set_color(ROBOT).next_to(slide[1][2].number, RIGHT, buff=0.4)
        self.play(FadeIn(zero), run_time=max(self.left() - 0.2, 0.3))

        ## But here, OmniRetarget had less penetration than the method. The paper calls it
        ## a contact-clearance trade-off: holding the grasp firmly costs a little shallow
        ## penetration.
        self.play(FadeOut(VGroup(contact, slide, zero)), run_time=0.4)
        dur = method_chart((0.8386, 0.0008, 0.0167), 0.9, "penetration duration ↓", width=4.0, height=0.4).move_to([-2.6, 1.2, 0])
        dep = method_chart((0.0802, 0.0004, 0.0039), 0.09, "penetration max. depth (m) ↓", width=4.0, height=0.4).move_to([-2.6, -1.4, 0])
        for ch in (dur, dep):
            ch[1][1].number.set_color(OMNI_C)
        self.play(FadeIn(dur[0]), FadeIn(dep[0]), *[FadeIn(VGroup(r.frame, r.label)) for r in (*dur[1], *dep[1])], run_time=0.5)
        self.play(LaggedStart(*grow_rows(dur[1]), lag_ratio=0.2), LaggedStart(*grow_rows(dep[1]), lag_ratio=0.2), run_time=1.0)
        less = VGroup(SurroundingRectangle(dur[1][1].number, buff=0.08).set_stroke(OMNI_C, 2), SurroundingRectangle(dep[1][1].number, buff=0.08).set_stroke(OMNI_C, 2))
        self.until("less penetration")
        self.play(ShowCreation(less), run_time=0.5)
        pivot = np.array([4.6, -0.6, 0])
        fulcrum = Polygon(pivot, pivot + np.array([-0.35, -0.6, 0]), pivot + np.array([0.35, -0.6, 0])).set_fill(GREY_C, 1).set_stroke(width=0)
        tilt = ValueTracker(0.0)

        def scale_pic():
            th = tilt.get_value()
            d = turn(RIGHT, th)
            beam = Line(pivot - d * 1.6, pivot + d * 1.6).set_stroke(GREY_A, 5)
            pans = VGroup()
            for side, words, color in ((-1, "contact", ROBOT), (1, "clearance", OMNI_C), ):
                end = pivot + d * 1.6 * side
                pans.add(Line(end, end + DOWN * 0.6).set_stroke(GREY_B, 2), Line(end + DOWN * 0.6 + LEFT * 0.45, end + DOWN * 0.6 + RIGHT * 0.45).set_stroke(GREY_B, 3),
                         Text(words, font_size=20).set_color(color).next_to(end + DOWN * 0.6, DOWN, buff=0.12))
            return VGroup(beam, pans)

        balance = always_redraw(scale_pic)
        trade = Text("a contact–clearance trade-off", font_size=24).move_to([4.4, 1.8, 0])
        self.until("The paper calls")
        self.play(FadeIn(fulcrum), FadeIn(balance), FadeIn(trade), run_time=0.6)
        self.until("holding the grasp")
        self.play(tilt.animate.set_value(0.22), run_time=max(self.left() - 0.2, 0.8))
        freeze(balance)


class physical(Narrated, InteractiveScene, Scene2D):
    def construct(self):
        ## Finally, are the references usable? The retargeted motions were used to train
        ## motion-imitation controllers for two A3 humanoids, in physics simulation. Now the
        ## box isn't scripted. It moves only because the robots move it.
        G = -2.8
        grid = VGroup(*[Line([x, G, 0], [1.5 * x, G - 1.0, 0]) for x in np.linspace(-6, 6, 13)], *[Line([-7.2, G - d, 0], [7.2, G - d, 0]) for d in (0.0, 0.3, 0.65, 1.0)]).set_stroke(GREY_D, 1.5)
        R1, R2 = Figure("robot", ROBOT, 2.7, 1), Figure("robot", ROBOT, 2.7, -1)
        lift = ValueTracker(0.0)
        bw, bh = 2.1, 0.85

        def sim():
            u = lift.get_value()
            y = interpolate(G + bh / 2, G + 0.53 * 2.7, smooth(u))
            low = max(0.0, (0.53 * 2.7 - (y - G)) / 2.7)
            kw = dict(crouch=min(0.55 * low, 0.2), lean=0.1 + 1.5 * low)
            return pair_picture(R1, R2, [0, y, 0], (bw, bh), G, kw1=kw, kw2=kw)

        pair = always_redraw(sim)
        q = Text("are the references usable?", font_size=32).to_edge(UP, buff=0.45)
        steps = VGroup(Text("retargeted motions", font_size=22), Tex(r"\rightarrow", font_size=34), Text("motion-imitation controllers", font_size=22).set_color(ROBOT), Tex(r"\rightarrow", font_size=34), Text("physics simulation", font_size=22)).arrange(RIGHT, buff=0.25)
        steps.next_to(q, DOWN, buff=0.35)
        lock = lock_icon(OBJ, 0.5).move_to([-0.9, G + 3.15, 0])
        scripted = Text("box path scripted", font_size=20).set_color(OBJ).next_to(lock, RIGHT, buff=0.2)
        free = Text("free object: it moves only because the robots move it", font_size=24).set_color(OBJ).move_to([0, 0.5, 0])
        self.play(FadeIn(q, shift=DOWN * 0.1), FadeIn(grid), run_time=0.6)
        self.until("The retargeted")
        self.play(FadeIn(steps, lag_ratio=0.2), FadeIn(pair), FadeIn(lock), FadeIn(scripted), run_time=1.0)
        self.until("Now the box")
        self.play(lock[0].animate.shift(UP * 0.15).rotate(0.6, about_point=lock[0].get_right()), run_time=0.5)
        self.play(FadeOut(lock), FadeOut(scripted), run_time=0.4)
        self.until("It moves only")
        self.play(FadeIn(free, shift=UP * 0.1), lift.animate.set_value(1.0), run_time=max(self.left() - 0.2, 1.0))

        ## The controllers approached, lifted, carried, placed and released the box. Then
        ## they were run on two real A3 humanoids, carrying a box together.
        freeze(pair)
        self.play(FadeOut(VGroup(pair, grid, free, steps, q)), run_time=0.5)

        def keyframe(stage, center, real):
            frame = RoundedRectangle(width=3.0, height=2.3, corner_radius=0.1).set_stroke(GREY_B, 1.5).set_fill("#1A1612" if real else "#0D1418", 1).move_to(center)
            g0 = center[1] - 0.85
            f1, f2 = Figure("robot", ROBOT, 1.6, 1), Figure("robot", ROBOT, 1.6, -1)
            bw2, bh2 = 0.8, 0.32
            floor = Line([center[0] - 1.4, g0, 0], [center[0] + 1.4, g0, 0]).set_stroke(GREY_C, 1.5)
            if stage == 0:
                crate = box_side(bw2, bh2).move_to([center[0], g0 + bh2 / 2, 0])
                pic = VGroup(crate, f1.draw(f1.pose_at(center[0] - 1.0, g0, walked=0.12)), f2.draw(f2.pose_at(center[0] + 1.0, g0, walked=0.12)))
            else:
                y = {1: g0 + bh2 / 2 + 0.12, 2: g0 + 0.53 * 1.6, 3: g0 + 0.45 + bh2 / 2}[stage]
                low = max(0.0, (0.53 * 1.6 - (y - g0)) / 1.6)
                kw = dict(crouch=min(0.55 * low, 0.2), lean=0.1 + 1.5 * low)
                pic = pair_picture(f1, f2, [center[0], y, 0], (bw2, bh2), g0, kw1=kw, kw2=kw)
                if stage == 3:
                    pic.add_to_back(Rectangle(width=0.5, height=0.45).set_fill(GREY_D, 1).set_stroke(GREY_B, 1).move_to([center[0], g0 + 0.225, 0]))
            return VGroup(frame, floor, pic)

        names = ("approach", "lift", "carry", "place")
        sim_row = VGroup(*[keyframe(k, np.array([-4.95 + 3.3 * k, 1.1, 0]), False) for k in range(4)])
        real_row = VGroup(*[keyframe(k, np.array([-4.95 + 3.3 * k, -2.1, 0]), True) for k in range(4)])
        labels = VGroup(*[Text(n, font_size=20).set_color(GREY_A).next_to(sim_row[k], DOWN, buff=0.1) for k, n in enumerate(names)])
        row_tags = VGroup(Text("simulation", font_size=24).next_to(sim_row, UP, buff=0.2).align_to(sim_row, LEFT), Text("real robots", font_size=24).set_color(OBJ).next_to(real_row, UP, buff=0.2).align_to(real_row, LEFT))
        self.play(FadeIn(row_tags[0]), run_time=0.4)
        for k, cue in enumerate(("approached", "lifted", "carried", "placed")):
            self.until(cue)
            self.play(FadeIn(sim_row[k], shift=RIGHT * 0.1), FadeIn(labels[k]), run_time=0.4)
        self.until("real A3")
        self.play(FadeIn(row_tags[1]), LaggedStart(*[FadeIn(r, shift=RIGHT * 0.1) for r in real_row], lag_ratio=0.2), run_time=max(self.left() - 0.2, 1.0))
        redraw_note = note("redrawn schematically from the paper's Figure 6").to_edge(DOWN, buff=0.15)
        self.add(redraw_note)

        ## This is presented as validation, with keyframes, not as a measured benchmark.
        ## There are no success rates for the simulated or the real carrying.
        stamp = VGroup(RoundedRectangle(width=3.6, height=0.8, corner_radius=0.1).set_stroke(MISS, 3).set_fill(BLACK, 0.85), Text("qualitative", font_size=34).set_color(MISS))
        stamp[1].move_to(stamp[0])
        stamp.rotate(0.12).move_to([0, -0.5, 0])
        no_rates = VGroup(Text("no success rates reported", font_size=24).set_color(GREY_A), cross_mark(PEN, 0.3, 6)).arrange(RIGHT, buff=0.2).move_to([0, -1.25, 0])
        strip = VGroup(sim_row, real_row, labels, row_tags)
        self.play(Transform(strip, dim(strip, 0.45)), run_time=0.4)
        self.until("validation")
        self.play(FadeIn(stamp, scale=1.3), run_time=0.5)
        self.until("no success rates")
        self.play(FadeIn(no_rates, shift=UP * 0.1), run_time=max(self.left() - 0.2, 0.5))


class outro(Narrated, InteractiveScene, Scene2D):
    def construct(self):
        ## To sum up. CoCarry contributes a dataset of synchronized two-person carrying, and
        ## a retargeting method that fits both robots at once, around one box path, with
        ## hand anchors and two relation meshes.
        heading = Text("to sum up", font_size=34).to_edge(UP, buff=0.45)
        data = VGroup(RoundedRectangle(width=3.2, height=2.6, corner_radius=0.15).set_stroke(OBJ, 2).set_fill(OBJ, 0.08),
                      VGroup(*[stream(2.2, c, 50 + k, amp=0.1) for k, c in enumerate((LEAD, ASSIST, OBJ))]).arrange(DOWN, buff=0.25),
                      Text("dataset: synchronized two-person carrying", font_size=18))
        data[1].move_to(data[0].get_center() + UP * 0.25)
        data[2].next_to(data[0], DOWN, buff=0.15)
        data.move_to([-4.6, 0.3, 0])
        method = VGroup(RoundedRectangle(width=4.4, height=3.4, corner_radius=0.15).set_stroke(ROBOT, 2).set_fill(ROBOT, 0.06))
        parts = VGroup(card("hand anchors", LEAD, 20, width=3.6, height=0.5), card("upper mesh", UPPER_C, 20, width=3.6, height=0.5), card("lower mesh", LOWER_C, 20, width=3.6, height=0.5),
                       card("both robots at once, one box path", ROBOT, 20, width=3.6, height=0.5)).arrange(DOWN, buff=0.18).move_to(method[0])
        method.add(parts, Text("the retargeting method", font_size=18).next_to(method[0], DOWN, buff=0.15))
        method.move_to([0.3, 0.3, 0])
        out = VGroup(RoundedRectangle(width=3.0, height=2.6, corner_radius=0.15).set_stroke(ROBOT, 2).set_fill(ROBOT, 0.08))
        f1, f2 = Figure("robot", ROBOT, 1.5, 1), Figure("robot", ROBOT, 1.5, -1)
        out.add(pair_picture(f1, f2, out[0].get_center() + np.array([0, -0.75 + 0.8, 0]), (0.8, 0.32), out[0].get_center()[1] - 0.75))
        out.add(Text("references for two robots", font_size=18).next_to(out[0], DOWN, buff=0.15))
        out.move_to([4.8, 0.3, 0])
        links = VGroup(Arrow(data[0].get_right(), method[0].get_left(), buff=0.1), Arrow(method[0].get_right(), out[0].get_left(), buff=0.1)).set_color(GREY_B)
        self.play(FadeIn(heading, shift=DOWN * 0.1), run_time=0.5)
        self.until("a dataset")
        self.play(FadeIn(data, shift=RIGHT * 0.1), run_time=0.7)
        self.until("a retargeting method")
        self.play(GrowArrow(links[0]), FadeIn(method[0]), FadeIn(method[2]), run_time=0.6)
        self.until("both robots at once")
        self.play(FadeIn(parts[3]), run_time=0.4)
        self.until("hand anchors")
        self.play(FadeIn(parts[0]), run_time=0.4)
        self.until("two relation meshes")
        self.play(FadeIn(parts[1]), FadeIn(parts[2]), GrowArrow(links[1]), FadeIn(out), run_time=max(self.left() - 0.2, 0.8))

        ## Its limits: geometry only, with no forces. The box's path is fixed in advance.
        ## The optimization works one frame at a time. And the physical tests are
        ## qualitative. The data and tools are planned for release.
        self.play(FadeOut(VGroup(data, method, out, links)), heading.animate.become(Text("its limits", font_size=34).to_edge(UP, buff=0.45)), run_time=0.6)
        items = VGroup(
            Text("geometry only: no forces", font_size=28),
            Text("the box's path is fixed in advance", font_size=28),
            Text("optimized one frame at a time", font_size=28),
            Text("the physical tests are qualitative", font_size=28),
        ).arrange(DOWN, buff=0.45, aligned_edge=LEFT).move_to([-0.4, 0.4, 0])
        bullets = VGroup(*[Dot(radius=0.07).set_fill(GREY_B, 1).next_to(it, LEFT, buff=0.3) for it in items])
        release = Text("data and tools: planned for release", font_size=24).set_color(OBJ).next_to(items, DOWN, buff=0.7)
        for k, cue in enumerate(("geometry only", "The box's path", "The optimization", "the physical tests")):
            self.until(cue)
            self.play(FadeIn(items[k], shift=RIGHT * 0.15), FadeIn(bullets[k]), run_time=0.5)
        self.until("The data and tools")
        self.play(FadeIn(release, shift=UP * 0.1), run_time=max(self.left() - 0.2, 0.5))

        ## Compared with the first paper, the unit of learning has shifted, from symbolic
        ## steps to continuous motion. The last paper goes further: robots that decide for
        ## themselves, in real time, from what they can sense. That's EgoSwarm.
        self.play(FadeOut(VGroup(items, bullets, release, heading)), run_time=0.5)
        cards = series_cards().move_to(DOWN * 0.1)
        arrows = VGroup(*[Arrow(cards[k].get_right(), cards[k + 1].get_left(), buff=0.1).set_color(GREY_B) for k in range(2)])
        for c in cards:
            c.save_state()
        self.play(FadeIn(cards[0], shift=UP * 0.15), run_time=0.6)
        self.until("from symbolic")
        self.play(Indicate(cards[0][1], color=GREY_A), run_time=0.5)
        self.until("continuous motion")
        self.play(GrowArrow(arrows[0]), FadeIn(cards[1], shift=UP * 0.15), Transform(cards[0], dim(cards[0], 0.4)), run_time=0.7)
        self.until("The last paper")
        sources = VGroup(
            Text("Lin, Du, Wang, Liu, Zhang, Yu, Zhang, Knoll & Chen, CoCarry: Contact–Support-Structured Retargeting for Dual-Humanoid Cooperative Carrying (2026)", font_size=16),
            Text("Araujo et al., GMR (2025) · Yang et al., OmniRetarget (2025) · Ho, Komura & Tai (2010) · Liu et al., CORE4D (2025)", font_size=16),
        ).set_color(GREY_B).arrange(DOWN, buff=0.12).to_edge(DOWN, buff=0.4)
        self.play(GrowArrow(arrows[1]), FadeIn(cards[2], shift=UP * 0.15), Transform(cards[1], dim(cards[1], 0.4)), run_time=0.8)
        self.play(FadeIn(sources, shift=UP * 0.15), run_time=0.8)
        self.until("EgoSwarm")
        self.play(Indicate(cards[2], color=ASSIST, scale_factor=1.05), run_time=max(self.left() - 0.2, 0.6))
        self.wait(1.0)
