"""Diffusion Policy (Chi, Xu, Feng, Cousineau, Du, Burchfiel, Tedrake and Song, 2023), explained:
robots that draw their next moves out of noise, the way image generators draw pictures.

Each class is one clip. Each `##` line is the narration for the beat below it.
The voice sets the timing: a beat lasts at least as long as its line, and
self.until("words") cues an animation to the moment those words are spoken.

Render order: intro, average, noise, plan, replan, results, outro

The plans drawn out of noise are real samples. denoise() runs DDIM on a mixture of narrow
Gaussians around the demonstrated paths, where the best possible denoiser can be written
down exactly, so each picture is what a perfectly trained network would draw.
"""

from manimlib import *
from raenimgl import *
from narration import Narrated
from random import seed

seed(41)
np.random.seed(41)

# Two colours carry the series: warm for people and their demonstrations, mint for the policy.
EXPERT = "#FF9F5A"
COPY = MINT
FAIL = "#E06C6C"
NOISE = GREY_B
BLOCK = "#5B6470"  # the T block
TABLE = "#121417"


# ---------------------------------------------------------------- the Push-T table
#
# Board units: x across the table, y up it. The T's bar is 2 wide, its stem 1.6 long.
# The pusher starts above the T and has to get below the stem to push the T up onto
# the target, which sits LIFT higher. It can go around either side.

T_SHAPE = [(-1, 0.9), (1, 0.9), (1, 0.4), (0.25, 0.4), (0.25, -1.2), (-0.25, -1.2), (-0.25, 0.4), (-1, 0.4)]
LIFT = 0.8
START = np.array([0.0, 2.15])
BELOW = np.array([0.0, -1.45])
MID = np.array([0.0, 0.35])  # the middle of the table
# The way around the right side; the left side is its mirror image
WAY = [(0, 2.15), (0.85, 2.05), (1.42, 1.55), (1.52, 0.65), (1.32, -0.35), (0.88, -1.12), (0.38, -1.46), (0, -1.45)]


class Board:
    """The table seen from above. center is where the middle of the table lands on screen."""

    def __init__(self, center=(0, 0), scale=1.0):
        self.center = np.array([center[0], center[1], 0.0])
        self.scale = scale

    def p(self, x, y=None):
        if y is None:
            x, y = x[0], x[1]
        return self.center + self.scale * np.array([x - MID[0], y - MID[1], 0.0])

    def table(self):
        s = self.scale
        box = RoundedRectangle(width=4.9 * s, height=4.7 * s, corner_radius=0.18 * s)
        return box.set_fill(TABLE, 1).set_stroke(GREY_D, 1.5).move_to(self.p(MID))

    def block(self, shift=(0.0, 0.0), angle=0.0):
        t = Polygon(*[self.p(x + shift[0], y + shift[1]) for x, y in T_SHAPE])
        t.set_fill(BLOCK, 1).set_stroke(GREY_B, 1.5)
        if angle:
            t.rotate(angle, about_point=self.p(shift[0], shift[1]))
        return t

    def target(self):
        outline = Polygon(*[self.p(x, y + LIFT) for x, y in T_SHAPE]).set_stroke(GREY_A, 2).set_fill(opacity=0)
        return DashedVMobject(outline, num_dashes=48)

    def pusher(self, where=START, color=COPY):
        return Circle(radius=0.17 * self.scale).set_fill(color, 1).set_stroke(WHITE, 1.5).move_to(self.p(where))

    def scene(self, color=COPY):
        """Table, target, block and pusher, in drawing order."""
        return self.table(), self.target(), self.block(), self.pusher(color=color)


def resample(waypoints, n=16):
    """n points spaced evenly along a smooth curve through the waypoints."""
    curve = VMobject().set_points_smoothly([np.array([x, y, 0.0]) for x, y in waypoints])
    dense = np.array([curve.point_from_proportion(a)[:2] for a in np.linspace(0, 1, 600)])
    lengths = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(dense, axis=0), axis=1))])
    targets = np.linspace(0, lengths[-1], n)
    return np.array([[np.interp(t, lengths, dense[:, k]) for k in range(2)] for t in targets])


def demo_path(side, k):
    """One person's way around the T: side -1 is left, +1 is right."""
    rng = np.random.default_rng(7 + 3 * k + (side > 0))
    points = []
    for i, (x, y) in enumerate(WAY):
        if 0 < i < len(WAY) - 1:
            x += rng.uniform(-0.1, 0.12)
            y += rng.uniform(-0.08, 0.08)
        points.append((side * x, y))
    return resample(points)


DEMOS = [demo_path(side, k) for side in (-1, 1) for k in range(3)]
LEFT_PLAN = resample([(-x, y) for x, y in WAY])
RIGHT_PLAN = resample(WAY)
AVERAGE = np.mean(DEMOS, axis=0)


# ---------------------------------------------------------------- drawing out of noise

SPREAD = 1.1  # how far pure noise reaches, in board units


def cosine_abar(t):
    """How much of the signal is left at noise level t (0 clean, 1 pure noise)."""
    return np.cos((t + 0.008) / 1.008 * PI / 2) ** 2


def denoise(modes, seed, steps=40, s2=0.002):
    """DDIM from pure noise, for data that is a mixture of narrow Gaussians around `modes`.

    Each mode is an n×2 path in board units. The denoiser is the exact posterior mean,
    so this is what a perfectly trained network would draw. Returns the frames, noise
    first, and the network's guess of the finished path at each step.
    """
    mu = ((np.array(modes) - MID) / SPREAD).reshape(len(modes), -1)
    n = mu.shape[1] // 2
    rng = np.random.default_rng(seed)
    x = rng.normal(size=mu.shape[1])
    frames, guesses = [x.copy()], []
    for i in range(steps, 0, -1):
        a, a_prev = cosine_abar(i / steps), cosine_abar((i - 1) / steps)
        var = a * s2 + (1 - a)
        d2 = ((x - np.sqrt(a) * mu) ** 2).sum(axis=1)
        w = np.exp(-(d2 - d2.min()) / (2 * var))
        w /= w.sum()
        means = mu + (s2 * np.sqrt(a) / var) * (x - np.sqrt(a) * mu)
        x0 = (w[:, None] * means).sum(axis=0)
        eps = (x - np.sqrt(a) * x0) / np.sqrt(max(1 - a, 1e-9))
        x = np.sqrt(a_prev) * x0 + np.sqrt(1 - a_prev) * eps
        frames.append(x.copy())
        guesses.append(x0.copy())
    to_board = lambda v: np.array(v).reshape(-1, n, 2) * SPREAD + MID
    return to_board(frames), to_board(guesses)


def seed_for(modes, side, start=0):
    """A noise seed whose drawing ends on the given side (-1 left, +1 right)."""
    for s in range(start, start + 400):
        frames, _ = denoise(modes, s)
        if np.sign(frames[-1][3:12, 0].mean()) == side:
            return s
    return start


def plan_mob(board, points, color=COPY, radius=0.06, line=0.45):
    where = [board.p(q) for q in points]
    path = VMobject().set_points_as_corners(where).set_stroke(color, 2 * board.scale ** 0.5, opacity=line)
    dots = VGroup(*[Dot(w, radius=radius * board.scale ** 0.5).set_fill(color, 1).set_stroke(width=0) for w in where])
    return VGroup(path, dots)


def at(frames, t):
    """The drawing a fraction t of the way from noise (0) to finished (1)."""
    u = t * (len(frames) - 1)
    i = int(np.clip(np.floor(u), 0, len(frames) - 2))
    f = u - i
    return (1 - f) * frames[i] + f * frames[i + 1]


class Drawing:
    """A plan being drawn out of noise. `t` runs from 0, pure noise, to 1, the finished plan."""

    def __init__(self, board, modes, seed, color=COPY, radius=0.06):
        self.board, self.color, self.radius = board, color, radius
        self.frames, self.guesses = denoise(modes, seed)
        self.t = ValueTracker(0.0)
        self.mob = always_redraw(self.draw)

    def points(self):
        return at(self.frames, self.t.get_value())

    def draw(self):
        tint = interpolate_color(NOISE, self.color, smooth(min(self.t.get_value() * 1.3, 1)))
        return plan_mob(self.board, self.points(), tint, self.radius)

    def run(self):
        return self.t.animate.set_value(1)

    def still(self):
        self.mob.clear_updaters()
        return self.mob


def smooth_line(board, points, color, width=3):
    return VMobject().set_points_smoothly([board.p(q) for q in points]).set_stroke(color, width)


# ---------------------------------------------------------------- a picture out of noise


def picture_rgb(cols, rows):
    """A small landscape: night sky, a low sun, two ranges of hills."""
    rgb = lambda h: np.array(hex_to_rgb(h))
    image = np.zeros((rows, cols, 3))
    for r in range(rows):
        for c in range(cols):
            v = r / (rows - 1)
            color = (1 - v) * rgb("#0B1630") + v * rgb("#2E6475")
            if (c - 16.5) ** 2 + (r - 5.0) ** 2 <= 2.6 ** 2:
                color = rgb("#FFB26B")
            far = 8.6 - 3.6 * max(0, 1 - abs(c - 6.5) / 7.5) - 1.6 * max(0, 1 - abs(c - 21) / 4)
            if r >= far:
                color = rgb("#3E8C7E")
            near = 10.8 - 2.4 * max(0, 1 - abs(c - 14) / 8.5)
            if r >= near:
                color = rgb("#1E4A43")
            if r >= 12:
                color = rgb("#10261F")
            image[r, c] = color
    return image


class Pixels:
    """A picture made of cells, brought out of noise as `s` runs from 0 to 1."""

    def __init__(self, cols=24, rows=14, side=0.24, buff=0.03, seed=3):
        self.target = picture_rgb(cols, rows)
        self.noise = np.random.default_rng(seed).normal(size=self.target.shape)
        self.s = ValueTracker(0.0)
        self.mob = VGroup(*[Square(side_length=side).set_stroke(width=0) for _ in range(rows * cols)])
        self.mob.arrange_in_grid(rows, cols, buff=buff)
        self.mob.add_updater(lambda m: self.paint())
        self.paint()

    def paint(self):
        a = cosine_abar(1 - self.s.get_value())
        x = np.sqrt(a) * (2 * self.target - 1) + np.sqrt(1 - a) * 0.75 * self.noise
        for cell, c in zip(self.mob, ((np.clip(x, -1, 1) + 1) / 2).reshape(-1, 3)):
            cell.set_fill(rgb_to_hex(c), 1)

    def still(self):
        self.mob.clear_updaters()
        return self.mob


# ---------------------------------------------------------------- other pieces


def card(text, color, font_size=24, width=None, height=0.56):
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


def network(color=COPY, width=1.7, height=1.2):
    box = RoundedRectangle(width=width, height=height, corner_radius=0.15).set_stroke(color, 2).set_fill(color, 0.08)
    columns = VGroup(*[VGroup(*[Dot(radius=0.05) for _ in range(k)]).arrange(DOWN, buff=0.14) for k in (4, 5, 2)])
    columns.arrange(RIGHT, buff=0.38).set_color(color).move_to(box)
    wires = VGroup(
        *[Line(a.get_center(), b.get_center()).set_stroke(color, 1, opacity=0.35) for one, two in zip(columns, columns[1:]) for a in one for b in two]
    )
    return VGroup(box, wires, columns)


def cells(n, color, side=0.2, buff=0.04, direction=RIGHT, opacity=0.8):
    group = VGroup(*[Square(side_length=side) for _ in range(n)]).arrange(direction, buff=buff)
    return group.set_stroke(color, 1).set_fill(color, opacity)


def check(color=COPY, size=0.3):
    return VMobject().set_points_as_corners([[-0.5, 0, 0], [-0.15, -0.38, 0], [0.55, 0.45, 0]]).scale(size).set_stroke(color, 5)


def cross(color=FAIL, size=0.26):
    return VGroup(Line(UL, DR), Line(DL, UR)).scale(size / 2).set_stroke(color, 5)


def webcam(color=GREY_A):
    body = RoundedRectangle(width=0.5, height=0.3, corner_radius=0.08).set_fill("#1A1A1A", 1).set_stroke(color, 2)
    lens = Circle(radius=0.09).set_fill(color, 0.6).set_stroke(color, 1.5).move_to(body)
    stand = Line(body.get_bottom(), body.get_bottom() + DOWN * 0.14).set_stroke(color, 2)
    return VGroup(body, lens, stand)


def hand(color=EXPERT, size=1.0):
    palm = RoundedRectangle(width=0.55, height=0.6, corner_radius=0.18).set_fill(color, 1).set_stroke(width=0)
    fingers = VGroup(*[RoundedRectangle(width=0.11, height=0.42 - 0.07 * abs(k - 1.5), corner_radius=0.05) for k in range(4)])
    fingers.arrange(RIGHT, buff=0.03, aligned_edge=DOWN).set_fill(color, 1).set_stroke(width=0)
    fingers.next_to(palm, UP, buff=-0.08)
    thumb = RoundedRectangle(width=0.11, height=0.32, corner_radius=0.05).set_fill(color, 1).set_stroke(width=0)
    thumb.rotate(0.7).next_to(palm, LEFT, buff=-0.1).shift(UP * 0.05)
    return VGroup(thumb, palm, fingers).scale(size)


def mug(color=GREY_A):
    body = RoundedRectangle(width=0.8, height=0.95, corner_radius=0.08).set_fill(color, 0.25).set_stroke(color, 3)
    handle = Arc(start_angle=-PI / 2, angle=PI, radius=0.26).set_stroke(color, 3).next_to(body, RIGHT, buff=-0.02)
    return VGroup(body, handle)


def pizza(spiral=False):
    dough = Circle(radius=0.62).set_fill("#D9B68C", 1).set_stroke("#A88760", 2)
    if spiral:
        sauce = ParametricCurve(lambda t: np.array([0.08 * t * np.cos(t), 0.08 * t * np.sin(t), 0]), t_range=(0, 6.2, 0.05))
        sauce.set_stroke("#B5412E", 9)
    else:
        sauce = Circle(radius=0.3).set_fill("#B5412E", 1).set_stroke(width=0)
    return VGroup(dough, sauce.move_to(dough))


def ladle(color=GREY_A):
    bowl = Arc(start_angle=PI, angle=PI, radius=0.22).set_stroke(color, 4)
    handle = Line(bowl.get_start(), bowl.get_start() + np.array([-0.55, 0.65, 0])).set_stroke(color, 4)
    return VGroup(bowl, handle)


def egg_beater(color=GREY_A):
    bowl = Arc(start_angle=PI, angle=PI, radius=0.55).set_stroke(color, 3)
    rod = Line(UP * 0.85, DOWN * 0.35).set_stroke(color, 4)
    wheel = Circle(radius=0.22).set_stroke(color, 3).move_to(UP * 0.45 + RIGHT * 0.12)
    crank = Line(wheel.get_center(), wheel.get_center() + RIGHT * 0.38).set_stroke(EXPERT, 4)
    whisks = VGroup(*[Ellipse(width=0.22, height=0.5).set_stroke(color, 2).move_to(DOWN * 0.3 + RIGHT * dx) for dx in (-0.08, 0.08)])
    return VGroup(bowl, rod, wheel, crank, whisks)


def rolled_mat(color=GREY_A):
    roll = ParametricCurve(lambda t: np.array([0.035 * t * np.cos(t), 0.035 * t * np.sin(t), 0]), t_range=(0, 13, 0.05))
    roll.set_stroke(color, 3)
    flat = Line(ORIGIN, RIGHT * 1.0).set_stroke(color, 3).next_to(roll, RIGHT, buff=0).align_to(roll, DOWN)
    return VGroup(roll, flat)


def t_shirt(color=GREY_A):
    outline = Polygon(
        [-0.3, 0.55, 0], [-0.8, 0.3, 0], [-0.6, -0.02, 0], [-0.42, 0.08, 0], [-0.42, -0.7, 0],
        [0.42, -0.7, 0], [0.42, 0.08, 0], [0.6, -0.02, 0], [0.8, 0.3, 0], [0.3, 0.55, 0],
        [0.13, 0.4, 0], [-0.13, 0.4, 0],
    )
    return outline.set_stroke(color, 3).set_fill(color, 0.12)


def gripper(color=GREY_A):
    """A handheld gripper: a handle, two soft fingers, a camera on top."""
    grip = RoundedRectangle(width=0.22, height=0.75, corner_radius=0.08).set_fill(color, 0.3).set_stroke(color, 2.5)
    body = RoundedRectangle(width=0.9, height=0.3, corner_radius=0.06).set_fill(color, 0.3).set_stroke(color, 2.5)
    body.next_to(grip, UP, buff=0)
    fingers = VGroup(*[Line(ORIGIN, UP * 0.55).set_stroke(color, 5).move_to(body.get_top() + UP * 0.27 + RIGHT * dx) for dx in (-0.3, 0.3)])
    lens = Circle(radius=0.07).set_fill(COPY, 1).set_stroke(width=0).move_to(body.get_center() + RIGHT * 0.2)
    return VGroup(grip, body, fingers, lens)


def bars_chart(values, labels, colors, height=3.0, width=0.62, buff=0.55, top=20, texts=None):
    """Vertical bars, out of `top`, with a label under each and the value above."""
    group = VGroup()
    for k, (value, label, color) in enumerate(zip(values, labels, colors)):
        frame = Rectangle(width=width, height=height).set_stroke(GREY_D, 1).set_fill(GREY_E, 0.4)
        bar = Rectangle(width=width, height=max(height * value / top, 0.001)).set_stroke(width=0).set_fill(color, 0.9)
        bar.align_to(frame, DOWN)
        name = Text(label, font_size=20).set_color(GREY_A).next_to(frame, DOWN, buff=0.18)
        number = Text(texts[k] if texts else str(value), font_size=28).set_color(color).next_to(bar, UP, buff=0.1)
        column = VGroup(frame, bar, name, number)
        column.bar, column.number, column.name = bar, number, name
        group.add(column)
    group.arrange(RIGHT, buff=buff, aligned_edge=DOWN)
    return group


def energy(a):
    """A one-number landscape with a valley at each way around the T."""
    p = np.exp(-(a + 1.5) ** 2 / (2 * 0.55 ** 2)) + np.exp(-(a - 1.5) ** 2 / (2 * 0.55 ** 2))
    return -np.log(p + 0.004) + np.log(1.004)


def slope(a, h=1e-3):
    return (energy(a + h) - energy(a - h)) / (2 * h)


def roll(a0, seed, steps=36):
    """Noisy steps downhill, the noise fading as they go."""
    rng = np.random.default_rng(seed)
    a, path = a0, [a0]
    for k in range(steps):
        heat = 0.32 * (1 - k / steps) ** 2
        a = float(np.clip(a - 0.07 * slope(a) + heat * rng.normal(), -3.1, 3.1))
        path.append(a)
    return np.array(path)


# ------------------------------------------------------------------------ clips


class intro(Narrated, InteractiveScene, Scene2D):
    def construct(self):
        ## Image generators start every picture as pure static. Then, step by step, a network
        ## takes away a little of the noise, until a picture is left.
        picture = Pixels()
        picture.mob.move_to(UP * 0.35)
        caption = Text("how an image generator draws", font_size=24).set_color(GREY_A).next_to(picture.mob, UP, buff=0.35)
        track = Line(LEFT, RIGHT).set_width(picture.mob.get_width()).set_stroke(GREY_D, 6).next_to(picture.mob, DOWN, buff=0.45)
        fill = always_redraw(
            lambda: Line(track.get_left(), track.get_left() + RIGHT * max(track.get_width() * picture.s.get_value(), 0.001)).set_stroke(COPY, 6)
        )
        ends = VGroup(
            Text("pure noise", font_size=20).set_color(GREY_B).next_to(track, DOWN, buff=0.15).align_to(track, LEFT),
            Text("picture", font_size=20).set_color(GREY_B).next_to(track, DOWN, buff=0.15).align_to(track, RIGHT),
        )
        self.play(FadeIn(picture.mob), FadeIn(caption), FadeIn(track), FadeIn(ends), run_time=0.8)
        self.add(fill)
        self.until("step by step")
        self.play(picture.s.animate.set_value(1), rate_func=linear, run_time=max(self.time_to("is left") + 0.4, 2.5))
        self.wait(0.3)

        ## In 2023, researchers at Columbia, Toyota Research Institute and MIT used the same
        ## process to draw something else: what a robot does next.
        picture.still()
        fill.clear_updaters()
        drawn = VGroup(picture.mob, track, fill, ends, caption)
        who = Text("Columbia · Toyota Research Institute · MIT, 2023", font_size=26).to_edge(UP, buff=0.45)
        board = Board((-2.7, -0.3))
        table, target, block, pusher = board.scene()
        pixels_label = Text("pixels", font_size=22).set_color(GREY_A)
        moves_label = Text("a robot's next moves", font_size=26).set_color(COPY)
        self.until("researchers")
        self.play(FadeIn(who, shift=DOWN * 0.15), FadeOut(VGroup(caption, track, fill, ends)), run_time=0.7)
        self.until("draw something else")
        self.play(picture.mob.animate.scale(0.42).move_to([4.3, 1.5, 0]), FadeIn(VGroup(table, target, block)), run_time=0.9)
        pixels_label.next_to(picture.mob, DOWN, buff=0.2)
        moves_label.move_to([4.3, -0.4, 0])
        self.play(FadeIn(pixels_label), run_time=0.3)
        self.until("what a robot")
        self.playw(FadeIn(pusher, scale=0.5), FadeIn(moves_label, shift=UP * 0.15), wait=0.2)

        ## Here, a robot has to push a T-shaped block onto a target. The policy starts from
        ## random points and cleans them up into a path, sixteen moves long.
        x0 = board.p(2.45, 0)[0] + 0.45
        labels = VGroup(
            Text("T-shaped block", font_size=22).move_to([x0, board.p(0, -0.4)[1], 0], aligned_edge=LEFT),
            Text("target", font_size=22).set_color(GREY_A).move_to([x0, board.p(0, 1.45)[1], 0], aligned_edge=LEFT),
            Text("pusher: the robot's tip", font_size=22).set_color(COPY).move_to([x0, board.p(START)[1], 0], aligned_edge=LEFT),
        )
        leaders = VGroup(
            DashedLine(labels[0].get_left() + LEFT * 0.1, board.p(0.3, -0.4), dash_length=0.06),
            DashedLine(labels[1].get_left() + LEFT * 0.1, board.p(1.0, 1.45), dash_length=0.06),
            DashedLine(labels[2].get_left() + LEFT * 0.1, board.p(START) + RIGHT * 0.2, dash_length=0.06),
        ).set_stroke(GREY_B, 1.2)
        self.play(FadeOut(VGroup(who, picture.mob, pixels_label, moves_label)), run_time=0.5)
        self.play(FadeIn(labels[0]), ShowCreation(leaders[0]), run_time=0.5)
        self.until("onto a target")
        self.play(FadeIn(labels[1]), ShowCreation(leaders[1]), FadeIn(labels[2]), ShowCreation(leaders[2]), run_time=0.6)
        drawing = Drawing(board, DEMOS, seed_for(DEMOS, -1, start=5))
        self.until("random points")
        self.play(FadeOut(VGroup(labels, leaders)), FadeIn(drawing.mob), run_time=0.5)
        self.until("cleans them up")
        self.play(drawing.run(), rate_func=linear, run_time=max(self.time_to("sixteen moves") + 0.2, 2.2))
        drawing.still()
        sixteen = Text("16 positions", font_size=26).set_color(COPY).move_to([x0 + 1.3, board.p(0, 0.6)[1], 0])
        self.play(FadeIn(sixteen, shift=LEFT * 0.15), LaggedStart(*[Indicate(d, scale_factor=1.6, color=WHITE) for d in drawing.mob[1]], lag_ratio=0.05), run_time=0.7)
        route = VMobject().set_points_smoothly([board.p(q) for q in drawing.frames[-1]])
        self.play(MoveAlongPath(pusher, route), run_time=max(self.left() - 0.6, 1.1))
        self.play(pusher.animate.shift(UP * 0.08), run_time=0.15)
        self.play(VGroup(pusher, block).animate.shift(UP * LIFT * board.scale), FadeOut(drawing.mob), run_time=0.6)

        ## They called it Diffusion Policy. On the paper's simulated benchmarks, its success
        ## rates were, on average, forty-seven percent higher than the best earlier method's.
        name = Text("Diffusion Policy", font_size=64).set_color(COPY).move_to(UP * 2.6)
        paper = VGroup(
            Text("Diffusion Policy: Visuomotor Policy Learning via Action Diffusion", font_size=26),
            Text("Cheng Chi, Zhenjia Xu, Siyuan Feng, Eric Cousineau, Yilun Du, Benjamin Burchfiel, Russ Tedrake, Shuran Song", font_size=18).set_color(GREY_A),
            Text("Columbia · Toyota Research Institute · MIT · RSS 2023, extended 2024", font_size=18).set_color(GREY_B),
        ).arrange(DOWN, buff=0.18).next_to(name, DOWN, buff=0.45)
        stat = VGroup(
            Text("46.9%", font_size=72).set_color(COPY),
            Text("higher success, on average", font_size=28),
            note("relative to the best earlier method on each task · the paper's simulated benchmarks", 18),
        ).arrange(DOWN, buff=0.18).move_to(DOWN * 1.65)
        self.play(FadeOut(VGroup(table, target, block, pusher, sixteen)), run_time=0.5)
        self.play(Write(name), run_time=0.9)
        self.play(FadeIn(paper, shift=UP * 0.15, lag_ratio=0.1), run_time=0.9)
        self.until("simulated benchmarks")
        self.play(FadeIn(stat[1:], shift=UP * 0.15), run_time=0.6)
        self.until("forty-seven")
        self.playw(FadeIn(stat[0], scale=0.8), wait=0.4)

        ## And the idea stuck. Some of the biggest robot models today make their actions in
        ## much the same way. So why would a robot need an image generator's trick?
        heirs = VGroup(
            card("π0 · Physical Intelligence · 2024", COPY, 26, width=6.2, height=0.75),
            card("GR00T N1 · NVIDIA · 2025", COPY, 26, width=6.2, height=0.75),
        ).arrange(DOWN, buff=0.35).move_to(UP * 0.5)
        how = note("both make their actions by flow matching, a variant of diffusion", 20).next_to(heirs, DOWN, buff=0.35)
        question = Text("Why would a robot need an image generator's trick?", font_size=38)
        self.play(FadeOut(VGroup(name, paper, stat)), run_time=0.5)
        self.until("Some of the biggest")
        self.play(LaggedStart(*[FadeIn(h, shift=UP * 0.15) for h in heirs], lag_ratio=0.35), run_time=1.0)
        self.play(FadeIn(how), run_time=0.5)
        self.until("So why")
        self.play(FadeOut(VGroup(heirs, how)), run_time=0.4)
        self.playw(FadeIn(question, shift=UP * 0.2), wait=0.5)


class average(Narrated, InteractiveScene, Scene2D):
    def construct(self):
        board = Board((-3.3, -0.2))
        table, target, block, pusher = board.scene()

        ## Start with the problem. To push the T up onto its target, the pusher first has to
        ## get below it, and it can go around the left side or the right.
        self.play(FadeIn(VGroup(table, target, block)), FadeIn(pusher, scale=0.5), run_time=0.8)
        self.until("push the T")
        ghost = block.copy().set_fill(BLOCK, 0.3).set_stroke(GREY_B, 1, opacity=0.5)
        self.add(ghost, block)
        self.play(ghost.animate.shift(UP * LIFT * board.scale), run_time=0.9)
        spot = DashedVMobject(Circle(radius=0.22).move_to(board.p(BELOW)), num_dashes=12).set_stroke(COPY, 2)
        self.until("get below")
        self.play(ShowCreation(spot), Flash(board.p(BELOW), color=COPY, flash_radius=0.35, line_length=0.15), run_time=0.6)
        ways = VGroup(smooth_line(board, LEFT_PLAN, EXPERT, 4), smooth_line(board, RIGHT_PLAN, EXPERT, 4))
        self.until("the left side")
        self.play(ShowCreation(ways[0]), run_time=0.9)
        self.until("or the right")
        self.playw(ShowCreation(ways[1]), run_time=0.9, wait=0.2)

        ## People demonstrating the task do both. Some go left, some go right, and both are
        ## correct.
        demos = VGroup(*[smooth_line(board, d, EXPERT, 2.5).set_stroke(opacity=0.85) for d in DEMOS])
        heading = Text("demonstrations", font_size=34).set_color(EXPERT).move_to([3.3, 2.6, 0])
        sides = VGroup(
            Text("left", font_size=24).set_color(EXPERT).move_to(board.p(-1.3, -2.3)),
            Text("right", font_size=24).set_color(EXPERT).move_to(board.p(1.3, -2.3)),
        )
        ticks = VGroup(check().next_to(sides[0], RIGHT, buff=0.15), check().next_to(sides[1], RIGHT, buff=0.15))
        self.play(FadeOut(VGroup(ghost, ways)), FadeIn(heading, shift=DOWN * 0.15), run_time=0.6)
        self.until("Some go left")
        self.play(LaggedStart(*[ShowCreation(d) for d in demos[:3]], lag_ratio=0.3), FadeIn(sides[0]), run_time=0.9)
        self.until("some go right")
        self.play(LaggedStart(*[ShowCreation(d) for d in demos[3:]], lag_ratio=0.3), FadeIn(sides[1]), run_time=0.9)
        self.until("both are correct")
        self.playw(ShowCreation(ticks[0]), ShowCreation(ticks[1]), run_time=0.5, wait=0.3)

        ## A standard network is trained to land as close as it can to every demonstration at
        ## once. When the answers split, the closest single answer is their average.
        new_heading = Text("a standard network", font_size=34).set_color(COPY).move_to(heading)
        line = NumberLine(x_range=(-2, 2, 1), width=5.4, include_tip=False, tick_size=0.05).set_stroke(GREY_C, 2).move_to([3.3, 1.2, 0])
        line_label = Text("where each path passes the T", font_size=20).set_color(GREY_A).next_to(line, UP, buff=0.55)
        ends = VGroup(
            Text("left", font_size=18).set_color(GREY_B).next_to(line.get_left(), DOWN, buff=0.2),
            Text("right", font_size=18).set_color(GREY_B).next_to(line.get_right(), DOWN, buff=0.2),
        )
        passes = [d[7, 0] for d in DEMOS]
        marks = VGroup(*[Dot(line.n2p(x), radius=0.09).set_fill(EXPERT, 1) for x in passes])
        guess = ValueTracker(-1.2)
        pointer = always_redraw(lambda: Triangle().set_fill(COPY, 1).set_stroke(width=0).scale(0.13).rotate(PI).next_to(line.n2p(guess.get_value()), UP, buff=0.12))
        gaps = always_redraw(
            lambda: VGroup(
                *[ArcBetweenPoints(line.n2p(guess.get_value()), line.n2p(x), angle=-0.9 if x > guess.get_value() else 0.9).set_stroke(GREY_B, 1.5, opacity=0.7) for x in passes]
            )
        )
        axes = Axes(x_range=(-2, 2, 1), y_range=(0, 7, 2), width=5.4, height=2.0, axis_config=dict(include_tip=False, stroke_color=GREY_C, tick_size=0.03))
        axes.move_to([3.3, -1.45, 0])
        cost = lambda g: np.mean([(g - x) ** 2 for x in passes])
        curve = axes.get_graph(cost, x_range=(-2, 2, 0.02)).set_stroke(GREY_A, 2.5)
        cost_label = Text("total squared distance", font_size=18).set_color(GREY_A).next_to(axes, UP, buff=0.1).align_to(axes, LEFT)
        rider = always_redraw(lambda: Dot(axes.c2p(guess.get_value(), cost(guess.get_value())), radius=0.08).set_fill(COPY, 1))
        mean_x = float(np.mean(passes))
        self.play(ReplacementTransform(heading, new_heading), FadeIn(VGroup(line, line_label, ends)), FadeIn(marks, lag_ratio=0.1), run_time=0.8)
        self.until("as close as")
        self.add(pointer)
        self.play(FadeIn(pointer), run_time=0.3)
        self.add(gaps)
        self.until("every demonstration")
        self.play(ShowCreation(curve), FadeIn(cost_label), FadeIn(axes), run_time=0.8)
        self.add(rider)
        self.play(guess.animate.set_value(1.3), run_time=1.2)
        self.until("When the answers")
        self.play(guess.animate.set_value(mean_x), run_time=max(self.time_to("their average"), 1.2))
        mean_label = Text("their average", font_size=22).set_color(COPY).next_to(axes.c2p(mean_x, cost(mean_x)), DOWN, buff=0.25)
        self.playw(Flash(axes.c2p(mean_x, cost(mean_x)), color=COPY, flash_radius=0.3, line_length=0.15), FadeIn(mean_label), run_time=0.6, wait=0.2)

        ## Here, the average of left and right is straight down the middle, into the block. Two
        ## good answers make one bad one.
        for m in (pointer, gaps, rider):
            m.clear_updaters()
        explainer = VGroup(new_heading, line, line_label, ends, marks, pointer, gaps, axes, curve, cost_label, rider, mean_label)
        mean_path = plan_mob(board, AVERAGE, COPY)
        mean_name = Text("the average", font_size=24).set_color(COPY).next_to(board.p(0, 1.6), RIGHT, buff=0.35)
        self.play(FadeOut(explainer), Transform(demos, dim(demos, 0.35)), FadeOut(VGroup(sides, ticks, spot)), run_time=0.6)
        self.until("straight down")
        self.play(FadeIn(mean_path, lag_ratio=0.1), FadeIn(mean_name), run_time=0.9)
        self.until("into the block")
        self.play(pusher.animate.move_to(board.p(0, 0.9 + 0.17)), run_time=0.6, rate_func=rush_into)
        bump = cross().move_to(board.p(0, 0.9 + 0.17) + RIGHT * 0.45 + UP * 0.25)
        self.play(Flash(board.p(0, 0.92), color=FAIL, flash_radius=0.35, line_length=0.18), ShowCreation(bump), block.animate.set_stroke(FAIL, 3), run_time=0.5)
        sum_up = VGroup(
            Text("left", font_size=30).set_color(EXPERT), Text("+", font_size=30), Text("right", font_size=30).set_color(EXPERT),
            Text("→", font_size=30), Text("into the block", font_size=30).set_color(FAIL),
        ).arrange(RIGHT, buff=0.25).move_to([3.3, 0.6, 0])
        verdict = Text("two good answers, one bad one", font_size=24).set_color(GREY_A).next_to(sum_up, DOWN, buff=0.4)
        self.until("Two good")
        self.playw(FadeIn(sum_up, lag_ratio=0.15), FadeIn(verdict, shift=UP * 0.1), run_time=0.9, wait=0.3)

        ## This is called a multimodal distribution: more than one good way to act. Human
        ## demonstrations are full of them.
        name = Text("a multimodal distribution", font_size=34).move_to([3.3, 2.6, 0])
        dens_axes = Axes(x_range=(-2.5, 2.5, 1), y_range=(0, 1, 1), width=5.4, height=1.8, axis_config=dict(include_tip=False, stroke_color=GREY_C, tick_size=0.0))
        dens_axes.move_to([3.3, 0.9, 0])
        density = lambda x: np.exp(-(x + 1.3) ** 2 / 0.18) + np.exp(-(x - 1.3) ** 2 / 0.18)
        dens = dens_axes.get_graph(density, x_range=(-2.5, 2.5, 0.02)).set_stroke(EXPERT, 3)
        area = Polygon(dens_axes.c2p(-2.5, 0), *[dens_axes.c2p(x, density(x)) for x in np.arange(-2.5, 2.51, 0.05)], dens_axes.c2p(2.5, 0))
        area.set_fill(EXPERT, 0.2).set_stroke(width=0)
        modes = VGroup(
            Text("one good way", font_size=18).set_color(EXPERT).next_to(dens_axes.c2p(-1.3, 1.0), UP, buff=0.1),
            Text("another", font_size=18).set_color(EXPERT).next_to(dens_axes.c2p(1.3, 1.0), UP, buff=0.1),
        )
        examples = VGroup(
            Text("push the mug, or pick it up", font_size=22),
            Text("which block to push first", font_size=22),
            Text("which kitchen job to do first", font_size=22),
        ).set_color(GREY_A).arrange(DOWN, buff=0.25, aligned_edge=LEFT).move_to([3.3, -1.5, 0])
        examples_head = Text("in the paper's tasks:", font_size=18).set_color(GREY_B).next_to(examples, UP, buff=0.3).align_to(examples, LEFT)
        self.play(FadeOut(VGroup(sum_up, verdict)), run_time=0.4)
        self.play(FadeIn(name, shift=DOWN * 0.15), FadeIn(dens_axes), ShowCreation(dens), FadeIn(area), run_time=0.9)
        self.until("more than one")
        self.play(FadeIn(modes, lag_ratio=0.3), run_time=0.6)
        self.until("Human demonstrations")
        self.playw(FadeIn(examples_head), LaggedStart(*[FadeIn(e, shift=UP * 0.1) for e in examples], lag_ratio=0.3), run_time=1.2, wait=0.3)

        ## Earlier methods had workarounds. Some predict a few candidate moves, each with its
        ## odds, but you have to decide in advance how many.
        header = Text("earlier workarounds", font_size=36).to_edge(UP, buff=0.4)
        panels = VGroup(*[RoundedRectangle(width=4.2, height=5.4, corner_radius=0.15).set_stroke(GREY_D, 1.5).set_fill(GREY_E, 0.25) for _ in range(3)])
        panels.arrange(RIGHT, buff=0.3).move_to(DOWN * 0.45)
        titles = VGroup(
            Text("a few candidates, with odds", font_size=22),
            Text("bins: pick one", font_size=22),
            Text("a score for every action", font_size=22),
        )
        for t, p in zip(titles, panels):
            t.next_to(p.get_top(), DOWN, buff=0.3)
        everything = VGroup(table, target, block, pusher, demos, mean_path, mean_name, bump, name, dens_axes, dens, area, modes, examples, examples_head)
        self.play(FadeOut(everything), run_time=0.6)
        self.play(FadeIn(header, shift=DOWN * 0.15), FadeIn(panels[0]), FadeIn(titles[0]), run_time=0.6)
        small = Axes(x_range=(-2.5, 2.5, 1), y_range=(0, 1, 1), width=3.4, height=1.8, axis_config=dict(include_tip=False, stroke_color=GREY_C, tick_size=0.0))
        small.move_to(panels[0].get_center() + UP * 0.4)
        bumps = VGroup()
        for c, h in ((-1.4, 0.95), (0.2, 0.5), (1.5, 0.3)):
            bump_curve = small.get_graph(lambda x, c=c, h=h: h * np.exp(-(x - c) ** 2 / 0.12), x_range=(-2.5, 2.5, 0.02))
            bumps.add(bump_curve.set_stroke(COPY, 3))
        odds = VGroup(*[Text(t, font_size=18).set_color(COPY).next_to(small.c2p(c, h), UP, buff=0.1) for t, c, h in (("60%", -1.4, 0.95), ("25%", 0.2, 0.5), ("15%", 1.5, 0.3))])
        how_many = VGroup(
            Text("how many?", font_size=22).set_color(FAIL),
            Text("fixed in advance", font_size=20).set_color(GREY_A),
        ).arrange(DOWN, buff=0.12).move_to(panels[0].get_center() + DOWN * 1.6)
        self.until("Some predict")
        self.play(FadeIn(small), LaggedStart(*[ShowCreation(b) for b in bumps], lag_ratio=0.3), run_time=1.0)
        self.until("each with its odds")
        self.play(FadeIn(odds, lag_ratio=0.2), run_time=0.6)
        self.until("decide in advance")
        self.playw(FadeIn(how_many, shift=UP * 0.1), wait=0.3)

        ## Some chop every motion into bins and pick one. But with seven numbers per action and
        ## ten bins for each, that's ten million bins.
        one = cells(10, GREY_B, side=0.27, buff=0.04, opacity=0.25)
        one.move_to(panels[1].get_center() + UP * 1.1)
        one[6].set_fill(COPY, 0.9).set_stroke(COPY)
        one_label = Text("1 number: 10 bins", font_size=18).set_color(GREY_A).next_to(one, DOWN, buff=0.15)
        grid = VGroup(*[Square(side_length=0.12) for _ in range(100)]).arrange_in_grid(10, 10, buff=0.02)
        grid.set_stroke(GREY_B, 0.6).set_fill(GREY_B, 0.25).next_to(one_label, DOWN, buff=0.3)
        grid[37].set_fill(COPY, 0.9)
        grid_label = Text("2 numbers: 100 bins", font_size=18).set_color(GREY_A).next_to(grid, DOWN, buff=0.15)
        seven = VGroup(
            Text("7 numbers: 10 × 10 × 10 × 10 × 10 × 10 × 10", font_size=16).set_color(GREY_A),
            Text("10,000,000 bins", font_size=30).set_color(FAIL),
        ).arrange(DOWN, buff=0.15).next_to(grid_label, DOWN, buff=0.3)
        self.play(FadeIn(panels[1]), FadeIn(titles[1]), run_time=0.4)
        self.play(FadeIn(one, lag_ratio=0.1), FadeIn(one_label), run_time=0.7)
        self.until("seven numbers")
        self.play(FadeIn(grid, lag_ratio=0.005), FadeIn(grid_label), run_time=0.8)
        self.play(FadeIn(seven[0]), run_time=0.5)
        self.until("ten million")
        self.playw(FadeIn(seven[1], scale=0.8), wait=0.3)

        ## And implicit behaviour cloning scores every possible action and picks the best. It
        ## can hold both choices, but it's unstable to train: its success swings up and down
        ## from one checkpoint to the next.
        land = Axes(x_range=(-3, 3, 1), y_range=(0, 5, 1), width=3.4, height=1.5, axis_config=dict(include_tip=False, stroke_color=GREY_C, tick_size=0.0))
        land.move_to(panels[2].get_center() + UP * 1.05)
        score = land.get_graph(energy, x_range=(-3, 3, 0.02)).set_stroke(COPY, 3)
        score_note = Text("low is good", font_size=16).set_color(GREY_B).next_to(land, DOWN, buff=0.1)
        best = VGroup(*[Dot(land.c2p(a, energy(a)) + UP * 0.08, radius=0.08).set_fill(COPY, 1) for a in (-1.5, 1.5)])
        name_ibc = Text("implicit behaviour cloning (IBC)", font_size=16).set_color(GREY_A).next_to(titles[2], DOWN, buff=0.12)
        train = Axes(x_range=(0, 10, 5), y_range=(0, 1, 1), width=3.4, height=1.4, axis_config=dict(include_tip=False, stroke_color=GREY_C, tick_size=0.0))
        train.move_to(panels[2].get_center() + DOWN * 1.35)
        rng = np.random.default_rng(12)
        jag = [0.1 + 0.6 * min(x / 2, 1) * (0.55 + 0.45 * np.sin(2.1 * x + 1)) + rng.uniform(-0.12, 0.12) for x in np.linspace(0, 10, 26)]
        swings = VMobject().set_points_as_corners([train.c2p(x, np.clip(y, 0.02, 0.98)) for x, y in zip(np.linspace(0, 10, 26), jag)]).set_stroke(FAIL, 2.5)
        swings_label = Text("success during training", font_size=16).set_color(GREY_A).next_to(train, UP, buff=0.08)
        swings_note = note("schematic, after the paper's Fig. 6", 14).next_to(train, DOWN, buff=0.1)
        self.play(FadeIn(panels[2]), FadeIn(titles[2]), FadeIn(name_ibc), run_time=0.4)
        self.play(FadeIn(land), ShowCreation(score), FadeIn(score_note), run_time=0.9)
        self.until("picks the best")
        self.play(FadeIn(best[0], scale=0.5), run_time=0.4)
        self.until("both choices")
        self.play(FadeIn(best[1], scale=0.5), Indicate(best[0], color=COPY), run_time=0.6)
        self.until("unstable")
        self.play(FadeIn(train), FadeIn(swings_label), run_time=0.4)
        self.play(ShowCreation(swings, rate_func=linear), FadeIn(swings_note), run_time=max(self.left() - 0.3, 1.2))
        self.wait(0.3)


class noise(Narrated, InteractiveScene, Scene2D):
    def construct(self):
        board = Board((-3.3, -0.2))
        table, target, block, pusher = board.scene()
        clean = DEMOS[1]
        rng = np.random.default_rng(21)
        eps = rng.normal(size=clean.shape)

        ## Diffusion models handle many answers naturally. Here's how one learns. Take a real
        ## example, a demonstrated path, and bury it under a random amount of noise.
        heading = Text("how a diffusion model learns", font_size=34).move_to([3.3, 2.6, 0])
        self.play(FadeIn(VGroup(table, target, block)), FadeIn(heading, shift=DOWN * 0.15), run_time=0.8)
        demo = plan_mob(board, clean, EXPERT)
        demo_label = Text("a demonstrated path", font_size=22).set_color(EXPERT).move_to([3.3, 1.75, 0])
        self.until("a demonstrated path")
        self.play(FadeIn(demo, lag_ratio=0.1), FadeIn(demo_label), run_time=0.8)
        slider = NumberLine(x_range=(0, 1, 0.25), width=4.6, include_tip=False, tick_size=0.05).set_stroke(GREY_C, 2).move_to([3.3, 0.7, 0])
        slider_label = Text("noise level, picked at random", font_size=20).set_color(GREY_A).next_to(slider, UP, buff=0.25)
        slider_ends = VGroup(
            Text("none", font_size=16).set_color(GREY_B).next_to(slider.get_left(), DOWN, buff=0.18),
            Text("all noise", font_size=16).set_color(GREY_B).next_to(slider.get_right(), DOWN, buff=0.18),
        )
        level = ValueTracker(0.0)
        knob = always_redraw(lambda: Triangle().set_fill(WHITE, 1).set_stroke(width=0).scale(0.12).rotate(PI).next_to(slider.n2p(level.get_value()), UP, buff=0.05))

        def noisy(value, e=eps):
            return clean + 0.75 * value * e

        def state(value, e=eps, guess_error=0.0, seed=0):
            """The noisy path, the noise that was added, and the network's guess of it."""
            pts = noisy(value, e)
            dots = plan_mob(board, pts, NOISE, line=0.25)
            added = VGroup(*[Line(board.p(c), board.p(p)).set_stroke(GREY_B, 1.5, opacity=0.6) for c, p in zip(clean, pts)])
            wobble = np.random.default_rng(seed).normal(size=clean.shape) * guess_error
            guess = VGroup(
                *[Arrow(board.p(p), board.p(p - 0.75 * value * (ei + wi)), buff=0, stroke_width=2, max_tip_length_to_length_ratio=0.25).set_color(COPY) for p, ei, wi in zip(pts, e, wobble)]
            )
            return dots, added, guess

        self.until("bury it")
        self.play(FadeIn(VGroup(slider, slider_label, slider_ends)), FadeIn(knob), run_time=0.5)
        self.add(knob)
        self.play(level.animate.set_value(0.55), run_time=0.6)
        dots, added, guess = state(0.55)
        ghost = demo.copy()
        self.add(ghost)
        self.play(Transform(demo, dots), ShowCreation(added), ghost.animate.set_opacity(0.25), run_time=max(self.left() - 0.2, 1.0))

        ## The network sees the noisy version and has to guess which noise was added. That's
        ## the whole training task, at every level of noise, over and over.
        net = network().scale(0.85).move_to([3.3, -1.0, 0])
        net_label = Text("the network", font_size=20).set_color(COPY).next_to(net, DOWN, buff=0.15)
        feed = Arrow(board.p(2.5, -0.65), net.get_left(), buff=0.15).set_color(GREY_B)
        task = VGroup(
            Text("grey: the noise that was added", font_size=20).set_color(GREY_A),
            Text("mint: the network's guess of it", font_size=20).set_color(COPY),
        ).arrange(DOWN, buff=0.12, aligned_edge=LEFT).move_to([3.3, -2.75, 0])
        self.play(FadeOut(demo_label), FadeIn(net), FadeIn(net_label), GrowArrow(feed), run_time=0.8)
        self.until("has to guess")
        self.play(LaggedStart(*[GrowArrow(a) for a in guess], lag_ratio=0.03), FadeIn(task, shift=UP * 0.1), run_time=1.0)
        self.until("at every level")
        shown = VGroup(demo, added, guess)
        for k, value in enumerate((0.2, 0.9, 0.35, 0.7, 0.5)):
            e = np.random.default_rng(40 + k).normal(size=clean.shape)
            nxt = VGroup(*state(value, e, guess_error=0.12, seed=k))
            self.play(level.animate.set_value(value), Transform(shown, nxt), run_time=0.45)
            self.wait(0.1)
        self.wait(0.2)

        ## To make something new, run it backwards. Start from pure noise, ask the network for
        ## its guess, and take a little of that noise away. Then do it again, a hundred times.
        knob.clear_updaters()
        new_heading = Text("how it draws something new", font_size=34).move_to(heading)
        drawing = Drawing(board, DEMOS, seed_for(DEMOS, 1, start=30))
        counter_track = Line(LEFT, RIGHT).set_width(4.6).set_stroke(GREY_D, 6).move_to([3.3, 0.3, 0])
        counter_fill = always_redraw(
            lambda: Line(counter_track.get_left(), counter_track.get_left() + RIGHT * max(4.6 * drawing.t.get_value(), 0.001)).set_stroke(COPY, 6)
        )
        counter_ends = VGroup(
            Text("step 100", font_size=18).set_color(GREY_B).next_to(counter_track.get_left(), DOWN, buff=0.18),
            Text("step 1", font_size=18).set_color(GREY_B).next_to(counter_track.get_right(), DOWN, buff=0.18),
        )
        self.play(
            FadeOut(VGroup(shown, ghost, slider, slider_label, slider_ends, knob, feed, task)),
            ReplacementTransform(heading, new_heading),
            VGroup(net, net_label).animate.move_to([3.3, 1.55, 0]),
            run_time=0.7,
        )
        self.until("pure noise")
        self.play(FadeIn(drawing.mob), run_time=0.5)
        self.until("its guess")
        start = drawing.frames[0]
        hint = VGroup(
            *[Arrow(board.p(p), board.p(p + 0.45 * (g - p)), buff=0, stroke_width=2.5, max_tip_length_to_length_ratio=0.3).set_color(COPY) for p, g in zip(start, drawing.guesses[0])]
        )
        self.play(LaggedStart(*[GrowArrow(h) for h in hint], lag_ratio=0.03), run_time=0.8)
        self.until("take a little")
        self.add(counter_fill)
        self.play(FadeIn(VGroup(counter_track, counter_ends)), FadeOut(hint), drawing.t.animate.set_value(0.08), run_time=1.0)
        self.until("Then do it again")
        self.play(drawing.t.animate.set_value(1), rate_func=linear, run_time=max(self.left() - 0.2, 2.0))
        self.wait(0.2)

        ## Each step is like a step downhill. In effect, the network learns a landscape with a
        ## valley wherever the demonstrations went.
        drawing.still()
        counter_fill.clear_updaters()
        axes = Axes(x_range=(-3.2, 3.2, 1), y_range=(0, 5, 1), width=10, height=3.6, axis_config=dict(include_tip=False, stroke_color=GREY_C, tick_size=0.0))
        axes.move_to(DOWN * 0.3)
        ground = axes.get_graph(energy, x_range=(-3.2, 3.2, 0.02)).set_stroke(COPY, 3)
        x_label = VGroup(
            Text("← left", font_size=22).set_color(GREY_A).next_to(axes.c2p(-3.2, 0), DOWN, buff=0.5).align_to(axes, LEFT),
            Text("which way to go", font_size=22).set_color(GREY_A).next_to(axes.c2p(0, 0), DOWN, buff=0.5),
            Text("right →", font_size=22).set_color(GREY_A).next_to(axes.c2p(3.2, 0), DOWN, buff=0.5).align_to(axes, RIGHT),
        )
        simplified = note("one number standing in for the whole plan", 16).to_edge(DOWN, buff=0.35)
        on = lambda a: axes.c2p(a, energy(a)) + UP * 0.1
        ball = Dot(on(0.45), radius=0.1).set_fill(WHITE, 1)
        self.play(
            FadeOut(VGroup(table, target, block, drawing.mob, net, net_label, counter_track, counter_fill, counter_ends, new_heading)),
            run_time=0.5,
        )
        self.play(FadeIn(axes), ShowCreation(ground), FadeIn(x_label), FadeIn(simplified), FadeIn(ball, scale=0.5), run_time=0.8)
        a = 0.45
        for _ in range(6):
            a = a - 0.12 * slope(a)
            self.play(ball.animate.move_to(on(a)), run_time=0.25)
        self.until("learns a landscape")
        arrows = VGroup()
        for x in np.linspace(-2.8, 2.8, 15):
            g = -np.clip(slope(x), -2.5, 2.5)
            if abs(g) > 0.15:
                arrows.add(Arrow(axes.c2p(x, -0.25), axes.c2p(x + 0.2 * g, -0.25), buff=0, stroke_width=3, max_tip_length_to_length_ratio=0.4).set_color(COPY))
        arrows_label = Text("what the network predicts: which way is downhill", font_size=20).set_color(COPY).to_edge(UP, buff=0.5)
        self.play(ShowPassingFlash(ground.copy().set_stroke(WHITE, 6), time_width=0.4), LaggedStart(*[GrowArrow(r) for r in arrows], lag_ratio=0.04), FadeIn(arrows_label), run_time=1.1)
        demo_xs = [-1.62, -1.5, -1.38, 1.38, 1.5, 1.62]
        demo_ticks = VGroup(*[Line(axes.c2p(x, 0) + DOWN * 0.08, axes.c2p(x, 0) + UP * 0.22).set_stroke(EXPERT, 4) for x in demo_xs])
        demo_label = Text("demonstrations", font_size=20).set_color(EXPERT).move_to(axes.c2p(-1.8, 3.3))
        demo_label2 = demo_label.copy().move_to(axes.c2p(1.8, 3.3))
        self.until("a valley")
        self.playw(FadeIn(demo_ticks, lag_ratio=0.1), FadeIn(demo_label), FadeIn(demo_label2), run_time=0.8, wait=0.3)

        ## Different starting noise rolls into different valleys, some left and some right.
        ## Nothing settles in between, because no demonstration went there.
        starts = np.random.default_rng(3).uniform(-2.9, 2.9, 26)
        tracks = [roll(s, 200 + k) for k, s in enumerate(starts)]
        progress = ValueTracker(0.0)

        def crowd():
            u = progress.get_value() * (len(tracks[0]) - 1)
            i = int(min(np.floor(u), len(tracks[0]) - 2))
            f = u - i
            tint = interpolate_color(NOISE, COPY, progress.get_value())
            return VGroup(*[Dot(on((1 - f) * t[i] + f * t[i + 1]), radius=0.08).set_fill(tint, 1) for t in tracks])

        balls = always_redraw(crowd)
        self.play(FadeOut(ball), FadeOut(arrows_label), FadeIn(balls, lag_ratio=0.05), run_time=0.6)
        self.play(progress.animate.set_value(1), rate_func=linear, run_time=max(self.time_to("Nothing settles"), 2.2))
        balls.clear_updaters()
        n_left = int(sum(t[-1] < 0 for t in tracks))
        counts = VGroup(
            Text(f"{n_left} went left", font_size=22).set_color(COPY).next_to(demo_label, UP, buff=0.15),
            Text(f"{len(tracks) - n_left} went right", font_size=22).set_color(COPY).next_to(demo_label2, UP, buff=0.15),
        )
        empty = VGroup(
            DashedVMobject(Circle(radius=0.55).move_to(axes.c2p(0, energy(0))), num_dashes=20).set_stroke(GREY_A, 2),
            VGroup(Text("nothing", font_size=20), Text("settles here", font_size=20)).arrange(DOWN, buff=0.06).set_color(GREY_A),
        )
        empty[1].next_to(empty[0], UP, buff=0.15)
        self.play(FadeIn(counts, shift=UP * 0.1), run_time=0.5)
        self.until("no demonstration")
        self.playw(ShowCreation(empty[0]), FadeIn(empty[1]), run_time=0.7, wait=0.3)


class plan(Narrated, InteractiveScene, Scene2D):
    def construct(self):
        board = Board((-3.3, -0.2))
        table, target, block, pusher = board.scene()

        ## For the robot, what gets drawn isn't a picture. It's a plan: the next sixteen
        ## positions of the pusher, all cleaned up at once.
        picture = Pixels()
        picture.s.set_value(1)
        picture.paint()
        picture.still().scale(0.4).move_to([3.3, 1.6, 0])
        not_this = cross(FAIL, 0.9).move_to(picture.mob)
        self.play(FadeIn(picture.mob), run_time=0.5)
        self.play(ShowCreation(not_this), run_time=0.4)
        drawing = Drawing(board, DEMOS, seed_for(DEMOS, -1, start=60))
        strip = cells(16, NOISE, side=0.26, buff=0.04, opacity=0.4).move_to([3.3, 0.0, 0])
        numbers = VGroup(*[Text(str(k + 1), font_size=12).set_color(GREY_B).next_to(c, DOWN, buff=0.08) for k, c in enumerate(strip)])
        strip_label = Text("the plan: 16 positions, each an x and a y", font_size=20).set_color(GREY_A).next_to(strip, UP, buff=0.3)
        self.until("It's a plan")
        self.play(FadeOut(VGroup(picture.mob, not_this)), FadeIn(VGroup(table, target, block, pusher)), FadeIn(drawing.mob), run_time=0.7)
        self.until("sixteen positions")
        self.play(FadeIn(strip, lag_ratio=0.05), FadeIn(numbers), FadeIn(strip_label), run_time=0.7)
        strip.add_updater(lambda m: m.set_fill(interpolate_color(NOISE, COPY, drawing.t.get_value()), 0.4 + 0.5 * drawing.t.get_value()))
        self.until("all cleaned up")
        self.play(drawing.run(), rate_func=linear, run_time=max(self.left() + 0.4, 2.0))
        strip.clear_updaters()
        self.wait(0.2)

        ## What the cameras see steers every step. The two latest frames are read once, and
        ## every denoising step is conditioned on them, which keeps it fast.
        drawing.still()
        frames = VGroup()
        for k in range(2):
            mini = Board((0, 0), 0.24)
            frame = Rectangle(width=1.35, height=1.25).set_fill("#0A0C0E", 1).set_stroke(GREY_B, 1.5)
            inside = VGroup(*mini.scene()).move_to(frame)
            inside[-1].shift(RIGHT * 0.04 * k)
            frames.add(VGroup(frame, inside))
        frames.arrange(DOWN, buff=0.35).move_to([-5.6, 0.2, 0])
        frame_names = VGroup(*[Text(n, font_size=16).set_color(GREY_B).next_to(f, LEFT, buff=0.12) for n, f in zip(("before", "now"), frames)])
        frames_label = Text("the two latest camera frames", font_size=18).set_color(GREY_A).next_to(frames, DOWN, buff=0.25)
        encoder = VGroup(
            RoundedRectangle(width=1.5, height=1.0, corner_radius=0.12).set_stroke(GREY_A, 2).set_fill(GREY_A, 0.08),
            Text("vision", font_size=18), Text("encoder", font_size=18),
        )
        VGroup(encoder[1], encoder[2]).arrange(DOWN, buff=0.06).move_to(encoder[0])
        encoder.move_to([-3.4, 0.2, 0])
        once = Text("read once", font_size=18).set_color(COPY).next_to(encoder, DOWN, buff=0.2)
        seen = cells(8, GREY_A, side=0.2, buff=0.03, direction=DOWN, opacity=0.5).move_to([-2.0, 0.2, 0])
        steps = VGroup()
        for k, t in enumerate((0.0, 0.3, 0.55, 0.8, 1.0)):
            box = RoundedRectangle(width=1.25, height=1.25, corner_radius=0.1).set_stroke(GREY_B, 1.5).set_fill(GREY_E, 0.4)
            steps.add(box)
        steps.arrange(RIGHT, buff=0.32).move_to([2.6, 0.2, 0])
        minis = VGroup()
        for box, t in zip(steps, (0.0, 0.3, 0.55, 0.8, 1.0)):
            mini = Board(box.get_center(), 0.2)
            minis.add(plan_mob(mini, at(drawing.frames, t), interpolate_color(NOISE, COPY, t), radius=0.08, line=0.4))
        step_names = VGroup(*[Text(n, font_size=16).set_color(GREY_B).next_to(b, DOWN, buff=0.12) for n, b in zip(("step 100", "75", "50", "25", "step 1"), steps)])
        hops = VGroup(*[Arrow(a.get_right(), b.get_left(), buff=0.05, stroke_width=3).set_color(GREY_B) for a, b in zip(steps, steps[1:])])
        wires = VGroup(*[DashedLine(seen.get_right(), b.get_top(), dash_length=0.07).set_stroke(GREY_A, 1.2, opacity=0.7) for b in steps])
        guide = Text("steers every step", font_size=18).set_color(GREY_A).next_to(steps, UP, buff=0.75)
        flows = VGroup(Arrow(frames.get_right(), encoder.get_left(), buff=0.15), Arrow(encoder.get_right(), seen.get_left(), buff=0.12)).set_color(GREY_B)
        fast = Text("the images are not read again at each step, so it runs in real time", font_size=20).set_color(GREY_A).to_edge(DOWN, buff=0.45)
        self.play(FadeOut(VGroup(table, target, block, pusher, drawing.mob, strip, numbers, strip_label)), run_time=0.5)
        self.play(FadeIn(frames, lag_ratio=0.2), FadeIn(frame_names), FadeIn(frames_label), run_time=0.7)
        self.until("read once")
        self.play(GrowArrow(flows[0]), FadeIn(encoder), run_time=0.6)
        self.play(GrowArrow(flows[1]), FadeIn(seen, lag_ratio=0.1), FadeIn(once), run_time=0.6)
        self.until("every denoising step")
        self.play(FadeIn(steps, lag_ratio=0.15), FadeIn(step_names), ShowCreation(hops), FadeIn(minis, lag_ratio=0.15), run_time=1.0)
        self.until("conditioned")
        self.play(ShowCreation(wires, lag_ratio=0.15), FadeIn(guide), run_time=0.8)
        self.until("keeps it fast")
        self.playw(FadeIn(fast, shift=UP * 0.1), wait=0.3)

        ## Drawing the whole plan together matters. A method that picks each move on its own
        ## can flip between left and right from one move to the next, and the motion jitters.
        table, target, block, pusher = board.scene()
        both = VGroup(smooth_line(board, LEFT_PLAN, EXPERT, 2.5), smooth_line(board, RIGHT_PLAN, EXPERT, 2.5)).set_stroke(opacity=0.5)
        sides = [-1, -1, -1, 1, -1, 1, 1, -1, 1, -1, -1, 1, 1, -1, 1, 1]
        zig = np.array([LEFT_PLAN[i] if s < 0 else RIGHT_PLAN[i] for i, s in enumerate(sides)])
        zig_path = VMobject().set_points_as_corners([board.p(q) for q in zig]).set_stroke(COPY, 3)
        zig_dots = VGroup(*[Dot(board.p(q), radius=0.06).set_fill(COPY, 1) for q in zig])
        heading = Text("each move picked on its own", font_size=30).move_to([3.3, 2.2, 0])
        flips = Text("flips between left and right", font_size=24).set_color(FAIL).move_to([3.3, 1.2, 0])
        jitter = Text("the motion jitters", font_size=24).set_color(FAIL).next_to(flips, DOWN, buff=0.3)
        self.play(FadeOut(VGroup(frames, frame_names, frames_label, encoder, once, seen, steps, minis, step_names, hops, wires, guide, flows, fast)), run_time=0.5)
        self.play(FadeIn(VGroup(table, target, block, pusher)), FadeIn(both), run_time=0.6)
        self.until("picks each move")
        self.play(FadeIn(heading, shift=DOWN * 0.1), run_time=0.5)
        self.until("can flip")
        self.play(ShowCreation(zig_path, rate_func=linear), LaggedStart(*[FadeIn(d, scale=0.5) for d in zig_dots], lag_ratio=0.12), FadeIn(flips), run_time=1.6)
        self.until("jitters")
        self.play(FadeIn(jitter), MoveAlongPath(pusher, zig_path), run_time=max(self.left(), 1.6), rate_func=linear)
        self.wait(0.2)

        ## A plan drawn as one piece commits. All sixteen positions go around the same side.
        one_piece = Drawing(board, DEMOS, seed_for(DEMOS, -1, start=90))
        commit = Text("drawn as one piece", font_size=30).set_color(COPY).move_to(heading)
        same_side = Text("all 16 on the same side", font_size=24).set_color(COPY).move_to(flips)
        self.play(FadeOut(VGroup(zig_path, zig_dots, flips, jitter)), pusher.animate.move_to(board.p(START)), ReplacementTransform(heading, commit), run_time=0.6)
        self.add(one_piece.mob)
        self.play(one_piece.run(), rate_func=linear, run_time=max(self.time_to("All sixteen"), 1.6))
        one_piece.still()
        self.playw(FadeIn(same_side, shift=UP * 0.1), LaggedStart(*[Indicate(d, color=WHITE, scale_factor=1.5) for d in one_piece.mob[1]], lag_ratio=0.05), run_time=1.0, wait=0.3)


class replan(Narrated, InteractiveScene, Scene2D):
    def construct(self):
        board = Board((-3.3, -0.2))
        table, target, block, pusher = board.scene()

        ## But a plan can go stale. So the robot carries out only the first eight moves, then
        ## looks again and draws a fresh plan from where it is.
        first = plan_mob(board, LEFT_PLAN, COPY)
        strip = cells(16, COPY, side=0.26, buff=0.04, opacity=0.6).move_to([3.3, 0.9, 0])
        strip_label = Text("the plan", font_size=22).set_color(COPY).next_to(strip, UP, buff=0.25)
        do = Brace(strip[:8], DOWN, buff=0.12).set_color(COPY)
        do_label = Text("carry out 8", font_size=20).set_color(COPY).next_to(do, DOWN, buff=0.1)
        drop = Brace(strip[8:], DOWN, buff=0.12).set_color(GREY_B)
        drop_label = Text("drop 8", font_size=20).set_color(GREY_B).next_to(drop, DOWN, buff=0.1)
        cam = webcam().scale(1.2).move_to(board.p(2.05, 2.45) + UP * 0.25)
        self.play(FadeIn(VGroup(table, target, block, pusher)), FadeIn(first, lag_ratio=0.05), FadeIn(strip, lag_ratio=0.05), FadeIn(strip_label), FadeIn(cam), run_time=0.9)
        self.until("only the first eight")
        self.play(GrowFromCenter(do), FadeIn(do_label), GrowFromCenter(drop), FadeIn(drop_label), strip[8:].animate.set_fill(GREY_D, 0.4).set_stroke(GREY_C), run_time=0.7)
        route = VMobject().set_points_smoothly([board.p(q) for q in LEFT_PLAN[:8]])
        self.play(MoveAlongPath(pusher, route), LaggedStart(*[FadeOut(d) for d in first[1][:8]], lag_ratio=1), run_time=1.4, rate_func=linear)
        self.until("looks again")
        self.play(Flash(cam.get_center(), color=WHITE, flash_radius=0.4, line_length=0.15), FadeOut(first[0]), FadeOut(first[1][8:]), run_time=0.6)
        rest = resample(LEFT_PLAN[7:])
        fresh = Drawing(board, [rest, rest + np.array([0.04, 0.0]), rest - np.array([0.04, 0.0])], seed=3)
        self.until("draws a fresh plan")
        self.add(fresh.mob)
        new_strip = cells(16, COPY, side=0.26, buff=0.04, opacity=0.6).move_to(strip)
        self.play(fresh.run(), FadeOut(VGroup(do, do_label, drop, drop_label)), Transform(strip, new_strip), rate_func=linear, run_time=max(self.left(), 1.6))
        fresh.still()
        self.wait(0.2)

        ## Eight worked best on most tasks: long enough for smooth, consistent motion, short
        ## enough to react when something changes.
        axes = Axes(x_range=(0, 5, 1), y_range=(0, 1, 0.5), width=8.5, height=3.6, axis_config=dict(include_tip=False, stroke_color=GREY_B, tick_size=0.04))
        axes.move_to(DOWN * 0.2)
        names = VGroup(*[Text(n, font_size=20).set_color(GREY_B).next_to(axes.c2p(i, 0), DOWN, buff=0.15) for i, n in enumerate(("1", "2", "4", "8", "16", "32"))])
        x_title = Text("moves carried out before looking again", font_size=20).set_color(GREY_B).next_to(names, DOWN, buff=0.2)
        y_title = Text("success", font_size=20).set_color(GREY_B).next_to(axes.c2p(0, 1), UP, buff=0.2)
        hump = VMobject().set_points_smoothly([axes.c2p(i, v) for i, v in enumerate((0.55, 0.72, 0.86, 0.96, 0.78, 0.45))]).set_stroke(COPY, 4)
        peak = Dot(axes.c2p(3, 0.96), radius=0.1).set_fill(COPY, 1)
        peak_label = Text("8", font_size=32).set_color(COPY).next_to(peak, UP, buff=0.2)
        too_short = Text("too few: inconsistent, jittery", font_size=20).set_color(GREY_A).move_to(axes.c2p(0.15, 0.3), aligned_edge=LEFT)
        too_long = Text("too many: slow to react", font_size=20).set_color(GREY_A).move_to(axes.c2p(5, 0.18), aligned_edge=RIGHT)
        source = note("schematic; the measured trade-off is the paper's Fig. 5").to_edge(DOWN, buff=0.25)
        self.play(FadeOut(VGroup(table, target, block, pusher, fresh.mob, strip, strip_label, cam)), run_time=0.5)
        self.play(FadeIn(VGroup(axes, names, x_title, y_title)), FadeIn(source), run_time=0.6)
        self.play(ShowCreation(hump), run_time=1.0)
        self.play(FadeIn(peak, scale=0.5), FadeIn(peak_label, shift=UP * 0.1), run_time=0.5)
        self.until("long enough")
        self.play(FadeIn(too_short, shift=UP * 0.1), run_time=0.5)
        self.until("short enough")
        self.playw(FadeIn(too_long, shift=UP * 0.1), wait=0.3)

        ## It's a close relative of action chunking in ACT, which came out weeks later. Both
        ## predict a run of actions instead of one.
        ours = VGroup(
            Text("Diffusion Policy", font_size=30).set_color(COPY),
            Text("March 2023", font_size=18).set_color(GREY_B),
            Text("plans 16 moves, carries out 8, looks again", font_size=20),
        ).arrange(DOWN, buff=0.15)
        act = VGroup(
            Text("ACT", font_size=30).set_color(COPY),
            Text("April 2023", font_size=18).set_color(GREY_B),
            Text("predicts chunks of 100, averages the overlaps", font_size=20),
        ).arrange(DOWN, buff=0.15)
        boxes = VGroup()
        for group in (ours, act):
            box = RoundedRectangle(width=5.8, height=2.0, corner_radius=0.15).set_stroke(COPY, 1.5).set_fill(COPY, 0.06)
            group.move_to(box)
            boxes.add(VGroup(box, group))
        boxes.arrange(RIGHT, buff=0.5).move_to(UP * 0.9)
        run = cells(12, COPY, side=0.32, buff=0.05).move_to(DOWN * 1.4)
        run_label = Text("both: a run of actions, not one", font_size=26).next_to(run, DOWN, buff=0.35)
        self.play(FadeOut(VGroup(axes, names, x_title, y_title, hump, peak, peak_label, too_short, too_long, source)), run_time=0.5)
        self.play(FadeIn(boxes[0], shift=UP * 0.15), run_time=0.6)
        self.until("ACT")
        self.play(FadeIn(boxes[1], shift=UP * 0.15), run_time=0.6)
        self.until("Both predict")
        self.playw(FadeIn(run, lag_ratio=0.08), FadeIn(run_label, shift=UP * 0.1), run_time=0.9, wait=0.3)

        ## Drawing takes time, so speed matters. Training uses a hundred denoising steps. On the
        ## real robot, a shortcut called DDIM cut that to ten, about a tenth of a second on a
        ## gaming graphics card.
        hundred = VGroup(*[Line(DOWN * 0.25, UP * 0.25) for _ in range(100)]).arrange(RIGHT, buff=0.07).set_stroke(GREY_A, 2)
        hundred.move_to(UP * 1.4)
        hundred_label = Text("in training: 100 denoising steps", font_size=24).next_to(hundred, UP, buff=0.3)
        ten = VGroup(*[RoundedRectangle(width=0.45, height=0.5, corner_radius=0.06) for _ in range(10)]).arrange(RIGHT, buff=0.12)
        ten.set_stroke(COPY, 2).set_fill(COPY, 0.4).move_to(DOWN * 0.9)
        ten_label = Text("on the real robot, with DDIM: 10 steps", font_size=24).set_color(COPY).next_to(ten, UP, buff=0.3)
        time = VGroup(
            Text("about 0.1 seconds", font_size=36).set_color(COPY),
            Text("on one RTX 3080", font_size=20).set_color(GREY_A),
        ).arrange(DOWN, buff=0.1).next_to(ten, DOWN, buff=0.45)
        self.play(FadeOut(VGroup(boxes, run, run_label)), run_time=0.5)
        self.until("Training uses")
        self.play(ShowCreation(hundred, lag_ratio=0.5), FadeIn(hundred_label), run_time=1.0)
        self.until("a shortcut")
        self.play(FadeIn(ten_label), LaggedStart(*[FadeIn(t, scale=0.6) for t in ten], lag_ratio=0.1), run_time=1.0)
        self.until("a tenth")
        self.playw(FadeIn(time, shift=UP * 0.15), wait=0.4)


class results(Narrated, InteractiveScene, Scene2D):
    def construct(self):
        ## On a real arm pushing a real T, Diffusion Policy succeeded nineteen times out of
        ## twenty. The best earlier methods managed four, and none.
        heading = Text("real Push-T: successes in 20 tries", font_size=36).to_edge(UP, buff=0.5)
        chart = bars_chart([19, 4, 0], ["Diffusion Policy", "LSTM-GMM", "IBC"], [COPY, GREY_B, GREY_B], height=3.6, width=1.1, buff=1.4)
        chart.move_to(DOWN * 0.3)
        top = DashedLine(chart[0][0].get_corner(UL) + LEFT * 0.4, chart[-1][0].get_corner(UR) + RIGHT * 0.4, dash_length=0.1).set_stroke(GREY_B, 1.5)
        top_label = Text("20", font_size=20).set_color(GREY_B).next_to(top, RIGHT, buff=0.15)
        rule = note("a success: the T ends up on the target at least as well as in the worst demonstration", 16).to_edge(DOWN, buff=0.3)
        self.play(FadeIn(heading, shift=DOWN * 0.15), *[FadeIn(VGroup(c[0], c[2])) for c in chart], ShowCreation(top), FadeIn(top_label), FadeIn(rule), run_time=0.8)
        self.until("nineteen")
        self.play(GrowFromEdge(chart[0].bar, DOWN), FadeIn(chart[0].number, shift=UP * 0.1), run_time=0.7)
        self.until("managed four")
        self.play(GrowFromEdge(chart[1].bar, DOWN), FadeIn(chart[1].number, shift=UP * 0.1), run_time=0.5)
        self.until("and none")
        self.playw(FadeIn(chart[2].number, shift=UP * 0.1), wait=0.4)

        ## Then the researchers interfered. A hand waved in front of the camera for three
        ## seconds, and it kept going. They slid the block mid-push, and it re-planned to push
        ## from the other side.
        board = Board((-3.0, -0.2))
        table, target, block, pusher = board.scene()
        cam = webcam().scale(1.3).move_to(board.p(2.0, 2.5) + UP * 0.3)
        view = VGroup(
            DashedLine(cam.get_bottom(), board.p(-2.3, -1.9), dash_length=0.1),
            DashedLine(cam.get_bottom(), board.p(2.3, -1.9), dash_length=0.1),
        ).set_stroke(GREY_B, 1, opacity=0.5)
        waver = hand(size=0.9).move_to(cam.get_center() + LEFT * 0.1 + DOWN * 0.15)
        events = VGroup(
            Text("a hand in front of the camera, 3 seconds", font_size=22).set_color(EXPERT),
            Text("kept going", font_size=22).set_color(COPY),
        ).arrange(DOWN, buff=0.15, aligned_edge=LEFT).move_to([3.4, 1.6, 0], aligned_edge=LEFT).shift(LEFT * 1.6)
        route = VMobject().set_points_smoothly([board.p(q) for q in LEFT_PLAN])
        self.play(FadeOut(VGroup(heading, chart, top, top_label, rule)), run_time=0.5)
        self.play(FadeIn(VGroup(table, target, block, pusher, cam, view)), run_time=0.6)
        self.until("A hand waved")
        wave = ValueTracker(0.0)
        base = waver.get_center().copy()  # get_center() is a live view of the bounding box
        waver.add_updater(lambda m: m.move_to(base + RIGHT * 0.35 * np.sin(TAU * wave.get_value())))
        self.add(waver)
        self.play(FadeIn(events[0], shift=UP * 0.1), view.animate.set_stroke(opacity=0.15), run_time=0.4)
        self.play(wave.animate.set_value(3), MoveAlongPath(pusher, route), rate_func=linear, run_time=3.0)
        waver.clear_updaters()
        self.play(FadeOut(waver), view.animate.set_stroke(opacity=0.5), FadeIn(events[1], shift=UP * 0.1), run_time=0.4)
        # It starts pushing; then the block is slid up past the target
        self.play(pusher.animate.shift(UP * 0.08), run_time=0.15)
        self.play(VGroup(pusher, block).animate.shift(UP * 0.5 * board.scale), run_time=0.7)
        slide = hand(size=0.8).move_to(board.p(-1.6, 0.1))
        slid = Text("block slid mid-push", font_size=22).set_color(EXPERT).next_to(events, DOWN, buff=0.45).align_to(events, LEFT)
        self.until("They slid")
        self.play(FadeIn(slide, shift=RIGHT * 0.2), FadeIn(slid, shift=UP * 0.1), run_time=0.4)
        self.play(block.animate.shift(UP * 0.75 * board.scale), slide.animate.shift(UP * 0.75 * board.scale), run_time=0.6)
        self.play(FadeOut(slide), run_time=0.3)
        now = np.array([0.0, -1.45 + 0.08 + 0.5])
        around = resample([tuple(now), (0.85, -0.55), (1.6, 0.6), (1.62, 1.75), (1.05, 2.42), (0.3, 2.33)])
        replan_draw = Drawing(board, [around, around + np.array([0.04, 0.0])], seed=8)
        other = Text("re-planned: push from the other side", font_size=22).set_color(COPY).next_to(slid, DOWN, buff=0.15).align_to(slid, LEFT)
        self.until("re-planned")
        self.add(replan_draw.mob)
        self.play(replan_draw.run(), FadeIn(other, shift=UP * 0.1), rate_func=linear, run_time=1.2)
        replan_draw.still()
        path2 = VMobject().set_points_smoothly([board.p(q) for q in around])
        self.play(MoveAlongPath(pusher, path2), FadeOut(replan_draw.mob), run_time=max(self.left() - 0.6, 1.2))
        self.play(VGroup(pusher, block).animate.shift(DOWN * 0.45 * board.scale), run_time=0.6)

        ## And when they moved the block as the robot was leaving, it turned back and fixed
        ## it, something no demonstration had shown.
        block2 = board.block(shift=(0, LIFT))
        pusher2 = board.pusher(where=(0, -1.45 + LIFT + 0.08))
        zone = DashedVMobject(Rectangle(width=0.95, height=0.85).move_to(board.p(1.85, -1.5)), num_dashes=24).set_stroke(GREY_A, 1.5)
        zone_label = Text("end zone", font_size=18).set_color(GREY_A).next_to(zone, UP, buff=0.1)
        self.play(
            FadeOut(VGroup(events, slid, other, cam, view)),
            FadeOut(pusher), ReplacementTransform(block, block2), FadeIn(pusher2),
            run_time=0.6,
        )
        self.add(table, target, block2, pusher2)
        self.play(FadeIn(zone), FadeIn(zone_label), run_time=0.4)
        leaving = VMobject().set_points_smoothly([board.p(q) for q in ((0, -0.57), (0.5, -0.9), (0.95, -1.15))])
        self.until("as the robot was leaving")
        self.play(MoveAlongPath(pusher2, leaving), run_time=0.8, rate_func=linear)
        nudge = hand(size=0.8).move_to(board.p(1.55, 0.9))
        self.play(FadeIn(nudge, shift=LEFT * 0.2), run_time=0.3)
        self.play(block2.animate.shift(LEFT * 0.7 * board.scale), nudge.animate.shift(LEFT * 0.7 * board.scale), run_time=0.6)
        self.play(FadeOut(nudge), run_time=0.3)
        back = [(0.95, -1.15), (0.2, -1.55), (-0.75, -1.4), (-1.35, -0.8), (-1.15, -0.05)]
        fix = Drawing(board, [resample(back), resample(back) + np.array([0.0, 0.04])], seed=4)
        self.until("turned back")
        self.add(fix.mob)
        self.play(fix.run(), rate_func=linear, run_time=1.0)
        fix.still()
        path3 = VMobject().set_points_smoothly([board.p(q) for q in resample(back)])
        self.play(MoveAlongPath(pusher2, path3), FadeOut(fix.mob), run_time=1.0)
        self.play(VGroup(pusher2, block2).animate.shift(RIGHT * 0.7 * board.scale), run_time=0.6)
        never = card("never demonstrated", COPY, 26).move_to([3.0, 0.6, 0])
        self.until("no demonstration")
        self.playw(FadeIn(never, shift=UP * 0.15), Flash(block2.get_center(), color=COPY, flash_radius=0.6), run_time=0.6, wait=0.2)
        away = VMobject().set_points_smoothly([board.p(q) for q in ((-0.45, -0.05), (-0.65, -0.85), (0.6, -1.45), (1.85, -1.5))])
        self.play(MoveAlongPath(pusher2, away), run_time=0.9)

        ## It flipped mugs into place eighteen times in twenty, and poured and spread pizza
        ## sauce nearly as well as a person. The older method it was compared with failed
        ## every try.
        tiles = VGroup()
        for picture, title, result in (
            (mug(), "flip a mug into place", "18 of 20"),
            (VGroup(pizza(), ladle().shift(UP * 0.55 + RIGHT * 0.55)), "pour sauce", "0.74 · a person 0.79"),
            (VGroup(pizza(spiral=True)), "spread sauce", "0.77 · a person 0.79"),
        ):
            frame = RoundedRectangle(width=3.9, height=3.6, corner_radius=0.15).set_stroke(GREY_B, 1.5).set_fill(GREY_E, 0.35)
            picture.move_to(frame.get_center() + UP * 0.6)
            name = Text(title, font_size=24).move_to(frame.get_center() + DOWN * 0.55)
            score = Text(result, font_size=22).set_color(COPY).move_to(frame.get_center() + DOWN * 1.05)
            tiles.add(VGroup(frame, picture, name, score))
        tiles.arrange(RIGHT, buff=0.35).move_to(UP * 0.35)
        scale_note = note("sauce: how well the sauce covers the right area, against a person's demonstrations", 16).next_to(tiles, DOWN, buff=0.25)
        zeros = VGroup(*[Text("LSTM-GMM: 0 successes", font_size=20).set_color(FAIL).next_to(t, DOWN, buff=0.75) for t in tiles])
        self.play(FadeOut(VGroup(table, target, block2, pusher2, zone, zone_label, never)), run_time=0.5)
        self.play(FadeIn(tiles[0], shift=UP * 0.15), run_time=0.6)
        self.until("poured")
        self.play(FadeIn(tiles[1], shift=UP * 0.15), run_time=0.6)
        self.until("spread")
        self.play(FadeIn(tiles[2], shift=UP * 0.15), FadeIn(scale_note), run_time=0.6)
        self.until("The older method")
        self.playw(LaggedStart(*[FadeIn(z, shift=UP * 0.1) for z in zeros], lag_ratio=0.2), run_time=0.9, wait=0.3)

        ## With two arms, it turned an egg beater, unrolled a mat and folded a T-shirt, with no
        ## extra tuning.
        jobs = VGroup()
        for picture, title, result in ((egg_beater(), "turn an egg beater", "11 of 20"), (rolled_mat(), "unroll a mat", "15 of 20"), (t_shirt(), "fold a T-shirt", "15 of 20")):
            frame = RoundedRectangle(width=3.9, height=3.4, corner_radius=0.15).set_stroke(GREY_B, 1.5).set_fill(GREY_E, 0.35)
            picture.move_to(frame.get_center() + UP * 0.55)
            name = Text(title, font_size=24).move_to(frame.get_center() + DOWN * 0.6)
            score = Text(result, font_size=22).set_color(COPY).move_to(frame.get_center() + DOWN * 1.1)
            jobs.add(VGroup(frame, picture, name, score))
        jobs.arrange(RIGHT, buff=0.35).move_to(UP * 0.2)
        two = Text("two arms", font_size=34).to_edge(UP, buff=0.45)
        same = Text("the same settings as every other task: no extra tuning", font_size=24).set_color(GREY_A).next_to(jobs, DOWN, buff=0.45)
        self.play(FadeOut(VGroup(tiles, scale_note, zeros)), run_time=0.5)
        self.play(FadeIn(two, shift=DOWN * 0.1), FadeIn(jobs[0], shift=UP * 0.15), run_time=0.6)
        self.until("unrolled")
        self.play(FadeIn(jobs[1], shift=UP * 0.15), run_time=0.5)
        self.until("folded")
        self.play(FadeIn(jobs[2], shift=UP * 0.15), run_time=0.5)
        self.until("no extra")
        self.playw(FadeIn(same, shift=UP * 0.1), wait=0.4)


class outro(Narrated, InteractiveScene, Scene2D):
    def construct(self):
        ## The limits: it's still copying, so it's only as good as its demonstrations. And
        ## drawing a plan takes more computing than a single guess, which can be too slow for
        ## the fastest control.
        heading = Text("the limits", font_size=40).to_edge(UP, buff=0.55)
        points = VGroup(
            Text("still copying: only as good as its demonstrations", font_size=28),
            Text("more computing than a single guess", font_size=28),
            Text("can be too slow for the fastest control", font_size=28),
        ).arrange(DOWN, buff=0.5, aligned_edge=LEFT).move_to(UP * 0.1)
        bullets = VGroup(*[Dot(radius=0.06).set_fill(GREY_B, 1).next_to(p, LEFT, buff=0.3) for p in points])
        self.play(FadeIn(heading, shift=DOWN * 0.15))
        self.until("still copying")
        self.play(FadeIn(points[0], shift=RIGHT * 0.15), FadeIn(bullets[0]))
        self.until("more computing")
        self.play(FadeIn(points[1], shift=RIGHT * 0.15), FadeIn(bullets[1]))
        self.until("too slow")
        self.playw(FadeIn(points[2], shift=RIGHT * 0.15), FadeIn(bullets[2]), wait=0.3)

        ## But the recipe spread. UMI, from the same group, used Diffusion Policy for everything
        ## it learned from a handheld gripper. Octo gave a general robot model a diffusion head.
        umi = VGroup(
            gripper().scale(1.1),
            VGroup(
                Text("UMI", font_size=36).set_color(COPY),
                Text("Chi et al., 2024", font_size=18).set_color(GREY_B),
                Text("data from a handheld gripper,", font_size=22),
                Text("Diffusion Policy for every task", font_size=22),
            ).arrange(DOWN, buff=0.12, aligned_edge=LEFT),
        ).arrange(RIGHT, buff=0.5)
        octo = VGroup(
            network(COPY, 1.3, 1.0),
            VGroup(
                Text("Octo", font_size=36).set_color(COPY),
                Text("Octo Model Team, 2024", font_size=18).set_color(GREY_B),
                Text("a general robot model,", font_size=22),
                Text("with a diffusion head", font_size=22),
            ).arrange(DOWN, buff=0.12, aligned_edge=LEFT),
        ).arrange(RIGHT, buff=0.5)
        VGroup(umi, octo).arrange(RIGHT, buff=1.4).move_to(DOWN * 0.1)
        self.play(FadeOut(VGroup(heading, points, bullets)), run_time=0.5)
        self.until("UMI")
        self.play(FadeIn(umi, shift=UP * 0.15), run_time=0.8)
        self.until("Octo")
        self.playw(FadeIn(octo, shift=UP * 0.15), run_time=0.8, wait=0.3)

        ## And pi zero and Groot make their actions with flow matching, which the pi zero paper
        ## calls a variant of diffusion.
        later = VGroup(
            card("π0 · Physical Intelligence · 2024", COPY, 26, width=6.4, height=0.8),
            card("GR00T N1 · NVIDIA · 2025", COPY, 26, width=6.4, height=0.8),
        ).arrange(DOWN, buff=0.35).move_to(UP * 0.7)
        quote = VGroup(
            Text("“flow matching (a variant of diffusion)”", font_size=28),
            Text("Black et al., π0, 2024", font_size=18).set_color(GREY_B),
        ).arrange(DOWN, buff=0.12).next_to(later, DOWN, buff=0.6)
        self.play(FadeOut(VGroup(umi, octo)), run_time=0.5)
        self.play(LaggedStart(*[FadeIn(c, shift=UP * 0.15) for c in later], lag_ratio=0.4), run_time=1.0)
        self.until("calls a variant")
        self.playw(FadeIn(quote, shift=UP * 0.15), wait=0.4)

        ## Copying people was never about finding the one right move. There are usually many.
        ## Diffusion Policy lets a robot pick one, and commit.
        board = Board((-3.3, -0.2))
        table, target, block, pusher = board.scene()
        demos = VGroup(*[smooth_line(board, d, EXPERT, 2.5).set_stroke(opacity=0.7) for d in DEMOS])
        lines = VGroup(
            Text("Not one right move.", font_size=40),
            Text("Many good ones.", font_size=40).set_color(EXPERT),
            Text("Pick one, and commit.", font_size=40).set_color(COPY),
        ).arrange(DOWN, buff=0.45, aligned_edge=LEFT).move_to([2.9, 0.3, 0])
        final = Drawing(board, DEMOS, seed_for(DEMOS, 1, start=120))
        self.play(FadeOut(VGroup(later, quote)), run_time=0.5)
        self.play(FadeIn(VGroup(table, target, block, pusher)), FadeIn(lines[0], shift=UP * 0.15), run_time=0.7)
        self.until("There are usually many")
        self.play(LaggedStart(*[ShowCreation(d) for d in demos], lag_ratio=0.15), FadeIn(lines[1], shift=UP * 0.15), run_time=1.1)
        self.until("pick one")
        self.add(final.mob)
        self.play(final.run(), Transform(demos, dim(demos, 0.35)), FadeIn(lines[2], shift=UP * 0.15), rate_func=linear, run_time=1.6)
        final.still()
        route = VMobject().set_points_smoothly([board.p(q) for q in final.frames[-1]])
        self.play(MoveAlongPath(pusher, route), run_time=1.6)
        self.play(pusher.animate.shift(UP * 0.08), run_time=0.15)
        self.play(VGroup(pusher, block).animate.shift(UP * LIFT * board.scale), run_time=0.8)
        self.wait(0.8)
        # End card, with no narration over it: where the ideas come from
        sources = VGroup(
            Text("Chi, Xu, Feng, Cousineau, Du, Burchfiel, Tedrake & Song, Diffusion Policy: Visuomotor Policy Learning via Action Diffusion (2023)", font_size=17),
            Text("Ho, Jain & Abbeel, DDPM (2020) · Chi et al., UMI (2024) · Octo Model Team, Octo (2024) · Black et al., π0 (2024) · NVIDIA, GR00T N1 (2025)", font_size=17),
        ).set_color(GREY_B).arrange(DOWN, buff=0.14).to_edge(DOWN, buff=0.35)
        self.playw(FadeIn(sources, shift=UP * 0.2), wait=3)
