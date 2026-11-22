"""RT-2 (Brohan et al., Google DeepMind, 2023), explained: what if a robot's moves were just
words? A vision-language model is taught to answer in robot actions, written as numbers.

Each class is one clip. Each `##` line is the narration for the beat below it.
The voice sets the timing: a beat lasts at least as long as its line, and
self.until("words") cues an animation to the moment those words are spoken.

Render order: intro, words, recipe, results, emergent, outro

Numbers are from arXiv 2307.15818v1: Sec. 3.2 (actions as tokens), 3.3 (size and speed),
Appendix B (data mix), Tables 4, 5 and 6 (results), Fig. 7 (chain of thought), Sec. 5 and
Appendix G (limits). The action strings shown are the real ones printed in Fig. 7.
"""

from manimlib import *
from raenimgl import *
from narration import Narrated
from random import seed

seed(41)
np.random.seed(41)

# The series' colours: warm for people and the demonstrations they give, mint for the model.
# Blue is new here: what comes from the web (pictures, captions, questions).
EXPERT = "#FF9F5A"
COPY = MINT
WEB = "#7FB2FF"
FAIL = "#E06C6C"
TABLE = "#121417"
PANEL = "#2A2D33"

# Real RT-2 outputs, from the paper's Fig. 7 and Sec. 4.4
DRINK = [1, 143, 129, 123, 145, 114, 115, 127]  # "Bring me a drink." Plan: pick 7up can.
ROCKS = [1, 129, 138, 122, 132, 135, 106, 127]  # "I need to hammer a nail ..." Rocks.
HUNGRY = [1, 128, 124, 136, 121, 158, 111, 255]  # "I'm hungry." Plan: pick rxbar chocolate.
SLOTS = ["stop?", "x", "y", "z", "roll", "pitch", "yaw", "grip"]


# ---------------------------------------------------------------- general pieces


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


def model_box(label="vision-language model", color=WEB, width=2.6, height=1.7):
    """The network, with its name under it. recolor() turns it from a VLM into a VLA."""
    net = network(color, width, height)
    name = Text(label, font_size=22).set_color(color).next_to(net, DOWN, buff=0.18)
    return VGroup(net, name)


def token(text, color, font_size=24, height=0.5, pad=0.24, fill=0.14):
    label = Text(text, font_size=font_size)
    box = RoundedRectangle(width=max(label.get_width() + pad, height * 0.9), height=height, corner_radius=0.08)
    box.set_stroke(color, 1.5).set_fill(color, fill)
    label.move_to(box)
    group = VGroup(box, label)
    group.box, group.label = box, label
    return group


def tokens(words, color, font_size=24, buff=0.08, height=0.5):
    return VGroup(*[token(str(w), color, font_size, height) for w in words]).arrange(RIGHT, buff=buff)


def bars_chart(values, labels, colors, height=3.0, width=0.62, buff=0.55, top=100, texts=None, font_size=20):
    """Vertical bars, out of `top`, with a label under each and the value above."""
    group = VGroup()
    for k, (value, label, color) in enumerate(zip(values, labels, colors)):
        frame = Rectangle(width=width, height=height).set_stroke(GREY_D, 1).set_fill(GREY_E, 0.4)
        bar = Rectangle(width=width, height=max(height * value / top, 0.001)).set_stroke(width=0).set_fill(color, 0.9)
        bar.align_to(frame, DOWN)
        if " (" in label:
            main, extra = label.split(" (", 1)
            name = VGroup(Text(main, font_size=font_size).set_color(GREY_A), Text("(" + extra, font_size=font_size - 3).set_color(GREY_B)).arrange(DOWN, buff=0.06)
        else:
            name = Text(label, font_size=font_size).set_color(GREY_A)
        name.next_to(frame, DOWN, buff=0.18)
        number = Text(texts[k] if texts else f"{value}%", font_size=28).set_color(color).next_to(bar, UP, buff=0.1)
        column = VGroup(frame, bar, name, number)
        column.bar, column.number, column.name = bar, number, name
        group.add(column)
    group.arrange(RIGHT, buff=buff, aligned_edge=UP)
    for column in group:  # line the frames up, whatever their labels
        column.shift(UP * (group[0][0].get_bottom()[1] - column[0].get_bottom()[1]))
    return group


def grow(column):
    return [GrowFromEdge(column.bar, DOWN), FadeIn(column.number, shift=UP * 0.1)]


def arrow(start, end, color=GREY_B, width=3):
    return Arrow(start, end, buff=0.12, stroke_width=width, max_tip_length_to_length_ratio=0.18).set_color(color)


# ---------------------------------------------------------------- things on the table (seen from above)


def tabletop(width=4.2, height=2.8):
    return RoundedRectangle(width=width, height=height, corner_radius=0.18).set_fill(TABLE, 1).set_stroke(GREY_D, 2)


def apple(color="#D94A3D"):
    body = Circle(radius=0.26).set_fill(color, 1).set_stroke(interpolate_color(color, BLACK, 0.35), 2)
    stem = Line(ORIGIN, UP * 0.12 + RIGHT * 0.03).set_stroke("#6B4A2B", 3).move_to(body.get_top() + DOWN * 0.03)
    leaf = Ellipse(width=0.17, height=0.08).set_fill("#5FAF4E", 1).set_stroke(width=0).rotate(0.5)
    leaf.next_to(stem, RIGHT, buff=-0.02).shift(UP * 0.02)
    return VGroup(body, stem, leaf)


def strawberry():
    t = np.linspace(0, TAU, 60)
    body = Polygon(*[np.array([0.24 * np.sin(a) * abs(np.sin(a / 2)) ** 0.8, -0.3 * np.cos(a), 0]) for a in t])
    body.set_fill("#D7363F", 1).set_stroke("#9E2129", 2)
    top = body.get_top()
    leaves = VGroup(*[Ellipse(width=0.2, height=0.07).set_fill("#4CAF50", 1).set_stroke(width=0).rotate(a).move_to(top + 0.08 * np.array([np.cos(a), np.sin(a), 0])) for a in (0.3, 1.2, 1.9, 2.8)])
    seeds = VGroup(*[Dot(radius=0.02).set_fill("#F5D76E", 1).move_to(body.get_center() + np.array([x, y, 0])) for x, y in ((-0.08, 0.1), (0.08, 0.08), (0.0, -0.02), (-0.1, -0.08), (0.09, -0.1), (0.0, -0.18))])
    return VGroup(body, seeds, leaves)


def rock(color="#8A8F98"):
    pts = [(0.32, 0.05), (0.2, 0.25), (-0.08, 0.28), (-0.3, 0.12), (-0.32, -0.1), (-0.12, -0.25), (0.17, -0.23)]
    return Polygon(*[np.array([x, y, 0]) for x, y in pts]).set_fill(color, 1).set_stroke(interpolate_color(color, BLACK, 0.4), 2)


def can(color, bolt=False):
    rim = Circle(radius=0.23).set_fill(color, 1).set_stroke(interpolate_color(color, WHITE, 0.45), 2.5)
    lid = Circle(radius=0.16).set_fill("#B9BEC6", 1).set_stroke("#80858D", 1.5)  # a silver lid, so a can never reads as an apple
    tab = RoundedRectangle(width=0.11, height=0.07, corner_radius=0.02).set_fill("#80858D", 1).set_stroke(width=0).move_to(lid.get_center() + UP * 0.07)
    group = VGroup(rim, lid, tab)
    if bolt:
        mark = Polygon(*[np.array(p + (0,)) for p in ((0.03, 0.12), (-0.07, -0.01), (0.0, -0.01), (-0.03, -0.13), (0.07, 0.02), (0.0, 0.02))])
        group.add(mark.set_fill("#F5D33B", 1).set_stroke(width=0).move_to(lid.get_center() + DOWN * 0.02))
    return group


COKE, SEVENUP, ENERGY = "#C8312B", "#3BA55C", "#26263A"


def bowl(color=GREY_B, r=0.55):
    outer = Circle(radius=r).set_fill(color, 0.22).set_stroke(color, 3)
    inner = Circle(radius=r * 0.78).set_fill(BLACK, 0.25).set_stroke(color, 1, opacity=0.5)
    return VGroup(outer, inner)


def cup(color):
    body = Circle(radius=0.26).set_fill(color, 0.55).set_stroke(color, 3)
    inner = Circle(radius=0.18).set_fill(interpolate_color(color, BLACK, 0.55), 1).set_stroke(width=0)
    handle = RoundedRectangle(width=0.17, height=0.1, corner_radius=0.03).set_fill(color, 1).set_stroke(width=0).next_to(body, RIGHT, buff=-0.03)
    return VGroup(handle, body, inner)


def number_card(n):
    square = RoundedRectangle(width=0.62, height=0.62, corner_radius=0.06).set_fill("#E8E8E8", 0.92).set_stroke(GREY_B, 1)
    return VGroup(square, Text(str(n), font_size=32).set_color(BLACK).move_to(square))


def heart(color="#E0607E", size=0.32):
    t = np.linspace(0, TAU, 80)
    pts = [np.array([16 * np.sin(a) ** 3, 13 * np.cos(a) - 5 * np.cos(2 * a) - 2 * np.cos(3 * a) - np.cos(4 * a), 0]) / 16 * size for a in t]
    return Polygon(*pts).set_fill(color, 1).set_stroke(width=0)


def photo(glasses=False, tint=GREY_B):
    """A printed photo of a person, lying on the table."""
    frame = RoundedRectangle(width=0.8, height=0.95, corner_radius=0.05).set_fill(PANEL, 1).set_stroke(GREY_A, 1.5)
    head = Circle(radius=0.17).set_fill(tint, 1).set_stroke(width=0).move_to(frame.get_center() + UP * 0.12)
    body = Arc(start_angle=0, angle=PI, radius=0.28).set_fill(tint, 1).set_stroke(width=0)
    body.move_to(frame.get_bottom() + UP * 0.16)
    group = VGroup(frame, body, head)
    if glasses:
        lenses = VGroup(*[Circle(radius=0.055).set_stroke("#111111", 2.5).move_to(head.get_center() + RIGHT * dx + UP * 0.02) for dx in (-0.07, 0.07)])
        group.add(lenses, Line(lenses[0].get_right(), lenses[1].get_left()).set_stroke("#111111", 2.5))
    return group


def fruit_bowl():
    b = bowl(GREY_B)
    orange = Circle(radius=0.17).set_fill("#F39C33", 1).set_stroke("#B86F1D", 1.5).move_to(b.get_center() + LEFT * 0.14 + UP * 0.08)
    lemon = Ellipse(width=0.34, height=0.24).set_fill("#F2D648", 1).set_stroke("#B39C25", 1.5).move_to(b.get_center() + RIGHT * 0.15 + DOWN * 0.1)
    return VGroup(b, orange, lemon)


def snack_bowl():
    b = bowl(GREY_B)
    bags = VGroup(*[RoundedRectangle(width=0.26, height=0.34, corner_radius=0.04).set_fill(c, 1).set_stroke(width=0).rotate(a).move_to(b.get_center() + v) for c, a, v in (("#5B8DEF", 0.3, LEFT * 0.13), ("#E5A03A", -0.4, RIGHT * 0.15 + DOWN * 0.05))])
    return VGroup(b, bags)


def gripper(color=GREY_A, size=1.0):
    """The robot's gripper from above, the arm coming in from the top. g.pin is the grasp point."""
    pin = Dot(ORIGIN, radius=0.001).set_opacity(0)
    fingers = VGroup(*[RoundedRectangle(width=0.1, height=0.4, corner_radius=0.04).set_fill(PANEL, 1).set_stroke(color, 2).move_to(RIGHT * dx + UP * 0.02) for dx in (-0.33, 0.33)])
    palm = RoundedRectangle(width=0.82, height=0.16, corner_radius=0.05).set_fill(PANEL, 1).set_stroke(color, 2).move_to(UP * 0.28)
    wrist = Line(UP * 0.36, UP * 1.4).set_stroke(color, 8)
    group = VGroup(wrist, palm, fingers, pin).scale(size, about_point=ORIGIN)
    group.pin = pin
    return group


def to(g, point):
    """Move a gripper so its grasp point lands on `point`."""
    return g.animate.shift(np.array(point) - g.pin.get_center())


def toy():
    corners = [(0.32 if k % 2 == 0 else 0.14) * np.array([np.cos(PI / 2 + k * PI / 5), np.sin(PI / 2 + k * PI / 5), 0]) for k in range(10)]
    return Polygon(*corners).set_fill("#F2C84B", 1).set_stroke("#B8922A", 2)


def checker(cols=5, rows=3, side=0.22):
    squares = VGroup(*[Square(side_length=side).set_stroke(width=0).set_fill(WHITE if (i + j) % 2 else "#C04848", 0.85) for j in range(rows) for i in range(cols)])
    return squares.arrange_in_grid(rows, cols, buff=0)


def monitor():
    screen = RoundedRectangle(width=0.9, height=0.56, corner_radius=0.04).set_fill("#1E3A5F", 1).set_stroke(GREY_A, 2)
    stand = Line(screen.get_bottom(), screen.get_bottom() + DOWN * 0.18).set_stroke(GREY_A, 3)
    foot = Line(LEFT * 0.22, RIGHT * 0.22).set_stroke(GREY_A, 3).move_to(stand.get_bottom())
    return VGroup(screen, stand, foot)


# ---------------------------------------------------------------- robots and the cloud


def robot_icon(color=EXPERT, size=1.0):
    body = RoundedRectangle(width=0.62, height=0.46, corner_radius=0.08).set_fill(color, 0.22).set_stroke(color, 2)
    wheels = VGroup(*[Circle(radius=0.08).set_fill(GREY_E, 1).set_stroke(color, 1.5).move_to(body.get_bottom() + RIGHT * dx) for dx in (-0.18, 0.18)])
    mast = Line(body.get_top(), body.get_top() + UP * 0.5).set_stroke(color, 3)
    head = RoundedRectangle(width=0.34, height=0.2, corner_radius=0.06).set_fill(color, 0.22).set_stroke(color, 2).next_to(mast, UP, buff=0)
    eye = Dot(radius=0.035).set_fill(color, 1).move_to(head)
    reach = VMobject().set_points_as_corners([mast.get_center(), mast.get_center() + RIGHT * 0.35 + UP * 0.12, mast.get_center() + RIGHT * 0.55 + DOWN * 0.18])
    reach.set_stroke(color, 3)
    return VGroup(body, wheels, mast, head, eye, reach).scale(size)


def cloud(color=GREY_C, width=3.2):
    puffs = VGroup(
        Circle(radius=0.55).shift(LEFT * 0.75), Circle(radius=0.75).shift(UP * 0.25), Circle(radius=0.5).shift(RIGHT * 0.85),
        RoundedRectangle(width=2.6, height=0.7, corner_radius=0.35).shift(DOWN * 0.2),
    )
    puffs.set_fill(interpolate_color(color, BLACK, 0.65), 1).set_stroke(width=0)  # opaque, so overlaps don't show
    return puffs.set_width(width)


class Arm:
    """A two-link arm seen from the side, drawn to reach for self.tip (an invisible dot that
    can be animated). self.grip opens the fingers, self.turn tilts the hand."""

    def __init__(self, base, color=GREY_A, l1=1.7, l2=1.5):
        self.base = np.array([base[0], base[1], 0.0])
        self.shoulder = self.base + UP * 1.1
        self.l1, self.l2, self.color = l1, l2, color
        self.tip = Dot(self.shoulder + np.array([1.9, -0.5, 0]), radius=0.001).set_opacity(0)
        self.grip = ValueTracker(0.0)
        self.turn = ValueTracker(0.0)
        self.mob = always_redraw(self.draw)

    def elbow(self):
        d = self.tip.get_center() - self.shoulder
        r = float(np.clip(np.linalg.norm(d), abs(self.l1 - self.l2) + 1e-3, self.l1 + self.l2 - 1e-3))
        a = np.arctan2(d[1], d[0])
        b = np.arccos(np.clip((self.l1 ** 2 + r ** 2 - self.l2 ** 2) / (2 * self.l1 * r), -1, 1))
        return self.shoulder + self.l1 * np.array([np.cos(a + b), np.sin(a + b), 0])

    def draw(self):
        c = self.color
        tip, elbow = self.tip.get_center(), self.elbow()
        foot = RoundedRectangle(width=1.1, height=0.3, corner_radius=0.06).set_fill(GREY_E, 1).set_stroke(c, 2).move_to(self.base)
        column = Line(self.base, self.shoulder).set_stroke(c, 11)
        upper = Line(self.shoulder, elbow).set_stroke(c, 9)
        lower = Line(elbow, tip).set_stroke(c, 7)
        w = 0.12 + 0.14 * self.grip.get_value()
        neck = Line(ORIGIN, DOWN * 0.22).set_stroke(c, 6)
        palm = Line(LEFT * (w + 0.05), RIGHT * (w + 0.05)).set_stroke(c, 6).shift(DOWN * 0.22)
        fingers = VGroup(*[Line(RIGHT * s * w + DOWN * 0.22, RIGHT * s * w + DOWN * 0.55).set_stroke(c, 5) for s in (-1, 1)])
        hand_ = VGroup(neck, palm, fingers).rotate(self.turn.get_value(), about_point=ORIGIN).shift(tip)
        joints = VGroup(*[Dot(p, radius=0.09).set_fill(GREY_E, 1).set_stroke(c, 2.5) for p in (self.shoulder, elbow, tip)])
        return VGroup(foot, column, upper, lower, hand_, joints)


# ------------------------------------------------------------------------ clips


SNIPPETS = [
    "a strawberry is a fruit", "rocks are hard and heavy", "hammer the nail in", "a grey donkey walks down the street",
    "the man with glasses", "two plus one is three", "a heart means love", "for when you're tired: an energy drink",
    "la manzana es roja", "a cat asleep on a sofa", "fruit goes in the fruit bowl", "the sign says stop",
]


def snippet_cloud():
    rng = np.random.default_rng(3)
    group = VGroup()
    for k, text in enumerate(SNIPPETS):
        row, col = divmod(k, 4)
        t = Text(text, font_size=22).set_color(WEB)
        t.move_to([-4.9 + 3.3 * col + rng.uniform(-0.35, 0.35), 2.4 - 1.35 * row + rng.uniform(-0.25, 0.25), 0])
        group.add(t)
    return group


def picture(scale=1.0):
    """The table from the intro: a strawberry, an apple and a rock."""
    table = tabletop(4.2, 2.8)
    s = strawberry().move_to(table.get_center() + LEFT * 1.2 + UP * 0.35)
    a = apple().move_to(table.get_center() + LEFT * 0.05 + DOWN * 0.55)
    r = rock().move_to(table.get_center() + RIGHT * 1.15 + UP * 0.3)
    group = VGroup(table, s, a, r).scale(scale)
    group.table, group.strawberry, group.apple, group.rock = table, s, a, r
    return group


class intro(Narrated, InteractiveScene, Scene2D):
    def construct(self):
        ## Language models have read much of the internet. Show one a photo, and it can tell you
        ## which fruit is the strawberry, or that a rock could stand in for a hammer.
        words = snippet_cloud()
        model = model_box().move_to([-4.3, 0.2, 0])
        pic = picture().move_to([2.4, 1.0, 0])
        q1 = Text("Which one is the strawberry?", font_size=26).set_color(GREY_A)
        q2 = Text("What could stand in for a hammer?", font_size=26).set_color(GREY_A)
        a2 = Text("The rock.", font_size=26).set_color(WEB)
        VGroup(q1, VGroup(q2, a2).arrange(RIGHT, buff=0.3)).arrange(DOWN, buff=0.35, aligned_edge=LEFT).next_to(pic, DOWN, buff=0.5)
        ring1 = Circle(radius=0.42).set_stroke(WEB, 3).move_to(pic.strawberry)
        ring2 = Circle(radius=0.45).set_stroke(WEB, 3).move_to(pic.rock)
        self.play(LaggedStart(*[FadeIn(w, shift=UP * 0.1) for w in words], lag_ratio=0.08), run_time=1.6)
        self.play(
            LaggedStart(*[w.animate.scale(0.2).move_to(model[0]).set_opacity(0) for w in words], lag_ratio=0.04),
            FadeIn(model, scale=0.9), run_time=1.3,
        )
        self.remove(words)
        self.until("Show one a photo")
        self.play(FadeIn(pic, shift=LEFT * 0.2), run_time=0.7)
        self.until("which fruit")
        self.play(FadeIn(q1, shift=UP * 0.1), ShowCreation(ring1), run_time=0.7)
        self.until("or that a rock")
        self.play(FadeIn(q2, shift=UP * 0.1), run_time=0.5)
        self.playw(FadeIn(a2, shift=RIGHT * 0.1), ShowCreation(ring2), run_time=0.6, wait=0.2)

        ## Robots learn mostly from demonstrations, which are slow and costly to collect.
        ## Whatever those never showed, a robot struggles with.
        stack = VGroup(*[RoundedRectangle(width=1.5, height=1.0, corner_radius=0.08).set_fill(EXPERT, 0.16).set_stroke(EXPERT, 1.5).shift(0.12 * k * (UP + RIGHT)) for k in range(5)])
        stack.move_to([-4.3, 0.6, 0])
        stack_label = VGroup(
            Text("robot demonstrations", font_size=24).set_color(EXPERT),
            Text("slow and costly to collect", font_size=20).set_color(GREY_B),
        ).arrange(DOWN, buff=0.12).next_to(stack, DOWN, buff=0.35)
        g = gripper(size=0.8)
        g.shift(pic.table.get_center() + UP * 3.6 - g.pin.get_center())
        self.play(FadeOut(VGroup(model, q1, q2, a2, ring1, ring2)), run_time=0.5)
        self.play(LaggedStart(*[FadeIn(s, shift=DOWN * 0.1) for s in stack], lag_ratio=0.15), run_time=0.8)
        self.play(FadeIn(stack_label, shift=UP * 0.1), run_time=0.5)
        self.until("Whatever those")
        self.play(to(g, pic.table.get_center() + UP * 0.3), run_time=0.7)
        unsure = Text("?", font_size=56).set_color(FAIL).next_to(pic.table, RIGHT, buff=0.3)
        self.play(to(g, pic.strawberry.get_center() + RIGHT * 0.2 + UP * 0.1), run_time=0.45)
        self.play(to(g, pic.apple.get_center() + UP * 0.15), FadeIn(unsure, scale=0.6), run_time=0.45)
        self.play(to(g, pic.rock.get_center() + LEFT * 0.4), run_time=0.45)
        self.wait(max(self.left() - 0.5, 0.1))

        ## In 2023, a team at Google DeepMind tried a simple fix. They took a model that answers
        ## questions about pictures, and taught it to answer in robot moves.
        who = Text("Google DeepMind · 2023", font_size=26).set_color(GREY_A).to_edge(UP, buff=0.4)
        small = picture(0.62)
        question = Text("What is in this picture?", font_size=24).set_color(GREY_A)
        left = VGroup(small, question).arrange(DOWN, buff=0.3).move_to([-5.0, 0.0, 0])
        model = model_box().move_to([-1.0, 0.1, 0])
        answer = tokens(["a", "strawberry", ",", "an", "apple", "and", "a", "rock"], WEB, 20, buff=0.06).next_to(model[0], RIGHT, buff=0.9)
        ins = arrow(left.get_right(), model[0].get_left())
        outs = arrow(model[0].get_right(), answer.get_left())
        self.play(FadeOut(VGroup(stack, stack_label, unsure, g)), run_time=0.4)
        self.play(ReplacementTransform(pic, small), FadeIn(question, shift=UP * 0.1), FadeIn(who, shift=DOWN * 0.1), run_time=0.8)
        self.until("They took a model")
        self.play(GrowArrow(ins), FadeIn(model, scale=0.9), run_time=0.7)
        self.play(GrowArrow(outs), LaggedStart(*[FadeIn(t, shift=RIGHT * 0.1) for t in answer], lag_ratio=0.12), run_time=1.2)
        question2 = VGroup(Text("What should the robot do", font_size=22), Text("to pick the strawberry?", font_size=22)).set_color(GREY_A)
        question2.arrange(DOWN, buff=0.1, aligned_edge=LEFT).next_to(small, DOWN, buff=0.3).align_to(small, LEFT)
        vla = model_box("vision-language-action model", COPY).move_to(model)
        self.until("taught it")
        self.play(
            FadeTransform(question, question2), FadeOut(answer, shift=RIGHT * 0.2),
            FadeTransform(model, vla), outs.animate.set_color(COPY), run_time=0.9,
        )
        self.wait(max(self.left() - 0.3, 0.1))

        ## Every move was written as a short string of numbers, and the model learned to say
        ## them the way it says words.
        moves = tokens(DRINK, COPY, 22, buff=0.06).next_to(model[0], RIGHT, buff=0.9)
        g = gripper(size=0.5).move_to(small.table.get_center() + UP * 1.6)
        target = small.strawberry.get_center()
        self.add(g)
        steps = [interpolate(g.pin.get_center(), target, (k + 1) / len(moves)) for k in range(len(moves))]
        self.play(FadeIn(g, shift=DOWN * 0.2), run_time=0.3)
        for t, point in zip(moves, steps):
            self.play(FadeIn(t, shift=RIGHT * 0.1), to(g, point), run_time=0.28)
        self.until("the way it says words")
        self.play(VGroup(g, small.strawberry).animate.shift(UP * 0.5), run_time=0.6)
        self.wait(max(self.left() - 0.2, 0.1))

        ## They called it RT-2. On objects, backgrounds and rooms the robot had never seen, it
        ## succeeded about twice as often as their previous robot model.
        title = Text("RT-2", font_size=110).set_color(COPY)
        paper = Text("RT-2: Vision-Language-Action Models Transfer Web Knowledge to Robotic Control", font_size=24)
        authors = Text("Brohan, Brown, Carbajal, Chebotar, Chen, Choromanski and 48 more · Google DeepMind · 2023", font_size=18).set_color(GREY_B)
        head = VGroup(title, paper, authors).arrange(DOWN, buff=0.22).move_to(UP * 1.9)
        chart = bars_chart([32, 62], ["RT-1 (2022)", "RT-2"], [GREY_B, COPY], height=2.0, width=1.0, buff=1.6)
        chart.move_to(DOWN * 1.75)
        chart_label = VGroup(*[Text(t, font_size=22) for t in ("never-seen objects,", "backgrounds and rooms:", "success")]).set_color(GREY_A)
        chart_label.arrange(DOWN, buff=0.1, aligned_edge=RIGHT).next_to(chart, LEFT, buff=0.8)
        self.play(FadeOut(VGroup(who, small, question2, vla, ins, outs, moves, g)), run_time=0.5)
        self.play(Write(title), run_time=0.8)
        self.play(FadeIn(paper, shift=UP * 0.1), FadeIn(authors, shift=UP * 0.1), run_time=0.6)
        self.until("On objects")
        self.play(FadeIn(VGroup(*[VGroup(c[0], c[2]) for c in chart])), FadeIn(chart_label), run_time=0.5)
        self.play(*grow(chart[0]), run_time=0.5)
        self.until("twice as often")
        self.playw(*grow(chart[1]), run_time=0.7, wait=0.3)

        ## And the name for what it is, a vision-language-action model, is now the name of a
        ## whole field. So how do you turn a move into words?
        kind = VGroup(
            Text("vision", font_size=40).set_color(WEB), Text("-", font_size=40), Text("language", font_size=40).set_color(WEB),
            Text("-", font_size=40), Text("action", font_size=40).set_color(COPY), Text("model", font_size=40),
        ).arrange(RIGHT, buff=0.06).move_to(DOWN * 0.4)
        kind[-1].shift(RIGHT * 0.2)
        kind.move_to(DOWN * 0.4)
        short = Text("VLA", font_size=64).set_color(COPY).move_to(DOWN * 0.4)
        later = VGroup(
            card("OpenVLA · 2024", COPY, 22), card("π0 · 2024", COPY, 22),
            card("Gemini Robotics · 2025", COPY, 22), card("GR00T N1 · 2025", COPY, 22),
        ).arrange(RIGHT, buff=0.35).next_to(short, DOWN, buff=0.7)
        ask = Text("How do you turn a move into words?", font_size=34).move_to(DOWN * 3.0)
        self.play(FadeOut(VGroup(chart, chart_label)), run_time=0.4)
        self.until("a vision-language-action")
        self.play(LaggedStart(*[FadeIn(k, shift=UP * 0.1) for k in kind], lag_ratio=0.15), run_time=0.9)
        self.until("is now the name")
        self.play(ReplacementTransform(kind, short), run_time=0.6)
        self.play(LaggedStart(*[FadeIn(c, shift=UP * 0.15) for c in later], lag_ratio=0.2), run_time=1.0)
        self.until("So how")
        self.playw(FadeIn(ask, shift=UP * 0.15), wait=0.5)


class words(Narrated, InteractiveScene, Scene2D):
    def construct(self):
        ## A language model reads text as tokens, small pieces of words, and learns to predict
        ## the next one, again and again.
        line = tokens(["a", "rock", "could", "stand", "in", "for", "a"], WEB, 30, height=0.66)
        nxt = [token("ham", COPY, 30, 0.66), token("mer", COPY, 30, 0.66)]
        row = VGroup(line, *nxt).arrange(RIGHT, buff=0.08).move_to(UP * 1.5)
        blank = DashedVMobject(RoundedRectangle(width=0.9, height=0.66, corner_radius=0.08), num_dashes=24).set_stroke(GREY_B, 1.5)
        blank.move_to(nxt[0])
        model = model_box("language model", WEB).move_to(DOWN * 1.4)
        up = arrow(model[0].get_top(), blank.get_bottom(), COPY)
        sentence = Text("a rock could stand in for a hammer", font_size=36).move_to(UP * 1.5)
        self.play(FadeIn(sentence, shift=UP * 0.1), run_time=0.6)
        self.until("as tokens")
        self.play(FadeOut(sentence), LaggedStart(*[FadeIn(t, scale=0.9) for t in line], lag_ratio=0.1), run_time=0.9)
        self.until("learns to predict")
        self.play(FadeIn(model, shift=UP * 0.1), ShowCreation(blank), run_time=0.6)
        self.play(GrowArrow(up), run_time=0.4)
        self.play(FadeIn(nxt[0], shift=UP * 0.2), FadeOut(blank), run_time=0.5)
        self.until("again and again")
        blank.move_to(nxt[1])
        up2 = arrow(model[0].get_top(), nxt[1].get_bottom(), COPY)
        self.play(Transform(up, up2), run_time=0.3)
        self.playw(FadeIn(nxt[1], shift=UP * 0.2), run_time=0.5, wait=0.2)

        ## A vision-language model also takes in a picture. The image is cut into patches, and
        ## those become tokens too, so it can answer: what is happening in this picture?
        table = tabletop(3.0, 2.0)
        pic = VGroup(table, apple().move_to(table.get_center() + LEFT * 0.6 + UP * 0.2), can(COKE).move_to(table.get_center() + RIGHT * 0.65 + DOWN * 0.25))
        pic.move_to([-4.6, 1.2, 0])
        grid = VGroup(
            *[Line(table.get_corner(UL) + RIGHT * 0.75 * k, table.get_corner(DL) + RIGHT * 0.75 * k) for k in range(1, 4)],
            *[Line(table.get_corner(UL) + DOWN * 0.667 * k, table.get_corner(UR) + DOWN * 0.667 * k) for k in range(1, 3)],
        ).set_stroke(WEB, 1.5, opacity=0.8)
        patches = VGroup(*[Square(side_length=0.28).set_fill(WEB, 0.3).set_stroke(WEB, 1) for _ in range(12)]).arrange(RIGHT, buff=0.05)
        patches.move_to([-4.6, -0.75, 0])
        q = Text("What is happening in this picture?", font_size=22).set_color(GREY_A).next_to(patches, DOWN, buff=0.3)
        vlm = model_box().move_to([0.9, 0.1, 0])
        answer = Text("An apple next to a can.", font_size=26).set_color(WEB).move_to([4.9, 0.25, 0])
        ins = arrow(VGroup(patches, q).get_right(), vlm[0].get_left())
        outs = arrow(vlm[0].get_right(), answer.get_left())
        self.play(FadeOut(VGroup(row, up, model)), run_time=0.4)
        self.play(FadeIn(pic, shift=RIGHT * 0.2), run_time=0.6)
        self.until("cut into patches")
        self.play(ShowCreation(grid), run_time=0.5)
        cells = VGroup(*[Square(side_length=0.75).set_stroke(width=0).set_fill(WEB, 0.3).move_to(table.get_corner(UL) + np.array([0.375 + 0.75 * (k % 4), -0.333 - 0.667 * (k // 4), 0])) for k in range(12)])
        self.play(LaggedStart(*[TransformFromCopy(c, p) for c, p in zip(cells, patches)], lag_ratio=0.06), run_time=1.0)
        self.until("so it can answer")
        self.play(FadeIn(q, shift=UP * 0.1), GrowArrow(ins), FadeIn(vlm, scale=0.9), run_time=0.7)
        self.until("what is happening")
        self.playw(GrowArrow(outs), FadeIn(answer, shift=RIGHT * 0.15), run_time=0.6, wait=0.2)

        ## For this robot, a move is eight numbers: whether to stop, how far to move the hand
        ## in three directions, how far to turn it, three ways, and how far to open the gripper.
        arm = Arm((-4.9, -2.6))
        arm.tip.move_to([-2.9, -0.7, 0])
        boxes = VGroup(*[RoundedRectangle(width=0.8, height=0.62, corner_radius=0.08).set_stroke(GREY_B, 1.5).set_fill(GREY_E, 0.4) for _ in SLOTS]).arrange(RIGHT, buff=0.08)
        boxes.move_to([3.15, 1.3, 0])
        names = VGroup(*[Text(s, font_size=18).set_color(GREY_A).next_to(b, UP, buff=0.12) for s, b in zip(SLOTS, boxes)])
        move_brace = Brace(boxes[1:4], DOWN, buff=0.1).set_color(GREY_B)
        turn_brace = Brace(boxes[4:7], DOWN, buff=0.1).set_color(GREY_B)
        move_word = Text("move", font_size=20).set_color(GREY_B).next_to(move_brace, DOWN, buff=0.08)
        turn_word = Text("turn", font_size=20).set_color(GREY_B).next_to(turn_brace, DOWN, buff=0.08)
        eight = Text("one move = 8 numbers", font_size=26).next_to(boxes, UP, buff=0.65)

        def light(group, color=COPY):
            return [b.animate.set_stroke(color, 2.5).set_fill(color, 0.18) for b in group]

        self.play(FadeOut(VGroup(pic, grid, patches, q, vlm, answer, ins, outs)), run_time=0.5)
        self.add(arm.tip)
        still = arm.draw()
        self.play(FadeIn(still), FadeIn(boxes), FadeIn(names), FadeIn(eight, shift=DOWN * 0.1), run_time=0.7)
        self.remove(still)
        self.add(arm.mob)
        self.until("whether to stop")
        self.play(*light(boxes[:1]), run_time=0.4)
        self.until("move the hand")
        self.play(*light(boxes[1:4]), GrowFromCenter(move_brace), FadeIn(move_word), arm.tip.animate.shift(RIGHT * 0.6), run_time=0.6)
        self.play(arm.tip.animate.shift(UP * 0.5), run_time=0.45)
        self.play(arm.tip.animate.shift(LEFT * 0.3 + DOWN * 0.2), run_time=0.4)
        self.until("how far to turn")
        self.play(*light(boxes[4:7]), GrowFromCenter(turn_brace), FadeIn(turn_word), arm.turn.animate.set_value(0.45), run_time=0.6)
        self.play(arm.turn.animate.set_value(-0.3), run_time=0.45)
        self.play(arm.turn.animate.set_value(0.0), run_time=0.35)
        self.until("open the gripper")
        self.playw(*light(boxes[7:]), arm.grip.animate.set_value(1.0), run_time=0.6, wait=0.2)

        ## The smooth ones are each cut into two hundred fifty-six steps. So a whole move becomes
        ## eight whole numbers, each from zero to two hundred fifty-five.
        axis = Line([-0.2, -1.4, 0], [6.6, -1.4, 0]).set_stroke(GREY_B, 2)
        ticks = VGroup(*[Line(UP * 0.09, DOWN * 0.09).move_to(axis.point_from_proportion(k / 255)) for k in range(256)]).set_stroke(GREY_B, 1, opacity=0.8)
        ends = VGroup(Text("0", font_size=20).next_to(axis.get_start(), DOWN, buff=0.22), Text("255", font_size=20).next_to(axis.get_end(), DOWN, buff=0.22)).set_color(GREY_B)
        which = Text("x: how far to move", font_size=20).set_color(GREY_A).next_to(axis, UP, buff=0.35).align_to(axis, LEFT)
        marker = Triangle().scale(0.11).rotate(PI).set_fill(COPY, 1).set_stroke(width=0)
        marker.next_to(axis.point_from_proportion(0.25), UP, buff=0.05)
        bin_label = Text("143", font_size=26).set_color(COPY).next_to(axis.point_from_proportion(143 / 255), DOWN, buff=0.22)
        values = VGroup(*[Text(str(v), font_size=26).set_color(COPY).move_to(b) for v, b in zip(DRINK, boxes)])
        self.play(arm.grip.animate.set_value(0.4), ShowCreation(axis), LaggedStart(*[ShowCreation(t) for t in ticks], lag_ratio=0.004), FadeIn(ends), FadeIn(which), run_time=1.0)
        self.play(FadeIn(marker, shift=DOWN * 0.1), run_time=0.3)
        self.play(marker.animate.next_to(axis.point_from_proportion(143 / 255), UP, buff=0.05), FadeIn(bin_label, shift=UP * 0.1), run_time=0.5)
        self.until("So a whole move")
        self.play(TransformFromCopy(bin_label, values[1]), run_time=0.6)
        self.playw(LaggedStart(*[FadeIn(v, scale=0.8) for k, v in enumerate(values) if k != 1], lag_ratio=0.12), run_time=1.0, wait=0.2)

        ## One of their models already had a token for every number up to a thousand. So a
        ## move is simply a sentence of numbers.
        vocab = tokens(["the", "rock", "…", "0", "1", "2", "…", "143", "…", "255", "…", "999", "…"], GREY_B, 22, buff=0.06).move_to(UP * 2.2)
        vocab_label = Text("one model's vocabulary (PaLI-X)", font_size=20).set_color(GREY_A).next_to(vocab, UP, buff=0.2)
        numbers = VGroup(*[vocab[k] for k in (3, 4, 5, 7, 9, 11)])
        prompt = Text("Q: what action should the robot take to pick 7up can?   A:", font_size=24).set_color(GREY_A)
        reply = tokens(DRINK, COPY, 24)
        said = VGroup(prompt, reply).arrange(DOWN, buff=0.35).move_to(DOWN * 0.6)
        arm.mob.clear_updaters()
        self.play(FadeOut(VGroup(arm.mob, axis, ticks, ends, which, marker, bin_label, move_brace, turn_brace, move_word, turn_word, eight)), run_time=0.5)
        self.remove(arm.tip)
        slots = VGroup(boxes, names, values)
        self.play(slots.animate.move_to(DOWN * 2.6), FadeIn(vocab, lag_ratio=0.05), FadeIn(vocab_label), run_time=0.8)
        self.until("every number")
        self.play(*[n.box.animate.set_stroke(COPY, 2).set_fill(COPY, 0.2) for n in numbers], *[n.label.animate.set_color(COPY) for n in numbers], run_time=0.6)
        self.until("So a")
        self.play(FadeIn(prompt, shift=UP * 0.1), run_time=0.5)
        self.playw(*[ReplacementTransform(v, t) for v, t in zip(values, reply)], FadeOut(VGroup(boxes, names)), run_time=0.9, wait=0.3)

        ## The other had no number tokens to spare. So they took the two hundred fifty-six
        ## tokens it used least, and gave them new meanings.
        strip = VGroup(*[Rectangle(width=0.2, height=0.6).set_stroke(BLACK, 0.5).set_fill(interpolate_color(GREY_A, GREY_E, k / 39), 1) for k in range(40)]).arrange(RIGHT, buff=0)
        strip.move_to(UP * 0.4)
        strip_label = Text("the other model's vocabulary (PaLM-E)", font_size=20).set_color(GREY_A).next_to(strip, UP, buff=0.5)
        most = Text("used most", font_size=18).set_color(GREY_B).next_to(strip, DOWN, buff=0.2).align_to(strip, LEFT)
        least = Text("used least", font_size=18).set_color(GREY_B).next_to(strip, DOWN, buff=0.2).align_to(strip, RIGHT)
        rare = strip[-6:]
        brace = Brace(rare, UP, buff=0.08).set_color(COPY)
        count = Text("256 tokens", font_size=20).set_color(COPY).next_to(brace, UP, buff=0.08)
        meaning = Text("now: action 0 … 255", font_size=24).set_color(COPY).next_to(strip, DOWN, buff=0.75).align_to(strip, RIGHT)
        self.play(FadeOut(VGroup(vocab, vocab_label, prompt, reply)), run_time=0.5)
        self.play(FadeIn(strip, lag_ratio=0.02), FadeIn(strip_label), FadeIn(most), FadeIn(least), run_time=0.8)
        self.until("So they took")
        self.play(GrowFromCenter(brace), FadeIn(count), run_time=0.5)
        self.until("new meanings")
        self.playw(rare.animate.set_fill(COPY, 0.85), FadeIn(meaning, shift=UP * 0.1), run_time=0.7, wait=0.3)

        ## That's it: no new layers. The network that writes captions now writes moves, and each
        ## number is turned back into a distance, an angle or a grip.
        vla = model_box("the same network", COPY).move_to([-3.8, 0.4, 0])
        same = card("no new layers", COPY, 22).next_to(vla, UP, buff=0.4)
        out = tokens(DRINK, COPY, 24).move_to([2.9, 1.9, 0])
        to_out = arrow(vla[0].get_right(), out.get_left(), COPY)
        meanings = VGroup(
            Text("a distance", font_size=24), Text("an angle", font_size=24), Text("a grip", font_size=24),
        ).set_color(GREY_A)
        meanings.arrange(RIGHT, buff=0.7).move_to(out.get_center() + DOWN * 1.7)
        links = VGroup(*[arrow(out[k].get_bottom(), m.get_top(), GREY_B, 2) for k, m in zip((1, 5, 7), meanings)])
        self.play(FadeOut(VGroup(strip, strip_label, most, least, brace, count, meaning)), run_time=0.5)
        self.play(FadeIn(vla, scale=0.9), FadeIn(same, shift=DOWN * 0.1), run_time=0.7)
        self.until("now writes moves")
        self.play(GrowArrow(to_out), LaggedStart(*[FadeIn(t, shift=RIGHT * 0.1) for t in out], lag_ratio=0.1), run_time=0.9)
        self.until("turned back")
        self.playw(LaggedStart(*[AnimationGroup(GrowArrow(a), FadeIn(m, shift=DOWN * 0.1)) for a, m in zip(links, meanings)], lag_ratio=0.35), run_time=1.3, wait=0.2)


class recipe(Narrated, InteractiveScene, Scene2D):
    def construct(self):
        ## The robot data came from the team's earlier model, RT-1: demonstrations collected by
        ## thirteen robots over seventeen months, in an office kitchen.
        heading = Text("the robot data, from RT-1 (2022)", font_size=34).set_color(EXPERT).to_edge(UP, buff=0.5)
        robots = VGroup(*[robot_icon(EXPERT, 0.85) for _ in range(13)])
        robots.arrange_in_grid(2, 7, h_buff=0.45, v_buff=0.4).move_to(UP * 0.7)
        robots_label = Text("13 robots", font_size=26).next_to(robots, DOWN, buff=0.4)
        months = VGroup(*[Square(side_length=0.32).set_stroke(EXPERT, 1).set_fill(EXPERT, 0.0) for _ in range(17)]).arrange(RIGHT, buff=0.06)
        months.next_to(robots_label, DOWN, buff=0.45)
        months_label = Text("17 months", font_size=26).next_to(months, RIGHT, buff=0.35)
        kitchen = Text("an office kitchen", font_size=24).set_color(GREY_A).next_to(months, DOWN, buff=0.45)
        self.play(FadeIn(heading, shift=DOWN * 0.1), run_time=0.6)
        self.until("thirteen")
        self.play(LaggedStart(*[FadeIn(r, shift=UP * 0.1) for r in robots], lag_ratio=0.05), FadeIn(robots_label), run_time=0.9)
        self.until("seventeen")
        self.play(FadeIn(months), FadeIn(months_label), LaggedStart(*[m.animate.set_fill(EXPERT, 0.6) for m in months], lag_ratio=0.08), run_time=1.0)
        self.until("office kitchen")
        self.playw(FadeIn(kitchen, shift=UP * 0.1), wait=0.3)

        ## Each demonstration becomes a question and its answer: what action should the robot
        ## take to pick the coke can? Then the eight numbers that did it.
        table = tabletop(3.4, 2.3)
        c = can(COKE).move_to(table.get_center() + RIGHT * 0.5 + DOWN * 0.2)
        g = gripper(size=0.6).move_to(table.get_center() + LEFT * 0.8 + UP * 0.9)
        shot = VGroup(table, c, g).move_to([-4.4, 0.2, 0])
        q = Text("Q: what action should the robot take to pick coke can?", font_size=24).set_color(GREY_A)
        a_label = Text("A:", font_size=24).set_color(GREY_A)
        a = tokens(DRINK, EXPERT, 24)
        answer = VGroup(a_label, a).arrange(RIGHT, buff=0.2)
        qa = VGroup(q, answer).arrange(DOWN, buff=0.4, aligned_edge=LEFT).next_to(shot, RIGHT, buff=0.6)
        self.play(FadeOut(VGroup(heading, robots, robots_label, months, months_label, kitchen)), run_time=0.5)
        self.play(FadeIn(shot, shift=RIGHT * 0.2), run_time=0.6)
        self.until("what action")
        self.play(FadeIn(q, shift=UP * 0.1), run_time=0.6)
        self.until("Then the eight")
        self.play(FadeIn(a_label), LaggedStart(*[FadeIn(t, shift=RIGHT * 0.1) for t in a], lag_ratio=0.1), to(g, c.get_center()), run_time=1.0)
        self.wait(max(self.left() - 0.2, 0.1))

        ## Train it on robot data alone, and it can forget what it learned from the web. So they
        ## kept the web data in: about half of every batch was pictures, captions and questions.
        sky = cloud(WEB, 4.0).move_to(UP * 2.0)
        knows = Text("what it learned from the web", font_size=22).move_to(sky)
        batch = VGroup(*[RoundedRectangle(width=0.55, height=0.8, corner_radius=0.06).set_stroke(EXPERT, 1.5).set_fill(EXPERT, 0.3) for _ in range(16)]).arrange(RIGHT, buff=0.12)
        batch.move_to(DOWN * 0.9)
        batch_label = Text("one training batch", font_size=22).set_color(GREY_A).next_to(batch, UP, buff=0.3)
        mix = VGroup(
            Text("robot data", font_size=22).set_color(EXPERT), Text("+", font_size=22),
            Text("web data", font_size=22).set_color(WEB), Text(": about half each", font_size=22),
        ).arrange(RIGHT, buff=0.15).next_to(batch, DOWN, buff=0.4)
        self.play(FadeOut(VGroup(shot, qa)), run_time=0.5)
        self.play(FadeIn(sky), FadeIn(knows), FadeIn(batch, lag_ratio=0.05), FadeIn(batch_label), run_time=0.8)
        self.until("it can forget")
        self.play(Transform(VGroup(sky, knows), dim(VGroup(sky, knows), 0.2)), run_time=1.2)
        self.until("So they kept")
        flips = [b.animate.set_stroke(WEB, 1.5).set_fill(WEB, 0.3) for k, b in enumerate(batch) if k % 2]
        self.play(LaggedStart(*flips, lag_ratio=0.1), Transform(VGroup(sky, knows), VGroup(cloud(WEB, 4.0).move_to(UP * 2.0), knows.copy().set_opacity(1))), run_time=1.0)
        self.until("about half")
        self.playw(FadeIn(mix, shift=UP * 0.1), wait=0.3)

        ## They call it co-fine-tuning. On new objects and scenes, it beat training on robot data
        ## alone, and training from scratch barely worked at all.
        name = Text("co-fine-tuning", font_size=40).set_color(COPY).to_edge(UP, buff=0.5)
        chart = bars_chart(
            [9, 42, 44, 52, 63], ["from scratch", "robot data only", "co-fine-tuned", "robot data only", "co-fine-tuned"],
            [GREY_B, EXPERT, COPY, EXPERT, COPY], height=3.0, width=1.1, buff=0.6, font_size=18,
        )
        chart[3:].shift(RIGHT * 0.9)
        chart.move_to(DOWN * 0.3)
        sizes = VGroup(
            Text("5 billion parameters", font_size=20).set_color(GREY_A).next_to(chart[:3], DOWN, buff=0.7),
            Text("55 billion parameters", font_size=20).set_color(GREY_A).next_to(chart[3:], DOWN, buff=0.7),
        )
        sizes[1].align_to(sizes[0], DOWN)
        what = note("success on never-seen objects, backgrounds and rooms (Table 6)", 16).to_edge(DOWN, buff=0.3)
        self.play(FadeOut(VGroup(sky, knows, batch, batch_label, mix)), FadeIn(name, shift=DOWN * 0.1), run_time=0.6)
        self.until("On new objects")
        self.play(FadeIn(VGroup(*[VGroup(c[0], c[2]) for c in chart])), FadeIn(sizes), FadeIn(what), run_time=0.6)
        self.play(*grow(chart[1]), *grow(chart[3]), run_time=0.6)
        self.play(*grow(chart[2]), *grow(chart[4]), run_time=0.6)
        self.until("from scratch")
        self.playw(*grow(chart[0]), run_time=0.5, wait=0.3)

        ## One rule at the output: when it's asked for a move, it may only answer with move
        ## tokens. Asked anything else, it can still answer in words.
        vocab = tokens(["the", "apple", "0", "red", "1", "on", "…", "128", "cup", "255", "is", "…"], GREY_A, 24, buff=0.07).move_to(UP * 0.4)
        is_number = [w.isdigit() for w in ["the", "apple", "0", "red", "1", "on", "…", "128", "cup", "255", "is", "…"]]
        ask_move = Text("Q: what action should the robot take to pick coke can?   A:", font_size=24).set_color(GREY_A).move_to(UP * 1.8)
        ask_word = Text("Q: what is in the picture?   A:", font_size=24).set_color(GREY_A).move_to(UP * 1.8)
        only = Text("only move tokens allowed", font_size=22).set_color(COPY).next_to(vocab, DOWN, buff=0.45)
        any_ = Text("any token allowed", font_size=22).set_color(WEB).next_to(vocab, DOWN, buff=0.45)
        self.play(FadeOut(VGroup(name, chart, sizes, what)), run_time=0.5)
        self.play(FadeIn(vocab, lag_ratio=0.05), run_time=0.6)
        self.until("asked for a move")
        self.play(
            FadeIn(ask_move, shift=DOWN * 0.1),
            *[t.animate.set_opacity(0.15) for t, n in zip(vocab, is_number) if not n],
            *[t.box.animate.set_stroke(COPY, 2).set_fill(COPY, 0.25) for t, n in zip(vocab, is_number) if n],
            FadeIn(only, shift=UP * 0.1), run_time=0.8,
        )
        self.until("Asked anything else")
        self.playw(
            FadeTransform(ask_move, ask_word), FadeTransform(only, any_),
            *[t.animate.set_opacity(1) for t, n in zip(vocab, is_number) if not n],
            *[t.box.animate.set_stroke(GREY_A, 1.5).set_fill(GREY_A, 0.14) for t, n in zip(vocab, is_number) if n],
            run_time=0.8, wait=0.3,
        )

        ## The catch is size. The largest version has fifty-five billion parameters, over a
        ## thousand times more than RT-1.
        big_side = 5.0
        big = Square(side_length=big_side).set_stroke(COPY, 2).set_fill(COPY, 0.15).move_to([1.6, -0.3, 0])
        small = Square(side_length=big_side * np.sqrt(35e6 / 55e9)).set_stroke(EXPERT, 1.5).set_fill(EXPERT, 0.8)
        small.move_to([-4.3, -0.3, 0])
        small_label = VGroup(Text("RT-1", font_size=28).set_color(EXPERT), Text("35 million", font_size=22).set_color(GREY_A)).arrange(DOWN, buff=0.1).next_to(small, DOWN, buff=0.3)
        big_label = VGroup(Text("RT-2, largest", font_size=28).set_color(COPY), Text("55 billion", font_size=22).set_color(GREY_A)).arrange(DOWN, buff=0.1).move_to(big)
        area = note("area = parameters", 16).next_to(big, DOWN, buff=0.2)
        self.play(FadeOut(VGroup(vocab, ask_word, any_)), run_time=0.5)
        self.until("The largest")
        self.play(FadeIn(small, scale=0.5), FadeIn(small_label), run_time=0.6)
        self.play(GrowFromPoint(big, big.get_corner(DL)), run_time=1.0)
        self.until("over a thousand")
        self.playw(FadeIn(big_label), FadeIn(area), run_time=0.6, wait=0.3)

        ## That's far too big for the robot's own computer. So it ran in the cloud, and sent its
        ## moves back over the network, one to three times a second.
        sky = cloud(GREY_B, 3.4).move_to([0, 2.3, 0])
        sky_label = Text("RT-2, on cloud TPUs", font_size=22).set_color(COPY).move_to(sky)
        bot = robot_icon(GREY_A, 1.8).move_to([0, -2.1, 0])
        up_line = Line(bot.get_top() + LEFT * 0.5 + UP * 0.1, sky.get_bottom() + LEFT * 0.5 + DOWN * 0.05).set_stroke(GREY_C, 2)
        down_line = Line(sky.get_bottom() + RIGHT * 0.5 + DOWN * 0.05, bot.get_top() + RIGHT * 0.5 + UP * 0.1).set_stroke(GREY_C, 2)
        up_note = Text("camera image", font_size=20).set_color(GREY_A).next_to(up_line, LEFT, buff=0.3)
        down_note = Text("8 numbers", font_size=20).set_color(COPY).next_to(down_line, RIGHT, buff=0.3)
        rate = Text("1 to 3 times a second", font_size=28).move_to([4.4, -0.2, 0])
        self.play(FadeOut(VGroup(big, small, small_label, big_label, area)), run_time=0.5)
        self.play(FadeIn(bot, shift=UP * 0.1), run_time=0.5)
        self.until("in the cloud")
        self.play(FadeIn(sky, shift=DOWN * 0.1), FadeIn(sky_label), ShowCreation(up_line), ShowCreation(down_line), FadeIn(up_note), FadeIn(down_note), run_time=0.8)
        self.until("one to three")
        self.play(FadeIn(rate, shift=UP * 0.1), run_time=0.4)
        for _ in range(2):
            self.play(
                ShowPassingFlash(up_line.copy().set_stroke(WHITE, 5), time_width=0.5),
                ShowPassingFlash(down_line.copy().set_stroke(COPY, 5), time_width=0.5), run_time=0.6,
            )
        self.wait(max(self.left() - 0.2, 0.1))


class results(Narrated, InteractiveScene, Scene2D):
    def construct(self):
        ## On the tasks it was trained on, RT-2 was about as good as RT-1: both succeeded more
        ## than ninety percent of the time.
        heading = Text("tasks seen in training: success", font_size=34).to_edge(UP, buff=0.5)
        chart = bars_chart([92, 91, 93], ["RT-1", "RT-2 (PaLI-X, 55B)", "RT-2 (PaLM-E, 12B)"], [GREY_B, COPY, COPY], height=3.6, width=1.1, buff=1.3)
        chart.move_to(DOWN * 0.3)
        source = note("over 200 tasks, picking, knocking over, opening drawers and more (Table 4)", 16).to_edge(DOWN, buff=0.3)
        self.play(FadeIn(heading, shift=DOWN * 0.1), FadeIn(VGroup(*[VGroup(c[0], c[2]) for c in chart])), FadeIn(source), run_time=0.7)
        self.until("RT-2 was about")
        self.play(*grow(chart[0]), *grow(chart[1]), *grow(chart[2]), run_time=0.9)
        self.wait(max(self.left() - 0.2, 0.1))

        ## The difference was on things the robot had never seen: new objects, new backgrounds,
        ## new rooms. RT-1 succeeded about a third of the time. RT-2, about sixty percent.
        kinds = VGroup()
        for picture, label in ((toy(), "new objects"), (checker(), "new backgrounds"), (monitor(), "new rooms")):
            frame = RoundedRectangle(width=2.4, height=1.6, corner_radius=0.12).set_stroke(GREY_B, 1.5).set_fill(GREY_E, 0.35)
            picture.move_to(frame.get_center() + UP * 0.2)
            kinds.add(VGroup(frame, picture, Text(label, font_size=20).set_color(GREY_A).move_to(frame.get_center() + DOWN * 0.5)))
        kinds.arrange(RIGHT, buff=0.35).to_edge(UP, buff=0.35)
        unseen = bars_chart([12, 10, 32, 62, 62], ["R3M", "VC-1", "RT-1", "RT-2 (PaLI-X)", "RT-2 (PaLM-E)"], [GREY_C, GREY_C, GREY_B, COPY, COPY], height=2.9, width=1.0, buff=0.9)
        unseen.move_to(DOWN * 1.2)
        source2 = note("about 280 tasks, mostly picking and placing (Table 4)", 16).to_edge(DOWN, buff=0.15)
        self.play(FadeOut(VGroup(heading, chart, source)), run_time=0.5)
        self.until("new objects")
        self.play(FadeIn(kinds[0], shift=UP * 0.1), run_time=0.4)
        self.until("new backgrounds")
        self.play(FadeIn(kinds[1], shift=UP * 0.1), run_time=0.4)
        self.until("new rooms")
        self.play(FadeIn(kinds[2], shift=UP * 0.1), FadeIn(VGroup(*[VGroup(c[0], c[2]) for c in unseen[2:]])), FadeIn(source2), run_time=0.5)
        self.until("RT-1 succeeded")
        self.play(*grow(unseen[2]), run_time=0.5)
        self.until("RT-2, about")
        self.playw(*grow(unseen[3]), *grow(unseen[4]), run_time=0.7, wait=0.3)

        ## Models that borrowed only a pretrained image encoder, without the language model,
        ## managed about one in ten.
        tag = VGroup(Text("pretrained image encoder,", font_size=18), Text("no language model", font_size=18)).set_color(GREY_B).arrange(DOWN, buff=0.06)
        tag.next_to(VGroup(unseen[0][0], unseen[1][0]), UP, buff=0.12)
        self.play(FadeIn(VGroup(*[VGroup(c[0], c[2]) for c in unseen[:2]])), run_time=0.4)
        self.until("about one in ten")
        self.playw(*grow(unseen[0]), *grow(unseen[1]), FadeIn(tag), run_time=0.6, wait=0.4)


class emergent(Narrated, InteractiveScene, Scene2D):
    def construct(self):
        ## Then they asked for things no robot demonstration had ever shown. Move the apple to
        ## the three. Push the coke can onto the heart.
        table = tabletop(9.6, 5.4).move_to(DOWN * 0.55)
        cards = VGroup(*[number_card(n) for n in (1, 2, 3)]).arrange(RIGHT, buff=0.55).move_to(table.get_center() + LEFT * 2.4 + DOWN * 1.4)
        a = apple().move_to(table.get_center() + LEFT * 3.2 + UP * 1.2)
        c = can(COKE).move_to(table.get_center() + RIGHT * 1.0 + UP * 1.0)
        h = heart().move_to(table.get_center() + RIGHT * 2.9 + DOWN * 1.2)
        g = gripper(size=0.85).move_to(table.get_center() + UP * 2.2)
        order1 = Text("“move apple to 3”", font_size=30).set_color(GREY_A).to_edge(UP, buff=0.3)
        order2 = Text("“push coke can on top of heart”", font_size=30).set_color(GREY_A).to_edge(UP, buff=0.3)
        self.play(FadeIn(VGroup(table, cards, a, c, h)), FadeIn(g, shift=DOWN * 0.2), run_time=0.8)
        self.until("Move the apple")
        self.play(FadeIn(order1, shift=DOWN * 0.1), to(g, a.get_center()), run_time=0.7)
        dest = cards[2].get_center()
        self.play(to(g, dest), a.animate.move_to(dest), run_time=0.8)
        self.until("Push the coke")
        self.play(FadeTransform(order1, order2), to(g, c.get_center() + UP * 0.05), run_time=0.6)
        self.playw(to(g, h.get_center()), c.animate.move_to(h.get_center()), run_time=0.9, wait=0.2)

        ## Move the coke can to the person with glasses. Put the strawberry in the correct bowl.
        ## Even in Spanish, to move the apple to the green cup.
        panels = VGroup()
        captions = ["“move coke can to person with glasses”", "“put strawberry into the correct bowl”", "“mueve la manzana al vaso verde”"]
        for text in captions:
            frame = tabletop(4.3, 3.4)
            label = Text(text, font_size=18).set_color(GREY_A).next_to(frame, UP, buff=0.2)
            panels.add(VGroup(frame, label))
        panels.arrange(RIGHT, buff=0.3).move_to(DOWN * 0.2)
        f0, f1, f2 = [p[0].get_center() for p in panels]
        people = VGroup(photo(False, "#B48A6E").move_to(f0 + LEFT * 1.1 + UP * 0.6), photo(True, "#8E9BB5").move_to(f0 + RIGHT * 1.1 + UP * 0.6))
        can1 = can(COKE).move_to(f0 + DOWN * 0.9)
        bowls = VGroup(fruit_bowl().move_to(f1 + LEFT * 1.0 + UP * 0.6), snack_bowl().move_to(f1 + RIGHT * 1.0 + UP * 0.6))
        berry = strawberry().move_to(f1 + DOWN * 0.9)
        cups = VGroup(cup("#4CAF50").move_to(f2 + LEFT * 1.0 + UP * 0.6), cup("#D9534F").move_to(f2 + RIGHT * 1.0 + UP * 0.6))
        apple2 = apple().move_to(f2 + DOWN * 0.9)
        grips = VGroup(*[gripper(size=0.55).move_to(f + DOWN * 0.9 + UP * 0.6) for f in (f0, f1, f2)])
        for gr, f in zip(grips, (f0, f1, f2)):
            gr.shift(f + DOWN * 0.9 - gr.pin.get_center())
        contents = [VGroup(people, can1), VGroup(bowls, berry), VGroup(cups, apple2)]
        movers = [(can1, people[1].get_center() + DOWN * 0.75), (berry, bowls[0].get_center() + DOWN * 0.05 + RIGHT * 0.05), (apple2, cups[0].get_center() + DOWN * 0.65)]
        self.play(FadeOut(VGroup(table, cards, a, c, h, g, order2)), run_time=0.5)
        for k, cue in enumerate(("Move the coke can", "Put the strawberry", "Even in Spanish")):
            self.until(cue)
            self.play(FadeIn(panels[k]), FadeIn(contents[k]), FadeIn(grips[k]), run_time=0.5)
            obj, dest = movers[k]
            self.play(to(grips[k], dest), obj.animate.move_to(dest), run_time=0.8)
        self.wait(max(self.left() - 0.2, 0.1))

        ## None of these requests were in the robot data. On tests like these, RT-2 succeeded
        ## sixty percent of the time. RT-1, seventeen.
        heading = Text("instructions never in the robot data: success", font_size=32).to_edge(UP, buff=0.5)
        chart = bars_chart([11, 17, 40, 60], ["VC-1", "RT-1", "RT-2 (PaLM-E)", "RT-2 (PaLI-X)"], [GREY_C, GREY_B, COPY, COPY], height=3.4, width=1.1, buff=1.1)
        chart.move_to(DOWN * 0.3)
        kinds = note("averaged over symbols, reasoning and recognizing people (Table 5)", 16).to_edge(DOWN, buff=0.3)
        self.play(FadeOut(VGroup(panels, *contents, grips)), run_time=0.5)
        self.play(FadeIn(heading, shift=DOWN * 0.1), FadeIn(VGroup(*[VGroup(c[0], c[2]) for c in chart])), FadeIn(kinds), run_time=0.6)
        self.until("RT-2 succeeded")
        self.play(*grow(chart[3]), *grow(chart[2]), run_time=0.7)
        self.until("RT-1, seventeen")
        self.playw(*grow(chart[1]), *grow(chart[0]), run_time=0.6, wait=0.3)

        ## The meaning came from the web. The motion came from the robot data. It still only knew
        ## how to pick things up and move them. What changed was knowing which, and where.
        web = VGroup(
            cloud(WEB, 4.4),
            VGroup(Text("what things are", font_size=24).set_color(WEB), Text("numbers · symbols · people · languages", font_size=18).set_color(GREY_A)).arrange(DOWN, buff=0.12),
        )
        web[1].move_to(web[0])
        web.move_to([-3.4, 1.7, 0])
        robot = VGroup(
            RoundedRectangle(width=3.6, height=1.3, corner_radius=0.15).set_stroke(EXPERT, 1.5).set_fill(EXPERT, 0.12),
            VGroup(Text("how to move", font_size=24).set_color(EXPERT), Text("pick · move · place · open · close", font_size=18).set_color(GREY_A)).arrange(DOWN, buff=0.12),
        )
        robot[1].move_to(robot[0])
        robot.move_to([3.4, 1.7, 0])
        both = model_box("RT-2", COPY, 2.4, 1.4).move_to(DOWN * 1.3)
        lines = VGroup(arrow(web.get_bottom(), both[0].get_left() + UP * 0.2, WEB), arrow(robot.get_bottom(), both[0].get_right() + UP * 0.2, EXPERT))
        which = Text("the same moves, aimed by meaning: which thing, and where", font_size=24).next_to(both, DOWN, buff=0.35)
        self.play(FadeOut(VGroup(heading, chart, kinds)), run_time=0.5)
        self.play(FadeIn(web, shift=DOWN * 0.1), run_time=0.6)
        self.until("The motion")
        self.play(FadeIn(robot, shift=DOWN * 0.1), run_time=0.6)
        self.until("It still only")
        self.play(GrowArrow(lines[0]), GrowArrow(lines[1]), FadeIn(both, scale=0.9), run_time=0.8)
        self.until("What changed")
        self.playw(FadeIn(which, shift=UP * 0.1), wait=0.4)

        ## They went one step further, and trained it to write a short plan in words before each
        ## move.
        rows = VGroup(
            VGroup(Text("Instruction:", font_size=28).set_color(GREY_B), Text("I'm hungry.", font_size=28)),
            VGroup(Text("Plan:", font_size=28).set_color(GREY_B), Text("pick rxbar chocolate.", font_size=28).set_color(WEB)),
            VGroup(Text("Action:", font_size=28).set_color(GREY_B), tokens(HUNGRY, COPY, 24)),
        )
        for r in rows:
            r.arrange(RIGHT, buff=0.3)
        rows.arrange(DOWN, buff=0.45, aligned_edge=LEFT).move_to(UP * 0.3)
        how = note("the PaLM-E version, after a few hundred more training steps (Sec. 4.4)", 16).to_edge(DOWN, buff=0.35)
        self.play(FadeOut(VGroup(web, robot, both, lines, which)), run_time=0.5)
        self.play(FadeIn(rows[0], shift=UP * 0.1), FadeIn(how), run_time=0.6)
        self.until("a short plan")
        self.play(FadeIn(rows[1], shift=UP * 0.1), run_time=0.6)
        self.until("before each")
        self.playw(FadeIn(rows[2][0]), LaggedStart(*[FadeIn(t, shift=RIGHT * 0.1) for t in rows[2][1]], lag_ratio=0.08), run_time=0.9, wait=0.3)

        ## Asked what could help hammer a nail, it answered: rocks, then wrote the moves to pick
        ## one up. Asked for a drink for someone tired, it chose the energy drink.
        table = tabletop(5.6, 4.0).move_to([-3.6, -0.5, 0])
        r = rock().scale(1.2).move_to(table.get_center() + LEFT * 1.4 + DOWN * 0.6)
        paper = RoundedRectangle(width=0.7, height=0.9, corner_radius=0.03).set_fill("#DDDDDD", 0.9).set_stroke(width=0).rotate(0.2).move_to(table.get_center() + RIGHT * 0.2 + DOWN * 0.9)
        mugc = cup(GREY_B).move_to(table.get_center() + RIGHT * 1.5 + DOWN * 0.4)
        g = gripper(size=0.8).move_to(table.get_center() + UP * 1.6)
        ask1 = VGroup(Text("“I need to hammer a nail, what object", font_size=24), Text("from the scene might be useful?”", font_size=24)).set_color(GREY_A).arrange(DOWN, buff=0.1, aligned_edge=LEFT)
        plan1 = Text("Rocks.", font_size=28).set_color(WEB)
        act1 = tokens(ROCKS, COPY, 22)
        reply1 = VGroup(ask1, plan1, act1).arrange(DOWN, buff=0.35, aligned_edge=LEFT).move_to([3.4, 0.4, 0])
        self.play(FadeOut(VGroup(rows, how)), run_time=0.5)
        self.play(FadeIn(VGroup(table, r, paper, mugc)), FadeIn(g, shift=DOWN * 0.2), FadeIn(ask1, shift=UP * 0.1), run_time=0.7)
        self.until("rocks")
        self.play(FadeIn(plan1, scale=0.9), Indicate(r, color=WEB, scale_factor=1.15), run_time=0.6)
        self.until("then wrote")
        self.play(LaggedStart(*[FadeIn(t, shift=RIGHT * 0.1) for t in act1], lag_ratio=0.08), to(g, r.get_center()), run_time=0.9)
        self.play(VGroup(g, r).animate.shift(UP * 0.6), run_time=0.5)
        cans = VGroup(can(SEVENUP), can(COKE), can(ENERGY, bolt=True)).scale(1.3).arrange(RIGHT, buff=0.75).move_to(table.get_center() + DOWN * 0.3)
        names = VGroup(*[Text(n, font_size=16).set_color(GREY_B).next_to(cn, DOWN, buff=0.15) for n, cn in zip(("7up", "coke", "energy drink"), cans)])
        g2 = gripper(size=0.8).move_to(table.get_center() + UP * 1.6)
        ask2 = Text("a drink for someone who is tired", font_size=26).set_color(GREY_A).move_to([3.4, 0.6, 0])
        pick2 = Text("→ the energy drink", font_size=28).set_color(WEB).next_to(ask2, DOWN, buff=0.35)
        self.until("Asked for a drink")
        self.play(FadeOut(VGroup(r, paper, mugc, g, reply1)), FadeIn(cans), FadeIn(names), FadeIn(g2), FadeIn(ask2, shift=UP * 0.1), run_time=0.6)
        self.until("it chose")
        self.play(FadeIn(pick2, shift=UP * 0.1), to(g2, cans[2].get_center()), run_time=0.7)
        self.playw(VGroup(g2, cans[2]).animate.shift(UP * 0.6), run_time=0.5, wait=0.3)


class outro(Narrated, InteractiveScene, Scene2D):
    def construct(self):
        ## The limits: the web taught it what things are, not how to move. It struggled with any
        ## motion missing from its robot data, like wiping with a towel, or grabbing something
        ## by its handle.
        heading = Text("the limits", font_size=40).to_edge(UP, buff=0.55)
        points = VGroup(
            Text("the web teaches what things are, not how to move", font_size=28),
            Text("no new motions: wiping with a towel, grabbing a handle", font_size=28),
            Text("slow: 1 to 3 moves a second for the largest", font_size=28),
        ).arrange(DOWN, buff=0.5, aligned_edge=LEFT).move_to(UP * 0.4)
        bullets = VGroup(*[Dot(radius=0.06).set_fill(GREY_B, 1).next_to(p, LEFT, buff=0.3) for p in points])
        self.play(FadeIn(heading, shift=DOWN * 0.15))
        self.until("the web taught")
        self.play(FadeIn(points[0], shift=RIGHT * 0.15), FadeIn(bullets[0]))
        self.until("It struggled")
        self.playw(FadeIn(points[1], shift=RIGHT * 0.15), FadeIn(bullets[1]), wait=0.3)

        ## And a model this big is slow. A few moves a second is fine for picking up a can, but
        ## not for fast, delicate work.
        self.until("is slow")
        self.playw(FadeIn(points[2], shift=RIGHT * 0.15), FadeIn(bullets[2]), wait=0.3)

        ## But the idea took off. Open V L A did the same with an open model seven times smaller,
        ## and beat a fifty-five-billion-parameter RT-2 on twenty-nine tasks.
        axis = Line([-6.2, 2.4, 0], [6.2, 2.4, 0]).set_stroke(GREY_C, 2)

        def when(year, month):
            return axis.point_from_proportion(((year - 2023) * 12 + month - 6) / 24)

        marks = VGroup(*[VGroup(Dot(when(y, 1), radius=0.05).set_fill(GREY_C, 1), Text(str(y), font_size=18).set_color(GREY_C).next_to(when(y, 1), UP, buff=0.15)) for y in (2024, 2025)])
        rt2 = VGroup(Dot(when(2023, 7), radius=0.09).set_fill(COPY, 1), Text("RT-2", font_size=20).set_color(COPY).next_to(when(2023, 7), UP, buff=0.15))
        openvla = VGroup(
            Text("OpenVLA", font_size=34).set_color(COPY),
            Text("Kim et al., June 2024", font_size=18).set_color(GREY_B),
            Text("open · 7 billion parameters · the same number tokens", font_size=22),
            Text("beat RT-2-X (55 billion) across 29 tasks", font_size=22),
        ).arrange(DOWN, buff=0.14, aligned_edge=LEFT).move_to([-1.6, 0.0, 0])
        tick_ov = Line(when(2024, 6), when(2024, 6) + DOWN * 0.5).set_stroke(COPY, 2)
        self.play(FadeOut(VGroup(heading, points, bullets)), run_time=0.5)
        self.play(ShowCreation(axis), FadeIn(marks), FadeIn(rt2), run_time=0.7)
        self.until("Open V L A")
        self.play(ShowCreation(tick_ov), FadeIn(openvla[:2], shift=UP * 0.1), run_time=0.6)
        self.play(FadeIn(openvla[2], shift=UP * 0.1), run_time=0.5)
        self.until("and beat")
        self.playw(FadeIn(openvla[3], shift=UP * 0.1), wait=0.3)

        ## Pi zero kept the vision-language model, but handed the moves to a separate action
        ## expert that draws them with flow matching, a cousin of the diffusion in our last video.
        vlm = model_box("vision-language model", WEB, 2.2, 1.4).move_to([-2.6, -0.4, 0])
        expert = model_box("action expert", COPY, 1.5, 1.0).move_to([1.0, -0.4, 0])
        link = arrow(vlm[0].get_right(), expert[0].get_left(), GREY_B)
        flow = ParametricCurve(lambda t: np.array([2.6 + 2.6 * t, -0.4 + 0.5 * np.sin(TAU * t * 0.9), 0]), t_range=(0, 1, 0.01)).set_stroke(COPY, 4)
        pi0 = VGroup(Text("π0", font_size=34).set_color(COPY), Text("Black et al., October 2024", font_size=18).set_color(GREY_B)).arrange(RIGHT, buff=0.3, aligned_edge=DOWN).move_to([-1.2, 1.4, 0])
        tick_pi = Line(when(2024, 10), when(2024, 10) + DOWN * 0.5).set_stroke(COPY, 2)
        cousin = Text("flow matching: diffusion's cousin", font_size=22).set_color(GREY_A).next_to(flow, DOWN, buff=0.5)
        self.play(FadeOut(openvla), tick_ov.animate.set_stroke(GREY_C), run_time=0.4)
        self.play(ShowCreation(tick_pi), FadeIn(pi0, shift=UP * 0.1), FadeIn(vlm, shift=UP * 0.1), run_time=0.6)
        self.until("separate action")
        self.play(GrowArrow(link), FadeIn(expert, scale=0.9), run_time=0.6)
        self.until("draws them")
        self.play(ShowCreation(flow), run_time=0.9)
        self.until("a cousin")
        self.playw(FadeIn(cousin, shift=UP * 0.1), wait=0.3)

        ## And Gemini Robotics, from Google DeepMind, and NVIDIA's Groot call themselves V L A
        ## models too.
        tick_gem = Line(when(2025, 3), when(2025, 3) + DOWN * 0.5).set_stroke(COPY, 2)
        later = VGroup(
            card("Gemini Robotics · Google DeepMind · March 2025", COPY, 24, width=7.4, height=0.8),
            card("GR00T N1 · NVIDIA · March 2025", COPY, 24, width=7.4, height=0.8),
        ).arrange(DOWN, buff=0.35).move_to(DOWN * 0.3)
        self.play(FadeOut(VGroup(pi0, vlm, expert, link, flow, cousin)), tick_pi.animate.set_stroke(GREY_C), run_time=0.4)
        self.until("Gemini")
        self.play(ShowCreation(tick_gem), FadeIn(later[0], shift=UP * 0.1), run_time=0.6)
        self.until("Groot")
        self.playw(FadeIn(later[1], shift=UP * 0.1), wait=0.3)

        ## Actions as words was the trick. The idea underneath was bigger: a robot doesn't have
        ## to learn the world from scratch. It can borrow it from the web.
        words_ = snippet_cloud().scale(0.6).move_to(UP * 2.75).set_opacity(0.55)
        bot = robot_icon(COPY, 2.0).move_to(DOWN * 1.9)
        lines = VGroup(
            Text("Actions as words: the trick.", font_size=40),
            Text("Borrowing the world from the web: the idea.", font_size=40).set_color(COPY),
        ).arrange(DOWN, buff=0.4).move_to(UP * 0.3)
        self.play(FadeOut(VGroup(axis, marks, rt2, tick_ov, tick_pi, tick_gem, later)), run_time=0.5)
        self.play(FadeIn(lines[0], shift=UP * 0.15), run_time=0.6)
        self.until("The idea underneath")
        self.play(FadeIn(lines[1], shift=UP * 0.15), run_time=0.6)
        self.until("It can borrow")
        self.play(FadeIn(bot, shift=UP * 0.1), LaggedStart(*[FadeIn(w) for w in words_], lag_ratio=0.05), run_time=0.8)
        self.play(LaggedStart(*[w.animate.scale(0.2).move_to(bot.get_center()).set_opacity(0) for w in words_], lag_ratio=0.05), run_time=1.6)
        self.remove(words_)
        self.play(Flash(bot.get_center(), color=COPY, flash_radius=1.0), run_time=0.6)
        self.wait(0.8)
        # End card, with no narration over it: where the ideas come from
        sources = VGroup(
            Text("Brohan, Brown, Carbajal, Chebotar et al., RT-2: Vision-Language-Action Models Transfer Web Knowledge to Robotic Control (2023)", font_size=17),
            Text("Brohan et al., RT-1 (2022) · Kim et al., OpenVLA (2024) · Black et al., π0 (2024) · Gemini Robotics Team (2025) · NVIDIA, GR00T N1 (2025)", font_size=17),
        ).set_color(GREY_B).arrange(DOWN, buff=0.14).to_edge(DOWN, buff=0.35)
        self.playw(FadeOut(bot), FadeIn(sources, shift=UP * 0.2), wait=3)
