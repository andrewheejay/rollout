"""DAgger (Ross, Gordon and Bagnell, 2011), explained: why a copy that is right 99%
of the time still drives off the road, and the fix.

Each class is one clip. Each `##` line is the narration for the beat below it.
The voice sets the timing: a beat lasts at least as long as its line, and
self.until("words") cues an animation to the moment those words are spoken.

Render order: intro, copying, recovery, compounding, square, laps, rounds, why, results, outro
"""

from manimlib import *
from raenimgl import *
from narration import Narrated
from random import seed

seed(41)
np.random.seed(41)

# Two colours carry the whole video.
EXPERT = "#FF9F5A"  # warm: the person being copied, and every answer they give
COPY = MINT  # cool: the learner, and the places its own driving takes it
ASPHALT = "#232323"
HALF = 0.8  # half the width of the road, seen from above


# ---------------------------------------------------------------- shared pieces


def card(text, color, font_size=24, width=None, height=0.56):
    """A rounded label in one of the two colours."""
    label = Text(text, font_size=font_size)
    box = RoundedRectangle(
        width=width or label.get_width() + 0.5, height=height, corner_radius=0.1
    )
    box.set_stroke(color, 1.5).set_fill(color, opacity=0.14)
    label.move_to(box)
    return VGroup(box, label)


def quote_block(lines, font_size=34, color=WHITE, buff=0.22, t2c=None):
    """Lines of a quotation, one under the other; t2c colours phrases within them."""
    block = VGroup(*[Text(line, font_size=font_size).set_color(color) for line in lines])
    for text in block:
        for phrase, phrase_color in (t2c or {}).items():
            if phrase in text.text:
                text.set_color_by_text(phrase, phrase_color)
    return block.arrange(DOWN, buff=buff)


def dim(mob, factor):
    """A copy with every stroke and fill `factor` as opaque, for Transform(mob, dim(mob, 0.3)).

    (mob.animate.set_opacity would also fill in lines that were never filled.)
    """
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


def bend(x):
    """The middle of the road, seen from above: a gentle S across the screen."""
    return 0.45 * np.sin(0.5 * x + 0.3)


def lane(offset=lambda x: 0, y=0.0, x0=-7.8, x1=7.8, samples=160):
    """A path along the road, offset(x) to the side of its middle."""
    xs = np.linspace(x0, x1, samples)
    return VMobject().set_points_smoothly([np.array([x, y + bend(x) + offset(x), 0]) for x in xs])


def road(y=0.0, x0=-7.8, x1=7.8, samples=160):
    """A road across the screen from above: surface, edges, a dashed middle line."""
    xs = np.linspace(x0, x1, samples)
    top = [np.array([x, y + bend(x) + HALF, 0]) for x in xs]
    bottom = [np.array([x, y + bend(x) - HALF, 0]) for x in xs]
    surface = Polygon(*top, *bottom[::-1]).set_stroke(width=0).set_fill(ASPHALT, 1)
    edges = VGroup(VMobject().set_points_smoothly(top), VMobject().set_points_smoothly(bottom))
    edges.set_stroke(GREY_B, 2)
    middle = DashedVMobject(lane(y=y, x0=x0, x1=x1), num_dashes=50).set_stroke(GREY_C, 1.5, opacity=0.6)
    return VGroup(surface, edges, middle)


def band(spread, y=0.0, color=EXPERT, opacity=0.22, x0=-7.8, x1=7.8, samples=120):
    """The strip of road within `spread` of the middle: where the expert's drives go."""
    xs = np.linspace(x0, x1, samples)
    top = [np.array([x, y + bend(x) + spread, 0]) for x in xs]
    bottom = [np.array([x, y + bend(x) - spread, 0]) for x in xs[::-1]]
    return Polygon(*top, *bottom).set_stroke(width=0).set_fill(color, opacity)


def slip(at, side=1, rate=0.95):
    """Offset of a copy that holds the line until x = at, then drifts away ever faster."""
    return lambda x: side * 0.035 * (np.exp(rate * max(x - at, 0)) - 1)


def car(color, length=0.46):
    """A car from above, nose to the right."""
    body = RoundedRectangle(width=length, height=length * 0.56, corner_radius=length * 0.16)
    body.set_fill(color, 1).set_stroke(BLACK, 1)
    glass = RoundedRectangle(width=length * 0.2, height=length * 0.42, corner_radius=length * 0.05)
    glass.set_fill(BLACK, 0.5).set_stroke(width=0).move_to(body).shift(RIGHT * length * 0.14)
    vehicle = VGroup(body, glass)
    vehicle.heading = 0.0
    return vehicle


def place_on(vehicle, path, alpha):
    """Put the car at `alpha` of the way along the path, pointing along it."""
    a = float(np.clip(alpha, 0, 1))
    ahead = path.point_from_proportion(min(a + 0.004, 1))
    behind = path.point_from_proportion(max(a - 0.004, 0))
    angle = angle_of_vector(ahead - behind)
    vehicle.rotate(angle - vehicle.heading)
    vehicle.heading = angle
    vehicle.move_to(path.point_from_proportion(a))
    return vehicle


def drive(vehicle, path, **kwargs):
    kwargs.setdefault("rate_func", linear)
    return UpdateFromAlphaFunc(vehicle, lambda m, a: place_on(m, path, a), **kwargs)


def trail(vehicle, dots):
    """Dots stay hidden until the car has passed them."""
    def update(group):
        x = vehicle.get_x()
        for d in group:
            d.set_opacity(1 if d.get_x() <= x + 0.02 else 0)

    dots.add_updater(update)
    return dots


def records(path, n, color=EXPERT, radius=0.05, start=0.02, end=0.98, hollow=False):
    """Evenly spaced dots along a path: the moments a drive was recorded."""
    dots = VGroup()
    for a in np.linspace(start, end, n):
        d = Dot(path.point_from_proportion(a), radius=radius)
        if hollow:
            d.set_fill(BLACK, 1).set_stroke(color, 2)
        else:
            d.set_color(color)
        dots.add(d)
    return dots


def wheel(turn=0.0, radius=0.32, color=GREY_A):
    """A steering wheel, turned `turn` of a quarter turn to the right."""
    rim = Circle(radius=radius).set_stroke(color, 4)
    spokes = VGroup(Line(LEFT * radius, RIGHT * radius), Line(ORIGIN, DOWN * radius)).set_stroke(color, 4)
    hub = Dot(radius=radius * 0.2).set_fill(color, 1)
    return VGroup(rim, spokes, hub).rotate(-turn * PI / 2)


def view_geometry(shift, w, h):
    """Where the road sits in the driver's camera picture, for a car `shift` off centre."""
    horizon = h / 2 - h * 0.38
    vanish = -shift * w * 0.12
    left, right, middle = -0.45 * w - shift * 0.55 * w, 0.45 * w - shift * 0.55 * w, -shift * 0.55 * w
    return horizon, vanish, left, right, middle


def camera_view(shift=0.0, w=2.2, h=1.4):
    """The driver's camera picture: sky, ground, and the road running to the horizon."""
    horizon, vanish, left, right, middle = view_geometry(shift, w, h)
    bottom = -h / 2
    vp = np.array([vanish, horizon, 0])
    frame = Rectangle(width=w, height=h).set_stroke(GREY_B, 1.5).set_fill("#0E0E0E", 1)
    sky = Rectangle(width=w, height=h / 2 - horizon).set_stroke(width=0).set_fill("#1B2830", 1)
    sky.move_to([0, h / 2, 0], aligned_edge=UP)

    def toward(x):
        """From the vanishing point down to x on the bottom edge, stopped at the frame's sides."""
        end = np.array([x, bottom, 0])
        if abs(x) <= w / 2:
            return [end]
        side = np.sign(x) * w / 2
        t = (side - vanish) / (x - vanish)
        return [vp + t * (end - vp), np.array([side, bottom, 0])]

    right_side, left_side = toward(right), toward(left)
    surface = Polygon(vp, *right_side, *left_side[::-1]).set_stroke(width=0).set_fill("#4A4A4A", 1)
    edges = VGroup(Line(vp, right_side[0]), Line(vp, left_side[0])).set_stroke(WHITE, 2)
    paint = VGroup()
    if abs(middle) < w / 2:
        paint = DashedLine(vp, [middle, bottom, 0], dash_length=0.08).set_stroke(GREY_A, 1.5)
    return VGroup(frame, sky, surface, edges, paint)


def road_pixels(shift, cols, rows, w):
    """The same picture, shrunk to a few hundred grey squares."""
    h = w * rows / cols
    horizon, vanish, left, right, middle = view_geometry(shift, w, h)
    bottom = -h / 2
    pixels = VGroup()
    for j in range(rows):
        y = h / 2 - (j + 0.5) * h / rows
        for i in range(cols):
            x = -w / 2 + (i + 0.5) * w / cols
            if y > horizon:
                shade = 0.2
            else:
                t = (horizon - y) / (horizon - bottom)
                lx, rx = vanish + t * (left - vanish), vanish + t * (right - vanish)
                paint = 0.03 * w * t + 0.02 * w
                if abs(x - lx) < paint or abs(x - rx) < paint:
                    shade = 0.9
                elif lx < x < rx:
                    shade = 0.36
                else:
                    shade = 0.1
            square = Square(side_length=w / cols).set_stroke(width=0)
            pixels.add(square.set_fill(interpolate_color(BLACK, WHITE, shade), 1).move_to([x, y, 0]))
    return pixels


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


def across(width=6.0, labels=("left edge", "middle", "right edge")):
    """An axis for where the car is across the road, from one edge to the other."""
    axis = Line(LEFT * width / 2, RIGHT * width / 2).set_stroke(GREY_B, 2)
    ticks = VGroup()
    names = VGroup()
    for p, name in zip((0, 0.5, 1), labels):
        spot = axis.point_from_proportion(p)
        ticks.add(Line(spot + UP * 0.1, spot + DOWN * 0.1).set_stroke(GREY_B, 2))
        names.add(Text(name, font_size=18).set_color(GREY_B).next_to(spot, DOWN, buff=0.2))
    group = VGroup(axis, ticks, names)
    group.axis = axis
    return group


def hill(chart, shape, height, color, opacity=0.3):
    """How often the car is at each place across the road, as a filled curve over the axis."""
    axis = chart.axis
    start, end = axis.get_start(), axis.get_end()
    xs = np.linspace(-1, 1, 101)
    points = [start + (end - start) * (x + 1) / 2 + UP * height * shape(x) for x in xs]
    curve = VMobject().set_points_smoothly(points).set_stroke(color, 3)
    fill = Polygon(*points, end, start).set_stroke(width=0).set_fill(color, opacity)
    return VGroup(fill, curve)


def bell(width, center=0.0):
    return lambda x: float(np.exp(-((x - center) ** 2) / (2 * width**2)))


def gripper(color=COPY, scale=1.0):
    """Two fingers on a wrist, open."""
    wrist = Rectangle(width=0.18, height=0.5).set_fill(color, 1).set_stroke(width=0)
    palm = Rectangle(width=0.7, height=0.12).set_fill(color, 1).set_stroke(width=0)
    palm.next_to(wrist, DOWN, buff=0)
    fingers = VGroup(*[Rectangle(width=0.1, height=0.42).set_fill(color, 1).set_stroke(width=0) for _ in range(2)])
    fingers[0].next_to(palm, DOWN, buff=0).align_to(palm, LEFT)
    fingers[1].next_to(palm, DOWN, buff=0).align_to(palm, RIGHT)
    return VGroup(wrist, palm, fingers).scale(scale)


def shirt(color=GREY_B, scale=1.0):
    """A T-shirt laid flat, in outline."""
    outline = Polygon(
        [-0.35, 0.6, 0], [-0.95, 0.3, 0], [-0.75, -0.05, 0], [-0.5, 0.08, 0], [-0.5, -0.8, 0],
        [0.5, -0.8, 0], [0.5, 0.08, 0], [0.75, -0.05, 0], [0.95, 0.3, 0], [0.35, 0.6, 0],
        [0.15, 0.45, 0], [-0.15, 0.45, 0],
    )
    return outline.set_stroke(color, 3).set_fill(color, 0.1).scale(scale)


def van(color=GREY_A):
    """A van from the side, nose to the right, with a camera on the roof."""
    body = Polygon([-1.4, -0.35, 0], [1.25, -0.35, 0], [1.4, -0.05, 0], [1.1, 0.6, 0], [-1.4, 0.6, 0])
    body.set_stroke(color, 3).set_fill(BLACK, 1)
    windows = VGroup(
        Polygon([0.55, 0.12, 0], [1.12, 0.12, 0], [0.95, 0.5, 0], [0.55, 0.5, 0]),
        Rectangle(width=0.55, height=0.36).move_to([0.05, 0.31, 0]),
        Rectangle(width=0.55, height=0.36).move_to([-0.65, 0.31, 0]),
    ).set_stroke(color, 2).set_fill(color, 0.15)
    wheels = VGroup(*[Circle(radius=0.22).move_to([x, -0.38, 0]) for x in (-0.85, 0.8)])
    wheels.set_stroke(color, 3).set_fill("#111111", 1)
    rack = Rectangle(width=1.6, height=0.14).set_stroke(color, 2).set_fill(BLACK, 1).move_to([-0.3, 0.7, 0])
    lens = Square(side_length=0.16).set_stroke(width=0).set_fill(COPY, 1).move_to([0.85, 0.71, 0])
    return VGroup(body, windows, wheels, rack, lens)


def track_loop(center=ORIGIN, rx=2.6, ry=1.55):
    """A closed race track from above, as a smooth loop."""
    ts = np.linspace(0, TAU, 121)
    points = [center + np.array([rx * np.cos(t) + 0.35 * np.cos(2 * t), ry * np.sin(t) + 0.3 * np.sin(2 * t), 0]) for t in ts]
    return VMobject().set_points_smoothly(points)


def race_track(path):
    """The track drawn around its racing line: kerb, surface, dashed middle."""
    kerb = path.copy().set_stroke(GREY_B, 52)
    surface = path.copy().set_stroke(ASPHALT, 46)
    middle = DashedVMobject(path.copy(), num_dashes=60).set_stroke(GREY_C, 1.5, opacity=0.6)
    return VGroup(kerb, surface, middle)


def falls_chart(width=5.0, height=3.0):
    """Falls per lap against laps of training data, drawn as a shape, not to scale."""
    axes = Axes(
        x_range=(0, 20, 5), y_range=(0, 4, 1), width=width, height=height,
        axis_config=dict(include_tip=False, stroke_color=GREY_B, tick_size=0.04),
    )
    x_label = Text("laps of training data", font_size=18).set_color(GREY_B)
    x_label.next_to(axes.x_axis, DOWN, buff=0.25)
    y_label = Text("falls per lap", font_size=18).set_color(GREY_B).rotate(PI / 2)
    y_label.next_to(axes.y_axis, LEFT, buff=0.2)
    zero = Text("0", font_size=16).set_color(GREY_B).next_to(axes.c2p(0, 0), LEFT, buff=0.12)
    numbers = VGroup(
        *[Text(str(n), font_size=16).set_color(GREY_B).next_to(axes.c2p(n, 0), DOWN, buff=0.1) for n in (5, 10, 15, 20)]
    )
    chart = VGroup(axes, x_label, y_label, zero, numbers)
    chart.axes = axes
    return chart


def block_hero(color=COPY, side=0.42):
    """A small square character with eyes: our stand-in for the game's player."""
    body = Square(side_length=side).set_fill(color, 1).set_stroke(width=0)
    eyes = VGroup(*[Dot(radius=side * 0.07).set_fill(BLACK, 1) for _ in range(2)]).arrange(RIGHT, buff=side * 0.18)
    eyes.move_to(body).shift(UP * side * 0.12 + RIGHT * side * 0.12)
    return VGroup(body, eyes)


def brick_wall(rows=4, side=0.36):
    """A column of bricks to jump over."""
    bricks = VGroup(*[Square(side_length=side) for _ in range(rows)]).arrange(UP, buff=0)
    return bricks.set_stroke("#8A5A3C", 2).set_fill("#4A2F20", 1)


def algorithm_box(font_size=28):
    """DAgger in five lines."""
    rows = [
        ("D  ←  the expert's own drives", 0),
        ("repeat:", 0),
        ("train the policy on D", 1),
        ("let the policy drive, and record where it goes", 1),
        ("ask the expert what to do in each of those places", 1),
        ("add those examples to D", 1),
    ]
    lines = VGroup()
    for text, indent in rows:
        line = Text(text, font_size=font_size)
        for phrase, color in (("the expert", EXPERT), ("the policy", COPY)):
            if phrase in text:
                line.set_color_by_text(phrase, color)
        line.indent = indent
        lines.add(line)
    lines.arrange(DOWN, buff=0.28, aligned_edge=LEFT)
    for line in lines:
        line.shift(RIGHT * 0.7 * line.indent)
    box = SurroundingRectangle(lines, buff=0.45).set_stroke(GREY_B, 1.5).set_fill(BLACK, 1)
    box.round_corners(0.15)
    return VGroup(box, lines)


# ------------------------------------------------------------------------ clips


class intro(Narrated, InteractiveScene, Scene2D):
    def construct(self):
        y0 = -1.5
        street = road(y=y0)

        ## Imagine teaching a car to drive by copying a person. You record a good driver
        ## for hours: what the camera sees, and how they turn the wheel.
        path = lane(lambda x: 0.03 * np.sin(2.1 * x), y=y0)  # a good driver, not quite a machine
        driver = place_on(car(EXPERT), path, 0.0)
        who = VGroup(person(0.55, EXPERT), Text("a good driver", font_size=24).set_color(EXPERT))
        who.arrange(RIGHT, buff=0.2).move_to(LEFT * 4.6 + DOWN * 3.3)
        view = camera_view(0.0, w=2.6, h=1.6).move_to(LEFT * 2.6 + UP * 1.7)
        view_label = Text("what the camera sees", font_size=22).set_color(GREY_A).next_to(view, UP, buff=0.18)
        turn = wheel(0.0, radius=0.55, color=EXPERT).move_to(RIGHT * 2.6 + UP * 1.7)
        turn_label = Text("how they turn the wheel", font_size=22).set_color(GREY_A)
        turn_label.next_to(turn, UP, buff=0.18).align_to(view_label, UP)
        dots = trail(driver, records(path, 46))
        self.play(FadeIn(street[0]), ShowCreation(street[1]), ShowCreation(street[2]), run_time=1.0)
        self.play(FadeIn(driver, scale=0.8), FadeIn(who, shift=RIGHT * 0.2))
        self.add(dots)
        # The wheel follows the bends of the road as the car drives them
        turn.angle = 0.0

        def steer(m):
            target = -(driver.heading) * 1.6
            m.rotate(target - m.angle)
            m.angle = target

        self.until("You record")
        turn.add_updater(steer)
        self.play(
            drive(driver, path),
            FadeIn(view, time_span=(0.6, 1.4)),
            FadeIn(view_label, time_span=(0.6, 1.4)),
            FadeIn(turn, time_span=(2.0, 2.8)),
            FadeIn(turn_label, time_span=(2.0, 2.8)),
            run_time=max(self.left() - 0.3, 4.0),
        )
        turn.clear_updaters()
        dots.clear_updaters()
        self.wait(0.2)

        ## Then you train a network to do the same. Shown a picture from the drive, it picks
        ## the driver's steering ninety-nine times out of a hundred.
        net = network().move_to(UP * 1.7)
        guess = wheel(0.0, radius=0.55, color=COPY).move_to(turn)
        arrows = VGroup(
            Arrow(view.get_right(), net.get_left(), buff=0.15),
            Arrow(net.get_right(), guess.get_left(), buff=0.15),
        ).set_color(GREY_B)
        grid = VGroup(*[Square(side_length=0.2) for _ in range(100)]).arrange_in_grid(10, 10, buff=0.05)
        grid.set_stroke(width=0).set_fill(GREY_D, 1).move_to(DOWN * 1.55 + LEFT * 1.6)
        wrong = 67
        score = VGroup(
            Text("same as the driver", font_size=26).set_color(COPY),
            Text("99 of 100 pictures", font_size=40).set_color(COPY),
        ).arrange(DOWN, buff=0.15, aligned_edge=LEFT).next_to(grid, RIGHT, buff=0.6)
        self.play(
            FadeOut(VGroup(street, driver, dots, who)),
            FadeOut(turn_label),
            view_label.animate.set_opacity(0.6),
            run_time=0.6,
        )
        self.play(FadeIn(net, scale=0.9), GrowArrow(arrows[0]))
        self.until("Shown a picture")
        self.play(GrowArrow(arrows[1]), FadeTransform(turn, guess), FadeIn(grid, lag_ratio=0.005), run_time=0.9)
        self.until("ninety-nine")
        self.play(
            LaggedStart(*[c.animate.set_fill(COPY, 1) for k, c in enumerate(grid) if k != wrong], lag_ratio=0.01),
            grid[wrong].animate.set_stroke(WHITE, 1.5),
            run_time=1.2,
        )
        self.playw(FadeIn(score, shift=LEFT * 0.2), wait=0.3)

        ## Now let it drive on its own. It drifts a little, then a little more, and it
        ## ends up off the road.
        y1 = -0.3
        street = road(y=y1)
        at = -3.6
        off = lane(slip(at), y=y1, x1=at + 3.75)
        copy = place_on(car(COPY), off, 0.0)
        tag = Text("the copy, driving", font_size=24).set_color(COPY).move_to(LEFT * 4.7 + UP * 1.6)
        line = off.copy().set_stroke(COPY, 2, opacity=0.8)
        self.play(FadeOut(VGroup(view, view_label, net, arrows, guess, grid, score)), run_time=0.6)
        self.play(FadeIn(street[0]), ShowCreation(street[1]), ShowCreation(street[2]), FadeIn(copy), FadeIn(tag), run_time=0.8)
        self.until("It drifts")
        self.play(
            drive(copy, off), ShowCreation(line, rate_func=linear),
            run_time=max(self.time_to("ends up off") + 0.5, 3.0),
        )
        self.playw(Flash(copy.get_center(), color=COPY, flash_radius=0.45, line_length=0.3), copy.animate.rotate(0.8), wait=0.5)

        ## The network isn't broken. The trouble is the way it learned: by copying.
        scene = VGroup(street, copy, line, tag)
        tick = VMobject().set_points_as_corners([LEFT * 0.22 + UP * 0.02, DOWN * 0.2 + LEFT * 0.04, RIGHT * 0.3 + UP * 0.32])
        fine = VGroup(Text("the network", font_size=34), tick.set_stroke(COPY, 6)).arrange(RIGHT, buff=0.35)
        trouble = VGroup(
            Text("the way it learned:", font_size=34),
            Text("by copying", font_size=34).set_color(EXPERT),
        ).arrange(RIGHT, buff=0.25)
        VGroup(fine, trouble).arrange(DOWN, buff=0.7).move_to(UP * 0.2)
        self.play(Transform(scene, dim(scene, 0.15)), run_time=0.6)
        self.play(FadeIn(fine, shift=UP * 0.2))
        self.until("The trouble")
        self.play(FadeIn(trouble[0], shift=UP * 0.2))
        self.until("by copying")
        self.playw(FadeIn(trouble[1], shift=UP * 0.2), wait=0.4)

        ## In 2011, Stéphane Ross, Geoffrey Gordon and Drew Bagnell at Carnegie Mellon
        ## published a fix: an algorithm a few lines long.
        title = quote_block(
            ["A Reduction of Imitation Learning and Structured Prediction", "to No-Regret Online Learning"],
            font_size=32, buff=0.16,
        )
        authors = Text("Stéphane Ross, Geoffrey J. Gordon, J. Andrew Bagnell", font_size=26)
        where = Text("Carnegie Mellon University · AISTATS 2011", font_size=22).set_color(GREY_B)
        paper = VGroup(title, authors, where).arrange(DOWN, buff=0.35).move_to(UP * 1.0)
        sketch = VGroup(
            *[
                RoundedRectangle(width=w, height=0.12, corner_radius=0.05).set_stroke(width=0).set_fill(GREY_C, 1)
                for w in (2.2, 1.0, 1.8, 2.6, 2.4, 1.6)
            ]
        ).arrange(DOWN, buff=0.16, aligned_edge=LEFT)
        for bar, indent in zip(sketch, (0, 0, 1, 1, 1, 1)):
            bar.shift(RIGHT * 0.35 * indent)
        sketch_box = SurroundingRectangle(sketch, buff=0.3).set_stroke(GREY_B, 1.5).round_corners(0.12)
        algorithm = VGroup(sketch_box, sketch).next_to(paper, DOWN, buff=0.7)
        self.play(FadeOut(VGroup(scene, fine, trouble)), run_time=0.5)
        self.play(FadeIn(title, shift=UP * 0.2), run_time=0.8)
        self.until("Stéphane")
        self.play(FadeIn(authors, shift=UP * 0.2), FadeIn(where, shift=UP * 0.2))
        self.until("a few lines")
        self.playw(FadeIn(algorithm, shift=UP * 0.2), wait=0.3)

        ## It's called Dagger.
        name = Text("DAgger", font_size=110)
        name[0:2].set_color(COPY)  # the D and the A, for Dataset Aggregation
        long_name = Text("Dataset Aggregation", font_size=34).set_color(GREY_A).next_to(name, DOWN, buff=0.4)
        hook = Text("why a copy that is 99% right still crashes", font_size=26).set_color(GREY_B)
        hook.next_to(long_name, DOWN, buff=0.5)
        self.play(FadeOut(VGroup(paper, algorithm)), run_time=0.4)
        self.play(Write(name), run_time=0.9)
        self.playw(FadeIn(long_name, shift=UP * 0.2), FadeIn(hook, shift=UP * 0.2), wait=0.3)


class copying(Narrated, InteractiveScene, Scene2D):
    def construct(self):
        ## Learning by copying has a name: behaviour cloning. Every moment of the drive
        ## becomes one example. The picture is the question, and what the driver did is
        ## the answer.
        title = Text("behaviour cloning", font_size=48).to_edge(UP, buff=0.6)
        rows = VGroup()
        for shift, turn in [(0.05, -0.1), (-0.12, 0.25), (0.2, -0.35), (-0.02, 0.05)]:
            picture = camera_view(shift, w=1.5, h=0.9)
            answer = wheel(turn, radius=0.3, color=EXPERT)
            arrow = Arrow(LEFT * 0.5, RIGHT * 0.5).set_color(GREY_B)
            rows.add(VGroup(picture, arrow, answer).arrange(RIGHT, buff=0.35))
        rows.arrange(DOWN, buff=0.22).move_to(DOWN * 0.45)
        question = Text("the question", font_size=24).set_color(GREY_A).next_to(rows[0][0], UP, buff=0.3)
        answer = Text("the answer", font_size=24).set_color(EXPERT).next_to(rows[0][2], UP, buff=0.3)
        self.playw(Write(title), run_time=1.0, wait=0.2)
        self.until("Every moment")
        self.play(LaggedStart(*[FadeIn(r, shift=UP * 0.2) for r in rows], lag_ratio=0.3), run_time=1.6)
        self.until("The picture")
        self.play(FadeIn(question, shift=UP * 0.2))
        self.until("what the driver")
        self.playw(FadeIn(answer, shift=UP * 0.2), wait=0.3)

        ## It's ordinary supervised learning, the same recipe that teaches a network to
        ## tell cats from dogs.
        driving = VGroup(rows, question, answer)
        pets = VGroup()
        for animal in ("cat", "dog", "cat", "dog"):
            photo = VGroup(
                Rectangle(width=1.5, height=0.9).set_stroke(GREY_B, 1.5).set_fill("#151515", 1),
                Text("a photo", font_size=18).set_color(GREY_C),
            )
            arrow = Arrow(LEFT * 0.5, RIGHT * 0.5).set_color(GREY_B)
            label = Text(animal, font_size=28).set_color(GREY_A)
            label = VGroup(label, Rectangle(width=0.6, height=0.6).set_opacity(0))  # same width as a wheel
            pets.add(VGroup(photo, arrow, label).arrange(RIGHT, buff=0.35))
        pets.arrange(DOWN, buff=0.22).match_y(rows)
        recipe = Text("supervised learning: input → label", font_size=28).set_color(GREY_A)
        recipe.next_to(title, DOWN, buff=0.35)
        self.play(driving.animate.shift(LEFT * 3.2), run_time=0.8)
        pets.shift(RIGHT * 3.2)
        self.until("supervised")
        self.play(FadeIn(recipe, shift=DOWN * 0.2))
        self.until("cats from dogs")
        self.playw(LaggedStart(*[FadeIn(p, shift=UP * 0.2) for p in pets], lag_ratio=0.2), run_time=1.0, wait=0.3)

        ## And it can work surprisingly well. Around 1990, Dean Pomerleau at Carnegie
        ## Mellon trained a network called ALVINN to steer a van by watching a person
        ## drive.
        vehicle = van().scale(1.15).move_to(LEFT * 3.4 + DOWN * 0.6)
        name = Text("ALVINN", font_size=60).move_to(RIGHT * 2.6 + UP * 1.6)
        expanded = Text("Autonomous Land Vehicle In a Neural Network", font_size=20).set_color(GREY_B)
        expanded.next_to(name, DOWN, buff=0.2)
        byline = Text("Dean Pomerleau, Carnegie Mellon", font_size=26).next_to(expanded, DOWN, buff=0.45)
        teacher = VGroup(person(0.7, EXPERT), Text("a person drives", font_size=22).set_color(EXPERT))
        teacher.arrange(DOWN, buff=0.15).next_to(vehicle, UP, buff=0.5)
        self.play(FadeOut(VGroup(title, recipe, driving, pets)), run_time=0.6)
        self.until("Around 1990")
        self.play(FadeIn(byline, shift=UP * 0.2))
        self.until("called ALVINN")
        self.play(Write(name), FadeIn(expanded), run_time=1.0)
        self.until("to steer a van")
        self.play(FadeIn(vehicle, shift=RIGHT * 0.3))
        self.until("by watching")
        self.playw(FadeIn(teacher, shift=DOWN * 0.2), wait=0.3)

        ## It saw the road through a camera image shrunk to thirty by thirty-two pixels.
        ## In under five minutes of watching, it learned to steer the van down the road by
        ## itself.
        pixels = road_pixels(0.05, 32, 30, 3.0).move_to(RIGHT * 2.6 + DOWN * 1.35)
        size = Text("30 × 32 pixels", font_size=22).set_color(GREY_A).next_to(pixels, DOWN, buff=0.2)
        lens = vehicle[4]
        beam = Line(lens.get_center(), pixels.get_left() + UP * 0.6).set_stroke(COPY, 1.5, opacity=0.6)
        minutes = Text("under 5 minutes of watching", font_size=26).set_color(COPY)
        minutes.next_to(vehicle, DOWN, buff=0.75)
        self.play(
            VGroup(name, expanded, byline).animate.shift(UP * 0.55),
            FadeIn(pixels, lag_ratio=0.001), ShowCreation(beam), run_time=1.2,
        )
        self.play(FadeIn(size))
        self.until("In under five")
        self.play(FadeIn(minutes, shift=UP * 0.2))
        self.until("by itself")
        self.playw(
            FadeOut(teacher, shift=UP * 0.2),
            vehicle[0].animate.set_stroke(COPY),
            vehicle[1].animate.set_stroke(COPY).set_fill(COPY, 0.15),
            wait=0.6,
        )


class recovery(Narrated, InteractiveScene, Scene2D):
    def construct(self):
        y0 = 1.3
        street = road(y=y0)
        path = lane(lambda x: 0.03 * np.sin(2.3 * x + 1), y=y0)
        driver = place_on(car(EXPERT), path, 0.0)
        dots = trail(driver, records(path, 46))
        chart = across(7.0).move_to(DOWN * 2.6)
        heading = Text("training pictures, by where the car was across the road", font_size=22).set_color(GREY_A)
        heading.move_to(DOWN * 0.6)
        growing = ValueTracker(0.02)
        pile = always_redraw(lambda: hill(chart, bell(0.06), growing.get_value(), EXPERT))

        ## But Pomerleau ran into a problem, and described it clearly. A good driver
        ## keeps to the middle of the road.
        self.play(FadeIn(street[0]), ShowCreation(street[1]), ShowCreation(street[2]), FadeIn(driver), run_time=1.0)
        self.add(dots)
        self.play(FadeIn(chart), FadeIn(heading), run_time=0.6)
        self.add(pile)
        self.until("A good driver")
        self.play(drive(driver, path), growing.animate.set_value(1.5), run_time=max(self.left() + 0.2, 3.0))
        dots.clear_updaters()

        ## So the network is never shown what to do when it's a little off centre.
        pile.clear_updaters()
        gaps = VGroup()
        for side in (-1, 1):
            spot = chart.axis.point_from_proportion(0.5 + side * 0.3)
            box = DashedVMobject(Rectangle(width=2.4, height=1.4), num_dashes=40).set_stroke(GREY_B, 1.5)
            box.move_to(spot + UP * 0.8)
            gaps.add(VGroup(box, Text("no examples", font_size=20).set_color(GREY_B).move_to(box)))
        ghost = car(COPY).move_to(path.point_from_proportion(0.55) + DOWN * 0.5)
        ghost.set_fill(opacity=0).set_stroke(COPY, 2)
        what = Text("?", font_size=36).set_color(COPY).next_to(ghost, RIGHT, buff=0.2)
        self.play(FadeIn(ghost), FadeIn(what))
        self.until("a little off")
        self.playw(LaggedStart(*[FadeIn(g) for g in gaps], lag_ratio=0.3), run_time=0.8, wait=0.5)

        ## In his words: when driving for itself, the network is bound to eventually make a
        ## mistake, so it must be prepared to recover by steering the vehicle back to the
        ## road center.
        quote = quote_block(
            [
                "“When driving for itself, the network is bound",
                "to eventually make a mistake, so it must be prepared",
                "to recover by steering the vehicle",
                "back to the road center.”",
            ],
            font_size=34,
            t2c={"to recover": COPY},
        )
        credit = Text("Dean Pomerleau, Efficient Training of Artificial Neural Networks", font_size=20)
        credit_2 = Text("for Autonomous Navigation, 1991", font_size=20)
        credits = VGroup(credit, credit_2).arrange(DOWN, buff=0.1).set_color(GREY_B)
        credits.next_to(quote, DOWN, buff=0.5)
        VGroup(quote, credits).move_to(ORIGIN)
        self.play(FadeOut(VGroup(street, driver, dots, chart, heading, pile, gaps, ghost, what)), run_time=0.6)
        self.play(FadeIn(credits))
        for line, cue in zip(quote, ["when driving", "to eventually", "to recover", "back to the road"]):
            self.until(cue)
            self.play(FadeIn(line, shift=UP * 0.2), run_time=0.6)
        self.wait(0.4)

        ## His fix was clever. He shifted each camera image sideways in software, fourteen
        ## times, so the van seemed to be off centre, and worked out the steering that would
        ## bring it back.
        original = camera_view(0.0, w=2.6, h=1.6).move_to(UP * 1.6)
        original_label = Text("one picture from the drive", font_size=22).set_color(GREY_A)
        original_label.next_to(original, UP, buff=0.18)
        shifts = np.linspace(-0.7, 0.7, 15)
        fan = VGroup()
        for s in shifts:
            view = camera_view(s, w=0.82, h=0.52)
            fix = wheel(-1.1 * s, radius=0.15, color=EXPERT)
            fan.add(VGroup(view, fix).arrange(DOWN, buff=0.15))
        fan.arrange(RIGHT, buff=0.08).move_to(DOWN * 1.2)
        fan_label = Text("1 picture → 15 examples", font_size=26).set_color(EXPERT).next_to(fan, DOWN, buff=0.4)
        self.play(FadeOut(VGroup(quote, credits)), run_time=0.5)
        self.play(FadeIn(original, shift=UP * 0.2), FadeIn(original_label))
        self.until("He shifted")
        middle = 7
        self.play(TransformFromCopy(original, fan[middle][0]), run_time=0.7)
        others = [k for k in range(15) if k != middle]
        self.play(
            LaggedStart(*[TransformFromCopy(fan[middle][0], fan[k][0]) for k in others], lag_ratio=0.08),
            run_time=max(self.time_to("worked out") - 0.1, 1.5),
        )
        self.until("worked out")
        self.play(LaggedStart(*[FadeIn(f[1], scale=0.6) for f in fan], lag_ratio=0.06), run_time=1.2)
        self.playw(FadeIn(fan_label, shift=UP * 0.2), wait=0.3)

        ## That works for a road seen through a camera. But there's no simple trick like
        ## it for faking the mistakes of a robot arm folding a shirt.
        works = Text("works for a road", font_size=26).set_color(EXPERT)
        roads = VGroup(original, original_label, fan, fan_label)
        self.play(roads.animate.scale(0.55).to_edge(LEFT, buff=0.4).shift(UP * 0.4), run_time=0.8)
        works.next_to(roads, DOWN, buff=0.3)
        self.play(FadeIn(works, shift=UP * 0.2))
        hand = gripper(COPY, 1.1).move_to(RIGHT * 3.6 + UP * 1.0)
        cloth = shirt(GREY_B, 1.4).move_to(RIGHT * 3.6 + DOWN * 1.1)
        unknown = Text("?", font_size=72).set_color(GREY_A).next_to(cloth, RIGHT, buff=0.5)
        arm_label = Text("a robot arm folding a shirt", font_size=26).set_color(COPY).next_to(cloth, DOWN, buff=0.4)
        self.until("no simple trick")
        self.play(FadeIn(hand, shift=DOWN * 0.2), FadeIn(cloth))
        self.until("robot arm")
        self.playw(FadeIn(arm_label, shift=UP * 0.2), FadeIn(unknown, scale=0.8), hand.animate.shift(DOWN * 0.3), wait=0.6)


class compounding(Narrated, InteractiveScene, Scene2D):
    def construct(self):
        y0 = 1.25
        street = road(y=y0)
        known = band(0.17, y=y0)
        known_label = Text("where the expert goes: the training data", font_size=22).set_color(EXPERT)
        known_label.move_to(UP * 3.45)

        ## Here is the general problem. A copy learns from the places the expert goes.
        ## That's where its ninety-nine percent was measured.
        self.play(FadeIn(street[0]), ShowCreation(street[1]), ShowCreation(street[2]), run_time=1.0)
        self.until("A copy learns")
        self.play(FadeIn(known), FadeIn(known_label, shift=DOWN * 0.2))
        measured = card("99% right here", EXPERT, font_size=22)
        measured.move_to([-4.6, y0 + bend(-4.6) - 1.3, 0])
        pointer = Line(measured.get_top(), [-4.6, y0 + bend(-4.6) - 0.1, 0]).set_stroke(EXPERT, 1.5)
        self.until("ninety-nine")
        self.playw(FadeIn(measured, shift=UP * 0.2), ShowCreation(pointer), wait=0.5)

        ## One small mistake, and the car is somewhere the expert never was. There are no
        ## examples from here, so its next guess is worse,
        at = -3.0
        first = lane(slip(at, side=-1), y=y0, x0=-7.8, x1=at + 2.1, samples=140)
        second = lane(slip(at, side=-1), y=y0, x0=at + 2.1, x1=at + 3.0, samples=40)
        third = lane(slip(at, side=-1), y=y0, x0=at + 3.0, x1=at + 3.75, samples=40)
        copy = place_on(car(COPY), first, 0.0)
        drawn = first.copy().set_stroke(COPY, 2, opacity=0.85)
        self.play(FadeOut(VGroup(measured, pointer)), FadeIn(copy), run_time=0.5)
        self.until("One small")
        self.play(drive(copy, first), ShowCreation(drawn, rate_func=linear), run_time=max(self.time_to("There are no") - 0.1, 2.5))
        ring = DashedVMobject(Circle(radius=0.55), num_dashes=24).set_stroke(GREY_A, 1.5).move_to(copy)
        nothing = Text("no examples here", font_size=22).set_color(GREY_A).next_to(ring, DOWN, buff=0.12)
        self.play(ShowCreation(ring), FadeIn(nothing), run_time=0.6)
        self.until("next guess")
        drawn_2 = second.copy().set_stroke(COPY, 2, opacity=0.85)
        self.play(drive(copy, second), ShowCreation(drawn_2, rate_func=linear), FadeOut(VGroup(ring, nothing)), run_time=0.9)

        ## and that takes it further from anything it has seen. The errors don't just add
        ## up. They compound.
        drawn_3 = third.copy().set_stroke(COPY, 2, opacity=0.85)
        self.play(drive(copy, third), ShowCreation(drawn_3, rate_func=linear), run_time=0.9)
        self.play(Flash(copy.get_center(), color=COPY, flash_radius=0.45, line_length=0.3), copy.animate.rotate(-0.8))
        steps = VGroup(
            *[Text(t, font_size=26).set_color(c) for t, c in [("small", GREY_A), ("→ bigger", GREY_A), ("→ off the road", COPY)]]
        ).arrange(RIGHT, buff=0.3)
        steps.move_to(DOWN * 1.2)
        compound = Text("errors compound", font_size=44).set_color(COPY).next_to(steps, DOWN, buff=0.45)
        self.play(FadeIn(steps, lag_ratio=0.3), run_time=1.0)
        self.until("They compound")
        self.playw(FadeIn(compound, shift=UP * 0.2), wait=0.5)

        ## In machine learning terms, the training data and the test come from different
        ## places. Training is the expert's driving. The test is wherever the copy's own
        ## driving takes it.
        chart = across(7.0).move_to(DOWN * 2.75)
        train = hill(chart, bell(0.08), 1.6, EXPERT)
        test = hill(chart, lambda x: 0.55 * bell(0.45)(x) + 0.25 * bell(0.18, -0.85)(x), 1.6, COPY)
        train_label = Text("training: the expert's driving", font_size=22).set_color(EXPERT)
        train_label.next_to(chart.axis.get_center() + UP * 1.6, RIGHT, buff=0.3)
        test_label = Text("test: the copy's own driving", font_size=22).set_color(COPY)
        test_label.move_to(chart.axis.point_from_proportion(0.2) + UP * 1.35)
        self.play(FadeOut(VGroup(steps, compound)), Transform(faded := VGroup(street, known, drawn, drawn_2, drawn_3, copy), dim(faded, 0.35)), FadeOut(known_label), run_time=0.6)
        self.play(FadeIn(chart))
        self.until("Training is")
        self.play(FadeIn(train, shift=UP * 0.2), FadeIn(train_label))
        self.until("The test")
        self.play(FadeIn(test, shift=UP * 0.2), FadeIn(test_label))
        # The copy's own drive, lit up again: that is where its test happened
        self.until("own driving")
        driven = VGroup(drawn, drawn_2, drawn_3).copy().set_stroke(WHITE, 5, opacity=1)
        self.playw(
            *[ShowPassingFlash(d, time_width=0.6) for d in driven],
            Indicate(test_label, color=COPY, scale_factor=1.08),
            run_time=1.4, wait=0.4,
        )


class square(Narrated, InteractiveScene, Scene2D):
    def construct(self):
        steps = 100
        chance = 0.01

        ## Ross and Bagnell put numbers on this in 2010. Say the copy slips with a one
        ## percent chance at each step, and after a slip, it can't find its way back.
        source = Text("Ross & Bagnell, Efficient Reductions for Imitation Learning, 2010", font_size=22)
        source.set_color(GREY_B).to_edge(UP, buff=0.45)
        cells = VGroup(*[Rectangle(width=0.1, height=0.42) for _ in range(steps)]).arrange(RIGHT, buff=0.02)
        cells.set_stroke(width=0).set_fill(GREY_D, 1).move_to(UP * 2.35)
        row_label = Text("100 steps, a 1% chance of a slip at each", font_size=22).set_color(GREY_A)
        row_label.next_to(cells, DOWN, buff=0.2)
        self.play(FadeIn(source))
        self.until("Say the copy")
        self.play(FadeIn(cells, lag_ratio=0.01), run_time=1.0)
        self.play(FadeIn(row_label, shift=UP * 0.2))
        # One slip, and everything after it off course
        slip_at = 54
        self.until("after a slip")
        self.play(cells[slip_at].animate.set_fill(COPY, 1), run_time=0.3)
        self.playw(LaggedStart(*[c.animate.set_fill(COPY, 0.75) for c in cells[slip_at + 1:]], lag_ratio=0.03), run_time=1.0, wait=0.2)

        ## If every step were a fresh one percent chance, a hundred steps would cost about
        ## one mistake. That's this thin strip.
        axes = Axes(
            x_range=(0, steps, 20), y_range=(0, 1, 0.5), width=9.5, height=3.6,
            axis_config=dict(include_tip=False, stroke_color=GREY_B, tick_size=0.04),
        ).move_to(DOWN * 1.15 + LEFT * 0.6)
        x_label = Text("step", font_size=20).set_color(GREY_B).next_to(axes.x_axis, DOWN, buff=0.3)
        y_label = Text("chance this step goes wrong", font_size=20).set_color(GREY_B)
        y_label.next_to(axes.y_axis, UP, buff=0.2).align_to(axes.y_axis, LEFT)
        numbers = VGroup(
            *[Text(str(n), font_size=16).set_color(GREY_B).next_to(axes.c2p(n, 0), DOWN, buff=0.1) for n in (20, 40, 60, 80, 100)],
            *[Text(t, font_size=16).set_color(GREY_B).next_to(axes.c2p(0, v), LEFT, buff=0.1) for t, v in (("0", 0), ("50%", 0.5), ("100%", 1))],
        )

        def area(f, color, opacity):
            ts = np.linspace(0, steps, 101)
            top = [axes.c2p(t, f(t)) for t in ts]
            return Polygon(*top, axes.c2p(steps, 0), axes.c2p(0, 0)).set_stroke(color, 2).set_fill(color, opacity)

        strip = area(lambda t: chance, GREY_A, 0.8)
        strip_label = Text("≈ 1 wrong step", font_size=24).set_color(GREY_A)
        strip_label.next_to(axes.c2p(100, chance), RIGHT, buff=0.2)
        self.play(
            cells[slip_at:].animate.set_fill(GREY_D, 1),
            FadeIn(VGroup(axes, x_label, y_label, numbers)),
            run_time=0.8,
        )
        self.until("one mistake")
        self.play(cells[23].animate.set_fill(GREY_A, 1), run_time=0.4)
        self.until("thin strip")
        self.playw(FadeIn(strip), FadeIn(strip_label, shift=LEFT * 0.2), wait=0.4)

        ## But a slip sticks. Every step after it is wrong too, so the chance of being off
        ## course keeps climbing. Add it up, and about thirty-seven of the hundred steps go
        ## wrong.
        climb = lambda t: 1 - (1 - chance) ** t
        curve = axes.get_graph(climb, x_range=(0, steps)).set_stroke(COPY, 3)
        under = area(climb, COPY, 0.35)
        total = sum(climb(t) for t in range(1, steps + 1))  # 37.2
        count = DecimalNumber(37, num_decimal_places=0, font_size=40).set_color(COPY)
        count_label = Text("wrong steps", font_size=24).set_color(COPY)
        counter = VGroup(Text("≈", font_size=40).set_color(COPY), count, count_label).arrange(RIGHT, buff=0.15)
        counter.move_to(axes.c2p(72, 0.82))
        count.set_value(0)
        self.play(cells[23].animate.set_fill(GREY_D, 1), run_time=0.3)
        self.until("Every step after")
        self.play(cells[slip_at].animate.set_fill(COPY, 1), LaggedStart(*[c.animate.set_fill(COPY, 0.75) for c in cells[slip_at + 1:]], lag_ratio=0.02), run_time=0.9)
        self.until("keeps climbing")
        self.play(ShowCreation(curve), run_time=1.4)
        self.until("Add it up")
        self.add(count)
        self.play(FadeIn(under), FadeIn(counter[0]), FadeIn(count_label), ChangeDecimalToValue(count, total), run_time=1.5)
        self.playw(FlashAround(counter, color=COPY), wait=0.3)

        ## In general, over T steps, a copy that is wrong a fraction epsilon of the time on
        ## the expert's own drives can make as many as T squared times epsilon mistakes, not
        ## T times epsilon.
        ## And that bound is tight: some tasks really are that bad.
        fresh = VGroup(Tex(r"T\,\epsilon", font_size=72).set_color(GREY_A), Text("a fresh chance each step", font_size=22).set_color(GREY_A))
        stuck = VGroup(Tex(r"T^2\,\epsilon", font_size=72).set_color(COPY), Text("a slip sticks", font_size=22).set_color(COPY))
        for f in (fresh, stuck):
            f.arrange(DOWN, buff=0.3)
        pair = VGroup(stuck, fresh).arrange(RIGHT, buff=2.6).move_to(DOWN * 0.6)
        versus = Text("not", font_size=30).set_color(GREY_B).move_to(VGroup(stuck[0], fresh[0]))
        legend = VGroup(
            Text("T: the number of steps", font_size=22),
            Text("ε: how often the copy is wrong on the expert's own drives", font_size=22),
        ).set_color(GREY_B).arrange(DOWN, buff=0.12).to_edge(UP, buff=0.6)
        tight = Text("tight: some tasks really are this bad", font_size=26).set_color(GREY_A).next_to(pair, DOWN, buff=0.8)
        self.play(FadeOut(VGroup(source, cells, row_label, axes, x_label, y_label, numbers, strip, strip_label, curve, under, counter)), run_time=0.6)
        self.play(FadeIn(legend, lag_ratio=0.2), run_time=0.8)
        self.until("as many as")
        self.play(FadeIn(stuck, shift=UP * 0.2))
        self.until("not T times")
        self.play(FadeIn(versus), FadeIn(fresh, shift=UP * 0.2))
        self.until("bound is tight")
        self.playw(FadeIn(tight, shift=UP * 0.2), wait=0.6)


class laps(Narrated, InteractiveScene, Scene2D):
    def construct(self):
        ## More demonstrations don't fix it. In the 2011 paper, a program learned to steer
        ## in a racing game, Super Tux Kart, by copying a human player, from a tiny
        ## twenty-five by nineteen pixel version of the screen.
        circuit = track_loop(LEFT * 3.3 + DOWN * 0.3)
        tarmac = race_track(circuit)
        game = Text("Super Tux Kart", font_size=36).to_corner(UL, buff=0.6)
        kart = place_on(car(EXPERT, 0.4), circuit, 0.0)
        player = VGroup(person(0.7, EXPERT), Text("a human player", font_size=22).set_color(EXPERT))
        player.arrange(DOWN, buff=0.15).move_to(RIGHT * 2.0 + UP * 1.4)
        pixels = road_pixels(-0.15, 25, 19, 2.6).move_to(RIGHT * 4.3 + UP * 1.2)
        size = Text("25 × 19 pixels", font_size=22).set_color(GREY_A).next_to(pixels, DOWN, buff=0.2)
        self.play(FadeIn(tarmac), FadeIn(kart), run_time=1.0)
        self.until("racing game")
        self.play(FadeIn(game, shift=DOWN * 0.2), drive(kart, circuit, run_time=3.0, rate_func=linear))
        self.until("a human player")
        self.play(FadeIn(player, shift=DOWN * 0.2), drive(kart, circuit, run_time=2.0))
        self.until("twenty-five")
        self.playw(FadeIn(pixels, lag_ratio=0.002), FadeIn(size), drive(kart, circuit), run_time=2.0, wait=0.2)

        ## The copy kept falling off the track, and more laps of training didn't help. As
        ## the paper puts it, most of the training laps are all very similar, and do not
        ## help the learner to learn how to recover from mistakes it makes.
        copy = place_on(car(COPY, 0.4), circuit, 0.0)
        # Off the outside of the first bend: the racing line, pushed out further and further
        middle = LEFT * 3.3 + DOWN * 0.3
        off_path = VMobject().set_points_smoothly(
            [middle + (circuit.point_from_proportion(a) - middle) * (1 + 2.6 * max(a - 0.05, 0) ** 1.2) for a in np.linspace(0, 0.2, 30)]
        )
        chart = falls_chart(4.6, 2.6).move_to(RIGHT * 3.6 + DOWN * 0.1)
        axes = chart.axes
        copy_pts = [(1, 3.0), (5, 3.25), (10, 2.95), (15, 3.2), (20, 3.05)]
        flat = VGroup(
            VMobject().set_points_as_corners([axes.c2p(x, y) for x, y in copy_pts]).set_stroke(GREY_A, 3),
            *[Dot(axes.c2p(x, y), radius=0.06).set_color(GREY_A) for x, y in copy_pts],
        )
        flat_label = Text("plain copying", font_size=20).set_color(GREY_A).next_to(axes.c2p(20, 3.25), UP, buff=0.15)
        flat_label.align_to(axes.c2p(20, 0), RIGHT)
        quote = quote_block(
            ["“most of the training laps are all very similar", "and do not help the learner to learn", "how to recover from mistakes it makes”"],
            font_size=26, t2c={"how to recover": COPY},
        ).to_edge(DOWN, buff=0.35)
        self.play(FadeOut(VGroup(player, pixels, size, kart)), FadeIn(copy), run_time=0.5)
        self.play(drive(copy, off_path), run_time=1.2)
        self.play(Flash(copy.get_center(), color=COPY, flash_radius=0.4, line_length=0.25), run_time=0.6)
        self.until("more laps")
        self.play(FadeIn(chart), run_time=0.6)
        self.play(ShowCreation(flat), FadeIn(flat_label), run_time=1.2)
        self.until("most of the training")
        self.play(VGroup(tarmac, copy).animate.shift(UP * 0.5), chart.animate.shift(UP * 0.5), flat.animate.shift(UP * 0.5), flat_label.animate.shift(UP * 0.5), run_time=0.5)
        for line, cue in zip(quote, ["most of the training", "and do not help", "how to recover"]):
            self.until(cue)
            self.play(FadeIn(line, shift=UP * 0.2), run_time=0.6)
        self.wait(0.4)

        ## Super Mario Bros showed the same thing. The copy often got stuck against an
        ## obstacle, because the expert always jumped well before reaching one. Right next
        ## to an obstacle, it had nothing to copy.
        ground_y = -1.6
        ground = Line(LEFT * 7.2, RIGHT * 7.2).set_stroke(GREY_B, 3).move_to(UP * ground_y)
        dirt = Rectangle(width=FRAME_WIDTH, height=2.0).set_stroke(width=0).set_fill("#141414", 1)
        dirt.next_to(ground, DOWN, buff=0)
        wall = brick_wall(4).next_to(ground.get_center() + RIGHT * 1.0, UP, buff=0)
        planner = Text("expert: a planner that sees the game's whole internal state", font_size=20).set_color(EXPERT)
        planner.to_edge(UP, buff=1.3)
        mario = Text("Super Mario Bros.", font_size=36).to_corner(UL, buff=0.6)
        take_off = wall.get_left()[0] - 2.4
        jump = ArcBetweenPoints(
            np.array([take_off, ground_y + 0.21, 0]), np.array([wall.get_right()[0] + 1.6, ground_y + 0.21, 0]), angle=-PI * 0.55
        )
        jump_line = DashedVMobject(jump.copy(), num_dashes=30).set_stroke(EXPERT, 2)
        jump_note = Text("the expert jumps from here", font_size=20).set_color(EXPERT)
        jump_note.next_to([take_off, ground_y, 0], DOWN, buff=0.35)
        hero = block_hero(COPY).next_to(wall, LEFT, buff=0.02)
        hero.shift(UP * (ground_y - hero.get_bottom()[1]))
        stuck = Text("the copy, stuck", font_size=22).set_color(COPY).next_to(hero, DOWN, buff=0.45)
        self.play(FadeOut(VGroup(tarmac, copy, chart, flat, flat_label, quote, game)), run_time=0.6)
        self.play(FadeIn(mario, shift=DOWN * 0.2), FadeIn(dirt), ShowCreation(ground), FadeIn(wall, lag_ratio=0.2), FadeIn(planner), run_time=0.9)
        self.until("got stuck")
        self.play(FadeIn(hero, shift=RIGHT * 0.5))
        for push in (LEFT, RIGHT, LEFT, RIGHT):
            self.play(hero.animate.shift(push * 0.06), run_time=0.12)
        self.play(FadeIn(stuck))
        self.until("the expert always")
        ghost = block_hero(EXPERT).move_to(jump.get_start())
        self.play(FadeIn(ghost), ShowCreation(jump_line), FadeIn(jump_note), MoveAlongPath(ghost, jump), run_time=1.4)
        self.play(FadeOut(ghost), run_time=0.3)
        nothing = Text("no examples from here", font_size=22).set_color(GREY_A)
        nothing.next_to(wall, UP, buff=0.3).shift(LEFT * 1.2)
        self.until("Right next")
        self.playw(FadeIn(nothing, shift=DOWN * 0.2), Indicate(hero, color=COPY, scale_factor=1.15), wait=0.6)


class rounds(Narrated, InteractiveScene, Scene2D):
    def construct(self):
        y0 = 1.35
        street = road(y=y0)
        chart = across(7.0).move_to(DOWN * 2.85)
        heading = Text("all the data so far, by where it was across the road", font_size=22).set_color(GREY_A)
        heading.move_to(DOWN * 0.75)
        title = Text("DAgger", font_size=40).to_corner(UL, buff=0.35)
        title[0:2].set_color(COPY)
        round_tag = Text("round 1", font_size=28).to_corner(UR, buff=0.4)

        # Each round's data: a lump of positions, added to everything before it
        lumps = [bell(0.07)]

        def total(x):
            return sum(f(x) for f in lumps)

        def pile(height=1.5):
            peak = max(max(total(x) for x in np.linspace(-1, 1, 101)), 1e-6)
            return hill(chart, lambda x: total(x) / peak, height, EXPERT)

        ## Dagger's idea is to let the learner make its own mistakes, and ask the expert
        ## about them.
        idea = VGroup(
            VGroup(car(COPY, 0.6), Text("the learner drives, and makes mistakes", font_size=30).set_color(COPY)).arrange(RIGHT, buff=0.4),
            VGroup(person(0.6, EXPERT), Text("the expert says what to do there", font_size=30).set_color(EXPERT)).arrange(RIGHT, buff=0.4),
        ).arrange(DOWN, buff=0.6, aligned_edge=LEFT)
        idea.move_to(ORIGIN)
        self.play(FadeIn(title))
        self.until("let the learner")
        self.play(FadeIn(idea[0], shift=UP * 0.2))
        self.until("ask the expert")
        self.playw(FadeIn(idea[1], shift=UP * 0.2), wait=0.4)

        ## Round one is plain copying. The expert drives, and a first policy is trained on
        ## those drives.
        path = lane(lambda x: 0.03 * np.sin(2.3 * x + 1), y=y0)
        driver = place_on(car(EXPERT), path, 0.0)
        dots = trail(driver, records(path, 40))
        data = pile()
        self.play(FadeOut(idea), run_time=0.4)
        self.play(
            FadeIn(street[0]), ShowCreation(street[1]), ShowCreation(street[2]),
            FadeIn(round_tag), FadeIn(chart), FadeIn(heading), FadeIn(driver), run_time=0.8,
        )
        self.add(dots)
        self.until("The expert drives")
        self.play(drive(driver, path), FadeIn(data, time_span=(1.0, 2.5)), run_time=max(self.time_to("a first policy"), 2.5))
        dots.clear_updaters()
        policy = card("policy 1", COPY, font_size=22).next_to(round_tag, DOWN, buff=0.25).align_to(round_tag, RIGHT)
        self.playw(FadeOut(driver), FadeIn(policy, shift=DOWN * 0.2), wait=0.3)

        ## Round two: the policy drives. It wobbles and drifts, the way copies do, and every
        ## place it goes is recorded.
        def wobble(size, phase):
            return lambda x: size * np.sin(0.75 * (x + 7.8) + phase) * min((x + 7.8) / 3.0, 1)

        def run(size, phase, n=26):
            """One round: where the policy drives, and the expert's answer at each place it went."""
            drift = wobble(size, phase)
            route = lane(drift, y=y0)
            places = records(route, n, COPY, radius=0.06, hollow=True)
            answers = VGroup()
            for d in places:
                x = d.get_x()
                off = drift(x)
                # Back toward the middle of the road, harder the further out it is
                direction = np.array([1.0, -2.2 * off + 0.5 * np.cos(0.5 * x + 0.3) * 0.45, 0])
                direction /= np.linalg.norm(direction)
                answers.add(Arrow(d.get_center(), d.get_center() + 0.55 * direction, buff=0, stroke_width=3,
                                  max_tip_length_to_length_ratio=0.35).set_color(EXPERT))
            return drift, route, places, answers

        drift, route, places, answers = run(0.62, 0.0)
        learner = place_on(car(COPY), route, 0.0)
        line = route.copy().set_stroke(COPY, 2, opacity=0.7)
        trail(learner, places)
        self.play(FadeOut(dots), Transform(round_tag, Text("round 2", font_size=28).move_to(round_tag)), FadeIn(learner), run_time=0.5)
        self.add(places)
        self.until("the policy drives")
        self.play(drive(learner, route), ShowCreation(line, rate_func=linear), run_time=max(self.left() - 0.2, 3.0))
        places.clear_updaters()
        self.play(FadeOut(learner), run_time=0.3)

        ## Then the expert labels those places, one by one: from here, this is how I would
        ## steer. The expert doesn't take the wheel. They only say what they would have
        ## done.
        expert = VGroup(person(0.55, EXPERT), Text("the expert", font_size=22).set_color(EXPERT)).arrange(RIGHT, buff=0.15)
        expert.next_to(heading, UP, buff=0.35).to_edge(LEFT, buff=0.5)
        self.play(FadeIn(expert, shift=RIGHT * 0.2))
        self.until("one by one")
        self.play(LaggedStart(*[GrowArrow(a) for a in answers], lag_ratio=0.15), run_time=max(self.time_to("The expert doesn't") - 0.2, 2.0))
        no_wheel = VGroup(wheel(0, 0.25, GREY_B), Line(LEFT * 0.35 + DOWN * 0.35, RIGHT * 0.35 + UP * 0.35).set_stroke(GREY_A, 3))
        no_wheel.next_to(expert, RIGHT, buff=0.4)
        self.until("doesn't take")
        self.playw(FadeIn(no_wheel, scale=0.8), wait=0.4)

        ## The new examples join everything collected so far, and the policy is trained
        ## again on all of it. That's the aggregation in Dataset Aggregation.
        lumps.append(lambda x: 0.75 * bell(0.32)(x))
        bigger = pile()
        aggregation = Text("Dataset Aggregation", font_size=34)
        aggregation[7:].set_color(EXPERT)
        aggregation.next_to(heading, UP, buff=0.4)
        self.play(FadeOut(VGroup(no_wheel)), run_time=0.3)
        self.play(
            LaggedStart(*[a.animate.scale(0.4).move_to(chart.axis.point_from_proportion(0.5 + 0.5 * np.clip(drift(a.get_x()) / HALF, -1, 1)) + UP * 0.2).set_opacity(0) for a in answers], lag_ratio=0.02),
            Transform(data, bigger),
            run_time=1.6,
        )
        self.play(Transform(policy, card("policy 2", COPY, font_size=22).move_to(policy)))
        self.until("That's the aggregation")
        self.playw(FadeOut(expert), FadeIn(aggregation, shift=UP * 0.2), wait=0.4)

        ## Then it repeats. Each round, the data spreads to the places the learner actually
        ## goes, including the places it ends up after a mistake.
        old = VGroup(line, places)
        self.play(FadeOut(aggregation), Transform(old, dim(old, 0.15)), run_time=0.4)
        rounds = [(3, 0.42, 1.3), (4, 0.3, 2.4), (5, 0.18, 0.7)]
        each = max((self.left() - 0.6) / len(rounds), 1.6)
        for k, size, phase in rounds:
            drift, route, places, answers = run(size, phase, n=20)
            learner = place_on(car(COPY), route, 0.0)
            line = route.copy().set_stroke(COPY, 2, opacity=0.7)
            lumps.append(lambda x, s=size: 0.6 * bell(0.45 * s / 0.62 + 0.05)(x))
            self.add(learner)
            self.play(
                Transform(round_tag, Text(f"round {k}", font_size=28).move_to(round_tag)),
                Transform(policy, card(f"policy {k}", COPY, font_size=22).move_to(policy)),
                drive(learner, route), ShowCreation(line, rate_func=linear),
                FadeIn(places, lag_ratio=0.5), run_time=each * 0.6,
            )
            self.play(
                FadeOut(learner),
                LaggedStart(*[GrowArrow(a) for a in answers], lag_ratio=0.05),
                Transform(data, pile()),
                run_time=each * 0.4,
            )
            done = VGroup(line, places, answers)
            self.play(Transform(done, dim(done, 0.15)), run_time=0.2)
        self.wait(0.2)

        ## The whole algorithm fits in a few lines.
        box = algorithm_box(28).move_to(DOWN * 0.1)
        self.play(FadeOut(Group(*[m for m in self.mobjects if m not in (title,)])), run_time=0.5)
        self.playw(FadeIn(box[0]), LaggedStart(*[FadeIn(line, shift=RIGHT * 0.2) for line in box[1]], lag_ratio=0.15), run_time=1.6, wait=1.0)


class why(Narrated, InteractiveScene, Scene2D):
    def construct(self):
        ## Now the training data comes from where the copy actually drives, so the
        ## ninety-nine percent is measured where it counts.
        chart = across(7.0).move_to(DOWN * 1.4)
        train = hill(chart, lambda x: 0.5 * bell(0.07)(x) + 0.5 * bell(0.32)(x) + 0.12 * bell(0.5)(x), 2.6, EXPERT)
        test = hill(chart, bell(0.2), 1.8, COPY, opacity=0.25)
        # Beside the chart, clear of both curves
        train_label = VGroup(Text("training:", font_size=22), Text("everything DAgger collected", font_size=22))
        train_label.set_color(EXPERT).arrange(DOWN, buff=0.1, aligned_edge=LEFT)
        train_label.next_to(chart.axis.get_end() + UP * 0.9, RIGHT, buff=0.25)
        test_label = VGroup(Text("test:", font_size=22), Text("where the copy drives", font_size=22))
        test_label.set_color(COPY).arrange(DOWN, buff=0.1, aligned_edge=RIGHT)
        test_label.next_to(chart.axis.get_start() + UP * 0.9, LEFT, buff=0.25)
        measured = card("99% right here, where it counts", COPY, font_size=24).to_edge(UP, buff=0.8)
        self.play(FadeIn(chart), run_time=0.6)
        self.play(FadeIn(train, shift=UP * 0.2), FadeIn(train_label))
        self.until("where the copy")
        self.play(FadeIn(test, shift=UP * 0.2), FadeIn(test_label))
        self.until("ninety-nine")
        self.playw(FadeIn(measured, shift=DOWN * 0.2), wait=0.4)

        ## The paper proves that with Dagger, mistakes grow in proportion to the length of
        ## the task, the way they would for ordinary supervised learning, not with its
        ## square.
        before = Tex(r"T^2\,\epsilon", font_size=80).set_color(GREY_B)
        after = Tex(r"T\,\epsilon", font_size=80).set_color(COPY)
        arrow = Arrow(LEFT * 0.8, RIGHT * 0.8).set_color(GREY_B)
        swap = VGroup(before, arrow, after).arrange(RIGHT, buff=0.6).move_to(UP * 0.7)
        names = VGroup(
            Text("copying", font_size=22).set_color(GREY_B).next_to(before, DOWN, buff=0.3),
            Text("DAgger", font_size=22).set_color(COPY).next_to(after, DOWN, buff=0.3),
        )
        small = Text("in proportion to the length of the task, like ordinary supervised learning", font_size=22).set_color(GREY_A)
        small.next_to(swap, DOWN, buff=1.0)
        footnote = Text("(times a constant that depends on how easily the task recovers from a mistake)", font_size=16).set_color(GREY_C)
        footnote.next_to(small, DOWN, buff=0.2)
        self.play(FadeOut(VGroup(chart, train, test, train_label, test_label, measured)), run_time=0.5)
        self.play(FadeIn(before), FadeIn(names[0]))
        self.until("mistakes grow")
        self.play(GrowArrow(arrow), FadeIn(after, shift=LEFT * 0.2), FadeIn(names[1]))
        self.until("the way they would")
        self.play(FadeIn(small, shift=UP * 0.2), FadeIn(footnote))
        self.until("not with its square")
        strike = Line(before.get_corner(DL), before.get_corner(UR)).set_stroke(GREY_A, 3)
        self.playw(ShowCreation(strike), wait=0.4)

        ## That's where the paper's long title comes from. It turns imitation into no-regret
        ## online learning: a learner facing new data every round, data its own earlier
        ## choices created, still ends up nearly as good as the best single policy in
        ## hindsight.
        title = quote_block(
            ["A Reduction of Imitation Learning and Structured Prediction", "to No-Regret Online Learning"],
            font_size=30, buff=0.14,
        ).to_edge(UP, buff=0.6)
        title[1].set_color_by_text("No-Regret Online Learning", COPY)
        steps = VGroup()
        for k in range(1, 5):
            steps.add(card(f"policy {k}", COPY, font_size=20, width=1.25, height=0.5))
            steps.add(card(f"data {k + 1}", EXPERT, font_size=20, width=1.25, height=0.5))
        steps.arrange(RIGHT, buff=0.3).move_to(DOWN * 0.3)
        links = VGroup(*[Arrow(a.get_right(), b.get_left(), buff=0.05, stroke_width=3) for a, b in zip(steps, steps[1:])]).set_color(GREY_B)
        made = Text("each round's data is made by the last policy", font_size=22).set_color(GREY_A).next_to(steps, DOWN, buff=0.45)
        best = Text("still ends up nearly as good as the best single policy in hindsight", font_size=24).set_color(COPY)
        best.next_to(made, DOWN, buff=0.5)
        self.play(FadeOut(VGroup(swap, names, small, footnote, strike)), run_time=0.5)
        self.play(FadeIn(title, shift=DOWN * 0.2))
        self.until("a learner facing")
        self.play(LaggedStart(*[FadeIn(s, shift=RIGHT * 0.2) for s in steps], lag_ratio=0.25), LaggedStart(*[GrowArrow(l) for l in links], lag_ratio=0.25), run_time=max(self.time_to("data its own") - 0.1, 1.8))
        self.until("data its own")
        self.play(FadeIn(made, shift=UP * 0.2))
        self.until("still ends up")
        self.playw(FadeIn(best, shift=UP * 0.2), wait=0.5)


class results(Narrated, InteractiveScene, Scene2D):
    def construct(self):
        ## Back in Super Tux Kart, each round of Dagger was one lap of driving, about a
        ## thousand examples.
        middle = LEFT * 3.4 + DOWN * 0.2
        circuit = track_loop(middle, rx=2.4, ry=1.45)
        tarmac = race_track(circuit)
        game = Text("Super Tux Kart", font_size=36).to_corner(UL, buff=0.6)
        kart = place_on(car(COPY, 0.4), circuit, 0.0)
        lap = VGroup(Text("1 round = 1 lap", font_size=26), Text("≈ 1,000 examples", font_size=26).set_color(EXPERT))
        lap.arrange(DOWN, buff=0.15).move_to(middle)
        self.play(FadeIn(game, shift=DOWN * 0.2), FadeIn(tarmac), FadeIn(kart), run_time=0.8)
        self.until("one lap")
        self.play(drive(kart, circuit), FadeIn(lap[0]), run_time=max(self.left() - 0.2, 2.5))
        self.play(FadeIn(lap[1]), run_time=0.4)

        ## After five rounds, its policy almost never fell off the track. After fifteen, it
        ## never did. Plain copying, given just as much data, kept falling off.
        chart = falls_chart(5.4, 3.0).move_to(RIGHT * 3.3 + DOWN * 0.1)
        axes = chart.axes
        shape_note = Text("shape after Figure 2 of the paper, not to scale", font_size=16).set_color(GREY_C)
        shape_note.next_to(chart, DOWN, buff=0.25)
        # DAgger's falls: like copying after one lap, nearly none by five, none from fifteen
        dagger_pts = [(1, 3.0), (5, 0.25), (10, 0.12), (15, 0.0), (20, 0.0)]
        dagger_dots = VGroup(*[Dot(axes.c2p(x, y), radius=0.06).set_color(COPY) for x, y in dagger_pts])
        copy_pts = [(1, 3.0), (5, 3.25), (10, 2.95), (15, 3.2), (20, 3.05)]
        copy_line = VMobject().set_points_as_corners([axes.c2p(x, y) for x, y in copy_pts]).set_stroke(GREY_A, 3)
        copy_dots = VGroup(*[Dot(axes.c2p(x, y), radius=0.06).set_color(GREY_A) for x, y in copy_pts])
        dagger_label = Text("DAgger", font_size=22).set_color(COPY).next_to(axes.c2p(20, 0), RIGHT, buff=0.15)
        copy_label = Text("plain copying", font_size=22).set_color(GREY_A).next_to(axes.c2p(20, 3.05), UP, buff=0.2).shift(LEFT * 0.6)
        five = Text("almost never", font_size=20).set_color(COPY).next_to(axes.c2p(5, 0.25), UR, buff=0.12)
        fifteen = Text("never", font_size=20).set_color(COPY).next_to(axes.c2p(15, 0.0), UP, buff=0.2)
        self.play(FadeOut(lap), Transform(faded := VGroup(tarmac, kart), dim(faded, 0.4)), FadeIn(chart), FadeIn(shape_note), run_time=0.7)
        self.play(FadeIn(dagger_dots[0]), FadeIn(copy_dots[0]), run_time=0.3)
        self.until("After five")
        part = VMobject().set_points_as_corners([axes.c2p(x, y) for x, y in dagger_pts[:2]]).set_stroke(COPY, 3)
        self.play(ShowCreation(part), FadeIn(dagger_dots[1]), run_time=0.8)
        self.play(FadeIn(five, shift=UP * 0.1), run_time=0.4)
        self.until("After fifteen")
        rest = VMobject().set_points_as_corners([axes.c2p(x, y) for x, y in dagger_pts[1:]]).set_stroke(COPY, 3)
        self.play(ShowCreation(rest), FadeIn(dagger_dots[2:]), run_time=1.0)
        self.play(FadeIn(fifteen, shift=UP * 0.1), FadeIn(dagger_label), run_time=0.4)
        self.until("Plain copying")
        self.playw(ShowCreation(copy_line), FadeIn(copy_dots[1:]), FadeIn(copy_label), run_time=1.2, wait=0.4)

        ## In Mario, later rounds put the learner right next to obstacles, so it learned to
        ## get unstuck. Dagger beat every other method the paper tried.
        ground_y = -1.4
        ground = Line(LEFT * 7.2, RIGHT * 7.2).set_stroke(GREY_B, 3).move_to(UP * ground_y)
        dirt = Rectangle(width=FRAME_WIDTH, height=2.2).set_stroke(width=0).set_fill("#141414", 1)
        dirt.next_to(ground, DOWN, buff=0)
        wall = brick_wall(4).next_to(ground.get_center() + RIGHT * 0.2, UP, buff=0)
        hero = block_hero(COPY)
        hero.next_to(wall, LEFT, buff=0.02).shift(UP * (ground_y - hero.get_bottom()[1]))
        answer = Arrow(hero.get_top(), hero.get_top() + UP * 1.0 + RIGHT * 0.3, buff=0.05).set_color(EXPERT)
        answer_label = Text("expert: jump", font_size=22).set_color(EXPERT).next_to(answer.get_end(), LEFT, buff=0.15)
        over = ArcBetweenPoints(hero.get_center(), np.array([wall.get_right()[0] + 1.6, hero.get_y(), 0]), angle=-PI * 0.7)
        mario = Text("Super Mario Bros.", font_size=36).to_corner(UL, buff=0.6)
        ranking = VGroup(
            Text("DAgger", font_size=26).set_color(COPY),
            Text("beat", font_size=26).set_color(GREY_A),
            Text("SEARN · SMILe · plain copying", font_size=26).set_color(GREY_A),
        ).arrange(RIGHT, buff=0.25).to_edge(UP, buff=1.4)
        self.play(FadeOut(VGroup(game, tarmac, kart, chart, shape_note, part, rest, dagger_dots, copy_line, copy_dots, dagger_label, copy_label, five, fifteen)), run_time=0.6)
        self.play(FadeIn(mario, shift=DOWN * 0.2), FadeIn(dirt), ShowCreation(ground), FadeIn(wall, lag_ratio=0.2), FadeIn(hero), run_time=0.8)
        self.until("right next to")
        self.play(GrowArrow(answer), FadeIn(answer_label))
        self.until("get unstuck")
        self.play(MoveAlongPath(hero, over), FadeOut(VGroup(answer, answer_label)), run_time=1.0)
        self.until("Dagger beat")
        self.playw(FadeIn(ranking, shift=DOWN * 0.2), wait=0.6)


class outro(Narrated, InteractiveScene, Scene2D):
    def construct(self):
        ## There is a catch. The expert has to stay on call, round after round, labelling
        ## situations they would never have got into themselves.
        expert = VGroup(person(1.0, EXPERT), Text("the expert", font_size=24).set_color(EXPERT)).arrange(DOWN, buff=0.2)
        expert.move_to(LEFT * 4.8 + DOWN * 0.2)
        rng = np.random.default_rng(3)
        pile = VGroup(
            *[camera_view(float(rng.uniform(-0.9, 0.9)), w=1.1, h=0.68) for _ in range(24)]
        ).arrange_in_grid(4, 6, buff=0.12).move_to(RIGHT * 1.3 + DOWN * 0.2)
        rounds = Text("round 2, round 3, round 4, ...", font_size=24).set_color(GREY_A).next_to(pile, UP, buff=0.4)
        catch = Text("the catch", font_size=40).to_edge(UP, buff=0.5)
        self.play(FadeIn(catch, shift=DOWN * 0.2))
        self.until("The expert")
        self.play(FadeIn(expert, shift=RIGHT * 0.2))
        self.until("round after round")
        self.play(FadeIn(rounds), LaggedStart(*[FadeIn(p, shift=LEFT * 0.2) for p in pile], lag_ratio=0.08), run_time=max(self.time_to("situations") , 1.5))
        self.until("never have got")
        odd = VGroup(*[SurroundingRectangle(pile[k], buff=0.04).set_stroke(COPY, 2) for k in (2, 9, 15, 22)])
        self.playw(ShowCreation(odd, lag_ratio=0.3), run_time=0.8, wait=0.4)

        ## And it's hard for a person to give good steering labels without their hands on
        ## the wheel, feeling the car respond.
        frozen = camera_view(0.5, w=3.0, h=1.85).move_to(RIGHT * 1.6 + UP * 0.5)
        frozen_label = Text("a still picture: how would you steer?", font_size=24).set_color(GREY_A).next_to(frozen, UP, buff=0.25)
        empty = wheel(0, 0.5, GREY_C).set_stroke(opacity=0.5).next_to(frozen, DOWN, buff=0.6)
        hands = Text("hands off the wheel", font_size=22).set_color(GREY_B).next_to(empty, DOWN, buff=0.2)
        self.play(FadeOut(VGroup(pile, rounds, odd)), run_time=0.5)
        self.play(FadeIn(frozen, scale=0.95), FadeIn(frozen_label))
        self.until("without their hands")
        self.playw(FadeIn(empty), FadeIn(hands), wait=0.4)

        ## So later versions let the person take over only when the robot gets into
        ## trouble, and learn from those corrections. Corrections like these are still part
        ## of how robots are trained today.
        y0 = 0.3
        street = road(y=y0)
        at = -4.2
        # The learner drifts out; the person takes the wheel and brings it back; then it drives on
        out = lane(slip(at, side=1, rate=1.1), y=y0, x0=-7.8, x1=at + 2.6, samples=120)
        turn_point = out.get_end()
        back_to = np.array([at + 5.2, y0 + bend(at + 5.2), 0])
        save = VMobject().set_points_smoothly(
            [turn_point + (back_to - turn_point) * s + UP * 0.25 * np.sin(PI * s) for s in np.linspace(0, 1, 12)]
        )
        on = lane(y=y0, x0=at + 5.2, x1=7.8, samples=40)
        robot = place_on(car(COPY), out, 0.0)
        drawn_out = out.copy().set_stroke(COPY, 2, opacity=0.8)
        drawn_save = save.copy().set_stroke(EXPERT, 4)
        taking = Text("the person takes over", font_size=22).set_color(EXPERT).next_to(turn_point, UP, buff=0.35)
        lesson = Text("this correction becomes training data", font_size=22).set_color(EXPERT)
        lesson.move_to(DOWN * 1.9)
        variant = Text("e.g. HG-DAgger, Kelly et al., 2019", font_size=18).set_color(GREY_C).next_to(lesson, DOWN, buff=0.25)
        self.play(FadeOut(VGroup(expert, frozen, frozen_label, empty, hands, catch)), run_time=0.5)
        self.play(FadeIn(street[0]), ShowCreation(street[1]), ShowCreation(street[2]), FadeIn(robot), run_time=0.7)
        self.until("let the person")
        self.play(drive(robot, out), ShowCreation(drawn_out, rate_func=linear), run_time=max(self.time_to("into trouble"), 1.6))
        self.play(robot[0].animate.set_fill(EXPERT), FadeIn(taking, shift=DOWN * 0.1), run_time=0.4)
        self.play(drive(robot, save), ShowCreation(drawn_save, rate_func=linear), run_time=1.2)
        self.until("learn from those")
        self.play(robot[0].animate.set_fill(COPY), FadeIn(lesson, shift=UP * 0.2), FadeIn(variant), run_time=0.5)
        self.playw(drive(robot, on), run_time=max(self.left() - 0.3, 1.5), wait=0.2)

        ## Compounding error is still the central problem of learning by copying. Much of
        ## robot learning since is, one way or another, an answer to it.
        name = Text("compounding error", font_size=60).set_color(COPY).move_to(UP * 0.9)
        sub = Text("the central problem of learning by copying", font_size=28).set_color(GREY_A).next_to(name, DOWN, buff=0.4)
        self.play(FadeOut(VGroup(street, robot, drawn_out, drawn_save, taking, lesson, variant)), run_time=0.5)
        self.play(Write(name), run_time=1.0)
        self.until("the central problem")
        self.play(FadeIn(sub, shift=UP * 0.2))
        answers = Text("much of robot learning since is an answer to it", font_size=26).set_color(GREY_A)
        answers.next_to(sub, DOWN, buff=0.9)
        self.until("Much of")
        self.playw(FadeIn(answers, shift=UP * 0.2), wait=0.5)

        ## Ninety-nine percent right on someone else's road isn't enough. A copy has to learn
        ## from its own mistakes.
        first = Text("99% right on someone else's road isn't enough.", font_size=44)
        second = Text("A copy has to learn from its own mistakes.", font_size=44).set_color(COPY)
        VGroup(first, second).arrange(DOWN, buff=0.5).move_to(UP * 0.4)
        self.play(FadeOut(VGroup(name, sub, answers)), run_time=0.5)
        self.play(FadeIn(first, shift=UP * 0.2))
        self.until("A copy")
        self.play(FadeIn(second, shift=UP * 0.2))
        self.wait(1.0)
        # End card, with no narration over it: where the ideas come from
        sources = VGroup(
            Text("Ross, Gordon & Bagnell, A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning (2011)", font_size=18),
            Text("Ross & Bagnell, Efficient Reductions for Imitation Learning (2010)", font_size=18),
            Text("Pomerleau, Efficient Training of Artificial Neural Networks for Autonomous Navigation (1991)", font_size=18),
        ).set_color(GREY_B).arrange(DOWN, buff=0.14).to_edge(DOWN, buff=0.6)
        self.playw(FadeIn(sources, shift=UP * 0.2), wait=3)
