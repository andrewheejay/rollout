"""Thumbnail for DAgger: 99% accurate, still crashes.

The road from the video, filling the frame and drawn in cells: a warm stripe down the
middle where the expert drove (all the training data there is), and copies that leave
it one after another, drifting further each moment until they are off the road.

Render the stills:  uv run manimgl thumbnail.py thumbnail thumbnail_alt -w -s
"""

import sys
from pathlib import Path

from manimlib import *
from raenimgl import *

sys.path.insert(0, str(Path(__file__).resolve().parent))  # manimgl does not add this folder itself
from main import COPY, EXPERT

# The video's own font, a step heavier so it reads at the size of a search result.
# (Its bold weight draws a notch in the letter k at this size; semibold does not.)
WEIGHT = "SEMIBOLD"
HALF = 1.35  # half the road's width


def middle(x):
    """The road runs from the bottom left to the top right, with a bend."""
    return -2.3 + 0.32 * (x + 7.1) + 0.45 * np.sin(0.55 * x)


def glowing(mob, color, width):
    """A stroke with a soft bloom behind it."""
    halo = [
        mob.copy().set_fill(opacity=0).set_stroke(color, width * spread, opacity=opacity)
        for spread, opacity in [(8, 0.03), (6, 0.04), (4.5, 0.06), (3.2, 0.09), (2.2, 0.13), (1.5, 0.2)]
    ]
    return VGroup(*halo, mob.copy().set_fill(opacity=0).set_stroke(color, width))


def burst(point, color, radius=0.42):
    rays = VGroup(
        *[
            Line(ORIGIN, RIGHT * radius * (1 if k % 2 else 0.6)).rotate(k * TAU / 12, about_point=ORIGIN)
            for k in range(12)
        ]
    ).move_to(point)
    return glowing(rays, color, 3)


def picture():
    """Everything but the headline."""
    rng = np.random.default_rng(7)
    step = 0.2
    cells = VGroup()
    for x in np.arange(-FRAME_WIDTH / 2 + step / 2, FRAME_WIDTH / 2, step):
        for y in np.arange(-FRAME_HEIGHT / 2 + step / 2, FRAME_HEIGHT / 2, step):
            across = abs(y - middle(x))
            cell = Square(side_length=step * 0.84).set_stroke(width=0).move_to([x, y, 0])
            flicker = rng.uniform(-0.08, 0.08)
            if across < 0.26:
                cell.set_fill(EXPERT, 0.88 + flicker / 2)  # where the expert drove
            elif across < HALF:
                cell.set_fill("#5A5A5A", 0.42 + flicker)  # road the expert never used
            else:
                cell.set_fill(GREY_D, 0.12 + flicker / 2)  # off the road
            cells.add(cell)

    edges = VGroup(
        *[
            glowing(
                VMobject().set_points_smoothly(
                    [np.array([x, middle(x) + side * HALF, 0]) for x in np.linspace(-7.6, 7.6, 80)]
                ),
                GREY_A,
                2.5,
            )
            for side in (1, -1)
        ]
    )

    # Copies that leave the stripe and drift away, faster and faster, alternating sides
    trails, wrecks, cars = VGroup(), VGroup(), VGroup()
    # (upward ones only right of the headline, and none running off the frame)
    for start, side, rate in [(-6.8, -1, 1.2), (-3.9, -1, 1.05), (-0.6, 1, 1.15), (0.9, -1, 1.2), (2.9, 1, 1.0), (3.8, -1, 1.6)]:
        xs = np.linspace(start, start + 3.6, 60)
        offsets = [side * 0.05 * (np.exp(rate * (x - start)) - 1) for x in xs]
        # Off the road, or (near the top) before the wreck would leave the frame
        stop = next(
            (k for k, (x, o) in enumerate(zip(xs, offsets)) if abs(o) > HALF + 0.55 or middle(x) + o > 3.35),
            len(xs) - 1,
        )
        points = [np.array([x, middle(x) + o, 0]) for x, o in zip(xs[: stop + 1], offsets[: stop + 1])]
        path = VMobject().set_points_smoothly(points)
        trails.add(glowing(path, COPY, 4))
        end = points[-1]
        wrecks.add(burst(end, COPY))
        body = RoundedRectangle(width=0.5, height=0.28, corner_radius=0.08).set_fill(COPY, 1).set_stroke(BLACK, 1.5)
        body.rotate(angle_of_vector(points[-1] - points[-4])).move_to(end)
        cars.add(body)
    return VGroup(cells, edges, trails, wrecks, cars)


def headline(first, second, second_color):
    block = VGroup(
        Text(first, font_size=124, weight=WEIGHT),
        Text(second, font_size=124, weight=WEIGHT).set_color(second_color),
    ).arrange(DOWN, buff=0.14, aligned_edge=LEFT)
    block.to_corner(UL, buff=0.45)
    # A dark rim so the words hold up over the cells
    rim = block.copy().set_fill(opacity=0).set_stroke(BLACK, 14, opacity=0.9)
    return VGroup(rim, block)


class thumbnail(InteractiveScene, Scene2D):
    """The roadmap's hook, in two lines."""

    def construct(self):
        self.add(picture(), headline("99% accurate.", "Still crashes.", COPY))
        self.wait(0.1)


class thumbnail_alt(InteractiveScene, Scene2D):
    """The same picture, with the topic word in the headline."""

    def construct(self):
        self.add(picture(), headline("Copying", "isn't enough.", COPY))
        self.wait(0.1)
