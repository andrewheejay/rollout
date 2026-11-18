"""Thumbnail for The Bitter Lesson: the mistake AI research keeps repeating.

One rising curve of computation, and four times over the same shape on top of it:
built-in knowledge gets ahead quickly, levels off, and is passed.

Render the still:  uv run manimgl thumbnail.py thumbnail -w -s
"""

import sys
from pathlib import Path

from manimlib import *
from raenimgl import *

sys.path.insert(0, str(Path(__file__).resolve().parent))  # manimgl does not add this folder itself
from main import COMP, KNOW

FIELDS = ["chess", "Go", "speech", "vision"]
BURSTS = [0.5, 0.62, 0.76, 0.92]  # each breakthrough a little bigger than the last
# The video's own font, a step heavier so it reads at the size of a search result.
# (Its bold weight draws a notch in the letter k at this size; semibold does not.)
WEIGHT = "SEMIBOLD"
PASSED = [0, 10.5, 20, 29, 37]  # where each attempt starts, and where computation passes it


def rise(t):
    """Computation: gentler than the curve in the video, so all four steps have room."""
    return 0.9 * (np.exp(t / 17.5) - 1)


def attempt(k, t):
    """Attempt k of building in knowledge: ahead at once, then flat until it is passed."""
    start, end = PASSED[k], PASSED[k + 1]
    pace = (end - start) / 4.5
    low, high = rise(start), rise(end)
    ceiling = low + (high - low) / (1 - np.exp(-(end - start) / pace))
    return low + (ceiling - low) * (1 - np.exp(-(t - start) / pace))


def glowing(curve, color, width):
    """The curve with a soft bloom behind it."""
    halo = [
        curve.copy().set_stroke(color, width * spread, opacity=opacity)
        for spread, opacity in [(8, 0.03), (6, 0.04), (4.5, 0.06), (3.2, 0.09), (2.2, 0.13), (1.5, 0.2)]
    ]
    return VGroup(*halo, curve.copy().set_stroke(color, width))


def burst(point, size):
    """The moment computation breaks through."""
    rays = VGroup(
        *[
            Line(point + 0.42 * size * direction, point + (1.0 if k % 2 else 0.78) * size * direction)
            for k, direction in enumerate(compass_directions(16))
        ]
    ).set_stroke(WHITE, 6 * size + 1)
    return VGroup(
        Dot(point, radius=1.3 * size).set_fill(WHITE, opacity=0.06),
        Dot(point, radius=0.85 * size).set_fill(WHITE, opacity=0.1),
        Dot(point, radius=0.48 * size).set_fill(WHITE, opacity=0.22),
        rays,
        Dot(point, radius=0.24 * size).set_fill(WHITE, opacity=1),
    )


def picture():
    """Everything but the headline."""
    # The chart fills the whole frame: 40 years across, performance 0 to 10 up
    axes = Axes(x_range=(0, 40, 10), y_range=(0, 10, 2), width=FRAME_WIDTH, height=FRAME_HEIGHT)
    rng = np.random.default_rng(7)

    # Fields of cells, like the grid in the video: computation below the rising curve,
    # and each attempt's short-lived lead above it
    step = 0.2
    cells = VGroup()
    for x in np.arange(-FRAME_WIDTH / 2 + step / 2, FRAME_WIDTH / 2, step):
        for y in np.arange(-FRAME_HEIGHT / 2 + step / 2, FRAME_HEIGHT / 2, step):
            t = (x + FRAME_WIDTH / 2) / FRAME_WIDTH * 40
            v = (y + FRAME_HEIGHT / 2) / FRAME_HEIGHT * 10
            cell = Square(side_length=step * 0.84).set_stroke(width=0).move_to([x, y, 0])
            flicker = rng.uniform(-0.07, 0.07)
            k = int(np.searchsorted(PASSED, t, side="right")) - 1
            if v < rise(t):
                cells.add(cell.set_fill(COMP, opacity=0.36 + 0.57 * (t / 40) ** 1.4 + flicker))  # brighter to the right
            elif k < len(FIELDS) and v < attempt(k, t):
                cells.add(cell.set_fill(KNOW, opacity=0.74 + flicker))

    attempts = VGroup(
        *[
            glowing(
                axes.get_graph(lambda t, k=k: attempt(k, t), x_range=[PASSED[k], PASSED[k + 1]]).set_joint_roundness(1.0),
                KNOW,
                10,
            )
            for k in range(len(FIELDS))
        ]
    )
    computation = glowing(axes.get_graph(rise, x_range=[0, 40]).set_joint_roundness(1.0), COMP, 16)

    bursts = VGroup(
        *[burst(axes.c2p(t, rise(t)), size) for t, size in zip(PASSED[1:], BURSTS)]
    )

    # Each attempt is named on its plateau
    names = VGroup()
    for k, (name, size) in enumerate(zip(FIELDS, BURSTS)):
        label = Text(name, font_size=44, weight=WEIGHT).set_color(KNOW)
        passed = axes.c2p(PASSED[k + 1], rise(PASSED[k + 1]))
        label.move_to(passed + LEFT * (1.05 * size + 0.2) + UP * 0.24, DR)  # ends short of the burst
        names.add(label)

    tag_text = Text("computation", font_size=50, weight=WEIGHT).set_color(COMP)
    tag_back = RoundedRectangle(
        width=tag_text.get_width() + 0.6, height=tag_text.get_height() + 0.5, corner_radius=0.16
    )
    tag_back.set_stroke(COMP, 3).set_fill(BLACK, opacity=0.88)
    tag = VGroup(tag_back, tag_text.move_to(tag_back)).move_to(axes.c2p(31.5, 1.55))  # clear of the duration badge

    return VGroup(cells, attempts, computation, bursts, names, tag)


class thumbnail(InteractiveScene, Scene2D):
    """Headline that plays off the video's title: the mistake AI research keeps repeating."""

    def construct(self):
        headline = VGroup(
            Text("The mistake", font_size=136, weight=WEIGHT),
            Text("AI keeps making", font_size=136, weight=WEIGHT),
        ).arrange(DOWN, buff=0.16, aligned_edge=LEFT)
        # Once for each time it happens in the picture, fading like an echo
        echo = VGroup(
            *[Text("again.", font_size=58, weight=WEIGHT).set_color(KNOW).set_opacity(o) for o in (1, 0.8, 0.6, 0.42)]
        ).arrange(RIGHT, buff=0.3)
        block = VGroup(headline, echo).arrange(DOWN, buff=0.4, aligned_edge=LEFT)
        block.to_corner(UL, buff=0.5)
        self.add(picture(), block)
        self.wait(0.1)
