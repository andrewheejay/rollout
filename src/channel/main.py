"""Channel art for Hidden State: the profile picture and the banner.

A hidden state is what a network holds inside. It is drawn here the way the videos
draw everything else: a block of cells, each lit by how active it is.

Render the stills and cut them to YouTube's sizes, from this folder:

    uv run manimgl main.py -w -s -a --uhd
    uv run python export.py
"""

from manimlib import *
from raenimgl import *

WEIGHT = "SEMIBOLD"  # the videos' font; its bold weight draws a notch in the letter k


def cell(side, opacity=1.0):
    square = RoundedRectangle(width=side, height=side, corner_radius=0.14 * side)
    return square.set_stroke(width=0).set_fill(MINT, opacity=opacity)


def mark(n=3, hot=(1, 1), size=4.7, seed=3):
    """An n by n block of cells, `size` wide, with the one at `hot` fully lit.

    Nine cells is the most that still reads in the 32-pixel circle beside a comment.
    """
    rng = np.random.default_rng(seed)
    side = size / (n + (n - 1) * 0.2)
    pitch = side * 1.2

    def at(row, col):
        return np.array([(col - (n - 1) / 2) * pitch, ((n - 1) / 2 - row) * pitch, 0])

    dim = VGroup(
        *[
            cell(side, opacity=rng.uniform(0.22, 0.52)).move_to(at(row, col))  # still visible at 32 pixels
            for row in range(n)
            for col in range(n)
            if (row, col) != hot
        ]
    )
    # Many faint layers, so the bloom fades smoothly instead of in visible steps
    bloom = VGroup(*[cell(side * spread, opacity=0.035) for spread in np.linspace(2.15, 1.06, 14)]).move_to(at(*hot))
    return VGroup(bloom, dim, cell(side).move_to(at(*hot)))


def field(clear_width, clear_height, seed=7):
    """Cells across the whole frame, fading to black around the middle where the name sits."""
    rng = np.random.default_rng(seed)
    step = 0.2
    cells = VGroup()
    for x in np.arange(-FRAME_WIDTH / 2 + step / 2, FRAME_WIDTH / 2, step):
        for y in np.arange(-FRAME_HEIGHT / 2 + step / 2, FRAME_HEIGHT / 2, step):
            away = min(max((abs(x) - clear_width / 2) / 2.4, (abs(y) - clear_height / 2) / 1.8, 0), 1)
            level = away**1.3 * rng.uniform(0.3, 0.62)
            if rng.random() < 0.03 * away:
                level = 1  # here and there a cell is fully lit
            if level > 0.02:
                square = Square(side_length=step * 0.84).set_stroke(width=0).move_to([x, y, 0])
                cells.add(square.set_fill(MINT, opacity=level))
    return cells


def lockup(tagline):
    """The mark, the name, and a line saying what the channel is."""
    name = Text("Hidden State", font_size=110, weight=WEIGHT)
    line = Text(tagline, font_size=42, weight=WEIGHT).set_color(MINT)
    words = VGroup(name, line).arrange(DOWN, buff=0.26, aligned_edge=LEFT)
    group = VGroup(mark(size=1.3), words).arrange(RIGHT, buff=0.5)
    # YouTube only promises to show the middle 1546 x 423 of a 2560 x 1440 banner:
    # 8.6 x 2.35 in scene units
    if group.get_width() > 7.8:
        group.set_width(7.8)
    return group.move_to(ORIGIN)


class avatar(InteractiveScene, Scene2D):
    """Profile picture. export.py keeps the middle square; YouTube shows it in a circle."""

    def construct(self):
        self.add(mark())
        self.wait(0.1)


class banner(InteractiveScene, Scene2D):
    def construct(self):
        self.add(field(9.0, 2.5), lockup("AI, explained one idea at a time"))
        self.wait(0.1)


class banner_physical(InteractiveScene, Scene2D):
    def construct(self):
        self.add(field(9.0, 2.5), lockup("Physical AI, explained"))
        self.wait(0.1)
