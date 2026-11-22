"""Thumbnail for RT-2: robot moves, written as words.

A big table from the video fills the lower right, the gripper coming down on the strawberry.
Across the left runs RT-2's real answer from the paper, eight glowing number tokens, and a
glowing line carries them to the gripper. Faint web text fills the corner below, and the
whole frame is a field of cells, lit along the tokens and the line.

Render the stills:  uv run manimgl thumbnail.py thumbnail thumbnail_alt -w -s --video_dir videos/thumbs
"""

import sys
from pathlib import Path

from manimlib import *
from raenimgl import *

sys.path.insert(0, str(Path(__file__).resolve().parent))  # manimgl does not add this folder itself
from main import COPY, DRINK, SNIPPETS, WEB, apple, gripper, rock, strawberry, tabletop, tokens

# The video's own font, a step heavier so it reads at the size of a search result.
WEIGHT = "SEMIBOLD"
TABLE = np.array([3.55, -1.25, 0])
BERRY = TABLE + np.array([-1.1, 0.15, 0])


def glowing(mob, color, width):
    """A stroke with a soft bloom behind it."""
    halo = [
        mob.copy().set_fill(opacity=0).set_stroke(color, width * spread, opacity=opacity)
        for spread, opacity in [(8, 0.03), (6, 0.04), (4.5, 0.06), (3.2, 0.09), (2.2, 0.13), (1.5, 0.2)]
    ]
    return VGroup(*halo, mob.copy().set_fill(opacity=0).set_stroke(color, width))


def words_row():
    row = tokens(DRINK, COPY, 36, buff=0.11, height=0.74)
    for t in row:
        t.box.set_fill(COPY, 0.22).set_stroke(COPY, 3)
    return row.move_to([-3.6, -0.15, 0])


def route(row):
    """The line from the last token down to the gripper."""
    start = row[-1].get_right() + RIGHT * 0.1
    end = BERRY + UP * 2.0  # on the gripper's wrist
    return CubicBezier(start, start + RIGHT * 0.9, end + LEFT * 1.0 + UP * 0.4, end)


def field(lit):
    """Cells over the whole frame, brightest near the points in `lit`."""
    rng = np.random.default_rng(5)
    step = 0.2
    cells = VGroup()
    for x in np.arange(-FRAME_WIDTH / 2 + step / 2, FRAME_WIDTH / 2, step):
        for y in np.arange(-FRAME_HEIGHT / 2 + step / 2, FRAME_HEIGHT / 2, step):
            cell = Square(side_length=step * 0.84).set_stroke(width=0).move_to([x, y, 0])
            reach = np.min(np.linalg.norm(lit - np.array([x, y, 0]), axis=1))
            glow = max(1 - reach / 1.5, 0) ** 1.8
            flicker = rng.uniform(-0.05, 0.05)
            cell.set_fill(interpolate_color(GREY_D, COPY, min(glow * 1.2, 1)), 0.1 + 0.45 * glow + flicker)
            cells.add(cell)
    return cells


def web_text():
    """Faint text from the web, packed into the lower left."""
    rng = np.random.default_rng(11)
    group = VGroup()
    for k, text in enumerate(SNIPPETS):
        row, col = divmod(k, 2)
        t = Text(text, font_size=21).set_color(WEB).set_opacity(rng.uniform(0.25, 0.5))
        t.move_to([-6.85 + 2.95 * col + rng.uniform(0, 0.12), -1.25 - 0.45 * row, 0], aligned_edge=LEFT)
        group.add(t)
    return group


def picture():
    row = words_row()
    line = route(row)
    lit = np.array([*[t.get_center() for t in row], *[line.point_from_proportion(a) for a in np.linspace(0, 1, 12)], BERRY])
    table = tabletop(7.2, 4.6).move_to(TABLE)
    s = strawberry().scale(2.2).move_to(BERRY)
    a = apple().scale(2.0).move_to(TABLE + np.array([0.9, -1.2, 0]))
    r = rock().scale(2.0).move_to(TABLE + np.array([2.2, 0.6, 0]))
    g = gripper(size=1.7)
    g.shift(BERRY + UP * 0.55 - g.pin.get_center())
    ring = Circle(radius=0.95).move_to(BERRY)
    return VGroup(
        field(lit), web_text(), table, a, r, glowing(ring, COPY, 3), s, g,
        glowing(line, COPY, 5), *[glowing(t.box, COPY, 3) for t in row], row,
    )


def headline(first, second, second_color):
    block = VGroup(
        Text(first, font_size=112, weight=WEIGHT),
        Text(second, font_size=112, weight=WEIGHT).set_color(second_color),
    ).arrange(DOWN, buff=0.14, aligned_edge=LEFT)
    block.to_corner(UL, buff=0.45)
    # A dark rim so the words hold up over the cells
    rim = block.copy().set_fill(opacity=0).set_stroke(BLACK, 14, opacity=0.9)
    return VGroup(rim, block)


class thumbnail(InteractiveScene, Scene2D):
    """Chosen 2026-11-22: what the model does, actions as words, with AI in it."""

    def construct(self):
        self.add(picture(), headline("AI writes", "robot moves.", COPY))
        self.wait(0.1)


class thumbnail_alt(InteractiveScene, Scene2D):
    """What RT-2 is, with AI in it: a language model that learned to move."""

    def construct(self):
        self.add(picture(), headline("Language AI", "learns to move.", COPY))
        self.wait(0.1)
