"""Thumbnail for Moravec's paradox: easy for you, hard for robots.

The iceberg from the video, filling the frame: a small warm tip of reasoning above
the water, and a field of everything we do without noticing below it, too big for
the frame.

Render the still:  uv run manimgl thumbnail.py thumbnail -w -s
"""

import sys
from pathlib import Path

from manimlib import *
from raenimgl import *

sys.path.insert(0, str(Path(__file__).resolve().parent))  # manimgl does not add this folder itself
from main import BODY, THINK, inside

# The video's own font, a step heavier so it reads at the size of a search result.
# (Its bold weight draws a notch in the letter k at this size; semibold does not.)
WEIGHT = "SEMIBOLD"
WATER = -0.35  # the waterline


def glowing(mob, color, width):
    """A stroke with a soft bloom behind it."""
    halo = [
        mob.copy().set_fill(opacity=0).set_stroke(color, width * spread, opacity=opacity)
        for spread, opacity in [(8, 0.03), (6, 0.04), (4.5, 0.06), (3.2, 0.09), (2.2, 0.13), (1.5, 0.2)]
    ]
    return VGroup(*halo, mob.copy().set_fill(opacity=0).set_stroke(color, width))


def picture():
    """Everything but the headline."""
    rng = np.random.default_rng(11)
    # Tip on the right, so the sky on the left holds the headline. The mass below
    # runs off the bottom and both sides of the frame.
    tip_shape = [(3.5, WATER), (3.95, 0.3), (4.35, 1.0), (4.75, 1.75), (5.15, 2.3), (5.5, 1.85),
                 (5.85, 1.1), (6.25, 0.45), (6.75, WATER)]
    # Wider than the tip at once, curving out to the left and running off the right
    deep_shape = [(3.3, WATER + 0.01), (1.5, -0.7), (-0.8, -1.0), (-3.2, -1.45), (-5.0, -2.2),
                  (-5.9, -3.2), (-5.6, -4.6), (7.6, -4.6), (7.6, WATER + 0.01)]
    step = 0.2
    tip, deep = VGroup(), VGroup()
    for x in np.arange(-FRAME_WIDTH / 2 + step / 2, FRAME_WIDTH / 2, step):
        for y in np.arange(-FRAME_HEIGHT / 2 + step / 2, FRAME_HEIGHT / 2, step):
            cell = Square(side_length=step * 0.84).set_stroke(width=0).move_to([x, y, 0])
            flicker = rng.uniform(-0.08, 0.08)
            if y > WATER and inside((x, y), tip_shape):
                tip.add(cell.set_fill(THINK, opacity=0.9 + flicker / 2))
            elif y < WATER and inside((x, y), deep_shape):
                # brightest just under the surface, fading into the deep
                depth = (WATER - y) / (WATER + FRAME_HEIGHT / 2)
                deep.add(cell.set_fill(BODY, opacity=0.62 - 0.38 * depth + flicker))

    water = Rectangle(width=FRAME_WIDTH, height=WATER + FRAME_HEIGHT / 2)
    water.set_stroke(width=0).set_fill("#06222A", opacity=1)
    water.move_to([0, WATER, 0], aligned_edge=UP)
    surface = glowing(Line([-FRAME_WIDTH / 2, WATER, 0], [FRAME_WIDTH / 2, WATER, 0]), "#9FE8DA", 3)

    outline = Polygon(*[np.array([x, y, 0]) for x, y in tip_shape])
    tip_glow = glowing(outline, THINK, 5)

    # What lives below the line, in the video's words
    skills = VGroup()
    for text, (x, y), size in [
        ("seeing", (-3.3, -2.4), 54),
        ("grasping", (0.6, -1.65), 54),
        ("balance", (4.6, -1.55), 48),
        ("walking", (-1.4, -3.3), 44),
        ("reaching", (3.4, -3.25), 44),
    ]:
        label = Text(text, font_size=size, weight=WEIGHT).move_to([x, y, 0])
        back = label.copy().set_fill(BLACK, opacity=0).set_stroke("#03161B", 10, opacity=0.85)
        skills.add(VGroup(back, label))

    chess = Text("chess", font_size=46, weight=WEIGHT).set_color(THINK)
    chess.next_to([5.15, 2.3, 0], UP, buff=0.3)
    return VGroup(water, deep, surface, tip_glow, tip, chess, skills)


class thumbnail(InteractiveScene, Scene2D):
    """The paradox in five words, with the topic word in the headline itself."""

    def construct(self):
        block = VGroup(
            Text("Easy for you.", font_size=124, weight=WEIGHT),
            Text("Hard for robots.", font_size=124, weight=WEIGHT).set_color(BODY),
        ).arrange(DOWN, buff=0.14, aligned_edge=LEFT)
        block.to_corner(UL, buff=0.45)
        self.add(picture(), block)
        self.wait(0.1)
