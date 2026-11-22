"""Thumbnails for Diffusion Policy.

thumbnail (chosen 2026-11-22): "Image AI's trick, / now for robots." drawn out as a pair. On
the left, the landscape from the video's intro, still static on its left side and clear on
its right. On the right, the T and the robot's 16-point path, with each point's trail from
where the noise put it to where it lands (the real DDIM sample from the video).

thumbnail_alt: "Noise in. / Robot moves out." over a grey scribble of noise and the glowing
path around the T.

Render the stills:  uv run manimgl thumbnail.py thumbnail thumbnail_alt -w -s --video_dir videos/thumbs
"""

import sys
from pathlib import Path

from manimlib import *
from raenimgl import *

sys.path.insert(0, str(Path(__file__).resolve().parent))  # manimgl does not add this folder itself
from main import BLOCK, COPY, DEMOS, EXPERT, NOISE, T_SHAPE, LIFT, Board, cosine_abar, denoise, picture_rgb, seed_for

# The video's own font, a step heavier so it reads at the size of a search result.
WEIGHT = "SEMIBOLD"
BOARD = Board((4.25, -1.25), 1.35)
FRAMES, _ = denoise(DEMOS, seed_for(DEMOS, -1, start=5))
PATH = [BOARD.p(q) for q in FRAMES[-1]]


def glowing(mob, color, width):
    """A stroke with a soft bloom behind it."""
    halo = [
        mob.copy().set_fill(opacity=0).set_stroke(color, width * spread, opacity=opacity)
        for spread, opacity in [(8, 0.03), (6, 0.04), (4.5, 0.06), (3.2, 0.09), (2.2, 0.13), (1.5, 0.2)]
    ]
    return VGroup(*halo, mob.copy().set_fill(opacity=0).set_stroke(color, width))


def field():
    """Cells over the whole frame, lit near the path."""
    rng = np.random.default_rng(5)
    step = 0.2
    path = np.array(PATH)
    cells = VGroup()
    for x in np.arange(-FRAME_WIDTH / 2 + step / 2, FRAME_WIDTH / 2, step):
        for y in np.arange(-FRAME_HEIGHT / 2 + step / 2, FRAME_HEIGHT / 2, step):
            cell = Square(side_length=step * 0.84).set_stroke(width=0).move_to([x, y, 0])
            reach = np.min(np.linalg.norm(path - np.array([x, y, 0]), axis=1))
            glow = max(1 - reach / 1.6, 0) ** 1.8
            flicker = rng.uniform(-0.05, 0.05)
            cell.set_fill(interpolate_color(GREY_D, COPY, min(glow * 1.2, 1)), 0.1 + 0.5 * glow + flicker)
            cells.add(cell)
    return cells


def noise_scribble():
    """Pure noise in the lower left: grey dots joined in drawing order."""
    rng = np.random.default_rng(9)
    points = [np.array([rng.uniform(-6.6, -0.6), rng.uniform(-3.7, -0.6), 0]) for _ in range(16)]
    line = VMobject().set_points_as_corners(points).set_stroke(NOISE, 3, opacity=0.45)
    dots = VGroup(*[Dot(p, radius=0.1).set_fill(NOISE, 0.85) for p in points])
    return VGroup(line, dots)


def picture():
    block = Polygon(*[BOARD.p(x, y) for x, y in T_SHAPE]).set_fill(BLOCK, 1).set_stroke(GREY_A, 3)
    target = DashedVMobject(Polygon(*[BOARD.p(x, y + LIFT) for x, y in T_SHAPE]), num_dashes=40)
    target.set_stroke(GREY_A, 3)
    route = VMobject().set_points_smoothly(PATH)
    dots = VGroup(*[Dot(p, radius=0.12) for p in PATH])
    # The first few dots are still on their way out of the noise
    for k, dot in enumerate(dots):
        dot.set_fill(interpolate_color(NOISE, COPY, min(k / 5, 1)), 1)
    pusher = Circle(radius=0.17 * BOARD.scale).set_fill(COPY, 1).set_stroke(WHITE, 3).move_to(PATH[0])
    return VGroup(
        field(), noise_scribble(), target, block,
        glowing(route, COPY, 5), glowing(dots, COPY, 3), dots,
        glowing(Circle(radius=0.17 * BOARD.scale).move_to(PATH[0]), COPY, 4), pusher,
    )


def headline(first, second, second_color):
    block = VGroup(
        Text(first, font_size=104, weight=WEIGHT),
        Text(second, font_size=104, weight=WEIGHT).set_color(second_color),
    ).arrange(DOWN, buff=0.14, aligned_edge=LEFT)
    block.to_corner(UL, buff=0.45)
    # A dark rim so the words hold up over the cells
    rim = block.copy().set_fill(opacity=0).set_stroke(BLACK, 14, opacity=0.9)
    return VGroup(rim, block)


class thumbnail_alt(InteractiveScene, Scene2D):
    """The first version: the roadmap's hook as a contrast, what goes in and what comes out."""

    def construct(self):
        self.add(picture(), headline("Noise in.", "Robot moves out.", COPY))
        self.wait(0.1)


# ---------------------------------------------------------------- the pair: image AI, then robots


def image_out_of_noise(cols=26, rows=15, side=0.235, buff=0.03):
    """The video's landscape, still static on the left and clear on the right."""
    target = picture_rgb(cols, rows)
    noise = np.random.default_rng(3).normal(size=target.shape)
    grid = VGroup(*[Square(side_length=side).set_stroke(width=0) for _ in range(rows * cols)])
    grid.arrange_in_grid(rows, cols, buff=buff)
    for k, cell in enumerate(grid):
        r, c = divmod(k, cols)
        s = smooth(np.clip((c - 3) / (cols - 9), 0, 1))
        a = cosine_abar(1 - s)
        x = np.sqrt(a) * (2 * target[r, c] - 1) + np.sqrt(1 - a) * 0.75 * noise[r, c]
        cell.set_fill(rgb_to_hex((np.clip(x, -1, 1) + 1) / 2), 1)
    return grid


def trails():
    """Each of the 16 points, from where the noise put it to where the plan needs it."""
    group = VGroup()
    for i in range(len(PATH)):
        where = [BOARD.p(f[i]) for f in FRAMES]
        curve = VMobject().set_points_smoothly(where)
        curve.set_stroke([NOISE, COPY], 3, opacity=[0.15, 0.8])
        start = Dot(where[0], radius=0.085).set_fill(NOISE, 0.9)
        group.add(curve, start)
    return group


def pair_field(grid):
    """Cells lit near the path, and faintly around the picture."""
    rng = np.random.default_rng(5)
    step = 0.2
    path = np.array(PATH + [BOARD.p(f[i]) for f in FRAMES[::4] for i in range(len(PATH))])
    cells = VGroup()
    for x in np.arange(-FRAME_WIDTH / 2 + step / 2, FRAME_WIDTH / 2, step):
        for y in np.arange(-FRAME_HEIGHT / 2 + step / 2, FRAME_HEIGHT / 2, step):
            cell = Square(side_length=step * 0.84).set_stroke(width=0).move_to([x, y, 0])
            reach = np.min(np.linalg.norm(path - np.array([x, y, 0]), axis=1))
            glow = max(1 - reach / 1.3, 0) ** 1.8
            cell.set_fill(interpolate_color(GREY_D, COPY, min(glow * 1.2, 1)), 0.1 + 0.42 * glow + rng.uniform(-0.05, 0.05))
            cells.add(cell)
    return cells


def pair_picture():
    grid = image_out_of_noise().move_to([-3.45, -1.75, 0])
    frame = SurroundingRectangle(grid, buff=0.08).set_stroke(GREY_B, 2)
    block = Polygon(*[BOARD.p(x, y) for x, y in T_SHAPE]).set_fill(BLOCK, 1).set_stroke(GREY_A, 3)
    target = DashedVMobject(Polygon(*[BOARD.p(x, y + LIFT) for x, y in T_SHAPE]), num_dashes=40)
    target.set_stroke(GREY_A, 3)
    route = VMobject().set_points_smoothly(PATH)
    dots = VGroup(*[Dot(p, radius=0.12).set_fill(COPY, 1) for p in PATH])
    pusher = Circle(radius=0.17 * BOARD.scale).set_fill(COPY, 1).set_stroke(WHITE, 3).move_to(PATH[0])
    return VGroup(
        pair_field(grid), frame, grid, trails(), target, block,
        glowing(route, COPY, 5), glowing(dots, COPY, 3), dots,
        glowing(Circle(radius=0.17 * BOARD.scale).move_to(PATH[0]), COPY, 4), pusher,
    )


class thumbnail(InteractiveScene, Scene2D):
    """The headline drawn out: a picture out of static on the left, a robot's path out of noise on the right."""

    def construct(self):
        self.add(pair_picture(), headline("Image AI's trick,", "now for robots.", COPY))
        self.wait(0.1)
