"""The Bitter Lesson (Rich Sutton, 2019), explained.

Each class is one clip. Each `##` line is the narration for the beat below it.
The voice sets the timing: a beat lasts at least as long as its line, and
self.until("words") cues an animation to the moment those words are spoken.

Render order: intro, two_curves, why_not_both, chess, go, perception, pattern,
complexity, outro
"""

from manimlib import *
from raenimgl import *
from narration import Narrated
from random import seed

seed(41)
np.random.seed(41)

# Two colours carry the whole video.
KNOW = "#FF9F5A"  # warm: knowledge that people build in
COMP = MINT  # cool: general methods that run on computation


# ---------------------------------------------------------------- shared pieces


def rule_card(text, color=KNOW, font_size=20):
    """A small card holding one piece of hand-written knowledge."""
    label = Text(text, font=MONO_FONT, font_size=font_size)
    box = RoundedRectangle(
        width=label.get_width() + 0.5, height=0.5, corner_radius=0.08
    )
    box.set_stroke(color, 1.5).set_fill(color, opacity=0.12)
    label.move_to(box)
    return VGroup(box, label)


def knowledge_curve(t):
    """Performance of a system built on expert knowledge: fast start, then a plateau."""
    return 4.2 * (1 - np.exp(-t / 5))


def compute_curve(t):
    """Performance of a general method riding exponentially cheaper computation."""
    return 0.25 * (np.exp(t / 11) - 1)


def crossover_year():
    ts = np.linspace(5, 40, 3501)
    return ts[np.argmax(compute_curve(ts) > knowledge_curve(ts))]


def progress_axes():
    axes = Axes(
        x_range=(0, 40, 10),
        y_range=(0, 10, 2),
        width=9,
        height=4.8,
        axis_config=dict(include_tip=True, stroke_color=GREY_B, tick_size=0.06),
    )
    axes.x_axis.add_numbers([10, 20, 30, 40], font_size=20).set_color(GREY_B)
    x_label = Text("years of research", font_size=26).set_color(GREY_B)
    x_label.next_to(axes.x_axis, DOWN, buff=0.25)
    y_label = Text("performance", font_size=26).set_color(GREY_B).rotate(PI / 2)
    y_label.next_to(axes.y_axis, LEFT, buff=0.3)
    return axes, VGroup(x_label, y_label)


def search_tree(branching, depth, width, level_gap, root_radius=0.07):
    """A game tree. Returns (nodes, edges), each a VGroup with one VGroup per level.

    edges[d][i] joins node i of level d + 1 to its parent, node i // branching of level d.
    """
    xs = [np.linspace(-width / 2, width / 2, branching**depth)]
    for _ in range(depth):
        xs.append(xs[-1].reshape(-1, branching).mean(axis=1))  # parents sit over children
    xs = xs[::-1]
    nodes = VGroup(
        *[
            VGroup(
                *[
                    Dot(RIGHT * x + DOWN * d * level_gap, radius=root_radius * 0.72**d)
                    for x in xs[d]
                ]
            )
            for d in range(depth + 1)
        ]
    )
    edges = VGroup(
        *[
            VGroup(
                *[
                    Line(nodes[d][i // branching].get_center(), child.get_center())
                    for i, child in enumerate(nodes[d + 1])
                ]
            ).set_stroke(GREY_B, width=max(1.5 * 0.75**d, 0.4), opacity=0.7)
            for d in range(depth)
        ]
    )
    return nodes, edges


def chess_board(side=0.34):
    """64 squares, indexed row by row from the top-left."""
    squares = VGroup(
        *[
            Square(side_length=side)
            .set_stroke(width=0)
            .set_fill(GREY_D if (row + col) % 2 else GREY_E, opacity=1)
            for row in range(8)
            for col in range(8)
        ]
    ).arrange_in_grid(8, 8, buff=0)
    border = SurroundingRectangle(squares, buff=0).set_stroke(GREY_B, 1)
    return VGroup(squares, border)


def go_board(size=4.4, n=19):
    """A 19x19 grid of lines plus the nine star points. board.step is the line spacing."""
    step = size / (n - 1)
    half = size / 2
    lines = VGroup()
    for i in range(n):
        offset = -half + i * step
        lines.add(Line(LEFT * half + UP * offset, RIGHT * half + UP * offset))
        lines.add(Line(DOWN * half + RIGHT * offset, UP * half + RIGHT * offset))
    lines.set_stroke(GREY_B, 1)
    stars = VGroup(
        *[
            Dot(RIGHT * (-half + i * step) + UP * (-half + j * step), radius=0.04)
            for i in (3, 9, 15)
            for j in (3, 9, 15)
        ]
    ).set_color(GREY_B)
    board = VGroup(lines, stars)
    board.step = step
    return board


# ------------------------------------------------------------------------ clips


class intro(Narrated, InteractiveScene, Scene2D):
    def construct(self):

        ## Say you want a machine to get good at something. Chess, for instance.
        agent_box = RoundedRectangle(width=2.2, height=1.4, corner_radius=0.2)
        agent_box.set_stroke(WHITE, 2)
        agent = VGroup(agent_box, Text("AI", font_size=44))
        mini_board = chess_board(side=0.13).next_to(agent, DOWN, buff=0.45)
        self.play(FadeIn(agent, scale=0.9))
        self.until("Chess, for instance")
        self.playw(FadeIn(mini_board, shift=UP * 0.2))

        ## One way is to put in what human experts already know.
        know_title = Text("what we know", font_size=30).set_color(KNOW)
        cards = VGroup(
            rule_card("control the centre"),
            rule_card("protect the king"),
            rule_card("a rook is worth five pawns"),
        ).arrange(DOWN, buff=0.2)
        know_side = VGroup(know_title, cards).arrange(DOWN, buff=0.4)
        know_side.next_to(agent, LEFT, buff=1.6)
        know_arrow = Arrow(cards.get_right(), agent.get_left(), buff=0.2)
        know_arrow.set_color(KNOW)

        self.play(FadeIn(know_title, shift=UP * 0.2))
        self.playwl(*[FadeIn(c, shift=RIGHT * 0.3) for c in cards], lag_ratio=0.3, wait=0)
        self.playw(GrowArrow(know_arrow))

        ## The other is to give it a general method and a lot of computation, and let it
        ## work things out.
        comp_title = Text("computation", font_size=30).set_color(COMP)
        cells = VGroup(
            *[
                Square(side_length=0.22).set_stroke(COMP, 1).set_fill(COMP, opacity=0.5)
                for _ in range(64)
            ]
        ).arrange_in_grid(8, 8, buff=0.06)
        comp_side = VGroup(comp_title, cells).arrange(DOWN, buff=0.4)
        comp_side.next_to(agent, RIGHT, buff=1.6)
        comp_arrow = Arrow(cells.get_left(), agent.get_right(), buff=0.2)
        comp_arrow.set_color(COMP)

        # The grid doubles outward from its middle: 2x2, then 4x4, then 8x8
        def ring(index):
            row, col = divmod(index, 8)
            return max(abs(row - 3.5), abs(col - 3.5))

        rings = [
            VGroup(*[c for i, c in enumerate(cells) if lo < ring(i) <= hi])
            for lo, hi in [(0, 0.5), (0.5, 1.5), (1.5, 3.5)]
        ]

        self.play(FadeIn(comp_title, shift=UP * 0.2), FadeIn(rings[0]))
        self.play(FadeIn(rings[1], lag_ratio=0.05), run_time=0.8)
        self.play(FadeIn(rings[2], lag_ratio=0.02), run_time=1.0)
        self.playw(GrowArrow(comp_arrow))

        ## In 2019, Rich Sutton looked back over seventy years of AI research and asked
        ## which one wins.
        timeline = NumberLine(
            (1950, 2020, 10),
            width=9,
            include_numbers=True,
            decimal_number_config=dict(
                num_decimal_places=0, group_with_commas=False, font_size=24
            ),
        ).set_color(GREY_B)
        timeline.shift(DOWN * 1.2)
        versus = Text("or", font_size=30).set_color(GREY_B).shift(UP * 0.6)

        span = Line(timeline.n2p(1950), timeline.n2p(2019)).set_stroke(WHITE, 6)
        span_label = Text("seventy years of AI research", font_size=24)
        span_label.next_to(span, UP, buff=0.25)

        self.play(
            FadeOut(VGroup(agent, mini_board, cards, know_arrow, cells, comp_arrow)),
            know_title.animate.scale(1.4).next_to(versus, LEFT, buff=0.6),
            comp_title.animate.scale(1.4).next_to(versus, RIGHT, buff=0.6),
            FadeIn(versus),
        )
        self.play(ShowCreation(timeline), run_time=1.5)
        self.until("seventy years")
        self.play(ShowCreation(span), FadeIn(span_label, shift=UP * 0.2), run_time=1.2)
        self.until("which one wins")
        self.playw(Indicate(know_title, color=KNOW), Indicate(comp_title, color=COMP), wait=0.3)

        ## His answer: general methods that leverage computation are ultimately the most
        ## effective, and by a large margin. He called it the bitter lesson.
        title = Text("The Bitter Lesson", font_size=84)
        byline = Text("Rich Sutton, 2019", font_size=32).set_color(GREY_B)
        byline.next_to(title, DOWN, buff=0.5)
        # The essay's first sentence, in his words, before the name he gave it
        thesis = VGroup(
            Text(
                "“general methods that leverage computation",
                font_size=36,
                t2c={"computation": COMP},
            ),
            Text("are ultimately the most effective, and by a large margin.”", font_size=36),
        ).arrange(DOWN, buff=0.3)
        self.play(
            FadeOut(VGroup(know_title, comp_title, versus, timeline, span, span_label)),
            run_time=0.7,
        )
        self.play(FadeIn(thesis[0], shift=UP * 0.2))
        self.until("are ultimately")
        self.play(FadeIn(thesis[1], shift=UP * 0.2))
        self.until("He called it")
        self.play(FadeOut(thesis), run_time=0.5)
        self.play(Write(title), run_time=1.5)
        self.playw(FadeIn(byline, shift=UP * 0.2), wait=2)


class two_curves(Narrated, InteractiveScene, Scene2D):
    def construct(self):
        t_cross = crossover_year()

        ## Here is his argument as a sketch. Time runs to the right, performance goes up.
        axes, axis_labels = progress_axes()
        axes.shift(DOWN * 0.2)
        axis_labels.shift(DOWN * 0.2)
        self.play(ShowCreation(axes), run_time=1.5)
        self.until("Time runs")
        self.play(FadeIn(axis_labels[0], shift=RIGHT * 0.3))
        self.until("performance goes up")
        self.playw(FadeIn(axis_labels[1], shift=UP * 0.3), wait=0.5)

        ## Build in expert knowledge, and you get results quickly.
        early = 12
        know_graph = axes.get_graph(knowledge_curve, x_range=[0, early])
        know_graph.set_stroke(KNOW, 4)
        know_label = Text("built-in knowledge", font_size=26).set_color(KNOW)
        know_label.move_to(axes.c2p(15, 5.0))  # clear of both curves, start to finish
        self.play(ShowCreation(know_graph), run_time=1.5)
        self.playw(FadeIn(know_label, shift=UP * 0.2))

        ## A general method that leans on raw computation looks unimpressive at first.
        comp_graph = axes.get_graph(compute_curve, x_range=[0, early])
        comp_graph.set_stroke(COMP, 4)
        comp_label = Text("general method + computation", font_size=26).set_color(COMP)
        comp_label.next_to(axes.c2p(early, compute_curve(early)), RIGHT, buff=0.2)
        self.play(ShowCreation(comp_graph), run_time=max(0.45 * self.voice(), 1.5))
        self.playw(FadeIn(comp_label, shift=RIGHT * 0.2))

        ## But computation keeps getting cheaper, exponentially. For Sutton, that is the
        ## ultimate reason.
        year = ValueTracker(early)
        counter_title = Text("computation per dollar", font_size=24).set_color(GREY_B)
        counter_note = Text("(doubling every 2 years)", font_size=18).set_color(GREY_C)
        times = Text("×", font_size=36).set_color(COMP)
        factor = DecimalNumber(
            1, num_decimal_places=0, font_size=40, edge_to_fix=LEFT
        ).set_color(COMP)
        counter = VGroup(counter_title, counter_note, VGroup(times, factor).arrange(RIGHT, buff=0.08))
        counter.arrange(DOWN, buff=0.12, aligned_edge=LEFT)
        counter.move_to(axes.c2p(1.5, 9.6), UL)
        doublings = early / 2
        self.play(FadeIn(counter, shift=DOWN * 0.2))
        # Count up the doublings so far, each one taking the same time as the last
        self.playw(
            ChangeDecimalToValue(factor, 2**doublings),
            run_time=max(0.55 * self.voice(), 1.5),
            rate_func=lambda a: (2 ** (doublings * a) - 1) / (2**doublings - 1),
            wait=0.3,
        )
        factor.add_updater(lambda m: m.set_value(2 ** (year.get_value() / 2)))

        ## The knowledge-heavy system levels off. The general one keeps climbing, and
        ## eventually passes it.
        self.remove(know_graph, comp_graph)
        know_graph = always_redraw(
            lambda: axes.get_graph(
                knowledge_curve, x_range=[0, year.get_value()]
            ).set_stroke(KNOW, 4)
        )
        comp_graph = always_redraw(
            lambda: axes.get_graph(
                compute_curve, x_range=[0, year.get_value()]
            ).set_stroke(COMP, 4)
        )
        self.add(know_graph, comp_graph)
        # The label would have to cross the other curve to follow its own, so it
        # steps out at the start of the run and back in beside the steep part.
        comp_label_late = comp_label.copy().move_to(axes.c2p(24.5, 8.6))
        # The curves finish drawing just before the line does, so the crossing is
        # marked on "eventually passes it" and the next line follows without a gap
        draw = max(self.left() - 0.8, 3.0)
        self.play(
            year.animate.set_value(40),
            FadeOut(comp_label, time_span=(0, 1)),
            FadeIn(comp_label_late, time_span=(draw - 1, draw)),
            run_time=draw,
            rate_func=linear,
        )
        cross_point = axes.c2p(t_cross, knowledge_curve(t_cross))
        cross_dot = Dot(cross_point, radius=0.08)
        cross_line = DashedLine(cross_point, axes.c2p(t_cross, 0)).set_stroke(GREY_B, 2)
        self.playw(
            FadeIn(cross_dot, scale=0.5),
            ShowCreation(cross_line),
            Flash(cross_point, color=WHITE),
            wait=0.3,
        )

        ## Within one research project, computation looks fixed, so building in knowledge
        ## looks like one of the only ways to improve.
        def year_band(lo, hi, top):
            band = Rectangle(
                width=axes.c2p(hi, 0)[0] - axes.c2p(lo, 0)[0],
                height=axes.c2p(0, top)[1] - axes.c2p(0, 0)[1],
            )
            band.set_stroke(width=0)
            return band.move_to(axes.c2p((lo + hi) / 2, top / 2))

        band = year_band(3, 7, top=5.8).set_fill(WHITE, opacity=0.14)
        band_label = Text("one project", font_size=22)
        band_label.next_to(band, UP, buff=0.1)
        # Inside the project's few years one curve is nearly flat, the other steep
        flat = axes.get_graph(compute_curve, x_range=[3, 7]).set_stroke(COMP, 9)
        steep = axes.get_graph(knowledge_curve, x_range=[3, 7]).set_stroke(KNOW, 9)
        self.play(FadeIn(band), FadeIn(band_label, shift=UP * 0.2))
        self.until("computation looks fixed")
        self.play(ShowCreation(flat))
        self.until("building in knowledge")
        self.playw(ShowCreation(steep), wait=0.5)

        ## Wait only slightly longer, and massively more computation has arrived.
        late_band = year_band(34, 38, top=10).set_fill(COMP, opacity=0.15)
        late = axes.get_graph(compute_curve, x_range=[34, 38]).set_stroke(COMP, 9)
        self.playw(
            TransformFromCopy(band, late_band),
            TransformFromCopy(flat, late),
            FlashAround(VGroup(times, factor), color=COMP),
            run_time=1.5,
            wait=2,
        )


class why_not_both(Narrated, InteractiveScene, Scene2D):
    def construct(self):
        columns = [LEFT * 4.4, ORIGIN, RIGHT * 4.4]

        def caption(text, column):
            return Text(text, font_size=24).set_color(GREY_A).move_to(column + DOWN * 1.7)

        ## Why not do both? Sutton grants that the two need not conflict. However, in
        ## practice, he says, they tend to.
        know = Text("knowledge", font_size=44).set_color(KNOW)
        comp = Text("computation", font_size=44).set_color(COMP)
        plus = Text("+", font_size=44)
        VGroup(know, plus, comp).arrange(RIGHT, buff=0.5).shift(UP * 2.4)
        versus = Text("vs", font_size=36).set_color(GREY_B).move_to(plus)
        self.play(FadeIn(VGroup(know, plus, comp), shift=UP * 0.2))
        self.until("However")
        self.playw(FadeOut(plus, shift=UP * 0.2), FadeIn(versus, shift=UP * 0.2), wait=0.5)

        ## Time spent on one is time not spent on the other.
        def time_bar(share):
            # one fixed budget of research time, split between the two approaches
            parts = VGroup(
                Rectangle(width=3.2 * share, height=0.45).set_fill(KNOW, opacity=0.9),
                Rectangle(width=3.2 * (1 - share), height=0.45).set_fill(COMP, opacity=0.9),
            ).set_stroke(width=0)
            return parts.arrange(RIGHT, buff=0).move_to(columns[0] + DOWN * 0.2)

        bar = time_bar(0.5)
        self.play(FadeIn(bar), FadeIn(caption("time is limited", columns[0])))
        self.playw(Transform(bar, time_bar(0.85)), run_time=1.5)

        ## People become committed to the approach they have invested in.
        pile = VGroup(
            *[
                RoundedRectangle(width=1.6, height=0.3, corner_radius=0.06)
                .set_stroke(KNOW, 1.5)
                .set_fill(KNOW, opacity=0.15)
                for _ in range(5)
            ]
        ).arrange(UP, buff=0.08)
        pile.move_to(columns[1] + DOWN * 0.2)
        self.playwl(*[FadeIn(card, shift=DOWN * 0.2) for card in pile], lag_ratio=0.3, wait=0)
        self.playw(FadeIn(caption("people get invested", columns[1])))

        ## And built-in knowledge tends to complicate a method, making it less suited to
        ## using more computation.
        shell = RoundedRectangle(width=2.2, height=1.8, corner_radius=0.15)
        shell.set_stroke(WHITE, 2).move_to(columns[2] + DOWN * 0.2)
        rng = np.random.default_rng(3)
        tangle = VGroup(
            *[
                Line(ORIGIN, 0.5 * RIGHT)
                .rotate(rng.uniform(0, PI))
                .move_to(
                    shell.get_center()
                    + rng.uniform(-0.75, 0.75) * RIGHT
                    + rng.uniform(-0.6, 0.6) * UP
                )
                for _ in range(14)
            ]
        ).set_stroke(KNOW, 2)
        self.play(ShowCreation(shell))
        self.playwl(*[ShowCreation(line) for line in tangle], lag_ratio=0.1, wait=0)
        self.playw(FadeIn(caption("methods get complicated", columns[2])), wait=2)


class chess(Narrated, InteractiveScene, Scene2D):
    def construct(self):

        ## Chess is the cleanest example.
        title = Text("Chess", font_size=40).to_edge(UP, buff=0.5)
        board = chess_board().move_to(LEFT * 3.6 + UP * 0.5)
        squares = board[0]
        self.play(FadeIn(title, shift=DOWN * 0.2))
        self.playw(FadeIn(squares, lag_ratio=0.02), FadeIn(board[1]))

        ## Most computer-chess researchers were trying to capture how strong players
        ## understand a position.
        know_title = Text("human understanding", font_size=28).set_color(KNOW)
        know_title.next_to(board, UP, buff=0.3)

        def highlight(cells):
            # cells are (rank, file) pairs, rank 0 being the bottom row
            return VGroup(
                *[
                    squares[(7 - rank) * 8 + file].copy().set_fill(KNOW, opacity=0.8)
                    for rank, file in cells
                ]
            )

        ideas = [
            ("control the centre", [(3, 3), (3, 4), (4, 3), (4, 4)]),
            ("keep the king safe", [(0, 5), (0, 6), (0, 7), (1, 5), (1, 6), (1, 7)]),
            ("build a pawn chain", [(1, 0), (2, 1), (3, 2)]),
        ]
        cards = VGroup(*[rule_card(text) for text, _ in ideas]).arrange(DOWN, buff=0.15)
        cards.next_to(board, DOWN, buff=0.35)
        marks = VGroup(*[highlight(cells) for _, cells in ideas])

        self.play(FadeIn(know_title, shift=UP * 0.2))
        for k, (card, mark) in enumerate(zip(cards, marks)):
            self.until(0.3 + 0.22 * k)
            self.play(FadeIn(mark), FadeIn(card, shift=UP * 0.2), run_time=0.7)
        self.wait(0.5)

        ## The methods that beat the world champion, Garry Kasparov, in 1997 relied on
        ## something much blunter: massive, deep search.
        year = Text("1997", font_size=40).set_color(GREY_B)
        heading = VGroup(title.copy(), year).arrange(RIGHT, buff=0.3).to_edge(UP, buff=0.5)
        search_title = Text("search", font_size=28).set_color(COMP)
        nodes, edges = search_tree(branching=3, depth=5, width=5.6, level_gap=0.62)
        tree = VGroup(edges, nodes).move_to(RIGHT * 3.4 + UP * 0.2)
        search_title.move_to(RIGHT * 3.4).align_to(know_title, DOWN)

        self.play(
            title.animate.move_to(heading[0]),
            FadeIn(year, shift=LEFT * 0.2),
            FadeIn(search_title, shift=UP * 0.2),
            FadeIn(nodes[0]),
        )
        self.until("relied on")  # "...something much blunter: massive, deep search."
        pace = max(self.left() / 3.3, 1)  # the five levels take 3.3s at their own pace
        for d in range(5):
            self.play(
                ShowCreation(edges[d], lag_ratio=0.1),
                FadeIn(nodes[d + 1], lag_ratio=0.1),
                run_time=pace * max(0.9 - 0.12 * d, 0.4),
            )
        self.wait(0.5)

        ## The machine, IBM's Deep Blue, examined around two hundred million positions
        ## every second.
        rate = DecimalNumber(0, num_decimal_places=0, font_size=44, edge_to_fix=ORIGIN)
        rate.set_color(COMP).next_to(tree, DOWN, buff=0.45)
        rate_label = Text("positions examined per second", font_size=22).set_color(GREY_B)
        rate_label.next_to(rate, DOWN, buff=0.2)
        self.play(
            FadeIn(rate_label),
            ChangeDecimalToValue(rate, 200_000_000),
            run_time=max(0.75 * self.voice(), 2),
        )
        self.wait(0.5)

        ## Those researchers, Sutton says, were not good losers. They called it brute
        ## force, and said it was not how people play chess. It had still won.
        know_side = VGroup(know_title, board, marks, cards)
        shade = SurroundingRectangle(know_side, buff=0.2)
        shade.set_stroke(width=0).set_fill(BLACK, opacity=0.75)
        complaints = VGroup(
            Text("“brute force”", font_size=26),
            Text("“not how people", font_size=26),
            Text("play chess”", font_size=26),
        ).set_color(KNOW)
        complaints.arrange(DOWN, buff=0.15).move_to(LEFT * 0.75 + UP * 0.9)
        complaints[0].shift(UP * 0.3)
        self.until("They called it")
        self.play(FadeIn(complaints[0], shift=RIGHT * 0.3))
        self.until("and said it was")
        self.play(FadeIn(complaints[1:], shift=RIGHT * 0.3))
        self.until("It had still won")
        self.playw(
            FadeIn(shade),
            complaints.animate.set_opacity(0.25),
            FlashAround(search_title, color=COMP),
            wait=1,
        )


class go(Narrated, InteractiveScene, Scene2D):
    def construct(self):
        panel = RIGHT * 3.3  # the right half of the frame changes from beat to beat

        ## Go followed the same script, about twenty years later.
        title = Text("Go", font_size=40).to_edge(UP, buff=0.5)
        board = go_board(size=4.4).move_to(LEFT * 3.6 + DOWN * 0.3)
        self.play(FadeIn(title, shift=DOWN * 0.2))
        self.playw(ShowCreation(board[0], lag_ratio=0.02), FadeIn(board[1]), run_time=2)

        ## A Go position offers around 250 legal moves, against about 35 in chess. Plain
        ## search drowns.
        def fan(n, stroke):
            angles = np.linspace(-0.3 * PI, 0.3 * PI, n)
            return VGroup(
                *[Line(ORIGIN, 1.7 * (np.sin(a) * RIGHT + np.cos(a) * DOWN)) for a in angles]
            ).set_stroke(GREY_A, stroke)

        def fan_column(name, count, stroke):
            return VGroup(
                Text(name, font_size=26),
                fan(count, stroke),
                Text(f"about {count} moves", font_size=22).set_color(GREY_B),
            ).arrange(DOWN, buff=0.25)

        chess_fan = fan_column("chess", 35, 1.0)
        go_fan = fan_column("Go", 250, 0.5)
        fans = VGroup(chess_fan, go_fan).arrange(RIGHT, buff=0.5).move_to(panel)
        blowup = Text("250 × 250 × 250 × …", font_size=26).set_color(GREY_A)
        blowup.next_to(go_fan, DOWN, buff=0.4)
        self.play(
            FadeIn(go_fan[0]),
            ShowCreation(go_fan[1], lag_ratio=0.005),
            FadeIn(go_fan[2]),
            run_time=1.5,
        )
        self.until("against about 35")
        self.play(
            FadeIn(chess_fan[0]),
            ShowCreation(chess_fan[1], lag_ratio=0.02),
            FadeIn(chess_fan[2]),
        )
        self.until("Plain search drowns")
        self.playw(FadeIn(blowup, shift=UP * 0.2), wait=0.5)

        ## So for years the effort went into avoiding search, using human knowledge of the
        ## game.
        know_title = Text("human understanding", font_size=28).set_color(KNOW)
        cards = VGroup(
            rule_card("opening pattern library"),
            rule_card("life-and-death rules"),
            rule_card("good shape, bad shape"),
        ).arrange(DOWN, buff=0.2)
        know_panel = VGroup(know_title, cards).arrange(DOWN, buff=0.4).move_to(panel)
        self.play(FadeOut(VGroup(fans, blowup)), run_time=0.6)
        self.play(FadeIn(know_title, shift=UP * 0.2))
        self.playwl(*[FadeIn(c, shift=UP * 0.2) for c in cards], lag_ratio=0.3)

        ## All of it proved irrelevant, or worse, Sutton writes, once search was applied
        ## effectively at scale. This time, learning guided the search.
        search_title = Text("search + learning", font_size=28).set_color(COMP)
        nodes, edges = search_tree(branching=3, depth=4, width=5.2, level_gap=0.7)
        nodes.set_fill(GREY_D)
        edges.set_stroke(GREY_D, opacity=1)
        tree = VGroup(edges, nodes).move_to(panel + DOWN * 0.1)
        search_title.next_to(tree, UP, buff=0.4)

        # The learned network keeps the search to a few promising lines
        picks = [[0], [0, 2], [1, 6], [5, 19], [15, 59]]
        hot_nodes = [VGroup(*[nodes[d][i] for i in picks[d]]) for d in range(5)]
        hot_edges = [VGroup(*[edges[d][i] for i in picks[d + 1]]) for d in range(4)]

        crosses = VGroup(
            *[Line(c.get_left(), c.get_right()).set_stroke(WHITE, 2) for c in cards]
        )
        self.play(ShowCreation(crosses, lag_ratio=0.3), run_time=1.2)  # "irrelevant, or worse"
        self.until("once search was applied")
        self.play(
            FadeOut(VGroup(know_panel, crosses)),
            FadeIn(search_title, shift=UP * 0.2),
            FadeIn(tree),
        )
        self.until("This time")
        self.play(hot_nodes[0].animate.set_fill(COMP), run_time=0.3)
        for d in range(4):
            self.play(
                hot_edges[d].animate.set_stroke(COMP, 3),
                *[n.animate.set_fill(COMP).scale(1.6) for n in hot_nodes[d + 1]],
                run_time=0.5,
            )
        self.wait(0.5)

        ## In 2016 that combination, AlphaGo, beat Lee Sedol four games to one.
        result = Text("2016   AlphaGo 4 : 1 Lee Sedol", font_size=26)
        result.next_to(tree, DOWN, buff=0.45)
        # Five games: AlphaGo won the first three and the last, Lee Sedol the fourth
        match = VGroup(*[Circle(radius=0.11).set_stroke(GREY_B, 1.5) for _ in range(5)])
        match.arrange(RIGHT, buff=0.16).next_to(result, DOWN, buff=0.25)
        self.play(FadeIn(result, shift=UP * 0.2), FadeIn(match))
        self.until("beat Lee Sedol")
        for k, game in enumerate(match):
            winner = KNOW if k == 3 else COMP
            self.play(game.animate.set_fill(winner, opacity=1).set_stroke(winner), run_time=0.35)
        self.wait(0.3)

        ## Much of that learning came from self-play, which, like search, brings massive
        ## computation to bear.
        def stone(index, black):
            col, row = divmod(int(index), 19)
            dot = Circle(radius=board.step * 0.46)
            dot.set_stroke(GREY_A, 1).set_fill("#333333" if black else WHITE, opacity=1)
            return dot.move_to(
                board.get_corner(DL) + board.step * (col * RIGHT + row * UP)
            )

        def random_game(moves=70):
            spots = np.random.permutation(19 * 19)[:moves]
            return VGroup(*[stone(s, black=k % 2 == 0) for k, s in enumerate(spots)])

        stones = random_game()
        self.playw(
            ShowIncreasingSubsets(stones), run_time=max(0.8 * self.voice(), 3), rate_func=linear
        )

        ## A year later came a version with no human games at all. In three days it played
        ## itself 4.9 million times.
        games = DecimalNumber(1, num_decimal_places=0, font_size=36, edge_to_fix=RIGHT)
        games_label = Text("games of self-play", font_size=22).set_color(GREY_B)
        counter = VGroup(games, games_label).arrange(RIGHT, buff=0.25)
        counter.next_to(board, DOWN, buff=0.35)
        self.play(FadeOut(VGroup(search_title, tree, result, match)), FadeIn(counter))
        self.until("In three days")
        for target, run_time in [(1_000, 0.9), (100_000, 0.8), (4_900_000, 0.8)]:
            self.remove(stones)
            stones = random_game()
            self.play(
                ShowIncreasingSubsets(stones),
                ChangeDecimalToValue(games, target),
                run_time=run_time,
                rate_func=linear,
            )
        self.wait()

        ## It beat the version that had beaten Lee Sedol a hundred games to nothing.
        def column(score, name, how, color):
            return VGroup(
                Text(score, font_size=96).set_color(color),
                Text(name, font_size=26),
                Text(how, font_size=20).set_color(color),
            ).arrange(DOWN, buff=0.25)

        zero = column("100", "AlphaGo Zero", "self-play only", COMP)
        lee = column("0", "AlphaGo", "human games + self-play", KNOW)
        score = VGroup(zero, lee).arrange(RIGHT, buff=1.0, aligned_edge=UP).move_to(panel)
        colon = Text(":", font_size=96).set_color(GREY_B)
        colon.move_to(midpoint(zero[0].get_right(), lee[0].get_left()))
        self.playw(FadeIn(zero, shift=UP * 0.2), FadeIn(colon), FadeIn(lee, shift=UP * 0.2), wait=2)


class perception(Narrated, InteractiveScene, Scene2D):
    def construct(self):

        def pipeline(y, source, stages, answer):
            """Lay out source -> hand-designed stages -> answer on one row."""
            cards = VGroup(*[rule_card(s, font_size=18) for s in stages])
            cards.arrange(RIGHT, buff=0.25).move_to(UP * y)
            source.next_to(cards, LEFT, buff=1.0)
            answer.next_to(cards, RIGHT, buff=1.0)
            arrows = VGroup(
                Arrow(source.get_right(), cards.get_left(), buff=0.15),
                Arrow(cards.get_right(), answer.get_left(), buff=0.15),
            ).set_color(GREY_B)
            return cards, arrows

        def learned_box(cards, text="learned from data"):
            """One learned stage, as wide as the hand-designed stages it replaces."""
            label = Text(text, font=MONO_FONT, font_size=18)
            box = RoundedRectangle(
                width=cards.get_width(), height=0.5, corner_radius=0.08
            )
            box.set_stroke(COMP, 1.5).set_fill(COMP, opacity=0.12)
            return VGroup(box, label).move_to(cards)

        ## Perception went the same way. Take speech recognition.
        xs = np.linspace(-0.8, 0.8, 240)
        ys = 0.5 * np.exp(-((xs / 0.45) ** 2)) * np.sin(38 * xs) * (1 + 0.4 * np.sin(9 * xs))
        wave = VMobject().set_points_as_corners(
            [RIGHT * x + UP * y for x, y in zip(xs, ys)]
        )
        wave.set_stroke(WHITE, 1.5)
        heard = Text('"hello"', font_size=30)
        speech_cards, speech_arrows = pipeline(
            1.5, wave, ["phonemes", "vocal tract model", "word rules"], heard
        )
        speech_tag = Text("speech", font_size=24).set_color(GREY_B)
        speech_tag.next_to(wave, UP, buff=0.3)
        self.playw(FadeIn(speech_tag), ShowCreation(wave), run_time=1.5)

        ## In a 1970s DARPA competition, many entrants were built on human knowledge: of
        ## words, of phonemes, of the human vocal tract.
        era = Text("DARPA competition, 1970s", font_size=20).set_color(GREY_B)
        era.next_to(speech_cards, UP, buff=0.3)
        self.play(GrowArrow(speech_arrows[0]), FadeIn(era, shift=UP * 0.2))
        # The cards come up as they are named: words, phonemes, vocal tract
        named = [speech_cards[2], speech_cards[0], speech_cards[1]]
        for card, moment in zip(named, ["of words", "of phonemes", "of the human vocal tract"]):
            self.until(moment)
            self.play(FadeIn(card, shift=UP * 0.2), run_time=0.6)
        self.playw(GrowArrow(speech_arrows[1]), FadeIn(heard, shift=RIGHT * 0.2), wait=0.3)

        ## Newer statistical methods, based on hidden Markov models, did much more
        ## computation. They won. Deep learning later pushed further in that direction.
        speech_hmm = learned_box(speech_cards, "statistics: hidden Markov models")
        speech_learned = learned_box(speech_cards)
        self.play(FadeTransform(speech_cards, speech_hmm))
        self.until("They won")
        self.play(FlashAround(speech_hmm, color=COMP), run_time=1)
        self.until("Deep learning later")
        self.playw(FadeTransform(speech_hmm, speech_learned), FadeOut(era), wait=0.5)

        ## Then vision. Early systems looked for edges, for simple solid shapes, for
        ## hand-designed features.
        seven = ["0111110", "0000010", "0000100", "0001000", "0001000", "0010000", "0010000"]
        pixels = VGroup(
            *[
                Square(side_length=0.2)
                .set_stroke(GREY_D, 0.5)
                .set_fill(WHITE, opacity=0.9 if ch == "1" else 0.06)
                for row in seven
                for ch in row
            ]
        ).arrange_in_grid(7, 7, buff=0)
        seen = Text('"7"', font_size=30)
        vision_cards, vision_arrows = pipeline(
            -1.5, pixels, ["edges", "generalized cylinders", "SIFT features"], seen
        )
        vision_tag = Text("vision", font_size=24).set_color(GREY_B)
        vision_tag.next_to(pixels, UP, buff=0.3)
        self.play(FadeIn(vision_tag), FadeIn(pixels, lag_ratio=0.02))
        self.play(GrowArrow(vision_arrows[0]))
        self.playwl(*[FadeIn(c, shift=UP * 0.2) for c in vision_cards], lag_ratio=0.3, wait=0)
        self.playw(GrowArrow(vision_arrows[1]), FadeIn(seen, shift=RIGHT * 0.2))

        ## Today all of that is discarded. Modern networks use only convolution and certain
        ## kinds of invariances, and perform much better.
        vision_learned = learned_box(vision_cards)
        built_in = VGroup(
            rule_card("convolution", color=COMP, font_size=16),
            rule_card("invariances", color=COMP, font_size=16),
        ).arrange(RIGHT, buff=0.2)
        built_in.next_to(vision_learned, DOWN, buff=0.25)
        self.play(FadeOut(vision_cards, shift=DOWN * 0.4))  # "all of that is discarded"
        self.until("Modern networks")
        self.play(FadeIn(vision_learned, scale=0.9))
        self.until("only convolution")
        self.play(FadeIn(built_in[0], shift=UP * 0.2), run_time=0.6)
        self.until("and certain kinds")
        self.play(FadeIn(built_in[1], shift=UP * 0.2), run_time=0.6)
        self.until("and perform much better")
        self.playw(Indicate(seen, color=COMP), wait=0.3)

        ## In both fields the hand-designed part kept shrinking and the results kept
        ## improving. Building in how we think our minds work, Sutton says, proved
        ## ultimately counterproductive.
        self.play(
            FlashAround(speech_learned, color=COMP),
            FlashAround(vision_learned, color=COMP),
            run_time=1.5,
        )
        self.until("and the results")
        self.play(Indicate(heard, color=COMP), Indicate(seen, color=COMP))
        lead = Text("building in how we think our minds work:", font_size=24).set_color(GREY_B)
        verdict = Text("“ultimately counterproductive”", font_size=36)
        VGroup(lead, verdict).arrange(DOWN, buff=0.25).move_to(RIGHT * 0.6)
        self.until("Building in how we think")
        self.play(FadeIn(lead, shift=UP * 0.2))
        self.until("proved ultimately")
        self.playw(FadeIn(verdict, shift=UP * 0.2), wait=1)


class pattern(Narrated, InteractiveScene, Scene2D):
    def construct(self):
        t_cross = crossover_year()

        ## These are not four separate stories. They are one pattern, and Sutton thinks the
        ## field still has not thoroughly learned it.
        # One Text keeps the four words on a shared baseline
        tags = Words("chess     Go     speech     vision", font_size=28).words
        tags.to_edge(UP, buff=0.6)
        axes, axis_labels = progress_axes()
        know_graph = axes.get_graph(knowledge_curve).set_stroke(KNOW, 4)
        comp_graph = axes.get_graph(compute_curve).set_stroke(COMP, 4)
        graph = VGroup(axes, axis_labels, know_graph, comp_graph)
        graph.scale(0.72).move_to(LEFT * 3.3 + DOWN * 0.5)

        self.playwl(*[FadeIn(t, shift=DOWN * 0.2) for t in tags], lag_ratio=0.2, wait=0.5)
        self.play(FadeIn(axes), FadeIn(axis_labels))
        self.playw(ShowCreation(know_graph), ShowCreation(comp_graph), run_time=2)

        # Each step is a numbered marker on the graph and a matching line of text
        steps = [
            (1.5, knowledge_curve, KNOW, "We build in what we know."),
            (8, knowledge_curve, KNOW, "It helps, for a while."),
            (24, knowledge_curve, KNOW, "It plateaus. It even gets in the way."),
            (t_cross + 4, compute_curve, COMP, "Scaled-up search and learning win."),
        ]

        def marker(number, color):
            ring = Circle(radius=0.2).set_stroke(color, 2).set_fill(BLACK, opacity=1)
            return VGroup(ring, Text(str(number), font_size=22).set_color(color))

        on_graph = VGroup()
        rows = VGroup()
        for k, (t, curve, color, line) in enumerate(steps, start=1):
            on_graph.add(marker(k, color).move_to(axes.c2p(t, curve(t))))
            rows.add(VGroup(marker(k, color), Text(line, font_size=26)).arrange(RIGHT, buff=0.3))
        rows.arrange(DOWN, buff=0.45, aligned_edge=LEFT).move_to(RIGHT * 3.75 + UP * 0.2)

        def show_step(k):
            self.playw(
                FadeIn(on_graph[k], scale=0.5), FadeIn(rows[k], shift=LEFT * 0.2), wait=1.5
            )

        ## One: researchers build in what they know.
        show_step(0)

        ## Two: it helps in the short term, and it is satisfying.
        show_step(1)

        ## Three: in the long run it plateaus, and even holds back progress.
        show_step(2)

        ## Four: the breakthrough comes from the opposite approach: scaling computation
        ## through search and learning.
        self.play(FadeIn(on_graph[3], scale=0.5), FadeIn(rows[3], shift=LEFT * 0.2))
        # A point rides the computation curve up, past everything the other one reached
        climb = axes.get_graph(compute_curve, x_range=[t_cross + 4, 40])
        rider = Dot(radius=0.07).set_color(COMP).move_to(climb.get_start())
        self.play(
            MoveAlongPath(rider, climb),
            comp_graph.animate.set_stroke(width=7),
            run_time=max(self.left() - 0.3, 1.5),
        )
        self.play(FadeOut(rider), run_time=0.3)

        ## That is where the bitterness comes from. In Sutton's words, it is "success over
        ## a favored, human-centric approach".
        quote = VGroup(
            Text("“success over a favored,", font_size=26),
            Text("human-centric approach”", font_size=26),
        ).arrange(DOWN, buff=0.15).set_color(GREY_A)
        quote.next_to(rows, DOWN, buff=0.8)
        self.play(
            know_graph.animate.set_stroke(opacity=0.35),
            VGroup(*on_graph[:3], *rows[:3]).animate.set_opacity(0.4),
        )
        self.until("success over")
        self.play(FadeIn(quote[0], shift=UP * 0.2))
        self.until("human-centric approach")
        self.playw(FadeIn(quote[1], shift=UP * 0.2), wait=1)


class complexity(Narrated, InteractiveScene, Scene2D):
    def construct(self):
        # A toy stand-in for "the real thing": a curve nobody would write down by hand.
        xs = np.linspace(0, 10, 400)
        ys = (
            np.sin(xs)
            + 0.6 * np.sin(2.3 * xs + 1)
            + 0.4 * np.sin(4.1 * xs + 2)
            + 0.12 * xs
            - 0.6
        )

        def rms(values):
            return float(np.sqrt(np.mean((values - ys) ** 2)))

        def learned_fit(n):
            """Least-squares fit of n Gaussian bumps: a model with n learned numbers."""
            centers = np.linspace(0, 10, n)
            bumps = np.exp(-(((xs[:, None] - centers[None, :]) / (10 / n)) ** 2))
            weights, *_ = np.linalg.lstsq(bumps, ys, rcond=1e-10)
            return bumps @ weights

        designed = np.polyval(np.polyfit(xs, ys, 2), xs)  # a parabola: 3 numbers

        axes = Axes(x_range=(0, 10, 1), y_range=(-2.5, 2.5, 1), width=11, height=4.2)
        axes.move_to(DOWN * 1.0)

        def curve(values, color, width):
            points = [axes.c2p(x, y) for x, y in zip(xs[::4], values[::4])]
            return VMobject().set_points_smoothly(points).set_stroke(color, width)

        def readout(name, color, count, error):
            """name | count 'numbers' | 'error' value, with room for a 2-digit count."""
            n = Integer(88, font_size=30, edge_to_fix=RIGHT).set_color(color)
            e = DecimalNumber(error, num_decimal_places=2, font_size=30, edge_to_fix=LEFT)
            row = VGroup(
                Text(name, font_size=24).set_color(color),
                n,
                Text("numbers", font_size=20).set_color(GREY_B),
                Text("error", font_size=20).set_color(GREY_B),
                e.set_color(color),
            ).arrange(RIGHT, buff=0.2)
            row[3].shift(RIGHT * 0.4)
            row[4].shift(RIGHT * 0.4)
            n.set_value(count)
            return row, n, e

        ## Sutton draws two points from this. First: general-purpose methods that keep
        ## scaling with computation are enormously powerful. He names two: search and
        ## learning.
        methods = VGroup(
            rule_card("search", color=COMP, font_size=28),
            rule_card("learning", color=COMP, font_size=28),
        ).arrange(RIGHT, buff=0.4)
        scaling = Text("methods that keep scaling with computation", font_size=26)
        scaling.set_color(GREY_B).next_to(methods, DOWN, buff=0.5)
        self.until("general-purpose methods")
        self.play(FadeIn(scaling, shift=UP * 0.2))
        for method, moment in zip(methods, ["search", "learning"]):  # each as it is named
            self.until(moment)
            self.play(FadeIn(method, shift=UP * 0.2), run_time=0.5)

        ## Second: the actual contents of minds, he writes, are tremendously, irredeemably
        ## complex. Here is a toy picture of that. It is mine, not his.
        truth = curve(ys, WHITE, 2.5)
        truth_label = Text("the real thing", font_size=24)
        truth_label.next_to(axes.c2p(8.6, ys[int(0.86 * 399)]), UP, buff=0.5)
        self.play(FadeOut(VGroup(methods, scaling)), run_time=0.7)
        self.play(ShowCreation(truth), run_time=max(0.5 * self.voice(), 2.5))
        self.until("Here is a toy picture")
        self.playw(FadeIn(truth_label, shift=UP * 0.2), wait=0.5)

        ## We keep looking for simple ways to think about them. Sutton says we should stop.
        learned = learned_fit(3)
        designed_curve = curve(designed, KNOW, 4)
        learned_curve = curve(learned, COMP, 4)
        designed_row, _, _ = readout("designed by hand", KNOW, 3, rms(designed))
        learned_row, learned_n, learned_error = readout(
            "learned from data", COMP, 3, rms(learned)
        )
        rows = VGroup(designed_row, learned_row).arrange(DOWN, buff=0.3, aligned_edge=LEFT)
        rows.to_edge(UP, buff=0.6)
        self.play(truth.animate.set_stroke(opacity=0.6), ShowCreation(designed_curve))
        self.playw(FadeIn(designed_row, shift=DOWN * 0.2))

        ## A general learner given the same budget does barely better.
        self.play(ShowCreation(learned_curve))
        self.playw(FadeIn(learned_row, shift=DOWN * 0.2))

        ## But it can keep growing. Give it more capacity and more computation, and it
        ## keeps getting closer. The hand-built model stays put.
        for n in [6, 12, 24]:
            learned = learned_fit(n)
            self.playw(
                Transform(learned_curve, curve(learned, COMP, 4)),
                ChangeDecimalToValue(learned_n, n),
                ChangeDecimalToValue(learned_error, rms(learned)),
                run_time=1.5,
                wait=0.7,
            )
        self.wait()

        ## So build in not what we have discovered, since that complexity is endless, but
        ## the meta-methods that can find and capture it.
        plot = VGroup(truth, designed_curve, learned_curve)
        not_this = Text("build in what we have discovered", font_size=34).set_color(KNOW)
        but_this = Text("build in the methods that discover", font_size=34).set_color(COMP)
        advice = VGroup(not_this, but_this).arrange(DOWN, buff=0.5).move_to(DOWN * 1.0)
        strike = Line(not_this.get_left(), not_this.get_right()).set_stroke(WHITE, 3)
        self.play(plot.animate.set_stroke(opacity=0.12), FadeOut(truth_label), FadeOut(rows))
        self.play(FadeIn(not_this, shift=UP * 0.2))
        self.until("since that complexity")
        self.play(ShowCreation(strike), not_this.animate.set_opacity(0.5), run_time=0.7)
        self.until("but the meta-methods")
        self.playw(FadeIn(but_this, shift=UP * 0.2), wait=2)


class outro(Narrated, InteractiveScene, Scene2D):
    def construct(self):

        ## One caution of my own: ideas still matter. Search, learning, convolution,
        ## attention: people came up with those.
        ideas = VGroup(
            *[
                rule_card(name, color=COMP, font_size=24)
                for name in ["search", "learning", "convolution", "attention"]
            ]
        ).arrange(RIGHT, buff=0.3)
        ideas.shift(UP * 0.5)
        matter = Text("ideas still matter", font_size=36).next_to(ideas, UP, buff=0.7)
        self.until("ideas still matter")
        self.play(FadeIn(matter, shift=UP * 0.2))
        for card, moment in zip(ideas, ["Search", "learning", "convolution", "attention"]):  # each as it is named
            self.until(moment)
            self.play(FadeIn(card, shift=UP * 0.2), run_time=0.5)
        self.wait(0.3)

        ## The lesson is about which ideas to bet on: the ones that keep paying off as
        ## computation grows.
        arrow = Arrow(
            ideas.get_left() + DOWN * 1.0, ideas.get_right() + DOWN * 1.0, buff=0
        ).set_color(COMP)
        arrow_label = Text("more computation", font_size=24).set_color(COMP)
        arrow_label.next_to(arrow, DOWN, buff=0.2)
        self.until("the ones that keep")
        self.playw(
            GrowArrow(arrow),
            FadeIn(arrow_label, shift=UP * 0.2),
            LaggedStart(
                *[card[0].animate.set_fill(COMP, opacity=0.45) for card in ideas], lag_ratio=0.3
            ),
            run_time=max(self.left() - 0.2, 1.5),
            wait=0.5,
        )

        ## Since then, large language models have been the biggest bet of that kind.
        cells = VGroup(
            *[
                Square(side_length=0.24).set_stroke(COMP, 1).set_fill(COMP, opacity=0.3)
                for _ in range(48 * 27)
            ]
        ).arrange_in_grid(27, 48, buff=0.056)
        # Same grid as the intro, now spreading from the middle to fill the frame
        spreading = VGroup(*sorted(cells, key=lambda c: get_norm(c.get_center())))
        self.play(FadeOut(VGroup(matter, ideas, arrow, arrow_label)), run_time=0.6)
        # The grid finishes filling as the line ends, so the next line follows at once
        self.play(FadeIn(spreading, lag_ratio=0.002), run_time=max(self.left(), 1.5))

        ## Sutton ends on what we should want: AI agents that can discover like we can, not
        ## which contain what we have discovered.
        want = VGroup(
            Text("“We want AI agents that can discover like we can,", font_size=34),
            Text("not which contain what we have discovered.", font_size=34),
        ).arrange(DOWN, buff=0.25)
        last_line = VGroup(
            Text("Building in our discoveries only makes it harder", font_size=34),
            Text("to see how the discovering process can be done.”", font_size=34),
        ).arrange(DOWN, buff=0.25)
        closing = VGroup(want, last_line).arrange(DOWN, buff=0.7)
        credit = Text("Rich Sutton, The Bitter Lesson (2019)", font_size=24).set_color(GREY_B)
        credit.next_to(closing, DOWN, buff=0.7)
        VGroup(closing, credit).move_to(UP * 0.3)
        self.play(spreading.animate.set_opacity(0.08), run_time=1.5)
        self.until("AI agents")
        self.play(FadeIn(want[0], shift=UP * 0.2))
        self.until("not which contain")
        self.playw(FadeIn(want[1], shift=UP * 0.2), wait=1)

        ## Building in our discoveries, he writes, only makes it harder to see how the
        ## discovering process can be done.
        self.play(FadeIn(last_line[0], shift=UP * 0.2))
        self.until("to see how")
        self.play(FadeIn(last_line[1], shift=UP * 0.2))
        self.until(1.0)
        # End card, with no narration over it: who wrote the essay and where to read it
        link = Text("incompleteideas.net/IncIdeas/BitterLesson.html", font=MONO_FONT, font_size=20)
        link.set_color(GREY_B).to_edge(DOWN, buff=0.6)
        self.playw(FadeIn(credit), FadeIn(link, shift=UP * 0.2), wait=3)
