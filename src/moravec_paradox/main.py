"""Moravec's paradox (Hans Moravec, 1988; Rodney Brooks, 1990), explained.

Each class is one clip. Each `##` line is the narration for the beat below it.
The voice sets the timing: a beat lasts at least as long as its line, and
self.until("words") cues an animation to the moment those words are spoken.

Render order: intro, two_lists, cart, evolution, iceberg, kitchen, brooks, outro
"""

from manimlib import *
from raenimgl import *
from narration import Narrated
from random import seed

seed(41)
np.random.seed(41)

# Two colours carry the whole video.
THINK = "#FF9F5A"  # warm: reasoning, the part of intelligence we notice
BODY = MINT  # cool: seeing and moving, the part we do without noticing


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


def chess_board(side=0.5):
    """64 squares, indexed so that square(file, rank) finds one: a1 is (0, 0)."""
    squares = VGroup(
        *[
            Square(side_length=side)
            .set_stroke(width=0)
            .set_fill("#5C5C5C" if (row + col) % 2 == 0 else "#333333", opacity=1)
            for row in range(8)
            for col in range(8)
        ]
    ).arrange_in_grid(8, 8, buff=0)
    border = SurroundingRectangle(squares, buff=0).set_stroke(GREY_B, 1)
    board = VGroup(squares, border)
    board.side = side
    board.square = lambda file, rank: squares[(7 - rank) * 8 + file]
    return board


GLYPH = dict(K="♚", Q="♛", R="♜", B="♝", N="♞", P="♟")


def piece(kind, white, size=0.5):
    """A chess piece as a filled glyph: white pieces light, black pieces dark with a rim."""
    glyph = Text(GLYPH[kind], font_size=48)
    glyph.set_height(size * 0.78)
    if white:
        glyph.set_fill("#F4F4F4", opacity=1).set_stroke(width=0)
    else:
        glyph.set_fill("#111111", opacity=1).set_stroke("#B8B8B8", 1)
    return glyph


def set_up_position(board, placement):
    """placement: 'Ke1 Qd1 ...' for white, then '/', then black. Returns {square: piece}."""
    pieces = {}
    for side, white in zip(placement.split("/"), (True, False)):
        for token in side.split():
            kind, file, rank = token[0], "abcdefgh".index(token[1]), int(token[2]) - 1
            p = piece(kind, white, board.side).move_to(board.square(file, rank))
            pieces[token[1:]] = p
    return pieces


def person(height=1.3, color=GREY_B):
    head = Circle(radius=0.17 * height).set_fill(color, 1).set_stroke(width=0)
    torso = RoundedRectangle(width=0.62 * height, height=0.5 * height, corner_radius=0.2 * height)
    torso.set_fill(color, 1).set_stroke(width=0)
    torso.next_to(head, DOWN, buff=0.05 * height)
    return VGroup(head, torso)


def gripper(color=BODY, scale=1.0):
    """Two fingers on a wrist, open."""
    wrist = Rectangle(width=0.18, height=0.5).set_fill(color, 1).set_stroke(width=0)
    palm = Rectangle(width=0.7, height=0.12).set_fill(color, 1).set_stroke(width=0)
    palm.next_to(wrist, DOWN, buff=0)
    fingers = VGroup(
        *[
            Rectangle(width=0.1, height=0.42).set_fill(color, 1).set_stroke(width=0)
            for _ in range(2)
        ]
    )
    fingers[0].next_to(palm, DOWN, buff=0).align_to(palm, LEFT)
    fingers[1].next_to(palm, DOWN, buff=0).align_to(palm, RIGHT)
    return VGroup(wrist, palm, fingers).scale(scale)


def cup(height=0.8, color=WHITE):
    """A mug in outline, seen from the side."""
    body = Polygon(
        [-0.3, 0.4, 0], [0.3, 0.4, 0], [0.26, -0.4, 0], [-0.26, -0.4, 0]
    ).set_stroke(color, 3)
    handle = Arc(start_angle=-PI / 2, angle=PI, radius=0.17).set_stroke(color, 3)
    handle.move_to(body.get_right() + RIGHT * 0.1)
    return VGroup(body, handle).set_height(height)


def quote_block(lines, font_size=34, color=WHITE, buff=0.22, t2c=None):
    """Lines of a quotation, one under the other; t2c colours phrases within them."""
    block = VGroup(*[Text(line, font_size=font_size).set_color(color) for line in lines])
    for text in block:
        for phrase, phrase_color in (t2c or {}).items():
            if phrase in text.text:
                text.set_color_by_text(phrase, phrase_color)
    return block.arrange(DOWN, buff=buff)


def inside(point, polygon):
    """Ray casting: is the 2D point inside the polygon's corners?"""
    x, y = point
    hit = False
    for (x0, y0), (x1, y1) in zip(polygon, polygon[1:] + polygon[:1]):
        if (y0 > y) != (y1 > y) and x < x0 + (y - y0) * (x1 - x0) / (y1 - y0):
            hit = not hit
    return hit


# ------------------------------------------------------------------------ clips


class intro(Narrated, InteractiveScene, Scene2D):
    def construct(self):

        ## In 1997, a computer called Deep Blue beat the world chess champion, Garry
        ## Kasparov.
        board = chess_board(side=0.6).move_to(LEFT * 2.6 + DOWN * 0.2)
        pieces = set_up_position(
            board,
            "Ke1 Qd1 Ra1 Rh1 Bc1 Bf1 Nb1 Nf3 Pa2 Pb2 Pc2 Pd2 Pe4 Pf2 Pg2 Ph2"
            " / Ke8 Qd8 Ra8 Rh8 Bc8 Bf8 Nc6 Ng8 Pa7 Pb7 Pc7 Pd7 Pe5 Pf7 Pg7 Ph7",
        )
        year = Text("1997", font_size=40).set_color(GREY_B).to_edge(UP, buff=0.5)
        machine_box = RoundedRectangle(width=2.6, height=1.3, corner_radius=0.18)
        machine_box.set_stroke(THINK, 2).set_fill(THINK, opacity=0.08)
        machine = VGroup(machine_box, Text("Deep Blue", font_size=34).set_color(THINK))
        machine.move_to(RIGHT * 3.9 + UP * 1.3)
        champion = VGroup(person(1.1), Text("Garry Kasparov", font_size=24))
        champion[1].next_to(champion[0], DOWN, buff=0.2)
        champion.move_to(RIGHT * 3.9 + DOWN * 1.4)
        self.play(FadeIn(year, shift=DOWN * 0.2), FadeIn(board[0], lag_ratio=0.01), FadeIn(board[1]))
        self.play(FadeIn(VGroup(*pieces.values()), lag_ratio=0.03), run_time=1.0)
        self.until("Deep Blue")
        self.play(FadeIn(machine, scale=0.9))
        self.until("Kasparov")
        self.playw(FadeIn(champion, shift=UP * 0.2), wait=0.3)

        ## It chose every move. But it never touched a piece. A member of the IBM team
        ## sat at the board and moved them for it.
        bishop = pieces["f1"]
        move = Arrow(
            board.square(5, 0).get_center(), board.square(1, 4).get_center(), buff=0.1
        ).set_color(THINK)
        link = DashedLine(machine.get_left(), move.get_center(), dash_length=0.1)
        link.set_stroke(THINK, 2, opacity=0.7)
        operator = VGroup(person(1.1), Text("IBM team member", font_size=24))
        operator[1].next_to(operator[0], DOWN, buff=0.2)
        operator.move_to(champion)
        self.play(ShowCreation(link), GrowArrow(move))
        self.until("never touched")
        self.play(FadeOut(champion, shift=RIGHT * 0.3), run_time=0.5)
        self.until("A member")
        self.play(FadeIn(operator, shift=LEFT * 0.3))
        self.until("moved them")
        lifted = bishop.copy().scale(1.25).shift(UP * 0.15)
        self.play(Transform(bishop, lifted), run_time=0.4)
        self.play(bishop.animate.move_to(board.square(1, 4)).scale(0.8), FadeOut(move), run_time=0.9)
        self.wait(0.3)

        ## That looks like a sensible split. The machine did the hard part, the thinking.
        ## The person did the easy part: seeing the board, and picking up a piece.
        # Each half gets a small picture: a move on a board, a gripper over a piece
        mini = chess_board(side=0.2)
        mini_move = Arrow(mini.square(4, 1).get_center(), mini.square(4, 3).get_center(), buff=0)
        mini_move.set_color(THINK)
        thinking_icon = VGroup(mini, mini_move)
        pawn = piece("P", True, 0.9)
        hand = gripper(BODY, 0.9).next_to(pawn, UP, buff=0.05)
        doing_icon = VGroup(hand, pawn).set_height(mini.get_height())
        thinking = VGroup(
            thinking_icon,
            Text("the thinking", font_size=44).set_color(THINK),
            Text("choosing the move", font_size=26).set_color(GREY_B),
        ).arrange(DOWN, buff=0.25)
        doing = VGroup(
            doing_icon,
            Text("the seeing and moving", font_size=44).set_color(BODY),
            Text("picking up the piece", font_size=26).set_color(GREY_B),
        ).arrange(DOWN, buff=0.25)
        halves = VGroup(thinking, doing).arrange(RIGHT, buff=1.6, aligned_edge=UP).shift(UP * 1.0)
        hard = card("hard", WHITE, font_size=36, width=2.2, height=0.85)
        easy = card("easy", GREY_C, font_size=36, width=2.2, height=0.85)
        easy[1].set_color(GREY_B)
        hard.next_to(thinking, DOWN, buff=0.6)
        easy.next_to(doing, DOWN, buff=0.6)
        self.play(
            FadeOut(VGroup(board, *pieces.values(), machine, link, operator, year)),
            run_time=0.6,
        )
        self.play(FadeIn(thinking, shift=UP * 0.2), FadeIn(doing, shift=UP * 0.2))
        self.until("the hard part")
        self.play(FadeIn(hard, shift=UP * 0.2))
        self.until("the easy part")
        self.play(FadeIn(easy, shift=UP * 0.2))
        self.until("and picking up")
        self.playw(Indicate(doing_icon, color=BODY, scale_factor=1.15), wait=0.3)

        ## Robotics taught the opposite lesson. For a machine, it is the other way round.
        for_machine = Text("for a machine", font_size=28).set_color(GREY_B)
        for_machine.next_to(VGroup(hard, easy), DOWN, buff=0.8)
        self.wait(0.4)
        self.until("For a machine")
        # Both labels dip below on their way across, one deeper, so they pass each other
        self.play(
            hard.animate(path_arc=0.6 * PI).move_to(easy.get_center()),
            easy.animate(path_arc=-0.3 * PI).move_to(hard.get_center()),
            run_time=1.2,
        )
        self.playw(FadeIn(for_machine, shift=UP * 0.2), wait=0.5)

        ## In 1988, the roboticist Hans Moravec wrote that it is comparatively easy to
        ## make computers exhibit adult level performance on intelligence tests or playing
        ## checkers,
        name = Text("Hans Moravec", font_size=40)
        book = Text("Mind Children, 1988", font_size=24).set_color(GREY_B)
        byline = VGroup(name, book).arrange(DOWN, buff=0.2).to_edge(UP, buff=0.6)
        first = quote_block(
            [
                "“it is comparatively easy to make computers exhibit",
                "adult level performance on intelligence tests",
                "or playing checkers,",
            ],
            font_size=32,
            t2c={"adult level performance on intelligence tests": THINK, "playing checkers": THINK},
        )
        second = quote_block(
            [
                "and difficult or impossible to give them",
                "the skills of a one-year-old",
                "when it comes to perception and mobility.”",
            ],
            font_size=32,
            t2c={"the skills of a one-year-old": BODY, "perception and mobility": BODY},
        )
        VGroup(first, second).arrange(DOWN, buff=0.5).next_to(byline, DOWN, buff=0.55)
        self.play(FadeOut(VGroup(halves, hard, easy, for_machine)), run_time=0.6)
        self.play(FadeIn(name, shift=UP * 0.2), FadeIn(book, shift=UP * 0.2))
        self.until("it is comparatively easy")
        self.play(FadeIn(first[0], shift=UP * 0.2))
        self.until("adult level")
        self.play(FadeIn(first[1], shift=UP * 0.2))
        self.until("or playing checkers")
        self.playw(FadeIn(first[2], shift=UP * 0.2), wait=0.2)

        ## and difficult or impossible to give them the skills of a one-year-old when it
        ## comes to perception and mobility.
        self.play(FadeIn(second[0], shift=UP * 0.2))
        self.until("the skills of")
        self.play(FadeIn(second[1], shift=UP * 0.2))
        self.until("when it comes")
        self.playw(FadeIn(second[2], shift=UP * 0.2), wait=0.3)

        ## It became known as Moravec's paradox.
        title = Text("Moravec's Paradox", font_size=84)
        subtitle = Text("why chess was the easy part", font_size=32).set_color(GREY_B)
        subtitle.next_to(title, DOWN, buff=0.5)
        self.play(FadeOut(VGroup(byline, first, second)), run_time=0.6)
        self.play(Write(title), run_time=1.5)
        self.playw(FadeIn(subtitle, shift=UP * 0.2), wait=0.6)


class two_lists(Narrated, InteractiveScene, Scene2D):
    def construct(self):
        timeline = NumberLine(
            (1940, 2030, 10),
            width=12,
            include_numbers=True,
            decimal_number_config=dict(num_decimal_places=0, group_with_commas=False, font_size=20),
        ).set_color(GREY_B)
        timeline.to_edge(DOWN, buff=0.7)

        ## Make two lists. On the first, things people find hard: arithmetic, logic,
        ## calculus, chess.
        hard_title = Text("hard for people", font_size=38).set_color(THINK)
        hard_items = ["arithmetic", "logic", "calculus", "chess"]
        hard_cards = VGroup(*[card(t, THINK, font_size=28, width=3.0, height=0.62) for t in hard_items]).arrange(DOWN, buff=0.18)
        hard_side = VGroup(hard_title, hard_cards).arrange(DOWN, buff=0.35)
        hard_side.move_to(LEFT * 3.6 + UP * 1.45)
        self.play(FadeIn(hard_title, shift=UP * 0.2))
        for c, word in zip(hard_cards, hard_items):
            self.until(word)
            self.play(FadeIn(c, shift=RIGHT * 0.2), run_time=0.4)
        self.wait(0.3)

        ## On the second, things nobody even thinks of as a skill: recognising a face,
        ## picking up a cup, folding a shirt.
        easy_title = Text("easy for people", font_size=38).set_color(BODY)
        easy_items = ["recognising a face", "picking up a cup", "folding a shirt"]
        easy_cards = VGroup(*[card(t, BODY, font_size=28, width=3.8, height=0.62) for t in easy_items]).arrange(DOWN, buff=0.18)
        easy_side = VGroup(easy_title, easy_cards).arrange(DOWN, buff=0.35)
        easy_side.move_to(RIGHT * 3.4).align_to(hard_side, UP)
        self.play(FadeIn(easy_title, shift=UP * 0.2))
        for c, word in zip(easy_cards, easy_items):
            self.until(word)
            self.play(FadeIn(c, shift=LEFT * 0.2), run_time=0.4)
        self.wait(0.3)

        ## Computers took the first list early. Arithmetic in the 1940s. Proofs in logic
        ## in the 1950s. Freshman calculus by 1961. The world chess champion in 1997.
        self.play(ShowCreation(timeline), run_time=1.0)

        def pin(c, year, height, side, color):
            """Move card c down onto the timeline at `year`, as a smaller tag on a stem."""
            spot = timeline.n2p(year)
            stem = Line(spot, spot + UP * height).set_stroke(color, 2)
            dot = Dot(spot, radius=0.07).set_color(color)
            tag = card(c[1].text, color, font_size=20, height=0.46)
            tag.next_to(stem.get_end(), side, buff=0.08)
            return c.animate.become(tag), ShowCreation(stem), FadeIn(dot, scale=0.5)

        # Close years take turns above and below, and to the left or right of their stems
        done = [(1945, "Arithmetic", 1.6, RIGHT), (1956, "Proofs in logic", 0.8, LEFT),
                (1961, "Freshman calculus", 1.6, RIGHT), (1997, "The world chess", 1.6, RIGHT)]
        for c, (year, cue, height, side) in zip(hard_cards, done):
            self.until(cue)
            self.play(*pin(c, year, height, side, THINK), run_time=0.7)
        self.wait(0.3)

        ## The second list took far longer. Computers came close to people at recognising
        ## faces only around 2014. Picking things up, or folding a shirt, in a home the
        ## robot has never seen, is still a research problem.
        today = timeline.n2p(2026)
        now_mark = VGroup(
            Line(today + DOWN * 0.15, today + UP * 1.8).set_stroke(GREY_A, 1.5),
            Text("today", font_size=20).set_color(GREY_A),
        )
        now_mark[1].next_to(now_mark[0], UP, buff=0.1)
        self.play(FadeOut(hard_title), FadeIn(now_mark), run_time=0.6)
        self.until("recognising faces")
        self.play(*pin(easy_cards[0], 2014, 0.85, LEFT, BODY), run_time=0.8)
        self.until("Picking things up")
        waiting = VGroup(easy_cards[1], easy_cards[2])
        self.play(waiting.animate.next_to(easy_title, DOWN, buff=0.35), run_time=0.6)
        still = VGroup(
            DashedVMobject(SurroundingRectangle(waiting, buff=0.15, stroke_color=BODY), num_dashes=50),
            Text("still open", font_size=22).set_color(BODY),
        )
        still[1].next_to(still[0], DOWN, buff=0.15)
        self.until("still a research")
        self.playw(ShowCreation(still[0]), FadeIn(still[1], shift=UP * 0.2), wait=1)


class cart(Narrated, InteractiveScene, Scene2D):
    def construct(self):
        ## Moravec knew this first-hand. At Stanford in the 1970s, he worked on a robot
        ## called the Cart.
        room = Rectangle(width=9.0, height=5.4).set_stroke(GREY_B, 2)
        room.move_to(LEFT * 1.6 + DOWN * 0.35)
        chairs = VGroup()
        for x, y, turn in [(-4.6, 0.9, 0.2), (-2.0, -2.3, -0.4), (-1.6, 1.4, 0.6), (0.3, -0.7, 0.1),
                           (0.8, 1.75, -0.3), (1.9, -1.4, 0.8), (-3.0, 0.2, 0.0), (2.35, 0.3, -0.6), (-4.4, -0.6, 0.4)]:
            seat = Square(side_length=0.48).set_stroke(GREY_A, 1.5).set_fill(GREY_E, 1)
            back = Rectangle(width=0.48, height=0.1).set_fill(GREY_A, 1).set_stroke(width=0)
            back.next_to(seat, UP, buff=0)
            chairs.add(VGroup(seat, back).rotate(turn).move_to([x, y, 0]))
        start = room.get_left() + RIGHT * 0.7 + DOWN * 1.6
        goal = np.array([2.2, 1.75, 0])
        robot = VGroup(
            RoundedRectangle(width=0.7, height=0.46, corner_radius=0.08).set_stroke(BODY, 2).set_fill(BLACK, 1),
            Dot(radius=0.07).set_color(BODY),
        ).move_to(start)
        flag = VGroup(Text("×", font_size=40).set_color(GREY_A)).move_to(goal)
        label = VGroup(
            Text("the Stanford Cart", font_size=32).set_color(BODY),
            Text("Moravec's PhD work, Stanford", font_size=22).set_color(GREY_B),
        ).arrange(DOWN, buff=0.15, aligned_edge=LEFT)
        label.to_corner(UR, buff=0.5)
        self.play(ShowCreation(room), FadeIn(chairs, lag_ratio=0.1), run_time=1.5)
        self.until("called the Cart")
        self.playw(FadeIn(robot, scale=0.7), FadeIn(flag), FadeIn(label, shift=LEFT * 0.2), wait=0.3)

        ## In 1979 it crossed a cluttered room with no one steering. It rolled about a
        ## metre, then stopped for ten to fifteen minutes to take pictures and work out
        ## its next move.
        # Waypoints that thread between the chairs, then smoothed into one path
        route = [start] + [np.array([x, y, 0]) for x, y in
                           [(-4.3, -1.75), (-2.85, -1.05), (-1.45, -0.65), (-0.65, 0.55), (0.45, 0.6), (1.45, 1.0)]] + [goal]
        path = VMobject().set_points_smoothly(route)
        hops = 20  # about a metre each, about a quarter of an hour apart
        stops = [path.point_from_proportion(k / hops) for k in range(hops + 1)]
        plan = DashedVMobject(path.copy().set_stroke(GREY_B, 1.5, opacity=0.6), num_dashes=60)
        hours = DecimalNumber(0, num_decimal_places=1, font_size=40, edge_to_fix=RIGHT).set_color(BODY)
        hours_label = Text("hours", font_size=24).set_color(GREY_B)
        clock = VGroup(hours, hours_label).arrange(RIGHT, buff=0.15, aligned_edge=DOWN)
        clock.next_to(label, DOWN, buff=0.6, aligned_edge=LEFT)

        def snapshot():
            # The camera on top takes its pictures
            ring = Circle(radius=0.12).move_to(robot[1]).set_stroke(WHITE, 3)
            return FadeOut(ring.copy(), scale=4)

        self.until("crossed a cluttered")
        self.play(ShowCreation(plan), FadeIn(clock), run_time=1.2)
        self.until("It rolled")
        self.play(robot.animate.move_to(stops[1]), run_time=0.8)
        self.until("then stopped")
        self.play(snapshot(), ChangeDecimalToValue(hours, 0.25), run_time=1.6)
        self.until("work out")
        self.play(robot.animate.move_to(stops[2]), run_time=0.6)
        self.play(snapshot(), ChangeDecimalToValue(hours, 0.5), run_time=1.0)
        self.wait(0.2)

        ## The whole trip, across one room, took about five hours.
        per_hop = max((self.voice() - 0.6) / (hops - 2), 0.12)
        for k in range(3, hops + 1):
            self.play(
                robot.animate.move_to(stops[k]),
                ChangeDecimalToValue(hours, 0.25 * k),
                run_time=per_hop,
                rate_func=smooth,
            )
        self.playw(FlashAround(clock, color=BODY), wait=0.5)

        ## That same year, a program beat the reigning world backgammon champion.
        scene = VGroup(room, chairs, robot, flag, plan)
        self.play(
            scene.animate.scale(0.55).to_edge(LEFT, buff=0.6).shift(DOWN * 0.4),
            FadeOut(label),
            clock.animate.scale(0.8).move_to(LEFT * 4.2 + UP * 2.2),
            run_time=0.8,
        )
        cart_tag = Text("1979: the Cart crosses a room", font_size=24).set_color(BODY)
        cart_tag.next_to(scene, UP, buff=0.3)

        # A backgammon board: 24 long triangles, a bar down the middle
        frame = Rectangle(width=5.4, height=3.6).set_stroke(GREY_B, 2)
        points = VGroup()
        for half in (-1, 1):
            for k in range(6):
                for top in (True, False):
                    x = frame.get_center()[0] + half * (0.25 + 0.42 * k + 0.21)
                    base_y = frame.get_top()[1] if top else frame.get_bottom()[1]
                    tip_y = base_y - 1.45 if top else base_y + 1.45
                    tri = Polygon([x - 0.2, base_y, 0], [x + 0.2, base_y, 0], [x, tip_y, 0])
                    shade = THINK if (k + top) % 2 else GREY_D
                    points.add(tri.set_stroke(width=0).set_fill(shade, opacity=0.6 if shade == THINK else 1))
        bar = Rectangle(width=0.1, height=3.6).set_fill(GREY_B, 1).set_stroke(width=0)
        gammon = VGroup(frame, points, bar).move_to(RIGHT * 3.2 + DOWN * 0.4)
        game_tag = Text("1979: a program beats the world champion", font_size=24).set_color(THINK)
        game_tag.next_to(gammon, UP, buff=0.3)
        self.play(FadeIn(cart_tag, shift=UP * 0.2))
        self.until("a program")
        self.play(FadeIn(gammon, lag_ratio=0.02), run_time=0.8)
        self.until("backgammon champion")
        self.playw(FadeIn(game_tag, shift=UP * 0.2), wait=1)


class evolution(Narrated, InteractiveScene, Scene2D):
    def construct(self):
        ## Moravec's explanation was evolution.
        word = Text("evolution", font_size=60).set_color(BODY)
        self.playw(FadeIn(word, scale=0.9), wait=0.3)

        ## Encoded in the large, highly evolved sensory and motor portions of the human
        ## brain, he wrote, is a billion years of experience about the nature of the
        ## world and how to survive in it.
        first = quote_block(
            [
                "“Encoded in the large, highly evolved sensory and motor",
                "portions of the human brain is a billion years of experience",
                "about the nature of the world and how to survive in it.”",
            ],
            font_size=30,
            t2c={"a billion years of experience": BODY},
        )
        first.move_to(UP * 1.2)
        self.play(word.animate.scale(0.6).to_edge(UP, buff=0.4).set_opacity(0.6))
        for line, cue in zip(first, ["Encoded", "brain", "about the nature"]):
            self.until(cue)
            self.play(FadeIn(line, shift=UP * 0.2), run_time=0.8)
        self.wait(0.3)

        ## Abstract thought, though, is a new trick, perhaps less than a hundred thousand
        ## years old.
        second = quote_block(
            ["“Abstract thought, though, is a new trick,", "perhaps less than 100 thousand years old.”"],
            font_size=30,
            t2c={"a new trick": THINK},
        )
        second.next_to(first, DOWN, buff=0.7)
        self.play(FadeIn(second[0], shift=UP * 0.2))
        self.until("perhaps")
        self.playw(FadeIn(second[1], shift=UP * 0.2), wait=0.5)

        ## Animals have been seeing and moving for more than five hundred million years.
        ## Lay that time along a hundred-metre track.
        # Distance before the finish, in metres, for something that began `years` ago
        def metres(years):
            return 100 * years / 530e6

        x0, x1, y = -6.0, 6.0, -0.6
        width = x1 - x0
        view = ValueTracker(2.0)  # log10 of the metres of track in view

        def at(d):
            return x1 - width * d / 10 ** view.get_value()

        def at_clamped(d):
            # Labels far off screen wait just past the edge: sent millions of units away,
            # their points (stored as 32-bit floats) would come back garbled
            return max(at(d), x0 - 3)

        def seen(d, near=0.6):
            """1 while d is comfortably on screen, fading to 0 near either end."""
            span = x1 - at(d)
            return float(np.clip((span - near) / 0.6, 0, 1) * np.clip((width + 0.05 - span) / 0.4, 0, 1))

        track = Line([x0, y, 0], [x1, y, 0]).set_stroke(BODY, 10)
        start_label = VGroup(
            Text("first animals with eyes", font_size=22),
            Text("about 530 million years ago", font_size=18).set_color(GREY_B),
        ).arrange(DOWN, buff=0.1, aligned_edge=LEFT)
        start_label.next_to(track.get_start(), UP, buff=0.35, aligned_edge=LEFT)
        finish = Line([x1, y - 0.35, 0], [x1, y + 0.35, 0]).set_stroke(WHITE, 3)
        finish_label = Text("today", font_size=22).next_to(finish, UP, buff=0.15)

        ticks = VGroup()
        for d, text in [(10, "10 m"), (1, "1 m"), (0.1, "10 cm"), (0.01, "1 cm"), (0.001, "1 mm"), (0.0001, "0.1 mm")]:
            tick = VGroup(
                Line(UP * 0.18, DOWN * 0.18).set_stroke(WHITE, 2),
                Text(text, font_size=18).set_color(GREY_A),
            )
            tick[1].next_to(tick[0], DOWN, buff=0.15)
            tick.d = d

            def place_tick(m):
                m.move_to([at_clamped(m.d), y + 0.18, 0], aligned_edge=UP)
                m.set_opacity(seen(m.d))

            tick.add_updater(place_tick)
            ticks.add(tick)

        def event(name, years, color):
            d = metres(years)
            mark = VGroup(
                Line(DOWN * 0.25, UP * 0.55).set_stroke(color, 2),
                Text(name, font_size=22).set_color(color),
            )
            mark[1].next_to(mark[0], UP, buff=0.1)
            mark.d = d

            def place(m):
                m.move_to([at_clamped(m.d), y - 0.25, 0], aligned_edge=DOWN)
                m.set_opacity(seen(m.d, near=0.3))

            mark.add_updater(place)
            return mark

        def stretch(years, color):
            """The stretch of track from `years` ago to today, as a band on the track."""
            d = metres(years)
            return always_redraw(
                lambda: Line([max(at(d), x0), y, 0], [x1, y, 0]).set_stroke(color, 10)
            )

        def view_label(text):
            return Text(text, font_size=26).set_color(GREY_A).to_edge(UP, buff=0.6)

        mammals = event("first mammals", 210e6, GREY_A)
        readout = view_label("the whole track: 100 m = 530 million years")
        self.play(FadeOut(VGroup(word, first, second)), run_time=0.6)
        self.play(ShowCreation(track), FadeIn(start_label), run_time=1.5)
        self.until("Lay that time")
        self.add(ticks)
        self.play(FadeIn(finish), FadeIn(finish_label), FadeIn(mammals), FadeIn(readout), run_time=0.8)
        self.wait(0.5)

        ## Our species shows up in the last six centimetres. All of writing fits in the
        ## last millimetre. Calculus, about the width of a hair.
        species = event("our species", 300e3, WHITE)
        writing = stretch(5200, THINK)
        writing_label = event("writing", 5200, THINK)
        calculus = stretch(360, "#FFE2C8")
        calculus_label = event("calculus", 360, "#FFE2C8")

        self.add(species)
        new = view_label("in view: the last 10 cm, about 530,000 years")
        self.play(
            view.animate.set_value(-1.0),
            FadeOut(start_label),
            FadeTransform(readout, new),
            run_time=max(self.time_to("All of writing") - 0.2, 1.5),
        )
        readout = new
        self.add(writing, writing_label)
        self.bring_to_front(finish, finish_label)
        new = view_label("in view: the last 1.5 mm, about 8,000 years")
        self.play(
            view.animate.set_value(np.log10(0.0015)),
            FadeTransform(readout, new),
            run_time=max(self.time_to("Calculus") - 0.2, 1.5),
        )
        readout = new
        self.add(calculus, calculus_label)
        self.bring_to_front(finish, finish_label)
        new = view_label("in view: the last 0.3 mm, about 1,600 years")
        self.play(view.animate.set_value(np.log10(0.0003)), FadeTransform(readout, new), run_time=1.3)
        readout = new
        self.until("width of a hair")
        # A human hair, about 0.07 mm across, laid across the track at the same scale
        def hair_now():
            w = max(width * 0.00007 / 10 ** view.get_value(), 0.002)
            band = Rectangle(width=w, height=2.6).set_stroke(GREY_A, 1, opacity=0.6)
            return band.set_fill(GREY_A, opacity=0.18).move_to([x1 - w / 2, y - 0.2, 0])

        hair = always_redraw(hair_now)
        hair_label = Text("a human hair, about 0.07 mm", font_size=20).set_color(GREY_A)
        hair_label.next_to(hair_now(), DOWN, buff=0.15)
        self.playw(FadeIn(hair), FadeIn(hair_label, shift=DOWN * 0.2), wait=0.5)

        ## We are all, Moravec wrote, prodigious olympians in perceptual and motor areas,
        ## so good that we make the difficult look easy.
        quote = quote_block(
            ["“We are all prodigious olympians in perceptual and motor areas,", "so good that we make the difficult look easy.”"],
            font_size=30,
            t2c={"prodigious olympians in perceptual and motor areas": BODY},
        )
        quote.move_to(UP * 2.3)
        self.play(view.animate.set_value(2.0), FadeOut(VGroup(hair_label, readout), time_span=(0, 0.5)), run_time=2.0)
        self.remove(hair)
        self.play(
            track.animate.set_stroke(width=16),
            FadeIn(quote[0], shift=UP * 0.2),
        )
        self.until("so good")
        self.playw(FadeIn(quote[1], shift=UP * 0.2), wait=1)


class iceberg(Narrated, InteractiveScene, Scene2D):
    def construct(self):
        water_y = 1.3
        shape = [(-0.15, 2.9), (0.45, 2.45), (0.85, 1.85), (1.25, 1.3), (2.7, 0.6), (4.1, -0.4),
                 (4.5, -1.6), (3.7, -2.9), (1.9, -3.6), (-0.6, -3.75), (-2.9, -3.2), (-4.3, -2.0),
                 (-4.4, -0.6), (-3.1, 0.5), (-1.5, 1.1), (-0.95, 1.7), (-0.6, 2.3)]
        step = 0.2
        tip, deep = VGroup(), VGroup()
        for x in np.arange(-4.6, 4.7, step):
            for y in np.arange(-3.9, 3.0, step):
                if inside((x, y), shape):
                    cell = Square(side_length=step * 0.82).set_stroke(width=0).move_to([x, y, 0])
                    (tip if y > water_y else deep).add(cell)
        tip.set_fill(THINK, opacity=0.85)
        for cell in deep:
            cell.set_fill(BODY, opacity=0.18 + 0.2 * np.random.random())
        water = Rectangle(width=FRAME_WIDTH + 1, height=water_y + FRAME_HEIGHT / 2 + 0.5)
        water.set_stroke(width=0).set_fill("#0A1E26", opacity=1)
        water.move_to([0, water_y, 0], aligned_edge=UP)
        surface = Line([-FRAME_WIDTH / 2, water_y, 0], [FRAME_WIDTH / 2, water_y, 0]).set_stroke(GREY_B, 2)
        berg = VGroup(tip, deep).shift(RIGHT * 1.2)

        ## That is also why the paradox took people by surprise. As Marvin Minsky put it,
        ## in general, we're least aware of what our minds do best.
        minsky = quote_block(["“In general, we're least aware", "of what our minds do best.”"], font_size=40)
        credit = Text("Marvin Minsky, The Society of Mind, 1986", font_size=22).set_color(GREY_B)
        credit.next_to(minsky, DOWN, buff=0.4)
        VGroup(minsky, credit).move_to(DOWN * 1.4)
        self.play(FadeIn(water), ShowCreation(surface), run_time=0.8)
        self.play(FadeIn(tip, lag_ratio=0.02), run_time=1.0)
        self.until("Marvin Minsky")
        self.play(FadeIn(credit, shift=UP * 0.2))
        self.until("in general")
        self.play(FadeIn(minsky[0], shift=UP * 0.2))
        self.until("of what our minds")
        self.playw(FadeIn(minsky[1], shift=UP * 0.2), wait=0.5)

        ## Reasoning is the part we notice. It is slow and takes effort, so it felt like
        ## the heart of intelligence. But it is only the tip of the iceberg.
        noticed = Text("noticed", font_size=22).set_color(GREY_B)
        noticed.move_to([-5.6, water_y + 0.35, 0])
        unnoticed = Text("not noticed", font_size=22).set_color(GREY_B)
        unnoticed.move_to([-5.4, water_y - 0.35, 0])
        tip_label = VGroup(
            Text("reasoning", font_size=34).set_color(THINK),
            Text("chess · maths · logic", font_size=22).set_color(THINK),
        ).arrange(DOWN, buff=0.12, aligned_edge=LEFT)
        tip_label.move_to([3.6, 2.4, 0], aligned_edge=LEFT)
        self.play(FadeOut(VGroup(minsky, credit)), run_time=0.5)
        effort = Text("slow · effortful · conscious", font_size=20).set_color(GREY_A)
        effort.next_to(tip_label, DOWN, buff=0.2, aligned_edge=LEFT)
        # The hidden part, built now but kept faint until the next line reveals it
        full = [cell.get_fill_opacity() for cell in deep]
        deep.set_fill(opacity=0.05)
        self.play(FadeIn(noticed), FadeIn(unnoticed), FadeIn(tip_label, shift=LEFT * 0.2), run_time=0.8)
        self.until("It is slow")
        self.play(FadeIn(effort, shift=UP * 0.2), run_time=0.6)
        self.until("only the tip")
        self.playw(Indicate(tip, color=THINK, scale_factor=1.05), FadeIn(deep, lag_ratio=0.001), run_time=1.2, wait=0.3)

        ## Below the waterline is everything we never notice ourselves doing: turning
        ## light into objects, keeping our balance, tightening our grip on a glass before
        ## it slips.
        skills = [
            ("turning light into objects", [-1.3, 0.2]),
            ("keeping our balance", [2.4, -0.9]),
            ("tightening a grip", [-0.3, -2.4]),
        ]
        labels = VGroup(*[Text(t, font_size=28).move_to([x + 1.2, y, 0]) for t, (x, y) in skills])
        others = VGroup(
            *[
                Text(t, font_size=20).set_color(GREY_A).move_to([x + 1.2, y, 0])
                for t, (x, y) in [("reaching", (-2.6, -1.3)), ("walking", (2.9, 0.3)), ("faces", (0.2, -1.2)),
                                  ("depth", (-2.2, -2.5)), ("catching", (2.8, -2.4)), ("hearing words", (-0.6, 0.9))]
            ]
        )
        self.play(
            LaggedStart(*[cell.animate.set_fill(opacity=o) for cell, o in zip(deep, full)], lag_ratio=0.002),
            run_time=max(0.3 * self.voice(), 1.5),
        )
        for label, cue in zip(labels, ["turning light", "keeping our", "tightening"]):
            self.until(cue)
            self.play(FadeIn(label, shift=UP * 0.2), run_time=0.6)
        self.playw(FadeIn(others, lag_ratio=0.1), run_time=1.0, wait=0.3)

        ## Early AI started at the tip, because that was the part people could see, and
        ## write down as rules.
        rules = VGroup(
            *[
                card(t, THINK, font_size=18).scale(0.9)
                for t in ["if check, move the king", "a rook is worth five pawns", "modus ponens"]
            ]
        ).arrange(DOWN, buff=0.12)
        rules.move_to([-3.6, 2.6, 0])
        spot = SurroundingRectangle(tip, buff=0.15).set_stroke(THINK, 2)
        self.play(ShowCreation(spot), deep.animate.set_opacity(0.08), labels.animate.set_opacity(0.4), others.animate.set_opacity(0.3))
        self.until("write down")
        self.playw(FadeIn(rules, shift=RIGHT * 0.2, lag_ratio=0.2), wait=1)


class kitchen(Narrated, InteractiveScene, Scene2D):
    def construct(self):
        ## Look at what each problem gives a machine to work with. Chess: sixty-four
        ## squares, every piece in plain view, rules that fit on a page.
        board = chess_board(side=0.42).move_to(LEFT * 3.7 + UP * 0.6)
        pieces = set_up_position(
            board,
            "Kg1 Qd1 Ra1 Rf1 Bc1 Bb3 Nc3 Nf3 Pa2 Pb2 Pc2 Pd3 Pe4 Pf2 Pg2 Ph2"
            " / Kg8 Qd8 Ra8 Rf8 Bc8 Be7 Nc6 Nf6 Pa6 Pb5 Pc7 Pd6 Pe5 Pf7 Pg7 Ph7",
        )
        chess_title = Text("chess", font_size=34).set_color(THINK).next_to(board, UP, buff=0.35)
        facts = VGroup(
            *[
                Text(t, font_size=22).set_color(GREY_A)
                for t in ["64 squares", "every piece in view", "rules fit on a page", "the board waits"]
            ]
        ).arrange(DOWN, buff=0.16, aligned_edge=LEFT)
        facts.next_to(board, DOWN, buff=0.4)
        self.play(FadeIn(chess_title, shift=UP * 0.2), FadeIn(board), FadeIn(VGroup(*pieces.values()), lag_ratio=0.02))
        for fact, cue in zip(facts, ["sixty-four", "every piece", "rules that fit"]):
            self.until(cue)
            self.play(FadeIn(fact, shift=UP * 0.2), run_time=0.5)
        self.wait(0.3)

        ## And the board waits for you while you think.
        self.playw(FadeIn(facts[3], shift=UP * 0.2), wait=0.5)

        ## A kitchen: a camera sending over six million numbers, thirty times a second.
        ## Not one of them says cup.
        cols, rows, side = 64, 40, 0.085
        xs = np.linspace(0, 1, cols)
        ys = np.linspace(0, 1, rows)
        rng = np.random.default_rng(5)
        pixels = VGroup()
        for j, v in enumerate(ys[::-1]):
            for i, u in enumerate(xs):
                shade = 0.32 + 0.25 * u  # light from the window on the right
                if v < 0.38:
                    shade = 0.22 + 0.1 * u  # the table
                cx, cy = 0.45, 0.52  # the mug
                if abs(u - cx) < 0.09 and 0.38 <= v < 0.62:
                    shade = 0.78 - 0.4 * abs(u - cx) / 0.09
                if abs(np.hypot((u - 0.56) / 0.04, (v - 0.52) / 0.07) - 1) < 0.35:
                    shade = 0.7  # the handle
                if abs(u - 0.75) < 0.07 and 0.38 <= v < 0.5:
                    shade = 0.45  # a box behind it
                shade = float(np.clip(shade + rng.normal(0, 0.035), 0, 1))
                px = Square(side_length=side).set_stroke(width=0).set_fill(interpolate_color(BLACK, WHITE, shade), 1)
                px.shade = shade
                pixels.add(px)
        pixels.arrange_in_grid(rows, cols, buff=0)
        pixels.move_to(RIGHT * 3.2 + UP * 0.9)
        kitchen_title = Text("a kitchen", font_size=34).set_color(BODY).next_to(pixels, UP, buff=0.35)
        kitchen_title.align_to(chess_title, UP)
        # A small patch of the picture, blown up, with the numbers the camera sends
        patch = [(r, c) for r in range(16, 20) for c in range(26, 31)]
        patch_box = SurroundingRectangle(
            VGroup(*[pixels[r * cols + c] for r, c in patch]), buff=0
        ).set_stroke(BODY, 2)
        zoomed = VGroup()
        for r, c in patch:
            value = int(255 * pixels[r * cols + c].shade)
            cell = Square(side_length=0.5).set_stroke(GREY_D, 1).set_fill(pixels[r * cols + c].get_fill_color(), 1)
            number = Text(str(value), font_size=16).set_color(BLACK if value > 130 else WHITE)
            zoomed.add(VGroup(cell, number))
        zoomed.arrange_in_grid(4, 5, buff=0)
        for cell in zoomed:
            cell[1].move_to(cell[0])
        zoomed.next_to(pixels, DOWN, buff=0.45).shift(LEFT * 0.6)
        guides = VGroup(
            Line(patch_box.get_corner(DL), zoomed.get_corner(UL)),
            Line(patch_box.get_corner(DR), zoomed.get_corner(UR)),
        ).set_stroke(BODY, 1, opacity=0.6)
        count = VGroup(
            Text("1920 × 1080 × 3", font_size=20).set_color(GREY_A),
            Text("= 6,220,800 numbers", font_size=20).set_color(BODY),
            Text("30 times a second", font_size=20).set_color(GREY_A),
        ).arrange(DOWN, buff=0.12, aligned_edge=LEFT)
        count.next_to(zoomed, RIGHT, buff=0.35)
        self.play(FadeIn(kitchen_title, shift=UP * 0.2), FadeIn(pixels, lag_ratio=0.0005), run_time=1.2)
        self.until("over six million")
        self.play(ShowCreation(patch_box), ShowCreation(guides), FadeIn(zoomed, lag_ratio=0.05), run_time=1.0)
        self.play(FadeIn(count[:2], shift=UP * 0.2), run_time=0.6)
        self.until("thirty times")
        self.play(FadeIn(count[2], shift=UP * 0.2), run_time=0.5)
        no_cup = Text("“cup”?", font_size=30).set_color(GREY_A)
        no_cup.move_to(pixels.get_center() + LEFT * 2.0 + UP * 0.6)
        self.until("Not one")
        self.playw(FadeIn(no_cup, scale=0.8), *[Indicate(c[1], color=BODY, scale_factor=1.1) for c in zoomed], wait=0.3)

        ## Things hide behind other things. Nothing is labelled. Nothing waits. And a
        ## mistake is not a lost game. It is a broken glass.
        troubles = VGroup(
            *[
                Text(t, font_size=22).set_color(GREY_A)
                for t in ["things hide behind things", "nothing is labelled", "nothing waits"]
            ]
        ).arrange(DOWN, buff=0.16, aligned_edge=LEFT)
        troubles.next_to(pixels, DOWN, buff=0.4).align_to(pixels, LEFT)
        lost = Text("a mistake: a lost game", font_size=22).set_color(THINK)
        lost.next_to(facts, DOWN, buff=0.16, aligned_edge=LEFT)
        broken = Text("a mistake: a broken glass", font_size=22).set_color(BODY)
        broken.next_to(troubles, DOWN, buff=0.16, aligned_edge=LEFT)
        self.play(FadeOut(VGroup(patch_box, guides, zoomed, count)), run_time=0.5)
        for t, cue in zip(troubles, ["Things hide", "Nothing is labelled", "Nothing waits"]):
            self.until(cue)
            self.play(FadeIn(t, shift=UP * 0.2), run_time=0.5)
        # A glass on the edge of a table: it tips, falls and breaks
        table = Line(LEFT * 0.8, RIGHT * 0.8).set_stroke(GREY_B, 3).move_to(RIGHT * 5.3 + DOWN * 2.0)
        floor = Line(LEFT * 1.3, RIGHT * 1.3).set_stroke(GREY_D, 2).move_to(RIGHT * 5.5 + DOWN * 3.4)
        glass = Polygon([-0.2, 0.35, 0], [0.2, 0.35, 0], [0.15, -0.35, 0], [-0.15, -0.35, 0])
        glass.set_stroke(WHITE, 2.5).set_fill(BODY, opacity=0.15)
        glass.next_to(table.get_right(), UP, buff=0).shift(LEFT * 0.25)
        self.until("And a mistake")
        self.play(FadeIn(VGroup(table, floor, glass)), FadeIn(lost, shift=UP * 0.2), run_time=0.6)
        self.until("It is a broken")
        self.play(FadeIn(broken, shift=UP * 0.2), Rotate(glass, -PI / 2, about_point=glass.get_corner(DR)), run_time=0.4, rate_func=rush_into)
        self.play(glass.animate.move_to(floor.get_center() + UP * 0.2 + RIGHT * 0.4), run_time=0.3, rate_func=rush_into)
        shards = VGroup(
            *[
                Line(ORIGIN, 0.18 * RIGHT).rotate(TAU * np.random.random()).move_to(glass.get_center())
                for _ in range(14)
            ]
        ).set_stroke(WHITE, 2)
        self.remove(glass)
        self.playw(
            *[
                s.animate.shift(np.array([np.random.uniform(-0.9, 0.7), np.random.uniform(0, 0.45), 0])).rotate(PI)
                for s in shards
            ],
            run_time=0.6,
            rate_func=rush_from,
            wait=1,
        )


class brooks(Narrated, InteractiveScene, Scene2D):
    def construct(self):
        ## In 1990, Rodney Brooks at MIT argued that AI should start from that hard part,
        ## in a paper called Elephants Don't Play Chess.
        title = Text("Elephants Don't Play Chess", font_size=60)
        byline = Text("Rodney Brooks, MIT, 1990", font_size=28).set_color(GREY_B)
        byline.next_to(title, DOWN, buff=0.4)
        self.wait(0.2)
        self.until("Rodney Brooks")
        self.play(FadeIn(byline, shift=UP * 0.2))
        self.until("Elephants")
        self.playw(Write(title), run_time=1.5, wait=0.5)

        ## Robots like the Cart worked in a chain: sense the world, build a model of it,
        ## plan, and only then act. By the time they moved, the world had moved too.
        steps = VGroup(*[card(t, GREY_A, font_size=26, width=1.9, height=0.8) for t in ["sense", "model", "plan", "act"]])
        steps.arrange(RIGHT, buff=0.7).move_to(DOWN * 0.3)
        arrows = VGroup(
            *[Arrow(a.get_right(), b.get_left(), buff=0.1) for a, b in zip(steps, steps[1:])]
        ).set_color(GREY_B)
        chain_title = Text("the classical robot", font_size=28).set_color(GREY_B)
        chain_title.next_to(steps, UP, buff=1.3)
        # The world it is looking at: a person walking by
        walker = Dot(radius=0.14).set_color(BODY).move_to(steps[0].get_top() + UP * 0.75 + LEFT * 0.2)
        seen_at = walker.copy().set_fill(opacity=0).set_stroke(BODY, 2, opacity=0.6)
        self.play(FadeOut(VGroup(title, byline)), run_time=0.6)
        self.play(FadeIn(chain_title), FadeIn(walker))
        self.add(seen_at)
        # The step being worked on is lit; the others wait
        for k, cue in enumerate(["sense the world", "build a model", "plan", "and only then act"]):
            self.until(cue)
            steps[k][0].set_fill(GREY_A, opacity=0.45)
            anims = [FadeIn(steps[k], shift=RIGHT * 0.2), walker.animate.shift(RIGHT * 1.6)]
            if k:
                anims += [steps[k - 1][0].animate.set_fill(GREY_A, opacity=0.14), GrowArrow(arrows[k - 1])]
            self.play(*anims, run_time=0.6)
        self.until("By the time")
        stale = DashedLine(seen_at.get_center(), walker.get_center()).set_stroke(GREY_B, 1.5)
        note = Text("where it saw the person", font_size=18).set_color(GREY_B).next_to(seen_at, UP, buff=0.15)
        self.playw(ShowCreation(stale), FadeIn(note), walker.animate.shift(RIGHT * 1.0), wait=0.5)

        ## Brooks started where evolution did: simple behaviours that wire sensing straight
        ## to action. Avoid things. Wander. Explore. Each layer works on its own, and new
        ## ones go on top.
        self.play(FadeOut(VGroup(steps, arrows, chain_title, walker, seen_at, stale, note)), run_time=0.6)
        sensors = card("sensors", BODY, font_size=24, width=1.8, height=3.0).move_to(LEFT * 5.0 + DOWN * 0.3)
        motors = card("motors", BODY, font_size=24, width=1.8, height=3.0).move_to(RIGHT * 5.0 + DOWN * 0.3)
        layers = VGroup(
            *[card(t, BODY, font_size=24, width=5.6, height=0.7) for t in ["avoid things", "wander", "explore"]]
        ).arrange(UP, buff=0.35).move_to(DOWN * 0.3)
        wires = VGroup(
            *[
                VGroup(
                    Arrow(sensors.get_right(), layer.get_left(), buff=0.1),
                    Arrow(layer.get_right(), motors.get_left(), buff=0.1),
                ).set_color(BODY)
                for layer in layers
            ]
        )
        for wire, layer in zip(wires, layers):
            wire[0].put_start_and_end_on(sensors.get_right() + UP * (layer.get_y() - sensors.get_y()), layer.get_left())
            wire[1].put_start_and_end_on(layer.get_right(), motors.get_left() + UP * (layer.get_y() - motors.get_y()))
        stack_title = Text("Brooks: layers of behaviour", font_size=28).set_color(BODY).to_edge(UP, buff=0.8)
        self.play(FadeIn(stack_title), FadeIn(sensors), FadeIn(motors))
        for layer, wire, cue in zip(layers, wires, ["Avoid things", "Wander", "Explore"]):
            self.until(cue)
            self.play(FadeIn(layer, shift=UP * 0.2), GrowArrow(wire[0]), GrowArrow(wire[1]), run_time=0.6)
        # Signals run straight through every layer at once, from sensing to moving
        self.until("Each layer")
        flashes = [
            ShowPassingFlash(path.copy().set_stroke(WHITE, 5), time_width=0.5)
            for wire in wires
            for path in (Line(wire[0].get_start(), wire[1].get_end()),)
        ]
        self.play(*flashes, run_time=1.0)
        self.play(*[ShowPassingFlash(f.mobject.copy(), time_width=0.5) for f in flashes], run_time=1.0)
        next_layer = DashedVMobject(layers[2][0].copy(), num_dashes=40).set_stroke(BODY, 1.5)
        next_layer.next_to(layers[2], UP, buff=0.35)
        next_label = Text("the next layer", font_size=22).set_color(BODY).move_to(next_layer)
        self.until("new ones go on top")
        self.playw(ShowCreation(next_layer), FadeIn(next_label, shift=DOWN * 0.2), wait=0.3)

        ## There is no central model of the world. As he put it, the world is its own best
        ## model.
        crossed = card("central model", GREY_B, font_size=22, width=2.8, height=0.6)
        crossed.next_to(stack_title, DOWN, buff=0.25)
        strike = Line(crossed.get_left(), crossed.get_right()).set_stroke(WHITE, 3)
        quote = Text("“the world is its own best model”", font_size=40)
        quote.to_edge(DOWN, buff=0.6)
        self.play(FadeOut(VGroup(next_layer, next_label)), FadeIn(crossed, shift=DOWN * 0.2))
        self.play(ShowCreation(strike), crossed.animate.set_opacity(0.5), run_time=0.6)
        self.until("the world is")
        self.playw(FadeIn(quote, shift=UP * 0.2), wait=0.5)

        ## His six-legged robot, Genghis, walked over rough ground this way, with no central
        ## model of the world, not even one for each leg.
        self.play(FadeOut(VGroup(sensors, motors, layers, wires, stack_title, crossed, strike, quote)), run_time=0.6)
        ground_y = -0.2
        rng = np.random.default_rng(2)
        rocks = VGroup(
            *[
                RegularPolygon(n=int(rng.integers(5, 8)), radius=rng.uniform(0.08, 0.22))
                .rotate(rng.uniform(0, PI))
                .set_stroke(GREY_C, 1)
                .set_fill(GREY_D, 1)
                .move_to([rng.uniform(-6.8, 6.8), ground_y + rng.uniform(-1.4, 1.4), 0])
                for _ in range(46)
            ]
        )
        x = ValueTracker(-5.2)
        phase = ValueTracker(0.0)

        def hexapod():
            """Genghis from above: two tripods of legs take turns swinging forward."""
            cx, p = x.get_value(), phase.get_value()
            body = RoundedRectangle(width=2.0, height=0.7, corner_radius=0.28)
            body.set_stroke(BODY, 3).set_fill(BLACK, 1).move_to([cx, ground_y, 0])
            legs = VGroup()
            for i, hip_x in enumerate((-0.7, 0.0, 0.7)):
                for side in (1, -1):
                    group = (i + (side < 0)) % 2
                    swing = np.sin(TAU * p + PI * group)
                    lifted = np.cos(TAU * p + PI * group) > 0
                    hip = np.array([cx + hip_x, ground_y + side * 0.33, 0])
                    knee = hip + np.array([0.12 * swing + 0.1 * (hip_x / 0.7), side * 0.5, 0])
                    foot = hip + np.array([0.4 * swing + 0.3 * (hip_x / 0.7), side * 1.1, 0])
                    leg = VMobject().set_points_as_corners([hip, knee, foot])
                    leg.set_stroke(BODY if lifted else GREY_A, 4)
                    legs.add(leg)
            return VGroup(legs, body)

        robot = always_redraw(hexapod)
        name = VGroup(
            Text("Genghis", font_size=34).set_color(BODY),
            Text("1 kg, six legs, MIT, 1989", font_size=20).set_color(GREY_B),
        ).arrange(DOWN, buff=0.12).to_edge(UP, buff=0.7)
        self.play(FadeIn(rocks, lag_ratio=0.02), FadeIn(robot), FadeIn(name, shift=DOWN * 0.2), run_time=0.8)
        walk = max(self.left() - 0.2, 2.5)
        self.play(x.animate.set_value(5.2), phase.animate.set_value(walk * 1.3), run_time=walk, rate_func=linear)

        ## And the title? In his words, it is unfair to claim that an elephant has no
        ## intelligence worth studying just because it does not play chess.
        self.remove(robot)
        point = quote_block(
            ["“it is unfair to claim that an elephant", "has no intelligence worth studying", "just because it does not play chess.”"],
            font_size=36,
            t2c={"elephant": BODY, "play chess": THINK},
        )
        title.set_opacity(1).move_to(ORIGIN)
        self.play(FadeOut(VGroup(rocks, name)), FadeIn(title, scale=0.95), run_time=0.6)
        self.until("In his words")
        self.play(title.animate.scale(0.6).to_edge(UP, buff=0.9).set_color(GREY_B), run_time=0.7)
        self.until("it is unfair")
        self.play(FadeIn(point[0], shift=UP * 0.2))
        self.until("intelligence worth")
        self.play(FadeIn(point[1], shift=UP * 0.2))
        self.until("just because")
        self.playw(FadeIn(point[2], shift=UP * 0.2), wait=1)


class outro(Narrated, InteractiveScene, Scene2D):
    def construct(self):
        ## Nearly forty years on, the paradox has held up.
        years = NumberLine((1988, 2026, 2), width=9, include_numbers=False).set_color(GREY_B)
        years.move_to(LEFT * 2.0 + DOWN * 1.4)
        ends = VGroup(
            Text("1988", font_size=24).next_to(years.n2p(1988), DOWN, buff=0.25),
            Text("2026", font_size=24).next_to(years.n2p(2026), DOWN, buff=0.25),
        ).set_color(GREY_B)

        def pin(year, height, side, text, color):
            spot = years.n2p(year)
            stem = Line(spot, spot + UP * height).set_stroke(color, 2)
            dot = Dot(spot, radius=0.07).set_color(color)
            tag = card(text, color, font_size=22, height=0.5).next_to(stem.get_end(), side, buff=0.08)
            return VGroup(stem, dot, tag)

        book = pin(1988, 1.2, RIGHT, "Moravec writes it down", GREY_A)
        self.play(ShowCreation(years), FadeIn(ends), run_time=1.0)
        self.play(ShowCreation(book[0]), FadeIn(book[1:], shift=UP * 0.2), run_time=0.8)
        self.wait(0.3)

        ## Language models now pass the bar exam, and reach gold-medal level at the
        ## International Mathematical Olympiad.
        # The two years are close, so one tag sits higher and both hang to the left
        bar_exam = pin(2023, 1.4, LEFT, "passes the bar exam", THINK)
        olympiad = pin(2025, 2.5, LEFT, "gold-medal level at the maths olympiad", THINK)
        self.until("pass the bar")
        self.play(ShowCreation(bar_exam[0]), FadeIn(bar_exam[1:], shift=UP * 0.2), run_time=0.7)
        self.until("reach gold")
        self.playw(ShowCreation(olympiad[0]), FadeIn(olympiad[1:], shift=UP * 0.2), run_time=0.7, wait=0.3)

        ## But a robot that can walk into a kitchen it has never seen and clear the table
        ## is still a research project.
        end = years.n2p(2026)
        waiting = DashedLine(end, end + RIGHT * 1.0 + UP * 1.0, dash_length=0.08).set_stroke(BODY, 2)
        task = card("clear a table it has never seen", BODY, font_size=22, height=0.5)
        task.next_to(waiting.get_end(), UP, buff=0.1).shift(RIGHT * 0.4)
        task.shift(LEFT * max(task.get_right()[0] - (FRAME_WIDTH / 2 - 0.3), 0))
        not_yet = Text("not yet", font_size=22).set_color(BODY).next_to(task, UP, buff=0.15)
        self.until("walk into")
        self.play(ShowCreation(waiting), FadeIn(task, shift=UP * 0.2))
        self.until("still a research")
        self.playw(FadeIn(not_yet, shift=UP * 0.2), Indicate(task, color=BODY, scale_factor=1.05), wait=0.3)

        ## The bitter lesson, from our last video, says general methods that scale with
        ## computation win. But learning needs examples.
        lesson = Text("the bitter lesson: general methods + computation win", font_size=28)
        lesson.to_edge(UP, buff=0.7)
        needs = Text("learning needs examples", font_size=28).set_color(GREY_A)
        needs.next_to(lesson, DOWN, buff=0.35)
        # The chart from the last video, small: knowledge levels off, computation climbs
        axes = Axes(x_range=(0, 40, 10), y_range=(0, 10, 2), width=5.5, height=3.0,
                    axis_config=dict(include_tip=True, stroke_color=GREY_B, tick_size=0.04))
        know_curve = axes.get_graph(lambda t: 4.2 * (1 - np.exp(-t / 5))).set_stroke("#FF9F5A", 3)
        comp_curve = axes.get_graph(lambda t: 0.25 * (np.exp(t / 11) - 1)).set_stroke(MINT, 3)
        know_tag = Text("built-in knowledge", font_size=18).set_color("#FF9F5A")
        know_tag.next_to(axes.c2p(16, 4.2), UP, buff=0.12)
        comp_tag = Text("computation", font_size=18).set_color(MINT)
        comp_tag.next_to(axes.c2p(36, 0.25 * (np.exp(36 / 11) - 1)), LEFT, buff=0.2)
        chart = VGroup(axes, know_curve, comp_curve, know_tag, comp_tag).move_to(DOWN * 1.2)
        timeline = VGroup(years, ends, book, bar_exam, olympiad, waiting, task, not_yet)
        self.play(FadeOut(timeline), run_time=0.5)
        self.play(FadeIn(lesson, shift=DOWN * 0.2), FadeIn(axes))
        self.play(ShowCreation(know_curve), ShowCreation(comp_curve), FadeIn(VGroup(know_tag, comp_tag)), run_time=1.5)
        self.until("But learning")
        # Dim by stroke only: set_opacity would also fill the curves in
        self.playw(
            FadeIn(needs, shift=DOWN * 0.2),
            VGroup(axes, know_curve, comp_curve).animate.set_stroke(opacity=0.3),
            VGroup(know_tag, comp_tag).animate.set_fill(opacity=0.3),
            wait=0.3,
        )

        ## Language models learned from text people had already written down, trillions of
        ## words of it. Nobody ever wrote down how to pick up a cup.
        rng = np.random.default_rng(9)
        lines = VGroup()
        y = FRAME_HEIGHT / 2 - 0.2
        while y > -FRAME_HEIGHT / 2:
            x = -FRAME_WIDTH / 2 + 0.2
            while x < FRAME_WIDTH / 2 - 0.3:
                w = rng.uniform(0.15, 0.6)
                lines.add(
                    RoundedRectangle(width=w, height=0.07, corner_radius=0.03)
                    .set_stroke(width=0)
                    .set_fill(THINK, opacity=rng.uniform(0.25, 0.55))
                    .move_to([x + w / 2, y, 0])
                )
                x += w + 0.09
            y -= 0.2
        hole = Rectangle(width=5.2, height=2.6).set_stroke(BODY, 2).set_fill(BLACK, 1)
        hole_label = VGroup(
            Text("how to pick up a cup", font_size=32).set_color(BODY),
            cup(0.7, GREY_B),
        ).arrange(DOWN, buff=0.3).move_to(hole)
        everything = VGroup(lesson, needs, chart)
        self.play(FadeOut(everything), run_time=0.5)
        self.play(FadeIn(lines, lag_ratio=0.0004), run_time=max(self.time_to("Nobody") - 0.3, 1.5))
        self.play(FadeIn(hole, scale=0.9), run_time=0.6)
        self.until("how to pick")
        self.playw(FadeIn(hole_label, shift=UP * 0.2), wait=0.5)

        ## Steven Pinker summed it up in 1994: the main lesson of thirty-five years of AI
        ## research is that the hard problems are easy and the easy problems are hard.
        pinker = quote_block(
            [
                "“The main lesson of thirty-five years of AI research",
                "is that the hard problems are easy",
                "and the easy problems are hard.”",
            ],
            font_size=38,
        )
        pinker[1].set_color(THINK)
        pinker[2].set_color(BODY)
        pinker_credit = Text("Steven Pinker, The Language Instinct, 1994", font_size=22).set_color(GREY_B)
        pinker_credit.next_to(pinker, DOWN, buff=0.5)
        self.play(lines.animate.set_opacity(0.06), FadeOut(VGroup(hole, hole_label)), run_time=0.8)
        self.until("the main lesson")
        self.play(FadeIn(pinker[0], shift=UP * 0.2), FadeIn(pinker_credit))
        self.until("is that the hard")
        self.play(FadeIn(pinker[1], shift=UP * 0.2))
        self.until("and the easy")
        self.playw(FadeIn(pinker[2], shift=UP * 0.2), wait=0.5)

        ## Chess was the easy part.
        last = Text("Chess was the easy part.", font_size=64)
        knight = piece("N", True, 1.6).set_fill(THINK)
        hand = gripper(BODY, 1.4)
        VGroup(knight, hand).arrange(RIGHT, buff=1.4).next_to(last, UP, buff=0.6)
        self.play(FadeOut(VGroup(pinker, pinker_credit)), run_time=0.6)
        self.play(FadeIn(last, shift=UP * 0.2), FadeIn(knight), FadeIn(hand))
        self.wait(1.0)
        # End card, with no narration over it: where the ideas come from
        sources = VGroup(
            Text("Hans Moravec, Mind Children (1988)", font_size=22),
            Text("Rodney Brooks, Elephants Don't Play Chess (1990)", font_size=22),
        ).set_color(GREY_B).arrange(DOWN, buff=0.15).to_edge(DOWN, buff=0.7)
        self.playw(FadeIn(sources, shift=UP * 0.2), wait=3)
