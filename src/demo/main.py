from manimlib import *
from raenimgl import *
from random import seed

seed(41)
np.random.seed(41)

CANDIDATES = ["mat", "floor", "sofa", "moon"]
LOGITS = np.array([3.2, 2.1, 1.6, 0.5])
EXPS = np.exp(LOGITS)
PROBS = EXPS / EXPS.sum()  # 62%, 21%, 13%, 4%


class tokens(InteractiveScene, Scene2D):
    """A prompt becomes tokens, and the model scores the next word. No LaTeX needed."""

    def construct(self):

        ## A prompt appears, one word at a time
        prompt = Words("The cat sat on the", font_size=44).shift(UP * 2.5)
        self.playwl(*[FadeIn(w, shift=UP * 0.2) for w in prompt.words], lag_ratio=0.3)

        ## Each word becomes a token
        cells = Tensor(len(prompt.words), shape="square", arrange=RIGHT, buff=0.15)
        cells.scale(1.4).next_to(prompt, DOWN, buff=0.6)
        self.playwl(
            *[TransformFromCopy(w, c) for w, c in zip(prompt.words, cells)],
            lag_ratio=0.2,
        )

        ## The model scores every candidate for the next word
        bars = VGroup(
            *[
                Rectangle(width=0.9, height=3 * p)
                .set_stroke(width=0)
                .set_fill(BLUE_D, opacity=1)
                for p in PROBS
            ]
        ).arrange(RIGHT, buff=0.5, aligned_edge=DOWN)
        bars.next_to(cells, DOWN, buff=1.0).shift(DOWN * 0.6)
        names = VGroup(
            *[
                Text(c, font=MONO_FONT, font_size=24).next_to(b, DOWN, buff=0.15)
                for c, b in zip(CANDIDATES, bars)
            ]
        )
        for name in names:
            name.align_to(names[0], DOWN)  # share one baseline
        percents = VGroup(
            *[
                Text(f"{p:.0%}", font=MONO_FONT, font_size=20)
                .set_color(GREY_B)
                .next_to(b, UP, buff=0.1)
                for p, b in zip(PROBS, bars)
            ]
        )
        arrow = Arrow(cells.get_bottom(), bars.get_top() + UP * 0.35, buff=0.1)
        arrow.set_color(GREY_B)

        # Bars start flat on their baseline and rise to full height
        full_bars = bars.copy()
        for b in bars:
            b.stretch(0.01, 1, about_edge=DOWN)

        self.play(GrowArrow(arrow), FadeIn(names, shift=UP * 0.2))
        self.playwl(
            *[Transform(b, f) for b, f in zip(bars, full_bars)], lag_ratio=0.2, wait=0
        )
        self.playw(FadeIn(percents))

        # In the preview window everything above is fast-forwarded and a shell opens
        # here. Copy a beat below (from its ## line) and run checkpoint_paste().
        # Rendering with -w ignores this line.
        self.embed()
        ## Zoom in on the winner
        winner = VGroup(bars[0], names[0], percents[0])
        others = VGroup(bars[1:], names[1:], percents[1:])
        self.playw(
            self.cf.animate.scale(0.6).move_to(winner),
            bars[0].animate.set_fill(MINT),
            others.animate.set_opacity(0.3),
            run_time=1.5,
        )

        ## The winner joins the prompt
        self.play(self.cf.animate.to_default_state(), run_time=1)
        new_word = Text("mat", font_size=44).set_color(MINT)
        new_word.next_to(prompt, RIGHT, buff=0.25, aligned_edge=DOWN)
        self.playw(TransformFromCopy(names[0], new_word))


class softmax(InteractiveScene, Scene2D):
    """Raw scores become probabilities. Uses Tex, so it needs LaTeX installed."""

    def construct(self):

        ## The model gives every candidate a raw score
        names = VGroup(
            *[Text(c, font=MONO_FONT, font_size=28) for c in CANDIDATES]
        ).arrange(RIGHT, buff=1.2, aligned_edge=DOWN)
        values = VGroup(
            *[
                DecimalNumber(z, num_decimal_places=1, font_size=44, edge_to_fix=ORIGIN)
                .set_color(BLUE)
                .next_to(n, DOWN, buff=0.4)
                for z, n in zip(LOGITS, names)
            ]
        )
        headline = Tex(R"z_i", font_size=84, t2c={"z_i": BLUE}).shift(UP * 2.3)

        self.playwl(*[FadeIn(n, shift=UP * 0.2) for n in names], lag_ratio=0.2, wait=0)
        self.playw(FadeIn(headline), *[FadeIn(v, shift=DOWN * 0.2) for v in values])

        ## Exponentiate: every score turns positive, and the gaps widen
        headline_exp = Tex(R"e^{z_i}", font_size=84, t2c={"z_i": BLUE})
        headline_exp.move_to(headline)
        self.play(TransformMatchingTex(headline, headline_exp))
        self.playw(
            *[ChangeDecimalToValue(v, e) for v, e in zip(values, EXPS)],
            run_time=1.5,
        )

        ## Add them up
        brace = Brace(values, DOWN, buff=0.4)
        total_num = DecimalNumber(
            EXPS.sum(), num_decimal_places=1, font_size=36, edge_to_fix=LEFT
        )
        total = VGroup(Text("total", font_size=28).set_color(GREY_B), total_num)
        total.arrange(RIGHT, buff=0.25).next_to(brace, DOWN, buff=0.2)
        self.playw(GrowFromCenter(brace), FadeIn(total, shift=DOWN * 0.2))

        ## Divide by the total, and everything sums to 1
        formula = Tex(
            R"p_i = \frac{e^{z_i}}{\sum_j e^{z_j}}",
            font_size=72,
            t2c={"z_i": BLUE, "z_j": BLUE, "p_i": MINT},
        ).move_to(headline)
        for number in [*values, total_num]:
            number.num_decimal_places = 2
        self.play(TransformMatchingTex(headline_exp, formula))
        self.playw(
            *[ChangeDecimalToValue(v, p) for v, p in zip(values, PROBS)],
            ChangeDecimalToValue(total_num, 1.0),
            run_time=1.5,
        )

        ## The biggest score takes most of the probability
        winner = VGroup(names[0], values[0])
        box = SurroundingRectangle(winner, buff=0.15).set_stroke(MINT, 2)
        self.playw(ShowCreation(box), winner.animate.set_color(MINT))
