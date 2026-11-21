# rollout

Explainer animations built with [manimgl](https://github.com/3b1b/manim) (3Blue1Brown's engine)
and [raenimgl](https://github.com/CodingVillainKor/raenimgl) (helper library).

## Setup

```bash
uv sync
```

Needs `ffmpeg` on PATH. Math written with `Tex(...)` also needs `latex` and `dvisvgm`
on PATH. Plain `Text(...)` works without them.

### LaTeX on this Mac

TinyTeX is installed in `~/Library/TinyTeX`, with its commands linked into `~/.local/bin`.

```bash
tlmgr install <package>   # add a LaTeX package
tlmgr path add            # re-link after installing a package that ships a new command
```

Packages added on top of the base bundle, for manimgl's default template:
`dvisvgm standalone preview doublestroke setspace tipa relsize jknapltx rsfs calligra
fundus-calligra wasysym wasy wasy-type1 ragged2e physics microtype psnfss zapfding
babel-english cm-super`

To remove it all: `tlmgr path remove`, then delete `~/Library/TinyTeX`.

## Start a video

```bash
uv run new_video.py softmax1     # creates src/softmax1/main.py
cd src/softmax1
uv run manimgl main.py intro     # opens the preview window
```

Videos for the channel live in `src/<name>/`. Videos in `src/Duet/` are study videos
for understanding papers for work. They are not for YouTube, so they have no thumbnail,
description or music, and they are not in `ROADMAP.md`. Start one with
`uv run new_video.py <name> --duet`, which creates `src/Duet/<name>/`.

| Folder | Paper |
|---|---|
| `src/Duet/assembly` | You, Ji, Yang & Liu (ICAC 2022): task graphs for two-person assembly |
| `src/Duet/cocarry_1`, `cocarry_2` | CoCarry (arXiv 2610.32460): dual-humanoid carrying |
| `src/Duet/egoswarm_1`, `_2`, `_3` | EgoSwarm (arXiv 2611.20100): multi-robot VLA from egocentric data |

Always run `manimgl` from inside the video's folder: assets and `custom_config.yml`
are looked up relative to it, and renders land in its `videos/` folder.

## How a scene file is laid out

- One folder per video, one class per clip, `construct()` is the clip.
- `## comment` lines split `construct()` into beats, one per narration line.
- `self.playw(...)` plays then waits 1s, `self.playwl(...)` staggers several animations,
  `self.cf` is the camera frame.

## The preview loop

1. Put `self.embed()` just above the beat you are working on. Everything before it is
   fast-forwarded, then an IPython shell opens with the scene live.
2. Copy a beat in your editor (starting at its `##` line) and type `checkpoint_paste()`
   in the shell. It plays at normal speed. Pasting the same beat again first rewinds the
   scene to how it was before that beat, so you can edit and replay.
3. `reload()` re-runs the whole file after bigger edits. `exit` closes the window.

## Render

```bash
uv run manimgl main.py intro -w        # 1080p file in videos/
uv run manimgl main.py intro -w -l     # quick 480p draft
uv run manimgl main.py -w -a           # every scene in the file
uv run manimgl main.py intro -w --uhd  # 4k

# every scene in 4k, kept apart from the 1080p clips, then joined
uv run manimgl main.py -w -a --uhd --video_dir videos/4k
uv run narrate join --videos videos/4k --name final_4k
```

`self.embed()` is ignored when rendering, so it can stay in the file.

## Narration

Each `##` block is one line of narration. A class that lists `Narrated` first in its
bases plays that line's audio when the beat starts and holds the beat until the line
is over, so the voice sets the timing and the waits in the code become minimums.

Run these from the video's folder:

```bash
uv run narrate script                 # the numbered script, with audio lengths
uv run narrate script --save          # the same as plain text in script/, to paste into a voice tool
uv run narrate check                  # every self.until("words") cue quotes words of its own line
uv run narrate takes                  # cut long takes in audio/takes/ into one file per line
uv run narrate say                    # robotic placeholder for lines with no audio
uv run narrate elevenlabs --dry-run   # which lines would be sent, and how many characters
uv run narrate elevenlabs             # ElevenLabs voice for lines that have none yet
uv run manimgl main.py -w -a          # render every clip, timed to the audio
uv run narrate join                   # one video in file order, with music, plus .srt captions
```

Inside a beat, cue an animation to the voice by naming the words it should land on:

```python
## Those researchers were not good losers. They called it brute force.
self.until("They called it")          # waits until just before those words are spoken
self.play(FadeIn(complaint))
self.play(Write(tree), run_time=self.left())   # self.left(): seconds of the line still to come
```

`self.voice()` is the length of the whole line and `self.until(0.5)` waits for its
halfway point. `self.time_to("words")` is the number of seconds until those words, for
an animation that should end on them: `run_time=self.time_to("Nobody ever")`. Lines cut by `narrate takes` know when each word is spoken; for other
audio the place is estimated from the text.

Audio lives in `audio/<clip>/`. For each beat the first of these wins:

| File | Source |
|---|---|
| `03.flac` (or `.wav`, `.mp3`, `.m4a`, `.aiff`) | your own audio for beat 3, recorded by hand or cut by `narrate takes` |
| `el-<hash>.mp3` | `narrate elevenlabs` |
| `say-<hash>.mp3` | `narrate say` (not committed) |

To use audio you made yourself, for example in the ElevenLabs site: save it into
`audio/takes/` under any names, as one file or several, then run `narrate takes`. It
transcribes each file on this Mac, works out which lines it holds, and cuts between
them in the pauses. Where two files hold the same line the newer file wins, so to
replace one line, add a take of just that line and run it again.

The hash comes from the line's text. Edit a line and its generated audio is retired, so
run the command again to remake just that line. Recordings named by number are yours
to rename if you insert or remove a beat.

`narrate elevenlabs` reads `ELEVENLABS_API_KEY` and `ELEVENLABS_VOICE_ID` from a `.env`
file at the project root (not committed).

The delivery can be changed with `--stability`, `--style`, `--similarity` and `--speed`
(lower stability is livelier and less even), or for every run with `ELEVENLABS_STABILITY`,
`ELEVENLABS_STYLE`, `ELEVENLABS_SIMILARITY_BOOST`, `ELEVENLABS_SPEED` and
`ELEVENLABS_MODEL` in `.env`. Add `--force` to remake lines that already have audio.

`narrate join` also finishes the sound. The voice is evened out and brought to
-14 LUFS, the level YouTube plays at. If `audio/music/` holds a track, it is mixed in
15 dB under the voice, dips a little further while someone is speaking, and fades in
and out at the ends. A `CREDIT.txt` beside the track is printed as a reminder for the
video description. `--music <file>` picks another track and `--no-music` leaves it out.

After a render, each clip prints a table: how long the line is, how long the visuals
ran, and how long the last frame was held waiting for the voice. A long hold means the
beat needs more motion or fewer words.

## Channel art

`src/channel/` holds the profile picture and banner for the channel, Hidden State,
drawn with manimgl like everything else, and `about.txt` with the channel description.

```bash
cd src/channel
uv run manimgl main.py -w -s -a --uhd   # stills in videos/
uv run python export.py                 # cut to YouTube's sizes in videos/final/
```

## Demo

`src/demo/main.py` has two worked scenes:

- `tokens`: text, token cells, a bar chart and a camera zoom. No LaTeX.
- `softmax`: a formula built up with `Tex`, with numbers that change in place.
