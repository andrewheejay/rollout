"""Narration for manimgl scenes: one audio file per `##` beat.

In a scene file, every block of `## ...` comment lines is one line of narration and
starts one beat. This module

- reads those lines                    parse_beats()
- times a render to the audio          Narrated, a mixin for scene classes
- makes the audio and joins the clips  the `narrate` command, see main()

Audio sits next to the scene file in audio/<clip>/. For each beat the first match wins:

    03.wav (or .mp3 .m4a .aiff .flac)   your own audio for beat 3: recorded by hand,
                                        or cut by `narrate takes` from longer takes
                                        dropped into audio/takes/
    el-<hash>.mp3                       ElevenLabs,  from `narrate elevenlabs`
                                        (el-<hash>.raw.mp3 is the untouched download)
    say-<hash>.mp3                      placeholder, from `narrate say`

<hash> comes from the line's text, so editing a line retires its generated audio and
inserting a beat never shifts the others. Recordings named by number do shift.
"""

from __future__ import annotations

import argparse
import bisect
import difflib
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

RECORDED = (".wav", ".mp3", ".m4a", ".aiff", ".aif", ".flac")
GENERATED = ("el", "say")  # in order of preference
WORDS_PER_MINUTE = 160  # only for estimates before any audio exists

CLASS = re.compile(r"class (\w+)\s*[(:]")
COMMENT = re.compile(r"\s*##(?!#)\s?(.*)")


@dataclass(frozen=True)
class Beat:
    clip: str  # scene class name
    number: int  # position within the clip, from 1
    line: int  # line number of its first `##` line
    text: str

    @property
    def key(self) -> str:
        return hashlib.sha1(self.text.encode()).hexdigest()[:10]

    @property
    def label(self) -> str:
        return f"{self.clip} {self.number:02d}"


def parse_beats(scene_file) -> dict[str, list[Beat]]:
    """Every top-level class in the file, in order, with its narration lines."""
    clips: dict[str, list[Beat]] = {}
    clip, start, parts = None, None, []

    def flush():
        nonlocal start, parts
        if clip is not None and parts:
            text = " ".join(" ".join(parts).split())
            clips[clip].append(Beat(clip, len(clips[clip]) + 1, start, text))
        start, parts = None, []

    lines = Path(scene_file).read_text(encoding="utf-8").splitlines()
    for number, raw in enumerate(lines, start=1):
        comment = COMMENT.fullmatch(raw)
        if comment and comment[1].strip():
            if not parts:
                start = number
            parts.append(comment[1])
            continue
        flush()
        heading = CLASS.match(raw)
        if heading:
            clip = heading[1]
            clips[clip] = []
    flush()
    return clips


def find_audio(scene_file, beat: Beat) -> Path | None:
    folder = Path(scene_file).resolve().parent / "audio" / beat.clip
    for extension in RECORDED:
        path = folder / f"{beat.number:02d}{extension}"
        if path.exists():
            return path
    for engine in GENERATED:
        path = folder / f"{engine}-{beat.key}.mp3"
        if path.exists():
            return path
    return None


def duration(path) -> float:
    """Length of an audio or video file in seconds."""
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
        capture_output=True,
        text=True,
    )
    try:
        return float(probe.stdout.strip())
    except ValueError:
        return 0.0


def spoken(text: str) -> list[str]:
    """Words as they are compared between the script and a transcript."""
    return re.findall(r"[a-z0-9]+", text.lower().replace("'", "").replace("\u2019", ""))


def place(text: str, phrase: str, audio: Path | None, length: float) -> float:
    """Seconds into a line at which `phrase` starts to be spoken."""
    script, wanted = spoken(text), spoken(phrase)
    at = next((k for k in range(len(script) - len(wanted) + 1) if script[k : k + len(wanted)] == wanted), None)
    if at is None or not wanted:
        raise ValueError(f'until("{phrase}"): those words are not in the line "{text}"')
    timings = audio.with_suffix(".words.json") if audio else None
    if timings is None or not timings.exists():
        # No word timings: assume an even pace through the letters of the line
        letters = [len(word) for word in script]
        return length * sum(letters[:at]) / sum(letters)
    heard = json.loads(timings.read_text(encoding="utf-8"))  # [[word, seconds], ...]
    starts: list[float | None] = [None] * len(script)
    matcher = difflib.SequenceMatcher(None, script, [word for word, _ in heard], autojunk=False)
    for tag, a0, a1, b0, b1 in matcher.get_opcodes():
        # Equal words, and the same number of words heard differently ("seventy" as "70")
        if tag == "equal" or (tag == "replace" and a1 - a0 == b1 - b0):
            for k in range(a1 - a0):
                starts[a0 + k] = heard[b0 + k][1]
    if starts[at] is not None:
        return starts[at]
    # Otherwise it lies between the nearest words that were recognised
    before = next(((k, starts[k]) for k in range(at - 1, -1, -1) if starts[k] is not None), (-1, 0.0))
    after = next(((k, starts[k]) for k in range(at + 1, len(script)) if starts[k] is not None), (len(script), length))
    return before[1] + (after[1] - before[1]) * (at - before[0]) / (after[0] - before[0])


# --------------------------------------------------------------------------- render


class Narrated:
    """Scene mixin: speak each beat's line and hold the beat until the line is over.

    Put it first in the bases:

        class intro(Narrated, InteractiveScene, Scene2D):

    A beat starts at the first play() or wait() after its `##` lines. Its audio starts
    there too, and the next beat cannot start until the audio has finished, so the
    waits written in construct() become minimum lengths. Beats without audio run as
    written. Inside a beat, self.until("They won") waits until those words are about
    to be spoken, which cues an animation to the voice without writing seconds into
    the scene. After a render, the timings are printed and saved next to the video
    for `narrate join` to turn into captions.

    In the preview window the narration is heard only for beats that run as part of
    construct(); a block pasted with checkpoint_paste() plays silently.
    """

    narration_gap = 0.3  # silence between the end of a line and the next beat, seconds
    narration_tail = 0.8  # silence after the last line of a clip

    def play(self, *args, **kwargs):
        self._narration_cue()
        return super().play(*args, **kwargs)

    def wait(self, *args, **kwargs):
        self._narration_cue()
        return super().wait(*args, **kwargs)

    def tear_down(self):
        self._narration_finish()
        super().tear_down()
        cues = self.__dict__.get("_narration_cues")
        if cues:
            cues[0].write_text(json.dumps(cues[1], indent=1), encoding="utf-8")

    # Pacing a beat by its line. All three start the line if it has not begun, and
    # do nothing useful, harmlessly, when the beat has no audio.

    def voice(self) -> float:
        """Length in seconds of this beat's line: run_time=0.5 * self.voice()."""
        self._narration_cue()
        log = self._narration.log
        return log[-1]["audio"] if log else 0.0

    def left(self) -> float:
        """Seconds of this beat's line still to be spoken."""
        self._narration_cue()
        state = self._narration
        return max(state.free_at - self._narration_time(), 0.0) if state.log else 0.0

    def until(self, moment, lead: float = 0.15):
        """Wait for a point in this beat's line, so the next animation lands on it.

        self.until("They won") waits until `lead` seconds before those words are
        spoken. Lines cut by `narrate takes` know when each word falls; for other
        audio the place is estimated from where the words sit in the text.
        self.until(0.6) waits for the point 60% through the line.
        """
        self._narration_wait(self.time_to(moment, lead))

    def time_to(self, moment, lead: float = 0.15) -> float:
        """Seconds from now until self.until(moment) would return, 0 if already past.

        Sizes an animation so that it ends on a cue:
        self.play(FadeIn(grid), run_time=self.time_to("Nobody ever")).
        """
        self._narration_cue()
        state = self._narration
        if not state.log:
            return 0.0
        entry = state.log[-1]
        if not isinstance(moment, str):
            at = moment * entry["audio"]
        elif entry["audio"]:
            at = place(entry["text"], moment, state.audio, entry["audio"]) - lead
        else:
            return 0.0
        return max(entry["start"] + at - self._narration_time(), 0.0)

    def _narration_state(self):
        state = self.__dict__.get("_narration")
        if state is None:
            code = type(self).construct.__code__
            scene_file = Path(code.co_filename).resolve()
            beats = parse_beats(scene_file).get(type(self).__name__, []) if scene_file.exists() else []
            state = self._narration = SimpleNamespace(
                code=code,
                file=scene_file,
                beats=beats,
                lines=[beat.line for beat in beats],
                index=-1,  # beat being played
                audio=None,  # its audio file
                free_at=0.0,  # render time at which its line has been spoken
                log=[],
            )
        return state

    def _narration_time(self) -> float:
        # raenimgl keeps a render clock that undoes the preview's fast-forward
        render_time = getattr(self, "render_time", None)
        return render_time() if render_time else self.get_time()

    def _narration_cue(self):
        """Start the next beat if construct() has moved past its `##` lines."""
        state = self._narration_state()
        if not state.beats:
            return
        frame = sys._getframe(1)
        while frame is not None and frame.f_code is not state.code:
            frame = frame.f_back
        if frame is None:
            return  # not called from construct(), e.g. a block pasted into the shell
        index = bisect.bisect_right(state.lines, frame.f_lineno) - 1
        if index <= state.index:
            return

        self._narration_hold(self.narration_gap)
        beat = state.beats[index]
        audio = find_audio(state.file, beat)
        length = duration(audio) if audio else 0.0
        now = self._narration_time()
        if audio:
            self.add_sound(str(audio))
        state.index = index
        state.audio = audio
        state.free_at = now + length
        state.log.append(
            {
                "number": beat.number,
                "text": beat.text,
                "start": now,
                "audio": length,
                "file": audio.name if audio else None,
                "visuals": 0.0,
                "hold": 0.0,
            }
        )

    def _narration_hold(self, silence: float):
        """End the current beat: wait until its line has been spoken, plus `silence`."""
        state = self._narration
        if not state.log:
            return
        entry = state.log[-1]
        now = self._narration_time()
        entry["visuals"] = now - entry["start"]
        if not entry["audio"]:
            return
        entry["hold"] = self._narration_wait(state.free_at + silence - now)

    def _narration_wait(self, pad: float) -> float:
        if pad < 1 / 120:
            return 0.0
        fast_forward = getattr(self, "_fast_forward", None)
        if fast_forward is not None and fast_forward():
            self._ff_lag += pad  # preview racing to self.embed(): count it, don't sit through it
        else:
            super().wait(pad)
        return pad

    def _narration_finish(self):
        state = self.__dict__.get("_narration")
        if state is None or not state.log or self.window is not None:
            return
        self._narration_hold(self.narration_tail)
        if not any(entry["audio"] for entry in state.log):
            return

        # Stretch the soundtrack to the last frame, so joined clips stay in sync
        writer = self.file_writer
        if writer.includes_sound:
            from pydub import AudioSegment

            short = int(1000 * self.get_time()) - len(writer.audio_segment)
            if short > 0:
                writer.audio_segment += AudioSegment.silent(short, writer.audio_segment.frame_rate)

        clip = type(self).__name__
        played = {entry["number"] for entry in state.log}
        print(f"\nnarration: {clip}")
        print("  beat   line  visuals   hold")
        for entry in state.log:
            line = f"{entry['audio']:5.1f}s" if entry["audio"] else "  none"
            print(f"   {entry['number']:02d}  {line}  {entry['visuals']:6.1f}s {entry['hold']:5.1f}s")
        for beat in state.beats:
            if beat.number not in played:
                print(f"   {beat.number:02d}  never started: no play() or wait() follows its ## lines")
        total = self._narration_time()
        held = sum(entry["hold"] for entry in state.log)
        print(f"  {total:.1f}s in all, {held:.1f}s of it holding a finished frame for the voice")

        # Written by tear_down once the movie is finished: `narrate join` trusts a cue file
        # only if it is no older than its mp4, and finishing a long clip can take a while
        self._narration_cues = Path(self.file_writer.get_movie_file_path()).parent / f"{clip}.cues.json", state.log


# --------------------------------------------------------------------------- command


def load_env(start: Path):
    """Read KEY=VALUE lines from the nearest .env at or above `start`."""
    for folder in [start, *start.parents]:
        env = folder / ".env"
        if env.exists():
            for raw in env.read_text(encoding="utf-8").splitlines():
                name, sep, value = raw.strip().partition("=")
                if sep and name and not name.startswith("#"):
                    os.environ.setdefault(name.strip(), value.strip().strip("\"'"))
            return


def selected(clips: dict[str, list[Beat]], names: list[str]) -> list[Beat]:
    unknown = [name for name in names if name not in clips]
    if unknown:
        raise SystemExit(f"No such clip: {', '.join(unknown)}. Clips: {', '.join(clips)}")
    return [beat for clip, beats in clips.items() if not names or clip in names for beat in beats]


def clock(seconds: float) -> str:
    return f"{int(seconds // 60)}:{int(seconds % 60):02d}"


def print_script(scene_file: Path, clips: dict[str, list[Beat]]):
    words = spoken = lines = voiced = 0
    for clip, beats in clips.items():
        if not beats:
            continue
        print(f"\n{clip}  ({sum(len(beat.text.split()) for beat in beats)} words)")
        for beat in beats:
            audio = find_audio(scene_file, beat)
            note = "no audio"
            if audio:
                length = duration(audio)
                source = audio.name.split("-")[0] if audio.name.startswith(GENERATED) else "recorded"
                note = f"{length:.1f}s {source}"
                spoken += length
                voiced += 1
            lines += 1
            words += len(beat.text.split())
            print(f"  {beat.number:02d}  {beat.text}  [{note}]")
    print(f"\n{words} words in {lines} lines, about {clock(words / WORDS_PER_MINUTE * 60)} at {WORDS_PER_MINUTE} words a minute")
    if voiced:
        print(f"{voiced} of {lines} lines have audio, {clock(spoken)} in all")


def save_script(scene_file: Path, clips: dict[str, list[Beat]], limit: int):
    """Write the narration as plain text to paste into a voice tool.

    One paragraph per narration line, nothing else, in as few files as stay under
    `limit` characters each. Files only ever break between clips.
    """
    folder = scene_file.parent / "script"
    folder.mkdir(exist_ok=True)
    for old in folder.glob("part*.txt"):
        old.unlink()
    parts, current = [], []
    for beats in clips.values():
        if not beats:
            continue
        block = "\n\n".join(beat.text for beat in beats)
        if current and len("\n\n".join([*current, block])) > limit:
            parts.append(current)
            current = []
        current.append(block)
    if current:
        parts.append(current)
    for number, blocks in enumerate(parts, start=1):
        path = folder / f"part{number}.txt"
        path.write_text("\n\n".join(blocks) + "\n", encoding="utf-8")
        print(f"{path}  {len(path.read_text(encoding='utf-8'))} characters")


CUE = re.compile(r"""self\.(?:until|time_to)\(\s*(["'])(.+?)\1""")


def check_cues(scene_file: Path, clips: dict[str, list[Beat]]) -> int:
    """Every self.until("words") / self.time_to("words") must quote words of its own line.

    Catches a cue left behind by an edit to the narration before a render trips on it.
    """
    lines = scene_file.read_text(encoding="utf-8").splitlines()
    starts = sorted((beat.line, beat) for beats in clips.values() for beat in beats)
    bad = 0
    for number, raw in enumerate(lines, start=1):
        for match in CUE.finditer(raw):
            phrase = match[2]
            owner = next((beat for line, beat in reversed(starts) if line <= number), None)
            if owner is None:
                continue  # above the first beat, e.g. a docstring
            words, wanted = spoken(owner.text), spoken(phrase)
            found = any(words[k : k + len(wanted)] == wanted for k in range(len(words) - len(wanted) + 1))
            if not found:
                bad += 1
                print(f'line {number}: until("{phrase}") is not in {owner.label}: "{owner.text}"')
    print(f"cues: {'all found' if not bad else f'{bad} not found'}")
    return 1 if bad else 0


def say_voice() -> str | None:
    listed = subprocess.run(["say", "-v", "?"], capture_output=True, text=True).stdout
    for voice in ("Samantha", "Daniel", "Alex"):
        if re.search(rf"^{voice}\s", listed, flags=re.M):
            return voice
    return None  # the system voice


def make_say(scene_file: Path, beats: list[Beat], voice: str | None, rate: int, force: bool):
    voice = voice or say_voice()
    made = 0
    for beat in beats:
        existing = find_audio(scene_file, beat)
        # A placeholder never replaces a recording or an ElevenLabs line
        if existing and not (force and existing.name.startswith("say-")):
            continue
        out = scene_file.parent / "audio" / beat.clip / f"say-{beat.key}.mp3"
        out.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory() as scratch:
            text, aiff = Path(scratch, "line.txt"), Path(scratch, "line.aiff")
            text.write_text(beat.text, encoding="utf-8")
            command = ["say", "-r", str(rate), "-o", str(aiff), "-f", str(text)]
            if voice:
                command += ["-v", voice]
            subprocess.run(command, check=True)
            subprocess.run(
                ["ffmpeg", "-v", "error", "-y", "-i", str(aiff), "-ac", "1", "-ar", "44100",
                 "-codec:a", "libmp3lame", "-q:a", "4", str(out)],
                check=True,
            )
        made += 1
    prune(scene_file, beats, "say")
    print(f"say: made {made} lines with the voice {voice or 'system default'}, kept {len(beats) - made}")


# ElevenLabs' documented defaults. Any delivery option sends the whole set, so a
# request never depends on which fields the service fills in by itself.
VOICE_DEFAULTS = {"stability": 0.5, "similarity_boost": 0.75, "style": 0.0, "use_speaker_boost": True, "speed": 1.0}


def make_elevenlabs(scene_file, clips, beats, voice, model, force, dry_run, delivery, pitch):
    """`delivery` maps voice setting names to values; None means not given."""
    load_env(scene_file.parent)
    key = os.environ.get("ELEVENLABS_API_KEY")
    voice = voice or os.environ.get("ELEVENLABS_VOICE_ID")
    model = model or os.environ.get("ELEVENLABS_MODEL") or "eleven_multilingual_v2"
    # Flags win; otherwise ELEVENLABS_STABILITY and friends from .env keep every run alike
    chosen = {}
    for name, value in delivery.items():
        if value is None and os.environ.get(f"ELEVENLABS_{name.upper()}"):
            value = float(os.environ[f"ELEVENLABS_{name.upper()}"])
        if value is not None:
            chosen[name] = value
    voice_settings = {**VOICE_DEFAULTS, **chosen} if chosen else None
    if pitch is None:
        pitch = float(os.environ.get("ELEVENLABS_PITCH") or 0)
    print(f"elevenlabs: model {model}, " + (", ".join(f"{k} {v}" for k, v in chosen.items()) or "the voice's own settings"))

    everything = [beat for group in clips.values() for beat in group]
    def files(beat):
        folder = scene_file.parent / "audio" / beat.clip
        return folder / f"el-{beat.key}.mp3", folder / f"el-{beat.key}.raw.mp3"

    ours, todo = [], []  # lines ElevenLabs voices, and those that need a request
    for beat in beats:
        existing = find_audio(scene_file, beat)
        if existing and not existing.name.startswith(GENERATED):
            continue  # your own recording
        ours.append(beat)
        final, raw = files(beat)
        if force or not (raw.exists() or final.exists()):
            todo.append(beat)

    characters = sum(len(beat.text) for beat in todo)
    print(f"elevenlabs: {len(todo)} of {len(beats)} lines to make, {characters} characters")
    if dry_run:
        for beat in todo:
            print(f"  {beat.label}  {beat.text}")
        return
    if todo and not key:
        raise SystemExit("Set ELEVENLABS_API_KEY in the environment or in a .env file at the project root.")
    if todo and not voice:
        raise SystemExit("Pass --voice <voice id>, or set ELEVENLABS_VOICE_ID in .env.")

    for beat in todo:
        position = everything.index(beat)
        body = {"text": beat.text, "model_id": model}
        if voice_settings:
            body["voice_settings"] = voice_settings
        # Neighbouring lines keep the delivery continuous across separate requests
        if position > 0:
            body["previous_text"] = everything[position - 1].text
        if position + 1 < len(everything):
            body["next_text"] = everything[position + 1].text
        request = urllib.request.Request(
            f"https://api.elevenlabs.io/v1/text-to-speech/{voice}?output_format=mp3_44100_128",
            data=json.dumps(body).encode(),
            headers={
                "xi-api-key": key,
                "Content-Type": "application/json",
                "Accept": "audio/mpeg",
                "User-Agent": "narrate/0.1",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                audio = response.read()
        except urllib.error.HTTPError as error:
            detail = error.read().decode(errors="replace")[:600]
            raise SystemExit(f"ElevenLabs refused {beat.label} ({error.code}): {detail}")
        final, raw = files(beat)
        raw.parent.mkdir(parents=True, exist_ok=True)
        raw.write_bytes(audio)
        print(f"  {beat.label}  {duration(raw):.1f}s")

    # The playable file is always rebuilt from the untouched download, so the pitch
    # can be changed as often as you like without another request
    for beat in ours:
        final, raw = files(beat)
        if not raw.exists():
            final.rename(raw)  # made before the downloads were kept
        # A take sometimes starts or stops in mid-sound, which clicks against the
        # silence around it. A fade too short to hear takes the click away.
        fade = 0.03
        filters = [f"afade=t=in:d={fade}", f"afade=t=out:st={max(duration(raw) - fade, 0):.3f}:d={fade}"]
        if pitch:
            ratio = 2 ** (pitch / 12)
            # Play it faster to raise the pitch, then slow it back to the same length
            filters.insert(0, f"asetrate=44100*{ratio:.5f},aresample=44100,atempo={1 / ratio:.5f}")
        subprocess.run(
            ["ffmpeg", "-v", "error", "-y", "-i", str(raw), "-af", ",".join(filters),
             "-codec:a", "libmp3lame", "-q:a", "0", str(final)],
            check=True,
        )
    if pitch:
        print(f"elevenlabs: pitch {pitch:+g} semitones on {len(ours)} lines")
    prune(scene_file, beats, "say")


def prune(scene_file: Path, beats: list[Beat], engine: str):
    """Delete placeholder files whose line was edited away or now has better audio."""
    for clip in {beat.clip for beat in beats}:
        wanted = set()
        for beat in beats:
            audio = find_audio(scene_file, beat)
            if beat.clip == clip and audio is not None:
                wanted.add(audio.name)
        for path in (scene_file.parent / "audio" / clip).glob(f"{engine}-*.mp3"):
            if path.name not in wanted:
                path.unlink()


def cut_takes(scene_file: Path, clips: dict[str, list[Beat]], model_name: str):
    """Cut the long takes in audio/takes/ into one file per narration line.

    A take can be the whole script, a part of it or a single clip, under any file
    name: Whisper transcribes it (on this machine), the transcript is matched to the
    script to see which lines it holds, and each cut goes in the middle of the pause
    between two lines. Where two takes hold the same line, the newer file wins, so a
    line is replaced by dropping in a new take of just that line.
    """
    import numpy as np
    from faster_whisper import WhisperModel

    folder = scene_file.parent / "audio" / "takes"
    takes = sorted(
        (path for path in folder.glob("*") if path.suffix.lower() in RECORDED),
        key=lambda path: (path.stat().st_mtime, path.name),  # oldest first: the newest is cut last
    )
    if not takes:
        raise SystemExit(f"Put your audio files in {folder} first.")
    beats = [beat for group in clips.values() for beat in group]
    script = [(index, word) for index, beat in enumerate(beats) for word in spoken(beat.text)]
    model = WhisperModel(
        model_name,
        device="cpu",
        compute_type="int8",
        download_root=str(Path(__file__).resolve().parent / ".cache" / "whisper"),
    )
    rate, hop = 16000, 160  # the loudness curve has one value every 10ms
    done = {}

    for take in takes:
        # Decoded here, not by Whisper: its own reader does not work with this av version
        raw = subprocess.run(
            ["ffmpeg", "-v", "error", "-i", str(take), "-f", "f32le", "-ac", "1", "-ar", str(rate), "-"],
            capture_output=True,
        ).stdout
        samples = np.frombuffer(raw, dtype=np.float32)
        segments, _ = model.transcribe(samples, language="en", word_timestamps=True)
        words = [(w, word.start, word.end) for seg in segments for word in seg.words for w in spoken(word.word)]
        blocks = difflib.SequenceMatcher(
            None, [word for _, word in script], [word for word, _, _ in words], autojunk=False
        ).get_matching_blocks()
        heard: dict[int, list[int]] = {}  # line -> positions in the transcript of its matched words
        matched = set()  # positions in the script of the words that were heard
        for a, b, size in blocks:
            for k in range(size):
                heard.setdefault(script[a + k][0], []).append(b + k)
                matched.add(a + k)
        sizes = [len(spoken(beat.text)) for beat in beats]
        held = [i for i in sorted(heard) if len(heard[i]) >= 0.5 * sizes[i]]
        # Keep the longest unbroken run of lines: stray matches elsewhere are noise
        runs, run = [], []
        for i in held:
            run = run + [i] if run and i == run[-1] + 1 else [i]
            runs.append(run)
        lines = max(runs, key=len, default=[])
        if not lines:
            print(f"{take.name}: could not match it to the script")
            continue

        frames = len(samples) // hop
        loud = np.sqrt((samples[: frames * hop].reshape(frames, hop) ** 2).mean(axis=1))
        quiet = loud < 0.1 * np.percentile(loud, 90)

        def pause(start: float, end: float) -> float:
            """Middle of the longest silence between two times, in seconds."""
            lo, hi = max(int(start * 100), 0), min(int(end * 100) + 1, frames)
            best, run_start = None, None
            for f in range(lo, hi + 1):
                if f < hi and quiet[f]:
                    run_start = f if run_start is None else run_start
                elif run_start is not None:
                    if best is None or f - run_start > best[1] - best[0]:
                        best = (run_start, f)
                    run_start = None
            if best is None:
                return (lo + int(np.argmin(loud[lo:hi]))) / 100
            return (best[0] + best[1]) / 200

        # A take may say more than its lines: words since cut from the script, or a
        # stray sentence. Speech outside the first and last line is left out, unless
        # it is no more than the words of that line that went unrecognised.
        first, last = lines[0], lines[-1]
        line_start = min(k for k, (i, _) in enumerate(script) if i == first)
        line_end = max(k for k, (i, _) in enumerate(script) if i == last)
        first_heard = min(a for a, (i, _) in enumerate(script) if i == first and a in matched)
        last_heard = max(a for a, (i, _) in enumerate(script) if i == last and a in matched)
        opening, closing = min(heard[first]), max(heard[last])

        def own(unheard: list[str], nearby: list[str]) -> int:
            """How many transcript words next to a line are that line's unrecognised words.
            Letters are counted, not words: Whisper splits names ("EgoSwarm" as "ego swarm")."""
            budget, count = (sum(map(len, unheard)) + 2 if unheard else 0), 0
            for word in nearby:
                budget -= len(word)
                if budget < 0:
                    break
                count += 1
            return count

        unheard_before = own(
            [word for _, word in script[line_start:first_heard]], [words[k][0] for k in range(opening - 1, -1, -1)]
        )
        unheard_after = own(
            [word for _, word in script[last_heard + 1 : line_end + 1]], [words[k][0] for k in range(closing + 1, len(words))]
        )
        def onset(begins: float, ends: float) -> float:
            """Start of a word, moved past any pause Whisper counted as part of it."""
            f, last = int(begins * 100), min(int(ends * 100), frames - 1)
            while f < last and quiet[f]:
                f += 1
            return max(begins, f / 100)

        cuts = [0.0]
        if opening > unheard_before:
            cuts = [pause(words[opening - unheard_before - 1][1], words[opening - unheard_before][2])]
        for i, j in zip(lines, lines[1:]):
            cuts.append(pause(words[max(heard[i])][1], words[min(heard[j])][2]))
        if len(words) - 1 - closing > unheard_after:
            cuts.append(pause(words[closing + unheard_after][1], words[closing + unheard_after + 1][2]))
        else:
            cuts.append(frames / 100)

        print(f"{take.name}: {beats[lines[0]].label} to {beats[lines[-1]].label}, {len(lines)} lines")
        # Cut from an uncompressed copy: seeking inside an mp3 lands in the wrong place
        scratch = tempfile.TemporaryDirectory()
        wav = Path(scratch.name) / "take.wav"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(take), "-ac", "1", str(wav)], check=True)
        for i, start, end in zip(lines, cuts, cuts[1:]):
            beat = beats[i]
            said = [(word, onset(begins, ends)) for word, begins, ends in words if start <= begins < end]
            # Trim the silence at both ends, leaving a breath of room around the voice
            voiced = np.flatnonzero(~quiet[int(start * 100) : int(end * 100)])
            # A generated take can end with a stray burst after the last word: a click,
            # or the first sound of the next line. A short sound after a pause, with no
            # word heard in it, is left out rather than kept as the end of the line.
            last_word = max((begins for _, begins in said), default=start) - start
            while len(voiced) > 1:
                pauses = np.flatnonzero(np.diff(voiced) > 25)  # silences over 0.25s
                if not len(pauses):
                    break
                tail = voiced[pauses[-1] + 1 :]
                if len(tail) > 15 or tail[0] / 100 <= last_word + 0.1:
                    break  # over 0.15s of sound, or a word starts in it: real speech
                voiced = voiced[: pauses[-1] + 1]
            if len(voiced):
                start, end = start + max(voiced[0] / 100 - 0.06, 0), min(start + voiced[-1] / 100 + 0.15, end)
            out = scene_file.parent / "audio" / beat.clip / f"{beat.number:02d}.flac"
            out.parent.mkdir(parents=True, exist_ok=True)
            for other in out.parent.glob(f"{beat.number:02d}.*"):
                other.unlink()
            fade = 0.02
            subprocess.run(
                ["ffmpeg", "-v", "error", "-y", "-ss", f"{start:.3f}", "-to", f"{end:.3f}", "-i", str(wav),
                 "-af", f"afade=t=in:d={fade},afade=t=out:st={max(end - start - fade, 0):.3f}:d={fade}",
                 "-ac", "1", str(out)],
                check=True,
            )
            # When each word falls in the cut line, for self.until("words") in a scene
            out.with_suffix(".words.json").write_text(
                json.dumps([[word, round(max(begins - start, 0.0), 3)] for word, begins in said]), encoding="utf-8"
            )
            match = len(heard[i]) / sizes[i]
            flag = "" if match >= 0.65 else f"   <- only {match:.0%} of its words recognised, worth a listen"
            print(f"  {beat.label:18}{end - start:5.1f}s{flag}")
            done[i] = take.name
        scratch.cleanup()

    missing = [beat.label for i, beat in enumerate(beats) if i not in done]
    print(f"\n{len(done)} of {len(beats)} lines cut from your takes")
    if missing:
        print("not found in any take: " + ", ".join(missing))


def caption_chunks(text: str, limit: int = 84) -> list[str]:
    chunks = []
    for sentence in re.split(r"(?<=[.!?])\s+", text):
        line = ""
        for word in sentence.split():
            if line and len(line) + 1 + len(word) > limit:
                chunks.append(line)
                line = word
            else:
                line = f"{line} {word}".strip()
        if line:
            chunks.append(line)
    return chunks


def srt_time(seconds: float) -> str:
    millis = round(seconds * 1000)
    return f"{millis // 3600000:02d}:{millis // 60000 % 60:02d}:{millis // 1000 % 60:02d},{millis % 1000:03d}"


# How the joined video sounds. Loudness is measured as heard on two speakers, and
# -14 LUFS is the level YouTube plays at: quieter uploads are left quiet, louder
# ones are turned down.
LOUDNESS = -14.0
MUSIC_UNDER_VOICE = 15.0  # dB, before the music dips a further 5 or so under speech
EVEN_OUT = "acompressor=threshold=0.2:ratio=2.5:attack=3:release=80:makeup=1"
DIP = "sidechaincompress=threshold=0.03:ratio=1.4:attack=200:release=1500:makeup=1"


def loudness(source: list[str], filters: str = "anull") -> float:
    """Integrated loudness in LUFS of an ffmpeg input, after the given filters."""
    report = subprocess.run(
        ["ffmpeg", "-hide_banner", "-nostats", *source, "-vn", "-af", f"{filters},ebur128", "-f", "null", "-"],
        capture_output=True,
        text=True,
    ).stderr
    found = re.search(r"I:\s+(-?[\d.]+) LUFS", report[report.rfind("Integrated loudness"):])
    return float(found.group(1)) if found else -70.0


def find_music(scene_file: Path) -> Path | None:
    """The track in audio/music/, if there is one."""
    folder = scene_file.parent / "audio" / "music"
    tracks = sorted(path for path in folder.glob("*") if path.suffix.lower() in RECORDED)
    return tracks[0] if tracks else None


def join(scene_file: Path, clips: dict[str, list[Beat]], name: str, music: Path | None = None, folder: str = "videos"):
    if name in clips:
        # The joined video would be written over the clip it is made from
        raise SystemExit(f"join: '{name}' is also the name of a clip in {scene_file.name}. Pass another --name.")
    videos = (scene_file.parent / folder).resolve()
    order = [clip for clip in clips if (videos / f"{clip}.mp4").exists()]
    absent = [clip for clip, beats in clips.items() if beats and clip not in order]
    if not order:
        raise SystemExit(f"No rendered clips in {videos}. Render with: uv run manimgl {scene_file.name} -w -a")
    if absent:
        print(f"join: leaving out clips that are not rendered: {', '.join(absent)}")

    def has_audio(path):
        probe = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries", "stream=index", "-of", "csv=p=0", str(path)],
            capture_output=True,
            text=True,
        )
        return bool(probe.stdout.strip())

    silent = [clip for clip in order if not has_audio(videos / f"{clip}.mp4")]
    if silent and len(silent) != len(order):
        raise SystemExit(f"Some clips have sound and some do not, so they cannot be joined. Silent: {', '.join(silent)}")

    out = videos / f"{name}.mp4"
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as listing:
        for clip in order:
            listing.write(f"file '{videos / f'{clip}.mp4'}'\n")
    source = ["-f", "concat", "-safe", "0", "-i", listing.name]
    total = sum(duration(videos / f"{clip}.mp4") for clip in order)
    sound = "no sound"
    try:
        # The voice goes to both speakers; measured that way, it is first brought to
        # the level the settings above were tuned at, evened out, then raised to the
        # target with a limiter to catch the few peaks that would go over.
        both = "aresample=48000,aformat=channel_layouts=mono,pan=stereo|c0=c0|c1=c0"
        recorded = -70.0 if silent else loudness(source, both)
        if recorded <= -60:
            command = ["ffmpeg", "-v", "error", "-y", *source, "-c", "copy", str(out)]
        else:
            evened = f"{both},volume={-17.0 - recorded:.2f}dB,{EVEN_OUT}"
            lift = LOUDNESS - loudness(source, evened)
            voice = f"{evened},volume={lift:.2f}dB,alimiter=limit=0.79:attack=3:release=60:level=false"
            inputs, graph = list(source), f"[0:a]{voice}[mix]"
            sound = f"voice at {LOUDNESS:g} LUFS"
            if music:
                # A track shorter than the video starts again from the top
                bed_input = ["-t", f"{total:.3f}", "-i", str(music)]
                if duration(music) < total:
                    bed_input = ["-stream_loop", "-1", *bed_input]
                    print(f"join: {music.name} is shorter than the video, so it repeats")
                stereo = "aresample=48000,aformat=channel_layouts=stereo"
                gain = LOUDNESS - MUSIC_UNDER_VOICE - loudness(bed_input, stereo)
                fades = f"afade=t=in:d=2,afade=t=out:st={max(total - 5, 0):.3f}:d=5"
                inputs += bed_input
                graph = (
                    f"[0:a]{voice},asplit=2[voice][key];"
                    f"[1:a]{stereo},{fades},volume={gain:.2f}dB[bed];"
                    f"[bed][key]{DIP}[under];"
                    f"[voice][under]amix=inputs=2:normalize=0:duration=first,"
                    f"alimiter=limit=0.84:attack=3:release=60:level=false[mix]"
                )
                sound += f", {music.name} {MUSIC_UNDER_VOICE:g} dB under it"
            command = ["ffmpeg", "-v", "error", "-y", *inputs, "-filter_complex", graph,
                       "-map", "0:v", "-map", "[mix]", "-c:v", "copy", "-c:a", "aac", "-b:a", "256k", str(out)]
        subprocess.run(command, check=True)
    finally:
        os.unlink(listing.name)

    captions, offset = [], 0.0
    print(f"\n{'clip':16}{'starts':>8}{'length':>8}")
    for clip in order:
        length = duration(videos / f"{clip}.mp4")
        print(f"{clip:16}{clock(offset):>8}{length:7.1f}s")
        cues = videos / f"{clip}.cues.json"
        # A cue file older than its mp4 is from an earlier render. Clips rendered before cue
        # files were written after the movie can trail it by several seconds under load.
        if cues.exists() and cues.stat().st_mtime >= (videos / f"{clip}.mp4").stat().st_mtime - 60:
            for cue in json.loads(cues.read_text(encoding="utf-8")):
                if not cue["audio"]:
                    continue
                chunks = caption_chunks(cue["text"])
                letters = sum(len(chunk) for chunk in chunks)
                start = offset + cue["start"]
                for chunk in chunks:
                    end = start + cue["audio"] * len(chunk) / letters
                    captions.append((start, end, chunk))
                    start = end
        offset += length
    print(f"{'total':16}{'':8}{clock(offset):>8}")
    if sound != "no sound":
        print(f"sound: {sound}; measures {loudness(['-i', str(out)]):.1f} LUFS")
    credit = scene_file.parent / "audio" / "music" / "CREDIT.txt"
    if music and credit.exists():
        print(f"credit for the description: {credit.read_text(encoding='utf-8').strip()}")
    print(f"\n{out}")

    if captions:
        srt = out.with_suffix(".srt")
        srt.write_text(
            "".join(f"{i}\n{srt_time(a)} --> {srt_time(b)}\n{text}\n\n" for i, (a, b, text) in enumerate(captions, 1)),
            encoding="utf-8",
        )
        print(srt)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="narrate", description="Narration for the scene file in this folder.")
    parser.add_argument("--file", default="main.py", help="scene file (default: main.py in this folder)")
    commands = parser.add_subparsers(dest="command", required=True)

    script = commands.add_parser("script", help="print the narration with word counts and audio lengths")
    script.add_argument("--save", action="store_true", help="write it as plain text files in script/ to paste into a voice tool")
    script.add_argument("--limit", type=int, default=3000, help="most characters per saved file (default: 3000)")

    commands.add_parser("check", help="check that every self.until(\"words\") cue quotes words of its own line")

    say = commands.add_parser("say", help="placeholder voice for lines that have no audio (macOS `say`)")
    say.add_argument("clips", nargs="*", help="clips to do (default: all)")
    say.add_argument("--voice", help="a voice from `say -v '?'`")
    say.add_argument("--rate", type=int, default=165, help="words a minute (default: 165)")
    say.add_argument("--force", action="store_true", help="remake placeholders that already exist")

    eleven = commands.add_parser("elevenlabs", help="ElevenLabs voice for lines that have none yet")
    eleven.add_argument("clips", nargs="*", help="clips to do (default: all)")
    eleven.add_argument("--voice", help="voice id (default: ELEVENLABS_VOICE_ID)")
    eleven.add_argument("--model", help="model id (default: ELEVENLABS_MODEL, else eleven_multilingual_v2)")
    eleven.add_argument("--stability", type=float, help="0 to 1; lower is livelier and less even (default 0.5)")
    eleven.add_argument("--style", type=float, help="0 to 1; higher exaggerates the speaker's style (default 0)")
    eleven.add_argument("--similarity", type=float, help="0 to 1; how closely to stick to the original voice (default 0.75)")
    eleven.add_argument("--speed", type=float, help="1 is normal; below 1 is slower")
    eleven.add_argument("--pitch", type=float, help="semitones to shift the finished audio, e.g. 1 or -0.5; free to change")
    eleven.add_argument("--force", action="store_true", help="remake lines that already have ElevenLabs audio")
    eleven.add_argument("--dry-run", action="store_true", help="list what would be sent, send nothing")

    takes = commands.add_parser("takes", help="cut the long takes in audio/takes/ into one file per line")
    takes.add_argument("--model", default="small.en", help="Whisper model that finds the words (default: small.en)")

    joiner = commands.add_parser("join", help="join the rendered clips in file order, and write captions")
    joiner.add_argument("--name", help="output name (default: <folder>_draft)")
    joiner.add_argument("--music", help="track to play under the voice (default: the file in audio/music/)")
    joiner.add_argument("--no-music", action="store_true", help="leave the music out")
    joiner.add_argument("--videos", default="videos", help="folder holding the rendered clips (default: videos)")

    args = parser.parse_args(argv)
    scene_file = Path(args.file).resolve()
    if not scene_file.exists():
        print(f"{args.file} not found. Run this from a video folder, e.g. src/<video>/.")
        return 1
    clips = parse_beats(scene_file)

    if args.command == "script" and args.save:
        save_script(scene_file, clips, args.limit)
    elif args.command == "script":
        print_script(scene_file, clips)
    elif args.command == "check":
        return check_cues(scene_file, clips)
    elif args.command == "say":
        make_say(scene_file, selected(clips, args.clips), args.voice, args.rate, args.force)
    elif args.command == "elevenlabs":
        delivery = {
            "stability": args.stability,
            "style": args.style,
            "similarity_boost": args.similarity,
            "speed": args.speed,
        }
        make_elevenlabs(scene_file, clips, selected(clips, args.clips), args.voice, args.model, args.force, args.dry_run, delivery, args.pitch)
    elif args.command == "takes":
        cut_takes(scene_file, clips, args.model)
    elif args.command == "join":
        music = None if args.no_music else Path(args.music).resolve() if args.music else find_music(scene_file)
        if music and not music.exists():
            print(f"{music} not found.")
            return 1
        join(scene_file, clips, args.name or f"{scene_file.parent.name}_draft", music, args.videos)
    return 0


if __name__ == "__main__":
    sys.exit(main())
