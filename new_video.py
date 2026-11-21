"""Start a new video: creates src/<name>/main.py with a starter scene.

Usage:  uv run new_video.py <name> [--duet]
"""

import argparse
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

STARTER = '''from manimlib import *
from raenimgl import *
from narration import Narrated
from random import seed

seed(41)
np.random.seed(41)


class intro(Narrated, InteractiveScene, Scene2D):
    def construct(self):

        ## Title
        title = Text("{name}", font_size=48)
        self.playw(FadeIn(title, shift=UP * 0.2))

        self.embed()
        ## Next beat
        self.playw(title.animate.to_edge(UP))
'''


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("name", help="folder name, e.g. softmax1")
    parser.add_argument("--duet", action="store_true",
                        help="put it in src/Duet/ (paper-study videos for work, not the channel)")
    args = parser.parse_args()
    name = args.name

    if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
        print("Name may only contain letters, digits, '_' and '-'.")
        return 1

    video_dir = ROOT / "src" / ("Duet" if args.duet else "") / name
    if video_dir.exists():
        print(f"{video_dir.relative_to(ROOT)} already exists.")
        return 1

    video_dir.mkdir(parents=True)
    (video_dir / "main.py").write_text(STARTER.format(name=name), encoding="utf-8")

    # manimgl only reads custom_config.yml from the folder it runs in
    config = ROOT / "custom_config.yml"
    if config.exists():
        os.symlink(os.path.relpath(config, video_dir), video_dir / "custom_config.yml")

    rel = video_dir.relative_to(ROOT)
    print(f"Created {rel}/main.py")
    print(f"  cd {rel} && uv run manimgl main.py intro")
    return 0


if __name__ == "__main__":
    sys.exit(main())
