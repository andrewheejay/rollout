"""Cut the rendered stills in videos/ to the sizes YouTube asks for, into videos/final/.

Profile picture: 800 x 800, shown in a circle.
Banner: 2560 x 1440. Phones show only the middle 1546 x 423, desktop the middle strip
across the full width, televisions the whole image.
"""

from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
OUT = HERE / "videos" / "final"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for still in sorted((HERE / "videos").glob("*.png")):
        image = Image.open(still).convert("RGB")
        width, height = image.size
        if still.stem.startswith("avatar"):
            left = (width - height) // 2
            image = image.crop((left, 0, left + height, height)).resize((800, 800), Image.LANCZOS)
        else:
            image = image.resize((2560, 1440), Image.LANCZOS)
        image.save(OUT / still.name, optimize=True)
        print(f"{still.name}: {image.width} x {image.height}, {(OUT / still.name).stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
