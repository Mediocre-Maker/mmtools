"""Bake letter outlines for WordArt: open display fonts -> src/core/glyphs.json.

Baked once and committed so core SVG rendering works without loading display fonts.
Letters outside the baked set are traced on demand in the browser (src/browser/trace.ts)
or in the Node CLI (src/cli/node-glyphs.ts) from the same multilingual display font slots.

Usage:
  uv run --with fonttools --with skia-pathops python scripts/wordart-glyphs.py [cache folder]

Source fonts are downloaded into the cache folder (default /tmp/wordart-forge-font-cache)
and are not committed to Git. Sources and licenses: THIRD_PARTY_NOTICES.md.
"""
import json
import sys
import urllib.request
from pathlib import Path

import pathops
from fontTools.pens.svgPathPen import SVGPathPen
from fontTools.pens.transformPen import TransformPen
from fontTools.ttLib import TTFont
from fontTools.varLib import instancer

GOOGLE = "https://raw.githubusercontent.com/google/fonts/main/"
GALMURI = "https://cdn.jsdelivr.net/npm/galmuri@2/dist/"
LATIN = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789!?&"
KO = "게임과로봇에이아실험망치데모메커"
JA = "ゲームとロボット実験室"
ZH = "游戏和机器人实验室"
BLACK = {"wght": 900}

# face -> [(font file path, letters, variable axes)]
FACES = {
    "bubble": [
        ("ofl/bagelfatone/BagelFatOne-Regular.ttf", KO, None),
        ("ofl/modak/Modak-Regular.ttf", LATIN, None),
        ("ofl/mochiypopone/MochiyPopOne-Regular.ttf", JA, None),
        ("ofl/zcoolkuaile/ZCOOLKuaiLe-Regular.ttf", ZH, None),
    ],
    "heavy": [
        ("ofl/gasoekone/GasoekOne-Regular.ttf", KO, None),
        ("ofl/archivoblack/ArchivoBlack-Regular.ttf", LATIN, None),
        ("ofl/delagothicone/DelaGothicOne-Regular.ttf", JA, None),
        ("ofl/notosanssc/NotoSansSC[wght].ttf", ZH, BLACK),
    ],
    "brush": [
        ("ofl/eastseadokdo/EastSeaDokdo-Regular.ttf", KO, None),
        ("apache/permanentmarker/PermanentMarker-Regular.ttf", LATIN, None),
        ("ofl/yujiboku/YujiBoku-Regular.ttf", JA, None),
        ("ofl/mashanzheng/MaShanZheng-Regular.ttf", ZH, None),
    ],
    "slash": [
        ("ofl/blackhansans/BlackHanSans-Regular.ttf", KO, None),
        ("ofl/bangers/Bangers-Regular.ttf", LATIN, None),
        ("ofl/reggaeone/ReggaeOne-Regular.ttf", JA, None),
        ("ofl/zcoolqingkehuangyou/ZCOOLQingKeHuangYou-Regular.ttf", ZH, None),
    ],
    "serif": [
        ("ofl/hahmlet/Hahmlet[wght].ttf", KO, BLACK),
        ("ofl/cinzeldecorative/CinzelDecorative-Black.ttf", LATIN, None),
        ("ofl/kaiseiopti/KaiseiOpti-Bold.ttf", JA, None),
        ("ofl/notoserifsc/NotoSerifSC[wght].ttf", ZH, BLACK),
    ],
    "italic": [
        ("ofl/songmyung/SongMyung-Regular.ttf", KO, None),
        ("ofl/playfairdisplay/PlayfairDisplay-Italic[wght].ttf", LATIN, BLACK),
        ("ofl/pottaone/PottaOne-Regular.ttf", JA, None),
        ("ofl/zcoolxiaowei/ZCOOLXiaoWei-Regular.ttf", ZH, None),
    ],
    "sign": [
        ("ofl/jua/Jua-Regular.ttf", KO, None),
        ("ofl/righteous/Righteous-Regular.ttf", LATIN, None),
        ("ofl/mochiypopone/MochiyPopOne-Regular.ttf", JA, None),
        ("ofl/zcoolkuaile/ZCOOLKuaiLe-Regular.ttf", ZH, None),
    ],
    "pixel": [
        ("Galmuri11-Bold.ttf", KO, None),
        ("ofl/pressstart2p/PressStart2P-Regular.ttf", LATIN, None),
        ("ofl/dotgothic16/DotGothic16-Regular.ttf", JA + ZH, None),
    ],
}

BOX, WIDEST = 100, 112
PIXEL_EM = {"Galmuri11-Bold.ttf": 12, "PressStart2P-Regular.ttf": 8, "DotGothic16-Regular.ttf": 16}


def fetch(cache: Path, name: str) -> Path:
    file = cache / Path(name).name
    if not file.exists():
        url = (GOOGLE if "/" in name else GALMURI) + name.replace("[", "%5B").replace("]", "%5D")
        cache.mkdir(parents=True, exist_ok=True)
        file.write_bytes(urllib.request.urlopen(url, timeout=60).read())
        print("downloaded", file.name)
    return file


def number(v: float) -> str:
    return f"{round(v, 1):g}"


def bake(font: TTFont, ch: str, pixel_em: int | None):
    glyphs = font.getGlyphSet()
    shape = pathops.Path()
    glyphs[font.getBestCmap()[ord(ch)]].draw(shape.getPen(glyphSet=glyphs))
    shape.simplify(fix_winding=True, keep_starting_points=False)
    x0, y0, x1, y1 = shape.bounds
    k = pixel_em / font["head"].unitsPerEm if pixel_em else min(BOX / (y1 - y0), WIDEST / (x1 - x0))
    svg = SVGPathPen(None, ntos=number)
    shape.draw(TransformPen(svg, (k, 0, 0, -k, -x0 * k, y1 * k)))
    return [svg.getCommands(), round((x1 - x0) * k, 1), round((y1 - y0) * k, 1)]


def main() -> None:
    cache = Path(sys.argv[1] if len(sys.argv) > 1 else "/tmp/wordart-forge-font-cache")
    out: dict[str, dict[str, list]] = {}
    for face, sources in FACES.items():
        out[face] = {}
        for name, letters, axes in sources:
            font = TTFont(fetch(cache, name))
            if axes:
                font = instancer.instantiateVariableFont(font, axes)
            have = font.getBestCmap()
            for ch in letters:
                if ord(ch) in have and ch not in out[face]:
                    out[face][ch] = bake(font, ch, PIXEL_EM.get(Path(name).name) if face == "pixel" else None)
        missing = "".join(c for c in dict.fromkeys(LATIN + KO + JA + ZH) if c not in out[face]) or "none"
        print(face, len(out[face]), "letters; missing", missing)
    dest = Path(__file__).resolve().parent.parent / "src/core/glyphs.json"
    rows = [
        f'"{f}":{{\n'
        + ",\n".join(f"{json.dumps(c, ensure_ascii=False)}:{json.dumps(g, separators=(',', ':'))}" for c, g in t.items())
        + "\n}"
        for f, t in out.items()
    ]
    dest.write_text("{" + ",\n".join(rows) + "}\n", encoding="utf-8")
    print(dest.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
