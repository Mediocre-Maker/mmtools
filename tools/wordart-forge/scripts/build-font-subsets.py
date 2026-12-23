"""Build self-contained offline display font subsets for WordArt Forge.

Generates:
  - web/src/fonts/wf-*.woff2  (bundled into the static web demo, kept well under 2 MiB total)
  - assets/fonts/wf-*.ttf     (loaded by the Node CLI rasterizer and glyph tracer)

Usage:
  uv run --offline --with fonttools --with brotli python3 scripts/build-font-subsets.py [cache folder]

Renamed internal font family names (WF <Face> <Script>) comply with SIL OFL-1.1
Reserved Font Name rules for modified subsetted versions.
"""
import io
import sys
import urllib.request
from pathlib import Path

from fontTools.subset import Options, Subsetter
from fontTools.ttLib import TTFont
from fontTools.varLib import instancer

GOOGLE = "https://raw.githubusercontent.com/google/fonts/main/"
GALMURI = "https://cdn.jsdelivr.net/npm/galmuri@2/dist/"

LATIN_CHARS = "".join(chr(c) for c in range(0x20, 0x7F)) + "¡¿«»—–…•©®™°±×÷€£¥¢"

KO_CHARS = "".join(
    dict.fromkeys(
        "게임과로봇에이아실험망치데모메커워드아트포지글자합성기스타일팔레트색상섞기저장복사다운로드"
        "안녕하세요반갑습니다환영합니다사랑행복꿈희망미래세계우주별빛불꽃번개네온크롬픽셀오락실버튼"
        "조이스틱배지활자모자이크입체발광선콜라주디자인코드소프트웨어인공지능음성합성클론웹브라우저"
        "만들기창작공방도구프로젝트오픈소스무료빠른강력한재미있는새로운최고완벽성공시작끝출발도전"
        "가나다라마바사아자차카타파하거너더러머버서어저처커터퍼허고노도로모보소오조초코토포호"
        "구누두루무부수우주추쿠투푸후그느드르므브스으즈츠크트프흐기니디리미비시이지치키티피히"
        "개내대래매배새애재채캐태패해게네데레메베세에제체케테페헤과와왜외웨위유의권원월일년시분초"
        "이가의는을에하한고로으로와도만에서부터까지보다처럼같이마다"
    )
)

JA_CHARS = "".join(
    dict.fromkeys(
        "".join(chr(c) for c in range(0x3041, 0x3097))
        + "".join(chr(c) for c in range(0x30A1, 0x30FB))
        + "ー・！？＆"
        + "実験室文字合成器色形光音電磁気機械回路画面東京大阪京都日本韓国英語中国語"
        + "世界宇宙星炎雷虹夢希望未来創造工房道具新最高人間友達音楽映画漫画猫犬花木森"
        + "山川海空天地春夏秋冬朝昼夜今日明日戦勝魔法冒険勇者魔王宝竜神力気"
    )
)

ZH_CHARS = "".join(
    dict.fromkeys(
        "游戏和机器人实验室拼贴字合成器文字工具设计代码开源软件人工智能语音克隆网页浏览器创意工坊项目"
        "你好欢迎谢谢再见世界宇宙星光火焰闪电霓虹镀铬像素街机按钮摇杆徽章剪报马赛克立体发光线"
        "快乐幸福梦想希望未来朋友音乐电影漫画猫狗花木森林山水天地春夏秋冬早晚今天明天昨天"
        "战斗胜利魔法宝藏冒险英雄超级无敌酷炫棒赞爱喜欢美快慢高低大小新旧黑白红蓝绿黄紫金银铜"
        "铁火水风雷电云雨雪龙虎飞神力气中心国大中小上下左右前后内外多少好坏真假明暗强弱开关"
        "启动停止保存复制下载导入导出随机颜色样式字体语言背景透明的是一不了有和人这中大为上个"
    )
)

# (source file, output stem, internal family name, charset, variable axes, emit_woff2, emit_ttf)
SPECS = [
    # Korean display fonts (web uses mm-galmuri11-ko.woff2 for pixel KO; CLI uses Galmuri11-Bold TTF)
    ("ofl/bagelfatone/BagelFatOne-Regular.ttf", "wf-bubble-ko", "WF Bubble KO", KO_CHARS, None, True, True),
    ("ofl/gasoekone/GasoekOne-Regular.ttf", "wf-heavy-ko", "WF Heavy KO", KO_CHARS, None, True, True),
    ("ofl/eastseadokdo/EastSeaDokdo-Regular.ttf", "wf-brush-ko", "WF Brush KO", KO_CHARS, None, True, True),
    ("ofl/blackhansans/BlackHanSans-Regular.ttf", "wf-slash-ko", "WF Slash KO", KO_CHARS, None, True, True),
    ("ofl/hahmlet/Hahmlet[wght].ttf", "wf-serif-ko", "WF Serif KO", KO_CHARS, {"wght": 900}, True, True),
    ("ofl/songmyung/SongMyung-Regular.ttf", "wf-italic-ko", "WF Italic KO", KO_CHARS, None, True, True),
    ("ofl/jua/Jua-Regular.ttf", "wf-sign-ko", "WF Sign KO", KO_CHARS, None, True, True),
    ("Galmuri11-Bold.ttf", "wf-pixel-ko", "WF Pixel KO", KO_CHARS + LATIN_CHARS, None, False, True),
    # Latin / English display fonts
    ("ofl/modak/Modak-Regular.ttf", "wf-bubble-en", "WF Bubble EN", LATIN_CHARS, None, True, True),
    ("ofl/archivoblack/ArchivoBlack-Regular.ttf", "wf-heavy-en", "WF Heavy EN", LATIN_CHARS, None, True, True),
    ("apache/permanentmarker/PermanentMarker-Regular.ttf", "wf-brush-en", "WF Brush EN", LATIN_CHARS, None, True, True),
    ("ofl/bangers/Bangers-Regular.ttf", "wf-slash-en", "WF Slash EN", LATIN_CHARS, None, True, True),
    ("ofl/cinzeldecorative/CinzelDecorative-Black.ttf", "wf-serif-en", "WF Serif EN", LATIN_CHARS, None, True, True),
    ("ofl/playfairdisplay/PlayfairDisplay-Italic[wght].ttf", "wf-italic-en", "WF Italic EN", LATIN_CHARS, {"wght": 900}, True, True),
    ("ofl/righteous/Righteous-Regular.ttf", "wf-sign-en", "WF Sign EN", LATIN_CHARS, None, True, True),
    ("ofl/pressstart2p/PressStart2P-Regular.ttf", "wf-pixel-en", "WF Pixel EN", LATIN_CHARS, None, True, True),
    # Japanese display fonts (Mochiy Pop One is shared by bubble JA and sign JA)
    ("ofl/mochiypopone/MochiyPopOne-Regular.ttf", "wf-mochiypop-ja", "WF Mochiy JA", JA_CHARS, None, True, True),
    ("ofl/delagothicone/DelaGothicOne-Regular.ttf", "wf-heavy-ja", "WF Heavy JA", JA_CHARS, None, True, True),
    ("ofl/yujiboku/YujiBoku-Regular.ttf", "wf-brush-ja", "WF Brush JA", JA_CHARS, None, True, True),
    ("ofl/reggaeone/ReggaeOne-Regular.ttf", "wf-slash-ja", "WF Slash JA", JA_CHARS, None, True, True),
    ("ofl/kaiseiopti/KaiseiOpti-Bold.ttf", "wf-serif-ja", "WF Serif JA", JA_CHARS, None, True, True),
    ("ofl/pottaone/PottaOne-Regular.ttf", "wf-italic-ja", "WF Italic JA", JA_CHARS, None, True, True),
    # Shared Japanese + Chinese pixel font
    ("ofl/dotgothic16/DotGothic16-Regular.ttf", "wf-dotgothic-jazh", "WF Pixel JAZH", JA_CHARS + ZH_CHARS, None, True, True),
    # Simplified Chinese display fonts (ZCOOL KuaiLe is shared by bubble ZH and sign ZH)
    ("ofl/zcoolkuaile/ZCOOLKuaiLe-Regular.ttf", "wf-zcoolkuaile-zh", "WF KuaiLe ZH", ZH_CHARS, None, True, True),
    ("ofl/notosanssc/NotoSansSC[wght].ttf", "wf-heavy-zh", "WF Heavy ZH", ZH_CHARS, {"wght": 900}, True, True),
    ("ofl/mashanzheng/MaShanZheng-Regular.ttf", "wf-brush-zh", "WF Brush ZH", ZH_CHARS, None, True, True),
    ("ofl/zcoolqingkehuangyou/ZCOOLQingKeHuangYou-Regular.ttf", "wf-slash-zh", "WF Slash ZH", ZH_CHARS, None, True, True),
    ("ofl/notoserifsc/NotoSerifSC[wght].ttf", "wf-serif-zh", "WF Serif ZH", ZH_CHARS, {"wght": 900}, True, True),
    ("ofl/zcoolxiaowei/ZCOOLXiaoWei-Regular.ttf", "wf-italic-zh", "WF Italic ZH", ZH_CHARS, None, True, True),
]


def fetch(cache: Path, name: str) -> Path:
    file = cache / Path(name).name
    if not file.exists():
        url = (GOOGLE if "/" in name else GALMURI) + name.replace("[", "%5B").replace("]", "%5D")
        cache.mkdir(parents=True, exist_ok=True)
        file.write_bytes(urllib.request.urlopen(url, timeout=60).read())
        print("downloaded", file.name)
    return file


def rename_font(font: TTFont, family: str) -> None:
    ps_name = family.replace(" ", "")
    name_table = font["name"]
    # Remove typographic family/subfamily records so browsers/fontdb match cleanly on weight 400 regular.
    name_table.names = [r for r in name_table.names if r.nameID not in (1, 2, 3, 4, 6, 16, 17, 21, 22)]
    for platform_id, plat_enc_id, lang_id in ((3, 1, 0x409), (1, 0, 0)):
        name_table.setName(family, 1, platform_id, plat_enc_id, lang_id)
        name_table.setName("Regular", 2, platform_id, plat_enc_id, lang_id)
        name_table.setName(f"{ps_name}-Regular", 3, platform_id, plat_enc_id, lang_id)
        name_table.setName(family, 4, platform_id, plat_enc_id, lang_id)
        name_table.setName(f"{ps_name}-Regular", 6, platform_id, plat_enc_id, lang_id)
    if "OS/2" in font:
        os2 = font["OS/2"]
        os2.usWeightClass = 400
        # Clear italic (bit 0) and bold (bit 5), set regular (bit 6).
        os2.fsSelection = (os2.fsSelection & ~((1 << 0) | (1 << 5))) | (1 << 6)
    if "head" in font:
        # Clear bold (bit 0) and italic (bit 1) flags.
        font["head"].macStyle &= ~0b11


def build_subset(path: Path, chars: str, axes: dict | None, family: str) -> TTFont:
    font = TTFont(path)
    if axes:
        font = instancer.instantiateVariableFont(font, axes)
    opts = Options()
    opts.layout_features = []
    opts.name_IDs = [0, 1, 2, 3, 4, 5, 6, 13, 14]
    opts.name_legacy = True
    opts.drop_tables += ["FFTM"]
    sub = Subsetter(options=opts)
    sub.populate(text=chars)
    sub.subset(font)
    rename_font(font, family)
    return font


def main() -> None:
    cache = Path(sys.argv[1] if len(sys.argv) > 1 else "/tmp/wordart-forge-font-cache")
    root = Path(__file__).resolve().parent.parent
    web_dir = root / "web/src/fonts"
    cli_dir = root / "assets/fonts"
    web_dir.mkdir(parents=True, exist_ok=True)
    cli_dir.mkdir(parents=True, exist_ok=True)

    woff2_total = 0
    ttf_total = 0
    print(f"Charsets: latin={len(LATIN_CHARS)}, ko={len(KO_CHARS)}, ja={len(JA_CHARS)}, zh={len(ZH_CHARS)}")
    for src_name, stem, family, chars, axes, emit_woff2, emit_ttf in SPECS:
        src_path = fetch(cache, src_name)
        if emit_ttf:
            ttf_font = build_subset(src_path, chars, axes, family)
            ttf_path = cli_dir / f"{stem}.ttf"
            ttf_font.flavor = None
            ttf_font.save(ttf_path)
            sz = ttf_path.stat().st_size
            ttf_total += sz
        else:
            sz = 0
        wsz = 0
        if emit_woff2:
            woff_font = build_subset(src_path, chars, axes, family)
            buf = io.BytesIO()
            woff_font.flavor = "woff2"
            woff_font.save(buf)
            woff_path = web_dir / f"{stem}.woff2"
            woff_path.write_bytes(buf.getvalue())
            wsz = buf.tell()
            woff2_total += wsz
        print(f"{stem:20} | {family:16} | woff2={wsz:7d} B | ttf={sz:7d} B")

    print(f"TOTAL web woff2 subsets: {woff2_total} bytes ({woff2_total / 1024:.1f} KiB = {woff2_total / (1024 * 1024):.3f} MiB)")
    print(f"TOTAL cli ttf subsets:   {ttf_total} bytes ({ttf_total / 1024:.1f} KiB = {ttf_total / (1024 * 1024):.3f} MiB)")


if __name__ == "__main__":
    main()
