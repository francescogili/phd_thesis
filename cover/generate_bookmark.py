"""
Bookmark / invitation to the defence, in the style of the cover (generate_cover.py):
radial gradient (black core, then dark red -> red -> olive -> blue -> orange arcs),
decomposed translucent cube, film grain, monospace text.

Proefschriftspecialist (information booklet, 4.3 and the example on page 22):
  * bookmark 70 x 230 mm
  * 3 mm bleed on all sides -> 76 x 236 mm
  * images at least 300 DPI

Date and time of the defence are those of the title page (title/title.tex).
The venue is not in the thesis: check VENUE below.

Options, as in generate_cover.py (each adds the same suffix to the output names):
    --smooth-black      no grain on the black part                        (_smooth)
    --saturation=F      colour saturation, 1 = as designed                 (_satF)
    --vector-text       text in the PDFs as real text, not pixels          (_vtext)
    --perspective       cube in true perspective (fitted to IMG_7010.jpg)   (_persp)
    --cube-grain=F      grain on the cube, 1 = as elsewhere, 0 = none     (_cubegrainF)
    --bg-grain=F        grain on everything but the cube, 1 = as designed   (_bggrainF)
    --dpi=N             resolution, default 300                           (_Ndpi)
    --out-dir=DIR       write the outputs into DIR (relative to this script)

Outputs:
  bookmark.png          incl. bleed
  bookmark.pdf          same, page = exact size incl. bleed, TrimBox set
  bookmark_print.pdf    same + crop marks outside the bleed
"""

import io
import os
import sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


def option(name, default):
    """Value of --name=value on the command line."""
    for a in sys.argv[1:]:
        if a.startswith(f"--{name}="):
            return type(default)(a.split("=", 1)[1])
    return default


SMOOTH_BLACK = "--smooth-black" in sys.argv
PERSPECTIVE = "--perspective" in sys.argv
VECTOR_TEXT = "--vector-text" in sys.argv
CUBE_GRAIN = option("cube-grain", 1.0)
BG_GRAIN = option("bg-grain", 1.0)
SATURATION = option("saturation", 1.0)
DPI = option("dpi", 300)
OUT_DIR = os.path.join(SCRIPT_DIR, option("out-dir", ""))
SUFFIX = (("_smooth" if SMOOTH_BLACK else "")
          + (f"_sat{SATURATION:g}" if SATURATION != 1.0 else "")
          + ("_vtext" if VECTOR_TEXT else "")
          + ("_persp" if PERSPECTIVE else "")
          + (f"_cubegrain{CUBE_GRAIN:g}" if CUBE_GRAIN != 1.0 else "")
          + (f"_bggrain{BG_GRAIN:g}" if BG_GRAIN != 1.0 else "")
          + (f"_{DPI}dpi" if DPI != 300 else ""))

AUTHOR = "Francesco Gili"
TITLE_LINES = ["Bayesian and Frequentist", "Perspectives in Three", "Statistical Inverse Problems"]
INVITATION = [
    "You are cordially invited",
    "to attend the public defence",
    "of my PhD thesis",
]
DATE_LINES = ["Friday, 4 December 2026", "at 15:00"]
VENUE = ["Aula Conference Centre", "TU Delft, Mekelweg 5, Delft"]

# ----------------------------------------------------------------------
# Print geometry
# ----------------------------------------------------------------------
W_MM, H_MM, BLEED_MM = 70.0, 230.0, 3.0
TOTAL_W_MM, TOTAL_H_MM = W_MM + 2 * BLEED_MM, H_MM + 2 * BLEED_MM
W = int(round(TOTAL_W_MM / 25.4 * DPI))
H = int(round(TOTAL_H_MM / 25.4 * DPI))

# design units as on the cover: 1024 units = 246 mm  (so text, grain and cube have the same size)
UNITS_PER_MM = 1024.0 / 246.0
K = W / (TOTAL_W_MM * UNITS_PER_MM)          # pixels per design unit
DW, DH = W / K, H / K                        # canvas in design units (~316 x 982)
CXB = DW / 2                                 # horizontal centre
print(f"bookmark {TOTAL_W_MM} x {TOTAL_H_MM} mm incl. bleed, {W} x {H} px at {DPI} DPI")


def out_path(filename):
    stem, ext = os.path.splitext(filename)
    return os.path.join(OUT_DIR, stem + SUFFIX + ext)


def P(x, y):
    return (x * K, y * K)


def get_mono_font(size):
    candidates = [
        r"C:\Windows\Fonts\consola.ttf",
        r"C:\Windows\Fonts\cour.ttf",
        r"C:\Windows\Fonts\lucon.ttf",
        "/System/Library/Fonts/Menlo.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    ]
    for path in candidates:
        if os.path.exists(path):
            font = ImageFont.truetype(path, size)
            font.path_ = path
            return font
    return ImageFont.load_default(size=size)


rng = np.random.default_rng(11)

# ----------------------------------------------------------------------
# 1. Radial-gradient background, same colour stops as the cover.
#    Centre above the top edge; distances stretched so the black core covers the
#    upper two thirds and the coloured arcs rise from the bottom.
#    As on the cover: floating point throughout, computed at 4 px per design unit,
#    blurred and enlarged, rounded (with dither) only at the end.
# ----------------------------------------------------------------------
GX, GY, STRETCH = CXB, 140.0, 1.3
LK = 4.0
lw, lh = int(round(DW * LK)), int(round(DH * LK))

xs = (np.arange(lw, dtype=np.float32) + 0.5) / LK
ys = (np.arange(lh, dtype=np.float32) + 0.5) / LK
dx, dy = np.meshgrid(xs - GX, ys - GY)
dist = np.sqrt(dx ** 2 + dy ** 2)
theta = np.arctan2(dy, dx)
wobble = 9.0 * np.sin(2.0 * theta + 1.1) + 6.0 * np.sin(3.0 * theta + 4.0) + 4.0 * np.sin(5.0 * theta + 2.3)
d = dist * STRETCH + wobble
del dx, dy, dist, theta, wobble

stops = [
    (0,    (12, 11, 13)),
    (640,  (13, 11, 14)),
    (700,  (28, 17, 22)),
    (762,  (118, 58, 74)),
    (840,  (177, 64, 68)),
    (960,  (124, 76, 66)),
    (1022, (110, 98, 114)),
    (1082, (70, 90, 168)),
    (1142, (76, 85, 146)),
    (1205, (158, 106, 88)),
    (1310, (222, 108, 58)),
    (1450, (228, 160, 88)),
    (2100, (232, 172, 98)),
]
positions = np.array([s[0] for s in stops], dtype=np.float32)
colors = np.array([s[1] for s in stops], dtype=np.float32)
dc = np.clip(d, positions[0], positions[-1] - 1e-3)
idx = np.clip(np.searchsorted(positions, dc, side="right") - 1, 0, len(stops) - 2)
t = ((dc - positions[idx]) / (positions[idx + 1] - positions[idx]))[..., None]
bg = colors[idx] * (1 - t) + colors[idx + 1] * t
del d, dc, idx, t

BG_LOW = [Image.fromarray(gaussian_filter(bg[..., c], sigma=6 * LK, mode="nearest"), "F") for c in range(3)]
del bg


def enlarge(img, y0, y1):
    """Rows y0:y1 of img bicubically enlarged to W x H (same pixels as enlarging all of it)."""
    sy = img.size[1] / H
    return np.asarray(img.resize((W, y1 - y0), Image.BICUBIC, box=(0, y0 * sy, img.size[0], y1 * sy)))

# ----------------------------------------------------------------------
# 2. The decomposed cube of the cover, scaled down and centred near the top
#    (4x supersampled edges, composited in floating point inside its bounding box)
# ----------------------------------------------------------------------
N, SLICE_W, SLANT = 11, 195.0, 0.35
CUBE_CX, CUBE_CY = 1168.85, 633.325          # cube centre in cover units
CUBE_S = 0.42                                # scale w.r.t. the cover
CUBE_AT = (CXB, 285.0)                       # where its centre goes on the bookmark


def place(x, y, cx=CUBE_CX, cy=CUBE_CY):
    return P(CUBE_AT[0] + (x - cx) * CUBE_S, CUBE_AT[1] + (y - cy) * CUBE_S)


def rot_place(x, y):
    # 180 degree rotation about the cube centre (as on the cover), then scale and move
    return place(2 * CUBE_CX - x, 2 * CUBE_CY - y)


def slice_poly(k):
    tlx, tly, h = 990.0 + 18.3 * k, 525.0 - 9.1 * k, 231.0 + 4.9 * k
    rise = SLANT * SLICE_W
    return [rot_place(tlx, tly), rot_place(tlx + SLICE_W, tly + rise),
            rot_place(tlx + SLICE_W, tly + rise + h), rot_place(tlx, tly + h)]


GLOW_RECT = [rot_place(1290, 692), rot_place(1150, 512)]

if PERSPECTIVE:
    # the cube of generate_cover.py --perspective: square slices of a real cube seen through a
    # pinhole camera fitted to IMG_7010.jpg; k = 0 farthest (pink), k = N-1 nearest (pale)
    THETA, CAM_D, EYE_Y, EYE_X = np.radians(-51.4), 4.06, -0.14, -0.50

    def _persp_quads():
        u = np.array([np.cos(THETA), 0.0, np.sin(THETA)])
        dd = np.array([-np.sin(THETA), 0.0, np.cos(THETA)])
        quads = []
        for k in range(N):
            s = 1 - 2 * k / (N - 1)
            quad = []
            for a, b in [(-1, 1), (1, 1), (1, -1), (-1, -1)]:
                p = s * dd + a * u + np.array([0.0, b, 0.0])
                z = p[2] + CAM_D
                quad.append(((p[0] - EYE_X) / z, -(p[1] - EYE_Y) / z))
            quads.append(quad)
        qx = [x for q in quads for x, _ in q]
        qy = [y for q in quads for _, y in q]
        scale = np.sqrt(378.0 * 390.25 / ((max(qx) - min(qx)) * (max(qy) - min(qy))))
        mx, my = (max(qx) + min(qx)) / 2, (max(qy) + min(qy)) / 2
        return [[((x - mx) * scale, (y - my) * scale) for x, y in q] for q in quads]

    PERSP = _persp_quads()                   # centred on (0, 0), cover units

    def slice_poly(k):
        return [place(x, y, 0.0, 0.0) for x, y in PERSP[k]]

    # glow on the farthest (pink) slice, same size as on the cover
    _fx = sum(x for x, _ in PERSP[0]) / 4
    _fy = sum(y for _, y in PERSP[0]) / 4
    GLOW_RECT = [place(_fx - 70, _fy - 90, 0.0, 0.0), place(_fx + 70, _fy + 90, 0.0, 0.0)]

back_rgb = np.array([255, 98, 105], dtype=np.float32)
front_rgb = np.array([150, 172, 212], dtype=np.float32)
back_alpha, front_alpha = 78, 32

# the cube is a layer over the background, as on the cover: a pixel becomes  bg * T + C,
# the glow is computed at 1 px per design unit; everything is put together strip by strip in 3b
pts = [p for k in range(N) for p in slice_poly(k)]
bx0, by0 = max(0, int(min(p[0] for p in pts)) - 2), max(0, int(min(p[1] for p in pts)) - 2)
bx1, by1 = min(W, int(max(p[0] for p in pts)) + 3), min(H, int(max(p[1] for p in pts)) + 3)
bw, bh = bx1 - bx0, by1 - by0
CUBE_T = np.ones((bh, bw, 1), dtype=np.float32)
CUBE_C = np.zeros((bh, bw, 3), dtype=np.float32)
SLICES = np.zeros((bh, bw, 1), dtype=np.float32)
SS = 4


def coverage(poly):
    x0 = max(bx0, int(min(x for x, _ in poly))); x1 = min(bx1, int(max(x for x, _ in poly)) + 2)
    y0 = max(by0, int(min(y for _, y in poly))); y1 = min(by1, int(max(y for _, y in poly)) + 2)
    m = Image.new("L", ((x1 - x0) * SS, (y1 - y0) * SS), 0)
    ImageDraw.Draw(m).polygon([((x - x0) * SS, (y - y0) * SS) for x, y in poly], fill=255)
    cov = (np.asarray(m.resize((x1 - x0, y1 - y0), Image.BOX), dtype=np.float32) / 255.0)[..., None]
    return cov, np.s_[y0 - by0:y1 - by0, x0 - bx0:x1 - bx0]


for k in range(N):
    blend = min(1.0, max(0.0, (k / (N - 1) - 0.55) / 0.45))
    col = back_rgb * (1 - blend) + front_rgb * blend
    alpha = int(back_alpha * (1 - blend) + front_alpha * blend) / 255.0
    cov, sl = coverage(slice_poly(k))
    a = cov * alpha
    CUBE_T[sl] *= 1 - a
    CUBE_C[sl] *= 1 - a
    CUBE_C[sl] += a * col
    SLICES[sl] += (1 - SLICES[sl]) * a
del cov, a

GLOW_RGB = np.array([255, 148, 152], dtype=np.float32)
(gx0, gy0), (gx1, gy1) = [(x / K, y / K) for x, y in GLOW_RECT]   # design units, 1 px each
g = np.zeros((int(round(DH)), int(round(DW))), dtype=np.float32)
g[int(round(min(gy0, gy1))):int(round(max(gy0, gy1))), int(round(min(gx0, gx1))):int(round(max(gx0, gx1)))] = 165 / 255.0
GLOW_LOW = Image.fromarray(gaussian_filter(g, sigma=28 * CUBE_S), "F")
del g

# ----------------------------------------------------------------------
# 3. Film grain (design resolution, enlarged, as on the cover)
# ----------------------------------------------------------------------
gw, gh = int(round(DW)), int(round(DH))
grain = rng.normal(0.0, 1.0, (gh, gw)).astype(np.float32)
GRAIN_LOW = Image.fromarray(gaussian_filter(grain, sigma=0.5) * 14, "F")
del grain

# ----------------------------------------------------------------------
# 3b. Rendering, in strips of rows (keeps the memory small at any DPI)
# ----------------------------------------------------------------------
LUMA = np.array([0.299, 0.587, 0.114], dtype=np.float32)
canvas = Image.new("RGB", (W, H))
STRIP = 256
for y0 in range(0, H, STRIP):
    y1 = min(H, y0 + STRIP)
    arr = np.stack([enlarge(ch, y0, y1) for ch in BG_LOW], axis=2)
    cube = np.zeros((y1 - y0, W, 1), dtype=np.float32)
    c0, c1 = max(y0, by0), min(y1, by1)
    if c0 < c1:
        part = arr[c0 - y0:c1 - y0, bx0:bx1]
        part *= CUBE_T[c0 - by0:c1 - by0]
        part += CUBE_C[c0 - by0:c1 - by0]
        cube[c0 - y0:c1 - y0, bx0:bx1] = SLICES[c0 - by0:c1 - by0]
    ga = enlarge(GLOW_LOW, y0, y1)[..., None]
    arr *= 1 - ga
    arr += ga * GLOW_RGB
    cube += (1 - cube) * ga

    weight = arr.mean(axis=2, keepdims=True) / 255.0      # luminance
    if SMOOTH_BLACK:
        # fade the grain out below the dark core (~0.05) so the black is a clean flat colour
        ramp = np.clip((weight - 0.07) / (0.22 - 0.07), 0.0, 1.0)
        weight = (0.55 + 0.85 * weight) * ramp * ramp * (3 - 2 * ramp)
    else:
        weight = 0.55 + 0.85 * weight
    if CUBE_GRAIN != 1.0 or BG_GRAIN != 1.0:
        # BG_GRAIN outside the cube, CUBE_GRAIN on it, blended by how much of the pixel is cube
        weight *= BG_GRAIN * (1 + (CUBE_GRAIN / BG_GRAIN - 1) * np.clip(cube / 0.3, 0, 1))
    arr += enlarge(GRAIN_LOW, y0, y1)[..., None] * weight

    if SATURATION != 1.0:
        # move every colour towards its own grey (Rec. 601 luma), keeping the brightness
        luma = (arr @ LUMA)[..., None]
        arr -= luma
        arr *= SATURATION
        arr += luma

    # round to 8 bit with +-0.5 dither, so no smooth gradient turns into steps
    arr += rng.random(arr.shape, dtype=np.float32) - 0.5
    canvas.paste(Image.fromarray(np.clip(np.rint(arr), 0, 255).astype(np.uint8), "RGB"), (0, y0))
del arr, cube, weight, CUBE_T, CUBE_C, SLICES

# ----------------------------------------------------------------------
# 4. Text, all on the black part
#    every text is also recorded in TEXTS (string, font, left x, baseline y, colour) in pixels,
#    to be written into the PDFs as real text with --vector-text
# ----------------------------------------------------------------------
if VECTOR_TEXT:                              # image without text for the PDFs, before the text is drawn
    buf = io.BytesIO()
    canvas.save(buf, "PNG", dpi=(DPI, DPI))
    img_bytes = buf.getvalue()
TEXTS = []
draw = ImageDraw.Draw(canvas)
f_author = get_mono_font(int(round(13 * K)))
f_title = get_mono_font(int(round(13 * K)))
f_text = get_mono_font(int(round(11 * K)))
f_date = get_mono_font(int(round(12.5 * K)))
WHITE, SOFT = (235, 235, 235), (205, 205, 205)


def lines(y, rows, font, fill, step):
    for row in rows:
        xy = P(CXB, y)
        draw.text(xy, row, font=font, fill=fill, anchor="ma")
        TEXTS.append((row, font, xy[0] - font.getlength(row) / 2, xy[1] + font.getmetrics()[0], fill))
        y += step
    return y


lines(68, [AUTHOR], f_author, SOFT, 0)
lines(128, TITLE_LINES, f_title, WHITE, 20)
y = lines(440, INVITATION, f_text, SOFT, 17)
y = lines(y + 22, DATE_LINES, f_date, WHITE, 19)
lines(y + 22, VENUE, f_text, SOFT, 17)

# ----------------------------------------------------------------------
# 5. Output (the PDFs embed the image losslessly)
# ----------------------------------------------------------------------
canvas.save(out_path("bookmark.png"), dpi=(DPI, DPI))
del canvas, draw
if not VECTOR_TEXT:
    with open(out_path("bookmark.png"), "rb") as f:
        img_bytes = f.read()

import fitz  # PyMuPDF

PT = 72 / 25.4
pw, ph, b = TOTAL_W_MM * PT, TOTAL_H_MM * PT, BLEED_MM * PT


def put_text(page, origin):
    """Write TEXTS as real text; origin = PDF position (pt) of the image's top-left corner."""
    for text, font, x, y, fill in TEXTS if VECTOR_TEXT else []:
        page.insert_text((origin[0] + x * 72 / DPI, origin[1] + y * 72 / DPI), text,
                         fontsize=font.size * 72 / DPI, fontname="mono", fontfile=font.path_,
                         color=tuple(c / 255 for c in fill))


doc = fitz.open()
page = doc.new_page(width=pw, height=ph)
page.insert_image(page.rect, stream=img_bytes)
put_text(page, (0, 0))
page.set_trimbox(fitz.Rect(b, b, pw - b, ph - b))
doc.save(out_path("bookmark.pdf"), deflate=True)

SLUG = 10 * PT
doc = fitz.open()
page = doc.new_page(width=pw + 2 * SLUG, height=ph + 2 * SLUG)
art = fitz.Rect(SLUG, SLUG, SLUG + pw, SLUG + ph)
page.insert_image(art, stream=img_bytes)
put_text(page, (art.x0, art.y0))
tr = fitz.Rect(art.x0 + b, art.y0 + b, art.x1 - b, art.y1 - b)
gap, ln = b + 1 * PT, 7 * PT
for x in (tr.x0, tr.x1):
    for ya, yb in ((tr.y0 - gap - ln, tr.y0 - gap), (tr.y1 + gap, tr.y1 + gap + ln)):
        page.draw_line((x, ya), (x, yb), color=(0, 0, 0), width=0.25)
for yy in (tr.y0, tr.y1):
    for xa, xb in ((tr.x0 - gap - ln, tr.x0 - gap), (tr.x1 + gap, tr.x1 + gap + ln)):
        page.draw_line((xa, yy), (xb, yy), color=(0, 0, 0), width=0.25)
page.set_bleedbox(art)
page.set_trimbox(tr)
doc.save(out_path("bookmark_print.pdf"), deflate=True)

print("done — saved", ", ".join(os.path.basename(out_path(f)) for f in
      ("bookmark.png", "bookmark.pdf", "bookmark_print.pdf")), "in", OUT_DIR)
