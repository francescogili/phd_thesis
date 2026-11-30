"""
Recreation of a generative book-cover design, rendered as a print-ready cover
for Proefschriftspecialist (information booklet, chapter 4):

  * B5 softcover: back 170 mm + spine + front 170 mm wide, 240 mm high
  * 3 mm bleed on all sides  ->  (346 + spine + 6) x 246 mm
  * at least 300 DPI
  * crop marks "if possible" (book_cover_print.pdf)

The spine thickness depends on the page count and the paper: take it from the
calculator on their website (Spine thickness indicator) and pass it in mm:

    python generate_cover.py 12.5

Options (combine freely; each adds a suffix to the output names):
    --smooth-black      no grain on the black part                        (_smooth)
    --cube-grain=F      grain on the cube, 1 = as elsewhere, 0 = none     (_cubegrainF)
    --bg-grain=F        grain on everything but the cube, 1 = as designed   (_bggrainF)
    --dpi=N             resolution, default 300                           (_Ndpi)
    --perspective       cube in true perspective (fitted to IMG_7010.jpg)   (_persp)
    --saturation=F      colour saturation, 1 = as designed                 (_satF)
    --vector-text       text in the PDFs as real text, not pixels          (_vtext)
    --out-dir=DIR       write the outputs into DIR (relative to this script) instead of next to it
e.g.  python generate_cover.py 12.5 --smooth-black --cube-grain=0.35 --dpi=600

Outputs (next to this script):
  book_cover.png          full cover incl. bleed, 300 DPI
  book_cover.pdf          same, page = exact cover size incl. bleed, TrimBox set
  book_cover_print.pdf    same + crop marks (and spine marks) outside the bleed
  book_cover_guides.png   low-res preview with trim, spine and bleed lines (not for print)

Structure of the design (all coordinates below are in "design units": the
original 1536 x 1024 px canvas, whose height is mapped onto the full 246 mm):
 1. The entire background is ONE radial gradient centered off-canvas right
    (~(1320, 545)): near-black inside r~700, then concentric arcs of
    dark red -> red -> olive seam -> blue -> orange as distance grows.
 2. A "decomposed cube": ~10 translucent parallelogram slices (vertical
    left/right edges, top/bottom edges slanting down-right), stacked
    up-and-to-the-right, colored pale blue-gray at the back to pink at
    the front, with a soft glowing core.
 3. Film grain over the background and cube, before the text (see the options).
 4. Right-aligned monospace author + title on the black side.
The front-cover elements (cube, title, author) are centred on the front cover.
"""

import os
import sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter
from scipy.ndimage import gaussian_filter

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# ----------------------------------------------------------------------
# Print geometry (mm)
# ----------------------------------------------------------------------
def option(name, default):
    """Value of --name=value on the command line."""
    for a in sys.argv[1:]:
        if a.startswith(f"--{name}="):
            return type(default)(a.split("=", 1)[1])
    return default


ARGS = [a for a in sys.argv[1:] if not a.startswith("--")]
SPINE_MM = float(ARGS[0]) if ARGS else 10.0  # booklet template default
# --smooth-black: no grain on the black part
SMOOTH_BLACK = "--smooth-black" in sys.argv
# --cube-grain=F: grain on the cube relative to the rest (1 = as everywhere, 0 = none)
CUBE_GRAIN = option("cube-grain", 1.0)
# --bg-grain=F: grain on everything except the cube (1 = as designed); the cube keeps --cube-grain
BG_GRAIN = option("bg-grain", 1.0)
# --dpi=N: output resolution (the booklet asks for at least 300)
DPI = option("dpi", 300)
# --saturation=F: colour saturation of background and cube (1 = as designed); prints tend to oversaturate
SATURATION = option("saturation", 1.0)
# --vector-text: in the PDFs the text is real (embedded font) text over the image, sharp at any resolution
VECTOR_TEXT = "--vector-text" in sys.argv
# --out-dir=DIR: output folder, relative to this script
OUT_DIR = os.path.join(SCRIPT_DIR, option("out-dir", ""))
SUFFIX = (("_smooth" if SMOOTH_BLACK else "")
          + (f"_sat{SATURATION:g}" if SATURATION != 1.0 else "")
          + ("_vtext" if VECTOR_TEXT else "")
          + ("_persp" if "--perspective" in sys.argv else "")
          + (f"_cubegrain{CUBE_GRAIN:g}" if CUBE_GRAIN != 1.0 else "")
          + (f"_bggrain{BG_GRAIN:g}" if BG_GRAIN != 1.0 else "")
          + (f"_{DPI}dpi" if DPI != 300 else ""))
COVER_W_MM, COVER_H_MM = 170.0, 240.0
BLEED_MM = 3.0

TOTAL_W_MM = 2 * COVER_W_MM + SPINE_MM + 2 * BLEED_MM
TOTAL_H_MM = COVER_H_MM + 2 * BLEED_MM
W = int(round(TOTAL_W_MM / 25.4 * DPI))
H = int(round(TOTAL_H_MM / 25.4 * DPI))

# design units -> pixels: the original 1024-unit height spans the full height incl. bleed
DESIGN_H = 1024.0
K = H / DESIGN_H
MM = DESIGN_H / TOTAL_H_MM                      # design units per mm
FRONT_CX_MM = BLEED_MM + COVER_W_MM + SPINE_MM + COVER_W_MM / 2
DX = FRONT_CX_MM * MM - 1168.85                 # shift so the cube/title sit centred on the front

print(f"spine {SPINE_MM} mm -> cover {TOTAL_W_MM:.1f} x {TOTAL_H_MM:.1f} mm incl. bleed, "
      f"{W} x {H} px at {DPI} DPI")


def out_path(filename):
    stem, ext = os.path.splitext(filename)
    return os.path.join(OUT_DIR, stem + SUFFIX + ext)


def P(x, y):
    """Design units -> pixel coordinates (front-cover elements, shifted by DX)."""
    return ((x + DX) * K, y * K)


def get_mono_font(size):
    """Try common monospace fonts across Windows / macOS / Linux."""
    candidates = [
        r"C:\Windows\Fonts\consola.ttf",
        r"C:\Windows\Fonts\cour.ttf",
        r"C:\Windows\Fonts\lucon.ttf",
        "/System/Library/Fonts/Menlo.ttc",
        "/System/Library/Fonts/Supplemental/Courier New.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
    ]
    for path in candidates:
        if os.path.exists(path):
            font = ImageFont.truetype(path, size)
            font.path_ = path
            return font
    print("Warning: no monospace TTF found, using PIL default font.")
    return ImageFont.load_default(size=size)


rng = np.random.default_rng(7)

# ----------------------------------------------------------------------
# 1. Radial-gradient background (black core + concentric color arcs)
#    Everything is computed in floating point and only rounded (with dither) at the very end:
#    8-bit steps in the dark gradient around the black core print as visible rings.
#    The gradient is smooth, so it is computed at 4 px per design unit, blurred, and enlarged.
# ----------------------------------------------------------------------
CX, CY = 1320.0 + DX, 545.0     # gradient center (right of canvas middle), design units
LK = 4.0
lw, lh = int(round(W / K * LK)), int(round(DESIGN_H * LK))

xs = (np.arange(lw, dtype=np.float32) + 0.5) / LK
ys = (np.arange(lh, dtype=np.float32) + 0.5) / LK
dx, dy = np.meshgrid(xs - CX, ys - CY)
dist = np.sqrt(dx ** 2 + dy ** 2)

# subtle organic wobble so the arcs aren't mathematically perfect
theta = np.arctan2(dy, dx)
wobble = (
    9.0 * np.sin(2.0 * theta + 1.1)
    + 6.0 * np.sin(3.0 * theta + 4.0)
    + 4.0 * np.sin(5.0 * theta + 2.3)
)
d = dist + wobble
del dx, dy, dist, theta, wobble

# color stops measured from the reference: (distance_from_center, RGB)
stops = [
    (0,    (12, 11, 13)),     # black core
    (640,  (13, 11, 14)),
    (700,  (28, 17, 22)),     # boundary starts to glow dark red
    (762,  (118, 58, 74)),    # dark red-purple
    (840,  (177, 64, 68)),    # red peak
    (960,  (124, 76, 66)),    # red -> olive
    (1022, (110, 98, 114)),   # olive/gray seam
    (1082, (70, 90, 168)),    # blue peak
    (1142, (76, 85, 146)),    # blue outer
    (1205, (158, 106, 88)),   # blue -> orange transition
    (1310, (222, 108, 58)),   # orange-red
    (1450, (228, 160, 88)),   # yellow-orange at far corners
    (2100, (232, 172, 98)),
]
positions = np.array([s[0] for s in stops], dtype=np.float32)
colors = np.array([s[1] for s in stops], dtype=np.float32)

dc = np.clip(d, positions[0], positions[-1] - 1e-3)
idx = np.searchsorted(positions, dc, side="right") - 1
idx = np.clip(idx, 0, len(stops) - 2)
p0, p1 = positions[idx], positions[idx + 1]
t = ((dc - p0) / (p1 - p0))[..., None]
bg = colors[idx] * (1 - t) + colors[idx + 1] * t
del d, dc, idx, p0, p1, t

# blur (6 design units, as before); enlarged to print resolution strip by strip in step 3b
BG_LOW = [Image.fromarray(gaussian_filter(bg[..., c], sigma=6 * LK, mode="nearest"), "F") for c in range(3)]
del bg


def enlarge(img, y0, y1):
    """Rows y0:y1 of img bicubically enlarged to W x H (same pixels as enlarging all of it)."""
    sx, sy = img.size[0] / W, img.size[1] / H
    return np.asarray(img.resize((W, y1 - y0), Image.BICUBIC, box=(0, y0 * sy, img.size[0], y1 * sy)))

# ----------------------------------------------------------------------
# 2. Decomposed cube: stacked translucent parallelogram slices
#    Geometry traced from the reference (design units):
#      slice k top-left corner: (990 + 18.3k, 525 - 9.1k)
#      width 193, top/bottom edges slant down-right (slope +0.35)
#      vertical edge height: 231 + 4.9k
#    Drawn with 4x supersampling (smooth edges) and composited in floating point,
#    only inside the cube's bounding box.
# ----------------------------------------------------------------------
N = 11
SLICE_W = 195.0 #193
SLANT = 0.35 #0.35                     # dy per dx of top/bottom edges

# --- 180 rotation of the cube about its own bounding-box center -------
CUBE_CX, CUBE_CY = 1168.85, 633.325

def _rot180(x, y):
    return (2 * CUBE_CX - x, 2 * CUBE_CY - y)

def slice_poly(k):
    tlx = 990.0 + 18.3 * k
    tly = 525.0 - 9.1 * k
    h = 231.0 + 4.9 * k
    rise = SLANT * SLICE_W
    verts = [
        (tlx, tly),                        # top-left
        (tlx + SLICE_W, tly + rise),       # top-right (lower)
        (tlx + SLICE_W, tly + rise + h),   # bottom-right
        (tlx, tly + h),                    # bottom-left
    ]
    return [P(*_rot180(vx, vy)) for vx, vy in verts]


# --perspective: the slices above are equal parallelograms shifted by a constant step but growing
# by ~20% along the stack, which reads as a frustum rather than a cube. Instead: N square slices
# of a real cube (side 2), turned by THETA about the vertical axis and seen through a pinhole
# camera. Camera fitted to the corners of the reference picture IMG_7010.jpg (rms 2.4 px).
# k = 0 is the farthest slice (pink, drawn first), k = N-1 the nearest (pale, drawn last).
THETA, CAM_D, EYE_Y, EYE_X = np.radians(-51.4), 4.06, -0.14, -0.50


def _persp_quads():
    u = np.array([np.cos(THETA), 0.0, np.sin(THETA)])   # in-slice horizontal direction
    d = np.array([-np.sin(THETA), 0.0, np.cos(THETA)])  # stacking direction (away from the eye)
    quads = []
    for k in range(N):
        s = 1 - 2 * k / (N - 1)
        quad = []
        for a, b in [(-1, 1), (1, 1), (1, -1), (-1, -1)]:   # TL, TR, BR, BL
            p = s * d + a * u + np.array([0.0, b, 0.0])
            z = p[2] + CAM_D
            quad.append(((p[0] - EYE_X) / z, -(p[1] - EYE_Y) / z))
        quads.append(quad)
    # same place and size as the parallelogram cube: its bbox centre (1158.7, 637.5) and the
    # geometric mean of its bbox sides (378 x 390 design units)
    xs = [x for q in quads for x, _ in q]
    ys = [y for q in quads for _, y in q]
    scale = np.sqrt(378.0 * 390.25 / ((max(xs) - min(xs)) * (max(ys) - min(ys))))
    mx, my = (max(xs) + min(xs)) / 2, (max(ys) + min(ys)) / 2
    return [[(1158.7 + (x - mx) * scale, 637.525 + (y - my) * scale) for x, y in q] for q in quads]


if "--perspective" in sys.argv:
    PERSP = _persp_quads()

    def slice_poly(k):
        return [P(x, y) for x, y in PERSP[k]]

    # glow on the farthest (pink) slice, same size as before
    _fx = sum(x for x, _ in PERSP[0]) / 4
    _fy = sum(y for _, y in PERSP[0]) / 4
    GLOW_RECT = [(_fx - 70, _fy - 90), (_fx + 70, _fy + 90)]
else:
    GLOW_RECT = [(1150, 512), (1290, 692)]

# slice tint ramp reversed: warm pink at the k=0 end -> pale blue at k=9
back_rgb = np.array([255, 98, 105], dtype=np.float32)
front_rgb = np.array([150, 172, 212], dtype=np.float32)
back_alpha, front_alpha = 78, 32

# The cube is a layer over the background: a pixel becomes  bg * T + C  (T: light let through by
# the slices, C: colour they add), computed inside the slices' bounding box only. The glow is very
# smooth, so it is computed at 1 px per design unit and enlarged with the rest in step 3b.
pts = [p for k in range(N) for p in slice_poly(k)]
bx0, by0 = max(0, int(min(p[0] for p in pts)) - 2), max(0, int(min(p[1] for p in pts)) - 2)
bx1, by1 = min(W, int(max(p[0] for p in pts)) + 3), min(H, int(max(p[1] for p in pts)) + 3)
bw, bh = bx1 - bx0, by1 - by0
CUBE_T = np.ones((bh, bw, 1), dtype=np.float32)
CUBE_C = np.zeros((bh, bw, 3), dtype=np.float32)
SLICES = np.zeros((bh, bw, 1), dtype=np.float32)       # how much of each pixel is cube (for the grain)
SS = 4


def coverage(poly):
    """Fraction of each pixel covered by poly (4x4 supersampled), with the slice of the box it is in."""
    x0 = max(bx0, int(min(x for x, _ in poly))); x1 = min(bx1, int(max(x for x, _ in poly)) + 2)
    y0 = max(by0, int(min(y for _, y in poly))); y1 = min(by1, int(max(y for _, y in poly)) + 2)
    m = Image.new("L", ((x1 - x0) * SS, (y1 - y0) * SS), 0)
    ImageDraw.Draw(m).polygon([((x - x0) * SS, (y - y0) * SS) for x, y in poly], fill=255)
    cov = (np.asarray(m.resize((x1 - x0, y1 - y0), Image.BOX), dtype=np.float32) / 255.0)[..., None]
    return cov, np.s_[y0 - by0:y1 - by0, x0 - bx0:x1 - bx0]


for k in range(N):
    t = k / (N - 1)
    # keep pink across most of the stack; only the last few slices cool to blue
    blend = min(1.0, max(0.0, (t - 0.55) / 0.45))
    col = back_rgb * (1 - blend) + front_rgb * blend
    alpha = int(back_alpha * (1 - blend) + front_alpha * blend) / 255.0
    cov, sl = coverage(slice_poly(k))
    a = cov * alpha
    CUBE_T[sl] *= 1 - a
    CUBE_C[sl] *= 1 - a
    CUBE_C[sl] += a * col
    SLICES[sl] += (1 - SLICES[sl]) * a
del cov, a

# soft glowing core where the pink slices overlap (kept tight enough
# that the individual slice edges stay visible through it)
GLOW_RGB = np.array([255, 148, 152], dtype=np.float32)
(gx0, gy0), (gx1, gy1) = [(x + DX, y) for x, y in GLOW_RECT]      # design units, 1 px each
g = np.zeros((int(DESIGN_H), int(round(W / K))), dtype=np.float32)
g[int(round(min(gy0, gy1))):int(round(max(gy0, gy1))), int(round(min(gx0, gx1))):int(round(max(gx0, gx1)))] = 165 / 255.0
GLOW_LOW = Image.fromarray(gaussian_filter(g, sigma=28.0), "F")
del g

# ----------------------------------------------------------------------
# 3. Film grain
#    generated at the design resolution and enlarged, so the grain keeps
#    the size it has in the original design
# ----------------------------------------------------------------------
gw, gh = int(round(W / K)), int(DESIGN_H)
grain = rng.normal(0.0, 1.0, (gh, gw)).astype(np.float32)
GRAIN_LOW = Image.fromarray(gaussian_filter(grain, sigma=0.5) * 14, "F")
del grain

# ----------------------------------------------------------------------
# 3b. Rendering, in strips of rows (at 1200 DPI the whole cover in floating point would not fit in memory)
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
    del ga

    # grain scales a bit with brightness so black stays clean like the reference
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
# 4. Text (crisp, applied after the grain)
# ----------------------------------------------------------------------
# image without text for the vector-text PDFs; every text drawn below is also recorded in TEXTS as
# (string, font, left x, baseline y, colour, direction) in pixels, to be written into the PDFs
# the PDFs embed the image losslessly (PNG / Flate): no JPEG artefacts in the dark areas
import io
if VECTOR_TEXT:
    buf = io.BytesIO()
    canvas.save(buf, "PNG", dpi=(DPI, DPI))
    img_bytes = buf.getvalue()
    del buf
TEXTS = []


def front_text(xy, text, font, fill, anchor):
    draw.text(xy, text, font=font, fill=fill[:3], anchor=anchor)
    width = font.getlength(text)
    left = xy[0] - {"r": width, "m": width / 2, "l": 0}[anchor[0]]
    assert anchor[1] == "a"
    TEXTS.append((text, font, left, xy[1] + font.getmetrics()[0], fill, 0))


draw = ImageDraw.Draw(canvas)
author_font = get_mono_font(int(round(19 * K)))
title_font = get_mono_font(int(round(21 * K)))

front_text(P(1248, 113), "Francesco Gili", author_font, (226, 226, 226, 255), "ra")

title_lines = [
    "Bayesian and Frequentist Perspectives",
    "in Three Statistical Inverse Problems",
]
ty = 245
for line in title_lines:
    front_text(P(CUBE_CX, ty), line, title_font, (235, 235, 235, 255), "ma")
    ty += 32

# ----------------------------------------------------------------------
# 4b. Spine: author and title, reading top to bottom (book standing upright),
#     name 18 mm from the top, title ending 18 mm from the bottom
# ----------------------------------------------------------------------
SPINE_TITLE = " ".join(title_lines)
spine_font = get_mono_font(int(round(min(13.0, 0.4 * SPINE_MM * MM) * K)))
px_mm = K * MM                                       # pixels per mm
strip = Image.new("RGBA", (H, int(round(SPINE_MM * px_mm))), (0, 0, 0, 0))
sd = ImageDraw.Draw(strip)
cy = strip.size[1] / 2
sd.text(((BLEED_MM + 18) * px_mm, cy), "Francesco Gili", font=spine_font,
        fill=(226, 226, 226, 255), anchor="lm")
sd.text(((BLEED_MM + COVER_H_MM - 18) * px_mm, cy), SPINE_TITLE, font=spine_font,
        fill=(235, 235, 235, 255), anchor="rm")
name_end = sd.textbbox(((BLEED_MM + 18) * px_mm, cy), "Francesco Gili", font=spine_font, anchor="lm")[2]
title_start = sd.textbbox(((BLEED_MM + COVER_H_MM - 18) * px_mm, cy), SPINE_TITLE, font=spine_font, anchor="rm")[0]
assert title_start - name_end > 10 * px_mm, "spine text too long for the spine"
strip_h = strip.size[1]
strip = strip.rotate(-90, expand=True)               # top of the text towards the front cover
spine_x0 = int(round((BLEED_MM + COVER_W_MM) * px_mm))
canvas.paste(strip.convert("RGB"), (spine_x0, 0), strip)
# the same two texts for the PDFs: strip (x, y) -> canvas (spine_x0 + strip_h - y, x), reading downwards
asc, desc = spine_font.getmetrics()
base = cy + (asc - desc) / 2                         # baseline of an "m"-anchored text in the strip
for text, sx, fill in [("Francesco Gili", (BLEED_MM + 18) * px_mm, (226, 226, 226, 255)),
                       (SPINE_TITLE, (BLEED_MM + COVER_H_MM - 18) * px_mm - spine_font.getlength(SPINE_TITLE),
                        (235, 235, 235, 255))]:
    TEXTS.append((text, spine_font, spine_x0 + strip_h - base, sx, fill, 270))

# ----------------------------------------------------------------------
# 5. Output
# ----------------------------------------------------------------------
cover = canvas
del canvas, draw
cover.save(out_path("book_cover.png"), dpi=(DPI, DPI))
prev = cover.resize((W // 6, H // 6), Image.LANCZOS).convert("RGBA")   # for the guides preview
del cover
if not VECTOR_TEXT:
    with open(out_path("book_cover.png"), "rb") as f:
        img_bytes = f.read()


def put_text(page, origin):
    """Write TEXTS as real text; origin = PDF position (pt) of the image's top-left corner."""
    for text, font, x, y, fill, rot in TEXTS if VECTOR_TEXT else []:
        page.insert_text((origin[0] + x * 72 / DPI, origin[1] + y * 72 / DPI), text,
                         fontsize=font.size * 72 / DPI, fontname="mono", fontfile=font.path_,
                         color=tuple(c / 255 for c in fill[:3]), rotate=rot)

import fitz  # PyMuPDF

PT = 72 / 25.4
pw, ph = TOTAL_W_MM * PT, TOTAL_H_MM * PT
b = BLEED_MM * PT
trim = fitz.Rect(b, b, pw - b, ph - b)

doc = fitz.open()
page = doc.new_page(width=pw, height=ph)
page.insert_image(page.rect, stream=img_bytes)
put_text(page, (0, 0))
page.set_trimbox(trim)
doc.save(out_path("book_cover.pdf"), deflate=True)

# print version: 10 mm slug around the bleed with crop marks at the trim corners
# and short marks at the two spine folds (outside the bleed, so nothing is printed on the cover)
SLUG = 10 * PT
doc = fitz.open()
page = doc.new_page(width=pw + 2 * SLUG, height=ph + 2 * SLUG)
art = fitz.Rect(SLUG, SLUG, SLUG + pw, SLUG + ph)
page.insert_image(art, stream=img_bytes)
put_text(page, (art.x0, art.y0))
t = fitz.Rect(art.x0 + b, art.y0 + b, art.x1 - b, art.y1 - b)
gap, ln = b + 1 * PT, 7 * PT     # marks start 1 mm outside the bleed
xs_fold = [t.x0 + COVER_W_MM * PT, t.x0 + (COVER_W_MM + SPINE_MM) * PT]
for x in [t.x0, t.x1] + xs_fold:
    for y0, y1 in [(t.y0 - gap - ln, t.y0 - gap), (t.y1 + gap, t.y1 + gap + ln)]:
        page.draw_line((x, y0), (x, y1), color=(0, 0, 0), width=0.25)
for y in [t.y0, t.y1]:
    for x0, x1 in [(t.x0 - gap - ln, t.x0 - gap), (t.x1 + gap, t.x1 + gap + ln)]:
        page.draw_line((x0, y), (x1, y), color=(0, 0, 0), width=0.25)
page.set_mediabox(page.rect)
page.set_bleedbox(art)
page.set_trimbox(t)
doc.save(out_path("book_cover_print.pdf"), deflate=True)

# preview with guides (not for print): trim (white), spine folds (cyan), bleed area shaded
g = ImageDraw.Draw(prev)
s = prev.size[1] / TOTAL_H_MM
tx0, ty0, tx1, ty1 = BLEED_MM * s, BLEED_MM * s, (TOTAL_W_MM - BLEED_MM) * s, (TOTAL_H_MM - BLEED_MM) * s
g.rectangle([tx0, ty0, tx1, ty1], outline=(255, 255, 255, 255), width=1)
for xm in (BLEED_MM + COVER_W_MM, BLEED_MM + COVER_W_MM + SPINE_MM):
    g.line([(xm * s, 0), (xm * s, prev.size[1])], fill=(0, 255, 255, 255), width=1)
prev.convert("RGB").save(out_path("book_cover_guides.png"))

print("done — saved", ", ".join(os.path.basename(out_path(f)) for f in
      ("book_cover.png", "book_cover.pdf", "book_cover_print.pdf", "book_cover_guides.png")), "in", OUT_DIR)
