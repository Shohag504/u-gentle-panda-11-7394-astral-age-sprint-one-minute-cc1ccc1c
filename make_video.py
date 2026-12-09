#!/usr/bin/env python3
"""Astral Age Sprint — procedural 80s New Age space-magic video generator.

Renders 8 original 1080x1920 shots with numpy + Pillow (nebula skies, chrome
geometry, glowing sigils, a hooded traveller drawn by code), assembles them
with ffmpeg (slow zoom/pan + crossfades) and adds an original synth-pad
soundtrack made from sine tones. No borrowed footage, art, music or characters.
Run:  python3 make_video.py   -> writes video.mp4 next to this file.
"""
import gc
import math
import os
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

W, H = 1080, 1920
HERE = os.path.dirname(os.path.abspath(__file__))
WORK = "/tmp/astral-build"
FONT_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"

SEG_S = 8            # seconds per shot
XFADE_S = 1          # crossfade seconds between shots
FPS = 30
N_SHOTS = 8
DURATION = N_SHOTS * SEG_S - (N_SHOTS - 1) * XFADE_S  # 57 s

# ---------------------------------------------------------------- helpers
def screen(base, over):
    """Screen-blend two float32 RGB arrays (0..255)."""
    return 255.0 - (255.0 - base) * (255.0 - over) / 255.0


def vgrad(stops):
    """Vertical gradient through (pos0..1, (r,g,b)) stops -> float32 (H,W,3)."""
    ys = np.linspace(0.0, 1.0, H, dtype=np.float32)
    img = np.zeros((H, W, 3), dtype=np.float32)
    for c in range(3):
        vals = np.interp(ys, [s[0] for s in stops],
                         [s[1][c] for s in stops]).astype(np.float32)
        img[:, :, c] = vals[:, None]
    return img


def add_blob(arr, cx, cy, sigma, color, alpha):
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    g = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2.0 * sigma * sigma))
    g = (g * alpha).astype(np.float32)
    for c in range(3):
        arr[:, :, c] = arr[:, :, c] * (1.0 - g) + float(color[c]) * g
    del xx, yy, g
    gc.collect()


def nebula_base(rng, palette, stops):
    """Dark sky + soft airbrushed nebula clouds + grain."""
    arr = vgrad(stops)
    for _ in range(9):
        cx = float(rng.uniform(0, W))
        cy = float(rng.uniform(0, H * 0.85))
        sigma = float(rng.uniform(180, 620))
        color = palette[int(rng.integers(0, len(palette)))]
        add_blob(arr, cx, cy, sigma, color, float(rng.uniform(0.15, 0.35)))
    noise = rng.normal(0, 3.5, (H, W, 1)).astype(np.float32)
    arr = np.clip(arr + noise, 0, 255)
    return arr


def star_layer(rng, n=1100, ymax=None):
    """Transparent layer with stars; a few bright ones get sparkles."""
    ymax = ymax or H
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    for _ in range(n):
        x = float(rng.uniform(0, W))
        y = float(rng.uniform(0, ymax))
        b = float(rng.uniform(0.35, 1.0))
        r = float(rng.uniform(0.6, 2.0))
        tint = [(255, 255, 255), (180, 220, 255), (255, 220, 180),
                (200, 180, 255)][int(rng.integers(0, 4))]
        col = tuple(int(t * b) for t in tint) + (int(255 * b),)
        d.ellipse([x - r, y - r, x + r, y + r], fill=col)
        if b > 0.92 and r > 1.4:
            L = r * 7
            d.line([x - L, y, x + L, y], fill=col, width=1)
            d.line([x, y - L, x, y + L], fill=col, width=1)
    # shooting stars: bright head, fading tail, upper sky
    for _ in range(2):
        sx = float(rng.uniform(W * 0.25, W * 0.95))
        sy = float(rng.uniform(0, H * 0.45))
        ang = math.radians(float(rng.uniform(28, 48)))
        ln = float(rng.uniform(130, 230))
        steps = 14
        for k in range(steps):
            t0 = k / steps
            t1 = (k + 1) / steps
            a = int(235 * (1 - t0))
            x0 = sx - math.cos(ang) * ln * t0
            y0 = sy + math.sin(ang) * ln * t0
            x1 = sx - math.cos(ang) * ln * t1
            y1 = sy + math.sin(ang) * ln * t1
            d.line([x0, y0, x1, y1], fill=(200, 240, 255, a), width=3)
        d.ellipse([sx - 4, sy - 4, sx + 4, sy + 4],
                  fill=(255, 255, 255, 255))
    return layer


def glow_spot(img, cx, cy, r, color, blur=60, alpha=200):
    """Soft glowing disc screen-blended onto img."""
    mask = Image.new("L", (W, H), 0)
    d = ImageDraw.Draw(mask)
    d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=alpha)
    mask = mask.filter(ImageFilter.GaussianBlur(blur))
    a = np.asarray(mask).astype(np.float32) / 255.0
    base = np.asarray(img.convert("RGB")).astype(np.float32)
    col = np.zeros((H, W, 3), np.float32)
    for c in range(3):
        col[:, :, c] = color[c]
    over = base * (1.0 - a[:, :, None]) + col * a[:, :, None]
    # plain alpha blend (NOT screen): keeps values bounded, no wash-out
    return Image.fromarray(np.clip(over, 0, 255).astype(np.uint8)).convert("RGBA")


def vignette(img, strength=0.45):
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    dx = (xx - W / 2) / (W / 2)
    dy = (yy - H / 2) / (H / 2)
    dist = np.sqrt(dx * dx + dy * dy)
    mask = np.clip(1.0 - strength * np.clip(dist - 0.55, 0, 1) ** 2,
                   0, 1).astype(np.float32)
    arr = np.asarray(img).astype(np.float32) * mask[:, :, None]
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def finish(img, rng):
    """Vignette + a whisper of grain; the final polish for every shot."""
    img = vignette(img)
    arr = np.asarray(img).astype(np.float32)
    arr = np.clip(arr + rng.normal(0, 2.0, (H, W, 1)).astype(np.float32),
                  0, 255)
    return Image.fromarray(arr.astype(np.uint8))


def spaced_text(draw, cx, y, text, font, fill, tracking=14):
    """Centre text with letter tracking; returns width."""
    widths = [draw.textlength(ch, font=font) for ch in text]
    total = sum(widths) + tracking * (len(text) - 1)
    x = cx - total / 2
    for ch, w in zip(text, widths):
        draw.text((x, y), ch, font=font, fill=fill)
        x += w + tracking
    return total


def title_block(img, main, sub, y=150):
    """Glowing 80s title, drawn once on the opening shot."""
    glow = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    dg = ImageDraw.Draw(glow)
    f_big = ImageFont.truetype(FONT_BOLD, 96)
    f_small = ImageFont.truetype(FONT, 34)
    spaced_text(dg, W / 2, y, main, f_big, (120, 240, 255, 255), 22)
    glow = glow.filter(ImageFilter.GaussianBlur(6))
    img = Image.alpha_composite(img.convert("RGBA"), glow)
    d = ImageDraw.Draw(img)
    spaced_text(d, W / 2, y, main, f_big, (255, 255, 255, 255), 22)
    spaced_text(d, W / 2, y + 130, sub, f_small, (255, 214, 130, 255), 10)
    return img

# ---------------------------------------------------------------- shapes
def traveller(d, cx, base_y, s, rim=(140, 240, 255), staff=True):
    """Hooded traveller silhouette, near-black with a neon rim light.
    s = scale (1.0 -> about 560 px tall). d draws on an RGBA overlay."""
    dark = (6, 5, 14, 255)
    # rim light: same silhouette shifted a few px up-left, drawn first
    ox, oy = -7 * s, -5 * s
    robe = [(cx - 78 * s + ox, base_y - 300 * s + oy),
            (cx + 78 * s + ox, base_y - 300 * s + oy),
            (cx + 138 * s + ox, base_y + oy),
            (cx - 138 * s + ox, base_y + oy)]
    d.polygon(robe, fill=rim + (255,))
    d.ellipse([cx - 82 * s + ox, base_y - 430 * s + oy,
               cx + 82 * s + ox, base_y - 280 * s + oy], fill=rim + (255,))
    # body
    robe = [(cx - 78 * s, base_y - 300 * s), (cx + 78 * s, base_y - 300 * s),
            (cx + 138 * s, base_y), (cx - 138 * s, base_y)]
    d.polygon(robe, fill=dark)
    # hood: circle + peak
    d.ellipse([cx - 82 * s, base_y - 430 * s,
               cx + 82 * s, base_y - 280 * s], fill=dark)
    d.polygon([(cx - 70 * s, base_y - 360 * s), (cx + 70 * s, base_y - 360 * s),
               (cx + 18 * s, base_y - 520 * s)], fill=dark)
    # face shadow + two glowing eyes (narrow vertical oval, hooded)
    d.ellipse([cx - 34 * s, base_y - 408 * s,
               cx + 34 * s, base_y - 312 * s], fill=(2, 2, 6, 255))
    er = 6 * s
    d.ellipse([cx - 18 * s - er, base_y - 372 * s - er,
               cx - 18 * s + er, base_y - 372 * s + er],
              fill=(150, 245, 255, 255))
    d.ellipse([cx + 18 * s - er, base_y - 372 * s - er,
               cx + 18 * s + er, base_y - 372 * s + er],
              fill=(150, 245, 255, 255))
    if staff:
        sx = cx + 150 * s
        d.line([sx, base_y - 470 * s, sx + 14 * s, base_y + 6 * s],
               fill=dark, width=int(10 * s))
        # glowing orb on the staff tip
        d.ellipse([sx - 16 * s, base_y - 486 * s,
                   sx + 16 * s, base_y - 454 * s],
                  fill=(190, 250, 255, 255))
        d.ellipse([sx - 8 * s, base_y - 478 * s,
                   sx + 8 * s, base_y - 462 * s],
                  fill=(255, 255, 255, 255))
        return sx, base_y - 470 * s
    return None


def sigil(d, cx, cy, r, color=(140, 245, 255), gold=(255, 210, 120)):
    """Glowing rune circle: rings, ticks, inner star, glyph dashes."""
    d.ellipse([cx - r, cy - r, cx + r, cy + r], outline=color, width=6)
    d.ellipse([cx - r * 0.82, cy - r * 0.82,
               cx + r * 0.82, cy + r * 0.82], outline=gold, width=3)
    d.ellipse([cx - r * 0.45, cy - r * 0.45,
               cx + r * 0.45, cy + r * 0.45], outline=color, width=3)
    for k in range(12):
        a = math.radians(k * 30)
        x1 = cx + math.cos(a) * r * 0.88
        y1 = cy + math.sin(a) * r * 0.88
        x2 = cx + math.cos(a) * r * 1.0
        y2 = cy + math.sin(a) * r * 1.0
        d.line([x1, y1, x2, y2], fill=gold, width=4)
    pts = []
    for k in range(8):
        a = math.radians(k * 45 + 22.5)
        rr = r * 0.45 if k % 2 == 0 else r * 0.18
        pts.append((cx + math.cos(a) * rr, cy + math.sin(a) * rr))
    d.polygon(pts, outline=color, width=4)
    for k in range(8):
        a = math.radians(k * 45)
        gx = cx + math.cos(a) * r * 0.63
        gy = cy + math.sin(a) * r * 0.63
        d.line([gx - 12, gy, gx + 12, gy], fill=gold, width=3)
        d.line([gx, gy - 12, gx, gy + 12], fill=gold, width=3)


def chrome_pyramid(d, cx, cy, size):
    """Three-face chrome pyramid with a sheen stripe and bright edges."""
    top = (cx, cy - size)
    bl = (cx - size * 0.95, cy + size * 0.55)
    br = (cx + size * 0.95, cy + size * 0.55)
    base = (cx, cy + size * 0.55)
    d.polygon([top, bl, base], fill=(210, 220, 235))   # left face, light
    d.polygon([top, base, br], fill=(120, 130, 150))   # right face, mid
    d.polygon([bl, br, base], fill=(60, 66, 84))       # front face, dark
    d.polygon([top, bl, base], outline=(255, 255, 255), width=3)
    d.polygon([top, base, br], outline=(235, 245, 255), width=3)
    d.polygon([bl, br, base], outline=(180, 190, 210), width=2)
    # sheen: pale diagonal band across the left face
    d.polygon([(cx - size * 0.28, cy - size * 0.55),
               (cx - size * 0.05, cy - size * 0.62),
               (cx - size * 0.42, cy + size * 0.35),
               (cx - size * 0.62, cy + size * 0.30)],
              fill=(255, 255, 255))


def chrome_ring(d, cx, cy, r, width=14, color=(225, 235, 245)):
    d.ellipse([cx - r, cy - r, cx + r, cy + r], outline=color, width=width)
    d.ellipse([cx - r, cy - r, cx + r, cy + r], outline=(255, 255, 255),
              width=3)


def planet(d, cx, cy, r, core=(235, 130, 95), edge=(255, 110, 150)):
    """Ringed planet: shaded disc + front ring arc."""
    d.ellipse([cx - r * 1.9, cy - r * 0.45, cx + r * 1.9, cy + r * 0.45],
              outline=(255, 226, 160), width=10)
    d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=core)
    # shadow crescent lower-right, highlight upper-left
    d.ellipse([cx - r * 0.25, cy - r * 0.1, cx + r * 1.05, cy + r * 1.05],
              fill=(170, 70, 60))
    d.ellipse([cx - r * 0.85, cy - r * 0.85, cx - r * 0.05, cy - r * 0.05],
              fill=(255, 205, 155))
    d.ellipse([cx - r, cy - r, cx + r, cy + r], outline=edge, width=4)
    d.arc([cx - r * 1.9, cy - r * 0.45, cx + r * 1.9, cy + r * 0.45],
          start=15, end=165, fill=(255, 240, 200), width=12)


def grid_floor(d, horizon_y, color=(255, 80, 200), color2=(90, 220, 255)):
    """Synthwave perspective grid below the horizon."""
    vp = (W / 2, horizon_y)
    for k in range(-9, 10):
        x0 = W / 2 + k * 130
        d.line([x0, H, vp[0] + k * 14, horizon_y],
               fill=color if k % 2 == 0 else color2, width=3)
    y = horizon_y + 26
    step = 26
    while y < H:
        d.line([0, y, W, y], fill=color, width=3)
        step = int(step * 1.35) + 4
        y += step


def crystal(d, cx, base_y, w, h, color=(140, 230, 255), tip=(255, 255, 255)):
    """Faceted glowing crystal."""
    pts = [(cx - w / 2, base_y), (cx - w * 0.32, base_y - h * 0.62),
           (cx, base_y - h), (cx + w * 0.32, base_y - h * 0.62),
           (cx + w / 2, base_y)]
    d.polygon(pts, fill=color)
    d.polygon([(cx - w * 0.32, base_y - h * 0.62), (cx, base_y - h),
               (cx, base_y)], fill=(255, 255, 255))
    d.polygon([(cx, base_y - h), (cx + w * 0.32, base_y - h * 0.62),
               (cx, base_y)], fill=(90, 170, 220))
    d.polygon(pts, outline=tip, width=3)
    d.ellipse([cx - 10, base_y - h - 10, cx + 10, base_y - h + 10],
              fill=(255, 255, 255))


def vortex(d, cx, cy, r, colors):
    """Swirling stargate: concentric broken arcs in neon colours."""
    for i, col in enumerate(colors):
        rr = r * (1 - i * 0.13)
        start = (i * 67) % 360
        d.arc([cx - rr, cy - rr, cx + rr, cy + rr], start=start,
              end=start + 235, fill=col, width=10)
    d.ellipse([cx - r * 0.16, cy - r * 0.16, cx + r * 0.16, cy + r * 0.16],
              fill=(255, 255, 255))

# ---------------------------------------------------------------- shots
PALETTE = [(255, 90, 170), (90, 200, 255), (150, 90, 255),
           (255, 160, 60), (80, 255, 180)]


def base_img(rng, stops, stars=1100):
    arr = nebula_base(rng, PALETTE, stops)
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).convert("RGBA")
    img.alpha_composite(star_layer(rng, stars))
    return img


def glow_draw(img, fn, blur=10):
    """Draw fn on a blurred glow layer, then again sharp, onto img."""
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    fn(ImageDraw.Draw(layer))
    img.alpha_composite(layer.filter(ImageFilter.GaussianBlur(blur)))
    sharp = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    fn(ImageDraw.Draw(sharp))
    img.alpha_composite(sharp)
    return img


def ridge(d, rng, y0, y1, color=(8, 6, 18)):
    pts = [(0, H), (0, y0)]
    x = 0
    while x < W:
        pts.append((x, y0 + float(rng.uniform(-40, 60))))
        x += int(rng.uniform(60, 160))
    pts += [(W, y0), (W, H)]
    d.polygon(pts, fill=color)


def shot1(rng):
    """Opening: traveller on a ridge, ringed planet, faint sigil, title."""
    img = base_img(rng, [(0.0, (6, 4, 18)), (0.55, (34, 12, 60)),
                         (1.0, (90, 30, 60))])
    d = ImageDraw.Draw(img)
    planet(d, 850, 480, 140)
    glow_draw(img, lambda dd: sigil(dd, 250, 560, 130), blur=8)
    img = glow_spot(img, 850, 480, 240, (255, 150, 110), blur=70, alpha=110)
    ridge_d = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    ridge(ImageDraw.Draw(ridge_d), rng, 1560, H)
    img.alpha_composite(ridge_d)
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    top = traveller(ImageDraw.Draw(ov), 430, 1640, 1.0)
    img.alpha_composite(ov)
    img = glow_spot(img, top[0], top[1], 90, (150, 245, 255), blur=40,
                    alpha=220)
    img = title_block(img, "ASTRAL AGE", "A  P I L O T  I N  S T A R  M A G I C")
    return finish(img.convert("RGB"), rng)


def shot2(rng):
    """Chrome geometry: floating pyramid and rings over a synthwave grid."""
    img = base_img(rng, [(0.0, (4, 10, 24)), (0.55, (14, 22, 60)),
                         (1.0, (70, 20, 80))])
    img = glow_spot(img, 540, 780, 420, (90, 200, 255), blur=90, alpha=130)
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    grid_floor(d, 1330)
    img.alpha_composite(ov)
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    chrome_ring(d, 540, 780, 420, width=12)
    chrome_ring(d, 540, 780, 480, width=6)
    img.alpha_composite(ov)
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    chrome_pyramid(ImageDraw.Draw(ov), 540, 760, 300)
    img.alpha_composite(ov)
    img = glow_spot(img, 540, 460, 120, (255, 255, 255), blur=50, alpha=120)
    return finish(img.convert("RGB"), rng)


def shot3(rng):
    """The sigil: a huge glowing rune circle, traveller reaching below."""
    img = base_img(rng, [(0.0, (10, 6, 28)), (0.6, (30, 12, 60)),
                         (1.0, (8, 4, 16))])
    img = glow_spot(img, 540, 800, 420, (120, 240, 255), blur=100, alpha=150)
    glow_draw(img, lambda dd: sigil(dd, 540, 800, 380), blur=12)
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    for k in range(10):
        a = math.radians(k * 36 + 10)
        ox = 540 + math.cos(a) * 470
        oy = 800 + math.sin(a) * 470
        d.ellipse([ox - 9, oy - 9, ox + 9, oy + 9], fill=(255, 210, 120, 255))
    traveller(d, 540, 1580, 0.7, staff=False)
    img.alpha_composite(ov)
    return finish(img.convert("RGB"), rng)


def shot4(rng):
    """Crystal cavern: giant glowing crystals, light beams, small traveller."""
    img = base_img(rng, [(0.0, (4, 10, 26)), (0.55, (10, 40, 60)),
                         (1.0, (6, 8, 18))])
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    for x0, top_w in [(120, 260), (700, 340), (380, 200)]:
        d.polygon([(x0, 0), (x0 + top_w, 0), (x0 + top_w + 260, H),
                   (x0 - 260, H)], fill=(160, 230, 255, 26))
    img.alpha_composite(ov)
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    crystal(d, 540, 1720, 330, 950)
    crystal(d, 190, 1740, 200, 560, color=(255, 140, 220),
            tip=(255, 220, 240))
    crystal(d, 900, 1740, 220, 640, color=(170, 140, 255),
            tip=(230, 220, 255))
    img.alpha_composite(ov)
    img = glow_spot(img, 540, 770, 130, (200, 250, 255), blur=50, alpha=220)
    img = glow_spot(img, 190, 1180, 90, (255, 140, 220), blur=40, alpha=160)
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    traveller(ImageDraw.Draw(ov), 800, 1720, 0.62, staff=False)
    img.alpha_composite(ov)
    return finish(img.convert("RGB"), rng)


def shot5(rng):
    """The bridge: chrome walkway across the void to a neon portal."""
    img = base_img(rng, [(0.0, (26, 8, 40)), (0.55, (70, 20, 90)),
                         (1.0, (6, 4, 14))])
    img = glow_spot(img, 540, 700, 380, (255, 90, 200), blur=100, alpha=160)
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    d.polygon([(140, H), (940, H), (640, 1080), (440, 1080)],
              fill=(40, 34, 70, 255))
    d.polygon([(140, H), (940, H), (640, 1080), (440, 1080)],
              outline=(255, 120, 220, 255), width=5)
    for t in (0.25, 0.5, 0.75):
        y = H - (H - 1080) * t
        x0 = 140 + (440 - 140) * t
        x1 = 940 - (940 - 640) * t
        d.line([x0, y, x1, y], fill=(120, 230, 255, 255), width=4)
    img.alpha_composite(ov)
    glow_draw(img, lambda dd: chrome_ring(dd, 540, 700, 330, width=16), blur=10)
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    traveller(ImageDraw.Draw(ov), 540, 1180, 0.8)
    img.alpha_composite(ov)
    return finish(img.convert("RGB"), rng)


def shot6(rng):
    """The traveller, close up: hood, glowing eyes, sigil emblem, bokeh."""
    img = base_img(rng, [(0.0, (8, 5, 20)), (0.6, (34, 14, 52)),
                         (1.0, (10, 6, 18))], stars=500)
    bok = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    db = ImageDraw.Draw(bok)
    for _ in range(26):
        x = float(rng.uniform(0, W))
        y = float(rng.uniform(0, H))
        r = float(rng.uniform(24, 90))
        col = [(140, 230, 255), (255, 120, 210), (255, 200, 120),
               (170, 130, 255)][int(rng.integers(0, 4))]
        db.ellipse([x - r, y - r, x + r, y + r], fill=col + (70,))
    img.alpha_composite(bok.filter(ImageFilter.GaussianBlur(24)))
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    traveller(ImageDraw.Draw(ov), 540, 1920, 2.1, rim=(170, 250, 255),
              staff=False)
    sigil(ImageDraw.Draw(ov), 540, 1560, 95, color=(255, 214, 130),
          gold=(255, 214, 130))
    img.alpha_composite(ov)
    img = glow_spot(img, 540 - 46, 1139, 60, (150, 245, 255), blur=30,
                    alpha=180)
    img = glow_spot(img, 540 + 46, 1139, 60, (150, 245, 255), blur=30,
                    alpha=180)
    return finish(img.convert("RGB"), rng)


def shot7(rng):
    """The vortex: swirling stargate of chrome rings, traveller at the edge."""
    img = base_img(rng, [(0.0, (6, 4, 16)), (0.6, (40, 14, 70)),
                         (1.0, (8, 4, 16))], stars=1400)
    img = glow_spot(img, 540, 820, 460, (150, 120, 255), blur=110, alpha=170)
    cols = [(255, 80, 200), (90, 220, 255), (255, 210, 120), (170, 120, 255)]
    glow_draw(img, lambda dd: vortex(dd, 540, 820, 420, cols), blur=10)
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    chrome_ring(d, 540, 820, 500, width=8)
    traveller(d, 180, 1700, 0.55, staff=False)
    img.alpha_composite(ov)
    return finish(img.convert("RGB"), rng)


def shot8(rng):
    """Return: the same ridge at dawn, traveller holding the glowing orb."""
    img = base_img(rng, [(0.0, (10, 8, 30)), (0.55, (80, 40, 90)),
                         (1.0, (200, 110, 70))])
    d = ImageDraw.Draw(img)
    planet(d, 880, 330, 110)
    glow_draw(img, lambda dd: sigil(dd, 260, 520, 120,
                                    color=(255, 230, 150),
                                    gold=(255, 230, 150)), blur=8)
    img = glow_spot(img, 540, 300, 500, (255, 190, 120), blur=110, alpha=70)
    ridge_d = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    ridge(ImageDraw.Draw(ridge_d), rng, 1560, H)
    img.alpha_composite(ridge_d)
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    top = traveller(ImageDraw.Draw(ov), 540, 1640, 1.0)
    img.alpha_composite(ov)
    img = glow_spot(img, top[0], top[1], 200, (255, 220, 150), blur=70,
                    alpha=230)
    img = glow_spot(img, 540, 900, 300, (255, 180, 120), blur=90, alpha=50)
    return finish(img.convert("RGB"), rng)


SHOTS = [shot1, shot2, shot3, shot4, shot5, shot6, shot7, shot8]


# ---------------------------------------------------------------- assembly
def run(cmd):
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def build_audio(path):
    freqs = [(110, 0.14), (130.81, 0.12), (164.81, 0.12), (220, 0.08),
             (329.63, 0.05)]
    args = []
    parts = []
    for j, (f, v) in enumerate(freqs):
        args += ["-f", "lavfi", "-i",
                 f"sine=frequency={f}:sample_rate=44100:duration={DURATION}"]
        parts.append(f"[{j}:a]volume={v},afade=t=in:st=0:d=6,"
                     f"afade=t=out:st={DURATION - 6}:d=6[a{j}]")
    mix = "".join(f"[a{j}]" for j in range(len(freqs)))
    fc = ";".join(parts) + ";" + mix + (
        f"amix=inputs={len(freqs)}:normalize=0,"
        "tremolo=f=0.1:d=0.35,volume=0.9,"
        "aecho=0.8:0.7:60|90:0.25|0.18[aout]")
    run(["ffmpeg", "-v", "error", "-y"] + args +
        ["-filter_complex", fc, "-map", "[aout]", "-t", str(DURATION),
         "-c:a", "aac", "-b:a", "128k", path])


def main():
    os.makedirs(WORK, exist_ok=True)
    frames = []
    for i, fn in enumerate(SHOTS):
        rng = np.random.default_rng(1000 + i)
        img = fn(rng)
        p = os.path.join(WORK, f"frame-{i}.png")
        img.convert("RGB").save(p)
        frames.append(p)
        print(f"frame {i} saved", flush=True)
        del img
        gc.collect()

    segs = []
    for i, p in enumerate(frames):
        seg = os.path.join(WORK, f"seg-{i}.mp4")
        z = ("min(1+0.0006*on,1.15)" if i % 2 == 0
             else "max(1.15-0.0006*on,1.0)")
        run(["ffmpeg", "-v", "error", "-y", "-i", p, "-vf",
             f"zoompan=z='{z}':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)'"
             f":d={SEG_S * FPS}:s=1080x1920:fps={FPS}",
             "-frames:v", str(SEG_S * FPS), "-c:v", "libx264",
             "-pix_fmt", "yuv420p", "-preset", "veryfast", "-crf", "20", seg])
        segs.append(seg)

    audio = os.path.join(WORK, "pad.m4a")
    build_audio(audio)

    # xfade chain: 8 x 8s segments, 1s fades -> 57 s
    args = []
    for s in segs:
        args += ["-i", s]
    args += ["-i", audio]
    trans = ["fade", "fade", "dissolve", "fade", "fadeblack", "fade",
             "dissolve"]
    fc = ""
    prev = "0:v"
    off = SEG_S - XFADE_S
    for k in range(7):
        nxt = f"x{k}"
        fc += (f"[{prev}][{k + 1}:v]xfade=transition={trans[k]}"
               f":duration={XFADE_S}:offset={off}[{nxt}];")
        prev = nxt
        off += SEG_S - XFADE_S
    fc += f"[{prev}]format=yuv420p[v]"
    out = os.path.join(HERE, "video.mp4")
    crf = 23
    while True:
        run(["ffmpeg", "-v", "error", "-y"] + args +
            ["-filter_complex", fc, "-map", "[v]",
             "-map", f"{len(segs)}:a", "-c:v", "libx264", "-crf", str(crf),
             "-preset", "medium", "-pix_fmt", "yuv420p",
             "-movflags", "+faststart", "-c:a", "aac", "-b:a", "128k",
             "-t", str(DURATION), out])
        size = os.path.getsize(out)
        print(f"video.mp4: {size / 1e6:.1f} MB at crf {crf}")
        if size <= 20_000_000 or crf >= 30:
            break
        crf += 3
    print(out)
    return out


if __name__ == "__main__":
    main()
