#!/usr/bin/env python3
"""Generate publication-grade high-DPI benchmark chart for GitHub, Hugging Face, and X."""
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

OUT = Path(__file__).resolve().parent.parent / "assets" / "speed_progression.png"
OUT.parent.mkdir(parents=True, exist_ok=True)

W, H = 2400, 1420
BG = (13, 17, 23)          # #0D1117 GitHub dark canvas
PANEL = (22, 27, 34)       # #161B22 elevated card
PANEL_HI = (28, 34, 48)    # subtle highlight row
BORDER = (48, 54, 61)      # #30363D hairline
GRID = (35, 41, 50)
TXT = (240, 246, 252)      # #F0F6FC
MUTED = (139, 148, 158)    # #8B949E
DIM = (110, 118, 129)

SF_PATH = "/System/Library/Fonts/SFNS.ttf"
MONO_PATH = "/System/Library/Fonts/SFNSMono.ttf"

def sf(sz, weight="Regular"):
    f = ImageFont.truetype(SF_PATH, sz)
    f.set_variation_by_name(weight)
    return f

def f_reg(sz): return sf(sz, "Regular")
def f_med(sz): return sf(sz, "Medium")
def f_semi(sz): return sf(sz, "Semibold")
def f_bold(sz): return sf(sz, "Bold")
def f_mono(sz, weight="Regular"):
    f = ImageFont.truetype(MONO_PATH, sz)
    f.set_variation_by_name(weight)
    return f

def draw_gradient_bar(img, x0, y0, x1, y1, c_left, c_right, radius=12):
    bw = max(1, int(x1 - x0))
    bh = max(1, int(y1 - y0))
    bar = Image.new("RGBA", (bw, bh), (0, 0, 0, 0))
    px = bar.load()
    for x in range(bw):
        t = x / max(1, bw - 1)
        r = int(c_left[0] + (c_right[0] - c_left[0]) * t)
        g = int(c_left[1] + (c_right[1] - c_left[1]) * t)
        b = int(c_left[2] + (c_right[2] - c_left[2]) * t)
        for y in range(bh):
            px[x, y] = (r, g, b, 255)
    mask = Image.new("L", (bw, bh), 0)
    md = ImageDraw.Draw(mask)
    md.rounded_rectangle([0, 0, bw - 1, bh - 1], radius=radius, fill=255)
    img.paste(bar, (int(x0), int(y0)), mask)

def draw_pill(draw, x, y, text, font, fg, bg, border=None, pad_x=18, pad_y=8, radius=10, right_align=False):
    bbox = draw.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    w, h = tw + pad_x * 2, th + pad_y * 2
    if right_align:
        x = x - w
    draw.rounded_rectangle([x, y, x + w, y + h], radius=radius, fill=bg, outline=border, width=2 if border else 0)
    draw.text((x + pad_x - bbox[0], y + pad_y - bbox[1]), text, font=font, fill=fg)
    return w, h

img = Image.new("RGBA", (W, H), BG + (255,))
draw = ImageDraw.Draw(img)

# Outer card border
draw.rounded_rectangle([24, 24, W - 24, H - 24], radius=28, fill=BG, outline=BORDER, width=2)

# Subtle top accent bar
draw_gradient_bar(img, 26, 26, W - 26, 34, (59, 130, 246), (249, 115, 22), radius=4)

# Header eyebrow pill
draw_pill(
    draw, 84, 68,
    "APPLE M5 MAX (48 GB)  ·  QWEN4-35B-A3B (56.4B TOTAL / 3B ACTIVE)  ·  20 AUTONOMOUS AI RESEARCHERS",
    f_semi(21), (147, 197, 253), (23, 37, 58), border=(56, 139, 253), pad_x=20, pad_y=10, radius=12
)

# Title & subtitle
draw.text((84, 130), "Decode Speed Progression: 91.4 → 294.7 tok/s (3.22×)", font=f_bold(54), fill=TXT)
draw.text(
    (84, 202),
    "4-workload deterministic average (Code, Math, Prose, 4K Long-Ctx) · Zero backbone fine-tuning · Apple Metal 4 + MLX",
    font=f_reg(26), fill=MUTED
)

# Chart frame
CHART_X0 = 84
CHART_X1 = W - 84
CHART_Y0 = 266
CHART_Y1 = 1136
draw.rounded_rectangle([CHART_X0, CHART_Y0, CHART_X1, CHART_Y1], radius=20, fill=PANEL, outline=BORDER, width=2)

# Bar area geometry
LABEL_X = CHART_X0 + 36
BAR_X0 = 670
BAR_X1 = 1790
BAR_MAX_VAL = 320.0
VAL_X_PAD = 22

# Vertical gridlines & axis labels
ticks = [0, 50, 100, 150, 200, 250, 300]
for t in ticks:
    gx = BAR_X0 + (t / BAR_MAX_VAL) * (BAR_X1 - BAR_X0)
    draw.line([(gx, CHART_Y0 + 34), (gx, CHART_Y1 - 54)], fill=GRID, width=2)
    lbl = f"{t}"
    bb = draw.textbbox((0, 0), lbl, font=f_mono(22))
    draw.text((gx - (bb[2] - bb[0]) / 2, CHART_Y1 - 44), lbl, font=f_mono(22), fill=DIM)
draw.text((BAR_X1 + 18, CHART_Y1 - 44), "tok/s", font=f_mono(22), fill=DIM)

rows = [
    ("0. USB GGUF Baseline", "llama-server 2.86.0 · external USB", 91.37, "1.00×", "baseline", MUTED, (33, 38, 45), (72, 79, 88), (99, 110, 123), False),
    ("1. NVMe GGUF Baseline", "llama-server 2.86.0 · internal NVMe", 99.22, "1.09×", "15/16 quality", MUTED, (33, 38, 45), (84, 96, 112), (112, 128, 148), False),
    ("2. Best llama.cpp MTP", "R02+R03: --spec-type draft-mtp -n 1", 116.80, "1.28×", "15/16 quality", (147, 197, 253), (28, 40, 56), (71, 107, 150), (96, 145, 200), False),
    ("3. Stock MLX TensorFold", "R04: GGUF → MLX 4b-g32 + GDN perm32", 157.65, "1.73×", "16/16 · PPL 5.10", (147, 197, 253), (24, 42, 68), (37, 99, 235), (59, 130, 246), False),
    ("4. 7-Researcher Metal 4 Stack", "R06–R10 + R15 + R19 · 0 weight changes", 189.75, "2.08×", "16/16 · 0.00% PPL", (125, 211, 252), (18, 46, 66), (2, 132, 199), (14, 165, 233), False),
    ("5. Mode A — 100% Pure Lossless", "+ R16 v3 MTP (2-min FT, 0 target Δ)", 257.83, "2.82×", "16/16 · 0.00% PPL", (110, 231, 183), (16, 52, 42), (5, 150, 105), (16, 185, 129), False),
    ("6. + R12 2-Bit ALS GPU PLE", "26.9 GiB all-GPU · top_k=8", 259.77, "2.84×", "16/16 · -1.08% PPL", (94, 234, 212), (15, 52, 54), (13, 148, 136), (20, 184, 166), False),
    ("7. Mode B — Sweet-Spot (Recommended)", "+ R14 top_k=7 (α=0) · 0 backbone FT", 268.21, "2.94×", "16/16 · -1.98% PPL", (216, 180, 254), (49, 28, 82), (124, 58, 237), (168, 85, 247), True),
    ("8. Mode C — Max-Speed Turbo", "+ R14 top_k=6 (α=0) · 354 tok/s peak", 294.66, "3.22×", "15/16 · +0.58% PPL", (253, 186, 116), (68, 36, 16), (234, 88, 12), (251, 146, 60), True),
]

ROW_TOP = CHART_Y0 + 30
ROW_H = 87
BAR_H = 44

for idx, (title, sub, val, mult, badge, b_fg, b_bg, c1, c2, hi) in enumerate(rows):
    ry = ROW_TOP + idx * ROW_H
    if hi:
        draw.rounded_rectangle(
            [CHART_X0 + 16, ry + 2, CHART_X1 - 16, ry + ROW_H - 6],
            radius=12, fill=PANEL_HI, outline=(66, 75, 96), width=1
        )
    # Left 2-line label
    draw.text((LABEL_X, ry + 11), title, font=f_bold(25) if hi else f_semi(24), fill=TXT)
    draw.text((LABEL_X, ry + 45), sub, font=f_reg(20), fill=MUTED)

    # Bar
    bx1 = BAR_X0 + (val / BAR_MAX_VAL) * (BAR_X1 - BAR_X0)
    by0 = ry + (ROW_H - BAR_H) // 2 - 2
    by1 = by0 + BAR_H
    draw_gradient_bar(img, BAR_X0, by0, bx1, by1, c1, c2, radius=10)

    # Speedup inside bar
    m_font = f_bold(21)
    mbb = draw.textbbox((0, 0), mult, font=m_font)
    mw, mh = mbb[2] - mbb[0], mbb[3] - mbb[1]
    if (bx1 - BAR_X0) > mw + 36:
        draw.text((bx1 - mw - 16, by0 + (BAR_H - mh) // 2 - mbb[1]), mult, font=m_font, fill=(255, 255, 255))

    # Numeric value right of bar (no leading space!)
    v_str = f"{val:.1f} tok/s"
    v_font = f_bold(27) if hi else f_semi(25)
    vbb = draw.textbbox((0, 0), v_str, font=v_font)
    vh = vbb[3] - vbb[1]
    vx = bx1 + VAL_X_PAD
    draw.text((vx, by0 + (BAR_H - vh) // 2 - vbb[1]), v_str, font=v_font, fill=TXT)

    # Right-aligned quality/PPL badge
    draw_pill(draw, CHART_X1 - 36, by0 + 4, badge, f_med(21), b_fg, b_bg, pad_x=18, pad_y=7, radius=10, right_align=True)

# Bottom 4 KPI cards
kpis = [
    ("354.0 tok/s", "Peak Decode Speed", "Mode C · 4K Long-Ctx 341.6 · Math 334.0", (251, 146, 60)),
    ("4,849 tok/s", "4K Prefill Speed", "TTFT 837 ms (down from 2,228 ms, 2.66×)", (56, 189, 248)),
    ("26.89 GiB", "Full 56.4B Model in VRAM", "2-bit ALS halved 12.8 GB Engram → 6.4 GB", (52, 211, 153)),
    ("4.9966 PPL", "Mode B (-1.98% Better)", "16/16 Quality · 4/4 Engram · 0 Backbone FT", (192, 132, 252)),
]
KPI_Y0 = 1168
KPI_Y1 = 1324
GAP = 24
CARD_W = (CHART_X1 - CHART_X0 - GAP * 3) // 4

for i, (big, label, desc, accent) in enumerate(kpis):
    cx0 = CHART_X0 + i * (CARD_W + GAP)
    cx1 = cx0 + CARD_W
    draw.rounded_rectangle([cx0, KPI_Y0, cx1, KPI_Y1], radius=16, fill=PANEL, outline=BORDER, width=2)
    draw.rounded_rectangle([cx0 + 2, KPI_Y0 + 18, cx0 + 8, KPI_Y1 - 18], radius=3, fill=accent)
    draw.text((cx0 + 28, KPI_Y0 + 16), big, font=f_bold(40), fill=accent)
    draw.text((cx0 + 28, KPI_Y0 + 70), label, font=f_semi(22), fill=TXT)
    draw.text((cx0 + 28, KPI_Y0 + 104), desc, font=f_reg(18), fill=MUTED)

# Footer
draw.text(
    (84, H - 64),
    "github.com/vkhrystych/qwen4-m5-speedrun   ·   huggingface.co/vkhrystych/Qwen4-35B-A3B-M5-Speedrun   ·   Apache-2.0",
    font=f_mono(20), fill=DIM
)

img.convert("RGB").save(OUT, "PNG", optimize=True)
print(f"Saved {OUT} ({OUT.stat().st_size / 1024:.1f} KB, {W}x{H})")
