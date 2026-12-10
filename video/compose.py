"""렌더된 PNG 프레임에 한글 자막·라벨·마지막 설명 패널을 합성한다.

    python compose.py FRAMES_DIR LABELS_JSON OUT_DIR

자막 시간표는 build_scene.T 와 같은 프레임 번호를 쓴다 (bpy 없이 동작하도록 값만 복사).
"""
from __future__ import annotations

import json
import math
import os
import sys

from PIL import Image, ImageDraw, ImageFont

FONT = "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc"
T = dict(fire0=1, cut0=110, cut1=190, burnout=250, explode0=270, explode1=350,
         iso0=360, iso1=455, cast0=470, kno3_0=480, kno3_1=545, sorb0=555, sorb1=615,
         melt0=630, melt1=745, pour0=760, pour1=870, cure0=875, cure1=930,
         demold0=935, demold1=1000, asm0=1015, asm1=1140, tool0=1150, end=1275)

ACCENT = (255, 140, 40)
WHITE = (245, 245, 245)

# (시작, 끝, 장 제목, 자막)
CAPTIONS = [
    (1, 108, "① 연소", "연소 중인 고체 로켓 모터 — 추진제가 코어 표면부터 타며 고온 가스를 노즐로 내뿜는다"),
    (110, 262, "② 단면", "모터 단면 — 케이스 안에 추진제 그레인 3개 (74 mm × 3, 간격 4 mm)"),
    (268, 356, "③ 분해", "연소가 끝난 모터를 분해한다: 전방 벌크헤드 · 노즐 · 케이스 · 라이너 · 스페이서 링 · 그레인"),
    (360, 460, "④ 그레인", "추진제 그레인 1개 — 가운데 코어가 연소면이 된다"),
    (470, 550, "⑤ 계량", "질산칼륨(KNO₃) 65 %를 냄비에 넣는다"),
    (551, 626, "⑤ 계량", "솔비톨 35 %를 넣는다 — KNSB 추진제, 질량비 65 : 35"),
    (627, 755, "⑥ 용융", "120 °C로 가열하면서 저어 균일한 흰색 슬러리로 녹인다 (캐러멀화 없이)"),
    (756, 872, "⑦ 주조", "가운데 맨드릴이 박힌 몰드에 붓는다 — 맨드릴 모양이 곧 코어 모양"),
    (873, 934, "⑧ 경화", "식혀서 굳힌다"),
    (935, 1008, "⑨ 탈형", "맨드릴을 뽑고 몰드를 열어 그레인을 꺼낸다"),
    (1009, 1148, "⑩ 조립", "같은 방법으로 만든 그레인 3개를 케이스에 넣고 전방 벌크헤드를 닫는다"),
    (1149, 1275, "⑪ 역설계", "어떤 코어(맨드릴) 형상으로 주조할지 — 역설계 툴이 정한다"),
]

# (시작, 끝, 앵커, 글자, 글자 오프셋(px @1280))
LABELS = [
    (150, 262, "case", "케이스 (알루미늄)", (60, -70)),
    (150, 262, "grain", "추진제 그레인 (KNSB)", (-120, -80)),
    (165, 262, "core", "코어 = 연소면", (-40, 110)),
    (165, 262, "nozzle", "노즐 (노즐목 Ø10.5 mm)", (-30, 95)),
    (165, 262, "closure", "전방 벌크헤드 (압력 포트)", (30, 90)),
    (180, 262, "spacer", "스페이서 링", (40, 95)),
    (400, 458, "g_outer", "외경 Ø40 mm", (30, -55)),
    (410, 458, "g_inner", "코어 Ø15.5 mm", (110, -60)),
    (420, 458, "g_end1", "길이 74 mm", (60, 45)),
    (790, 870, "mandrel", "맨드릴", (70, -40)),
    (950, 1000, "mandrel", "맨드릴", (70, -20)),
    (965, 1008, "cast", "주조된 그레인", (110, -40)),
]


def font(sz):
    return ImageFont.truetype(FONT, sz)


def ease(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


def fade(f, f0, f1, d=8):
    return ease((f - f0) / d) * ease((f1 - f) / d)


def text_box(dr, xy, txt, fnt, alpha, pad=10, fill=WHITE, bg=(10, 12, 18), anchor="la"):
    if alpha <= 0.01:
        return
    l, t, r, b = dr.textbbox(xy, txt, font=fnt, anchor=anchor)
    dr.rounded_rectangle((l - pad, t - pad, r + pad, b + pad), radius=8,
                         fill=(*bg, int(170 * alpha)))
    dr.text(xy, txt, font=fnt, fill=(*fill, int(255 * alpha)), anchor=anchor)


def star_poly(cx, cy, r_in, r_out, n=5, rot=-math.pi / 2):
    pts = []
    for i in range(2 * n):
        r = r_out if i % 2 == 0 else r_in
        a = rot + math.pi * i / n
        pts.append((cx + r * math.cos(a), cy + r * math.sin(a)))
    return pts


def tool_panel(dr, W, H, s, a):
    """마지막 장: 목표 추력 곡선 → 역설계 툴 → 맨드릴(코어) 형상 → 주조."""
    if a <= 0.01:
        return
    A = lambda v: int(v * a)
    x0, y0, x1, y1 = W * 0.52, H * 0.10, W * 0.97, H * 0.86
    dr.rounded_rectangle((x0, y0, x1, y1), radius=int(16 * s), fill=(12, 14, 22, A(225)),
                         outline=(*ACCENT, A(255)), width=max(1, int(2 * s)))
    cx = (x0 + x1) / 2
    dr.text((cx, y0 + 30 * s), "역설계 툴이 하는 일", font=font(int(30 * s)),
            fill=(*ACCENT, A(255)), anchor="mt")
    steps = ["목표 추력 곡선 (사양)", "역설계 툴", "코어 = 맨드릴 형상", "몰드에 주조 → 시험"]
    ys = [y0 + (90 + 62 * i) * s for i in range(4)]
    for i, (t, y) in enumerate(zip(steps, ys)):
        f = font(int(24 * s))
        l, tt, r, b = dr.textbbox((cx, y), t, font=f, anchor="mt")
        col = (*ACCENT, A(255)) if i == 1 else (*WHITE, A(255))
        dr.rounded_rectangle((l - 14 * s, tt - 8 * s, r + 14 * s, b + 8 * s), radius=int(8 * s),
                             outline=col, width=max(1, int(2 * s)),
                             fill=(40, 26, 12, A(255)) if i == 1 else None)
        dr.text((cx, y), t, font=f, fill=col, anchor="mt")
        if i < 3:
            dr.text((cx, y + 36 * s), "▼", font=font(int(16 * s)), fill=(*WHITE, A(200)),
                    anchor="mt")
    # 단면 비교: 원형 코어 / 스타 코어
    yc = y0 + 400 * s
    R, r = 52 * s, 20 * s
    for k, (xc, lab) in enumerate(((cx - 105 * s, "원형 코어"), (cx + 105 * s, "스타 코어"))):
        dr.ellipse((xc - R, yc - R, xc + R, yc + R), fill=(219, 178, 115, A(255)))
        if k == 0:
            dr.ellipse((xc - r, yc - r, xc + r, yc + r), fill=(12, 14, 22, A(255)))
        else:
            dr.polygon(star_poly(xc, yc, r * 0.75, r * 1.75), fill=(12, 14, 22, A(255)))
        dr.text((xc, yc + R + 12 * s), lab, font=font(int(20 * s)), fill=(*WHITE, A(255)),
                anchor="mt")
    dr.text((cx, y1 - 22 * s), "코어 형상이 바뀌면 연소면 변화 → 추력 곡선이 바뀐다",
            font=font(int(18 * s)), fill=(*WHITE, A(220)), anchor="mb")


def compose(frames_dir, labels_path, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    labels = json.load(open(labels_path))
    files = sorted(fn for fn in os.listdir(frames_dir) if fn.endswith(".png"))
    for fn in files:
        f = int("".join(ch for ch in fn if ch.isdigit()))
        im = Image.open(os.path.join(frames_dir, fn)).convert("RGBA")
        W, H = im.size
        s = W / 1280
        ov = Image.new("RGBA", im.size, (0, 0, 0, 0))
        dr = ImageDraw.Draw(ov)
        for f0, f1, chap, cap in CAPTIONS:
            if f0 <= f <= f1:
                a = fade(f, f0, f1)
                text_box(dr, (int(28 * s), int(26 * s)), chap, font(int(26 * s)), a,
                         pad=int(10 * s), fill=ACCENT)
                text_box(dr, (W // 2, H - int(40 * s)), cap, font(int(25 * s)), a,
                         pad=int(12 * s), anchor="mb")
        row = labels.get(str(f), {})
        for f0, f1, k, txt, (dx, dy) in LABELS:
            if f0 <= f <= f1 and k in row:
                a = fade(f, f0, f1, 10)
                x, y, _ = row[k]
                px, py = x * W, y * H
                tx, ty = px + dx * s, py + dy * s
                dr.line((px, py, tx, ty), fill=(*WHITE, int(220 * a)), width=max(1, int(2 * s)))
                rr = 4 * s
                dr.ellipse((px - rr, py - rr, px + rr, py + rr), fill=(*ACCENT, int(255 * a)))
                text_box(dr, (tx, ty), txt, font(int(21 * s)), a, pad=int(6 * s),
                         anchor="lm" if dx >= 0 else "rm")
        if f >= T["tool0"]:
            tool_panel(dr, W, H, s, ease((f - T["tool0"] - 10) / 20))
        Image.alpha_composite(im, ov).convert("RGB").save(os.path.join(out_dir, f"c{f:04d}.png"))


if __name__ == "__main__":
    compose(*sys.argv[1:4])
