"""역설계 툴 사용 영상 — 자동 녹화(gui_demo_record.js)에 자막·경과 시간·확대를 입힌다.

사용: python gui_demo_compose.py raw.webm marks.json out.mp4
계산 구간(실행 클릭 → 완료)은 빨리 감기 없이 실제 시간 그대로 둔다.
"""
import json
import subprocess
import sys

from PIL import Image, ImageDraw

from compose import ACCENT, WHITE, font, text_box

FPS = 24
GREEN = (90, 210, 120)


def ease(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


def main(raw, marks_path, out):
    m = json.load(open(marks_path))
    W, H = 1280, 720
    t_end = m["end"] + 0.6
    hold = 3.0                                     # 끝 장면 정지 + 마무리 문구
    dec = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-i", raw, "-vf", f"fps={FPS},scale={W}:{H}",
                            "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)
    enc = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
                            "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-crf", "20",
                            "-pix_fmt", "yuv420p", "-movflags", "+faststart", out], stdin=subprocess.PIPE)
    caps = [  # (시작, 끝, 장, 자막)
        (0.0, m["click"] - 0.2, "① 입력",
         "설계자가 넣는 것: 원하는 추력 곡선(CSV) + 하드웨어 조건 (케이스 Ø44 · 74 mm × 3 · 노즐목 Ø10.5)"),
        (m["click"] - 0.2, m["run"] + 2.0, "② 실행", "형상 치수는 넣지 않는다 — 버튼 한 번"),
        (m["run"] + 2.0, m["done"] + 0.3, "② 실행",
         "형상 DB 1,226개 채점 → 형상 유지 미세조절  (실제 속도 · 빨리 감기 없음)"),
        (m["done"] + 0.3, m["plots"] - 0.2, "③ 결과",
         "사양 5개 모두 허용 10 % 이내 · 제작 제약 7개 통과 — 자동 판정"),
        (m["plots"] - 0.2, m["plots_end"] + 0.6, "③ 결과",
         "목표와 예측 곡선이 겹친다 — 제안 형상: 3로브 스타 코어"),
        (m["plots_end"] + 0.6, t_end + hold, "④ 제작 파일",
         "코어 핀(맨드릴) · 몰드 등 STL 11개 — 바로 주조 준비"),
    ]
    elapsed = m["done"] - m["click"]
    bx, by, bw, bh = m["bbox"]
    ch = bw * H / W
    cy = min(max(by + bh / 2 - ch / 2, 0), H - ch)
    zoom_box = (bx, cy, bx + bw, cy + ch)
    last = None
    n = int((t_end + hold) * FPS)
    for i in range(n):
        t = i / FPS
        buf = dec.stdout.read(W * H * 3) if t <= t_end else b""
        if len(buf) == W * H * 3:
            last = Image.frombytes("RGB", (W, H), buf)
        im = last.copy()
        z = ease((t - m["plots"]) / 0.8) * (1 - ease((t - m["plots_end"]) / 0.8))
        if z > 0:
            box = [a + (b - a) * z for a, b in zip((0, 0, W, H), zoom_box)]
            im = im.crop(tuple(int(v) for v in box)).resize((W, H), Image.LANCZOS)
        im = im.convert("RGBA")
        ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        dr = ImageDraw.Draw(ov)
        for t0, t1, chap, cap in caps:
            if t0 <= t <= t1:
                a = min(1.0, (t - t0) / 0.3, (t1 - t) / 0.3 + (1 if t1 >= t_end else 0))
                text_box(dr, (W - 28, 54), chap, font(24), a, pad=10, fill=ACCENT, anchor="ra")
                text_box(dr, (W // 2, H - 34), cap, font(24), a, pad=12, anchor="mb")
        if t >= m["click"]:                         # 경과 시간 배지
            run = t < m["done"]
            sec = (t - m["click"]) if run else elapsed
            a = 1.0 if t < m["done"] + 6 else max(0.0, 1 - (t - m["done"] - 6) / 0.5)
            if a > 0:
                txt = f"계산 중  {sec:4.1f} s" if run else f"완료  {sec:.1f} s"
                text_box(dr, (W - 28, 110), txt, font(34), a, pad=12,
                         fill=WHITE if run else GREEN, anchor="ra")
        if t > t_end:                               # 마무리 문구
            a = ease((t - t_end) / 0.6)
            dr.rectangle((0, 0, W, H), fill=(8, 10, 16, int(150 * a)))
            text_box(dr, (W // 2, H // 2 - 30), "목표 곡선 → 버튼 한 번 → 주조 가능한 형상",
                     font(40), a, pad=16, fill=WHITE, anchor="mm")
            text_box(dr, (W // 2, H // 2 + 40), f"계산 {elapsed:.0f}초 · 사양 · 제작 판정 · CAD 파일까지",
                     font(28), a, pad=12, fill=ACCENT, anchor="mm")
        enc.stdin.write(Image.alpha_composite(im, ov).convert("RGB").tobytes())
    enc.stdin.close()
    enc.wait()
    dec.kill()


if __name__ == "__main__":
    main(*sys.argv[1:4])
