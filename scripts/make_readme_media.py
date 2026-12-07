"""Render the README demo media from the deployed model's real outputs.

Reads the NIH test images and the precomputed predictions that the web app's home-page demo replays
(serving/frontend/samples on the lunglens-ui-deploy branch) and writes:
  docs/demo.gif     animated scan -> localize -> score -> triage, cycling through --animate
  docs/samples.png  still gallery of --gallery
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

WHITE, BG, LINE, TRACK = (255, 255, 255), (248, 250, 252), (226, 232, 240), (241, 245, 249)
INK, MUTED, FAINT, BLUE = (15, 23, 42), (100, 116, 139), (148, 163, 184), (37, 99, 235)
TRIAGE = {"urgent": ((220, 38, 38), (254, 226, 226)), "review": ((217, 119, 6), (254, 243, 199)),
          "routine": ((22, 163, 74), (220, 252, 231))}  # fmt: skip
STEPS = ["SCAN", "LOCALIZE", "SCORE", "TRIAGE"]
# animation timeline in seconds: (start, end) of each step, then a hold on the final frame
FADE, PHASES, HOLD_MS, FRAME_MS = 0.4, [(0.4, 2.0), (2.0, 2.8), (2.8, 4.6), (4.6, 5.0)], 3200, 80
W, H, IMG = 720, 404, 320


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    for name in (["segoeuib.ttf", "DejaVuSans-Bold.ttf", "arialbd.ttf"] if bold
                 else ["segoeui.ttf", "DejaVuSans.ttf", "arial.ttf"]):  # fmt: skip
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default(size)


def ramp(t: float, a: float, b: float) -> float:
    return float(np.clip((t - a) / (b - a), 0, 1))


def ease(x: float) -> float:
    return 1 - (1 - x) ** 3


def mix(c1, c2, k: float) -> tuple:
    """Colour c2 faded in over c1 by k."""
    return tuple(round(a + (b - a) * k) for a, b in zip(c1, c2))


def pretty(label: str) -> str:
    return label.replace("_", " ")


class Sample:
    def __init__(self, s: dict, samples_dir: Path, size: int):
        self.s, self.size = s, size
        g = cv2.imread(str(samples_dir / s["file"]), cv2.IMREAD_GRAYSCALE)
        self.xray = cv2.cvtColor(cv2.resize(g, (size, size), interpolation=cv2.INTER_AREA), cv2.COLOR_GRAY2RGB)
        # same look as the web app: turbo colormap, low attention faded out
        v = np.clip(cv2.resize(np.array(s["heatmap"], np.float32), (size, size), interpolation=cv2.INTER_LINEAR), 0, 1)
        self.heat = cv2.cvtColor(cv2.applyColorMap((v * 255).astype(np.uint8), cv2.COLORMAP_TURBO), cv2.COLOR_BGR2RGB)
        self.alpha = (np.clip((v - 0.15) / 0.45, 0, 1) * 0.7)[..., None]

    def image(self, heat: float = 1.0, fade: float = 1.0, scan_y: float | None = None) -> Image.Image:
        a = self.alpha * heat
        out = self.xray * (1 - a) + self.heat * a
        if scan_y is not None:  # blue scan line with a glow trailing above it
            y, glow = int(scan_y * (self.size - 1)), 28
            band = np.linspace(0, 0.35, glow)[:, None, None]
            lo = max(0, y - glow)
            out[lo:y] = out[lo:y] * (1 - band[glow - (y - lo):]) + np.array(BLUE) * band[glow - (y - lo):]
            out[max(0, y - 1):y + 1] = BLUE
        out = np.array(WHITE) * (1 - fade) + out * fade
        return Image.fromarray(out.astype(np.uint8))


def paste_rounded(canvas: Image.Image, img: Image.Image, xy: tuple, radius: int = 10) -> None:
    mask = Image.new("L", img.size, 0)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, img.width - 1, img.height - 1), radius, fill=255)
    canvas.paste(img, xy, mask)


def chip(d: ImageDraw.ImageDraw, x: int, y: int, text: str) -> None:
    f = font(11, bold=True)
    w = d.textlength(text, font=f)
    d.rounded_rectangle((x, y - 22, x + w + 18, y), 11, fill=(30, 41, 59))
    d.text((x + 9, y - 11), text, font=f, fill=WHITE, anchor="lm")


def findings(d: ImageDraw.ImageDraw, rows: list, x0: int, x1: int, y: int, grows: list, row_h: int = 44) -> None:
    for f, g in zip(rows, grows):
        if g <= 0:
            y += row_h
            continue
        k = min(1.0, g * 3)  # text fades in quickly, the bar keeps growing
        d.text((x0, y), pretty(f["label"]), font=font(13, bold=True), fill=mix(WHITE, INK, k))
        if f["urgent"]:
            lx = x0 + d.textlength(pretty(f["label"]), font=font(13, bold=True)) + 8
            d.text((lx, y + 2), "urgent", font=font(10, bold=True), fill=mix(WHITE, TRIAGE["urgent"][0], k))
        p = f["probability"] * g
        d.text((x1, y), ">99%" if p >= 0.995 else f"{p * 100:.0f}%", font=font(13, bold=True),
               fill=mix(WHITE, INK, k), anchor="ra")  # fmt: skip
        by = y + 24
        d.rounded_rectangle((x0, by, x1, by + 8), 4, fill=mix(WHITE, TRACK, k))
        if g * f["probability"] > 0.01:
            d.rounded_rectangle((x0, by, x0 + (x1 - x0) * f["probability"] * g, by + 8), 4, fill=BLUE)
        y += row_h


def badge(d: ImageDraw.ImageDraw, x: int, y: int, triage: str, k: float) -> None:
    fg, bg = TRIAGE[triage]
    f = font(12, bold=True)
    w = d.textlength(triage.upper(), font=f) + 44
    d.rounded_rectangle((x, y, x + w, y + 28), 14, fill=mix(WHITE, bg, k), outline=mix(WHITE, fg, k * 0.4))
    tx, ty = x + 14, y + 14  # warning triangle
    d.polygon([(tx, ty - 6), (tx - 6, ty + 5), (tx + 6, ty + 5)], fill=mix(WHITE, fg, k))
    d.text((x + 26, ty), triage.upper(), font=f, fill=mix(WHITE, fg, k), anchor="lm")


def demo_frame(sm: Sample, t: float) -> Image.Image:
    s = sm.s
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    d.rounded_rectangle((8, 8, W - 9, H - 9), 14, fill=WHITE, outline=LINE)
    d.ellipse((24, 24, 32, 32), fill=TRIAGE["urgent"][0])
    d.text((40, 28), "Model demo", font=font(13, bold=True), fill=INK, anchor="lm")
    d.text((W - 26, 28), f"NIH test image · {s['view']} view · {s['age']}{s['sex']}", font=font(12), fill=MUTED,
           anchor="rm")  # fmt: skip
    d.line((9, 48, W - 10, 48), fill=LINE)

    prog = [ramp(t, a, b) for a, b in PHASES]
    scanning = 0 < prog[0] < 1
    pic = sm.image(heat=ease(prog[1]), fade=ease(ramp(t, 0, FADE)), scan_y=ease(prog[0]) if scanning else None)
    paste_rounded(im, pic, (26, 62))
    if prog[1] > 0.5:
        chip(d, 36, 62 + IMG - 10, f"Looking at: {pretty(s['focus'])}")
    elif scanning:
        chip(d, 36, 62 + IMG - 10, "Scanning…")

    x0, x1 = 370, W - 26
    sw = (x1 - x0) / len(STEPS)
    for i, (name, p) in enumerate(zip(STEPS, prog)):
        a, b = x0 + i * sw + 3, x0 + (i + 1) * sw - 3
        d.line((a, 64, b, 64), fill=LINE, width=2)
        if p > 0:
            d.line((a, 64, a + (b - a) * p, 64), fill=BLUE, width=2)
        d.text(((a + b) / 2, 78), name, font=font(10, bold=True), fill=BLUE if p > 0 else FAINT, anchor="mm")

    d.text((x0, 102), "Top findings · calibrated probability", font=font(11), fill=MUTED)
    s0, s1 = PHASES[2]
    grows = [ease(ramp(t, s0 + i * 0.35, s0 + i * 0.35 + 0.7)) for i in range(len(s["findings"]))]
    findings(d, s["findings"], x0, x1, 126, grows)

    k = ease(prog[3])
    if k > 0:
        badge(d, x0, 312, s["triage"], k)
        d.text((x0, 356), f"Radiologist label: {pretty(s['label'])}", font=font(11, bold=True), fill=mix(WHITE, INK, k))
        d.text((x0, 373), f"{s['flagged']} of 14 findings above their 90%-sensitivity threshold", font=font(11),
               fill=mix(WHITE, MUTED, k))  # fmt: skip
    return im


def gallery_tile(sm: Sample) -> Image.Image:
    s, tw = sm.s, sm.size + 32
    im = Image.new("RGB", (tw, sm.size + 258), WHITE)
    d = ImageDraw.Draw(im)
    d.rounded_rectangle((0, 0, tw - 1, im.height - 1), 14, fill=WHITE, outline=LINE)
    paste_rounded(im, sm.image(), (16, 16))
    chip(d, 26, 16 + sm.size - 10, f"Looking at: {pretty(s['focus'])}")
    y = sm.size + 30
    d.text((16, y), f"Radiologist label: {pretty(s['label'])}", font=font(13, bold=True), fill=INK)
    d.text((16, y + 20), f"NIH test image · {s['view']} · {s['age']}{s['sex']}", font=font(11), fill=MUTED)
    findings(d, s["findings"][:3], 16, tw - 16, y + 50, [1.0] * 3, row_h=42)
    badge(d, 16, im.height - 46, s["triage"], 1.0)
    return im


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--samples", type=Path, default=root / "serving/frontend/samples")
    ap.add_argument("--out", type=Path, default=root / "docs")
    ap.add_argument("--animate", nargs="+", default=["00000618_001", "00000246_005"])
    ap.add_argument("--gallery", nargs="+", default=["00000618_001", "00000246_005", "00000003_000"])
    args = ap.parse_args()

    demo = json.loads((args.samples / "demo.json").read_text())
    by_id = {s["id"]: s for s in demo["samples"]}
    args.out.mkdir(parents=True, exist_ok=True)

    frames, durations = [], []
    for sid in args.animate:
        sm = Sample(by_id[sid], args.samples, IMG)
        end = PHASES[-1][1]
        for t in np.arange(0, end + 1e-6, FRAME_MS / 1000):
            frames.append(demo_frame(sm, float(t)))
            durations.append(FRAME_MS)
        durations[-1] = HOLD_MS
    # one shared palette (from the final frame of each sample) lets the GIF store only changed pixels
    finals = [f for f, ms in zip(frames, durations) if ms == HOLD_MS]
    ref = Image.new("RGB", (W, H * len(finals)))
    for i, f in enumerate(finals):
        ref.paste(f, (0, i * H))
    ref = ref.quantize(256, method=Image.Quantize.MEDIANCUT)
    pal = [f.quantize(palette=ref, dither=Image.Dither.FLOYDSTEINBERG) for f in frames]
    gif = args.out / "demo.gif"
    pal[0].save(gif, save_all=True, append_images=pal[1:], duration=durations, loop=0, disposal=1)
    print(f"{gif}: {len(frames)} frames, {gif.stat().st_size / 1e6:.2f} MB")

    tiles = [gallery_tile(Sample(by_id[sid], args.samples, 268)) for sid in args.gallery]
    gap = 16
    sheet = Image.new("RGB", (sum(t.width for t in tiles) + gap * (len(tiles) + 1), tiles[0].height + 2 * gap), BG)
    for i, t in enumerate(tiles):
        sheet.paste(t, (gap + i * (t.width + gap), gap))
    png = args.out / "samples.png"
    sheet.save(png, optimize=True)
    print(f"{png}: {sheet.width}x{sheet.height}, model {demo['model_version']}")


if __name__ == "__main__":
    main()
