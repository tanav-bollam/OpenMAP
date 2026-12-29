"""Hand-drawn SVG diagrams for the report: the data pipeline and the three architectures.

    .venv/Scripts/python final_report/diagrams.py
"""
from __future__ import annotations

from pathlib import Path

FIG = Path(__file__).resolve().parent / "figures"
FONT = "font-family='STIXGeneral, Times New Roman, serif'"


class Svg:
    def __init__(self, w, h):
        self.w, self.h, self.items = w, h, []

    def box(self, x, y, w, h, lines, fill="#F4F4F6", stroke="#555", size=12, bold_first=True, dash=False):
        d = " stroke-dasharray='4 3'" if dash else ""
        self.items.append(f"<rect x='{x}' y='{y}' width='{w}' height='{h}' rx='5' fill='{fill}' "
                          f"stroke='{stroke}' stroke-width='1'{d}/>")
        lh = size + 2.5
        y0 = y + h / 2 - lh * (len(lines) - 1) / 2 + size * 0.34
        for i, t in enumerate(lines):
            weight = " font-weight='bold'" if bold_first and i == 0 else ""
            self.text(x + w / 2, y0 + i * lh, t, size=size if i == 0 else size - 1.5, extra=weight)

    def text(self, x, y, t, size=12, anchor="middle", extra="", color="#111"):
        t = t.replace("&", "&amp;").replace("<", "&lt;")
        self.items.append(f"<text x='{x}' y='{y}' text-anchor='{anchor}' font-size='{size}' fill='{color}' "
                          f"{FONT}{extra}>{t}</text>")

    def arrow(self, pts):
        p = " ".join(f"{x},{y}" for x, y in pts)
        self.items.append(f"<polyline points='{p}' fill='none' stroke='#333' stroke-width='1.2' "
                          f"marker-end='url(#a)'/>")

    def save(self, name):
        head = (f"<svg xmlns='http://www.w3.org/2000/svg' width='{self.w}' height='{self.h}' "
                f"viewBox='0 0 {self.w} {self.h}'><defs><marker id='a' viewBox='0 0 10 10' refX='9' refY='5' "
                f"markerWidth='6' markerHeight='6' orient='auto'><path d='M0,0 L10,5 L0,10 z' fill='#333'/>"
                f"</marker></defs>")
        FIG.mkdir(exist_ok=True)
        (FIG / f"{name}.svg").write_text(head + "".join(self.items) + "</svg>", encoding="utf-8")
        print("wrote", name)


CNN, MERT, AST, DATA = "#FBE3D3", "#D6E8F5", "#D4EFE6", "#EEEEF2"


def pipeline():
    s = Svg(720, 300)
    s.box(5, 125, 100, 50, ["MP3 clip", "30 s"], DATA)
    s.box(135, 125, 100, 50, ["Decode once", "mono"], DATA)
    s.arrow([(105, 150), (135, 150)])
    s.box(270, 30, 135, 54, ["Log-mel cache", "22.05 kHz, 128 x 1292"], DATA)
    s.box(270, 170, 135, 54, ["Waveform cache", "24 kHz"], DATA)
    s.arrow([(235, 140), (252, 140), (252, 57), (270, 57)])
    s.arrow([(235, 160), (252, 160), (252, 197), (270, 197)])
    s.box(440, 30, 140, 54, ["A. CNN", "from scratch, 10 s windows"], CNN)
    s.box(440, 135, 140, 54, ["C. Frozen MERT", "5 s chunks + small head"], MERT)
    s.box(440, 220, 140, 54, ["B. AST", "resampled to 16 kHz"], AST)
    s.arrow([(405, 57), (440, 57)])
    s.arrow([(405, 190), (422, 190), (422, 162), (440, 162)])
    s.arrow([(405, 204), (422, 204), (422, 247), (440, 247)])
    s.box(615, 115, 100, 90, ["Track-level", "probabilities", "over 16 genres"], DATA)
    s.arrow([(580, 57), (665, 57), (665, 115)])
    s.arrow([(580, 162), (615, 162)])
    s.arrow([(580, 247), (665, 247), (665, 205)])
    s.save("pipeline")


def architectures():
    s = Svg(720, 520)
    w, h, gap = 200, 40, 15
    xs = [20, 260, 500]
    for x, t in zip(xs, ["(a) CNN, 4.98M parameters", "(b) MERT + head, 0.20M trained", "(c) AST, 86.2M parameters"]):
        s.text(x + w / 2, 18, t, size=14, extra=" font-weight='bold'")

    def column(x, boxes):
        y = 32
        for k, (lines, fill, dash, hh) in enumerate(boxes):
            s.box(x, y, w, hh, lines, fill, size=11.5, bold_first=False, dash=dash)
            if k < len(boxes) - 1:
                s.arrow([(x + w / 2, y + hh), (x + w / 2, y + hh + gap)])
            y += hh + gap

    column(xs[0], [
        (["log-mel 1 x 128 x 431"], DATA, False, h),
        (["conv block, 32 channels"], CNN, False, 32),
        (["conv block, 64 channels"], CNN, False, 32),
        (["conv block, 128 channels"], CNN, False, 32),
        (["conv block, 256 channels"], CNN, False, 32),
        (["conv block, 512 channels"], CNN, False, 32),
        (["average + max pooling (1024)"], DATA, False, h),
        (["dropout 0.5, linear 256, ReLU"], CNN, False, h),
        (["dropout 0.3, linear 16"], CNN, False, h),
    ])
    column(xs[1], [
        (["5 s waveform chunk, 24 kHz"], DATA, False, h),
        (["MERT-v1-95M (frozen)", "12 transformer layers"], "#E4E4E4", True, 118),
        (["13 hidden states x 768", "mean over time and chunks"], DATA, False, 52),
        (["learned softmax-weighted", "sum of the 13 layers"], MERT, False, 52),
        (["linear 256, ReLU"], MERT, False, h),
        (["dropout 0.3, linear 16"], MERT, False, h),
    ])
    column(xs[2], [
        (["filterbank 1024 x 128 (10.24 s)"], DATA, False, h),
        (["16 x 16 patches, stride 10", "1212 patches + 2 tokens, 768-d"], "#E4E4E4", True, 52),
        (["transformer layers 1-8", "frozen"], "#E4E4E4", True, 118),
        (["transformer layers 9-12", "fine-tuned (lr 1e-5)"], AST, False, 82),
        (["layer norm, linear 16", "new head (lr 1e-3)"], AST, False, 52),
    ])
    s.text(360, 508, "Dashed grey boxes are frozen. Shaded boxes are trained. A conv block is two 3 x 3 convolutions "
                     "(batch norm, ReLU) and 2 x 2 max pooling.", size=11.5, color="#444")
    s.save("architectures")


if __name__ == "__main__":
    pipeline()
    architectures()
