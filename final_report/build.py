"""Build the arXiv-style report: report.src.html -> report.html -> Music_Genre_Recognition_Report.pdf.

    .venv/Scripts/python final_report/make_figures.py    # data figures + numbers.json
    .venv/Scripts/python final_report/diagrams.py        # pipeline and architecture diagrams
    .venv/Scripts/python final_report/build.py

Source syntax: <h2 id="sec:x">, <figure id="fig:x">, <table id="tab:x"> with <caption>, <eq id="eq:x">TeX</eq>,
@ref{fig:x}, @cite{key,key}, and the placeholders {{REFERENCES}}, {{PER_GENRE}}, {{ALL_RUNS}}.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PDF = HERE / "Music_Genre_Recognition_Report.pdf"

REFS = {
    "fma": "M. Defferrard, K. Benzi, P. Vandergheynst, and X. Bresson. FMA: A dataset for music analysis. In <i>Proc. ISMIR</i>, 2017. arXiv:1612.01840.",
    "ast": "Y. Gong, Y.-A. Chung, and J. Glass. AST: Audio spectrogram transformer. In <i>Proc. Interspeech</i>, 2021. arXiv:2104.01778.",
    "mert": "Y. Li, R. Yuan, G. Zhang, Y. Ma, X. Chen, H. Yin, C. Xiao, C. Lin, A. Ragni, E. Benetos, et al. MERT: Acoustic music understanding model with large-scale self-supervised training. In <i>Proc. ICLR</i>, 2024. arXiv:2306.00107.",
    "tzanetakis": "G. Tzanetakis and P. Cook. Musical genre classification of audio signals. <i>IEEE Transactions on Speech and Audio Processing</i>, 10(5):293–302, 2002.",
    "crnn": "K. Choi, G. Fazekas, M. Sandler, and K. Cho. Convolutional recurrent neural networks for music classification. In <i>Proc. ICASSP</i>, 2017. arXiv:1609.04243.",
    "gtzan": "B. L. Sturm. The GTZAN dataset: Its contents, its faults, their effects on evaluation, and its future use. 2013. arXiv:1306.1461.",
    "transformer": "A. Vaswani, N. Shazeer, N. Parmar, J. Uszkoreit, L. Jones, A. N. Gomez, Ł. Kaiser, and I. Polosukhin. Attention is all you need. In <i>Advances in NeurIPS</i>, 2017. arXiv:1706.03762.",
    "vit": "A. Dosovitskiy, L. Beyer, A. Kolesnikov, D. Weissenborn, X. Zhai, T. Unterthiner, M. Dehghani, M. Minderer, G. Heigold, S. Gelly, J. Uszkoreit, and N. Houlsby. An image is worth 16×16 words: Transformers for image recognition at scale. In <i>Proc. ICLR</i>, 2021. arXiv:2010.11929.",
    "deit": "H. Touvron, M. Cord, M. Douze, F. Massa, A. Sablayrolles, and H. Jégou. Training data-efficient image transformers &amp; distillation through attention. In <i>Proc. ICML</i>, 2021. arXiv:2012.12877.",
    "audioset": "J. F. Gemmeke, D. P. W. Ellis, D. Freedman, A. Jansen, W. Lawrence, R. C. Moore, M. Plakal, and M. Ritter. Audio Set: An ontology and human-labeled dataset for audio events. In <i>Proc. ICASSP</i>, 2017.",
    "specaug": "D. S. Park, W. Chan, Y. Zhang, C.-C. Chiu, B. Zoph, E. D. Cubuk, and Q. V. Le. SpecAugment: A simple data augmentation method for automatic speech recognition. In <i>Proc. Interspeech</i>, 2019. arXiv:1904.08779.",
    "mixup": "H. Zhang, M. Cisse, Y. N. Dauphin, and D. Lopez-Paz. mixup: Beyond empirical risk minimization. In <i>Proc. ICLR</i>, 2018. arXiv:1710.09412.",
    "batchnorm": "S. Ioffe and C. Szegedy. Batch normalization: Accelerating deep network training by reducing internal covariate shift. In <i>Proc. ICML</i>, 2015. arXiv:1502.03167.",
    "smoothing": "C. Szegedy, V. Vanhoucke, S. Ioffe, J. Shlens, and Z. Wojna. Rethinking the Inception architecture for computer vision. In <i>Proc. CVPR</i>, 2016. arXiv:1512.00567.",
    "adamw": "I. Loshchilov and F. Hutter. Decoupled weight decay regularization. In <i>Proc. ICLR</i>, 2019. arXiv:1711.05101.",
    "onecycle": "L. N. Smith and N. Topin. Super-convergence: Very fast training of neural networks using large learning rates. 2017. arXiv:1708.07120.",
    "amp": "P. Micikevicius, S. Narang, J. Alben, G. Diamos, E. Elsen, D. Garcia, B. Ginsburg, M. Houston, O. Kuchaiev, G. Venkatesh, and H. Wu. Mixed precision training. In <i>Proc. ICLR</i>, 2018. arXiv:1710.03740.",
    "checkpoint": "T. Chen, B. Xu, C. Zhang, and C. Guestrin. Training deep nets with sublinear memory cost. 2016. arXiv:1604.06174.",
    "logitadj": "A. K. Menon, S. Jayasumana, A. S. Rawat, H. Jain, A. Veit, and S. Kumar. Long-tail learning via logit adjustment. In <i>Proc. ICLR</i>, 2021. arXiv:2007.07314.",
    "bootstrap": "B. Efron and R. J. Tibshirani. <i>An Introduction to the Bootstrap</i>. Chapman &amp; Hall, 1993.",
    "umap": "L. McInnes, J. Healy, and J. Melville. UMAP: Uniform manifold approximation and projection for dimension reduction. 2018. arXiv:1802.03426.",
}


def font_css() -> str:
    ttf = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
    faces = [("STIXGeneral.ttf", "normal", "normal"), ("STIXGeneralBol.ttf", "bold", "normal"),
             ("STIXGeneralItalic.ttf", "normal", "italic"), ("STIXGeneralBolIta.ttf", "bold", "italic")]
    css = "".join(f"@font-face{{font-family:Paper;src:url('{(ttf / f).as_uri()}');font-weight:{w};font-style:{s}}}"
                  for f, w, s in faces)
    return css + f"@font-face{{font-family:Mono;src:url('{(ttf / 'DejaVuSansMono.ttf').as_uri()}')}}"


CSS = """
@page { size: Letter; }
html { font-size: 10.4pt; }
body { font-family: Paper, 'Times New Roman', serif; line-height: 1.34; color: #000; margin: 0; }
p { text-align: justify; hyphens: auto; margin: 0 0 6pt; orphans: 3; widows: 3; }
.title { border-top: 3.5pt solid #000; border-bottom: 1pt solid #000; text-align: center; font-size: 17.5pt;
         font-weight: bold; line-height: 1.22; padding: 12pt 6pt; margin: 4pt 0 18pt; }
.author { text-align: center; margin-bottom: 18pt; line-height: 1.45; }
.author b { font-size: 11.5pt; }
.abstract-h { text-align: center; font-weight: bold; font-size: 11.5pt; font-variant: small-caps; margin-bottom: 4pt; }
.abstract { margin: 0 34pt 10pt; }
.keywords { margin: 0 34pt 16pt; }
h2 { font-size: 12.5pt; margin: 15pt 0 7pt; break-after: avoid; font-variant: small-caps; letter-spacing: .02em; }
h3 { font-size: 10.8pt; margin: 10pt 0 5pt; break-after: avoid; }
h4 { font-size: 10.4pt; margin: 8pt 0 3pt; break-after: avoid; }
.num { display: inline-block; min-width: 2.2em; }
ul, ol { margin: 2pt 0 7pt; padding-left: 20pt; }
li { margin-bottom: 3pt; text-align: justify; hyphens: auto; }
a { color: #1a3f8b; text-decoration: none; }
figure { margin: 10pt 0 12pt; text-align: center; break-inside: avoid; }
figure img { max-width: 100%; }
figcaption, caption { font-size: 9.3pt; text-align: justify; line-height: 1.28; }
figcaption { margin: 6pt 14pt 0; }
table { border-collapse: collapse; margin: 9pt auto 12pt; font-size: 9.3pt; break-inside: avoid; }
caption { caption-side: top; padding-bottom: 6pt; }
th, td { padding: 2.2pt 7pt; text-align: center; vertical-align: top; }
th:first-child, td:first-child { text-align: left; }
thead tr:first-child th { border-top: 1.4pt solid #000; }
thead tr:last-child th { border-bottom: .7pt solid #000; }
tbody tr:last-child td { border-bottom: 1.4pt solid #000; }
tr.sep td { border-top: .7pt solid #000; }
td.l, th.l { text-align: left; }
[id='tab:main'] { font-size: 8.8pt; }
[id='tab:main'] td, [id='tab:main'] th { white-space: nowrap; padding-left: 4.5pt; padding-right: 4.5pt; }
.eq { display: flex; align-items: center; margin: 7pt 0 9pt; break-inside: avoid; }
.eq .body { flex: 1; text-align: center; }
.eq .n { width: 30pt; text-align: right; }
code, pre { font-family: Mono, Consolas, monospace; font-size: 8.3pt; }
pre { background: #f5f5f5; border: .5pt solid #ccc; padding: 7pt 9pt; white-space: pre-wrap; break-inside: avoid; }
.finding { border-left: 2.5pt solid #444; padding: 2pt 0 2pt 10pt; margin: 8pt 0; break-inside: avoid; }
.finding p { margin: 0; }
.refs { font-size: 9.2pt; }
.refs div { display: flex; margin-bottom: 4pt; break-inside: avoid; }
.refs div span:first-child { min-width: 24pt; }
.pagebreak { break-before: page; }
"""


def render_equation(tex: str, name: str) -> str:
    plt.rcParams.update({"mathtext.fontset": "stix", "svg.fonttype": "path"})
    fig = plt.figure(figsize=(0.1, 0.1))
    fig.text(0, 0, f"${' '.join(tex.split())}$", fontsize=11)
    out = HERE / "figures" / f"{name}.svg"
    fig.savefig(out, bbox_inches="tight", pad_inches=0.03, transparent=True)
    plt.close(fig)
    return f"<img src='figures/{name}.svg'>"


def per_genre_table() -> str:
    num = json.loads((HERE / "numbers.json").read_text(encoding="utf-8"))
    genres, sup, pg = num["genres"], num["support"], num["per_genre"]
    rows = []
    for i, g in enumerate(genres):
        cells = "".join(f"<td>{pg[m][k][i]:.2f}</td>" for m in ("CNN", "MERT", "AST") for k in ("p", "r", "f1"))
        rows.append(f"<tr><td>{g}</td><td>{num['counts'][g]['training']:,}</td><td>{sup[i]}</td>{cells}</tr>")
    return ("<table id='tab:pergenre'><caption>Per-genre precision (P), recall (R) and F1 on the test set, "
            "averaged over seeds (CNN 4, MERT 5, AST 3).</caption><thead>"
            "<tr><th rowspan='2'>Genre</th><th rowspan='2'>Train</th><th rowspan='2'>Test</th>"
            "<th colspan='3'>CNN</th><th colspan='3'>MERT</th><th colspan='3'>AST</th></tr>"
            "<tr>" + "<th>P</th><th>R</th><th>F1</th>" * 3 + "</tr></thead><tbody>" + "".join(rows)
            + "</tbody></table>")


def all_runs_table() -> str:
    runs = [("CNN", "42", "cnn"), ("CNN", "1", "cnn_s1"), ("CNN", "2", "cnn_s2"), ("CNN", "3", "cnn_s3")]
    runs += [("MERT head", str(i), f"sweep/base_s{i}") for i in range(1, 6)]
    runs += [("MERT head", "42", "mert"), ("AST, 8 frozen", "42", "ast"), ("AST, 8 frozen", "1", "ast_s1"),
             ("AST, 8 frozen", "2", "ast_s2"), ("AST, full fine-tune", "42", "ast_full"),
             ("AST, 10 epochs", "42", "ast_e10")]
    rows, prev = [], None
    for model, seed, run in runs:
        d = ROOT / "outputs" / run
        s = json.loads((d / "summary.json").read_text())
        e = json.loads((d / "eval_test.json").read_text())
        sep = " class='sep'" if prev and model != prev else ""
        prev = model
        note = "<sup>†</sup>" if run == "mert" else ""
        rows.append(f"<tr{sep}><td>{model}{note}</td><td>{seed}</td><td>{s['best_epoch']} / {s['epochs_run']}</td>"
                    f"<td>{s['best_val_macro_f1']:.3f}</td><td>{e['acc']:.3f}</td><td>{e['top3_acc']:.3f}</td>"
                    f"<td>{e['macro_f1']:.3f}</td><td>{e['weighted_f1']:.3f}</td></tr>")
    return ("<table id='tab:runs'><caption>Every full training run behind the results. “Best / run” is the epoch of "
            "the saved checkpoint and the number of epochs trained. <sup>†</sup>The first MERT run; it is not part of "
            "the five-seed mean.</caption><thead><tr><th>Model</th><th>Seed</th><th>Best / run</th>"
            "<th>Val macro-F1</th><th>Test acc.</th><th>Top-3</th><th>Macro-F1</th><th>Weighted-F1</th></tr></thead>"
            "<tbody>" + "".join(rows) + "</tbody></table>")


def build_html() -> str:
    src = (HERE / "report.src.html").read_text(encoding="utf-8")
    src = src.replace("{{PER_GENRE}}", per_genre_table()).replace("{{ALL_RUNS}}", all_runs_table())
    labels: dict[str, str] = {}

    # section numbers
    sec, sub, app, in_app = 0, 0, 0, False

    def heading(m):
        nonlocal sec, sub, app, in_app
        tag, attrs, text = m.group(1), m.group(2), m.group(3)
        if "nonum" in attrs:
            return m.group(0)
        ident = re.search(r'id="([^"]+)"', attrs)
        if tag == "h2":
            sub = 0
            if "appendix" in attrs:
                in_app, app = True, app + 1
                n = chr(64 + app)
            else:
                in_app, sec = False, sec + 1
                n = str(sec)
        else:
            sub += 1
            n = f"{chr(64 + app) if in_app else sec}.{sub}"
        if ident:
            labels[ident.group(1)] = n
        return f"<{tag}{attrs}><span class='num'>{n}</span>{text}</{tag}>"

    src = re.sub(r"<(h2|h3)([^>]*)>(.*?)</\1>", heading, src, flags=re.S)

    # figures, tables, equations
    counters = {"fig": 0, "tab": 0, "eq": 0}

    def figure(m):
        counters["fig"] += 1
        labels[m.group(1)] = str(counters["fig"])
        body = m.group(2).replace("<figcaption>", f"<figcaption><b>Figure {counters['fig']}:</b> ")
        return f"<figure id=\"{m.group(1)}\">{body}</figure>"

    src = re.sub(r'<figure id="([^"]+)">(.*?)</figure>', figure, src, flags=re.S)

    def table(m):
        counters["tab"] += 1
        labels[m.group(2)] = str(counters["tab"])
        body = m.group(3).replace("<caption>", f"<caption><b>Table {counters['tab']}:</b> ")
        return f"<table id={m.group(1)}{m.group(2)}{m.group(1)}>{body}</table>"

    src = re.sub(r"<table id=([\"'])([^\"']+)\1>(.*?)</table>", table, src, flags=re.S)

    def equation(m):
        counters["eq"] += 1
        labels[m.group(1)] = str(counters["eq"])
        img = render_equation(m.group(2), f"eq{counters['eq']}")
        return f"<div class='eq'><div class='n'></div><div class='body'>{img}</div><div class='n'>({counters['eq']})</div></div>"

    src = re.sub(r'<eq id="([^"]+)">(.*?)</eq>', equation, src, flags=re.S)

    # citations, numbered in order of first use
    order: list[str] = []

    def cite(m):
        nums = []
        for key in (k.strip() for k in m.group(1).split(",")):
            if key not in REFS:
                raise SystemExit(f"unknown citation {key}")
            if key not in order:
                order.append(key)
            nums.append(order.index(key) + 1)
        return "[" + ", ".join(str(n) for n in sorted(nums)) + "]"

    src = re.sub(r"@cite\{([^}]+)\}", cite, src)

    def ref(m):
        if m.group(1) not in labels:
            raise SystemExit(f"unknown reference {m.group(1)}")
        return labels[m.group(1)]

    src = re.sub(r"@ref\{([^}]+)\}", ref, src)
    refs = "".join(f"<div><span>[{i}]</span><span>{REFS[k]}</span></div>" for i, k in enumerate(order, 1))
    src = src.replace("{{REFERENCES}}", f"<div class='refs'>{refs}</div>")
    unused = set(REFS) - set(order)
    if unused:
        print("note: unused references:", sorted(unused))
    print(f"{sec} sections, {counters['fig']} figures, {counters['tab']} tables, {counters['eq']} equations, "
          f"{len(order)} references")
    return (f"<!doctype html><html lang='en'><head><meta charset='utf-8'>"
            f"<title>Music Genre Recognition on FMA-Medium</title><style>{font_css()}{CSS}</style></head>"
            f"<body>{src}</body></html>")


def main() -> None:
    from playwright.sync_api import sync_playwright

    html = HERE / "report.html"
    html.write_text(build_html(), encoding="utf-8")
    foot = ("<div style=\"width:100%;text-align:center;font-size:9px;font-family:'Times New Roman',serif\">"
            "<span class='pageNumber'></span></div>")
    head = ("<div style=\"width:100%;margin:0 0.95in;text-align:right;font-size:8px;color:#555;"
            "font-family:'Times New Roman',serif\">Music Genre Recognition on FMA-Medium &nbsp;·&nbsp; "
            "Deep Learning Course Project</div>")
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome")
        page = browser.new_page()
        page.goto(html.as_uri(), wait_until="load")
        page.evaluate("document.fonts.ready")
        page.wait_for_timeout(1500)
        broken = page.evaluate("[...document.images].filter(i => !i.naturalWidth).map(i => i.src)")
        if broken:
            raise SystemExit(f"missing images: {broken}")
        page.pdf(path=str(PDF), format="Letter", print_background=True, display_header_footer=True,
                 header_template=head, footer_template=foot,
                 margin={"top": "0.85in", "bottom": "0.85in", "left": "0.95in", "right": "0.95in"})
        browser.close()
    pages = len(re.findall(rb"/Type\s*/Page[^s]", PDF.read_bytes()))
    print(f"wrote {PDF.name}: {pages} pages")


if __name__ == "__main__":
    main()
