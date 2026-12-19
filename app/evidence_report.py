"""Render the displayed TRACE evidence as a self-contained PDF."""

from __future__ import annotations

from base64 import b64decode
from html import escape
from io import BytesIO
from typing import Any

from PIL import Image, ImageOps
from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import KeepInFrame, Paragraph

PAGE_WIDTH, PAGE_HEIGHT = A4
MARGIN = 42
CONTENT_WIDTH = PAGE_WIDTH - 2 * MARGIN
GUTTER = 18
COLUMN = (CONTENT_WIDTH - GUTTER) / 2

INK = HexColor("#12271f")
GREEN = HexColor("#225844")
MUTED = HexColor("#455e54")
LINE = HexColor("#d5e2da")
PANEL = HexColor("#f1f6f3")
SERIES_STYLE = {
    "rollout": (HexColor("#237458"), ()),
    "gradcam": (HexColor("#985b15"), (5, 2)),
    "ig": (HexColor("#31648e"), (2, 2)),
    "lrp": (HexColor("#aa4e45"), (6, 2, 1, 2)),
    "lime": (HexColor("#237580"), (3, 2)),
    "shap": (HexColor("#7453a0"), (7, 3)),
}
DASH_TRANSLATION = str.maketrans({character: "-" for character in "‑–—−"})

TITLE = ParagraphStyle("title", fontName="Times-Roman", fontSize=33, leading=35, textColor=INK)
PREDICTION = ParagraphStyle(
    "prediction", fontName="Times-Roman", fontSize=20, leading=22, textColor=INK
)
SECTION = ParagraphStyle(
    "section", fontName="Helvetica-Bold", fontSize=11, leading=14, textColor=GREEN
)
BODY = ParagraphStyle("body", fontName="Helvetica", fontSize=10, leading=14, textColor=INK)
DETAIL = ParagraphStyle("detail", fontName="Helvetica", fontSize=9, leading=12, textColor=MUTED)


def _paragraph(
    pdf: Canvas,
    value: object,
    x: float,
    top: float,
    width: float,
    style: ParagraphStyle,
    *,
    max_height: float | None = None,
) -> float:
    text = " ".join(str(value).translate(DASH_TRANSLATION).split())
    paragraph = Paragraph(escape(text), style)
    block = (
        KeepInFrame(width, max_height, [paragraph], mode="shrink")
        if max_height is not None else paragraph
    )
    _, height = block.wrapOn(pdf, width, PAGE_HEIGHT)
    pdf_y = top - height
    block.drawOn(pdf, x, pdf_y)
    return pdf_y


def _line(pdf: Canvas, x: float, y: float, width: float) -> None:
    pdf.setStrokeColor(LINE)
    pdf.setLineWidth(0.7)
    pdf.line(x, y, x + width, y)


def _page(pdf: Canvas, number: int, section: str) -> None:
    pdf.setFillColor(GREEN)
    pdf.setFont("Helvetica-Bold", 9)
    pdf.drawString(MARGIN, 799, "EXPLAINABILITY OF VISION TRANSFORMERS")
    pdf.setFillColor(MUTED)
    pdf.setFont("Helvetica", 8)
    pdf.drawRightString(PAGE_WIDTH - MARGIN, 799, "TRACE   /   EVIDENCE REPORT")
    _line(pdf, MARGIN, 787, CONTENT_WIDTH)
    _line(pdf, MARGIN, 45, CONTENT_WIDTH)
    pdf.setFillColor(MUTED)
    pdf.setFont("Helvetica", 8)
    pdf.drawString(MARGIN, 30, section)
    pdf.drawRightString(PAGE_WIDTH - MARGIN, 30, f"{number} / 3")


def _image(data: bytes) -> ImageReader:
    with Image.open(BytesIO(data), formats=["PNG", "JPEG"]) as opened:
        pixels = ImageOps.exif_transpose(opened).convert("RGB")
    pixels.thumbnail((1200, 1200), Image.Resampling.LANCZOS)
    return ImageReader(pixels)


def _png_uri(uri: str) -> ImageReader:
    prefix = "data:image/png;base64,"
    if not uri.startswith(prefix):
        raise ValueError("Expected an embedded PNG")
    return _image(b64decode(uri[len(prefix):], validate=True))


def _place_image(
    pdf: Canvas, image: ImageReader, x: float, top: float, width: float, height: float
) -> None:
    image_width, image_height = image.getSize()
    scale = min(width / image_width, height / image_height)
    draw_width, draw_height = image_width * scale, image_height * scale
    pdf.setFillColor(PANEL)
    pdf.rect(x, top - height, width, height, fill=1, stroke=0)
    pdf.drawImage(
        image,
        x + (width - draw_width) / 2,
        top - (height + draw_height) / 2,
        width=draw_width,
        height=draw_height,
    )


def _settings(result: dict[str, Any], size: tuple[int, int], samples: int | None) -> list[str]:
    width, height = size
    lines = [f"Frozen ViT-B/16 · {width} × {height} model input"]
    trace = result.get("trace") or {}
    grid = trace.get("token_grid") or {}
    if grid:
        lines.append(
            f"{grid['rows']} × {grid['columns']} grid · {grid['patch_count']} patches "
            f"of {grid['patch_size']} × {grid['patch_size']} pixels"
        )
    elif width % 16 == 0 and height % 16 == 0:
        lines.append(f"{height // 16} × {width // 16} grid · 16 × 16 pixel patches")
    lines.append(f"{len(result['curves']['x'])} checkpoints per perturbation curve")
    baseline = (trace.get("challenge") or {}).get("baseline_rgb")
    if baseline:
        lines.append("Masking baseline · RGB " + ", ".join(map(str, baseline)))
    sampled_methods = [
        method["label"] for method in result["methods"] if method["name"] in {"lime", "shap"}
    ]
    if samples is not None and sampled_methods:
        lines.append(f"{' / '.join(sampled_methods)} · {samples} configured samples")
    return lines


def _summary(
    pdf: Canvas, result: dict[str, Any], original: ImageReader, samples: int | None
) -> None:
    _page(pdf, 1, "Prediction and model input")
    title_end = _paragraph(pdf, result["title"], MARGIN, 757, CONTENT_WIDTH, TITLE, max_height=120)
    prediction = result["prediction"]
    top = title_end - 21
    prediction_width = CONTENT_WIDTH - 128
    end = _paragraph(pdf, "Explained prediction", MARGIN, top, prediction_width, SECTION)
    end = _paragraph(pdf, prediction["label"], MARGIN, end - 4, prediction_width, PREDICTION)
    pdf.setFillColor(GREEN)
    pdf.setFont("Times-Roman", 28)
    pdf.drawRightString(PAGE_WIDTH - MARGIN, top - 22, f"{prediction['probability']:.1%}")
    pdf.setFont("Helvetica", 9)
    pdf.drawRightString(PAGE_WIDTH - MARGIN, top - 36, "Model confidence")
    image_top = min(end, top - 37) - 22
    model = _png_uri(result["normalized_preview"])
    right = MARGIN + COLUMN + GUTTER
    for x, image, label in (
        (MARGIN, original, "Original image"),
        (right, model, "Model input"),
    ):
        _place_image(pdf, image, x, image_top, COLUMN, 170)
        _paragraph(pdf, label, x, image_top - 177, COLUMN, DETAIL)

    top = image_top - 214
    _line(pdf, MARGIN, top + 9, CONTENT_WIDTH)
    end = _paragraph(pdf, "Top predictions", MARGIN, top, COLUMN, SECTION)
    for candidate in prediction["top5"][:5]:
        label_end = _paragraph(pdf, candidate["label"], MARGIN, end - 5, COLUMN - 47, BODY)
        pdf.setFillColor(MUTED)
        pdf.setFont("Helvetica", 9)
        pdf.drawRightString(MARGIN + COLUMN, end - 15, f"{candidate['probability']:.1%}")
        end = label_end
    end = _paragraph(pdf, "Analysis settings", right, top, COLUMN, SECTION)
    for setting in _settings(result, model.getSize(), samples):
        end = _paragraph(pdf, setting, right, end - 5, COLUMN, BODY)
    pdf.showPage()


def _overlays(pdf: Canvas, methods: list[dict[str, Any]]) -> None:
    _page(pdf, 2, "Explanation maps")
    bottom = _paragraph(pdf, "Explanation maps", MARGIN, 757, CONTENT_WIDTH, TITLE)
    guidance = (
        "Each map uses the model input. Brighter areas indicate higher values on unsigned maps. "
        "On signed maps, warm and cool tones represent positive and negative evidence."
    )
    bottom = _paragraph(pdf, guidance, MARGIN, bottom - 7, CONTENT_WIDTH, BODY)
    columns = 3 if len(methods) > 4 else 2
    width = (CONTENT_WIDTH - (columns - 1) * GUTTER) / columns
    image_height = min(width, 168)
    row_top = bottom - 17
    row_bottom = row_top
    for i, method in enumerate(methods):
        column = i % columns
        x = MARGIN + column * (width + GUTTER)
        if i > 0 and column == 0:
            row_top = row_bottom - 12
        _line(pdf, x, row_top, width)
        y = _paragraph(pdf, method["label"], x, row_top - 7, width, SECTION)
        sign = "Signed" if method["signed"] else "Unsigned"
        y = _paragraph(pdf, f"{method['family']} · {sign}", x, y - 1, width, DETAIL)
        _place_image(pdf, _png_uri(method["overlay"]), x, y - 5, width, image_height)
        y = _paragraph(pdf, method["description"], x, y - image_height - 11, width, DETAIL)
        row_bottom = min(row_bottom, y)
    pdf.showPage()


def _series_style(pdf: Canvas, method: str) -> None:
    color, dash = SERIES_STYLE[method]
    pdf.setStrokeColor(color)
    pdf.setLineWidth(1.45)
    pdf.setDash(dash)


def _curve(
    pdf: Canvas, result: dict[str, Any], kind: str, x: float, top: float
) -> None:
    graph_left, graph_width = x + 30, COLUMN - 39
    graph_bottom, graph_height = top - 190, 143
    label = "Patches removed (%)" if kind == "deletion" else "Patches restored (%)"
    _paragraph(pdf, kind.title(), x, top, COLUMN, SECTION)
    _paragraph(pdf, "Target probability", graph_left, top - 22, graph_width, DETAIL)
    pdf.setFont("Helvetica", 8)
    pdf.setFillColor(MUTED)
    for index in range(5):
        fraction = index / 4
        tick_y = graph_bottom + fraction * graph_height
        _line(pdf, graph_left, tick_y, graph_width)
        pdf.drawRightString(graph_left - 5, tick_y - 3, f"{fraction:g}")
        pdf.drawCentredString(
            graph_left + fraction * graph_width, graph_bottom - 13, str(index * 25)
        )
    pdf.drawCentredString(graph_left + graph_width / 2, graph_bottom - 28, label)

    curves = result["curves"]
    pdf.saveState()
    boundary = pdf.beginPath()
    boundary.rect(graph_left - 1, graph_bottom - 1, graph_width + 2, graph_height + 2)
    pdf.clipPath(boundary, stroke=0)
    for method in result["methods"]:
        values = curves[kind][method["name"]]
        points = [
            (graph_left + fraction * graph_width, graph_bottom + value * graph_height)
            for fraction, value in zip(curves["x"], values, strict=True)
        ]
        path = pdf.beginPath()
        path.moveTo(*points[0])
        for point in points[1:]:
            path.lineTo(*point)
        _series_style(pdf, method["name"])
        pdf.drawPath(path)
    pdf.restoreState()


def _score_table(pdf: Canvas, methods: list[dict[str, Any]], top: float) -> float:
    columns = [MARGIN + offset for offset in (0, 294, 404, CONTENT_WIDTH)]
    best_deletion = min(method["deletion_auc"] for method in methods)
    best_insertion = max(method["insertion_auc"] for method in methods)
    _paragraph(pdf, "Faithfulness scores", MARGIN, top, CONTENT_WIDTH, SECTION)
    y = top - 32
    pdf.setFillColor(MUTED)
    pdf.setFont("Helvetica-Bold", 9)
    pdf.drawString(MARGIN, y, "Explanation method")
    headers = ("Deletion AUC", "Insertion AUC", "Runtime (s)")
    for x, header in zip(columns[1:], headers, strict=True):
        pdf.drawRightString(x, y, header)
    for method in methods:
        y -= 24
        _line(pdf, MARGIN, y + 15, CONTENT_WIDTH)
        pdf.saveState()
        _series_style(pdf, method["name"])
        pdf.line(MARGIN + 1, y + 3, MARGIN + 18, y + 3)
        pdf.restoreState()
        _paragraph(pdf, method["label"], MARGIN + 26, y + 10, 164, BODY)
        measurements = (
            (method["deletion_auc"], best_deletion),
            (method["insertion_auc"], best_insertion),
        )
        for x, (value, best) in zip(columns[1:3], measurements, strict=True):
            is_best = value == best
            pdf.setFillColor(GREEN if is_best else INK)
            pdf.setFont("Helvetica-Bold" if is_best else "Helvetica", 10)
            pdf.drawRightString(x, y, f"{value:.3f}")
        pdf.setFillColor(INK)
        pdf.setFont("Helvetica", 10)
        pdf.drawRightString(columns[3], y, f"{method['runtime_s']:.2f}")
    return y - 10


def _faithfulness(pdf: Canvas, result: dict[str, Any]) -> None:
    _page(pdf, 3, "Faithfulness tests")
    bottom = _paragraph(pdf, "Faithfulness tests", MARGIN, 757, CONTENT_WIDTH, TITLE)
    bottom = _paragraph(
        pdf,
        "Deletion removes the highest-ranked patches first. Insertion restores them first. "
        "Both tests track the probability of the same target class.",
        MARGIN,
        bottom - 7,
        CONTENT_WIDTH,
        BODY,
    )
    right = MARGIN + COLUMN + GUTTER
    plot_top = bottom - 18
    _curve(pdf, result, "deletion", MARGIN, plot_top)
    _curve(pdf, result, "insertion", right, plot_top)
    y = _score_table(pdf, result["methods"], plot_top - 251)
    y = _paragraph(
        pdf,
        "Bold scores identify the lowest deletion and highest insertion AUC.",
        MARGIN,
        y - 6,
        CONTENT_WIDTH,
        DETAIL,
    )
    if result["curves"].get("sampled"):
        y = _paragraph(
            pdf,
            "AUC values are estimated from the sampled checkpoints.",
            MARGIN,
            y - 10,
            CONTENT_WIDTH,
            DETAIL,
        )
    _line(pdf, MARGIN, y - 15, CONTENT_WIDTH)
    left_bottom = _paragraph(pdf, "Reading the scores", MARGIN, y - 27, COLUMN, SECTION)
    _paragraph(
        pdf,
        "Lower deletion AUC means confidence fell earlier. Higher insertion AUC means "
        "confidence recovered earlier. Favor rankings that perform well on both tests.",
        MARGIN,
        left_bottom - 5,
        COLUMN,
        BODY,
    )
    right_bottom = _paragraph(pdf, "Scope of the result", right, y - 27, COLUMN, SECTION)
    _paragraph(
        pdf,
        "The tests measure this model decision for this image under the stated masking "
        "protocol. The scores describe how the model responds to patch changes.",
        right,
        right_bottom - 5,
        COLUMN,
        BODY,
    )
    pdf.showPage()


def build_evidence_report(
    result: dict[str, Any], original_image: bytes, *, samples: int | None = None
) -> bytes:
    """Build a three-page report from the same evidence displayed in TRACE."""
    buffer = BytesIO()
    pdf = Canvas(buffer, pagesize=A4, pageCompression=1)
    pdf.setTitle(f"Evidence report - {result['title']}")
    pdf.setAuthor("Explainability of Vision Transformers")
    pdf.setCreator("Explainability of Vision Transformers")
    _summary(pdf, result, _image(original_image), samples)
    _overlays(pdf, result["methods"])
    _faithfulness(pdf, result)
    pdf.save()
    return buffer.getvalue()
