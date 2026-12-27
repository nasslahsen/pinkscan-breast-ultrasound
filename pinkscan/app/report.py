"""One-page PDF of a model output, headed by the research-prototype disclaimer."""

from datetime import datetime

from fpdf import FPDF
from PIL import Image

from pinkscan.app.i18n import translate
from pinkscan.core.evaluation import percent
from pinkscan.core.inference import Prediction

PAGE_WIDTH = 210
MARGIN = 15
MAX_IMAGE_WIDTH = (PAGE_WIDTH - 2 * MARGIN - 10) / 2
MAX_IMAGE_HEIGHT = 100


def _latin1(text: str) -> str:
    """The built-in PDF fonts only cover Latin-1; replace anything else."""
    return text.encode("latin-1", "replace").decode("latin-1")


def build_pdf(
    image: Image.Image,
    gradcam_overlay: Image.Image | None,
    image_name: str,
    prediction: Prediction,
    evaluation: dict,
    lang: str,
) -> bytes:
    def t(key: str, **values) -> str:
        return _latin1(translate(key, lang, **values))

    pdf = FPDF(format="A4")
    pdf.set_margins(MARGIN, MARGIN)
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 15)
    pdf.multi_cell(0, 8, t("pdf_title"))
    pdf.ln(2)

    pdf.set_fill_color(255, 235, 238)
    pdf.set_font("Helvetica", "B", 10)
    pdf.multi_cell(0, 5.5, t("pdf_disclaimer"), border=1, fill=True, padding=3)
    pdf.ln(4)

    pdf.set_font("Helvetica", "", 10)
    model = evaluation["model"]
    lines = [
        f"{t('pdf_generated')}: {datetime.now():%Y-%m-%d %H:%M}",
        f"{t('pdf_image')}: {_latin1(image_name)}",
        f"{t('pdf_model')}: MobileNetV2, TensorFlow {model['tensorflow']}, Keras {model['keras']}",
    ]
    for line in lines:
        pdf.cell(0, 6, line, new_x="LMARGIN", new_y="NEXT")
    pdf.ln(3)

    top = pdf.get_y()
    width = min(MAX_IMAGE_WIDTH, MAX_IMAGE_HEIGHT * image.width / image.height)
    pdf.image(image, x=MARGIN, y=top, w=width)
    if gradcam_overlay is not None:
        pdf.image(gradcam_overlay, x=MARGIN + MAX_IMAGE_WIDTH + 10, y=top, w=width)
    pdf.set_y(top + width * image.height / image.width + 5)

    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(
        0,
        7,
        f"{t('result_class')}: {t('class_' + prediction.label)}",
        new_x="LMARGIN",
        new_y="NEXT",
    )
    pdf.set_font("Helvetica", "", 10)
    pdf.cell(
        0,
        6,
        f"{t('result_score')}: {prediction.score:.3f}    "
        f"{t('result_threshold')}: {prediction.threshold:.3f}",
        new_x="LMARGIN",
        new_y="NEXT",
    )
    test = evaluation["test"]
    pdf.multi_cell(
        0,
        5.5,
        t(
            "pdf_test_performance",
            sens=percent(test["sensitivity"]["value"]),
            spec=percent(test["specificity"]["value"]),
            auc=f"{test['auc']['value']:.2f}",
            n=test["n_images"],
        ),
    )
    pdf.ln(2)
    pdf.multi_cell(0, 5.5, t("pdf_gradcam_note"))
    return bytes(pdf.output())
