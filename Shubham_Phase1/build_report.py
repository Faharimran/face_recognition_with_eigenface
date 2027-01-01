"""Optional typesetting for the bundled run. Requires reportlab and matplotlib.

This is a fixed analysis of the supplied synthetic run. Revisit the prose and
values before using it with other data or settings. The main runner is separate.
"""

from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
import matplotlib
import numpy as np
import pandas as pd
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "synthetic_results"
validation = pd.read_csv(DATA / "validation_k.csv").set_index("k")
size = pd.read_csv(DATA / "training_size.csv").set_index("images_per_id")
scores = pd.read_csv(DATA / "test_conditions.csv")
matrix = pd.read_csv(DATA / "clean_pca_confusion.csv", index_col=0).to_numpy()
counts = scores.pivot(index="condition", columns="method", values="correct")
# Guard against attaching the original commentary to changed measurements.
assert validation[validation.selected].index.tolist() == [80]
assert np.isclose(validation.loc[80, "mean"], 112 / 160)
assert np.isclose(validation.loc[20, "mean"], 111 / 160)
assert np.isclose(size.loc[1, "mean"], 0.36875) and np.isclose(size.loc[10, "mean"], 0.60)
assert matrix.trace() == 52 and matrix.sum() == 64
assert counts.loc["Clean", "Pixels"] == 50 and counts.loc["Top 50%"].sum() == 8
assert matrix[0].nonzero()[0].tolist() == [0, 4, 6, 9]
assert np.all(matrix.sum(axis=1) == 4)

font_dir = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
pdfmetrics.registerFont(TTFont("Body", str(font_dir / "DejaVuSans.ttf")))
pdfmetrics.registerFont(TTFont("Bold", str(font_dir / "DejaVuSans-Bold.ttf")))
pdf = Canvas(str(ROOT / "Phase_1_report.pdf"), pagesize=(612, 792))
pdf.setTitle("Eigenfaces | Phase 1 synthetic evaluation")
pdf.setAuthor("Student 3")
NAVY, TEXT, TEAL, MUTE = "#132E48", "#213E52", "#006E65", "#465F75"
LINE, PALE = "#D2DFE6", "#EBF6F4"


def label(x, top, value, size=10, color=TEXT, bold=False, right=False):
    """Place a line using a top-down baseline. Check it stays inside the page."""
    font = "Bold" if bold else "Body"
    width = pdfmetrics.stringWidth(value, font, size)
    left = x - width if right else x
    assert left >= 26 and left + width <= 586 and top <= 775, value
    pdf.setFillColor(HexColor(color))
    pdf.setFont(font, size)
    pdf.drawString(left, 792 - top, value)


def paragraph(top, value, width=520, x=46, size=10.4, gap=16):
    """Wrap a paragraph to fit a fixed column. Return the next baseline."""
    line = ""
    for word in value.split():
        trial = (line + " " + word).strip()
        if pdfmetrics.stringWidth(trial, "Body", size) > width:
            label(x, top, line, size)
            top += gap
            line = ""
        line = (line + " " + word).strip()
    label(x, top, line, size)
    return top + gap


def page(number, section, title):
    """Use a common running header, page number and synthetic-data notice."""
    pdf.setFillColor(HexColor(TEAL))
    pdf.rect(0, 783, 612, 9, fill=1, stroke=0)
    label(46, 41, "STUDENT 3    /    EIGENFACES    /    PHASE 1", 8.6, TEAL, True)
    label(566, 41, section, 8.6, MUTE, True, True)
    label(46, 85, title, 23, NAVY, True)
    pdf.setStrokeColor(HexColor(LINE))
    pdf.line(46, 50, 566, 50)
    label(46, 764, "SYNTHETIC DATA ONLY     /     COMPUTATIONAL LINEAR ALGEBRA", 8, MUTE, True)
    label(566, 764, f"{number}   /   4", 9, TEAL, True, True)


# Page 1. Main findings and the data boundary.
page(1, "01    OVERVIEW", "Recognition with eigenfaces")
paragraph(118, "How many coordinates are useful for identifying a known ID? This study checks the evaluation procedure on 256 generated grayscale drawings. No real faces or team data were used.", size=11.2, gap=17)
pdf.setFillColor(HexColor(PALE))
pdf.rect(46, 792 - 255, 520, 83, fill=1, stroke=0)
for x, number, subtitle in [(60, "80", "Selected components"), (232, "52 / 64", "Clean PCA matches"),
                            (408, "50 / 64", "Clean pixel matches")]:
    label(x, 213, number, 23, NAVY, True)
    label(x, 236, subtitle, 9.0, TEAL, True)
label(46, 294, "Two more clean matches with PCA", 15, NAVY, True)
paragraph(319, "Using 80 coordinates, nearest-neighbor recognition reached 81.25% on the clean held-out drawings. Matching on all 480 pixels reached 78.13%. A difference of two images in this small sample provides limited evidence for a broader advantage.")
label(46, 400, "How the data were divided", 15, NAVY, True)
for i, (head, detail) in enumerate([
    ("01   Generate", "16 invented IDs with 16 different drawings each. Every image has 24 rows and 20 columns, with grayscale values from 0 to 1."),
    ("02   Validate", "Reserve four drawings per ID. From the remaining 12, use ten for training and two for validation. Repeat five times within IDs."),
    ("03   Choose", "Compare 13 values of k on identical splits. Maximize mean validation accuracy and use the smallest k in a tie."),
    ("04   Score", "Refit on all 192 development rows. Predict 64 held-out queries under 11 conditions before looking up any test labels.")]):
    y = 436 + 57 * i
    label(46, y, head, 10.1, TEAL, True)
    paragraph(y, detail, 388, 178, 10, 14.3)
label(46, 674, "What this establishes", 12.6, NAVY, True)
paragraph(695, "The evaluation pipeline works on known synthetic identities. Real-world accuracy, a useful k for actual photographs and compatibility with the final team implementations remain open.", size=10)
pdf.showPage()

# Page 2. Validation, with two distinct comparisons.
page(2, "02    VALIDATION", "Choosing the number of components")
paragraph(114, "Each split learns its mean and eigenfaces from 160 training rows. The same 32 validation images test all candidate dimensions. Whiskers show one sample standard deviation over five splits.", size=10)
pdf.drawImage(str(DATA / "accuracy_by_k.png"), 46, 792-382, width=520, height=234)
paragraph(398, "At k = 80, 112 of 160 validation decisions were correct (70.00%, SD 5.68 percentage points). At k = 20, 111 were correct. Some images appear in multiple splits, so this one-decision lead is small and the whiskers are descriptive.", size=10, gap=15)
pdf.drawImage(str(DATA / "accuracy_by_size.png"), 46, 792-675, width=520, height=234)
paragraph(688, "A separate check fixed k at 8 so even the smallest gallery could support it. Training on one versus ten images per ID raised mean validation accuracy from 36.88% to 60.00%. Each larger gallery retained the smaller gallery and refitted PCA.", size=10, gap=15)
pdf.showPage()

# Page 3. Every planned query condition, side by side.
page(3, "03    ROBUSTNESS", "Which changes hurt recognition?")
paragraph(113, "Only query images changed. Light factors multiply every pixel, clipping at 1. A black band covers the stated share of image height. The training images, PCA basis and k stay fixed.", size=10)
pdf.drawImage(str(DATA / "query_examples.png"), 46, 792-353, width=520, height=211.25)
label(46, 380, "Held-out accuracy on the same 64 queries", 13, NAVY, True)
for index, (x, text) in enumerate([(55, "Condition"), (268, "PCA correct"), (353, "PCA"), (440, "Pixels"), (555, "PCA drop (pp)")]):
    label(x, 407, text, 9.2, TEAL, True, index > 0)
for i, row in enumerate(scores[scores.method == "PCA"].itertuples()):
    top = 430 + i * 21
    if i % 2 == 0:
        pdf.setFillColor(HexColor(PALE if i == 0 else "#F2F6F8"))
        pdf.rect(46, 792 - top - 6, 520, 21, fill=1, stroke=0)
    raw = counts.loc[row.condition, "Pixels"] / row.total
    # Round printed percentages consistently to two decimal places.
    display = [Decimal(str(x)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
               for x in (100 * row.accuracy, 100 * raw, row.drop_pp)]
    for j, (x, value) in enumerate([(55, row.condition), (268, f"{row.correct} / {row.total}"),
                                   (353, f"{display[0]}%"), (440, f"{display[1]}%"),
                                   (555, str(display[2]))]):
        label(x, top, value, 9.5, NAVY, i == 0, j > 0)
paragraph(679, "The upper-half mask left four correct PCA predictions, a 75-point drop from clean accuracy. At 25% coverage, the middle band hurt more than the top or bottom band. Drop is clean PCA accuracy minus changed PCA accuracy, in percentage points (pp).", size=10, gap=15)
pdf.showPage()

# Page 4. Interpret errors without making claims about real people.
page(4, "04    ERROR ANALYSIS", "Reading the recognition errors")
paragraph(114, "Read across a row to see the predictions for one true ID. Correct predictions lie on the diagonal. Each row totals four images. A blank cell means zero.", size=10)
pdf.drawImage(str(DATA / "confusion_matrix.png"), 102, 792-520, width=408, height=380.8)
label(46, 552, "A worked example", 13, NAVY, True)
paragraph(574, "The first row contains one correct prediction and one each for IDs 5, 7 and 10. Across all rows, the diagonal adds up to 52, leaving 12 mistakes. Each query changes the overall accuracy by about 1.56 percentage points.", size=10, gap=15)
label(46, 646, "Limits of the experiment", 13, NAVY, True)
paragraph(668, "This is closed-set identification. Each query belongs to an ID already in the gallery. The drawings vary in simple ways and the masks also introduce artificial edges. These results cannot predict performance on photographs, unknown people or real lighting. Repeat validation using the approved team data before fixing a new k.", size=10, gap=15)
pdf.showPage()
pdf.save()
