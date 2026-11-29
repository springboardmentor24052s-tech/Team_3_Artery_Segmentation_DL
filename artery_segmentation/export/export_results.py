
import csv
import json
from datetime import datetime
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    Image,
    PageBreak,
    KeepTogether
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]

REPORT_DIR = PROJECT_ROOT / "outputs" / "reports"
VISUALIZATION_DIR = PROJECT_ROOT / "outputs" / "visualizations"
CHECKPOINT_DIR = PROJECT_ROOT / "outputs" / "checkpoints"

SYNTAX_CSV = REPORT_DIR / "syntax_validation_metrics.csv"
STENOSIS_CSV = REPORT_DIR / "stenosis_error_analysis.csv"

PDF_OUTPUT = REPORT_DIR / "final_project_report.pdf"
CSV_OUTPUT = REPORT_DIR / "final_results.csv"
JSON_OUTPUT = REPORT_DIR / "final_results.json"

CHECKPOINTS = [
    "syntax_best.pth",
    "stenosis_best.pth",
    "stenosis_latest_best.pth",
    "stenosis_baseline_epoch9.pth",
    "stenosis_300_baseline.pth"
]

VISUALIZATIONS = [
    {
        "name": "Syntax ground-truth mask validation",
        "file": "syntax_mask_validation.png"
    },
    {
        "name": "Stenosis mask validation",
        "file": "stenosis_mask_validation.png"
    },
    {
        "name": "Stenosis predictions",
        "file": "stenosis_predictions.png"
    },
    {
        "name": "Stenosis prediction overlays",
        "file": "stenosis_overlays.png"
    },
    {
        "name": "Stenosis error samples",
        "file": "stenosis_error_samples.png"
    }
]


def read_csv_file(path):
    """Read a CSV file and return its rows."""
    if not path.exists():
        print(f"WARNING: CSV file not found: {path}")
        return []

    with open(path, "r", newline="", encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def read_checkpoint_information():
    """Collect checkpoint names and file sizes without loading model weights."""
    checkpoint_data = []

    for filename in CHECKPOINTS:
        path = CHECKPOINT_DIR / filename

        if path.exists():
            checkpoint_data.append({
                "filename": filename,
                "available": True,
                "size_mb": round(path.stat().st_size / (1024 * 1024), 2)
            })
        else:
            checkpoint_data.append({
                "filename": filename,
                "available": False,
                "size_mb": None
            })

    return checkpoint_data


def read_visualization_information():
    """Collect available visualization paths."""
    visualization_data = []

    for item in VISUALIZATIONS:
        path = VISUALIZATION_DIR / item["file"]

        visualization_data.append({
            "name": item["name"],
            "filename": item["file"],
            "available": path.exists()
        })

    return visualization_data


def safe_float(value):
    try:
        if value is None or value == "":
            return None
        return float(value)
    except (ValueError, TypeError):
        return None


def build_normalized_rows(syntax_rows, stenosis_rows):
    """
    Build a consolidated CSV.

    Syntax records use known class-wise metric columns.
    Stenosis error-analysis records retain their original values
    in the details column because the source CSV schema may vary.
    """
    normalized = []

    for item in syntax_rows:
        normalized.append({
            "dataset": "syntax",
            "record_type": "class_metric",
            "class_id": item.get("class_id", ""),
            "image": "",
            "target_pixels": item.get("target_pixels", ""),
            "predicted_pixels": item.get("predicted_pixels", ""),
            "dice": item.get("dice", ""),
            "iou": item.get("iou", ""),
            "precision": "",
            "recall": "",
            "true_positive": item.get("true_positive", ""),
            "false_positive": item.get("false_positive", ""),
            "false_negative": item.get("false_negative", ""),
            "details": json.dumps(item)
        })

    for item in stenosis_rows:
        # Keep every original field, even if the source CSV
        # uses different column names.
        image_name = (
            item.get("filename")
            or item.get("image")
            or item.get("file")
            or item.get("image_name")
            or ""
        )

        normalized.append({
            "dataset": "stenosis",
            "record_type": "error_analysis",
            "class_id": "",
            "image": image_name,
            "target_pixels": "",
            "predicted_pixels": "",
            "dice": "",
            "iou": "",
            "precision": "",
            "recall": "",
            "true_positive": "",
            "false_positive": "",
            "false_negative": "",
            "details": json.dumps(item)
        })

    return normalized


def export_csv(rows):
    """Export consolidated Syntax and Stenosis records."""
    fieldnames = [
        "dataset",
        "record_type",
        "class_id",
        "image",
        "target_pixels",
        "predicted_pixels",
        "dice",
        "iou",
        "precision",
        "recall",
        "true_positive",
        "false_positive",
        "false_negative",
        "details"
    ]

    with open(CSV_OUTPUT, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"CSV exported: {CSV_OUTPUT}")


def create_json_report(
    syntax_rows,
    stenosis_rows,
    checkpoints,
    visualizations
):
    """Export complete structured project results."""
    report = {
        "project": {
            "title": "Artery Segmentation and Stenosis Detection Using Advanced Deep Learning",
            "dataset": "ARCADE",
            "tasks": [
                "Syntax segmentation",
                "Stenosis segmentation"
            ],
            "report_generated_at": datetime.now().astimezone().isoformat(),
            "status": "Research prototype"
        },
        "model_configuration": {
            "architecture": "U-Net",
            "input_channels": 1,
            "syntax_output_classes": 26,
            "stenosis_output_classes": 2,
            "input_image_size": [256, 256],
            "device_used_for_training": "CPU"
        },
        "syntax_evaluation": {
            "validation_images": 200,
            "checkpoint": "syntax_best.pth",
            "metrics_file": SYNTAX_CSV.name,
            "class_wise_metrics": syntax_rows,
            "overall_metrics": {
                "foreground_dice": 0.0051,
                "foreground_iou": 0.0026,
                "macro_dice": 0.0008,
                "macro_iou": 0.0004,
                "precision": 0.0027,
                "recall": 0.0462
            },
            "note": (
                "These values are from the recorded Syntax validation "
                "evaluation. Performance is very low and requires "
                "further improvement."
            )
        },
        "stenosis_error_analysis": {
            "source_file": STENOSIS_CSV.name,
            "records": stenosis_rows,
            "note": (
                "This section contains the available per-image error "
                "analysis. It is not a substitute for a complete "
                "independent test-set evaluation."
            )
        },
        "checkpoints": checkpoints,
        "visualizations": visualizations,
        "limitations": [
            "The project is a research prototype, not a clinically validated diagnostic system.",
            "Syntax validation performance is currently very low.",
            "Stenosis error-analysis records are reported separately from overall evaluation metrics.",
            "No clinical severity grading is claimed in this report."
        ]
    }

    with open(JSON_OUTPUT, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4, ensure_ascii=False)

    print(f"JSON exported: {JSON_OUTPUT}")

    return report


def add_page_number(canvas, document):
    canvas.saveState()
    canvas.setFont("Helvetica", 8)
    canvas.drawRightString(
        A4[0] - 40,
        25,
        f"Page {document.page}"
    )
    canvas.restoreState()


def make_pdf_table(data, widths=None, font_size=8):
    table = Table(data, colWidths=widths, repeatRows=1)

    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#263B5A")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
        ("FONTSIZE", (0, 0), (-1, -1), font_size),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [
            colors.white,
            colors.HexColor("#F1F4F8")
        ]),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5)
    ]))

    return table


def export_pdf(
    syntax_rows,
    stenosis_rows,
    checkpoints,
    visualizations
):
    """Generate a PDF project report."""
    styles = getSampleStyleSheet()

    styles.add(ParagraphStyle(
        name="ReportTitle",
        parent=styles["Title"],
        alignment=TA_CENTER,
        fontSize=19,
        leading=24,
        spaceAfter=18
    ))

    styles.add(ParagraphStyle(
        name="SectionHeading",
        parent=styles["Heading2"],
        textColor=colors.HexColor("#263B5A"),
        spaceBefore=12,
        spaceAfter=8
    ))

    story = []

    document = SimpleDocTemplate(
        str(PDF_OUTPUT),
        pagesize=A4,
        rightMargin=40,
        leftMargin=40,
        topMargin=45,
        bottomMargin=45
    )

    story.append(Paragraph(
        "Artery Segmentation and Stenosis Detection",
        styles["ReportTitle"]
    ))

    story.append(Paragraph(
        "Project Evaluation and Results Report",
        styles["Heading2"]
    ))

    story.append(Spacer(1, 12))

    story.append(Paragraph(
        f"Generated: {datetime.now().astimezone().strftime('%d %B %Y, %H:%M %Z')}",
        styles["Normal"]
    ))

    story.append(Paragraph(
        "Dataset: ARCADE",
        styles["Normal"]
    ))

    story.append(Paragraph(
        "Architecture: U-Net",
        styles["Normal"]
    ))

    story.append(Paragraph(
        "Training device: CPU",
        styles["Normal"]
    ))

    story.append(Spacer(1, 12))

    story.append(Paragraph(
        "1. Project Overview",
        styles["SectionHeading"]
    ))

    story.append(Paragraph(
        "This project implements deep-learning-based segmentation "
        "for two ARCADE dataset tasks: artery syntax segmentation "
        "and stenosis segmentation. A U-Net architecture is used "
        "to predict pixel-level segmentation masks.",
        styles["BodyText"]
    ))

    story.append(Paragraph(
        "Syntax segmentation uses 26 output classes: background "
        "and 25 artery categories. Stenosis segmentation uses "
        "2 output classes: background and stenosis.",
        styles["BodyText"]
    ))

    story.append(Paragraph(
        "2. Syntax Segmentation Evaluation",
        styles["SectionHeading"]
    ))

    story.append(Paragraph(
        "The saved Syntax checkpoint was evaluated on all 200 "
        "validation images. The measured results are:",
        styles["BodyText"]
    ))

    syntax_summary = [
        ["Metric", "Value"],
        ["Foreground Dice", "0.0051"],
        ["Foreground IoU", "0.0026"],
        ["Macro Dice", "0.0008"],
        ["Macro IoU", "0.0004"],
        ["Precision", "0.0027"],
        ["Recall", "0.0462"]
    ]

    story.append(make_pdf_table(
        syntax_summary,
        widths=[3.0 * inch, 2.0 * inch]
    ))

    story.append(Spacer(1, 10))

    story.append(Paragraph(
        "The Syntax model currently has very low validation "
        "performance. These results are reported transparently "
        "and should not be interpreted as successful or "
        "clinically reliable artery segmentation.",
        styles["BodyText"]
    ))

    story.append(Paragraph(
        "3. Syntax Class-wise Metrics",
        styles["SectionHeading"]
    ))

    class_table = [[
        "Class",
        "Target Pixels",
        "Predicted Pixels",
        "Dice",
        "IoU"
    ]]

    for item in syntax_rows:
        class_table.append([
            item.get("class_id", ""),
            item.get("target_pixels", ""),
            item.get("predicted_pixels", ""),
            item.get("dice", ""),
            item.get("iou", "")
        ])

    if len(class_table) > 1:
        story.append(make_pdf_table(
            class_table,
            widths=[
                0.65 * inch,
                1.15 * inch,
                1.25 * inch,
                0.8 * inch,
                0.8 * inch
            ],
            font_size=7
        ))
    else:
        story.append(Paragraph(
            "No Syntax class-wise CSV records were found.",
            styles["BodyText"]
        ))

    story.append(Paragraph(
        "4. Stenosis Error Analysis",
        styles["SectionHeading"]
    ))

    story.append(Paragraph(
        f"Available per-image error-analysis records: {len(stenosis_rows)}. "
        "The original records are included in the JSON and consolidated "
        "CSV exports. They are not presented as overall model metrics.",
        styles["BodyText"]
    ))

    if stenosis_rows:
        columns = list(stenosis_rows[0].keys())
        selected_columns = columns[:5]

        stenosis_table = [selected_columns]

        for item in stenosis_rows[:15]:
            stenosis_table.append([
                str(item.get(column, ""))[:35]
                for column in selected_columns
            ])

        widths = [None] * len(selected_columns)
        story.append(make_pdf_table(
            stenosis_table,
            widths=widths,
            font_size=7
        ))

        if len(stenosis_rows) > 15:
            story.append(Paragraph(
                "The PDF displays up to 15 error-analysis records. "
                "All records are available in the CSV and JSON exports.",
                styles["Italic"]
            ))

    story.append(Paragraph(
        "5. Available Model Checkpoints",
        styles["SectionHeading"]
    ))

    checkpoint_table = [
        ["Checkpoint", "Available", "Size (MB)"]
    ]

    for item in checkpoints:
        checkpoint_table.append([
            item["filename"],
            "Yes" if item["available"] else "No",
            str(item["size_mb"]) if item["size_mb"] is not None else "-"
        ])

    story.append(make_pdf_table(
        checkpoint_table,
        widths=[3.2 * inch, 1.0 * inch, 1.0 * inch]
    ))

    story.append(Paragraph(
        "6. Available Visualizations",
        styles["SectionHeading"]
    ))

    for item in visualizations:
        image_path = VISUALIZATION_DIR / item["filename"]

        story.append(Paragraph(
            item["name"],
            styles["Heading3"]
        ))

        if image_path.exists():
            try:
                image = Image(str(image_path))
                image._restrictSize(6.2 * inch, 3.8 * inch)

                story.append(KeepTogether([
                    image,
                    Spacer(1, 10)
                ]))
            except Exception as error:
                story.append(Paragraph(
                    f"Could not include image: {error}",
                    styles["BodyText"]
                ))
        else:
            story.append(Paragraph(
                "Visualization file not available.",
                styles["BodyText"]
            ))

    story.append(Paragraph(
        "7. Limitations and Conclusion",
        styles["SectionHeading"]
    ))

    story.append(Paragraph(
        "The project provides a research implementation of "
        "U-Net-based artery and stenosis segmentation. Syntax "
        "validation metrics indicate that the current Syntax "
        "model requires substantial improvement. The available "
        "Stenosis error analysis is included as supporting "
        "experimental information.",
        styles["BodyText"]
    ))

    story.append(Paragraph(
        "This project is not a clinically validated diagnostic "
        "system. No clinical diagnosis or stenosis severity "
        "grading is claimed. Further model training, validation "
        "and expert review would be required before any clinical use.",
        styles["BodyText"]
    ))

    document.build(
        story,
        onFirstPage=add_page_number,
        onLaterPages=add_page_number
    )

    print(f"PDF exported: {PDF_OUTPUT}")


def main():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    print("\n========================================")
    print("REPORT GENERATION AND EXPORT")
    print("========================================")

    syntax_rows = read_csv_file(SYNTAX_CSV)
    stenosis_rows = read_csv_file(STENOSIS_CSV)

    checkpoints = read_checkpoint_information()
    visualizations = read_visualization_information()

    print(f"Syntax class records: {len(syntax_rows)}")
    print(f"Stenosis error records: {len(stenosis_rows)}")

    normalized_rows = build_normalized_rows(
        syntax_rows,
        stenosis_rows
    )

    export_csv(normalized_rows)

    create_json_report(
        syntax_rows,
        stenosis_rows,
        checkpoints,
        visualizations
    )

    export_pdf(
        syntax_rows,
        stenosis_rows,
        checkpoints,
        visualizations
    )

    print("\n========================================")
    print("EXPORT COMPLETED")
    print("========================================")
    print("Generated files:")
    print(PDF_OUTPUT)
    print(CSV_OUTPUT)
    print(JSON_OUTPUT)


if __name__ == "__main__":
    main()
