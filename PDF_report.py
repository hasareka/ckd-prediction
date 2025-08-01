from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas
from reportlab.lib.units import inch
from reportlab.lib.utils import simpleSplit
from datetime import datetime
import os

# Load content from text files
with open("outputs/xai/shap_natural_explanation.txt", "r", encoding="utf-8") as f:
    shap_text = f.read()

with open("outputs/recommendations/patient_recommendations.txt", "r", encoding="utf-8") as f:
    rec_text = f.read()

# Prediction result
prediction_result = "CKD At Risk (Probability: 0.63)"  # Can be loaded dynamically

# Create PDF
output_dir = "outputs/reports"
os.makedirs(output_dir, exist_ok=True)
file_path = os.path.join(output_dir, "ckd_patient_report.pdf")
c = canvas.Canvas(file_path, pagesize=A4)
width, height = A4
usable_width = width - 2 * inch  # For margins

# Formatting
text_object = c.beginText()
text_object.setTextOrigin(1 * inch, height - 1 * inch)
text_object.setFont("Helvetica-Bold", 16)
text_object.textLine("Chronic Kidney Disease (CKD) Prediction Report")
text_object.setFont("Helvetica", 12)
text_object.textLine(f"Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
text_object.moveCursor(0, 20)

# Prediction
text_object.setFont("Helvetica-Bold", 14)
text_object.textLine("\nPrediction Result:")
text_object.setFont("Helvetica", 12)
text_object.textLine(f"■ {prediction_result}")
text_object.moveCursor(0, 10)

# SHAP Explanation
text_object.setFont("Helvetica-Bold", 14)
text_object.textLine("\nSHAP Explanation Summary:")
text_object.setFont("Helvetica", 12)
for line in shap_text.splitlines():
    wrapped_lines = simpleSplit(line, "Helvetica", 12, usable_width)
    for wrap_line in wrapped_lines:
        text_object.textLine(wrap_line)
        if text_object.getY() < 1 * inch:
            c.drawText(text_object)
            c.showPage()
            text_object = c.beginText()
            text_object.setTextOrigin(1 * inch, height - 1 * inch)
            text_object.setFont("Helvetica", 12)

# Finish SHAP section
c.drawText(text_object)
c.showPage()

# SHAP Plot
shap_plot_path = "outputs/xai/shap_waterfall_xgb_patient0.png"
if os.path.exists(shap_plot_path):
    c.drawImage(shap_plot_path, 1 * inch, 3 * inch, width=5.5 * inch, preserveAspectRatio=True, mask='auto')
    c.showPage()

# Lifestyle Recommendations
text_object = c.beginText()
text_object.setTextOrigin(1 * inch, height - 1 * inch)
text_object.setFont("Helvetica-Bold", 14)
text_object.textLine("\nLifestyle Recommendations:")
text_object.setFont("Helvetica", 12)

for line in rec_text.splitlines():
    wrapped_lines = simpleSplit(line, "Helvetica", 12, usable_width)
    for wrap_line in wrapped_lines:
        text_object.textLine(wrap_line)
        if text_object.getY() < 1 * inch:
            c.drawText(text_object)
            c.showPage()
            text_object = c.beginText()
            text_object.setTextOrigin(1 * inch, height - 1 * inch)
            text_object.setFont("Helvetica", 12)

# Finalize
c.drawText(text_object)
c.showPage()
c.save()

print(f"PDF report generated at: {file_path}")
