"""Generate a research-only PDF from a single report snapshot."""
from io import BytesIO
from xml.sax.saxutils import escape
import base64

def render_pdf(report):
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle, KeepTogether
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from PIL import Image as PILImage
    output = BytesIO()
    styles = getSampleStyleSheet()
    story = []
    def line(value, style="BodyText"):
        story.append(Paragraph(escape(str(value)), styles[style]))
    line("NeuroScope AI", "Title")
    line("Brain MRI | Research Analysis", "Heading2")
    line("RESEARCH ONLY - not a clinical diagnosis. Specialist review required.")
    line("Source: " + str(report.get("source_filename") or "Unknown"))
    findings = report["ai_findings"]
    line(findings["summary"], "Heading2")
    line("Predicted tumor type: " + str(findings["tumor_type"]))
    line(f"Estimated mask volume: {report['estimated_mask_volume_ml']:.3f} mL / {report['estimated_mask_volume_mm3']:,.3f} mm3")
    geometry = report["mask_geometry"]
    line("Bounding-box extent (mm): " + str(geometry.get("bounding_box_extent_mm") or "Not available"))
    line("Anatomical location", "Heading2")
    atlas = report.get("anatomical_localization")
    if atlas and atlas.get("status") != "empty_prediction":
        line(f"Atlas coverage: {atlas['coverage_fraction']*100:.1f}% | Unmapped: {atlas['unmapped_fraction']*100:.1f}%")
        line("Registration QA: " + str(atlas.get("registration_qa", "unreviewed")))
        for region in atlas["lobes"]:
            line(f"{region['hemisphere']} {region['lobe']}: {region['fraction_of_predicted_mask']*100:.1f}% of predicted mask")
        dominant = atlas.get("dominant_lobe")
        line("Dominant location: " + (f"{dominant['hemisphere']} {dominant['lobe']} (research estimate)" if dominant else "Undetermined"))
    else:
        line("Location not established." if not atlas else "No predicted mask to localize.")
    line("Source MRI and predicted region", "Heading2")
    line("Pink overlay indicates predicted whole-tumor region. Each plane shows its maximum mask cross-section, or central slice if empty.")
    def picture(data):
        raw = base64.b64decode(data.split(",",1)[1])
        with PILImage.open(BytesIO(raw)) as im:
            w,h = im.size
        scale = min(235/w, 170/h)
        return Image(BytesIO(raw), width=w*scale, height=h*scale)
    for view in report["mri_images"]:
        table = Table([[picture(view["original"]), picture(view["overlay"])], ["Original MRI", "Predicted region"]], colWidths=[245,245])
        table.setStyle(TableStyle([("ALIGN",(0,0),(-1,-1),"CENTER"),("VALIGN",(0,0),(-1,-1),"MIDDLE"),("TEXTCOLOR",(0,1),(-1,1),colors.HexColor("#334155"))]))
        story.append(KeepTogether([Paragraph(f"{view['plane'].title()} | Slice {view['index']+1}", styles["Heading3"]),table,Spacer(1,8)]))
    line("Limitations", "Heading2")
    for note in report["limitations"]:
        line(note)
    def footer(canvas, doc):
        canvas.setFont("Helvetica", 9)
        canvas.drawString(48, 28, "NeuroScope AI | Research only")
        canvas.drawRightString(A4[0]-48, 28, str(doc.page))
    SimpleDocTemplate(output, pagesize=A4, leftMargin=48, rightMargin=48, topMargin=40, bottomMargin=44).build(story,onFirstPage=footer,onLaterPages=footer)
    return output.getvalue()
