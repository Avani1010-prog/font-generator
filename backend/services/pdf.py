import os
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas
from PIL import Image

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "generated")


def images_to_pdf(image_paths: list, output_filename: str) -> str:
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    pdf_path = os.path.join(OUTPUT_DIR, output_filename)

    c = canvas.Canvas(pdf_path, pagesize=A4)
    page_w, page_h = A4

    for img_path in image_paths:
        pil_img = Image.open(img_path)
        img_w, img_h = pil_img.size

        scale = min(page_w / img_w, page_h / img_h)
        display_w = img_w * scale
        display_h = img_h * scale

        x = (page_w - display_w) / 2
        y = (page_h - display_h) / 2

        c.drawImage(img_path, x, y, width=display_w, height=display_h)
        c.showPage()

    c.save()
    return pdf_path
