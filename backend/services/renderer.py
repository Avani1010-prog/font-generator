import os
from PIL import Image, ImageDraw, ImageFont
import textwrap

FONT_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "fonts", "SwankyandMooMoo-Regular.ttf")
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "generated")

PAGE_W = 2480
PAGE_H = 3508
MARGIN_L = 160
MARGIN_R = 160
MARGIN_T = 220
MARGIN_B = 200
LINE_SPACING = 80
FONT_SIZE = 52
LINE_WIDTH = PAGE_W - MARGIN_L - MARGIN_R
LINE_HEIGHT = int(FONT_SIZE * 1.5)


def hex_to_rgb(h):
    h = h.lstrip("#")
    return tuple(int(h[i:i+2], 16) for i in (0, 2, 4))


def create_notebook_page(page_num: int, total_pages: int) -> tuple:
    paper_color = hex_to_rgb("#FFF8E7")
    line_color = hex_to_rgb("#B0C4DE")
    margin_line_color = hex_to_rgb("#FFB6C1")
    text_color = hex_to_rgb("#2C2C2C")

    img = Image.new("RGB", (PAGE_W, PAGE_H), paper_color)
    draw = ImageDraw.Draw(img)

    line_spacing = 80
    start_y = MARGIN_T
    for y in range(start_y, PAGE_H - MARGIN_B, line_spacing):
        draw.line([(MARGIN_L, y), (PAGE_W - MARGIN_R, y)], fill=line_color, width=2)

    draw.line([(MARGIN_L - 10, MARGIN_T), (MARGIN_L - 10, PAGE_H - MARGIN_B)], fill=margin_line_color, width=4)
    draw.line([(MARGIN_L - 20, MARGIN_T), (MARGIN_L - 20, PAGE_H - MARGIN_B)], fill=margin_line_color, width=2)

    font = None
    if os.path.exists(FONT_PATH):
        font = ImageFont.truetype(FONT_PATH, FONT_SIZE)
    else:
        font = ImageFont.load_default()

    page_text = f"- {page_num} -"
    bbox = draw.textbbox((0, 0), page_text, font=font)
    tw = bbox[2] - bbox[0]
    tx = (PAGE_W - tw) // 2
    ty = PAGE_H - MARGIN_B + 40
    draw.text((tx, ty), page_text, fill=text_color, font=font)

    return img, draw, font, text_color


def wrap_text_to_lines(text: str, font, draw) -> list:
    paragraphs = text.split("\n")
    all_lines = []
    for para in paragraphs:
        stripped = para.strip()
        if not stripped:
            all_lines.append("")
            continue
        words = stripped.split()
        current_line = ""
        for word in words:
            test_line = current_line + " " + word if current_line else word
            bbox = draw.textbbox((0, 0), test_line, font=font)
            w = bbox[2] - bbox[0]
            if w <= LINE_WIDTH:
                current_line = test_line
            else:
                if current_line:
                    all_lines.append(current_line)
                current_line = word
        if current_line:
            all_lines.append(current_line)
    return all_lines


def render_with_custom_chars(text: str) -> list:
    from .character_font import (
        get_char_image,
        get_char_width,
        get_line_height,
        get_line_width,
    )

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    paragraphs = text.split("\n")
    all_lines = []
    for para in paragraphs:
        if not para.strip():
            all_lines.append("")
            continue
        words = para.strip().split()
        current_line = ""
        for word in words:
            test_line = current_line + " " + word if current_line else word
            if get_line_width(test_line) <= LINE_WIDTH:
                current_line = test_line
            else:
                if current_line:
                    all_lines.append(current_line)
                current_line = word
        if current_line:
            all_lines.append(current_line)

    line_h = get_line_height()
    pages = []
    page_num = 1
    current_img, current_draw, font, text_color = create_notebook_page(
        page_num, page_num
    )

    y = MARGIN_T + 20
    for line in all_lines:
        if line == "":
            y += line_h
            continue

        if y + line_h > PAGE_H - MARGIN_B:
            pages.append(current_img)
            page_num += 1
            current_img, current_draw, font, text_color = create_notebook_page(
                page_num, page_num
            )
            y = MARGIN_T + 20

        x = MARGIN_L + 20
        for ch in line:
            if ch == " ":
                x += 60
                continue

            char_img = get_char_image(ch)
            if char_img:
                current_img.paste(char_img, (int(x), y), char_img)
                x += char_img.width + 3
            else:
                current_draw.text((x, y), ch, fill=text_color, font=font)
                bbox = current_draw.textbbox((0, 0), ch, font=font)
                x += (bbox[2] - bbox[0]) + 3

        y += line_h

    if current_img not in pages:
        pages.append(current_img)

    image_paths = []
    for i, page in enumerate(pages):
        path = os.path.join(OUTPUT_DIR, f"page_{i+1}.png")
        page.save(path, "PNG")
        image_paths.append(path)

    return image_paths


def render_text_to_images(text: str) -> list:
    from .character_font import has_custom_font

    if has_custom_font():
        return render_with_custom_chars(text)

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    img, draw, font, text_color = create_notebook_page(1, 1)
    lines = wrap_text_to_lines(text, font, draw)

    pages = []
    current_img = img
    current_draw = draw
    current_page_num = 1

    x = MARGIN_L + 20
    y = MARGIN_T + 20

    for line in lines:
        if line == "":
            y += LINE_SPACING
            continue

        bbox = current_draw.textbbox((0, 0), line, font=font)
        lh = (bbox[3] - bbox[1]) + 15

        if y + lh > PAGE_H - MARGIN_B:
            pages.append(current_img)
            current_page_num += 1
            current_img, current_draw, font, text_color = create_notebook_page(current_page_num, current_page_num)
            y = MARGIN_T + 20

        current_draw.text((x, y), line, fill=text_color, font=font)
        y += lh + 8

    if current_img not in pages:
        pages.append(current_img)

    image_paths = []
    for i, page in enumerate(pages):
        path = os.path.join(OUTPUT_DIR, f"page_{i+1}.png")
        page.save(path, "PNG")
        image_paths.append(path)

    return image_paths
