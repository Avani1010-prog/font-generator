import os
import cv2
import numpy as np
from PIL import Image
from fontTools.fontBuilder import FontBuilder
from fontTools.pens.ttGlyphPen import TTGlyphPen

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "fonts")

# Standard TrueType vertical alignments (baseline = 0)
VERTICAL_ALIGNMENTS = {
    # Lowercase
    'a': (0, 500), 'b': (0, 800), 'c': (0, 500), 'd': (0, 800), 'e': (0, 500),
    'f': (-100, 800), 'g': (-200, 500), 'h': (0, 800), 'i': (0, 800), 'j': (-200, 800),
    'k': (0, 800), 'l': (0, 800), 'm': (0, 500), 'n': (0, 500), 'o': (0, 500),
    'p': (-200, 500), 'q': (-200, 500), 'r': (0, 500), 's': (0, 500), 't': (0, 750),
    'u': (0, 500), 'v': (0, 500), 'w': (0, 500), 'x': (0, 500), 'y': (-200, 500),
    'z': (0, 500),
    # Uppercase
    'A': (0, 800), 'B': (0, 800), 'C': (0, 800), 'D': (0, 800), 'E': (0, 800),
    'F': (0, 800), 'G': (0, 800), 'H': (0, 800), 'I': (0, 800), 'J': (-100, 800),
    'K': (0, 800), 'L': (0, 800), 'M': (0, 800), 'N': (0, 800), 'O': (0, 800),
    'P': (0, 800), 'Q': (-100, 800), 'R': (0, 800), 'S': (0, 800), 'T': (0, 800),
    'U': (0, 800), 'V': (0, 800), 'W': (0, 800), 'X': (0, 800), 'Y': (0, 800),
    'Z': (0, 800),
    # Numbers
    '0': (0, 800), '1': (0, 800), '2': (0, 800), '3': (0, 800), '4': (0, 800),
    '5': (0, 800), '6': (0, 800), '7': (0, 800), '8': (0, 800), '9': (0, 800),
    # Punctuation
    '.': (0, 150), ',': (-100, 150), '!': (0, 800), '?': (0, 800), ';': (-100, 500),
    ':': (0, 500), '-': (200, 350), '_': (-150, -50), '(': (-150, 800), ')': (-150, 800),
    '[': (-150, 800), ']': (-150, 800), '{': (-150, 800), '}': (-150, 800),
    '"': (400, 800), "'": (400, 800), '/': (0, 800), '\\': (0, 800),
}


def generate_font(output_name="handwriting_custom.ttf"):
    from .character_font import CHARS_DIR

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    chars_dir = CHARS_DIR
    if not os.path.exists(chars_dir):
        return None

    # Load all character image codes (filenames that are integers)
    all_files = os.listdir(chars_dir)
    char_codes = []
    for f in all_files:
        if f.endswith(".png"):
            name = f.replace(".png", "")
            if name.isdigit():
                char_codes.append(int(name))

    if not char_codes:
        return None

    # Define standard UPM (Units Per Em) settings
    UPM = 1000
    ASCENDER = 800
    DESCENDER = -200

    fb = FontBuilder(UPM, isTTF=True)

    glyph_order = [".notdef"]
    char_map = {}

    # Sort char codes to maintain deterministic ordering
    char_codes.sort()

    # Generate standard names (e.g. uni0061) for all characters
    for code in char_codes:
        char = chr(code)
        # Skip space character, it will be added explicitly
        if code == 32:
            continue
        glyph_name = f"uni{code:04X}"
        glyph_order.append(glyph_name)
        char_map[code] = glyph_name



    # Add space character explicitly if not already present
    if 32 not in char_map:
        glyph_order.append("space")
        char_map[32] = "space"

    fb.setupGlyphOrder(glyph_order)
    fb.setupCharacterMap(char_map)
    fb.setupNameTable({"familyName": "Handwriting Custom", "styleName": "Regular"})

    metrics = {".notdef": (500, 0)}
    glyphs = {}

    # Letter spacing padding (side bearings)
    LSB = 15
    RSB = 15

    for code in char_codes:
        if code == 32:
            continue
        
        char = chr(code)
        glyph_name = f"uni{code:04X}"
        img_path = os.path.join(chars_dir, f"{code}.png")

        if not os.path.exists(img_path):
            # Fallback glyph
            pen = TTGlyphPen(None)
            pen.moveTo((0, 0))
            pen.lineTo((500, 0))
            pen.lineTo((500, 1))
            pen.lineTo((0, 1))
            pen.closePath()
            glyphs[glyph_name] = pen.glyph()
            metrics[glyph_name] = (500, 0)
            continue

        # Open image and extract the alpha channel (handwriting stroke mask)
        raw = Image.open(img_path).convert("RGBA")
        alpha = raw.split()[3]
        bw_np = np.array(alpha).astype(np.uint8)

        H, W = bw_np.shape
        if H == 0 or W == 0:
            continue

        # Smooth the binary image mask to reduce pixelation and jagged edges
        if H >= 5 and W >= 5:
            bw_np = cv2.GaussianBlur(bw_np, (5, 5), 0)
            _, bw_np = cv2.threshold(bw_np, 127, 255, cv2.THRESH_BINARY)

        # Get vertical range targets for this character
        target_min_y, target_max_y = VERTICAL_ALIGNMENTS.get(char, (0, 800))
        target_h = target_max_y - target_min_y

        # Scale factor
        scale = target_h / H
        new_w = max(1, int(W * scale))

        # Find contours using OpenCV
        contours, hierarchy = cv2.findContours(bw_np, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)

        pen = TTGlyphPen(None)
        has_drawn = False

        if contours and len(contours) > 0:
            hierarchy = hierarchy[0]
            for idx, c in enumerate(contours):
                # Simplify the contour points slightly (tighter epsilon = smoother vector curves)
                approx = cv2.approxPolyDP(c, 0.4, closed=True)
                pts = [pt[0] for pt in approx]
                if len(pts) < 3:
                    continue

                # Convert points to TrueType space
                ttf_pts = []
                for pt in pts:
                    tx = pt[0] * scale + LSB
                    ty = target_max_y - pt[1] * scale
                    ttf_pts.append((tx, ty))

                # Compute signed area to verify contour direction
                area = 0
                for i in range(len(ttf_pts)):
                    p1 = ttf_pts[i]
                    p2 = ttf_pts[(i + 1) % len(ttf_pts)]
                    area += p1[0] * p2[1] - p2[0] * p1[1]

                # TrueType convention: Outer contours clockwise (area < 0), holes counter-clockwise (area > 0)
                is_hole = hierarchy[idx][3] != -1
                if is_hole:
                    if area < 0:
                        ttf_pts.reverse()
                else:
                    if area > 0:
                        ttf_pts.reverse()

                # Draw contour
                pen.moveTo(ttf_pts[0])
                for pt in ttf_pts[1:]:
                    pen.lineTo(pt)
                pen.closePath()
                has_drawn = True

        if not has_drawn:
            # Fallback tiny line so the glyph is valid
            pen = TTGlyphPen(None)
            pen.moveTo((LSB, 0))
            pen.lineTo((new_w + LSB, 0))
            pen.lineTo((new_w + LSB, 1))
            pen.lineTo((LSB, 1))
            pen.closePath()

        glyphs[glyph_name] = pen.glyph()
        advance_width = new_w + LSB + RSB
        metrics[glyph_name] = (advance_width, LSB)

    # Populate space character metrics
    if "space" in glyph_order:
        pen_space = TTGlyphPen(None)
        glyphs["space"] = pen_space.glyph()
        metrics["space"] = (300, 0)

    # Populate .notdef glyph
    pen_empty = TTGlyphPen(None)
    pen_empty.moveTo((0, 0))
    pen_empty.lineTo((500, 0))
    pen_empty.lineTo((500, 1))
    pen_empty.lineTo((0, 1))
    pen_empty.closePath()
    glyphs[".notdef"] = pen_empty.glyph()

    # Compile the font
    fb.setupHorizontalMetrics(metrics)
    fb.setupHorizontalHeader(ascent=ASCENDER, descent=DESCENDER)
    fb.setupOS2(
        sTypoAscender=ASCENDER,
        sTypoDescender=DESCENDER,
        usWinAscent=ASCENDER,
        usWinDescent=-DESCENDER,
        fsType=0,
    )
    fb.setupGlyf(glyphs)
    fb.setupPost()
    fb.setupMaxp()

    output_path = os.path.join(OUTPUT_DIR, output_name)
    fb.font.save(output_path)
    return output_path

