import os
import io
import base64
import json
import cv2
import numpy as np
from PIL import Image
from openai import OpenAI

CHARS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "characters")
SPACE_WIDTH = 60


def get_chars_dir():
    os.makedirs(CHARS_DIR, exist_ok=True)
    return CHARS_DIR


def process_char_image(image: Image.Image) -> Image.Image:
    img = image.convert("RGBA")
    datas = list(img.getdata())

    bg = datas[0]
    threshold = 80
    new_data = []
    for item in datas:
        # Check if pixel is close to background color to make it transparent
        if (
            abs(item[0] - bg[0]) < threshold
            and abs(item[1] - bg[1]) < threshold
            and abs(item[2] - bg[2]) < threshold
        ):
            new_data.append((item[0], item[1], item[2], 0))
        else:
            new_data.append(item)

    img.putdata(new_data)

    bbox = img.getbbox()
    if bbox:
        img = img.crop(bbox)

    target_h = 100
    if img.height > 0:
        ratio = target_h / img.height
        new_w = max(1, int(img.width * ratio))
        img = img.resize((new_w, target_h), Image.LANCZOS)

    return img


def load_adjustments() -> dict:
    path = os.path.join(CHARS_DIR, "adjustments.json")
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {}


def save_adjustments(adj: dict):
    path = os.path.join(CHARS_DIR, "adjustments.json")
    try:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(adj, f, indent=2)
    except Exception as e:
        print(f"Failed to save adjustments: {e}")


def apply_adjustments(raw_img: Image.Image, rotation: int, thickness: int) -> Image.Image:
    img = raw_img.copy()
    
    # Apply rotation (mapping degrees clockwise to PIL transposes)
    if rotation == 90:
        img = img.transpose(Image.ROTATE_270)
    elif rotation == 180:
        img = img.transpose(Image.ROTATE_180)
    elif rotation == 270:
        img = img.transpose(Image.ROTATE_90)

    if thickness != 0:
        # Split channels
        r, g, b, a = img.split()
        alpha = np.array(a).astype(np.uint8)

        # Apply dilation or erosion
        if thickness > 0:
            # Dilation: increase thickness
            ksize = thickness * 2 + 1
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
            alpha = cv2.dilate(alpha, kernel, iterations=1)
        elif thickness < 0:
            # Erosion: decrease thickness
            ksize = abs(thickness) * 2 + 1
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
            alpha = cv2.erode(alpha, kernel, iterations=1)

        # Calculate average color of original ink pixels (where alpha > 50 in the original)
        r_np = np.array(r)
        g_np = np.array(g)
        b_np = np.array(b)
        orig_a_np = np.array(a)
        ink_mask = orig_a_np > 50

        if np.any(ink_mask):
            avg_r = int(np.mean(r_np[ink_mask]))
            avg_g = int(np.mean(g_np[ink_mask]))
            avg_b = int(np.mean(b_np[ink_mask]))
        else:
            avg_r, avg_g, avg_b = 0, 0, 0

        # Construct new RGB channels: for pixels where new alpha > 0, set to average ink color
        new_r = np.where(alpha > 0, avg_r, r_np)
        new_g = np.where(alpha > 0, avg_g, g_np)
        new_b = np.where(alpha > 0, avg_b, b_np)

        # Merge channels back
        new_r_img = Image.fromarray(new_r.astype(np.uint8))
        new_g_img = Image.fromarray(new_g.astype(np.uint8))
        new_b_img = Image.fromarray(new_b.astype(np.uint8))
        new_a_img = Image.fromarray(alpha)

        img = Image.merge("RGBA", (new_r_img, new_g_img, new_b_img, new_a_img))

    return img


def adjust_character_image(char: str, rotation: int, thickness: int) -> bool:
    code = ord(char)
    chars_dir = get_chars_dir()
    raw_path = os.path.join(chars_dir, f"{code}_raw.png")
    
    # Fallback: if raw_path doesn't exist, we try to copy the existing {code}.png as {code}_raw.png
    if not os.path.exists(raw_path):
        std_path = os.path.join(chars_dir, f"{code}.png")
        if os.path.exists(std_path):
            import shutil
            try:
                shutil.copy(std_path, raw_path)
            except Exception as e:
                print(f"Failed to copy standard to raw: {e}")
                return False
        else:
            return False

    try:
        raw_img = Image.open(raw_path).convert("RGBA")
        adjusted_img = apply_adjustments(raw_img, rotation, thickness)
        
        # Save to the final path
        dest_path = os.path.join(chars_dir, f"{code}.png")
        adjusted_img.save(dest_path, "PNG")
        
        # Update adjustments.json
        adj = load_adjustments()
        adj[str(code)] = {
            "rotation": rotation,
            "thickness": thickness
        }
        save_adjustments(adj)
        return True
    except Exception as e:
        print(f"Failed to adjust character {char}: {e}")
        return False


def save_char_image(char: str, image: Image.Image):
    valid = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.,!?;:-_()[]{}'\"/\\ "
    if char not in valid:
        print(f"Skipping invalid character: {char}")
        return
    chars_dir = get_chars_dir()
    processed = process_char_image(image)
    code = ord(char)
    
    # Save raw crop first
    raw_path = os.path.join(chars_dir, f"{code}_raw.png")
    processed.save(raw_path, "PNG")

    # Reset adjustments for this character
    adj = load_adjustments()
    adj[str(code)] = {"rotation": 0, "thickness": 0}
    save_adjustments(adj)

    # Save initial processed image (copy of raw)
    path = os.path.join(chars_dir, f"{code}.png")
    processed.save(path, "PNG")



def get_char_image(char: str):
    path = os.path.join(CHARS_DIR, f"{ord(char)}.png")
    if os.path.exists(path):
        return Image.open(path).convert("RGBA")
    return None


def get_char_width(char: str) -> int:
    if char == " ":
        return SPACE_WIDTH
    img = get_char_image(char)
    if img:
        return img.width + 3
    return 35


def get_line_height() -> int:
    max_h = 0
    if os.path.exists(CHARS_DIR):
        for f in os.listdir(CHARS_DIR):
            if f.endswith(".png"):
                try:
                    img = Image.open(os.path.join(CHARS_DIR, f))
                    if img.height > max_h:
                        max_h = img.height
                except Exception:
                    pass
    return max_h + 12 if max_h > 0 else 110


def get_line_width(line: str) -> int:
    total = 0
    for ch in line:
        total += get_char_width(ch)
    return total


def has_custom_font() -> bool:
    if os.path.exists(CHARS_DIR):
        for f in os.listdir(CHARS_DIR):
            if f.endswith(".png"):
                # Make sure it matches our unicode filename format
                name = f.replace(".png", "")
                if name.isdigit():
                    return True
    return False


def clear_characters():
    if os.path.exists(CHARS_DIR):
        for f in os.listdir(CHARS_DIR):
            path = os.path.join(CHARS_DIR, f)
            if os.path.isfile(path):
                os.remove(path)


def clear_characters_by_case(case: str):
    """
    case: 'uppercase' or 'lowercase'
    Clears character files, raw files, and adjustments for the specified case.
    """
    if os.path.exists(CHARS_DIR):
        adj = load_adjustments()
        for f in os.listdir(CHARS_DIR):
            path = os.path.join(CHARS_DIR, f)
            if os.path.isfile(path):
                # Extract character code from filename (e.g. 65.png or 65_raw.png)
                name = f.replace(".png", "").replace("_raw", "")
                if name.isdigit():
                    code = int(name)
                    char = chr(code)
                    if (case == "uppercase" and char.isupper()) or (case == "lowercase" and char.islower()):
                        try:
                            os.remove(path)
                        except Exception:
                            pass
                        if str(code) in adj:
                            del adj[str(code)]
        save_adjustments(adj)


def list_characters():
    if os.path.exists(CHARS_DIR):
        chars = []
        for f in os.listdir(CHARS_DIR):
            if f.endswith(".png"):
                name = f.replace(".png", "")
                if name.isdigit():
                    chars.append(chr(int(name)))
        return sorted(chars)
    return []


def detect_characters_with_gemini(image: Image.Image, mode: str = "both") -> list:
    """
    Uses Gemini via OpenRouter to detect handwritten character coordinates and labels.
    mode: "uppercase" = expect A-Z only
          "lowercase" = expect a-z only
          "both"      = auto-detect case (default)
    """
    buffered = io.BytesIO()
    image.convert("RGB").save(buffered, format="JPEG", quality=95)
    img_str = base64.b64encode(buffered.getvalue()).decode("utf-8")

    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        print("No OpenRouter API key found in env, skipping Gemini detection.")
        return None

    client = OpenAI(
        api_key=api_key,
        base_url="https://openrouter.ai/api/v1",
    )

    if mode == "uppercase":
        case_instruction = (
            "This image contains ONLY UPPERCASE (capital) letters A through Z. "
            "Every character you detect must be labeled with its UPPERCASE form (A, B, C... Z). "
            "Do NOT output any lowercase letters."
        )
    elif mode == "lowercase":
        case_instruction = (
            "This image contains ONLY LOWERCASE (small) letters a through z. "
            "Every character you detect must be labeled with its LOWERCASE form (a, b, c... z). "
            "Do NOT output any uppercase letters."
        )
    else:
        case_instruction = (
            "This image may contain both UPPERCASE (A-Z) and LOWERCASE (a-z) letters. "
            "You MUST carefully distinguish between uppercase and lowercase. "
            "Examples: 'A' and 'a' are DIFFERENT — 'A' is uppercase, 'a' is lowercase. "
            "'C' and 'c' are different sizes. 'S' and 's' look similar but differ in size. "
            "Look at the HEIGHT of each letter relative to its neighbours: "
            "uppercase letters are taller (reach the cap-height line), "
            "lowercase letters are shorter (only reach the x-height line, except ascenders b/d/f/h/k/l/t and descenders g/j/p/q/y). "
            "Label each character with the CORRECT case."
        )

    prompt = f"""You are a precise handwriting OCR engine with expert knowledge of typography.

{case_instruction}

STRICT RULES — follow every rule exactly:
1. Each JSON object must represent EXACTLY ONE character. NEVER merge two letters into one box.
2. Give SEPARATE bounding boxes even if two characters touch or are very close.
3. For 'i' and 'j': include the dot inside the same bounding box as the body stroke.
4. For 't': include the horizontal crossbar inside the same bounding box as the vertical stroke.
5. Bounding boxes must be TIGHT — do not bleed into a neighbouring letter.
6. Do NOT skip any visible character.
7. Carefully read each character: 'n' ≠ 'm', 'v' ≠ 'u', 'l' ≠ '1', 'o' ≠ '0', 'rn' ≠ 'm'.

OUTPUT FORMAT — return ONLY a raw JSON array (no markdown, no explanation, no extra text):
[
  {{"char": "A", "box": [ymin, xmin, ymax, xmax]}},
  {{"char": "b", "box": [ymin, xmin, ymax, xmax]}}
]
Where ymin/xmin/ymax/xmax are integers from 0 to 1000 (normalized: 0=top/left, 1000=bottom/right of the image).
"""

    try:
        response = client.chat.completions.create(
            model="google/gemini-2.5-flash",
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/jpeg;base64,{img_str}"
                            }
                        }
                    ]
                }
            ],
            max_tokens=4096,
            temperature=0.0
        )
        content = response.choices[0].message.content.strip()

        # Strip any markdown code fences
        if content.startswith("```"):
            lines = content.splitlines()
            lines = [l for l in lines if not l.startswith("```")]
            content = "\n".join(lines).strip()

        data = json.loads(content)
        if isinstance(data, dict):
            for val in data.values():
                if isinstance(val, list):
                    return val
        return data
    except Exception as e:
        print(f"Gemini character detection failed: {e}")
        return None


def _extract_boxes_cv(image: Image.Image):
    """
    Internal helper: runs OpenCV contour detection and returns
    (sorted_rows_of_boxes, thresh_image, median_w, median_h).
    Each box is (x, y, w, h) in pixel coords.
    """
    open_cv_image = np.array(image.convert("RGB"))
    open_cv_image = open_cv_image[:, :, ::-1].copy()
    gray = cv2.cvtColor(open_cv_image, cv2.COLOR_BGR2GRAY)

    h_img, w_img = gray.shape
    corners = [gray[0, 0], gray[0, w_img - 1], gray[h_img - 1, 0], gray[h_img - 1, w_img - 1]]
    if sum(corners) / 4.0 < 127:
        gray = cv2.bitwise_not(gray)

    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    raw_boxes = []
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        if w >= 6 and h >= 6 and w * h >= 40:
            raw_boxes.append([x, y, w, h])

    if not raw_boxes:
        return [], thresh, 0, 0

    heights = sorted([b[3] for b in raw_boxes])
    widths  = sorted([b[2] for b in raw_boxes])
    median_h = heights[len(heights) // 2]
    median_w = widths[len(widths)  // 2]
    median_area = median_w * median_h

    x_thresh = max(4, int(median_w * 0.08))
    y_thresh = max(int(median_h * 0.80), 20)

    merged = []
    used = [False] * len(raw_boxes)
    for i in range(len(raw_boxes)):
        if used[i]:
            continue
        x1, y1, w1, h1 = raw_boxes[i]
        cx1, cy1, cx2, cy2 = x1, y1, x1 + w1, y1 + h1
        used[i] = True
        changed = True
        while changed:
            changed = False
            for j in range(len(raw_boxes)):
                if used[j]:
                    continue
                x2, y2, w2, h2 = raw_boxes[j]
                if w2 * h2 > median_area * 0.45:
                    continue
                h_gap = max(cx1, x2) - min(cx2, x2 + w2)
                if h_gap > x_thresh:
                    continue
                v_dist = max(0, max(cy1, y2) - min(cy2, y2 + h2))
                if v_dist >= y_thresh:
                    continue
                cx1 = min(cx1, x2); cy1 = min(cy1, y2)
                cx2 = max(cx2, x2 + w2); cy2 = max(cy2, y2 + h2)
                used[j] = True
                changed = True
        merged.append((cx1, cy1, cx2 - cx1, cy2 - cy1))

    final = []
    for (bx, by, bw, bh) in merged:
        if bw <= median_w * 1.6:
            final.append((bx, by, bw, bh))
            continue
        roi = thresh[by: by + bh, bx: bx + bw]
        col_sums = roi.sum(axis=0).astype(float)
        margin = max(1, bw // 4)
        search = col_sums[margin: bw - margin]
        if len(search) == 0:
            final.append((bx, by, bw, bh)); continue
        valley_rel = int(np.argmin(search))
        split_x = bx + margin + valley_rel
        avg_ink = col_sums.mean()
        valley_ink = col_sums[margin + valley_rel]
        if valley_ink < avg_ink * 0.55:
            wl, wr = split_x - bx, bw - (split_x - bx)
            if wl > 4 and wr > 4:
                final.append((bx, by, wl, bh))
                final.append((split_x, by, wr, bh))
                continue
        final.append((bx, by, bw, bh))

    sorted_by_y = sorted(final, key=lambda b: b[1] + b[3] / 2)
    rows = []
    for box in sorted_by_y:
        yc = box[1] + box[3] / 2
        placed = False
        for row in rows:
            row_yc = sum(b[1] + b[3] / 2 for b in row) / len(row)
            if abs(yc - row_yc) < median_h * 0.8:
                row.append(box)
                placed = True
                break
        if not placed:
            rows.append([box])

    rows.sort(key=lambda r: sum(b[1] + b[3] / 2 for b in r) / len(r))
    for row in rows:
        row.sort(key=lambda b: b[0])

    return rows, thresh, median_w, median_h


def segment_letters_from_image(image: Image.Image, mode: str = "both") -> int:
    """
    Extracts letters from an image.
    mode: "uppercase" | "lowercase" | "both"
    Tries Gemini AI first, then falls back to CV.
    """

    # 1. Gemini AI detection
    gemini_data = detect_characters_with_gemini(image, mode=mode)
    if gemini_data and len(gemini_data) > 0:
        w, h = image.size
        saved = 0
        for item in gemini_data:
            char = item.get("char")
            box  = item.get("box")
            if not char or not box or len(box) != 4:
                continue
            ymin, xmin, ymax, xmax = box
            x1 = max(0, int(xmin * w / 1000) - 5)
            y1 = max(0, int(ymin * h / 1000) - 5)
            x2 = min(w - 1, int(xmax * w / 1000) + 5)
            y2 = min(h - 1, int(ymax * h / 1000) + 5)
            crop = image.crop((x1, y1, x2, y2))

            if mode == "uppercase":
                char = char.upper()
            elif mode == "lowercase":
                char = char.lower()

            save_char_image(char, crop)
            saved += 1
        if saved > 0:
            return saved

    # 2. CV fallback
    print("Falling back to Computer Vision (CV) based segmentation...")
    rows, thresh, median_w, median_h = _extract_boxes_cv(image)
    if not rows:
        return 0

    saved = 0

    if mode == "uppercase":
        flat = [box for row in rows for box in row]
        for i, (bx, by, bw, bh) in enumerate(flat):
            if i >= 26: break
            char = chr(ord("A") + i)
            pad = 5
            crop = image.crop((max(0, bx-pad), max(0, by-pad),
                               min(image.width-1, bx+bw+pad), min(image.height-1, by+bh+pad)))
            save_char_image(char, crop)
            saved += 1

    elif mode == "lowercase":
        flat = [box for row in rows for box in row]
        for i, (bx, by, bw, bh) in enumerate(flat):
            if i >= 26: break
            char = chr(ord("a") + i)
            pad = 5
            crop = image.crop((max(0, bx-pad), max(0, by-pad),
                               min(image.width-1, bx+bw+pad), min(image.height-1, by+bh+pad)))
            save_char_image(char, crop)
            saved += 1

    else:
        # "both" mode: if 2+ rows → row 0 = uppercase, row 1 = lowercase
        # single row → use height-ratio heuristic
        if len(rows) >= 2:
            for i, (bx, by, bw, bh) in enumerate(rows[0]):
                if i >= 26: break
                char = chr(ord("A") + i)
                pad = 5
                crop = image.crop((max(0, bx-pad), max(0, by-pad),
                                   min(image.width-1, bx+bw+pad), min(image.height-1, by+bh+pad)))
                save_char_image(char, crop)
                saved += 1
            for i, (bx, by, bw, bh) in enumerate(rows[1]):
                if i >= 26: break
                char = chr(ord("a") + i)
                pad = 5
                crop = image.crop((max(0, bx-pad), max(0, by-pad),
                                   min(image.width-1, bx+bw+pad), min(image.height-1, by+bh+pad)))
                save_char_image(char, crop)
                saved += 1
        else:
            flat = rows[0] if rows else []
            if not flat:
                return 0
            heights_flat = [b[3] for b in flat]
            q60 = sorted(heights_flat)[int(len(heights_flat) * 0.60)]
            idx_upper = idx_lower = 0
            for (bx, by, bw, bh) in flat:
                pad = 5
                crop = image.crop((max(0, bx-pad), max(0, by-pad),
                                   min(image.width-1, bx+bw+pad), min(image.height-1, by+bh+pad)))
                if bh >= q60:
                    if idx_upper < 26:
                        save_char_image(chr(ord("A") + idx_upper), crop)
                        idx_upper += 1; saved += 1
                else:
                    if idx_lower < 26:
                        save_char_image(chr(ord("a") + idx_lower), crop)
                        idx_lower += 1; saved += 1

    return saved
