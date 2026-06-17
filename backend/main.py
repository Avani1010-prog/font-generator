import os
from dotenv import load_dotenv
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware

load_dotenv()
from services.character_font import (
    clear_characters,
    clear_characters_by_case,
    segment_letters_from_image,
    list_characters,
    save_char_image,
    CHARS_DIR
)
from services.font_generator import generate_font

app = FastAPI(title="Handwriting Font Generator")

# Enable CORS for local development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
@app.on_event("startup")
async def startup_event():
    clear_characters()
FONTS_DIR = os.path.join(os.path.dirname(__file__), "fonts")
os.makedirs(FONTS_DIR, exist_ok=True)

# Mount characters folder so frontend can render cropped images
os.makedirs(CHARS_DIR, exist_ok=True)
app.mount("/characters", StaticFiles(directory=CHARS_DIR), name="characters")
app.mount("/fonts", StaticFiles(directory=FONTS_DIR), name="fonts")

STATIC_DIR = os.path.join(os.path.dirname(__file__), "static")
os.makedirs(STATIC_DIR, exist_ok=True)


@app.get("/", response_class=HTMLResponse)
async def get_index():
    index_path = os.path.join(STATIC_DIR, "index.html")
    if not os.path.exists(index_path):
        return """
        <html>
            <head><title>Handwriting Font Generator</title></head>
            <body style="font-family: sans-serif; text-align: center; margin-top: 100px;">
                <h1>Handwriting Font Generator</h1>
                <p>Frontend is currently initializing, please refresh in a moment...</p>
            </body>
        </html>
        """
    with open(index_path, "r", encoding="utf-8") as f:
        return f.read()


@app.post("/api/upload-sheet")
async def upload_sheet(file: UploadFile = File(...), mode: str = "both"):
    """Upload a handwriting sheet. mode = 'uppercase' | 'lowercase' | 'both'"""
    from PIL import Image
    import io

    if mode not in ("uppercase", "lowercase", "both"):
        raise HTTPException(status_code=400, detail="mode must be 'uppercase', 'lowercase', or 'both'")

    try:
        contents = await file.read()
        img = Image.open(io.BytesIO(contents))

        # Clear only the characters that will be re-extracted by this mode
        if mode == "both":
            clear_characters()
        elif mode == "uppercase":
            clear_characters_by_case("uppercase")
        elif mode == "lowercase":
            clear_characters_by_case("lowercase")

        saved = segment_letters_from_image(img, mode=mode)
        if saved == 0:
            raise HTTPException(
                status_code=400,
                detail="No characters detected. Make sure the handwriting is clear and on a bright background.",
            )

        extracted = []
        for c in list_characters():
            if mode == "uppercase" and not c.isupper():
                continue
            if mode == "lowercase" and not c.islower():
                continue
            extracted.append({
                "char": c,
                "code": ord(c),
                "url": f"/characters/{ord(c)}.png"
            })

        return {
            "status": "ok",
            "message": f"{saved} characters successfully extracted ({mode})",
            "extracted": extracted
        }
    except HTTPException as he:
        raise he
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Image upload/segmentation failed: {str(e)}")


@app.get("/api/characters")
async def get_extracted_characters():
    extracted = []
    for c in list_characters():
        extracted.append({
            "char": c,
            "code": ord(c),
            "url": f"/characters/{ord(c)}.png"
        })
    return {"characters": extracted}


@app.post("/api/upload-single")
async def upload_single_character(char: str, file: UploadFile = File(...)):
    from PIL import Image
    import io

    if len(char) != 1:
        raise HTTPException(status_code=400, detail="Character label must be a single letter.")

    try:
        contents = await file.read()
        img = Image.open(io.BytesIO(contents))
        save_char_image(char, img)
        return {
            "status": "ok",
            "char": char,
            "code": ord(char),
            "url": f"/characters/{ord(char)}.png"
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to upload character {char}: {str(e)}")


@app.delete("/api/characters")
async def delete_characters():
    clear_characters()
    return {"status": "cleared", "message": "All character images deleted"}


@app.get("/api/adjustments")
async def get_adjustments():
    from services.character_font import load_adjustments
    return load_adjustments()


@app.post("/api/adjust-character")
async def adjust_character(char: str, rotation: int, thickness: int):
    from services.character_font import adjust_character_image
    if len(char) != 1:
        raise HTTPException(status_code=400, detail="Character label must be a single letter.")
    
    success = adjust_character_image(char, rotation, thickness)
    if not success:
        raise HTTPException(status_code=400, detail=f"Failed to adjust character {char}. Make sure it has been uploaded first.")
    
    return {
        "status": "ok",
        "char": char,
        "code": ord(char),
        "url": f"/characters/{ord(char)}.png"
    }


# Compatibility endpoints for older API versions
@app.post("/upload-characters")
async def upload_characters_grid(file: UploadFile = File(...)):
    res = await upload_sheet(file)
    return {
        "status": "ok",
        "message": f"{len(res['extracted'])} letters extracted and saved",
    }


@app.get("/generate-font")
async def generate_font_endpoint():
    try:
        path = generate_font("handwriting_custom.ttf")
        if not path or not os.path.exists(path):
            raise HTTPException(
                status_code=400,
                detail="No character images found. Upload characters first.",
            )
        return FileResponse(
            path,
            media_type="font/ttf",
            filename="handwriting_custom.ttf",
            headers={"Content-Disposition": "attachment; filename=handwriting_custom.ttf"},
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Font generation failed: {str(e)}")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)

