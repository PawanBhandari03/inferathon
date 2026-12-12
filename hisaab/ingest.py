"""Turn each incoming message into text: typed text as is, voice through whisper, photos through OCR, CSV parsed."""

from __future__ import annotations

import csv
import html
import io
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps

from . import llm, sie
from .config import model
from .textutil import normalize_digits

AUDIO = {"wav", "mp3", "ogg", "opus", "m4a", "flac", "aac", "webm"}
IMAGES = {"jpg", "jpeg", "png", "webp"}
MAX_PDF_PAGES = 3
MIN_OCR_CHARS = 15


def channel_for(path: Path | None, text: str) -> str:
    if path is None:
        return "text"
    suffix = path.suffix.lower().lstrip(".")
    if suffix in AUDIO:
        return "voice"
    if suffix in IMAGES or suffix == "pdf":
        return "photo"
    if suffix == "csv":
        return "csv"
    raise ValueError(f"unsupported attachment type: .{suffix}")


def image_png(path: Path) -> bytes:
    image = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    image.thumbnail((2048, 2048))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def ocr_plain(markdown: str) -> str:
    text = re.sub(r"</t[dh]>", " | ", markdown, flags=re.I)
    text = re.sub(r"</tr>|<br\s*/?>", "\n", text, flags=re.I)
    text = html.unescape(re.sub(r"<[^>]+>", "", text)).replace("**", "")
    lines = (re.sub(r"[ \t]+", " ", line).strip(" |") for line in text.splitlines())
    return "\n".join(line for line in lines if line and line != "---")


def to_wav(path: Path) -> bytes | None:
    """WhatsApp voice notes are Opus-in-Ogg, which the speech service can't always decode. Convert any voice note
    to 16 kHz mono WAV with ffmpeg when it is installed; otherwise the original bytes are sent as they are."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return None
    # A real file, not a pipe: piped WAV has no length in its header and reads as truncated.
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "voice.wav"
        done = subprocess.run([ffmpeg, "-v", "error", "-y", "-i", str(path), "-ac", "1", "-ar", "16000",
                               "-c:a", "pcm_s16le", str(out)], capture_output=True, timeout=120)
        return out.read_bytes() if done.returncode == 0 and out.exists() else None


def transcribe(path: Path) -> dict[str, Any]:
    def audio() -> dict[str, Any]:
        wav = None if path.suffix.lower() == ".wav" else to_wav(path)
        return {"data": wav, "format": "wav"} if wav else {"data": path.read_bytes(), "format": path.suffix.lower().lstrip(".")}

    reply = sie.extract(model("transcribe"), "transcribe the voice note", audio=audio, source=path.read_bytes())
    data = reply.get("data") if isinstance(reply.get("data"), dict) else {}
    segments = data.get("segments")
    if isinstance(segments, list) and segments:
        text = " ".join(str(s.get("text", "")).strip() for s in segments if isinstance(s, dict))
    else:
        text = str(data.get("text") or reply.get("text") or "")
    return {"text": text.strip(), "by": model("transcribe"), "language": data.get("language")}


def read_pdf(path: Path) -> dict[str, Any]:
    """A PDF slip or note: use its text if it has any, otherwise render each page and read it like a photo."""
    import tempfile

    import pypdfium2 as pdfium

    document = pdfium.PdfDocument(str(path))
    parts: list[str] = []
    by = "pdf text"
    for index in range(min(len(document), MAX_PDF_PAGES)):
        page = document[index]
        text = page.get_textpage().get_text_range().strip()
        if len(text) >= MIN_OCR_CHARS:
            parts.append(text)
            continue
        with tempfile.TemporaryDirectory() as folder:
            image = Path(folder) / f"page{index + 1}.png"
            page.render(scale=2).to_pil().convert("RGB").save(image)
            result = read_photo(image)
        parts.append(result["text"])
        by = result["by"]
    return {"text": "\n".join(p for p in parts if p), "by": by}


def read_photo(path: Path) -> dict[str, Any]:
    if path.suffix.lower() == ".pdf":
        return read_pdf(path)
    png = image_png(path)
    reply = sie.extract(model("ocr"), "read the photo (OCR)", images=[png], source=path.read_bytes())
    markdown = next((str(e.get("text", "")) for e in reply.get("entities") or []
                     if isinstance(e, dict) and e.get("label") == "markdown"), "")
    text = ocr_plain(markdown)
    if len(text) >= MIN_OCR_CHARS:
        return {"text": text, "by": model("ocr")}
    # Handwriting the OCR model can't read: ask the vision LLM to transcribe it exactly.
    data, by = llm.read_json("transcribe a handwritten note", (
        "Transcribe every line of this photo exactly as written, keeping the original script and numbers. "
        'Return JSON {"text": "..."}.'), image_png=png)
    return {"text": str(data.get("text") or "").strip(), "by": f"{model('ocr')} → {by}"}


def read_bank_csv(path: Path) -> dict[str, Any]:
    """A bank or UPI statement export: date, narration, reference, credit amount."""
    rows = []
    with path.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            low = {k.strip().casefold(): (v or "").strip() for k, v in row.items() if k}
            amount = next((low[k] for k in ("credit", "credit amount", "amount", "deposit") if low.get(k)), "")
            try:
                value = float(normalize_digits(amount).replace(",", ""))
            except ValueError:
                continue
            rows.append({"date": low.get("date") or low.get("txn date", ""),
                         "narration": low.get("narration") or low.get("description") or low.get("remarks", ""),
                         "reference": low.get("reference") or low.get("ref no", "") or low.get("utr", ""),
                         "amount": value})
    text = "\n".join(f"{r['date']} | {r['narration']} | {r['reference']} | {r['amount']:.2f}" for r in rows)
    return {"text": text, "by": "csv parser", "rows": rows}


def read(message: dict[str, Any], attachment: Path | None) -> dict[str, Any]:
    channel = message["channel"]
    if channel == "voice":
        result = transcribe(attachment)
    elif channel == "photo":
        result = read_photo(attachment)
    elif channel == "csv":
        result = read_bank_csv(attachment)
    else:
        result = {"text": message.get("text", ""), "by": "typed text"}
    caption = message.get("text", "") if channel != "text" else ""
    result["caption"] = caption
    result["text"] = normalize_digits(result["text"])
    return result
