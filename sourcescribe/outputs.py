"""Output format generators: SRT subtitles and PDF transcripts."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class TranscriptEntry:
    start: float
    end: float
    text: str
    speaker: str | None = None


def entries_from_raw(raw: dict[str, Any]) -> list[TranscriptEntry]:
    """Extract timed entries from either local Whisper or OpenAI transcript JSON."""
    entries: list[TranscriptEntry] = []

    backend = raw.get("backend", {})
    if isinstance(backend, dict) and backend.get("name") == "local_whisper":
        entries = _entries_from_local_whisper(raw)
    elif "chunks" in raw and isinstance(raw["chunks"], list):
        entries = _entries_from_openai(raw)
    else:
        segments = raw.get("segments")
        if isinstance(segments, list):
            entries = _entries_from_segments(segments)

    return entries


def _entries_from_local_whisper(raw: dict[str, Any]) -> list[TranscriptEntry]:
    segments = raw.get("segments", [])
    if not isinstance(segments, list):
        return []
    return _entries_from_segments(segments)


def _entries_from_segments(segments: list[dict[str, Any]]) -> list[TranscriptEntry]:
    entries: list[TranscriptEntry] = []
    for seg in segments:
        start = _to_float(seg.get("start", 0))
        end = _to_float(seg.get("end", start))
        text = str(seg.get("text", "")).strip()
        speaker = seg.get("speaker")
        if text:
            entries.append(TranscriptEntry(start=start, end=end, text=text, speaker=speaker))
    return entries


def _entries_from_openai(raw: dict[str, Any]) -> list[TranscriptEntry]:
    entries: list[TranscriptEntry] = []
    speaker_labels = raw.get("speaker_label_map", {}) or {}
    time_offset = 0.0

    for chunk in raw.get("chunks", []):
        response = chunk.get("response", {})
        segments = response.get("segments")
        if isinstance(segments, list):
            for seg in segments:
                raw_start = _to_float(seg.get("start", 0))
                raw_end = _to_float(seg.get("end", raw_start))
                start = raw_start + time_offset
                end = raw_end + time_offset
                text = str(seg.get("text", "")).strip()
                speaker_raw = seg.get("speaker")
                speaker = _resolve_speaker(speaker_raw, speaker_labels) if speaker_raw else None
                if text:
                    entries.append(TranscriptEntry(start=start, end=end, text=text, speaker=speaker))
            chunk_duration = _to_float(response.get("duration", 0))
            if chunk_duration > 0:
                time_offset += chunk_duration
            elif segments:
                time_offset += _to_float(segments[-1].get("end", 0))

    return entries


def _resolve_speaker(speaker: Any, labels: dict[str, str]) -> str:
    raw = str(speaker or "").strip()
    mapped = labels.get(raw) or labels.get(raw.removeprefix("Speaker ").strip())
    return mapped or raw or "Speaker"


def _to_float(value: Any) -> float:
    try:
        return max(0.0, float(value))
    except (TypeError, ValueError):
        return 0.0


def _srt_time(seconds: float) -> str:
    """Format seconds as SRT timestamp: HH:MM:SS,mmm"""
    whole = int(seconds)
    millis = int((seconds - whole) * 1000)
    hours, remainder = divmod(whole, 3600)
    minutes, secs = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def generate_srt(entries: list[TranscriptEntry]) -> str:
    """Generate SRT subtitle content from transcript entries."""
    lines: list[str] = []
    for index, entry in enumerate(entries, start=1):
        start = _srt_time(entry.start)
        end = _srt_time(entry.end)
        prefix = f"{entry.speaker}  ·  " if entry.speaker else ""
        lines.append(f"{index}")
        lines.append(f"{start} --> {end}")
        lines.append(f"{prefix}{entry.text}")
        lines.append("")
    return "\n".join(lines)


def write_srt(entries: list[TranscriptEntry], output_path: Path) -> Path:
    """Write SRT subtitle file."""
    content = generate_srt(entries)
    output_path.write_text(content, encoding="utf-8")
    return output_path


def write_pdf(
    entries: list[TranscriptEntry],
    output_path: Path,
    title: str = "Transcript",
    date: str | None = None,
) -> Path | None:
    """Write a PDF transcript. Returns None if fpdf2 is not installed."""
    try:
        from fpdf import FPDF
    except ImportError:
        return None

    date = date or datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=20)
    pdf.add_page()

    pdf.set_font("Helvetica", "B", 18)
    pdf.cell(0, 12, title, new_x="LMARGIN", new_y="NEXT")

    pdf.set_font("Helvetica", "", 9)
    pdf.set_text_color(100, 100, 100)
    pdf.cell(0, 6, date, new_x="LMARGIN", new_y="NEXT")
    pdf.set_text_color(0, 0, 0)
    pdf.ln(6)

    pdf.set_font("Helvetica", "", 10)
    for entry in entries:
        timestamp = _format_time_short(entry.start)
        speaker = entry.speaker or ""
        label = f"[{timestamp}] {speaker}:  " if speaker else f"[{timestamp}]  "

        pdf.set_font("Helvetica", "B", 9)
        pdf.set_text_color(80, 80, 80)
        pdf.cell(0, 5, label, new_x="LMARGIN", new_y="NEXT")

        pdf.set_font("Helvetica", "", 10)
        pdf.set_text_color(0, 0, 0)
        pdf.multi_cell(0, 5, entry.text)
        pdf.ln(2)

    pdf.output(str(output_path))
    return output_path


def _format_time_short(seconds: float) -> str:
    whole = int(max(0, seconds))
    hours, remainder = divmod(whole, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{hours:d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"
