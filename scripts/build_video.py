"""
scripts/build_video.py
Renders presentation/GreenBook_FinRAG_Presentation.pptx directly into 2x-supersampled
1920x1080 PNG frames, composites the studio presenter portrait (Photo - CHENG Kam Fung(20872502).jpg)
into a sleek broadcast Picture-in-Picture overlay on content slides, synthesizes broadcast-normalized
voiceover audio from presentation/narration_scripts.json, and encodes the final HD MP4 video:
  presentation/GreenBook_FinRAG_Presentation.mp4

Usage:
  python scripts/build_video.py --frames-only   # Render & inspect all 12 1920x1080 frames first
  python scripts/build_video.py                 # Full render: frames + TTS audio + HD 1080p MP4
"""

import argparse
import asyncio
import io
import json
import os
import subprocess
import sys
from typing import Any, Dict, List, Optional, Tuple

import edge_tts
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageOps
from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE_TYPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PRES_DIR = os.path.join(ROOT_DIR, "presentation")
PPTX_PATH = os.path.join(PRES_DIR, "GreenBook_FinRAG_Presentation.pptx")
SCRIPTS_PATH = os.path.join(PRES_DIR, "narration_scripts.json")
PORTRAIT_FRAMED = os.path.join(PRES_DIR, "portrait_framed.png")
FRAMES_DIR = os.path.join(PRES_DIR, "frames")
AUDIO_DIR = os.path.join(PRES_DIR, "audio")
VIDEO_OUT = os.path.join(PRES_DIR, "GreenBook_FinRAG_Presentation.mp4")

FONT_MAIN = "/System/Library/Fonts/HelveticaNeue.ttc"
FONT_UNI = "/System/Library/Fonts/Supplemental/Arial Unicode.ttf"

# 2x supersampled canvas for razor-sharp anti-aliased 1920x1080 video frames
W_OUT, H_OUT = 1920, 1080
SCALE = 2
W_HI, H_HI = W_OUT * SCALE, H_OUT * SCALE

_FONT_CACHE: Dict[Tuple[str, int, int], ImageFont.FreeTypeFont] = {}
_UNICODE_FALLBACK_CHARS = set("▪→←↔≠≥≤±Δτκ✓✗†‡−–—×•")


def _get_font(size_px: int, bold: bool = False, italic: bool = False, use_uni: bool = False) -> ImageFont.FreeTypeFont:
    if use_uni:
        key = (FONT_UNI, size_px, 0)
        if key not in _FONT_CACHE:
            _FONT_CACHE[key] = ImageFont.truetype(FONT_UNI, size_px)
        return _FONT_CACHE[key]
    idx = (1 if bold else 0) + (2 if italic else 0)
    key = (FONT_MAIN, size_px, idx)
    if key not in _FONT_CACHE:
        _FONT_CACHE[key] = ImageFont.truetype(FONT_MAIN, size_px, index=idx)
    return _FONT_CACHE[key]


def _rgb(color_obj) -> Optional[Tuple[int, int, int]]:
    try:
        if color_obj is None or color_obj.type is None:
            return None
        rgb = color_obj.rgb
        return (int(rgb[0]), int(rgb[1]), int(rgb[2]))
    except Exception:
        return None


def _emu_to_px(emu: int, total_emu: int, total_px: int) -> float:
    return (float(emu) / float(total_emu)) * float(total_px)


def _char_font(ch: str, size_px: int, bold: bool, italic: bool) -> ImageFont.FreeTypeFont:
    if ch in _UNICODE_FALLBACK_CHARS or ord(ch) > 0x024F:
        return _get_font(size_px, use_uni=True)
    return _get_font(size_px, bold=bold, italic=italic)


def _measure_runs(runs: List[Tuple[str, int, bool, bool, Tuple[int, int, int]]]) -> float:
    total = 0.0
    for txt, sz, b, it, _ in runs:
        for ch in txt:
            f = _char_font(ch, sz, b, it)
            total += f.getlength(ch)
    return total


def _draw_runs_line(
    draw: ImageDraw.ImageDraw,
    x: float,
    y: float,
    runs: List[Tuple[str, int, bool, bool, Tuple[int, int, int]]],
) -> None:
    cur_x = x
    for txt, sz, b, it, col in runs:
        # Group consecutive characters sharing the same font for smooth kerning
        buf = ""
        cur_f = None
        for ch in txt:
            f = _char_font(ch, sz, b, it)
            if cur_f is None:
                cur_f = f
                buf = ch
            elif f is cur_f:
                buf += ch
            else:
                draw.text((cur_x, y), buf, font=cur_f, fill=col)
                cur_x += cur_f.getlength(buf)
                cur_f = f
                buf = ch
        if buf and cur_f is not None:
            draw.text((cur_x, y), buf, font=cur_f, fill=col)
            cur_x += cur_f.getlength(buf)


def _wrap_paragraph_runs(
    raw_runs: List[Tuple[str, int, bool, bool, Tuple[int, int, int]]],
    max_w: float,
) -> List[List[Tuple[str, int, bool, bool, Tuple[int, int, int]]]]:
    """Word-wraps mixed-style runs within max_w pixels, respecting explicit newlines."""
    lines: List[List[Tuple[str, int, bool, bool, Tuple[int, int, int]]]] = []
    cur_line: List[Tuple[str, int, bool, bool, Tuple[int, int, int]]] = []
    cur_w = 0.0

    # Split runs on explicit \n and then word tokens
    for txt, sz, b, it, col in raw_runs:
        hard_parts = txt.split("\n")
        for p_i, part in enumerate(hard_parts):
            if p_i > 0:
                lines.append(cur_line)
                cur_line = []
                cur_w = 0.0
            if not part:
                continue
            # Tokenize preserving spaces
            tokens = []
            tok = ""
            for ch in part:
                if ch == " ":
                    if tok:
                        tokens.append(tok)
                        tok = ""
                    tokens.append(" ")
                else:
                    tok += ch
            if tok:
                tokens.append(tok)

            for tk in tokens:
                tw = _measure_runs([(tk, sz, b, it, col)])
                if cur_w + tw > max_w and cur_line and tk != " ":
                    lines.append(cur_line)
                    cur_line = []
                    cur_w = 0.0
                if tk == " " and not cur_line:
                    continue
                cur_line.append((tk, sz, b, it, col))
                cur_w += tw

    if cur_line or not lines:
        lines.append(cur_line)
    return lines


def _render_text_frame(
    draw: ImageDraw.ImageDraw,
    tf,
    box: Tuple[float, float, float, float],
    default_color: Tuple[int, int, int] = (30, 41, 59),
) -> None:
    x0, y0, x1, y1 = box
    ml = _emu_to_px(tf.margin_left or 0, 914400 * 13.333, W_HI)
    mr = _emu_to_px(tf.margin_right or 0, 914400 * 13.333, W_HI)
    mt = _emu_to_px(tf.margin_top or 0, 914400 * 7.5, H_HI)
    mb = _emu_to_px(tf.margin_bottom or 0, 914400 * 7.5, H_HI)
    avail_w = max(x1 - x0 - ml - mr, 20.0)

    # First pass: wrap all paragraphs to measure total text height (for vertical anchoring)
    rendered_blocks = []
    total_h = 0.0
    pt_to_px = (H_HI / (7.5 * 72.0))  # exact 72 pt per inch -> pixels at H_HI

    for p in tf.paragraphs:
        raw_runs = []
        max_pt = 12.0
        for r in p.runs:
            if not r.text:
                continue
            pt = float(r.font.size.pt) if r.font.size else 12.0
            max_pt = max(max_pt, pt)
            sz_px = max(int(round(pt * pt_to_px)), 10)
            col = _rgb(r.font.color) or default_color
            raw_runs.append((r.text, sz_px, bool(r.font.bold), bool(r.font.italic), col))
        if not raw_runs:
            continue
        ls = float(p.line_spacing) if isinstance(p.line_spacing, (int, float)) else 1.15
        sa = float(p.space_after.pt) * pt_to_px if p.space_after else 0.0
        line_h = max_pt * pt_to_px * ls
        wrapped = _wrap_paragraph_runs(raw_runs, avail_w)
        rendered_blocks.append((p.alignment, wrapped, line_h, sa))
        total_h += len(wrapped) * line_h + sa

    if rendered_blocks:
        # Remove trailing space_after from total height
        total_h -= rendered_blocks[-1][3]

    avail_h = max(y1 - y0 - mt - mb, 10.0)
    if tf.vertical_anchor == MSO_ANCHOR.MIDDLE:
        cur_y = y0 + mt + max((avail_h - total_h) / 2.0, 0.0)
    elif tf.vertical_anchor == MSO_ANCHOR.BOTTOM:
        cur_y = y1 - mb - total_h
    else:
        cur_y = y0 + mt

    for align, wrapped, line_h, sa in rendered_blocks:
        for line_runs in wrapped:
            lw = _measure_runs(line_runs)
            if align == PP_ALIGN.CENTER:
                lx = x0 + ml + (avail_w - lw) / 2.0
            elif align == PP_ALIGN.RIGHT:
                lx = x1 - mr - lw
            else:
                lx = x0 + ml
            _draw_runs_line(draw, lx, cur_y, line_runs)
            cur_y += line_h
        cur_y += sa


def render_pptx_slide_to_pil(prs: Presentation, slide_idx: int) -> Image.Image:
    """Renders a single slide from python-pptx cleanly at 2x supersampling then downsamples to 1920x1080."""
    slide = prs.slides[slide_idx]
    sw, sh = prs.slide_width, prs.slide_height

    bg_col = _rgb(slide.background.fill.fore_color) if slide.background.fill.type is not None else (247, 249, 252)
    canvas = Image.new("RGBA", (W_HI, H_HI), (*bg_col, 255))
    draw = ImageDraw.Draw(canvas)

    for shape in slide.shapes:
        x0 = _emu_to_px(shape.left, sw, W_HI)
        y0 = _emu_to_px(shape.top, sh, H_HI)
        x1 = _emu_to_px(shape.left + shape.width, sw, W_HI)
        y1 = _emu_to_px(shape.top + shape.height, sh, H_HI)

        if shape.shape_type == MSO_SHAPE_TYPE.PICTURE:
            blob = shape.image.blob
            pic = Image.open(io.BytesIO(blob)).convert("RGBA")
            pw = max(int(round(x1 - x0)), 1)
            ph = max(int(round(y1 - y0)), 1)
            pic = pic.resize((pw, ph), Image.Resampling.LANCZOS)
            canvas.alpha_composite(pic, (int(round(x0)), int(round(y0))))
            continue

        if shape.has_table:
            tbl = shape.table
            col_ws = [_emu_to_px(c.width, sw, W_HI) for c in tbl.columns]
            # Scale column widths cleanly to exact shape width
            s_cw = sum(col_ws)
            if s_cw > 0:
                col_ws = [cw * ((x1 - x0) / s_cw) for cw in col_ws]
            row_hs = [_emu_to_px(r.height, sh, H_HI) for r in tbl.rows]
            s_rh = sum(row_hs)
            if s_rh > 0:
                row_hs = [rh * ((y1 - y0) / s_rh) for rh in row_hs]

            cy = y0
            for r_i, row in enumerate(tbl.rows):
                rh = row_hs[r_i]
                cx = x0
                for c_i, cell in enumerate(row.cells):
                    cw = col_ws[c_i]
                    c_bg = _rgb(cell.fill.fore_color) if cell.fill.type is not None else (255, 255, 255)
                    draw.rectangle([cx, cy, cx + cw, cy + rh], fill=(*c_bg, 255), outline=(213, 222, 232, 255), width=2)
                    pad = 8 * SCALE
                    _render_text_frame(draw, cell.text_frame, (cx + pad, cy + 4 * SCALE, cx + cw - pad, cy + rh - 4 * SCALE))
                    cx += cw
                cy += rh
            continue

        if shape.shape_type == MSO_SHAPE_TYPE.AUTO_SHAPE:
            fill_c = _rgb(shape.fill.fore_color) if shape.fill.type is not None else None
            line_c = _rgb(shape.line.color) if (shape.line and shape.line.fill.type is not None) else None
            lw = max(int(round((shape.line.width.pt if shape.line and shape.line.width else 1.0) * (H_HI / (7.5 * 72.0)))), 2) if line_c else 0
            is_round = "ROUNDED" in str(shape.auto_shape_type)
            if is_round:
                rad = min(int(min(x1 - x0, y1 - y0) * 0.08), 26 * SCALE)
                draw.rounded_rectangle(
                    [x0, y0, x1, y1],
                    radius=rad,
                    fill=(*fill_c, 255) if fill_c else None,
                    outline=(*line_c, 255) if line_c else None,
                    width=lw,
                )
            else:
                draw.rectangle(
                    [x0, y0, x1, y1],
                    fill=(*fill_c, 255) if fill_c else None,
                    outline=(*line_c, 255) if line_c else None,
                    width=lw,
                )
            if shape.has_text_frame and shape.text_frame.text.strip():
                _render_text_frame(draw, shape.text_frame, (x0, y0, x1, y1))
            continue

        if shape.has_text_frame:
            _render_text_frame(draw, shape.text_frame, (x0, y0, x1, y1))

    return canvas.convert("RGB").resize((W_OUT, H_OUT), Image.Resampling.LANCZOS)


def overlay_presenter_pip(slide_img: Image.Image) -> Image.Image:
    """Composites the framed studio portrait + nameplate cleanly into the bottom-right reserved PiP zone."""
    base = slide_img.convert("RGBA")
    pip_w, pip_h = 242, 270
    card_w, card_h = pip_w + 18, pip_h + 50
    px = W_OUT - card_w - 28   # x = 1632..1892 (right safe zone)
    py = H_OUT - card_h - 14   # y = 746..1066 (clears y=714 table bottom on Slide 4!)

    # Soft drop shadow
    shadow = Image.new("RGBA", (W_OUT, H_OUT), (0, 0, 0, 0))
    sdraw = ImageDraw.Draw(shadow)
    sdraw.rounded_rectangle([px + 5, py + 7, px + card_w + 5, py + card_h + 7], radius=22, fill=(11, 31, 58, 95))
    shadow = shadow.filter(ImageFilter.GaussianBlur(radius=9))
    base = Image.alpha_composite(base, shadow)

    # Sleek navy card backing + gold trim
    card = Image.new("RGBA", (card_w, card_h), (0, 0, 0, 0))
    cdraw = ImageDraw.Draw(card)
    cdraw.rounded_rectangle([0, 0, card_w - 1, card_h - 1], radius=20, fill=(11, 31, 58, 248), outline=(200, 157, 60, 255), width=3)

    # Paste framed studio portrait inside top of card
    por = Image.open(PORTRAIT_FRAMED).convert("RGBA").resize((pip_w, pip_h), Image.Resampling.LANCZOS)
    card.alpha_composite(por, (9, 8))

    # Crisp presenter nameplate + live speaking dot
    cdraw.ellipse([16, pip_h + 22, 26, pip_h + 32], fill=(46, 204, 113, 255))
    f_name = _get_font(15, bold=True)
    f_sub = _get_font(11, bold=False)
    cdraw.text((34, pip_h + 12), "Matthew Cheng", font=f_name, fill=(255, 255, 255, 255))
    cdraw.text((34, pip_h + 30), "CHENG Kam Fung • HKUST", font=f_sub, fill=(200, 157, 60, 255))

    base.alpha_composite(card, (px, py))
    return base.convert("RGB")


def render_all_frames(scripts: List[Dict[str, Any]]) -> List[str]:
    os.makedirs(FRAMES_DIR, exist_ok=True)
    prs = Presentation(PPTX_PATH)
    frame_paths: List[str] = []
    for idx, sc in enumerate(scripts):
        img = render_pptx_slide_to_pil(prs, idx)
        if sc.get("show_pip", True):
            img = overlay_presenter_pip(img)
        fp = os.path.join(FRAMES_DIR, f"slide_{idx + 1:02d}.png")
        img.save(fp, quality=95)
        frame_paths.append(fp)
    print(f"[FRAMES] Rendered {len(frame_paths)} HD 1920x1080 frames -> {FRAMES_DIR}")
    return frame_paths


# TED-Talk prosody profiles for Microsoft Azure Neural voice (en-US-AndrewMultilingualNeural):
# Warm, friendly, human conversational tone with expressive fast storytelling & deliberate slow punchlines.
TED_VOICE_DEFAULT = "en-US-AndrewMultilingualNeural"
PROSODY_PROFILES: Dict[str, Tuple[str, str]] = {
    "hook": ("+6%", "+2Hz"),       # Warm, energetic TED-Talk opening / rhetorical hook
    "story": ("+9%", "+1Hz"),      # Brisk, engaging storytelling momentum
    "explain": ("+2%", "+0Hz"),    # Natural, friendly conversational rhythm
    "slow": ("-8%", "-1Hz"),       # Intentional slowdown for critical numbers & contrasts
    "punchline": ("-12%", "-2Hz"), # Resonant, unhurried stage landing
}


async def _render_beat_mp3(text: str, out_mp3: str, voice: str, rate: str, pitch: str) -> None:
    comm = edge_tts.Communicate(text=text, voice=voice, rate=rate, pitch=pitch)
    await comm.save(out_mp3)


async def _render_all_beats_parallel(
    jobs: List[Tuple[str, str, str, str, str]],
    max_concurrency: int = 8,
) -> None:
    sem = asyncio.Semaphore(max_concurrency)

    async def _one(text: str, out_mp3: str, voice: str, rate: str, pitch: str) -> None:
        if os.path.exists(out_mp3) and os.path.getsize(out_mp3) > 1000:
            return
        async with sem:
            for attempt in range(4):
                try:
                    await _render_beat_mp3(text, out_mp3, voice=voice, rate=rate, pitch=pitch)
                    if os.path.exists(out_mp3) and os.path.getsize(out_mp3) > 1000:
                        return
                except Exception:
                    if attempt == 3:
                        raise
                    await asyncio.sleep(0.6 * (attempt + 1))

    await asyncio.gather(*(_one(*j) for j in jobs))


def _stitch_slide_beats(
    beat_files: List[Tuple[str, int]],
    out_wav: str,
) -> float:
    """Stitches a single slide's TED-Talk beats with intentional pauses + warm studio vocal EQ."""
    inputs: List[str] = []
    fc_parts: List[str] = []
    concat_labels: List[str] = []
    for i, (mp3_p, pause_ms) in enumerate(beat_files):
        inputs.extend(["-i", mp3_p])
        delay_clause = f"adelay={pause_ms}|{pause_ms}," if pause_ms > 0 else ""
        fc_parts.append(
            f"[{i}:a]silenceremove=start_periods=1:start_silence=0.04:start_threshold=-45dB,"
            f"areverse,silenceremove=start_periods=1:start_silence=0.05:start_threshold=-45dB,areverse,"
            f"{delay_clause}aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo[b{i}]"
        )
        concat_labels.append(f"[b{i}]")

    n_b = len(beat_files)
    master_chain = (
        f"{''.join(concat_labels)}concat=n={n_b}:v=0:a=1,"
        "apad=pad_dur=0.60,"
        "highpass=f=75,"
        "equalizer=f=220:t=q:w=1.2:g=1.5,"
        "equalizer=f=3200:t=q:w=1.5:g=1.2,"
        "acompressor=threshold=-20dB:ratio=2.2:attack=12:release=140,"
        "loudnorm=I=-16:TP=-1.5:LRA=9[aout]"
    )
    fc_parts.append(master_chain)
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error",
            *inputs,
            "-filter_complex", ";".join(fc_parts),
            "-map", "[aout]",
            "-ar", "48000", "-ac", "2", "-c:a", "pcm_s16le",
            out_wav,
        ],
        check=True,
    )
    dur_str = subprocess.check_output(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", out_wav],
        text=True,
    ).strip()
    return float(dur_str)


def synthesize_slide_audio(scripts: List[Dict[str, Any]], voice: str = TED_VOICE_DEFAULT) -> List[Tuple[str, float]]:
    """Synthesizes expressive TED-Talk 48kHz stereo WAV narration concurrently via AndrewMultilingualNeural."""
    os.makedirs(AUDIO_DIR, exist_ok=True)
    jobs: List[Tuple[str, str, str, str, str]] = []
    slide_beat_plans: List[Tuple[int, str, List[Tuple[str, int]]]] = []

    for sc in scripts:
        snum = sc["slide"]
        beat_dir = os.path.join(AUDIO_DIR, f"s{snum:02d}_beats")
        os.makedirs(beat_dir, exist_ok=True)
        beats = sc.get("beats") or [{"style": "explain", "pause_before_ms": 320, "text": sc["narration"]}]
        bf_list: List[Tuple[str, int]] = []
        for b_idx, beat in enumerate(beats):
            style = str(beat.get("style", "explain"))
            rate, pitch = PROSODY_PROFILES.get(style, ("+2%", "+0Hz"))
            pause_ms = int(beat.get("pause_before_ms", 220 if b_idx > 0 else 320))
            txt = str(beat["text"]).strip()
            if not txt:
                continue
            mp3_path = os.path.join(beat_dir, f"b{b_idx:02d}_{style}.mp3")
            jobs.append((txt, mp3_path, voice, rate, pitch))
            bf_list.append((mp3_path, pause_ms))
        slide_beat_plans.append((snum, sc["title"], bf_list))

    print(f"[TTS] Synthesizing {len(jobs)} TED-Talk neural beats concurrently ({voice}, fast/slow cadence)...")
    asyncio.run(_render_all_beats_parallel(jobs, max_concurrency=8))

    out_audio: List[Tuple[str, float]] = []
    for snum, stitle, bf_list in slide_beat_plans:
        norm_wav = os.path.join(AUDIO_DIR, f"slide_{snum:02d}.wav")
        dur = _stitch_slide_beats(bf_list, norm_wav)
        out_audio.append((norm_wav, dur))
        print(f"  [AUDIO] Slide {snum:02d} ({stitle:26s}): {dur:5.2f}s ({len(bf_list)} prosody beats)")
    return out_audio


def encode_presentation_video(frame_paths: List[str], audio_clips: List[Tuple[str, float]]) -> str:
    """Encodes per-slide segments with smooth crossfade transitions into HD 1080p H.264/AAC MP4."""
    seg_dir = os.path.join(PRES_DIR, "segments")
    os.makedirs(seg_dir, exist_ok=True)

    fade = 0.40
    # Build single ffmpeg filter_complex with smooth xfade video transitions & exact synchronized audio
    inputs: List[str] = []
    for fp, (awav, dur) in zip(frame_paths, audio_clips):
        inputs.extend(["-loop", "1", "-t", f"{dur:.3f}", "-i", fp])
        inputs.extend(["-i", awav])

    n = len(frame_paths)
    # Build per-slide normalized video & audio labels (even indices = video, odd = audio)
    v_filters: List[str] = []
    a_filters: List[str] = []
    for i in range(n):
        v_in = 2 * i
        a_in = 2 * i + 1
        # Add subtle fade-in on slide 1 and fade-out on last slide
        extra_v = ""
        if i == 0:
            extra_v += ",fade=t=in:st=0:d=0.45"
        if i == n - 1:
            end_st = max(audio_clips[i][1] - 0.55, 0.1)
            extra_v += f",fade=t=out:st={end_st:.3f}:d=0.55"
        v_filters.append(f"[{v_in}:v]fps=30,format=yuv420p,setsar=1{extra_v}[v{i}]")
        a_filters.append(f"[{a_in}:a]aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo[a{i}]")

    # Concatenate slides cleanly with crisp 0.35s fade-to-dark-navy transitions? Better: direct xfade on video
    # and matching acrossfade-free exact audio concatenation (pad video by fade overlap so audio NEVER overlaps!)
    # Even cleaner & 100% lip/slide-sync guaranteed: exact per-slide fade-in/out (0.20s) + concat filter!
    v_filters_clean = []
    for i in range(n):
        v_in = 2 * i
        dur = audio_clips[i][1]
        fi = 0.45 if i == 0 else 0.18
        fo = 0.55 if i == n - 1 else 0.18
        st_out = max(dur - fo, 0.1)
        v_filters_clean.append(
            f"[{v_in}:v]fps=30,format=yuv420p,setsar=1,fade=t=in:st=0:d={fi:.2f},fade=t=out:st={st_out:.3f}:d={fo:.2f}[v{i}]"
        )

    concat_in = "".join(f"[v{i}][a{i}]" for i in range(n))
    fc = ";".join(v_filters_clean + a_filters + [f"{concat_in}concat=n={n}:v=1:a=1[vout][aout]"])

    cmd = [
        "ffmpeg", "-y", "-v", "error",
        *inputs,
        "-filter_complex", fc,
        "-map", "[vout]", "-map", "[aout]",
        "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k", "-ar", "48000",
        "-movflags", "+faststart",
        VIDEO_OUT,
    ]
    print(f"[VIDEO] Encoding {n}-slide HD 1920x1080 MP4 -> {VIDEO_OUT} ...")
    subprocess.run(cmd, check=True)
    info = subprocess.check_output(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration,size:stream=codec_name,width,height,r_frame_rate", "-of", "json", VIDEO_OUT],
        text=True,
    )
    meta = json.loads(info)
    dur_tot = float(meta["format"]["duration"])
    size_mb = float(meta["format"]["size"]) / (1024 * 1024)
    print(f"[DONE VIDEO] {VIDEO_OUT} | Duration: {dur_tot/60:.2f} min ({dur_tot:.1f}s) | Size: {size_mb:.2f} MB")
    return VIDEO_OUT


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--frames-only", action="store_true", help="Render 12 HD PNG frames only for visual inspection.")
    args = parser.parse_args()

    with open(SCRIPTS_PATH, "r", encoding="utf-8") as fh:
        scripts = json.load(fh)

    frame_paths = render_all_frames(scripts)
    if args.frames_only:
        return
    audio_clips = synthesize_slide_audio(scripts)
    encode_presentation_video(frame_paths, audio_clips)


if __name__ == "__main__":
    main()
