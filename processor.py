"""
processor.py — Text processing, translation, and audio generation module.

All text normalization, translation, TTS generation, and signal processing
logic lives here. app.py is a thin Streamlit UI layer that imports from this module.
"""

import re
import io

import numpy as np
from scipy.signal import butter, lfilter
from pydub import AudioSegment

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Translation model — update to the latest effective OpenAI model as needed.
TRANSLATION_MODEL = "gpt-4o"

SUPPORTED_LANGUAGES = [
    "Afrikaans", "Arabic", "Armenian", "Azerbaijani", "Belarusian",
    "Bengali", "Bosnian", "Bulgarian", "Catalan", "Chinese (Simplified)",
    "Chinese (Traditional)", "Croatian", "Czech", "Danish", "Dutch",
    "English", "Estonian", "Finnish", "French", "Galician",
    "German", "Greek", "Hebrew", "Hindi", "Hungarian",
    "Icelandic", "Indonesian", "Italian", "Japanese", "Kannada",
    "Kazakh", "Korean", "Latvian", "Lithuanian", "Macedonian",
    "Malay", "Marathi", "Maori", "Nepali", "Norwegian",
    "Persian", "Polish", "Portuguese", "Romanian", "Russian",
    "Serbian", "Slovak", "Slovenian", "Spanish", "Swahili",
    "Swedish", "Tagalog", "Tamil", "Thai", "Turkish",
    "Ukrainian", "Urdu", "Vietnamese", "Welsh",
]

# TTS model — gpt-4o-mini-tts supports the `instructions` parameter for
# controlling accent, emotion, intonation, tone, whispering, speed of speech, etc.
TTS_MODEL = "gpt-4o-mini-tts"

# Voices available for gpt-4o-mini-tts
VOICE_OPTIONS = [
    "Alloy", "Ash", "Ballad", "Coral", "Echo",
    "Fable", "Nova", "Onyx", "Sage", "Shimmer", "Verse",
]

# Preset speech instructions — users can also type their own.
SPEECH_STYLE_PRESETS = {
    "Default": "Speak naturally and clearly.",
    "Warm & Friendly": "Speak in a warm, friendly, and conversational tone.",
    "Excited & Energetic": "Speak with excitement, high energy, and enthusiasm.",
    "Calm & Soothing": "Speak calmly, gently, and soothingly, as if comforting someone.",
    "Serious & Professional": "Speak in a serious, professional, and authoritative tone.",
    "Whispering": "Speak in a soft whisper, very quietly and intimately.",
    "Sad & Reflective": "Speak sadly and reflectively, with a melancholic tone.",
    "Playful & Fun": "Speak playfully with a fun, lighthearted attitude.",
    "News Anchor": "Speak like a professional news anchor with clear enunciation and a neutral, informative tone.",
    "Storyteller": "Speak like a storyteller, with dramatic pauses, varied intonation, and engaging delivery.",
}

# Instruction appended for [emphasis] tagged segments
EMPHASIS_INSTRUCTION = (
    " For the following text, strongly emphasize and stress every word. "
    "Speak with heightened intensity, conviction, and weight on each syllable."
)


# ---------------------------------------------------------------------------
# Translation
# ---------------------------------------------------------------------------

def translate_text(client, text, target_language):
    """Translate text using OpenAI chat completions.

    Preserves all markup tags ([pause], [spell]...[/spell], etc.) and only
    translates the natural-language portions.
    """
    if not client or not target_language or target_language == "English":
        return text

    response = client.chat.completions.create(
        model=TRANSLATION_MODEL,
        messages=[
            {
                "role": "system",
                "content": (
                    f"You are a professional translator. Translate the following text to {target_language}. "
                    "Preserve any markup tags like [pause], [spell]...[/spell], "
                    "and [emphasis]...[/emphasis] exactly as they are. Only translate the natural language text."
                ),
            },
            {"role": "user", "content": text},
        ],
        temperature=0.3,
    )
    return response.choices[0].message.content


# ---------------------------------------------------------------------------
# Text Normalization
# ---------------------------------------------------------------------------

def normalize_text(text):
    """Normalize text for TTS synthesis.

    Processing order:
    1. [spell]...[/spell] tags → letter-by-letter with periods
    2. Email addresses → expanded (@ → at, . → dot)
    3. URLs → dots expanded to "dot"
    4. Phone numbers → digit-by-digit with pauses
    5. Times → natural spoken form (o'clock, etc.)
    6. Currency → expanded ($5.99 → five dollars and ninety-nine cents)
    7. Percentages → expanded (50% → fifty percent)
    8. Ordinals → expanded (1st → first, 2nd → second)
    9. Hashtags → expanded (#trending → hashtag trending)
    10. Acronyms (ALL-CAPS 2+ letters) → spaced letters

    [pause] tags are preserved for later processing.
    Periods are ONLY converted to "dot" inside email/URL contexts.
    """
    if not text:
        return text

    # 1. Process [spell]...[/spell] tags FIRST (before acronym detection)
    def spell_word(match):
        word = match.group(1).strip()
        return " ".join(f"{ch}." for ch in word if not ch.isspace())

    text = re.sub(r"\[spell\](.*?)\[/spell\]", spell_word, text, flags=re.IGNORECASE)

    # 2. Expand emails — . → dot ONLY within the email match
    # The domain must end with a letter (not a period) to avoid capturing
    # trailing sentence punctuation like "alex@example.com."
    email_pattern = r"([a-zA-Z0-9_.+-]+)@([a-zA-Z0-9-]+(?:\.[a-zA-Z0-9-]+)+)"

    def replace_email(match):
        local_part = match.group(1)
        domain_part = match.group(2).replace(".", " dot ")
        return f"{local_part} at {domain_part}"

    text = re.sub(email_pattern, replace_email, text)

    # 3. Expand URLs — . → dot ONLY within the URL match
    url_pattern = r"(https?://[^\s]+)"

    def replace_url(match):
        url = match.group(0)
        url = url.replace("https://", "H T T P S colon slash slash ")
        url = url.replace("http://", "H T T P colon slash slash ")
        url = url.replace(".", " dot ")
        url = url.replace("/", " slash ")
        return url

    text = re.sub(url_pattern, replace_url, text)

    # 4. Expand phone numbers — digit by digit with pauses
    # Matches: (555) 123-4567, 555-123-4567, 555.123.4567, +1-555-123-4567
    phone_pattern = r"(?:\+\d{1,2}[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}"

    def replace_phone(match):
        digits = re.sub(r"[^\d]", "", match.group(0))
        if len(digits) == 10:
            # Format as 3-3-4
            return (
                " ".join(digits[:3]) + " ... "
                + " ".join(digits[3:6]) + " ... "
                + " ".join(digits[6:])
            )
        elif len(digits) == 11:
            # Country code + 3-3-4
            return (
                digits[0] + " ... "
                + " ".join(digits[1:4]) + " ... "
                + " ".join(digits[4:7]) + " ... "
                + " ".join(digits[7:])
            )
        return " ".join(digits)

    text = re.sub(phone_pattern, replace_phone, text)

    # 5. Expand times — must come before general number processing
    # "3:00 PM" → "3 o'clock PM", "3:00" → "3 o'clock"
    # "3:30 PM" → "3 30 PM", "14:00" → "14 hundred hours"
    def replace_time(match):
        hour = match.group(1)
        minute = match.group(2)
        period = (match.group(3) or "").strip()

        if minute == "00":
            h = int(hour)
            if 13 <= h <= 23:
                return f"{_num_to_words(h)} hundred hours"
            spoken = f"{_num_to_words(h)} o'clock"
        else:
            spoken = f"{_num_to_words(int(hour))} {_num_to_words(int(minute))}"

        if period:
            spoken += " " + " ".join(period.upper())
        return spoken

    # Match 1:00, 12:30, 14:00, optionally followed by AM/PM
    text = re.sub(
        r"\b(\d{1,2}):(\d{2})(?:\s*(AM|PM|am|pm|a\.m\.|p\.m\.))?\b",
        replace_time,
        text,
    )

    # 6. Expand currency
    # $5 → "five dollars", $5.99 → "five dollars and ninety-nine cents"
    # €10 → "ten euros", £20 → "twenty pounds"
    currency_names = {"$": ("dollar", "cents"), "€": ("euro", "cents"), "£": ("pound", "pence")}

    def replace_currency(match):
        symbol = match.group(1)
        whole = int(match.group(2))
        frac = match.group(3)
        name, cent_name = currency_names.get(symbol, ("units", "cents"))
        plural = name + "s" if whole != 1 else name
        result = f"{_num_to_words(whole)} {plural}"
        if frac:
            cents = int(frac)
            if cents > 0:
                result += f" and {_num_to_words(cents)} {cent_name}"
        return result

    text = re.sub(r"([$€£])(\d+)(?:\.(\d{2}))?", replace_currency, text)

    # 7. Expand percentages — "50%" → "fifty percent"
    def replace_pct(match):
        num = match.group(1)
        if "." in num:
            parts = num.split(".")
            return f"{_num_to_words(int(parts[0]))} point {' '.join(parts[1])} percent"
        return f"{_num_to_words(int(num))} percent"

    text = re.sub(r"(\d+(?:\.\d+)?)%", replace_pct, text)

    # 8. Expand ordinals — "1st" → "first", "22nd" → "twenty-second"
    ordinal_pattern = r"\b(\d+)(st|nd|rd|th)\b"

    def replace_ordinal(match):
        num = int(match.group(1))
        return _num_to_ordinal(num)

    text = re.sub(ordinal_pattern, replace_ordinal, text)

    # 9. Expand hashtags — "#trending" → "hashtag trending"
    text = re.sub(r"#(\w+)", r"hashtag \1", text)

    # 10. Expand acronyms (2+ consecutive uppercase letters, optionally plural 's')
    acronym_pattern = r"\b([A-Z]{2,})(s)?\b"

    def replace_acronym(match):
        core = match.group(1)       # e.g. "URL"
        plural = match.group(2)     # e.g. "s" or None
        spaced = " ".join(list(core))
        if plural:
            spaced += " s"
        return spaced

    text = re.sub(acronym_pattern, replace_acronym, text)

    return text


# ---------------------------------------------------------------------------
# Number-to-Words Helpers
# ---------------------------------------------------------------------------

_ONES = [
    "", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
    "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen",
    "seventeen", "eighteen", "nineteen",
]
_TENS = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]

_ORDINALS_SPECIAL = {
    1: "first", 2: "second", 3: "third", 5: "fifth", 8: "eighth",
    9: "ninth", 12: "twelfth",
}


def _num_to_words(n):
    """Convert an integer (0–9999) to English words."""
    if n == 0:
        return "zero"
    if n < 0:
        return "negative " + _num_to_words(-n)

    parts = []
    if n >= 1000:
        parts.append(_ONES[n // 1000] + " thousand")
        n %= 1000
    if n >= 100:
        parts.append(_ONES[n // 100] + " hundred")
        n %= 100
    if n >= 20:
        word = _TENS[n // 10]
        remainder = n % 10
        if remainder:
            word += "-" + _ONES[remainder]
        parts.append(word)
    elif n > 0:
        parts.append(_ONES[n])

    return " ".join(parts)


def _num_to_ordinal(n):
    """Convert an integer to an English ordinal word."""
    if n in _ORDINALS_SPECIAL:
        return _ORDINALS_SPECIAL[n]

    if 11 <= n <= 19:
        return _num_to_words(n) + "th"

    last_digit = n % 10
    if last_digit in _ORDINALS_SPECIAL and n > 20:
        base = _num_to_words(n - last_digit).rstrip("-")
        return base + "-" + _ORDINALS_SPECIAL[last_digit]

    return _num_to_words(n) + "th"





# ---------------------------------------------------------------------------
# Inline Emphasis Parsing
# ---------------------------------------------------------------------------

def _split_emphasis_segments(text):
    """Split text into segments, separating [emphasis]...[/emphasis] tagged portions.

    Returns a list of (is_emphasis: bool, text_content: str) tuples.
    Example: "Hello [emphasis]important[/emphasis] world"
      → [(False, "Hello "), (True, "important"), (False, " world")]
    """
    pattern = r"\[emphasis\](.*?)\[/emphasis\]"
    segments = []
    last_end = 0

    for match in re.finditer(pattern, text, flags=re.IGNORECASE):
        if match.start() > last_end:
            segments.append((False, text[last_end:match.start()]))
        segments.append((True, match.group(1)))
        last_end = match.end()

    if last_end < len(text):
        segments.append((False, text[last_end:]))

    return segments if segments else [(False, text)]


# ---------------------------------------------------------------------------
# TTS Generation
# ---------------------------------------------------------------------------

def generate_tts_chunk(client, text_chunk, voice, speed, output_format, instructions=None):
    """Call the OpenAI TTS API for a single text chunk.

    Uses gpt-4o-mini-tts which supports the `instructions` parameter for
    controlling accent, emotion, intonation, tone, whispering, etc.
    """
    if not client or not text_chunk.strip():
        return None

    kwargs = {
        "model": TTS_MODEL,
        "voice": voice,
        "input": text_chunk,
        "speed": speed,
        "response_format": output_format,
    }
    if instructions:
        kwargs["instructions"] = instructions

    response = client.audio.speech.create(**kwargs)
    audio_data = io.BytesIO(response.content)
    return AudioSegment.from_file(audio_data, format=output_format)


# ---------------------------------------------------------------------------
# Signal Processing — Telephony Filters
# ---------------------------------------------------------------------------

def apply_telephony_filters(audio_segment):
    """Apply POTS-quality telephony processing.

    1. Convert to mono (1 channel)
    2. Resample to 8 kHz
    3. Bandpass filter 300 Hz – 3400 Hz
    4. Gain normalization
    """
    # 1. Mono
    mono = audio_segment.set_channels(1)

    # 2. Resample to 8 kHz
    mono = mono.set_frame_rate(8000)

    # 3. Bandpass filter
    samples = np.array(mono.get_array_of_samples(), dtype=np.float64)
    sample_rate = mono.frame_rate  # 8000

    nyq = 0.5 * sample_rate
    low = 300.0 / nyq
    high = min(3400.0 / nyq, 0.99)  # clamp below Nyquist
    b, a = butter(5, [low, high], btype="band")
    filtered = lfilter(b, a, samples)

    # Normalize to 16-bit range
    peak = np.max(np.abs(filtered))
    if peak > 0:
        filtered = np.int16(filtered / peak * 32767)
    else:
        filtered = np.int16(filtered)

    filtered_audio = AudioSegment(
        filtered.tobytes(),
        frame_rate=sample_rate,
        sample_width=2,  # 16-bit
        channels=1,
    )

    # 4. Gain normalization
    return filtered_audio.normalize()


# ---------------------------------------------------------------------------
# Full Pipeline
# ---------------------------------------------------------------------------

def process_and_generate(
    client,
    text,
    voice,
    speed,
    output_format,
    pause_duration_sec,
    enable_telephony,
    enable_translation,
    target_language,
    speech_instructions=None,
    progress_callback=None,
    status_callback=None,
):
    """Full text-to-speech pipeline.

    Steps: translate → normalize → chunk by [pause] →
           generate TTS per chunk (with speech instructions) → stitch →
           optionally apply telephony filters.

    progress_callback(fraction): called with 0.0–1.0 progress.
    status_callback(message): called with status strings.
    """
    # --- Translate ---
    if enable_translation and target_language and target_language != "English":
        if status_callback:
            status_callback(f"Translating to {target_language}...")
        text = translate_text(client, text, target_language)

    # --- Normalize ---
    normalized = normalize_text(text)

    # --- Chunk by [pause] ---
    chunks = re.split(r"\[pause\]", normalized, flags=re.IGNORECASE)
    silence = AudioSegment.silent(duration=int(pause_duration_sec * 1000))
    final_audio = AudioSegment.empty()
    total_chunks = len(chunks)

    for i, chunk in enumerate(chunks):
        chunk = chunk.strip()
        if chunk:
            if status_callback:
                status_callback(f"Generating audio for chunk {i + 1} of {total_chunks}...")

            # Split chunk into emphasis vs normal segments
            segments = _split_emphasis_segments(chunk)

            for is_emphasis, seg_text in segments:
                seg_text = seg_text.strip()
                if not seg_text:
                    continue

                # Build instructions — append emphasis instruction for tagged segments
                instr = speech_instructions or ""
                if is_emphasis:
                    instr = (instr + EMPHASIS_INSTRUCTION).strip()

                seg_audio = generate_tts_chunk(
                    client, seg_text, voice.lower(), speed, output_format,
                    instructions=instr if instr else None,
                )
                if seg_audio is None:
                    return None
                final_audio += seg_audio

        # Silence between pause-chunks (not after last)
        if i < total_chunks - 1:
            final_audio += silence

        if progress_callback:
            progress_callback((i + 1) / total_chunks)

    # --- Telephony ---
    if enable_telephony:
        if status_callback:
            status_callback("Applying telephony filters...")
        final_audio = apply_telephony_filters(final_audio)

    if status_callback:
        status_callback("Done!")

    return final_audio, normalized
