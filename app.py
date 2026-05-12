"""
app.py — Streamlit UI for the TTS & Translation tool.

This is a thin presentation layer. All text processing and audio logic
lives in processor.py.
"""

import io
import os
import time

import streamlit as st
from openai import OpenAI
from dotenv import load_dotenv

from processor import (
    SUPPORTED_LANGUAGES,
    VOICE_OPTIONS,
    SPEECH_STYLE_PRESETS,
    normalize_text,
    process_and_generate,
)

# ---------------------------------------------------------------------------
# Bootstrap
# ---------------------------------------------------------------------------
load_dotenv()

st.set_page_config(
    page_title="TTS & Translation Studio",
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- API Key ---
api_key = os.getenv("OPENAI_API_KEY")
try:
    if "OPENAI_API_KEY" in st.secrets:
        api_key = st.secrets["OPENAI_API_KEY"]
except Exception:
    pass

if not api_key:
    st.warning("⚠️ Please set `OPENAI_API_KEY` in your `.env` file or Streamlit secrets.")

client = OpenAI(api_key=api_key) if api_key else None

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
st.sidebar.header("🎤 Voice Settings")

speaker_voice = st.sidebar.selectbox(
    "Speaker Voice",
    VOICE_OPTIONS,
    help="Each voice has a distinct tone and character.",
)

speed = st.sidebar.slider(
    "Speed",
    min_value=0.25,
    max_value=4.0,
    value=1.0,
    step=0.05,
)

st.sidebar.markdown("---")
st.sidebar.header("🎭 Speech Style")

style_preset = st.sidebar.selectbox(
    "Style Preset",
    list(SPEECH_STYLE_PRESETS.keys()),
    help="Select a preset or customize below.",
)

speech_instructions = st.sidebar.text_area(
    "Custom Instructions",
    value=SPEECH_STYLE_PRESETS[style_preset],
    height=100,
    help=(
        "Natural language instructions for the voice. Controls accent, "
        "emotion, intonation, tone, whispering, and more. "
        "Edit freely or pick a preset above."
    ),
)
st.sidebar.header("🌍 Translation")

enable_translation = st.sidebar.toggle("Enable Translation", value=False)

target_language = None
if enable_translation:
    target_language = st.sidebar.selectbox(
        "Target Language",
        SUPPORTED_LANGUAGES,
        index=SUPPORTED_LANGUAGES.index("Spanish"),
    )

st.sidebar.markdown("---")
st.sidebar.header("📦 Output & Encoding")

output_format = st.sidebar.selectbox("Output Format", ("mp3", "wav"))

enable_telephony = st.sidebar.checkbox(
    "Telephony Mode (8 kHz Mono, 300–3400 Hz)",
    value=False,
    help="Applies POTS-quality filters: mono, 8 kHz resampling, bandpass 300–3400 Hz.",
)

pause_duration = st.sidebar.slider(
    "[pause] Duration (seconds)",
    min_value=0.1,
    max_value=5.0,
    value=1.0,
    step=0.1,
)

# ---------------------------------------------------------------------------
# Sidebar — Markup Reference
# ---------------------------------------------------------------------------
st.sidebar.markdown("---")
with st.sidebar.expander("📖 Markup Reference"):
    st.markdown(
        """
| Tag | Effect |
|---|---|
| `[pause]` | Insert a silent break |
| `[spell]...[/spell]` | Spell out letter-by-letter |
| `[emphasis]...[/emphasis]` | Emphasized, stressed speech |

**Automatic expansions:**
- Emails: `user@example.com` → *user at example dot com*
- URLs: `https://example.com` → expanded with "dot"
- Acronyms: `NASA` → *N A S A*
- Times: `3:00 PM` → *three o'clock P M*
- Currency: `$5.99` → *five dollars and ninety-nine cents*
- Percentages: `50%` → *fifty percent*
- Ordinals: `1st` → *first*, `22nd` → *twenty-second*
- Phone: `(555) 123-4567` → digit-by-digit
- Hashtags: `#AI` → *hashtag AI*
"""
    )

# ---------------------------------------------------------------------------
# Main Area
# ---------------------------------------------------------------------------
st.title("🎙️ TTS & Translation Studio")
st.markdown(
    "Convert text to high-fidelity audio with smart markup, "
    "translation to 50+ languages, and optional telephony encoding."
)

# --- Text Input with Session State ---
if "text_widget" not in st.session_state:
    st.session_state.text_widget = ""


def _insert_tag(tag: str):
    """Append a markup tag to the current text content."""
    st.session_state.text_widget += f" {tag}"


text_input = st.text_area(
    "Text Input",
    height=250,
    key="text_widget",
    placeholder=(
        "Enter text here. Use the toolbar below to insert markup tags.\n"
        "Example: Hello! [pause] My name is [spell]Jane[/spell] and am a Data Scientist."
    ),
)

# --- Markup Toolbar ---
st.markdown("##### ✏️ Markup Toolbar")
toolbar_cols = st.columns(3)

with toolbar_cols[0]:
    st.button(
        "⏸️ Pause",
        on_click=_insert_tag,
        args=("[pause]",),
        use_container_width=True,
        help="Insert a [pause] tag for a silent break.",
    )

with toolbar_cols[1]:
    st.button(
        "🔤 Spell",
        on_click=_insert_tag,
        args=("[spell][/spell]",),
        use_container_width=True,
        help="Insert [spell]...[/spell] tags. Type your word between them.",
    )

with toolbar_cols[2]:
    st.button(
        "❗ Emphasis",
        on_click=_insert_tag,
        args=("[emphasis][/emphasis]",),
        use_container_width=True,
        help="Insert [emphasis]...[/emphasis] tags. Words inside will be spoken with strong emphasis.",
    )

# --- Normalized Preview ---
if text_input.strip():
    with st.expander("🔍 Preview Normalized Text", expanded=False):
        preview = normalize_text(text_input)
        st.code(preview, language=None)

# ---------------------------------------------------------------------------
# Generate Audio
# ---------------------------------------------------------------------------
if st.button("🎧 Generate Audio", type="primary", use_container_width=True):
    if not text_input.strip():
        st.warning("Please enter some text to synthesize.")
    elif not client:
        st.error("OpenAI API Key is missing. Please configure it in your `.env` file.")
    else:
        progress_bar = st.progress(0)
        status_text = st.empty()

        result = process_and_generate(
            client=client,
            text=text_input,
            voice=speaker_voice,
            speed=speed,
            output_format=output_format,
            pause_duration_sec=pause_duration,
            enable_telephony=enable_telephony,
            enable_translation=enable_translation,
            target_language=target_language,
            speech_instructions=speech_instructions,
            progress_callback=lambda p: progress_bar.progress(p),
            status_callback=lambda s: status_text.text(s),
        )

        progress_bar.empty()
        status_text.empty()

        if result is None:
            st.error("Failed to generate audio. Please check your API key and try again.")
        else:
            final_audio, normalized_text = result

            # Export to bytes
            buf = io.BytesIO()
            final_audio.export(buf, format=output_format)
            audio_bytes = buf.getvalue()

            st.audio(audio_bytes, format=f"audio/{output_format}")

            st.download_button(
                label="⬇️ Download Audio File",
                data=audio_bytes,
                file_name=f"tts_output_{int(time.time())}.{output_format}",
                mime=f"audio/{output_format}",
                type="primary",
            )
