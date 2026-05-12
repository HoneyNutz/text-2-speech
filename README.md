# TTS & Translation Studio

A Streamlit application that converts text to high-fidelity audio using OpenAI's **`gpt-4o-mini-tts`** model, with built-in translation (via **`gpt-4o`**) to 50+ languages, smart text markup, instruction-based speech styling, and optional telephony encoding.

## Models

| Purpose | Model | Notes |
|---|---|---|
| **Text-to-Speech** | `gpt-4o-mini-tts` | Supports the `instructions` parameter for controlling accent, emotion, intonation, tone, whispering, and more. |
| **Translation** | `gpt-4o` | Used via chat completions with `temperature=0.3` for high-quality, deterministic translations. Preserves all markup tags during translation. |

## Features

- **Speech Style Control** — Natural language instructions for the TTS model. Choose from 10 built-in presets (Default, Warm & Friendly, News Anchor, Storyteller, etc.) or write your own custom instructions for precise voice control.
- **Translation Engine** — Translate text to 50+ languages via `gpt-4o` before synthesis, with markup tag preservation.
- **Speaker Voices** — 11 voices: Alloy, Ash, Ballad, Coral, Echo, Fable, Nova, Onyx, Sage, Shimmer, Verse.
- **Speed Control** — 0.25x to 4.0x speaking rate.
- **Smart Markup Toolbar** — Click buttons to insert tags directly into your text:
  - `[pause]` — silent break (configurable duration, 0.1–5.0 seconds)
  - `[spell]...[/spell]` — letter-by-letter spelling
  - `[emphasis]...[/emphasis]` — emphasized, stressed speech (appends emphasis instructions to the TTS model)
- **Automatic Text Normalization**:
  - Emails: `user@example.com` → *user at example dot com*
  - URLs: dots expanded to "dot" (only in URL context)
  - Acronyms: `NASA` → *N A S A*
  - Times: `3:00 PM` → *three o'clock P M*
  - Currency: `$5.99` → *five dollars and ninety-nine cents*
  - Percentages: `50%` → *fifty percent*
  - Ordinals: `1st` → *first*, `22nd` → *twenty-second*
  - Phone numbers: `(555) 123-4567` → digit-by-digit with pauses
  - Hashtags: `#AI` → *hashtag AI*
- **Telephony Mode** — 8 kHz mono resampling + 300–3400 Hz bandpass filter (POTS quality).
- **Output** — Download as MP3 or WAV.

## Architecture

| File | Purpose |
|---|---|
| `app.py` | Streamlit UI — sidebar controls, markup toolbar, audio player & download |
| `processor.py` | Text normalization, translation (`gpt-4o`), TTS generation (`gpt-4o-mini-tts`), telephony filters |
| `pyproject.toml` | `uv` dependency configuration |
| `Dockerfile` | Azure Web App for Containers deployment |
| `startup.sh` | Streamlit entrypoint on port 80 |

### Pipeline

```
Input Text → [Translate (gpt-4o)] → Normalize → Chunk by [pause]
  → Split [emphasis] segments → Generate TTS per segment (gpt-4o-mini-tts)
  → Stitch audio → [Telephony filters] → Output (MP3/WAV)
```

## Local Development

### Prerequisites
- Python 3.13
- `uv` package manager
- `ffmpeg` (`brew install ffmpeg` on macOS)

### Setup

```bash
# Clone and enter the project
cd text-2-speech

# Install dependencies
uv sync

# Create your .env file
cp .env.example .env
# Edit .env and add your OpenAI API key

# Run the app
uv run streamlit run app.py
```

Open http://localhost:8501 in your browser.

## Azure Deployment

1. **Build the Docker image:**
   ```bash
   docker build -t your-registry.azurecr.io/tts-studio:latest .
   ```

2. **Push to Azure Container Registry:**
   ```bash
   docker push your-registry.azurecr.io/tts-studio:latest
   ```

3. **Create Azure Web App:**
   - Publish: **Docker Container**
   - OS: **Linux**
   - Point container settings to your pushed image.

4. **Configure environment:**
   - Add `OPENAI_API_KEY` in Application settings.

The container exposes port 80 and runs Streamlit automatically via `startup.sh`.
