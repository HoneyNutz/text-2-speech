# TTS & Translation Studio

A Streamlit application that converts text to high-fidelity audio using OpenAI's `tts-1-hd` model, with built-in translation to 50+ languages, smart text markup, and optional telephony encoding.

## Features

- **Translation Engine** — Translate text to 50+ languages via OpenAI before synthesis.
- **Speaker Voices** — Alloy, Echo, Fable, Onyx, Nova, Shimmer.
- **Speed Control** — 0.5x to 2.0x speaking rate.
- **Smart Markup Toolbar** — Click buttons to insert tags directly into your text:
  - `[pause]` — silent break (configurable duration)
  - `[spell]...[/spell]` — letter-by-letter spelling
  - `[emphasis]...[/emphasis]` — emphasized, stressed speech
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
| `app.py` | Streamlit UI — sidebar, toolbar, audio player |
| `processor.py` | Text normalization, translation, TTS, telephony filters |
| `pyproject.toml` | `uv` dependency configuration |
| `Dockerfile` | Azure Web App for Containers deployment |
| `startup.sh` | Streamlit entrypoint on port 80 |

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
