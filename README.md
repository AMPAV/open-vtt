# AMPAV fork additions

The AMPAV fork preserves the original Gemini API-key workflow and adds a
Vertex AI workflow authenticated with Google Application Default Credentials
(ADC). Both workflows use `gemini-3.1-pro-preview` by default.

### Deploy on a server

1. Install FFmpeg and create an isolated Python environment:

   ```bash
   sudo apt-get update
   sudo apt-get install -y ffmpeg python3-venv
   git clone https://github.com/AMPAV/open-vtt.git
   cd open-vtt
   python3 -m venv .venv
   .venv/bin/pip install -r requirements.txt
   ```

2. Configure the Vertex/ADC backend:

   ```bash
   export OPEN_VTT_GEMINI_BACKEND=vertex
   export GOOGLE_CLOUD_PROJECT=YOUR_PROJECT_ID
   export GOOGLE_CLOUD_LOCATION=global
   export OPEN_VTT_GCS_BUCKET=YOUR_STAGING_BUCKET
   export OPEN_VTT_GCS_PREFIX=open-vtt/staging
   ```

   On Google Cloud compute, prefer an attached service account. Elsewhere,
   create user ADC as the same operating-system user that runs open-vtt:

   ```bash
   gcloud auth application-default login --no-launch-browser
   ```

   If the team provides an impersonatable service account, use short-lived
   impersonated ADC instead of downloading a service-account JSON key:

   ```bash
   gcloud auth application-default login \
     --impersonate-service-account=open-vtt-runner@YOUR_PROJECT_ID.iam.gserviceaccount.com \
     --no-launch-browser
   ```

   The ADC principal needs permission to call Vertex AI and create, read, and
   delete objects in the staging bucket. `roles/aiplatform.user` on the project
   and `roles/storage.objectUser` on the bucket provide the usual required
   permissions. The user or group performing impersonation also needs
   `roles/iam.serviceAccountTokenCreator` on the service account. The Vertex AI
   and Cloud Storage APIs must be enabled. Store environment settings in the
   server's service configuration rather than committing deployment-specific
   values or credentials.

3. Verify the deployment and start the player:

   ```bash
   .venv/bin/python open-vtt.py --check
   .venv/bin/python open-vtt.py --serve --port 8000
   ```

   The built-in player server binds to `127.0.0.1` by default. For individual
   remote testing, keep the loopback default and create an SSH tunnel:

   ```bash
   ssh -L 8000:127.0.0.1:8000 USER@SERVER
   ```

   Then open `http://127.0.0.1:8000`.

   For temporary shared testing on a trusted network, configure a dedicated
   Basic Auth credential and bind explicitly to a network interface:

   ```bash
   export OPEN_VTT_BASIC_AUTH_USERNAME=YOUR_TEST_USERNAME
   export OPEN_VTT_BASIC_AUTH_PASSWORD=YOUR_TEST_PASSWORD
   .venv/bin/python open-vtt.py --serve --host 0.0.0.0 --port 8000
   ```

   The browser displays its native login prompt; the player UI does not change.
   Open-VTT refuses a non-loopback bind unless both credentials are configured.
   Basic Auth does not encrypt HTTP traffic, so use a dedicated, non-reused
   credential only on a trusted network. For broader or production access, use
   an authenticated TLS reverse proxy instead.

   The first file without embedded subtitles downloads Whisper's approximately
   139 MB `base` model into the service user's cache. The server therefore
   needs outbound access and a writable cache directory for that first run.

   A successful impersonated ADC login validates token creation only. Run both
   `--check` and a conversion to confirm that the service account can call
   Vertex AI and use the staging bucket.

If a Gemini API key becomes available, set `GEMINI_API_KEY` and use
`OPEN_VTT_GEMINI_BACKEND=developer`. That path uses the original Gemini Files
API and does not require a GCS staging bucket. With backend `auto`, an API key
is preferred when present; otherwise open-vtt uses Vertex AI with ADC.

### Use local files in the player

Set `cloud-bucket.local` to `true` in `config.json` and set
`cloud-bucket.localPath` to `media/test` to use the `test` subfolder under the
server's media directory. Open-VTT looks for `media` beside the checkout first,
then inside it. Restart the player after changing its configuration.

The dropdowns list recognized audio, video, and VTT files directly in the
selected folder. Playback depends on the browser's format and codec support.
Refresh the player after adding or removing a file. Everyone with player
access can open the listed files. Cloud mode uses its configured file lists.

### Test large media

Set the Vertex/ADC environment variables above and run:

```bash
.venv/bin/python open-vtt.py --convert /path/to/test-video.mp4
```

Use a 20–400 MB file to exercise GCS staging without FFmpeg downsampling. Use a
file over 400 MB to also exercise the original FFmpeg downsampling cascade.
The run should report the `vertex` backend, a temporary `gs://` staging URI,
and successful deletion of that temporary object. The generated baseline VTT,
full Gemini response log, and enhanced VTT are written beside the input media.
Do not remove the input until those outputs have been reviewed.

GCS avoids the inline request-size limit, but model limits still apply. Gemini
3.1 Pro currently supports approximately 45 minutes of video with audio or one
hour without audio. The tool deletes only the GCS object it creates; the local
input is never deleted.

---

_The original upstream README begins below and is retained for reference. The
AMPAV fork instructions above supersede its authentication, model, and
installation details._

# 🔆 open-vtt: AI-generated Extended Audio Descriptions

_This project is archived / unsupported. For support with visual intelligence, see https://relantic.com_

**open-vtt** is a robust AI-powered pipeline for generating **Extended Audio Descriptions (Extended AD)**, addressing a critical requirement for the upcoming regulatory and compliance targets for accessibility.

It uses ffmpeg, Gemini, and Whisper to generate high-quality, accessible extended AD WebVTT subtitles that capture visual and semantic context.

Once generated, the enhanced VTT files can be used with the built-in player or with any other player that supports WebVTT subtitles.

_🍌-generated Overview Diagram_

<img height="300" alt="image" src="https://github.com/user-attachments/assets/f333e38d-0c06-4ed2-a097-2d7c4a92bc65" />


## 🎯 Why open-vtt?

Standard AI captioning tools often fail to meet professional accessibility guidelines for Extended Audio Descriptions (Extended AD):
- They ignore **visual context** (generating only dialogue).
- They lack **spatial awareness or orientation** ("Who is speaking? Where are they?").
- They hallucinate timestamps or drift over long videos.
- They do not differentiate between **curatorial context** (educational notes) and **visual description** (what is happening).

---
## Demo link & Player Screenshot ([try demo here](https://arnabdotorg.github.io/open-vtt/player.html))

<img height="300" alt="image" src="https://github.com/user-attachments/assets/15a36624-5e1f-4cce-ac70-2c873a5af92e" />

---

## 🏗 Architecture & Nuances

This tool is designed to work around the limitations of modern LLMs while maximizing their reasoning potential.

### 1. 🧠 Intelligent Pipeline with Gemini Pro
We use Gemini Pro for its multimodal capabilities, but we don't trust it blindly.
- **Two-Pass Generation**: The prompt forces a "Chronological Event Log" pass first to stabilize the model's understanding of time, followed by the rigorous VTT generation pass.
- **Grounding**: Uses Google Search to verify proper nouns, historical facts, and spelling (e.g., ensuring "Elijah Pierce" is spelled correctly based on context).
- **Reasoning over Narratives**: The prompt instructs the model to reason frame-by-frame, ensuring that descriptions fill the *gaps* in dialogue without colliding with speech.

### 2. 🗂️ Handling File Limits
Gemini API often has a file size limit for video uploads. `open-vtt` handles this automatically:
- **Smart Downsampling**: If your video is greater than a limit, it triggers an `ffmpeg` cascade.
- **Resolution Preservation**: It tries reducing both resolution and frame rate until it is allowed by the file size budget.

### 3. 🗣️ Robust Transcription Fallback
A VTT file needs a "Canonical Timeline" to be accurate.
- **Extraction**: First, it checks for embedded subtitles (e.g., `mov_text`).
- **Whisper Fallback**: If no subtitles exist, it calls **OpenAI Whisper** locally.
  - On Apple Silicon, it uses `mlx-whisper` for 10x faster inference.
  - On other platforms, it falls back to standard `whisper`.

### 4. 🦾 W3C & WCAG Compliance
The output generates a structured document using standard WebVTT semantic tags:
- **`<v Description>`**: Visual descriptions for the blind (mapped to TTS).
- **`<v Speaker>`**: Speaker identification for the deaf.
- **`<v Curatorial>`**: Special extended notes for researchers (pauses the player).
- **`[Sound Effects]`**: DCMP-style bracketed cues for non-speech audio.

### 5. 😶‍🌫️ Hallucinations and Errors
LLMs make mistakes. We reduce these by using native subtitles if available, grounding the output using Web Search, and using a two-phase reasoning process. Since human transcriptions also have errors, these techniques can be adapted to human transcription as well. The goal for this tool is not to produce gold-standard descriptions, but to provide a path to feasibility when **no reasonable alternative exists**. We recommend using this tool as a starting point, and then manually editing the output to improve accuracy.

---

## 🚀 Usage

### Prerequisites
- Python 3.9+
- `ffmpeg` installed and on your PATH
- A Gemini API Key

### Installation

1. Copy the secrets template:
   ```bash
   cp secrets.example.json secrets.json
   ```
2. Add your API key to `secrets.json`.

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   # For Mac users with Apple Silicon (High Performance):
   pip install mlx-whisper
   ```

### Conversion Mode

Convert a video to a fully accessible VTT file:

```bash
python open-vtt.py --convert video.mp4
```

This will:
1. Extract or Transcribe audio.
2. Downsample video if needed (>400MB).
3. Send to Gemini for grounding and enhancement.
4. Save `{video}.log` (full reasoning) and `{video}.vtt` (final file).

### Player Mode

Serve a local player to test your VTT files with specialized features (TTS, overlays, auto-scroll):

```bash
python open-vtt.py --serve
```

Then open `http://127.0.0.1:8000`. The AMPAV fork binds the built-in server to
the loopback interface by default; see the server deployment guidance above for
remote or shared access.

---

## ⚙️ Configuration

Tweak the model behavior in `config.json`:

```json
{
    "gemini": {
        "model": "gemini-3-pro-preview",
        "temperature": 0.7,
        "thinking": "high",   // "high" | "low"
        "grounding": {
            "enabled": true,
            "source": "google_search"
        }
    }
}
```

---

## 🧪 Testing

### Python Tests
```bash
python open-vtt.py --test
```

Tests `to_vtt_time()`, VTT extraction, config loading, and path handling.

### JavaScript Tests
Open the player in a browser and run in console:
```javascript
OpenVTTTests.runAll()
```

Tests VTT parsing, voice type detection, and time utilities.

---

## 📜 Standards Reference

- **W3C WebVTT**: The Web Video Text Tracks Format standard for VTT files.
- **WCAG 2.2**: Success Criterion 1.2.7 (Extended Audio Description).
- **ADC Guidelines**: Audio Description Coalition standards for present-tense, neutral observation.
- **DCMP**: Described and Captioned Media Program guidelines for sound effects.
