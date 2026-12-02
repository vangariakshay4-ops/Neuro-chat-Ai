# NeuroChat AI

**NeuroChat AI** is an EEG-powered conversational AI system that processes real-time brain-signal data to dynamically adapt an AI tutor's instructional depth, tone, and pedagogical strategy to a learner's cognitive state.

Built on the signal processing and neuroadaptive tutoring methodology described in:
> Baradari et al. (2025) *"NeuroChat: A Neuroadaptive AI Chatbot for Customizing Learning Experiences"*, ACM CUI '25 / arXiv:2503.07599 (MIT Media Lab & Brown University).

---

## 📌 Project Overview

Traditional conversational AI chatbots operate in an open loop: they have no awareness of whether the user is engaged, overloaded, or zoning out. **NeuroChat AI** closes this loop using a **passive Brain-Computer Interface (pBCI)**:

```
Muse 2 Headset  ──>  /eeg/feed  ──>  EEGProcessor  ──>  Engagement Score (E_norm)
                                                                 │
Web Chat UI     ──>  injector.py (Proxy)  ──>  Prompt Injection  ──>  Ollama LLM (llama3.2)
```

1. **Signal Processing**: Continuously reads 4-channel EEG streams (AF7, AF8, TP9, TP10 at 256 Hz) from a consumer headband (Muse 2) or built-in spectral simulator.
2. **Engagement Metric**: Calculates Pope's engagement index $E = \frac{\beta}{\alpha + \theta}$ across 1-second epochs with overlapping 250 ms strides, smoothed over a 15-second sliding window.
3. **Personalized Normalization**: Normalizes scores against a two-phase personal calibration baseline ($E_{\min}$ from relaxation, $E_{\max}$ from cognitive tasks) into a clamped range $[0, 1]$.
4. **Silent Pedagogical Adaptation**: Translates cognitive engagement into tailored system prompts for local LLMs (via Ollama or OpenAI-compatible APIs). The user never sees raw brain metrics, keeping the interaction completely natural.

---

## ✨ Main Features

- **Real-Time EEG Processing**: Dual-stage filtering (1–30 Hz 4th-order Butterworth bandpass + 60 Hz IIR notch), FFT spectral periodogram, and multi-channel spatial averaging.
- **Pope Engagement Formulation**: Electrophysiological ratio tracking $\beta / (\alpha + \theta)$ to detect attention lapses versus intense focus.
- **Two-Phase Calibration Protocol**: Baseline acquisition protocol with $\pm 3\sigma$ statistical outlier rejection.
- **Three-Tier Adaptive Pedagogical Engine**:
  - **Low Engagement ($< 0.33$)**: Short, punchy sentences, vivid analogies, narrative storytelling, and single curiosity questions to hook attention.
  - **Medium Engagement ($0.33 - 0.66$)**: Balanced structured explanations with concrete real-world examples and follow-ups.
  - **High Engagement ($\ge 0.66$)**: In-depth technical explanations, multi-step structured breakdowns, precise terminology, and Socratic challenges.
- **Built-in Web Chat Interface**: Clean web chat served directly at `http://localhost:5000` with live engagement telemetry, cognitive load indicators, and prompt inspection.
- **Hardware-Free Simulation Mode**: Injects frequency-shaped band-limited noise to simulate low, medium, or high engagement states for testing without physical EEG hardware.
- **Transparent LLM Proxy**: Works seamlessly as a drop-in proxy between any frontend (Open WebUI, custom web clients) and Ollama/OpenAI API endpoints.

---

## 📁 Project Structure

| File | Description |
|---|---|
| `eeg_processor.py` | Complete signal processing pipeline: Butterworth/notch filtering, epoching, FFT spectral analysis, Pope engagement index calculation, sliding-window averagers, and calibration normalizer. |
| `injector.py` | Flask reverse-proxy middleware that intercepts chat completions, snapshots engagement, injects pedagogical prompts, serves the interactive Web Chat UI, and provides `/eeg/*` REST endpoints. |
| `test_eeg_processor.py` | Unit and integration test suite verifying filter attenuation, band power selectivity, sliding-window eviction, normalization edge cases, and multi-channel input. |
| `docker-compose.yml` | Multi-container Docker configuration orchestrating Ollama, the NeuroChat injector middleware, and Open WebUI. |
| `Dockerfile` | Container specification for packaging the Python middleware environment with system BLAS/SciPy dependencies. |
| `requirements.txt` | Python library dependencies (`flask`, `requests`, `numpy`, `scipy`). |
| `pyproject.toml` | Project metadata and Vercel Flask entrypoint (`injector:app`). |
| `.python-version` | Python version pin (`3.12`) for Vercel deployment. |
| `.env.example` | Sample environment variable template (`OLLAMA_URL`). |
| `.gitignore` | Project-specific Git ignore rules for Python virtual environments, caches, and local configurations. |
| `LICENSE` | MIT Open-Source License. |

---

## ⚙️ Configuration Requirements

### Environment Variables

| Variable | Local Default | Ollama Cloud / Vercel | Description |
|---|---|---|---|
| `OLLAMA_URL` | `http://localhost:11434` (`http://ollama:11434` in Docker) | `https://ollama.com` | Base URL of the Ollama server (`/v1/chat/completions` is appended automatically) |
| `OLLAMA_API_KEY` | *(not required locally)* | `<your-ollama-api-key>` | Bearer token read only from the server environment and sent as `Authorization: Bearer <OLLAMA_API_KEY>` |
| `OLLAMA_MODEL` | `llama3.2:1b` | `gpt-oss:20b-cloud` | Active chat model used by the backend and Web Chat UI |
| `PORT` | `5000` | *(managed by Vercel)* | Port for the local NeuroChat Flask server |

### System Requirements

- **Python**: Version 3.11 to 3.13
- **Ollama**: Either a local Ollama installation ([ollama.com](https://ollama.com)) with `llama3.2:1b`, or an **Ollama Cloud** account & API key with `gpt-oss:20b-cloud`
- **Docker** *(Optional)*: Docker Engine & Docker Compose (if deploying via containers)
- **EEG Hardware** *(Optional)*: Muse 2 headband with BLE streaming (e.g., via `muse-lsl`), or use the built-in simulator

---

## 🚀 Installation & Setup

### Option A: Local Ollama Setup (Local Development)

1. **Clone the repository:**
   ```bash
   git clone https://github.com/vangariakshay4-ops/Neuro-chat-Ai.git
   cd Neuro-chat-Ai
   ```

2. **Create and activate a virtual environment:**
   ```bash
   # Windows (PowerShell)
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1

   # Linux / macOS
   python3 -m venv .venv
   source .venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Pull and run the local model in Ollama:**
   ```bash
   ollama pull llama3.2:1b
   ollama serve
   ```

5. **Run NeuroChat locally:**
   By default (see `.env.example`), local development uses `OLLAMA_URL=http://localhost:11434` and `OLLAMA_MODEL=llama3.2:1b` (no `OLLAMA_API_KEY` required):
   ```bash
   python injector.py
   ```
   Open **http://localhost:5000** in your web browser.

---

### Option B: Docker Compose Setup

Run the entire local stack (Ollama + NeuroChat Middleware + Open WebUI) in isolated containers:

1. **Build and start services:**
   ```bash
   docker compose up --build
   ```

2. **Services will be available at:**
   - **NeuroChat Middleware & Web UI:** `http://localhost:5000`
   - **Open WebUI:** `http://localhost:3000`
   - **Ollama API:** `http://localhost:11434`

3. **Pull a model inside the Ollama container:**
   ```bash
   docker exec -it ollama ollama pull llama3.2
   ```

---

## Deploying to Vercel (with Ollama Cloud)

NeuroChat AI includes `pyproject.toml` (`[tool.vercel] entrypoint = "injector:app"`) and `.python-version` so Vercel can deploy the Flask application directly:

- **Serverless Runtime:** Vercel runs the Flask application (`injector.py`) as a Python serverless function.
- **External LLM Requirement:** **Ollama and Docker Compose do not run inside Vercel.** Vercel also **cannot** connect to Ollama running only on your laptop's `localhost` (`http://localhost:11434`). Use **Ollama Cloud** (`https://ollama.com`) for production inference.
- **Required Environment Variables:** Configure `OLLAMA_URL`, `OLLAMA_API_KEY`, and `OLLAMA_MODEL` in Vercel under **Settings → Environment Variables**.
- **Stateless Memory Behavior:** EEG calibration (`E_min`, `E_max`) and processor state are held in process memory and **may reset between serverless invocations** or cold starts.
- **Software Demonstration Mode:** Even without an Ollama backend or physical EEG headset, the web interface loads cleanly and the **EEG simulator** (`/eeg/simulate` and the Low/Medium/High buttons in the UI) works for software demonstrations.

### How to Configure Ollama Cloud in Vercel

1. Generate an API key in your Ollama Cloud account settings. **Never commit this key to GitHub or put it in code.**
2. Open your project (`neuro-chat-ai`) in the **Vercel Dashboard**.
3. Navigate to **Settings → Environment Variables** and add these three variables (for **Production**, and **Preview** if desired):
   - `OLLAMA_URL` = `https://ollama.com`
   - `OLLAMA_API_KEY` = `<your-ollama-cloud-api-key>` *(stored encrypted on Vercel only)*
   - `OLLAMA_MODEL` = `gpt-oss:20b-cloud`
4. Click **Save**.
5. Go to **Deployments** and click **Redeploy** on the latest deployment so the new environment variables take effect.

> **Testing Ollama Cloud Locally with Environment Variables Only:**
> ```powershell
> $env:OLLAMA_URL="https://ollama.com"
> $env:OLLAMA_API_KEY="<your-ollama-cloud-api-key>"
> $env:OLLAMA_MODEL="gpt-oss:20b-cloud"
> python injector.py
> ```

---

## 🧪 Running Tests

Verify the signal processing and engagement calculation pipeline by running the test suite:

```bash
python test_eeg_processor.py
```

Test coverage includes:
- ✅ Butterworth bandpass and notch filter attenuation (>10 dB attenuation at >30 Hz)
- ✅ Spectral power isolation ($\theta$, $\alpha$, $\beta$)
- ✅ Engagement index ordering ($E_\beta > E_\alpha$)
- ✅ Sliding-window eviction and averaging mechanics
- ✅ Calibration outlier rejection ($\pm 3\sigma$) and min-max normalization
- ✅ 4-channel spatial averaging (Muse 2 AF7, AF8, TP9, TP10)

---

## 📡 REST API Reference

| Endpoint | Method | Description |
|---|---|---|
| `/` | `GET` | Interactive Web Chat Interface with live EEG Inspector |
| `/health` | `GET` | System health check and current engagement snapshot |
| `/eeg/state` | `GET` | Current normalized EEG engagement metrics |
| `/eeg/feed` | `POST` | Ingest raw EEG samples (`{"samples": [[ch0, ch1, ...], ...]}`) |
| `/eeg/simulate` | `POST` | Simulate EEG data (`{"seconds": 30, "engagement_level": "high"}`) |
| `/eeg/calibrate/start` | `POST` | Begin calibration phase (`{"phase": "relax"}` or `{"phase": "task"}`) |
| `/eeg/calibrate/finish` | `POST` | Calculate personalized $E_{\min}$ and $E_{\max}$ bounds |
| `/eeg/reset` | `POST` | Reset session telemetry and calibration |
| `/v1/chat/completions` | `POST` | OpenAI-compatible chat endpoint with silent EEG adaptation |
| `/api/chat` | `POST` | Native Ollama chat endpoint with silent EEG adaptation |

---

## 📄 License

This project is licensed under the [MIT License](LICENSE).
The underlying neuroadaptive research and methodology belong to Baradari et al. (MIT Media Lab / Brown University).
