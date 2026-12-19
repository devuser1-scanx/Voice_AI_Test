# Voice agent test bot

A small browser test of the planned pipeline, adapted from the Pipecat turn-detection demo:

- **Turn-taking:** Silero VAD + Smart Turn v3 (both run locally, free)
- **Ears:** AssemblyAI streaming STT (`assemblyai-stt-3-7-realtime-agent`), with clinic keyterms
- **Brain:** Claude through the Anthropic API (`claude-haiku-5-5` by default)
- **Mouth:** AssemblyAI streaming TTS (`assemblyai-tts-1-1`)
- **UI:** Pipecat's built-in browser client over WebRTC

Exams, prices and open times are live from Acuity. No real patient details until BAAs are signed with every vendor.

## 1. Get the API keys

**AssemblyAI:** sign up at assemblyai.com, open the dashboard, copy your API key.

**Simplest brain: AssemblyAI LLM Gateway (one key for everything).** With `LLM_VIA=assemblyai` (the default in `.env.example`) the bot uses the same AssemblyAI key for the LLM too. Note: AssemblyAI's free credits cover STT and TTS but not the LLM Gateway, which is paid from your account balance (add a card / top up a few dollars). `LLM_MODEL` picks the model: `assemblyai-gemma-4-31b` (recommended by AssemblyAI for voice agents), `claude-haiku-5-5`, or `qwen3.5-4b-32k-fast`.

The two options below are only needed if you want Claude directly instead.

**Claude (Anthropic API):** a Claude Pro subscription does not include API access; the API is billed separately.
1. Go to https://console.anthropic.com and sign in or sign up (a separate account from claude.ai is fine).
2. Settings > Billing: add a card and buy a small amount of credit (USD 5 is plenty for testing).
3. Settings > API Keys > Create Key. Copy it once; it is not shown again.

**Or Claude through Google Cloud Vertex AI** (no Anthropic key; billed on your Google Cloud bill):
1. In the Google Cloud console, pick your project and make sure a billing account is linked.
2. Enable the Vertex AI API (search "Vertex AI API" in the top bar, click Enable).
3. Open Model Garden, choose the Partner tab, open Claude Haiku 5.5 and click Enable (accept the terms).
4. Install the gcloud CLI and run `gcloud auth application-default login` once.
5. In `.env`: `LLM_VIA=vertex`, `GOOGLE_CLOUD_PROJECT=<your project ID>`, and optionally `VERTEX_REGION` (default `global`; use a US region such as `us-east5` if Haiku 5.5 is offered there).

**Acuity Scheduling (live locations, exams, prices and open times):** in Acuity, open Integrations > API and copy the
User ID and API Key into `ACUITY_USER_ID` and `ACUITY_API_KEY` in `.env`. Set `ACUITY_TIMEZONE` to the clinic's
timezone (for example `America/New_York`). The bot is read-only: `acuity.py` allows six lookup calls and
refuses everything else, so it cannot book, change or cancel appointments.

## 2. Install (Python 3.11+)

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env             # then paste your key(s) into .env
```

## 3. Run

```bash
python bot.py
```

Open http://localhost:7860/client, allow the microphone, click Connect and talk.
Try the TTS test script, interrupt the bot mid-sentence, and pause mid-sentence to see Smart Turn wait.

The first run downloads the Silero and Smart Turn models, so it starts a little slower.

## 4. What to look at

- Logs print per-stage latency (`TTFB`) for STT, LLM and TTS, because metrics are on.
- `LLM_MODEL` in `.env` switches the model (for example `claude-haiku-5-5` on the gateway, or `claude-sonnet-5-5` via anthropic/vertex).
- `ASSEMBLYAI_TTS_VOICE` in `.env` tries another voice (an ID or slug such as `aai-jane`).
- `KEYTERMS` in `bot.py` lists words the STT should expect: add your exam names, locations and insurers.
- `stop_secs=0.2` (VAD) and Smart Turn together decide when you have finished speaking.

Tested: the files install and the server starts with Pipecat 1.19.0, and the browser page loads.
A full spoken conversation needs your real keys, so it has not been tried yet.
