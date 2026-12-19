# Voice agent test bot

A small browser test of the planned pipeline, adapted from the Pipecat turn-detection demo:

- **Turn-taking:** Silero VAD + Smart Turn v3 (both run locally, free)
- **Ears:** AssemblyAI streaming STT (`assemblyai-stt-3-7-realtime-agent`), with clinic keyterms
- **Brain:** Claude through the Anthropic API (`claude-haiku-5-5` by default)
- **Mouth:** AssemblyAI streaming TTS (`assemblyai-tts-1-1`)
- **UI:** Pipecat's built-in browser client over WebRTC

Use made-up data only. No real patient details until BAAs are signed with every vendor.

## 1. Get the API keys

**AssemblyAI:** sign up at assemblyai.com, open the dashboard, copy your API key.

**Claude (Anthropic API):** a Claude Pro subscription does not include API access; the API is billed separately.
1. Go to https://console.anthropic.com and sign in or sign up (a separate account from claude.ai is fine).
2. Settings > Billing: add a card and buy a small amount of credit (USD 5 is plenty for testing).
3. Settings > API Keys > Create Key. Copy it once; it is not shown again.

## 2. Install (Python 3.11+)

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env             # then paste both keys into .env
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
- `CLAUDE_MODEL` in `.env` switches the model (for example `claude-sonnet-5-5`).
- `ASSEMBLYAI_TTS_VOICE` in `.env` tries another voice (an ID or slug such as `aai-jane`).
- `KEYTERMS` in `bot.py` lists words the STT should expect: add your exam names, locations and insurers.
- `stop_secs=0.2` (VAD) and Smart Turn together decide when you have finished speaking.

Tested: the files install and the server starts with Pipecat 1.19.0, and the browser page loads.
A full spoken conversation needs your real keys, so it has not been tried yet.
