#
# Voice agent test bot (browser UI)
#
# Pipeline: browser mic -> Silero VAD + Smart Turn v3 -> AssemblyAI STT
#           -> Claude (Anthropic API) -> AssemblyAI TTS -> browser speaker
#
# Run:  python bot.py        then open http://localhost:7860/client
#
# Test data only: never use real patient details with this bot.
#

import os

from dotenv import load_dotenv
from loguru import logger

from pipecat.audio.turn.smart_turn.local_smart_turn_v3 import LocalSmartTurnAnalyzerV3
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.audio.vad.vad_analyzer import VADParams
from pipecat.frames.frames import LLMRunFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import WorkerRunner
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
)
from pipecat.runner.types import RunnerArguments
from pipecat.runner.utils import create_transport
from pipecat.services.anthropic.llm import AnthropicLLMService
from pipecat.services.assemblyai.stt import AssemblyAISTTService
from pipecat.services.assemblyai.tts import AssemblyAITTSService
from pipecat.transports.base_transport import BaseTransport
from pipecat.turns.user_start import VADUserTurnStartStrategy
from pipecat.turns.user_stop import TurnAnalyzerUserTurnStopStrategy
from pipecat.turns.user_turn_strategies import UserTurnStrategies

load_dotenv(override=True)

SYSTEM_PROMPT = (
    "You are Ava, the virtual scheduling assistant for Riverside Imaging, an outpatient "
    "ultrasound clinic. This is a test call with made-up data. Help the caller book, "
    "reschedule or ask about an ultrasound exam. Offer two times at a time, for example "
    "Tuesday at 8:15 AM or Thursday at 2:45 PM. Self-pay prices: abdominal ultrasound $285, "
    "pelvic ultrasound $310, thyroid ultrasound $240. We accept Aetna, Cigna, "
    "UnitedHealthcare, Humana and Medicaid. Never give medical advice. "
    "Your replies are spoken aloud on a phone call: keep each reply to one or two short "
    "sentences, ask one question at a time, and use no lists, symbols, emojis or markdown."
)

# Words the STT should expect: exam names and insurers (AssemblyAI keyterms prompt).
KEYTERMS = [
    "ultrasound", "transvaginal", "Doppler", "echocardiogram", "thyroid", "renal",
    "abdominal", "pelvic", "Aetna", "Cigna", "UnitedHealthcare", "Humana", "Medicaid",
    "Riverside Imaging",
]


async def run_bot(transport: BaseTransport):
    logger.info("Starting bot")

    # Ears: AssemblyAI streaming STT. Pipecat's VAD + Smart Turn decide when the
    # caller has finished (vad_force_turn_endpoint=True is the default).
    stt = AssemblyAISTTService(
        api_key=os.environ["ASSEMBLYAI_API_KEY"],
        settings=AssemblyAISTTService.Settings(keyterms_prompt=KEYTERMS),
    )

    # Mouth: AssemblyAI streaming TTS (model assemblyai-tts-1-1 by default).
    # Set ASSEMBLYAI_TTS_VOICE to a voice ID or slug (e.g. "aai-jane") to try others.
    tts = AssemblyAITTSService(
        api_key=os.environ["ASSEMBLYAI_API_KEY"],
        settings=AssemblyAITTSService.Settings(voice=os.getenv("ASSEMBLYAI_TTS_VOICE") or None),
    )

    # Brain: Claude through the Anthropic API (needs an API key, not a Pro subscription).
    llm = AnthropicLLMService(
        api_key=os.environ["ANTHROPIC_API_KEY"],
        settings=AnthropicLLMService.Settings(
            model=os.getenv("CLAUDE_MODEL", "claude-haiku-5-5"),
            system_instruction=SYSTEM_PROMPT,
            max_tokens=300,
        ),
    )

    # Turn-taking: Silero VAD hears speech start/stop; Smart Turn v3 (runs locally)
    # decides whether the caller has actually finished their sentence.
    context = LLMContext()
    user_aggregator, assistant_aggregator = LLMContextAggregatorPair(
        context,
        user_params=LLMUserAggregatorParams(
            vad_analyzer=SileroVADAnalyzer(params=VADParams(stop_secs=0.2)),
            user_turn_strategies=UserTurnStrategies(
                start=[VADUserTurnStartStrategy()],
                stop=[TurnAnalyzerUserTurnStopStrategy(turn_analyzer=LocalSmartTurnAnalyzerV3())],
            ),
        ),
    )

    pipeline = Pipeline(
        [
            transport.input(),
            stt,
            user_aggregator,
            llm,
            tts,
            transport.output(),
            assistant_aggregator,
        ]
    )

    worker = PipelineWorker(
        pipeline,
        params=PipelineParams(
            enable_metrics=True,  # per-stage latency (TTFB) in the logs
            enable_usage_metrics=True,
        ),
    )

    @transport.event_handler("on_client_connected")
    async def on_client_connected(transport, client):
        logger.info("Client connected")
        context.add_message(
            {
                "role": "user",
                "content": "(The call has just connected. Greet the caller as Ava from "
                "Riverside Imaging, say this call may be recorded, and ask how you can help.)",
            }
        )
        await worker.queue_frames([LLMRunFrame()])

    @transport.event_handler("on_client_disconnected")
    async def on_client_disconnected(transport, client):
        logger.info("Client disconnected")
        await worker.cancel()

    runner = WorkerRunner(handle_sigint=False)
    await runner.add_workers(worker)
    await runner.run()


async def bot(runner_args: RunnerArguments):
    """Entry point used by Pipecat's dev runner."""
    transport = await create_transport(runner_args)
    await run_bot(transport)


if __name__ == "__main__":
    from pipecat.runner.run import main

    main()
