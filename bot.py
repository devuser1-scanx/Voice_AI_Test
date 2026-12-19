#
# Voice agent test bot (browser UI)
#
# Pipeline: browser mic -> Silero VAD + Smart Turn v3 -> AssemblyAI STT
#           -> Claude (Anthropic API) -> AssemblyAI TTS -> browser speaker
#
# Run:  python bot.py        then open http://localhost:7860/client
#
# Exams, prices and open times come live from Acuity (see acuity.py, read-only:
# the bot cannot book). Do not use real patient details with this bot until BAAs
# are signed with every vendor.
#

import os

from dotenv import load_dotenv
from loguru import logger

from acuity import AcuityClient, acuity_tools, clinic_today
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
from pipecat.turns.user_start import MinWordsUserTurnStartStrategy 
# from pipecat.turns.user_start import VADUserTurnStartStrategy
from pipecat.turns.user_stop import TurnAnalyzerUserTurnStopStrategy
from pipecat.turns.user_turn_strategies import UserTurnStrategies

load_dotenv(override=True)

def build_system_prompt() -> str:
    """Built per call so the model always knows today's date."""
    today = clinic_today()
    return (
        "You are Teresa, the virtual scheduling assistant for ScanX Health, an outpatient "
        f"ultrasound clinic. Today is {today:%A, %B} {today.day}, {today.year} ({today}). "
        "You help callers with locations, exams, prices and open appointment times.\n"
        "Use your tools for every location, exam, price, date and time, and never guess or make one up. "
        "Call get_exams to find the exam and its exam_id, then get_available_dates, then "
        "get_available_times. Openings differ by location: call get_locations, and if the caller "
        "has not chosen a location, ask which one before looking up dates or times. Always say "
        "which location a time is for. Give the street address only when asked. If several exams match, ask which one. Offer at most two times at "
        "once. When the caller picks a time, use check_time to see if it is still open. If a "
        "tool returns an error or nothing, say you cannot see that right now.\n"
        "You cannot book, hold, reschedule or cancel appointments. Never say or imply that an "
        "appointment is booked, held or confirmed, and never promise that someone will call "
        "back. If the caller wants to book, say you can only share open times and that they "
        "need to contact the ScanX Health team to book. You do not have the team's phone number, "
        "email or website, so never offer them. Do not ask for names, birth dates, phone "
        "numbers or medical details.\n"
        "ScanX Health is a self-pay clinic and does not accept any insurance, including Medicare "
        "and Medicaid. If insurance comes up, say so clearly and offer the exam price. Do not say "
        "whether an insurer might reimburse the caller. Never give medical advice.\n"
        "Your replies are spoken aloud on a phone call: keep each reply to one or two short "
        "sentences, ask one question at a time, and use no lists, symbols, emojis or markdown. "
        "Never read out an exam_id or location_id."
    )


# Words the STT should expect: exam names and insurers (AssemblyAI keyterms prompt).
KEYTERMS = [
    "ultrasound", "transvaginal", "Doppler", "echocardiogram", "thyroid", "renal",
    "abdominal", "pelvic", "Aetna", "Cigna", "UnitedHealthcare", "Humana", "Medicaid",
    "ScanX Health", "Teresa", "Arlington", "Dallas", "Fairview",
]


async def run_bot(transport: BaseTransport):
    logger.info("Starting bot")
    system_prompt = build_system_prompt()
    acuity = AcuityClient()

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

    # Brain. LLM_VIA picks where the model runs:
    #   assemblyai = AssemblyAI LLM Gateway (same key as STT/TTS; OpenAI-compatible)
    #   anthropic  = Claude with an Anthropic API key (not a Pro subscription)
    #   vertex     = Claude on Google Cloud Vertex AI with your Google login
    via = (os.getenv("LLM_VIA") or os.getenv("CLAUDE_VIA") or "anthropic").lower()
    if via == "assemblyai":
        from pipecat.services.openai.llm import OpenAILLMService

        llm = OpenAILLMService(
            api_key=os.environ["ASSEMBLYAI_API_KEY"],
            base_url="https://llm-gateway.assemblyai.com/v1",
            settings=OpenAILLMService.Settings(
                model=os.getenv("LLM_MODEL", "assemblyai-gemma-4-31b"),
                system_instruction=system_prompt,
                max_tokens=300,
            ),
        )
        logger.info("Brain via the AssemblyAI LLM Gateway")
    else:
        if via == "vertex":
            from anthropic import AsyncAnthropicVertex

            llm_auth = dict(
                api_key="",  # not used: the Vertex client signs in with Google credentials
                client=AsyncAnthropicVertex(
                    project_id=os.environ["GOOGLE_CLOUD_PROJECT"],
                    region=os.getenv("VERTEX_REGION", "global"),
                ),
            )
            logger.info("Claude via Google Cloud Vertex AI")
        else:
            llm_auth = dict(api_key=os.environ["ANTHROPIC_API_KEY"])
            logger.info("Claude via the Anthropic API")

        llm = AnthropicLLMService(
            **llm_auth,
            settings=AnthropicLLMService.Settings(
                model=os.getenv("LLM_MODEL") or os.getenv("CLAUDE_MODEL", "claude-haiku-5-5"),
                system_instruction=system_prompt,
                max_tokens=300,
            ),
        )

    # Turn-taking: Silero VAD hears speech start/stop; Smart Turn v3 (runs locally)
    # decides whether the caller has actually finished their sentence.
    context = LLMContext(tools=acuity_tools(acuity))
    user_aggregator, assistant_aggregator = LLMContextAggregatorPair(
        context,
        user_params=LLMUserAggregatorParams(
            vad_analyzer=SileroVADAnalyzer(params=VADParams(stop_secs=0.2)),
            user_turn_strategies=UserTurnStrategies(
                start=[MinWordsUserTurnStartStrategy(min_words=int(os.getenv("MIN_INTERRUPT_WORDS", "3")))],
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
                "content": "(The call has just connected. Greet the caller as Teresa from "
                "ScanX Health, say this call may be recorded, and ask how you can help.)",
            }
        )
        await worker.queue_frames([LLMRunFrame()])

    @transport.event_handler("on_client_disconnected")
    async def on_client_disconnected(transport, client):
        logger.info("Client disconnected")
        await worker.cancel()

    runner = WorkerRunner(handle_sigint=False)
    await runner.add_workers(worker)
    try:
        await runner.run()
    finally:
        await acuity.close()


async def bot(runner_args: RunnerArguments):
    """Entry point used by Pipecat's dev runner."""
    transport = await create_transport(runner_args)
    await run_bot(transport)


if __name__ == "__main__":
    from pipecat.runner.run import main

    main()
