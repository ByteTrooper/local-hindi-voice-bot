#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Fully local English/Hindi outbound appointment-reminder bot.

Everything runs on the local machine with no API keys: faster-whisper for
speech-to-text, a small open-weight LLM served by ``llama-server`` (llama.cpp)
through its OpenAI-compatible API, Kokoro for English speech and Piper for
Hindi speech. The bot calls a fictional clinic's patient, starts in English
and switches to Hindi when the caller does.

Start ``llama-server`` first (see ``start.sh``), then::

    uv pip install -r requirements.txt
    python bot.py --transport webrtc
"""

import asyncio
import os
import re
from collections.abc import AsyncGenerator
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from loguru import logger

from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.evals.transport import EvalTransportParams
from pipecat.frames.frames import (
    ErrorFrame,
    Frame,
    FunctionCallResultProperties,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMRunFrame,
    LLMTextFrame,
    TTSAudioRawFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker, ProcessorUnusablePolicy
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
)
from pipecat.runner.types import RunnerArguments
from pipecat.runner.utils import create_transport
from pipecat.services.llm_service import FunctionCallParams
from pipecat.services.openai.llm import OpenAILLMService
from pipecat.services.piper.tts import PiperTTSService
from pipecat.services.whisper.stt import WhisperSTTService
from pipecat.transports.base_transport import BaseTransport, TransportParams
from pipecat.transports.daily.transport import DailyParams
from pipecat.transports.livekit.transport import LiveKitParams
from pipecat.transports.websocket.fastapi import FastAPIWebsocketParams
from pipecat.utils.tracing.service_decorators import traced_tts
from pipecat.workers.runner import WorkerRunner

load_dotenv(override=True)

HERE = Path(__file__).parent

# Overridable so the same file runs from a different checkout layout.
LLAMA_URL = os.getenv("LLAMA_URL", "http://127.0.0.1:8081/v1")
WHISPER_MODEL = os.getenv("WHISPER_MODEL", "small")
PIPER_DIR = Path(os.getenv("PIPER_DIR", HERE / "models"))
PIPER_VOICE = "hi_IN-priyamvada-medium"

DEVANAGARI = re.compile(r"[ऀ-ॿ]")

SYSTEM_PROMPT = """You are Asha, calling patients of Sunrise Clinic to remind them of an appointment: Thursday at 10 AM with Dr. Rao. This is a phone call, so answer in one or two short spoken sentences with no lists, markdown or emoji.

Language: answer in the language of the caller's latest message. Start in English. If the caller speaks Hindi (in Devanagari or romanised), answer in Hindi written in Devanagari script only, never in Latin letters. If they go back to English, go back to English.

Tools: when the caller confirms they will come, call confirm_appointment. When they want another day, call reschedule_appointment with the weekday in English (Monday ... Sunday). When they do not want more reminder calls, call opt_out. After a tool returns, tell the caller in one sentence what was done."""


# Spoken confirmations after a tool call. Fixed per language: the 3B model
# answers in English after a tool result whatever the caller spoke.
HI_DAYS = {
    "Monday": "सोमवार", "Tuesday": "मंगलवार", "Wednesday": "बुधवार", "Thursday": "गुरुवार",
    "Friday": "शुक्रवार", "Saturday": "शनिवार", "Sunday": "रविवार",
}
CONFIRMATIONS = {
    "confirm": (
        "Thank you, your appointment on Thursday at 10 AM is confirmed.",
        "धन्यवाद, आपकी गुरुवार सुबह 10 बजे की अपॉइंटमेंट पक्की हो गई है।",
    ),
    "reschedule": (
        "Done, your appointment is now on {day} at 10 AM.",
        "ठीक है, आपकी अपॉइंटमेंट अब {day} सुबह 10 बजे की कर दी गई है।",
    ),
    "opt_out": (
        "Understood, we will not send you any more reminder calls. Take care.",
        "ठीक है, हम आपको दोबारा रिमाइंडर कॉल नहीं करेंगे। अपना ध्यान रखिए।",
    ),
}


def caller_is_hindi(context: LLMContext) -> bool:
    """True if the caller's latest message contains Devanagari."""
    for m in reversed(context.get_messages()):
        if m.get("role") == "user" and isinstance(m.get("content"), str):
            return bool(DEVANAGARI.search(m["content"]))
    return False


async def speak_result(params: FunctionCallParams, kind: str, result: dict, day: str = ""):
    """Return the tool result and speak the confirmation in the caller's language."""
    en, hi = CONFIRMATIONS[kind]
    hindi = caller_is_hindi(params.context)
    text = (hi if hindi else en).format(day=HI_DAYS.get(day, day) if hindi else day)
    # Emitted as an LLM reply so the aggregator, TTS and evals treat it like one.
    for f in (LLMFullResponseStartFrame(), LLMTextFrame(text), LLMFullResponseEndFrame()):
        await params.llm.push_frame(f)
    await params.result_callback(result, properties=FunctionCallResultProperties(run_llm=False))


async def confirm_appointment(params: FunctionCallParams):
    """Record that the patient will attend the appointment as scheduled."""
    await speak_result(params, "confirm", {"status": "confirmed", "when": "Thursday 10 AM"})


async def reschedule_appointment(params: FunctionCallParams, day: str):
    """Move the appointment to another day, keeping the 10 AM slot.

    Args:
        day: The new weekday in English, e.g. "Monday", even if the caller said it in Hindi.
    """
    await speak_result(
        params, "reschedule", {"status": "rescheduled", "when": f"{day} 10 AM"}, day
    )


async def opt_out(params: FunctionCallParams):
    """Stop all future reminder calls to this patient."""
    await speak_result(params, "opt_out", {"status": "opted_out"})


class BilingualTTSService(PiperTTSService):
    """Piper for Devanagari text, Kokoro for everything else.

    The LLM already picks the language by choosing the script, so routing per
    sentence on script needs no extra language state. Kokoro's Hindi voices
    are not used because they are a separate download; Piper's Hindi voice is.
    """

    def __init__(self, *, kokoro_voice: str = "af_heart", **kwargs):
        """Initialize the service.

        Args:
            kokoro_voice: Kokoro voice for the English sentences.
            **kwargs: Arguments for :class:`PiperTTSService` (the Hindi voice).
        """
        super().__init__(**kwargs)
        # kokoro's import calls logger.remove(), which wipes every loguru sink in the
        # process (including the eval harness's capture sink); no-op it during the import.
        remove, logger.remove = logger.remove, lambda *a, **k: None
        try:
            from kokoro import KModel, KPipeline
        finally:
            logger.remove = remove
        from misaki import espeak

        model = KModel(repo_id="hexgrad/Kokoro-82M").eval()
        self._kokoro = KPipeline(lang_code="h", repo_id="hexgrad/Kokoro-82M", model=model)
        # misaki's English G2P needs a spaCy model download; espeak does not.
        self._kokoro.g2p = espeak.EspeakG2P(language="en-us")
        self._kokoro_voice = kokoro_voice

    @traced_tts
    async def run_tts(self, text: str, context_id: str) -> AsyncGenerator[Frame, None]:
        """Synthesize ``text`` with the voice that matches its script.

        Args:
            text: The text to speak.
            context_id: Unique identifier for this TTS context.

        Yields:
            Frame: Audio frames, or an error frame if synthesis fails.
        """
        if DEVANAGARI.search(text):
            async for frame in super().run_tts(text, context_id):
                yield frame
            return
        try:
            await self.start_tts_usage_metrics(text)
            chunks = self._kokoro(text, voice=self._kokoro_voice)
            while True:
                # Kokoro is synchronous; keep the event loop free while it runs.
                item = await asyncio.to_thread(next, chunks, None)
                if item is None:
                    break
                await self.stop_ttfb_metrics()
                pcm = (item[2].numpy() * 32767).astype(np.int16).tobytes()
                yield TTSAudioRawFrame(
                    audio=pcm, sample_rate=24000, num_channels=1, context_id=context_id
                )
        except Exception as e:
            yield ErrorFrame(error=f"Kokoro error: {e}")
        finally:
            await self.stop_ttfb_metrics()


# We use lambdas to defer transport parameter creation until the transport
# type is selected at runtime.
transport_params = {
    "eval": lambda: EvalTransportParams(
        audio_in_enabled=True,
        audio_out_enabled=True,
    ),
    "daily": lambda: DailyParams(
        audio_in_enabled=True,
        audio_out_enabled=True,
    ),
    "livekit": lambda: LiveKitParams(
        audio_in_enabled=True,
        audio_out_enabled=True,
    ),
    "twilio": lambda: FastAPIWebsocketParams(
        audio_in_enabled=True,
        audio_out_enabled=True,
    ),
    "webrtc": lambda: TransportParams(
        audio_in_enabled=True,
        audio_out_enabled=True,
    ),
}


async def run_bot(transport: BaseTransport, runner_args: RunnerArguments):
    logger.info("Starting bot")

    # language=None lets Whisper detect English vs Hindi on every utterance.
    stt = WhisperSTTService(
        device="cpu",
        compute_type="int8",
        settings=WhisperSTTService.Settings(model=WHISPER_MODEL, language=None),
    )

    tts = BilingualTTSService(
        download_dir=PIPER_DIR,
        settings=BilingualTTSService.Settings(voice=PIPER_VOICE),
    )

    llm = OpenAILLMService(
        api_key="not-needed",
        base_url=LLAMA_URL,
        settings=OpenAILLMService.Settings(
            model="local",
            system_instruction=SYSTEM_PROMPT,
            temperature=0.3,
            max_tokens=200,
        ),
    )

    context = LLMContext(tools=[confirm_appointment, reschedule_appointment, opt_out])
    user_aggregator, assistant_aggregator = LLMContextAggregatorPair(
        context,
        user_params=LLMUserAggregatorParams(vad_analyzer=SileroVADAnalyzer()),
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
            enable_metrics=True,
            enable_usage_metrics=True,
        ),
        idle_timeout_secs=runner_args.pipeline_idle_timeout_secs,
        processor_unusable_policy=ProcessorUnusablePolicy.END,
    )

    runner = WorkerRunner(handle_sigint=runner_args.handle_sigint)

    await runner.add_workers(worker)

    @transport.event_handler("on_client_connected")
    async def on_client_connected(transport, client):
        logger.info("Client connected")
        # Kick off the conversation.
        context.add_message(
            {
                "role": "user",
                "content": "[The patient answered the phone. Greet them in English and remind "
                "them of the appointment.]",
            }
        )
        await worker.queue_frames([LLMRunFrame()])

    @transport.event_handler("on_client_disconnected")
    async def on_client_disconnected(transport, client):
        logger.info("Client disconnected")
        await runner.cancel()

    await runner.run()


async def bot(runner_args: RunnerArguments):
    """Main bot entry point compatible with Pipecat Cloud."""
    transport = await create_transport(runner_args, transport_params)
    await run_bot(transport, runner_args)


if __name__ == "__main__":
    from pipecat.runner.run import main

    main()
