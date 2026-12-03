"""Synthetic caller voice for audio-mode evals: same local voices as the bot."""

from bot import PIPER_DIR, PIPER_VOICE, BilingualTTSService


def user_voice(config: dict):
    return BilingualTTSService(
        download_dir=PIPER_DIR,
        settings=BilingualTTSService.Settings(voice=PIPER_VOICE),
    )
