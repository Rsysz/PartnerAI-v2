"""The sounds of B3 that are made once: WAV files, which the user can listen to or delete."""

import hashlib
import wave
from pathlib import Path

from ..core.speech import SAMPLE, Sound
from ..core.touch import Quip


class Shelf:
    def __init__(self, folder: Path, voice: str) -> None:
        """`voice` names the voice and its model. Another one makes every sound again."""
        self._folder = folder
        self._voice = voice

    def get(self, quip: Quip) -> Sound | None:
        try:
            with wave.open(str(self._file(quip))) as file:
                return Sound(file.readframes(file.getnframes()), file.getframerate())
        except (OSError, EOFError, wave.Error):
            return None

    def put(self, quip: Quip, sound: Sound) -> None:
        file = self._file(quip)
        self._folder.mkdir(parents=True, exist_ok=True)
        unfinished = file.with_suffix(".part")
        with wave.open(str(unfinished), "wb") as out:
            out.setnchannels(1)
            out.setsampwidth(SAMPLE)
            out.setframerate(sound.rate)
            out.writeframes(sound.pcm)
        unfinished.replace(file)

    def __contains__(self, quip: Quip) -> bool:
        return self._file(quip).is_file()

    def _file(self, quip: Quip) -> Path:
        about = (self._voice, quip.said, quip.style.tones, quip.style.acting)
        name = hashlib.sha256("\n".join(about).encode()).hexdigest()[:16]
        return self._folder / f"{name}.wav"
