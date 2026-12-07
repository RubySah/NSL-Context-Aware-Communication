# src/response/speech.py
"""Speak sentences aloud without freezing the video loop.

Speaking takes seconds, so it runs in a background thread. The main loop just calls
say() and carries on.

    English: pyttsx3  -> the Windows voices already installed, works offline.
    Nepali:  edge-tts -> Microsoft's online Nepali voices, needs internet; the mp3 is played
                         with pygame.

Try it (speaks one English and one Nepali sentence):
    python -m src.response.speech
"""

import asyncio
import os
import queue
import threading
import time
from pathlib import Path
from tempfile import mkstemp

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")    # hide pygame's welcome banner

ENGLISH = "english"
NEPALI = "nepali"

ENGLISH_RATE = 165                                          # words per minute
NEPALI_VOICES = ["ne-NP-HemkalaNeural", "ne-NP-SagarNeural"]    # female, then male as a backup


class Speaker:
    def __init__(self):
        self._queue = queue.Queue()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    # Queue a sentence and return at once. Only the newest waiting sentence is kept, so a
    # slow voice never builds up a backlog of old sentences.
    def say(self, text, language=ENGLISH):
        if not text:
            return
        try:
            while True:
                self._queue.get_nowait()
                self._queue.task_done()
        except queue.Empty:
            pass
        self._queue.put((text, language))

    # Wait until everything queued has been spoken.
    def join(self):
        self._queue.join()

    def close(self, wait=False):
        if wait:
            self.join()
        self._stop.set()
        self._thread.join(timeout=2)

    # ── Background thread ────────────────────────────────────
    def _worker(self):
        try:                                   # Windows speech needs COM started in this thread
            import comtypes
            comtypes.CoInitialize()
        except Exception:
            pass

        while not self._stop.is_set():
            try:
                text, language = self._queue.get(timeout=0.2)
            except queue.Empty:
                continue
            try:
                if language == NEPALI:
                    self._speak_nepali(text)
                else:
                    self._speak_english(text)
            except Exception as error:         # speech must never crash the app
                print(f"Speech ({language}) failed: {error}")
            finally:
                self._queue.task_done()

    @staticmethod
    def _speak_english(text):
        import pyttsx3
        engine = pyttsx3.init()                # a fresh engine each time avoids a known "goes silent" bug
        engine.setProperty("rate", ENGLISH_RATE)
        engine.say(text)
        engine.runAndWait()
        engine.stop()

    def _speak_nepali(self, text):
        import edge_tts

        handle, name = mkstemp(suffix=".mp3")
        os.close(handle)
        try:
            last_error = None
            for voice in NEPALI_VOICES:
                try:
                    asyncio.run(edge_tts.Communicate(text, voice).save(name))   # needs internet
                    break
                except Exception as error:
                    last_error = error
            else:
                raise RuntimeError(f"could not get a Nepali voice (is the internet on?): {last_error}")
            self._play(name)
        finally:
            Path(name).unlink(missing_ok=True)

    def _play(self, path):
        import pygame
        if not pygame.mixer.get_init():
            pygame.mixer.init()
        pygame.mixer.music.load(path)
        pygame.mixer.music.play()
        while pygame.mixer.music.get_busy() and not self._stop.is_set():
            time.sleep(0.05)
        pygame.mixer.music.unload()            # release the file so it can be deleted


def _demo():
    speaker = Speaker()
    print("Speaking English...")
    speaker.say("I have a fever. Please call a doctor.", ENGLISH)
    speaker.join()
    print("Speaking Nepali...")
    speaker.say("मलाई ज्वरो आएको छ। कृपया डाक्टर बोलाउनुहोस्।", NEPALI)
    speaker.join()
    speaker.close()
    print("Done.")


if __name__ == "__main__":
    _demo()