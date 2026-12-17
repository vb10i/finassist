
import queue
import threading
from collections import deque

import sounddevice as sd
import webrtcvad


class ContinuousListener:
    def __init__(self):
        self.sample_rate = 16000
        self.frame_samples = 320  # 20 ms at 16 kHz
        self.vad = webrtcvad.Vad(2)

        self.completed_utterances = queue.Queue()
        self.preroll = deque(maxlen=15)

        self.recording = False
        self.audio_frames = []
        self.silence_frames = 0
        self.silence_threshold = 60

        self.stream = None
        self.lock = threading.Lock()

    def _callback(self, indata, frames, time_info, status):
        pcm = indata[:, 0].copy().tobytes()

        try:
            speech_detected = self.vad.is_speech(
                pcm,
                self.sample_rate
            )
        except Exception:
            return

        with self.lock:
            if not self.recording:
                self.preroll.append(pcm)

                if speech_detected:
                    self.recording = True
                    self.audio_frames = list(self.preroll)
                    self.silence_frames = 0

            else:
                self.audio_frames.append(pcm)

                if speech_detected:
                    self.silence_frames = 0
                else:
                    self.silence_frames += 1

                # 40 frames × 20 ms = 800 ms silence
                if self.silence_frames >= self.silence_threshold:
                    if len(self.audio_frames) >= 15:
                        self.completed_utterances.put(
                            b"".join(self.audio_frames)
                        )

                    self.recording = False
                    self.audio_frames = []
                    self.silence_frames = 0
                    self.preroll.clear()

    def start(self):
        if self.stream is not None:
            return

        self.stream = sd.InputStream(
            samplerate=self.sample_rate,
            channels=1,
            dtype="int16",
            blocksize=self.frame_samples,
            callback=self._callback
        )

        self.stream.start()

    def stop(self):
        if self.stream is not None:
            self.stream.stop()
            self.stream.close()
            self.stream = None

        with self.lock:
            self.recording = False
            self.audio_frames = []
            self.silence_frames = 0
            self.preroll.clear()

        while not self.completed_utterances.empty():
            try:
                self.completed_utterances.get_nowait()
            except queue.Empty:
                break

    def get_utterance(self):
        try:
            return self.completed_utterances.get_nowait()
        except queue.Empty:
            return None
