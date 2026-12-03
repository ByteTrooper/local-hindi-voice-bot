import time
import statistics as st

import numpy as np
from faster_whisper import WhisperModel
from kokoro import KModel, KPipeline
from misaki import espeak
from piper import PiperVoice

v = PiperVoice.load("models/hi_IN-priyamvada-medium.onnx")
m = KModel(repo_id="hexgrad/Kokoro-82M").eval()
p = KPipeline(lang_code="h", repo_id="hexgrad/Kokoro-82M", model=m)
p.g2p = espeak.EspeakG2P(language="en-us")


def rs(a, src):
    n = int(len(a) * 16000 / src)
    return np.interp(np.linspace(0, len(a) - 1, n), np.arange(len(a)), a).astype(np.float32)


hi_t = ["जी हाँ, मैं गुरुवार को आ जाऊँगा।", "मुझे सोमवार को आना है।", "कृपया मुझे दोबारा फ़ोन मत कीजिए।"]
en_t = ["Yes, I will be there on Thursday.", "Please move it to Monday.", "Please stop calling me."]


def hi(t):
    pcm = b"".join(c.audio_int16_bytes for c in v.synthesize(t))
    return rs(np.frombuffer(pcm, np.int16).astype(np.float32) / 32768, 22050)


def en(t):
    return rs(np.concatenate([x.numpy() for _, _, x in p(t, voice="af_heart")]), 24000)


clips = [hi(t) for t in hi_t] + [en(t) for t in en_t]
print("clip seconds", [round(len(c) / 16000, 1) for c in clips])
for name in ["base", "small"]:
    w = WhisperModel(name, device="cpu", compute_type="int8", cpu_threads=8)
    list(w.transcribe(clips[0], beam_size=1)[0])
    ts = []
    for a in clips * 2:
        t = time.time()
        segs, _ = w.transcribe(a, language=None, beam_size=1)
        list(segs)
        ts.append(time.time() - t)
    print("STT", name, "median %.2fs max %.2fs" % (st.median(ts), max(ts)), flush=True)


def first(gen):
    t = time.time()
    next(gen)
    return time.time() - t


a = [first(iter(p(t, voice="af_heart"))) for t in ["Great, your appointment is confirmed for Thursday at ten AM.", "Hello, this is Asha from Sunrise Clinic."]]
b = [first(iter(v.synthesize(t))) for t in ["आपकी अपॉइंटमेंट गुरुवार को पक्की हो गई है।", "नमस्ते, मैं सनराइज क्लिनिक से आशा बोल रही हूँ।"]]
print("TTS first audio: kokoro-en %s piper-hi %s" % ([round(x, 2) for x in a], [round(x, 2) for x in b]))
