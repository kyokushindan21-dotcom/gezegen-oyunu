"""Gezegen anlatımlarını Chatterbox Multilingual v3 (MIT) ile üretir.
Her metin birkaç kez okunur; konuşma tanıma ile metne en yakın olan seçilir."""
import difflib, json, os, re, subprocess, sys, time, unicodedata
import torch, torchaudio as ta
from chatterbox.mtl_tts import ChatterboxMultilingualTTS
from faster_whisper import WhisperModel

LANG = sys.argv[1]
TAKES = int(os.environ.get("TAKES", "3"))
# Modelin resmi tanıtım sayfasındaki örnek konuşmacılar
BASE = "https://storage.googleapis.com/chatterbox-demo-samples/mtl_prompts/"
VOICE = {"tr": BASE + "tr_m.flac", "ja": BASE + "ja/ja_prompts1.flac", "en": BASE + "en_f1.flac"}[LANG]

os.makedirs("cikti", exist_ok=True)
subprocess.run(["curl", "-fsSL", "--retry", "3", "-o", "ref.flac", VOICE], check=True)
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", "ref.flac", "-ac", "1", "ref.wav"], check=True)

torch.set_num_threads(os.cpu_count() or 4)
tts = ChatterboxMultilingualTTS.from_pretrained(device="cpu", t3_model="v3")
asr = WhisperModel("small", device="cpu", compute_type="int8")
if LANG == "ja":
    import pykakasi
    kks = pykakasi.kakasi()

def norm(t):
    if LANG == "ja":  # kanji/kana farkı puanı bozmasın
        t = "".join(x["hira"] for x in kks.convert(t))
    t = unicodedata.normalize("NFKC", t).lower()
    return re.sub(r"[\W_]+", "", t)

report = {}
for name, text in json.load(open("ses/metinler.json", encoding="utf-8"))[LANG].items():
    best = None
    for k in range(TAKES):
        t0 = time.time()
        torch.manual_seed(100 + k)
        wav = tts.generate(text, language_id=LANG, audio_prompt_path="ref.wav", exaggeration=0.5, cfg_weight=0.5, temperature=0.7)
        ta.save("t.wav", wav.cpu(), tts.sr)
        heard = "".join(s.text for s in asr.transcribe("t.wav", language=LANG)[0]).strip()
        score = difflib.SequenceMatcher(None, norm(text), norm(heard), autojunk=False).ratio()
        sec = wav.shape[-1] / tts.sr
        print(LANG, name, k, round(score, 3), f"{sec:.1f}s ses, {time.time() - t0:.0f}s islem", heard, flush=True)
        if best is None or score > best["score"]:
            best = {"score": round(score, 3), "sec": round(sec, 1), "take": k, "heard": heard, "text": text}
            os.replace("t.wav", "best.wav")
        if score > 0.985:
            break
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", "best.wav", "-af",
                    "silenceremove=start_periods=1:start_threshold=-45dB,areverse,silenceremove=start_periods=1:start_threshold=-45dB,areverse,loudnorm=I=-17:TP=-1.5:LRA=9,afade=t=in:d=0.02,apad=pad_dur=0.15",
                    "-ar", "44100", "-ac", "1", "-b:a", "96k", f"cikti/{LANG}_{name}.mp3"], check=True)
    report[name] = best
json.dump(report, open(f"cikti/{LANG}_rapor.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
