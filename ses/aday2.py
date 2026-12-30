"""İngilizce ve Japonca masalcı adayları: her aday birkaç kez üretilir, ölçülür, en iyisiyle üç örnek metin okutulur. Kullanım: aday2.py AD"""
import json, os, sys, time
sys.path.insert(0, "ses")
from ortak import *

AD = sys.argv[1]
MASALCI = "wise storyteller, soft husky voice, speaking slowly and tenderly"
ADAY = {
    "en2": ("en", None, "ses/adaylar/en2.mp3"),
    "en3": ("en", f"An older British man, {MASALCI}", None),
    "en4": ("en", "An elderly English grandfather with a warm, gently raspy voice, telling a bedtime story to a child, slow and tender, full of wonder", None),
    "en5": ("en", None, "ses/adaylar/tr4.mp3"),
    "en6": ("en", f"An older American man, {MASALCI}", None),
    "ja2": ("ja", None, "ses/adaylar/ja2.mp3"),
    "ja3": ("ja", f"An older Japanese man, {MASALCI}", None),
    "ja4": ("ja", "An elderly Japanese grandfather with a warm, gently raspy voice, telling an old tale to a child, slow and tender, full of wonder", None),
    "ja5": ("ja", None, "ses/adaylar/tr4.mp3"),
    "ja6": ("ja", "年配の日本人男性。昔話の語り部。やわらかく、すこしかすれた声で、ゆっくり、やさしく語りかける", None),
}
METIN = {
    "en": "This is Earth. Our home. As far as we know, it's the only place in the whole universe with life. Do you know why it looks so blue from space? Because most of it is ocean.",
    "ja": "ここは、地球。わたしたちの、ふるさとです。広い宇宙の中で、いのちが見つかっているのは、今のところ、ここだけ。宇宙から見ると、どうして青いのか、知っていますか？ 表面のほとんどが、海だからです。",
}
OUT = "cikti"
os.makedirs(OUT, exist_ok=True)


def uret(model, hedef, text, seed, **kw):
    import numpy as np, soundfile as sf, torch
    torch.manual_seed(seed)
    t = time.time()
    wav = np.asarray(model.generate(text=text, cfg_value=2.0, inference_timesteps=kw.pop("adim", 10), **kw))
    sr = model.tts_model.sample_rate
    sf.write(hedef, wav, sr)
    return wav, sr, len(wav) / sr, time.time() - t


if AD == "hiz":  # aynı makinede hangi ayar ne kadar sürüyor?
    import gc, torch
    print(os.popen("lscpu | grep -E 'Model name|^CPU\\(s\\)|Thread|avx512_bf16|amx' | cut -c1-200").read(), torch.__config__.parallel_info()[:300], flush=True)
    print("avx512_bf16" in open("/proc/cpuinfo").read(), "amx_bf16" in open("/proc/cpuinfo").read(), flush=True)
    ffmpeg("-i", "ses/adaylar/en2.mp3", "ref.wav")
    puan = dogallik_kur()
    for dtype, parca, adim in (("float32", 4, 10), ("float32", 2, 10), ("float32", 4, 7), ("bfloat16", 4, 10)):
        model = model_yukle(dtype, parca)
        w, sr, sec, sure = uret(model, "t.wav", "Long ago, it lay in the heart of a small planet.", 20, reference_wav_path="ref.wav", adim=adim)
        print("HIZ", dtype, "parça", parca, "adım", adim, f"{sec:.1f}s ses {sure:.0f}s oran {sure / sec:.1f} doğallık", puan("t.wav"), flush=True)
        del model
        gc.collect()
    json.dump({}, open(f"{OUT}/hiz.json", "w"))
    sys.exit()

DIL, TARIF, REF = ADAY[AD]
model = model_yukle()
from faster_whisper import WhisperModel
asr = WhisperModel("small", device="cpu", compute_type="int8")
puan = dogallik_kur()
ffmpeg("-i", "ses/adaylar/tr4.mp3", "tr4.wav")
benzer = benzerlik_kur("tr4.wav")


def olc(f, text, wav, sr):
    seg, info = asr.transcribe(f, language=DIL, condition_on_previous_text=False)
    heard = "".join(s.text for s in seg).strip()
    _, serbest = asr.transcribe(f)  # dil söylenmeden ne kadar o dil gibi duyuluyor (yabancı şive ölçüsü)
    return dict(heard=heard, score=round(oran(sade(text, DIL), sade(heard, DIL)), 3), f0=round(perde(wav, sr)), sec=round(len(wav) / sr, 1),
                mos=puan(f), tr4=benzer(f), dil=[serbest.language, round(float(serbest.language_probability), 3)])


kayit = {"dil": DIL, "tarif": TARIF, "ref": REF, "denemeler": []}
bas_t = time.time()
if TARIF:
    for k in range(6):
        if k > 2 and time.time() - bas_t > 20 * 60: break
        w, sr, sec, sure = uret(model, f"d{k}.wav", f"({TARIF}){METIN[DIL]}", 7 + k)
        r = dict(k=k, sure=round(sure), **olc(f"d{k}.wav", METIN[DIL], w, sr))
        kayit["denemeler"].append(r)
        print(AD, r, flush=True)
        mp3(f"d{k}.wav", f"{OUT}/{AD}-{k}.mp3", "128k")
        json.dump(kayit, open(f"{OUT}/{AD}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    iyi = [r for r in kayit["denemeler"] if r["score"] > 0.96] or kayit["denemeler"]
    sec = max(iyi, key=lambda r: ((r["mos"] or 0) + (r["tr4"] or 0) * 0.8 + r["dil"][1] * 0.3))
    kayit["secilen"] = sec["k"]
    REF = f"{OUT}/{AD}-{sec['k']}.mp3"
ffmpeg("-i", REF, "ref.wav")
hepsi = {l.split("|")[0]: l.split("|", 1)[1].strip() for l in open(f"ses/{DIL}_metin.txt", encoding="utf-8") if "|" in l}
kayit["ornek"] = {}
for key in ("saturn", "karbonlu-kondrit", "olay-gelgit"):  # seçilen sesle gerçek metinler
    w, sr, sec, sure = uret(model, "o.wav", hepsi[key], 20, reference_wav_path="ref.wav")
    kayit["ornek"][key] = dict(sure=round(sure), **olc("o.wav", hepsi[key], w, sr))
    print(AD, key, kayit["ornek"][key], flush=True)
    mp3("o.wav", f"{OUT}/{AD}_{key}.mp3")
    json.dump(kayit, open(f"{OUT}/{AD}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
