"""Kayıt araçları: model, ölçümler ve metin karşılaştırma. tr, en, ja için ortak."""
import difflib, json, os, re, subprocess, time, unicodedata


# ---------------------------------------------------------------- model
def model_yukle(dtype="float32", parca=None):
    """VoxCPM2 işlemcide varsayılan olarak bfloat16 ile yüklenir; çoğu işlemcide bu biçim çok yavaş"""
    import torch
    from huggingface_hub import snapshot_download
    from voxcpm import VoxCPM
    yol = snapshot_download("openbmb/VoxCPM2")
    p = os.path.join(yol, "config.json")
    c = json.load(open(p, encoding="utf-8"))
    if c.get("dtype", "bfloat16") != dtype:
        c["dtype"] = dtype
        os.remove(p)  # önbellekteki asıl dosyaya bağ: yerine yenisi yazılır
        json.dump(c, open(p, "w", encoding="utf-8"))
    torch.set_num_threads(parca or os.cpu_count() or 4)
    t = time.time()
    m = VoxCPM.from_pretrained(yol, load_denoiser=False, optimize=False, device="cpu")
    print("model", dtype, round(time.time() - t), "s", next(m.tts_model.base_lm.parameters()).dtype, flush=True)
    return m


def ffmpeg(*a):
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *a], check=True)


TEMIZ = ("silenceremove=start_periods=1:start_threshold=-50dB,areverse,"
         "silenceremove=start_periods=1:start_threshold=-50dB,areverse,adelay=60:all=1,loudnorm=I=-17:TP=-1.5:LRA=11,apad=pad_dur=0.2")  # baştaki kısa boşluk: telefon ilk heceyi yutmasın


def mp3(wav, hedef, hiz="96k"):
    ffmpeg("-i", wav, "-af", TEMIZ, "-ar", "48000", "-ac", "1", "-b:a", hiz, hedef)


# ---------------------------------------------------------------- ölçümler
def perde(y, sr):
    import librosa, numpy as np
    f = librosa.yin(librosa.resample(np.asarray(y, dtype="float32"), orig_sr=sr, target_sr=16000), fmin=60, fmax=400, sr=16000)
    f = f[(f > 65) & (f < 390)]
    return float(np.median(f)) if len(f) else 0.0


def benzerlik_kur(ref):
    """İki kayıt aynı kişinin sesi mi? (1 = aynı)"""
    try:
        import numpy as np
        from resemblyzer import VoiceEncoder, preprocess_wav
        enc = VoiceEncoder("cpu", verbose=False)
        emb = lambda f: enc.embed_utterance(preprocess_wav(f))
        r = emb(ref)
        return lambda f: round(float(np.dot(r, emb(f))), 3)
    except Exception as e:
        print("benzerlik ölçülemiyor", repr(e), flush=True)
        return lambda f: None


def dogallik_kur():
    """Dinleyici puanı tahmini (UTMOS, 1-5): düşükse ses yapay ya da bozuk"""
    try:
        import librosa, torch
        for n in range(4):  # yoğunlukta GitHub bazen geri çevirir
            try:
                m = torch.hub.load("tarepan/SpeechMOS:v1.2.0", "utmos22_strong", trust_repo=True, skip_validation=True)
                break
            except Exception as e:
                if n == 3: raise
                print("doğallık yeniden", repr(e), flush=True)
                time.sleep(8 + 9 * n)

        def puan(f):
            y, sr = librosa.load(f, sr=16000, mono=True)
            with torch.inference_mode():
                return round(float(m(torch.from_numpy(y).unsqueeze(0), sr)), 2)
        return puan
    except Exception as e:
        print("doğallık ölçülemiyor", repr(e), flush=True)
        return lambda f: None


# ---------------------------------------------------------------- metin karşılaştırma
def oran(a, b):
    return difflib.SequenceMatcher(None, a, b, autojunk=False).ratio()


_B = " bir iki üç dört beş altı yedi sekiz dokuz".split(" ")
_T = " on yirmi otuz kırk elli altmış yetmiş seksen doksan".split(" ")
def _tr(n):
    if n >= 10**6: return _tr(n // 10**6) + "milyon" + (_tr(n % 10**6) if n % 10**6 else "")
    if n >= 1000: return ("" if n // 1000 == 1 else _tr(n // 1000)) + "bin" + (_tr(n % 1000) if n % 1000 else "")
    if n >= 100: return ("" if n // 100 == 1 else _B[n // 100]) + "yüz" + (_tr(n % 100) if n % 100 else "")
    return (_T[n // 10] + _B[n % 10]) if n else "sıfır"


_EB = dict(zip("zero oh one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split(),
               [0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19]))
_ET = dict(zip("twenty thirty forty fifty sixty seventy eighty ninety".split(), range(20, 100, 10)))
_EY = [("colour", "color"), ("neighbour", "neighbor"), ("metre", "meter"), ("centre", "center"), ("grey", "gray"), ("favour", "favor"), ("sulphur", "sulfur"),
       ("aluminium", "aluminum"), ("travell", "travel"), ("ise ", "ize "), ("odour", "odor"), ("harbour", "harbor"), ("mould", "mold"), ("okay", "ok"), ("eye-oh", "io"), ("see-tee", "ceti"), ("karon", "charon")]
def _en(t):
    """Yazıyla ve rakamla yazılmış sayılar aynı biçime gelir: "four oh three" = 403, "one hundred and ten" = 110"""
    t = t.lower()
    for a, b in _EY:
        t = t.replace(a, b)
    t = re.sub(r"(?<=\d),(?=\d{3})", "", t)
    k = re.findall(r"[a-z']+|\d+", t.replace("-", " "))
    out, i = [], 0
    while i < len(k):
        w = k[i]
        if w not in _EB and w not in _ET or (w == "oh" and not (out and out[-1].isdigit())):
            out.append(w)
            i += 1
            continue
        if w in _ET:
            v = _ET[w]
            if i + 1 < len(k) and 1 <= _EB.get(k[i + 1], 0) <= 9:
                v += _EB[k[i + 1]]
                i += 1
        else:
            v = _EB[w]
        i += 1
        while i < len(k) and k[i] in ("hundred", "thousand"):  # iki yüz kırk gibi bileşik sayılar
            v *= 100 if k[i] == "hundred" else 1000
            i += 1
            j = i + 1 if i < len(k) and k[i] == "and" else i
            if j < len(k) and (k[j] in _ET or k[j] in _EB) and not (j + 1 < len(k) and k[j + 1] in ("hundred", "thousand") and v < 1000):
                e = _ET.get(k[j], _EB.get(k[j], 0))
                j += 1
                if e >= 20 and j < len(k) and 1 <= _EB.get(k[j], 0) <= 9:
                    e += _EB[k[j]]
                    j += 1
                v += e
                i = j
        out.append(str(v))
    return "".join(out).replace("'", "")


_KN = "〇一二三四五六七八九"
def _kanji(n):
    if n == 0: return "ゼロ"
    s = ""
    for b, ad in ((10**12, "兆"), (10**8, "億"), (10**4, "万")):
        if n >= b:
            s += _kanji(n // b) + ad
            n %= b
    for b, ad in ((1000, "千"), (100, "百"), (10, "十")):
        if n >= b:
            s += ("" if n // b == 1 else _KN[n // b]) + ad
            n %= b
    return s + (_KN[n] if n else "")
_JH = dict(zip("abcdefghijklmnopqrstuvwxyz", "えー びー しー でぃー いー えふ じー えいち あい じぇー けー える えむ えぬ おー ぴー きゅー あーる えす てぃー ゆー ぶい だぶりゅー えっくす わい ぜっと".split()))
_kks = None
def _ja(t):
    global _kks
    if _kks is None:
        import pykakasi
        _kks = pykakasi.kakasi()
    t = unicodedata.normalize("NFKC", t)
    t = re.sub(r"(?<=\d),(?=\d{3})", "", t)
    t = re.sub(r"(\d+)\.(\d+)", lambda m: _kanji(int(m[1])) + "てん" + "".join(_KN[int(c)] for c in m[2]), t)
    t = re.sub(r"\d+", lambda m: _kanji(int(m[0])), t)
    t = "".join(x["hira"] for x in _kks.convert(t)).lower()
    t = re.sub(r"[a-z]", lambda m: _JH[m[0]], t)
    t = "".join(chr(ord(c) - 0x60) if "ァ" <= c <= "ヶ" else c for c in t)
    for a, b in (("ゔぁ", "ば"), ("ゔぃ", "び"), ("ゔぇ", "べ"), ("ゔぉ", "ぼ"), ("ゔ", "ぶ"), ("ー", ""), ("っ", ""), ("を", "お"), ("づ", "ず"), ("ぢ", "じ"), ("てぃ", "ち"), ("でぃ", "じ")):
        t = t.replace(a, b)
    return t


def sade(t, dil):
    """Noktalama, büyük harf ve yazım farkı kalmaz; yalnızca okunuş karşılaştırılır"""
    if dil == "tr":
        t = re.sub(r"(?<=\d)[.,](?=\d{3})", "", t)
        t = re.sub(r"-(?=\d)", " eksi ", t).replace("°C", " derece").replace(" km", " kilometre")
        t = re.sub(r"\d{1,9}", lambda m: _tr(int(m[0])), t).replace("I", "ı").replace("İ", "i")
    elif dil == "en":
        t = _en(unicodedata.normalize("NFKC", t).replace("’", "'"))
    else:
        t = _ja(t)
    return re.sub(r"[\W_]+", "", unicodedata.normalize("NFKC", t).lower())


def bas(text, heard, dil, n=14):
    """İlk heceler doğru mu, başa yabancı hece karışmış mı"""
    a, b = sade(text, dil)[:n], sade(heard, dil)
    if len(a) < 3 or not b: return 0.0
    r = max(oran(a, b[:k]) for k in (len(a) - 2, len(a), len(a) + 2))
    m = difflib.SequenceMatcher(None, a, b[:n + 2], autojunk=False).find_longest_match()
    return round(r - (0.3 if m.size >= 4 and m.a <= 6 and m.b > m.a else 0), 2)


def son(text, heard, dil):
    """Son sözcük yutulmuş mu"""
    a, b = sade(text, dil), sade(heard, dil)
    return round(max(oran(a[-12:], b[-k:]) for k in (10, 12, 14)), 2) if b else 0.0


if __name__ == "__main__":  # kendi kendini dener
    for dil, a, b in (("en", "Kepler four forty-four b. It was born eleven billion years ago.", "Kepler 444b. It was born 11 billion years ago."),
                      ("en", "H D four oh three oh seven g.", "HD 40307g."), ("en", "One hundred and sixty-five metres. In nineteen ninety-five.", "165 meters. In 1995."),
                      ("en", "Two thousand and nine, three hundred thousand kilometres.", "2009, 300,000 kilometers."),
                      ("tr", "Yüz on yaşında, 2.450 derece", "110 yaşında 2450 derece")):
        print(dil, oran(sade(a, dil), sade(b, dil)), sade(a, dil), sade(b, dil))
