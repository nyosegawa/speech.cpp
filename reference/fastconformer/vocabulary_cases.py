"""Writes <out dir>/vocabulary-cases.json, the cases checks/fastconformer/fastconformer-vocabulary-check compares the
port of Haas-ASR's custom vocabulary (src/families/fastconformer/vocabulary.cpp and guard.cpp) with: what Haas-ASR's own
Vocabulary, default_alpha(), spellings(), guarded(), has_speech() and StreamGuard give.

usage: uv run --project haas python vocabulary_cases.py <out dir>

Haas-ASR is the package of the environment of haas/, at the commit haas/pyproject.toml pins. The texts hold characters
of Unicode 13.0 alone, none of those whose case or digits Python 3.10, whose tables the port has, and 3.11, which runs
this, tell apart.

The file holds one JSON object:

  frame, rms     has_speech()'s frame and loudness, SPEECH_FRAME and SPEECH_RMS
  default_alpha  default_alpha()'s constants, as the converter writes them (pins.default_alpha_settings()), and
                 [words, default_alpha(words)] for every number of words up to 2000 in alphas
  vocabularies   entries as Vocabulary.parse() reads them and an alpha, or null for the default, the words, readings,
                 spellings and alpha of the Vocabulary they make, and transcripts with what its find(), format() and
                 unfinished() give of each, and word_run_start() at each of its positions
  refused        entries Vocabulary refuses with a ValueError
  spellings      a written form and readings, and spellings() of them
  guarded        a vocabulary (its index in vocabularies), texts decoded without and with it, the opcodes of
                 difflib.SequenceMatcher(None, plain, boosted, autojunk=False) and guarded() of them
  has_speech     samples (float32, little-endian, in hex), a loudness and a frame, and has_speech() of them
  stream_guards  a vocabulary (its index in vocabularies), StreamGuard's guard, and for each update() and then finish()
                 the texts decoded without and with it so far, whether there was speech, and the text settled after it

The cases are those of Haas-ASR's tests/test_vocabulary.py, asserted to give the tests' values; vocabularies of
Japanese names and terms, ASCII, full-width and spaced words, mixed scripts, Greek, U+0130 and combining marks, with
duplicates, readings that are the written form and empty readings, and transcripts that write their words in the other
kana, width or case and with spaces; the separators ＝, 、 and ，; written forms and readings in hiragana, katakana and
both, found or not at the edges of katakana words, with ー after hiragana and after katakana; vocabularies of 1 to
1000 words without an alpha; pairs of texts at and past each of the guard's limits, with clause punctuation inside and
at the edges and between digits; pairs of random texts over small alphabets, for SequenceMatcher's ties and long equal
runs; signals whose loudest frame is just at or just under the loudness, of lengths around a frame's end; and streams
whose two texts grow by random steps, now and then ending in a character still being decoded, guarded and not. The
cases that came before StreamGuard are drawn first, so that they stay as they were.
"""

import difflib
import json
import os
import random
import sys

import numpy as np
from haas_asr import boosting, vocabulary
from haas_asr.vocabulary import Vocabulary, default_alpha

from pins import default_alpha_settings

rng = random.Random(0)
vocabularies, refused, spellings, guarded, speech = [], [], [], [], []


def variant(s):
    """`s` as the model might write it: each character in the other kana, width or case at random, and spaces between
    some."""
    out = []
    for c in s:
        o, r = ord(c), rng.random()
        if 0x30A1 <= o <= 0x30F6 and r < 0.4:
            c = chr(o - 0x60)
        elif 0x3041 <= o <= 0x3096 and r < 0.4:
            c = chr(o + 0x60)
        elif 0x21 <= o <= 0x7E and r < 0.3:
            c = chr(o + 0xFEE0)
        elif 0xFF01 <= o <= 0xFF5E and r < 0.4:
            c = chr(o - 0xFEE0)
        if rng.random() < 0.3:
            flipped = c.upper() if c.islower() else c.lower()
            if len(flipped) == 1:
                c = flipped
        out.append(c)
        if rng.random() < 0.1:
            out.append(rng.choice([" ", "\u3000", "  ", "\t"]))
    return "".join(out)


FILLERS = ["です", "の", "、", "。", " ", "さん", "は", "a", "the ", "1", "x", "ー", "ス", "ハ", "AI", "ai", "Σ",
           "ς", "'", ".", "-", "\u0301", "İ", "i", "\U00020bb7", "ﾊ", "ａ", "\u3000", "z", "Z", "aa",
           "々", "\u3099", "Ｓ"]


def transcripts(v, count):
    pieces = [s for text, readings in v.words.items() for s in (text, *readings)] + list(v.spellings)
    out = []
    for _ in range(count):
        parts = [variant(rng.choice(pieces)) if pieces and rng.random() < 0.6 else rng.choice(FILLERS)
                 for _ in range(rng.randint(1, 5))]
        out.append(rng.choice(["", "", " ", "、"]).join(parts))
    return out


def add_vocabulary(entries, texts=(), alpha=2.0, random_texts=30):
    v = Vocabulary.parse(entries, alpha=alpha)
    texts = list(texts) + transcripts(v, random_texts)
    vocabularies.append({
        "entries": entries,
        "alpha": alpha,
        "words": [[text, list(readings)] for text, readings in v.words.items()],
        "spellings": list(v.spellings),
        "vocabulary_alpha": v.alpha,
        "transcripts": [{"text": t, "find": [list(f) for f in v.find(t)], "format": v.format(t)} for t in texts],
    })
    return len(vocabularies) - 1, v


def add_refused(entries):
    try:
        Vocabulary.parse(entries)
    except ValueError:
        refused.append(entries)
        return
    raise AssertionError(f"{entries} is not refused")


def add_guarded(index, v, plain, boosted):
    opcodes = [list(op) for op in difflib.SequenceMatcher(None, plain, boosted, autojunk=False).get_opcodes()]
    out = boosting.guarded(plain, boosted, v)
    guarded.append({"vocabulary": index, "plain": plain, "boosted": boosted, "opcodes": opcodes, "guarded": out})
    return out


def add_speech(samples, rms, frame):
    samples = np.asarray(samples, np.float32)
    saved = boosting.SPEECH_FRAME
    boosting.SPEECH_FRAME = frame
    try:
        out = boosting.has_speech(samples, rms)
    finally:
        boosting.SPEECH_FRAME = saved
    speech.append({"samples": samples.astype("<f4").tobytes().hex(), "rms": rms, "frame": frame, "speech": out})
    return out


# tests/test_vocabulary.py.
WORDS = ["Haas=ハース", "有難う=ありがとう", "AIモデル"]
_, v = add_vocabulary([" Haas =ハース, ハース,Haas,", "有難う=ありがとう"])
assert v.words == Vocabulary({" Haas ": ["ハース", " ハース", "Haas", ""], "有難う": "ありがとう"}).words
assert v.words == {"Haas": ("ハース",), "有難う": ("ありがとう",)}
_, v = add_vocabulary([])
assert not v and not Vocabulary({})
add_refused([" "])
_, v = add_vocabulary(["Haas=ハース,はーす", "AIモデル", "Haas＝ハウス、ハス，ハァス"], alpha=3.0)
assert v.words == {"Haas": ("ハース", "はーす", "ハウス", "ハス", "ハァス"), "AIモデル": ()} and v.alpha == 3.0
for words, alpha in ((1, 2.0), (20, 2.0), (21, 1.99), (100, 1.63), (171, 1.5), (500, 1.25)):
    assert Vocabulary([f"w{i}" for i in range(words)]).alpha == alpha
assert Vocabulary([f"w{i}" for i in range(500)], alpha=2.0).alpha == 2.0
for bad in (0.0, -1.0, float("nan"), float("inf")):
    try:
        Vocabulary(["Haas"], alpha=bad)
    except ValueError:
        continue
    raise AssertionError(f"the alpha {bad} is not refused")
spellings.append({"text": "有難う", "readings": ["ありがとう"], "spellings": vocabulary.spellings("有難う", ["ありがとう"])})
assert spellings[-1]["spellings"] == ["ありがとう", "アリガトウ", "有難う"]
_, v = add_vocabulary(["Haas=ハース"])
assert v.spellings == ("ハース", "haas")
words_index, words = add_vocabulary(WORDS, ["ＨＡＡＳ、アリガトウ", "ai モデル", "haasten", "𠮷ハース", "ハースさん、ありがとう。ai モデルです",
                                           "はーすさん、ありがとう。ai モデルです"])
assert words.find("ＨＡＡＳ、アリガトウ") == [(0, 4, "Haas"), (5, 10, "有難う")]
assert words.find("ai モデル") == [(0, 6, "AIモデル")]
assert words.find("haasten") == []
assert words.find("𠮷ハース") == [(1, 4, "Haas")]
assert words.format("ハースさん、ありがとう。ai モデルです") == "Haasさん、有難う。AIモデルです"
assert words.format("はーすさん、ありがとう。ai モデルです") == "はーすさん、有難う。AIモデルです"
_, v = add_vocabulary(["ありがとう"], ["アリガトウ"], alpha=None)
assert v.find("アリガトウ") == [(0, 5, "ありがとう")]
_, v = add_vocabulary(["NeMo=ニモ", "濱田=ハマダ"], ["間にも私はまだ"], alpha=None)
assert v.find("間にも私はまだ") == []
_, v = add_vocabulary(["Ruff=ラフ", "Bun=バン", "freee=フリー"], ["棒グラフとバングラデシュとフリーダイヤル"], alpha=None)
assert v.find("棒グラフとバングラデシュとフリーダイヤル") == []
_, v = add_vocabulary(["Haas=ハース"], ["ハースです", "えーハースです", "あーハース", "スーパーハース"], alpha=None)
assert v.find("ハースです") == [(0, 3, "Haas")]
assert v.find("えーハースです") == [(2, 5, "Haas")]
assert v.find("あーハース") == [(2, 5, "Haas")]
assert v.find("スーパーハース") == []
_, v = add_vocabulary(["コーヒー=こーひー"], ["こーひーカップ"], alpha=None)
assert v.find("こーひーカップ") == [(0, 4, "コーヒー")]
_, v = add_vocabulary(["Haas=ハース", "Haas-ja-v1.0=ハースjaバージョン1.0"], ["ハースjaバージョン1.0とハース"])
assert v.format("ハースjaバージョン1.0とハース") == "Haas-ja-v1.0とHaas"
haas_index, haas = add_vocabulary(["Haas=ハース"], ["はすです", "ハースです", "ハスの最新", "そうハー"])
for plain, boosted, want in (("はすです", "ハースです", "ハースです"), ("ハスの最新", "ハース最新", "ハース最新"),
                             ("そうですね", "そうハー", "そうですね"), ("ハスのデモです", "ハースです", "ハースのデモです"),
                             ("えーハスです", "えーハースです", "えーハースです"), ("これは、はすです", "これはハースです", "これはハースです"),
                             ("バージョン1.5の話", "ハースの話", "バージョン1.5の話")):
    assert add_guarded(haas_index, haas, plain, boosted) == want
for entries, plain, boosted, want in (
        (["サードインテリジェンス"], "サートインスです", "サードインテリジェンスです", "サートインスです"),
        (["東京スカイツリー"], "東京ツリーに行く", "東京スカイツリーに行く", "東京スカイツリーに行く"),
        (["テストプログラム"], "テストで勝った", "テストプログラムで勝った", "テストで勝った"),
        (["テストプログラム"], "テストにで勝った", "テストプログラムで勝った", "テストにで勝った"),
        (["今日テスト"], "今日は、よい天気です", "今日テスト天気です", "今日は、よい天気です"),
        (["新東京"], "きょうはあさからとてもよい天気です", "新東京天気です", "きょうはあさからとてもよい天気です"),
        (["AWS"], "エーダブリューエスを使う", "awsを使う", "awsを使う"),
        (["WHO"], "ダブリューエイチオーの発表", "whoの発表", "whoの発表"),
        (["人工知能学会"], "じんこうちのうがっかいの人", "人工知能学会の人", "人工知能学会の人"),
        (["音声認識=おんせいにんしき"], "音声認織の話", "おんせいにんしきの話", "おんせいにんしきの話"),
        (["GPT=ジーピーティー"], "gbtを使う", "ジーピーティーを使う", "ジーピーティーを使う")):
    index, v = add_vocabulary(entries, random_texts=2, alpha=None)
    assert add_guarded(index, v, plain, boosted) == want
assert not add_speech(np.full(16000, 0.005, np.float32), boosting.SPEECH_RMS, boosting.SPEECH_FRAME)
loud = np.zeros(16000, np.float32)
loud[8000:8480] = 0.1
assert add_speech(loud, boosting.SPEECH_RMS, boosting.SPEECH_FRAME)

# Vocabularies of every kind of word.
add_vocabulary(["逆瀬川=さかせがわ,サカセガワ", "東京都=とうきょうと", "佐々木=ささき", "大和=やまと", "有明=ありあけ,アリアケ",
                "スマートフォン=すまほ", "ヴァイオリン=ゔぁいおりん,ばいおりん", "ヶ月=かげつ,ゖげつ", "音声認識=おんせいにんしき",
                "ゟ=より", "゠=だぶるはいふん"],
               ["さかせがわさんはとうきょうとにすんでいます", "ササキさん、ヤマトの有明", "ばいおりんとゔぁいおりん", "3かげつ"])
add_vocabulary(["ChatGPT=チャットジーピーティー", "Claude Code=クロードコード,くろーど こーど", "Third Intelligence=サードインテリジェンス",
                "speech.cpp=スピーチシーピーピー", "ＡＩ=エーアイ", "Ｆｕｌｌ ｗｉｄｔｈ", "New  York=ニュー ヨーク,にゅー\u3000よーく",
                "GPT-4o=ジーピーティーフォーオー", "iPhone 17=アイフォーン17,アイフォーン１７", "AI", "MAIN", "v1.0=ブイワンテンゼロ",
                "C++=シープラプラ", "R&D"],
               ["chatgpt と claude code", "ChatGPTs", "aimain", "AI MAIN", "ai2", "the AI's", "v 1 . 0", "speech . cpp",
                "full width", "ｆｕｌｌｗｉｄｔｈ", "new york", "newyork", "iphone17", "gpt - 4 o", "c + +", "r&d", "R & D"])
add_vocabulary(["ΣΟΦΙΑ=ソフィア", "Σίσυφος=シーシュポス", "ΟΔΥΣΣΕΥΣ", "ΑΣ.Β", "ΑΣ'", "ΑΣ\u0301", "Σ", "ΣΑ", "ΑΣΑ",
                "Straße=シュトラーセ", "ẞ", "Ǆemal", "ǅ=どぜ", "Ꭰ Cherokee=チェロキー", "Kelvin=ケルビン",
                "Ångström=オングストローム", "Ωmega", "ı", "ﬃ", "ŉ", "ΑΣ:Β", "AΣ\u00ad"],
               ["σοφια", "ΣΟΦΙΑ", "οδυσσευς", "οδυσσευσ", "ας.β", "ασ.β", "kelvin", "KELVIN", "straße", "STRASSE", "ß",
                "ǆemal", "ǅ", "ꭰ cherokee", "ångström", "ωmega", "ΩMEGA"])
add_vocabulary(["İstanbul=イスタンブール", "İ", "Dİ=ディー", "KİM", "i\u0307stanbul"],
               ["İstanbul", "i\u0307stanbul", "istanbul", "İSTANBUL", "dİ", "Dİx", "aİ", "kim", "KİM", "kİm"])
add_vocabulary(["cafe\u0301=カフェ", "café=キャフェ", "Pokémon=ポケモン", "ハ\u3099ス=ばす", "e\u0301\u0301", "a\u0308\u0304",
                "か\u3099っこう=学校", "\u0301", "Ａ\u030a"],
               ["café", "cafe\u0301", "バス", "ハ\u3099ス", "がっこう", "pokemon", "pokémon", "ǟ", "Å"])
add_vocabulary(["Haas=ハース", "Haas=ハース", " Haas=ハウス,Haas, Haas ", "Haas=", "AI=,,", "x=, ,\u3000", "東京=東京,とうきょう,東京",
                "a=b=c", "Haas=はーす", "y=,", "z=z", "q=Q"],
               ["ハウス", "はーす", "b=c", "とうきょう", "Q", "q", "x", "y z"])
add_vocabulary(["2026年=にせんにじゅうろくねん", "第3回=だいさんかい", "①番=いちばん", "x²=エックスじじょう", "٣=さん",
                "Ｗｉ－Ｆｉ=ワイファイ", "COVID-19=コビッドナインティーン", "ハースjaバージョン1.0", "5G=ファイブジー", "１０月"],
               ["２０２６年", "2026 年", "第 3 回", "① 番", "x ²", "wi-fi", "Wi - Fi", "covid 19", "covid-19", "5g", "5 G",
                "10月", "１０ 月"])
add_vocabulary(["Haas=ハース", "ハウス=ハース", "House=ハウス"], ["ハース", "ハウス", "house", "haas"])
add_vocabulary(["AI=エーアイ", "AIモデル=エーアイモデル", "モデル"], ["エーアイモデル", "エーアイ モデル", "ai", "モデル", "aiモデルモデル"])
add_vocabulary(["ﾊｰｽ=ハース", "ｱｲ", "ﾃﾞｰﾀ=でーた"], ["ﾊｰｽ", "ハース", "ｱｲ", "ﾃﾞｰﾀ", "データ"])
add_vocabulary(["Haas=ハ ース,ハ\tース,ハ\u3000ース", "Big Data=ビッグ データ", "a b c", "東 京"],
               ["ハース", "ハ ース", "big data", "bigdata", "abc", "a  b\u3000c", "東京", "東\u3000京"])
# The separators of an entry: ＝ as =, the first of either dividing the written form from the readings, and 、 and ， as
# ",", which divide nothing in a written form.
_, v = add_vocabulary(["Haas＝ハウス、ハス，ハァス", "x＝", "a=b＝c", "b＝c=d", "y＝、，", "東京、都=とうきょうと", "z，w＝ぜっと,ゼット、",
                       "Ｑ＝きゅー，ｑ", "ｃ=し、", "、=てん", "AB＝"],
                      ["ハス", "ハァス", "東京、都", "とうきょうと", "ぜっと", "きゅー", "b＝c", "c=d", "てん", "し"])
assert v.words["Haas"] == ("ハウス", "ハス", "ハァス") and v.words["a"] == ("b＝c",) and v.words["b"] == ("c=d",)
assert v.words["y"] == () and v.words["東京、都"] == ("とうきょうと",) and v.words["z，w"] == ("ぜっと", "ゼット")
# Kana: a reading or written form in hiragana matches either kana, one in katakana katakana alone, and one of both kana
# its own spelling and the katakana of it.
_, v = add_vocabulary(["Haas=ハース", "有難う=ありがとう", "東京=とうキョウ", "ゔぁ", "ヴィ=ゔぃ", "ゟ=より", "ヿ=こと", "ゝ", "ヽ=ゝ",
                       "ほげ=ホゲ,ほげ", "カ゚=か゚"],
                      ["はーす", "ハース", "アリガトウ", "ありがとう", "アリガとう", "とうキョウ", "トウキョウ", "とうきょう", "ヴァ",
                       "ゔぁ", "ゔぃ", "ヴィ", "ヨリ", "より", "ゟ", "コト", "ゝゝ", "ヽ", "ほげホゲ", "カ゚", "か゚"])
assert v.find("はーす") == [] and v.find("ハース") == [(0, 3, "Haas")]
assert v.find("アリガトウ") == [(0, 5, "有難う")] and v.find("アリガとう") == []
assert v.find("トウキョウ") == [(0, 5, "東京")] and v.find("とうきょう") == []
# Katakana words: a katakana form is not found inside a longer katakana word, a ー extending katakana is part of it, and
# one extending hiragana (えー) or following anything else is not; a hiragana form is bounded by nothing. A form that
# starts with ー is bounded at its end alone, so that it is found after a katakana letter.
_, v = add_vocabulary(["Haas=ハース", "Car=カー", "Note=ノート", "ガス", "ー=ちょうおん", "コーヒー=こーひー", "ラ"],
                      ["ハースト", "スーパーハース", "えーハース", "えーーハース", "あーハース", "ハーハース", "ーハース", "ハース・ノート",
                       "ハースーノート", "カーテン", "カーー", "カー", "スカー", "ノートーです", "ガスヽ", "ガスヾ", "ガスヷ", "ヺガス",
                       "ｶﾞｽガス", "ガスｶﾞｽ", "こーひーカップ", "コーヒーカップ", "カップこーひー", "ー", "ーー", "アー", "ラララ",
                       "ラ ラ", "ら", "えらー", "ラ。"])
assert v.find("ハースト") == [] and v.find("スーパーハース") == [] and v.find("えーハース") == [(1, 2, "ー"), (2, 5, "Haas")]
assert v.find("アー") == [(1, 2, "ー")]
assert v.find("ハーハース") == [] and v.find("ハース・ノート") == [(0, 3, "Haas"), (4, 7, "Note")]
assert v.find("カーテン") == [] and v.find("こーひーカップ") == [(0, 4, "コーヒー")] and v.find("コーヒーカップ") == []
assert v.find("ラララ") == [] and v.find("ラ ラ") == [(0, 1, "ラ"), (2, 3, "ラ")]

# Each of every vocabulary above alone, so that a word is found without the others.
for entries in [e for case in list(vocabularies) for e in case["entries"]]:
    add_vocabulary([entries], random_texts=4)
add_refused(["=ハース"])
add_refused(["＝ハース"])
add_refused(["Haas", "　＝ハース"])

# Vocabularies of as many words without an alpha, whose alpha default_alpha() gives by their number.
for count in (1, 20, 21, 170, 171, 500, 1000):
    _, v = add_vocabulary([f"w{i}=だぶりゅー{i}" for i in range(count)], ["w1とだぶりゅー2", "W0"], alpha=None, random_texts=3)
    assert v.alpha == default_alpha(count)
_, v = add_vocabulary([f"w{i}" for i in range(30)] + [f"w{i}=だぶりゅー" for i in range(10)], ["w1"], alpha=None, random_texts=3)
assert v.alpha == default_alpha(30)
add_refused(["Haas=ハース", "\u3000=x"])
add_refused(["\t\n"])
add_refused(["Haas", "="])

for text, readings in (("Haas", ["ハース", "はーす", "ハース"]), ("ΣΟΦΙΑ", ["ΣΟΦΙΑΣ", "ΑΣ ΑΣ"]), ("İ", ["İİ", "i"]),
                       ("x", []), ("ゔ", ["ゔぁ", "ゕゖ", "ゟ"]), ("ア", ["あ", "ア"]), ("Ａ", ["ａ", "A", "a"]),
                       ("東京", ["とうきょう", "トウキョウ", "とうキョウ", "とう きょう"])):
    spellings.append({"text": text, "readings": readings, "spellings": vocabulary.spellings(text, readings)})

# Plain and boosted texts: random ones over small alphabets, the boosted often the plain edited, and long ones.
ALPHABETS = [("ab", ["ab=ba"]), ("abc", ["ab", "c=cc"]), ("ハース", ["Haas=ハース"]), ("ハスのー", ["Haas=ハース", "ノハ=のは"]),
             ("ab ハ", ["aハ=ハa", "b"]), ("アイウ", ["イ", "アウ=ウア"]), ("aab", ["aab"]), ("あア ", ["ア=あ"]),
             ("ハス、。1.5", ["Haas=ハース", "1.5", "ス。=すまる"]), ("はハ阿aー,", ["Ha=はー", "阿a", "aaa=ハハハハ"])]
indexed = [(alphabet, *add_vocabulary(entries, random_texts=5)) for alphabet, entries in ALPHABETS]


def random_text(alphabet, n):
    return "".join(rng.choice(alphabet) for _ in range(n))


def edited(text, alphabet, words, edits):
    for _ in range(edits):
        at = rng.randint(0, len(text))
        piece = rng.choice(words) if words and rng.random() < 0.3 else random_text(alphabet, rng.randint(1, 3))
        kind = rng.random()
        if kind < 0.4:
            text = text[:at] + piece + text[at:]
        elif kind < 0.7:
            text = text[:at] + text[at + rng.randint(1, 3):]
        else:
            text = text[:at] + piece + text[at + rng.randint(1, 3):]
    return text


for _ in range(800):
    alphabet, index, v = rng.choice(indexed)
    plain = random_text(alphabet, rng.randint(0, 20))
    if rng.random() < 0.4:
        boosted = random_text(alphabet, rng.randint(0, 20))
    else:
        boosted = edited(plain, alphabet, list(v.spellings), rng.randint(1, 4))
    add_guarded(index, v, plain, boosted)
for _ in range(60):
    alphabet, index, v = rng.choice(indexed)
    plain = random_text(alphabet, rng.randint(100, 300))
    add_guarded(index, v, plain, edited(plain, alphabet, list(v.spellings), rng.randint(3, 10)))
# Each of the guard's limits at its bound and past it: a whole word inserted alone, of 2 characters and of 3; an edit 3
# characters and 4 longer than the plain text by script; and one that swallows 4 characters and 5 beyond its spoken
# length, by its length, its readings and its script. Clause punctuation inside the plain text and not in the boosted
# one, at its edge, between ASCII digits and full-width ones, and in a word that holds it.
for entries, plain, boosted, want in (
        (["ハス"], "今日です", "今日ハスです", "今日ハスです"), (["ハース"], "今日です", "今日ハースです", "今日です"),
        (["AB"], "今日です", "今日ABです", "今日ABです"), (["ABC"], "今日です", "今日ABCです", "今日です"),
        (["ハースト"], "今日はあです", "今日はハーストです", "今日はハーストです"),
        (["ハーストン"], "今日はあです", "今日はハーストンです", "今日はあです"),
        (["ハーストン"], "今日は阿です", "今日はハーストンです", "今日はハーストンです"),
        (["ハーストンズ"], "今日は阿です", "今日はハーストンズです", "今日は阿です"),
        (["ハス"], "今日はあいうえおかです", "今日はハスです", "今日はハスです"),
        (["ハス"], "今日はあいうえおかきです", "今日はハスです", "今日はあいうえおかきです"),
        (["ハス=はすのはなのいけ"], "今日はあいうえおかきくけこさしです", "今日はハスです", "今日はハスです"),
        (["ハス=はすのはなのいけ"], "今日はあいうえおかきくけこさしすです", "今日はハスです", "今日はあいうえおかきくけこさしすです"),
        (["AI"], "今日はあいうえおかきくけこです", "今日はAIです", "今日はAIです"),
        (["AI"], "今日はあいうえおかきくけこさです", "今日はAIです", "今日はあいうえおかきくけこさです"),
        (["ハース"], "今日はは、すです", "今日はハースです", "今日はは、すです"),
        (["ハース"], "今日はは。すです", "今日はハースです", "今日はは。すです"),
        (["ハース"], "今日はは?すです", "今日はハースです", "今日はは?すです"),
        (["ハース"], "今日はは！すです", "今日はハースです", "今日はは！すです"),
        (["ハース"], "今日はは，すです", "今日はハースです", "今日はハースです"),
        (["ハース"], "今日、はすです", "今日ハースです", "今日ハースです"),
        (["ハース"], "今日はは1.5すです", "今日はハースです", "今日はハースです"),
        (["ハース"], "今日はは1,0すです", "今日はハースです", "今日はハースです"),
        (["ハース"], "今日はは１.５すです", "今日はハースです", "今日はは１.５すです"),
        (["ハース"], "今日はは1.すです", "今日はハースです", "今日はは1.すです"),
        (["ハース"], "今日はは.5すです", "今日はハースです", "今日はは.5すです"),
        (["speech.cpp"], "今日はスピーチ、シーです", "今日はspeech.cppです", "今日はspeech.cppです"),
        (["speechcpp"], "今日はスピーチ、シーです", "今日はspeechcppです", "今日はスピーチ、シーです")):
    index, v = add_vocabulary(entries, random_texts=2, alpha=None)
    assert add_guarded(index, v, plain, boosted) == want, (entries, plain, boosted)
for plain, boosted in (("きょうはいいてんきですね", "きょうはハースいいてんきですね"), ("ai モデルを使う", "AIモデルを使う"),
                       ("はすさん、ありがとう", "ハースさん、アリガトウ"), ("ありがと", "ありがとう"), ("", "ハース"), ("ハース", ""),
                       ("はーす", "ハース"), ("あいもでる", "AIモデル"), ("haas", "ハース"), ("ハスのハスの", "ハースハース"),
                       ("ハスのです", "ハースのです"), ("のハス", "ハース"), ("ハ", "ハース"), ("ハースの", "ハース")):
    add_guarded(words_index, words, plain, boosted)

# Signals whose loudest frame is just at, and just under, the loudness they are given, for frames of every size NumPy's
# pairwise sum treats apart, and lengths around a frame's end.
gen = np.random.default_rng(0)


def at_the_edge(samples, frame):
    padded = np.pad(samples, (0, -samples.size % frame))
    loudest = np.sqrt((padded.reshape(-1, frame) ** 2).mean(axis=1)).max()
    assert add_speech(samples, float(loudest), frame)
    assert not add_speech(samples, float(np.nextafter(loudest, np.float32(np.inf))), frame)


for frame in (1, 3, 7, 8, 9, 16, 100, 128, 129, 136, 255, 256, 480, 481, 1000, 1024):
    for n in (1, frame - 1, frame, frame + 1, 3 * frame + 5):
        if n > 0:
            at_the_edge((gen.standard_normal(n) * gen.uniform(0.001, 0.1)).astype(np.float32), frame)
for n in (16000, 16001, 32000):
    samples = (gen.standard_normal(n) * 0.004).astype(np.float32)
    samples[gen.integers(0, n - 480):][:480] *= np.float32(3)
    at_the_edge(samples, boosting.SPEECH_FRAME)
rms, frame = boosting.SPEECH_RMS, boosting.SPEECH_FRAME
threshold = np.float32(rms)
for amplitude in (0.0119, np.nextafter(threshold, np.float32(0)), threshold, np.nextafter(threshold, np.float32(1)), 0.0121, 0.5):
    for n in (1, 479, 480, 481, 960, 1000):
        add_speech(np.full(n, amplitude, np.float32), rms, frame)
for n in (481, 959, 961, 1439, 16001):
    for loud in (1, 2, 10):
        for scale in (1 - 1e-7, 1, 1 + 1e-7):
            samples = np.zeros(n, np.float32)
            samples[n - loud:] = np.float32(rms * np.sqrt(frame / loud) * scale)
            add_speech(samples, rms, frame)
add_speech(np.zeros(0, np.float32), rms, frame)
add_speech(np.zeros(100, np.float32), 0.0, frame)
add_speech(np.zeros(100, np.float32), rms, frame)
add_speech(np.array([np.nan] * 480 + [0.0] * 480, np.float32), rms, frame)
add_speech(np.array([np.nan] * 480 + [0.5] * 480, np.float32), rms, frame)
add_speech(np.array([np.inf] + [0.0] * 479, np.float32), rms, frame)

# The stream's guard, added after every case above so that their random draws stay as they were. Each transcript gains
# unfinished() and word_run_start() at each position; each stream is a vocabulary, the guard, the texts of the two
# decodings after each step with whether there was speech and the text StreamGuard settles, and the same at the end.
unfinished_index, unfinished = add_vocabulary(["Haas=ハース", "Hearst=ハースト", "AI"], [
    "今日も", "今日は", "今日はハ", "今日はハース", "今日はハーストです", "ハスです", "my a", "my ai", "my ai.", "mai", "えーハース", "ハーー", "えーー", "ａｉ"],
    random_texts=40)
assert [unfinished.unfinished(t["text"]) for t in vocabularies[unfinished_index]["transcripts"][:10]] == [3, 3, 3, 3, 9, 4, 3, 3, 6, 3]
stream_guards = []


def add_stream(index, v, guard, steps, final):
    """Runs StreamGuard over `steps`, (plain, boosted, speech) after each step, and finishes with `final`; their texts."""
    g = boosting.StreamGuard(v, guard)
    updates = [[plain, boosted, speech, g.update(plain, boosted, speech)] for plain, boosted, speech in steps]
    end = [*final, g.finish(*final)]
    stream_guards.append({"vocabulary": index, "guard": guard, "updates": updates, "finish": end})
    return [u[3] for u in updates], end[3]


haas_index, haas = add_vocabulary(["Haas=ハース"], random_texts=0)
both = add_vocabulary(["AI", "freee=フリー"], random_texts=0)
spaced = add_vocabulary(["Car=カ ー"], random_texts=0)
tokyo = add_vocabulary(["東京=トウキョウ"], random_texts=0)
# The cases of Haas-ASR's tests/test_vocabulary.py, with the values they assert.
for (index, v), guard, steps, final, shown, text in (
        ((haas_index, haas), True, [("今日は", "今日は"), ("今日はハ", "今日はハー"), ("今日はハス", "今日はハース"), ("今日はハスです", "今日はハースです")],
         ("今日はハスです。", "今日はハースです。"), ["今日は", "今日は", "今日は", "今日はHaasです"], "今日はHaasです。"),
        ((haas_index, haas), True, [("今日は", "今日は"), ("今日ははい", "今日はハーい"), ("今日ははいそう", "今日はハーいそう")],
         ("今日ははいそう", "今日はハーいそう"), ["今日は", "今日は", "今日ははいそう"], "今日ははいそう"),
        ((haas_index, haas), False, [], ("ははい", "ハーい"), [], "ハーい"),
        (both, True, [("th", "th"), ("thai", "thai")], ("thai です", "thai です"), ["", ""], "thai です"),
        (both, True, [("the ", "the "), ("the ai", "the ai")], ("the ai です", "the ai です"), ["the ", "the "], "the AI です"),
        (both, True, [("フリー", "フリー"), ("フリーダム", "フリーダム")], ("フリーダムです", "フリーダムです"), ["", ""], "フリーダムです"),
        (both, True, [("フリー", "フリー"), ("フリーです", "フリーです")], ("フリーです", "フリーです"), ["", "freeeです"], "freeeです"),
        ((haas_index, haas), True, [("えーハスです", "えーハースです")], ("えーハスです。", "えーハースです。"), ["えーHaasです"], "えーHaasです。"),
        (spaced, True, [("このカ ード", "このカ ード")], ("このカ ードです", "このカ ードです"), ["このCar"], "このCarドです"),
        (tokyo, True, [("あでっうで", "あトウキョウで"), ("あでっうでです", "あトウキョウでです")], ("あでっうでです", "あトウキョウでです"), ["あ", "あ東京でです"],
         "あ東京でです"),
        ((haas_index, haas), True, [("ハースです", "ハーズです"), ("ハースですよね", "ハーズですよね")], ("ハースですよね", "ハーズですよね"),
         ["", "Haasですよね"], "Haasですよね"),
        ((haas_index, haas), True, [("今日\ufffd", "今日\ufffd")], ("今日は", "今日は"), ["今日"], "今日は")):
    assert add_stream(index, v, guard, [(p, b, True) for p, b in steps], (*final, True)) == (shown, text), (steps, final)
assert add_stream(haas_index, haas, True, [], ("ハス", "ハース", False)) == ([], "ハス")
# Random streams: two texts over a small alphabet, the boosted often the plain edited, read as they grow after each step,
# now and then with a character still being decoded at the end, with speech from some step on, and the stream's own
# texts at the end; the guarded and unguarded.
for _ in range(600):
    alphabet, index, v = rng.choice(indexed)
    plain = random_text(alphabet, rng.randint(0, 30))
    boosted = random_text(alphabet, rng.randint(0, 30)) if rng.random() < 0.2 else edited(plain, alphabet, list(v.spellings), rng.randint(0, 4))
    steps, p, b = [], 0, 0
    heard = rng.random() < 0.5
    for _ in range(rng.randint(0, 12)):
        p, b = min(len(plain), p + rng.randint(0, 4)), min(len(boosted), b + rng.randint(0, 4))
        half = "\ufffd" if rng.random() < 0.1 else ""
        heard = heard or rng.random() < 0.2
        steps.append((plain[:p] + half, boosted[:b] + half, heard))
    add_stream(index, v, rng.random() < 0.8, steps, (plain, boosted, heard or rng.random() < 0.5))
for c in vocabularies:
    v = Vocabulary.parse(c["entries"], alpha=c["alpha"])
    for t in c["transcripts"]:
        t["unfinished"] = v.unfinished(t["text"])
        t["runs"] = [vocabulary.word_run_start(t["text"], pos) for pos in range(len(t["text"]) + 1)]

alphas = {**default_alpha_settings(), "alphas": [[words, default_alpha(words)] for words in range(2001)]}
os.makedirs(sys.argv[1], exist_ok=True)
path = os.path.join(sys.argv[1], "vocabulary-cases.json")
cases = {"frame": boosting.SPEECH_FRAME, "rms": boosting.SPEECH_RMS, "default_alpha": alphas, "vocabularies": vocabularies,
         "refused": refused, "spellings": spellings, "guarded": guarded, "has_speech": speech, "stream_guards": stream_guards}
with open(path, "w", encoding="utf-8") as f:
    json.dump(cases, f, ensure_ascii=False)
print(len(alphas["alphas"]), "alphas,", len(vocabularies), "vocabularies with", sum(len(v["transcripts"]) for v in vocabularies), "transcripts,", len(refused),
      "refused,", len(spellings), "spellings,", len(guarded), "guarded,", len(speech), "has_speech,", len(stream_guards), "stream guards ->", path)
