"""Language detection for CJK text: Japanese / Traditional Chinese / Simplified Chinese."""
from __future__ import annotations

from functools import lru_cache

LANGS = ("ja", "zh-Hant", "zh-Hans")


@lru_cache(maxsize=1)
def _t2s():
    import opencc
    return opencc.OpenCC("t2s")


@lru_cache(maxsize=1)
def _s2t():
    import opencc
    return opencc.OpenCC("s2t")


def han_count(text: str) -> int:
    return sum(1 for c in text if "一" <= c <= "鿿" or "㐀" <= c <= "䶿")


def kana_ratio(text: str) -> float:
    kana = sum(1 for c in text if "぀" <= c <= "ヿ" and c not in "・ー")
    han = han_count(text)
    return kana / max(1, kana + han)


def trad_simp_scores(text: str) -> tuple[int, int]:
    """(# chars that are traditional-only, # chars that are simplified-only)."""
    han = "".join(c for c in text if "一" <= c <= "鿿")
    if not han:
        return 0, 0
    s = _t2s().convert(han)
    t = _s2t().convert(han)
    trad = sum(1 for a, b in zip(han, s) if a != b)
    simp = sum(1 for a, b in zip(han, t) if a != b)
    return trad, simp


def detect(text: str) -> str | None:
    """Return 'ja', 'zh-Hant', 'zh-Hans' or None when there is no CJK text."""
    han = han_count(text)
    if kana_ratio(text) > 0.05:
        return "ja"
    if han < 2:
        return None
    trad, simp = trad_simp_scores(text)
    if trad == simp == 0:
        return "zh-Hant"  # only characters shared by both scripts; ambiguous
    return "zh-Hant" if trad >= simp else "zh-Hans"


def looks_traditional(text: str) -> bool:
    trad, simp = trad_simp_scores(text)
    return trad > simp


@lru_cache(maxsize=2)
def _other_only(direction: str) -> frozenset:
    """Characters that exist only in the other script: they have a conversion entry and are not
    among their own candidates (里 -> 裏/里 is valid in both scripts, 项 -> 項 is not)."""
    import os
    import opencc
    fname = {"s2t": "STCharacters.txt", "t2s": "TSCharacters.txt"}[direction]
    path = os.path.join(os.path.dirname(opencc.__file__), "dictionary", fname)
    out = set()
    with open(path, encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) == 2 and len(parts[0]) == 1 and parts[0] not in parts[1].split():
                out.add(parts[0])
    return frozenset(out)


def normalize_script(text: str, language: str | None) -> str:
    """Fix single misread characters in the 'other' Chinese script.

    The recognition model reads both scripts, so a Traditional page sometimes comes back with an
    occasional Simplified form (项目 for 項目) and vice versa. On a page whose language is known,
    only characters that cannot belong to the page's script are converted (using OpenCC's phrase
    context to pick the right form); everything else is left untouched.
    """
    if language == "zh-Hant":
        conv, other = _s2t(), _other_only("s2t")
    elif language == "zh-Hans":
        conv, other = _t2s(), _other_only("t2s")
    else:
        return text
    if not any(c in other for c in text):
        return text
    converted = conv.convert(text)
    if len(converted) != len(text):
        return text
    return "".join(c if o in other else o for o, c in zip(text, converted))
