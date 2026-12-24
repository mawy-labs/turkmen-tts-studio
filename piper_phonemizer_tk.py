#!/usr/bin/env python3
"""Authentic Turkmen G2P -> IPA phonemizer for Piper (VITS) and Matcha-TTS.

Powered directly by RHVoice's Turkmen FSTs (`g2g.fst`, `g2p.fst`) and user dictionary
overrides (`turkmen_fixes.txt`), so Piper and Matcha receive explicit phonemic vowel
length (`ɑː` vs `ɑ`, `iː` vs `i`, `æː` vs `æ`, etc.), lexical stress (`ˈ`), and
authentic Turkmen interdental `θ`/`ð` vs loanword alveolar `s`/`z`.

Falls back gracefully to deterministic Turkmen letter-to-IPA rules if RHVoice FSTs
are unavailable (e.g. on Colab if copied standalone without ~/.local/opt/rhvoice).
"""

from __future__ import annotations

import functools
import re
import struct
from pathlib import Path

RHVOICE_TK_DIR = Path.home() / ".local/opt/rhvoice/data/languages/Turkmen"
RHVOICE_FIXES = Path.home() / ".local/opt/rhvoice/config/dicts/Turkmen/turkmen_fixes.txt"

# Map RHVoice Turkmen phoneme names -> canonical IPA (Piper/Matcha compatible)
RHV_TO_IPA: dict[str, str] = {
    # Short vowels
    "a": "ɑ",
    "e": "e",
    "i": "i",
    "o": "o",
    "u": "u",
    "y": "ɯ",
    "ae": "æ",
    "ox": "ø",
    "ux": "y",
    "ax": "ə",
    # Long vowels (explicit IPA length mark ː)
    "aa": "ɑː",
    "ee": "eː",
    "ii": "iː",
    "oo": "oː",
    "uu": "uː",
    "yy": "ɯː",
    "aae": "æː",
    "oox": "øː",
    "uux": "yː",
    # Consonants
    "m": "m",
    "n": "n",
    "ng": "ŋ",
    "p": "p",
    "t": "t",
    "k": "k",
    "b": "b",
    "d": "d",
    "g": "ɢ",
    "gv": "ɡ",
    "ts": "t͡s",
    "tsh": "t͡ʃ",
    "dzh": "d͡ʒ",
    "th": "θ",
    "dh": "ð",
    "s": "s",
    "z": "z",
    "sh": "ʃ",
    "zh": "ʒ",
    "f": "f",
    "vv": "v",
    "v": "β",
    "bw": "β",
    "h": "h",
    "hh": "x",
    "l": "l",
    "r": "r",
    "j": "j",
}

FALLBACK_CHAR_IPA: dict[str, str] = {
    "a": "ɑ", "ä": "æ", "b": "b", "ç": "t͡ʃ", "d": "d", "e": "e",
    "f": "f", "g": "ɡ", "h": "h", "i": "i", "j": "d͡ʒ", "ž": "ʒ",
    "k": "k", "l": "l", "m": "m", "n": "n", "ň": "ŋ", "o": "o",
    "ö": "ø", "p": "p", "r": "r", "s": "θ", "ş": "ʃ", "t": "t",
    "u": "u", "ü": "y", "w": "β", "y": "ɯ", "ý": "j", "z": "ð",
    "c": "t͡s", "v": "v", "q": "k", "x": "x",
}

TOKEN_RE = re.compile(r"([A-Za-zÄäÖöÜüÝýŇňŞşŽžÇç]+|[,\.\?\!:;—–\-]+)")
VOWEL_BASES = {"a", "e", "i", "o", "u", "y", "ae", "ox", "ux", "ax",
               "aa", "ee", "ii", "oo", "uu", "yy", "aae", "oox", "uux"}


class _RHVoiceFST:
    """Minimal pure-Python loader & transducer for RHVoice binary .fst files."""

    def __init__(self, path: Path) -> None:
        data = path.read_bytes()
        pos = 0
        num_sym = struct.unpack_from(">H", data, pos)[0]
        pos += 2
        self.id_to_sym: dict[int, str] = {0: "", 1: "<OTHER>"}
        self.sym_to_id: dict[str, int] = {}
        for i in range(num_sym):
            ln = data[pos]
            pos += 1
            s = data[pos : pos + ln].decode("utf-8")
            pos += ln
            sid = i + 2
            self.id_to_sym[sid] = s
            self.sym_to_id[s] = sid

        num_states = struct.unpack_from(">I", data, pos)[0]
        pos += 4
        self.final: list[bool] = [False] * num_states
        self.arcs: list[dict[int, list[tuple[int, int]]]] = []
        for st in range(num_states):
            self.final[st] = bool(data[pos])
            pos += 1
            num_arcs = struct.unpack_from(">I", data, pos)[0]
            pos += 4
            by_in: dict[int, list[tuple[int, int]]] = {}
            for _ in range(num_arcs):
                nxt, in_id, out_id = struct.unpack_from(">IHH", data, pos)
                pos += 8
                by_in.setdefault(in_id, []).append((nxt, out_id))
            self.arcs.append(by_in)

    def translate(self, tokens: list[str], max_steps: int = 8000) -> list[str] | None:
        n = len(tokens)
        visited: set[tuple[int, int]] = set()
        out_stack: list[str] = []
        steps = 0

        def dfs(st: int, idx: int) -> bool:
            nonlocal steps
            steps += 1
            if steps > max_steps:
                return False
            key = (st, idx)
            if key in visited:
                return False
            visited.add(key)
            if idx == n and self.final[st]:
                return True
            arcs = self.arcs[st]
            if idx < n:
                tok = tokens[idx]
                in_id = self.sym_to_id.get(tok, 1)
                for nxt, out_id in arcs.get(in_id, ()):
                    out_sym = tok if out_id == 1 else self.id_to_sym[out_id]
                    if out_sym:
                        out_stack.append(out_sym)
                    if dfs(nxt, idx + 1):
                        return True
                    if out_sym:
                        out_stack.pop()
                if in_id != 1:
                    for nxt, out_id in arcs.get(1, ()):
                        out_sym = tok if out_id == 1 else self.id_to_sym[out_id]
                        if out_sym:
                            out_stack.append(out_sym)
                        if dfs(nxt, idx + 1):
                            return True
                        if out_sym:
                            out_stack.pop()
            for nxt, out_id in arcs.get(0, ()):
                out_sym = self.id_to_sym[out_id]
                if out_sym:
                    out_stack.append(out_sym)
                if dfs(nxt, idx):
                    return True
                if out_sym:
                    out_stack.pop()
            return False

        return out_stack if dfs(0, 0) else None


class TurkmenPhonemizer:
    """Thread-safe Turkmen text -> IPA phonemizer backed by RHVoice FSTs + user overrides."""

    def __init__(self, tk_dir: Path = RHVOICE_TK_DIR, fixes_path: Path = RHVOICE_FIXES) -> None:
        self.g2g: _RHVoiceFST | None = None
        self.g2p: _RHVoiceFST | None = None
        self.exact_fixes: dict[str, str] = {}
        self.prefix_fixes: list[tuple[str, str]] = []

        g2g_p = tk_dir / "g2g.fst"
        g2p_p = tk_dir / "g2p.fst"
        if g2g_p.is_file() and g2p_p.is_file():
            self.g2g = _RHVoiceFST(g2g_p)
            self.g2p = _RHVoiceFST(g2p_p)

        if fixes_path.is_file():
            self._load_fixes(fixes_path)

    def _load_fixes(self, path: Path) -> None:
        for raw in path.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith(";") or "=" not in line:
                continue
            lhs, rhs = line.split("=", 1)
            lhs = lhs.strip().lower()
            rhs = rhs.strip().lower()
            if not lhs or not rhs:
                continue
            if rhs.endswith("*"):
                self.prefix_fixes.append((lhs, rhs[:-1]))
            else:
                self.exact_fixes[lhs] = rhs
        # Match longest prefix first
        self.prefix_fixes.sort(key=lambda pair: len(pair[0]), reverse=True)

    def _apply_dict_override(self, word_lower: str) -> str | None:
        if word_lower in self.exact_fixes:
            return self.exact_fixes[word_lower]
        for stem, repl in self.prefix_fixes:
            if word_lower.startswith(stem):
                return repl + word_lower[len(stem) :]
        return None

    def _tokens_for_g2p(self, g2g_str: str) -> list[str]:
        """Split a g2g string into tokens recognized by g2p.fst (preserving `||`)."""
        out: list[str] = []
        i = 0
        while i < len(g2g_str):
            if g2g_str[i : i + 2] == "||":
                out.append("||")
                i += 2
            else:
                out.append(g2g_str[i])
                i += 1
        return out

    def _rhv_phones_to_ipa(self, phones: list[str], mark_stress: bool = True) -> str:
        ipa_parts: list[str] = []
        for tok in phones:
            if not tok.startswith("/"):
                continue
            body = tok[1:]
            stressed = False
            if body.endswith("1"):
                stressed = True
                body = body[:-1]
            elif body.endswith("0"):
                body = body[:-1]
            sym = RHV_TO_IPA.get(body)
            if not sym:
                continue
            if mark_stress and stressed and body in VOWEL_BASES:
                ipa_parts.append("ˈ" + sym)
            else:
                ipa_parts.append(sym)
        return "".join(ipa_parts)

    @functools.lru_cache(maxsize=16384)
    def word_to_ipa(self, word: str, mark_stress: bool = True) -> str:
        w = word.lower()
        if self.g2g is not None and self.g2p is not None:
            override = self._apply_dict_override(w)
            if override is not None:
                # Overridden words bypass g2g so long-vowel / alveolar fixes stick
                gp = self.g2p.translate(self._tokens_for_g2p(override))
                if gp is None:
                    gp = self.g2p.translate(self._tokens_for_g2p(override + "||"))
            else:
                gg = self.g2g.translate(list(w))
                gp = self.g2p.translate(gg) if gg else None
            if gp:
                ipa = self._rhv_phones_to_ipa(gp, mark_stress=mark_stress)
                if ipa:
                    return ipa

        # Clean deterministic fallback
        return "".join(FALLBACK_CHAR_IPA.get(ch, "") for ch in w)

    def text_to_ipa(self, text: str, mark_stress: bool = True) -> str:
        parts: list[str] = []
        for match in TOKEN_RE.finditer(text):
            tok = match.group(1)
            if tok[0].isalpha():
                ipa = self.word_to_ipa(tok, mark_stress=mark_stress)
                if ipa:
                    parts.append(ipa)
            else:
                # Normalize em-dash / en-dash to comma pause; keep core prosodic punctuation
                p = tok.replace("—", ",").replace("–", ",")
                if p == "-":
                    continue
                if parts:
                    parts[-1] = parts[-1] + p
                else:
                    parts.append(p)
        return " ".join(parts)


_SINGLETON: TurkmenPhonemizer | None = None


def get_phonemizer() -> TurkmenPhonemizer:
    global _SINGLETON
    if _SINGLETON is None:
        _SINGLETON = TurkmenPhonemizer()
    return _SINGLETON


def text_to_ipa(text: str, mark_stress: bool = True) -> str:
    return get_phonemizer().text_to_ipa(text, mark_stress=mark_stress)


if __name__ == "__main__":
    samples = [
        "Dagyň başyna çykdym.",
        "Sen onuň ýanyna baryp, bolan ýagdaýy aýt.",
        "Bizde bu gün täze serwer we smartfon bar.",
        "Bagyň içinde inipdir, gülýär.",
        "Tüweleme! Ahyry şowly çykdy!",
    ]
    ph = get_phonemizer()
    for s in samples:
        print(f"TXT: {s}")
        print(f"IPA: {ph.text_to_ipa(s)}\n")
