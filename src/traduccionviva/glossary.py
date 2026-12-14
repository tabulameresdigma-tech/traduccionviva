"""Glosario de junta, reglas de corrección y comparador fonético/difuso local."""

from __future__ import annotations

import json
import os
import re
import sys
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from pathlib import Path

_TERM_SPLIT_RE = re.compile(r"[,;\n]+")
_RULE_SPLIT_RE = re.compile(r"\s*(?:->|=>|=)\s*", flags=re.ASCII)
_WORD_EDGE_RE = re.compile(r"^([^\w']*)([\w'-]+)([^\w']*)$", flags=re.UNICODE)
_TOKEN_SCAN_RE = re.compile(r"\S+")

# Palabras funcionales muy frecuentes en inglés que nunca deben reemplazarse por
# similitud fonética contra el glosario (evita falsos positivos como "for" -> "fork").
_ENGLISH_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "been",
        "being",
        "but",
        "by",
        "can",
        "could",
        "did",
        "do",
        "does",
        "doing",
        "done",
        "for",
        "from",
        "get",
        "getting",
        "got",
        "had",
        "has",
        "have",
        "having",
        "he",
        "her",
        "here",
        "hers",
        "him",
        "his",
        "how",
        "i",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "just",
        "like",
        "make",
        "may",
        "me",
        "more",
        "most",
        "my",
        "no",
        "not",
        "now",
        "of",
        "on",
        "one",
        "only",
        "or",
        "other",
        "our",
        "out",
        "over",
        "really",
        "right",
        "said",
        "same",
        "say",
        "see",
        "she",
        "should",
        "so",
        "some",
        "take",
        "than",
        "that",
        "the",
        "their",
        "them",
        "then",
        "there",
        "these",
        "they",
        "thing",
        "think",
        "this",
        "those",
        "time",
        "to",
        "too",
        "two",
        "up",
        "us",
        "use",
        "very",
        "want",
        "was",
        "way",
        "we",
        "well",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "will",
        "with",
        "would",
        "yeah",
        "yes",
        "you",
        "your",
    }
)


@dataclass(slots=True)
class WordObservation:
    """Palabra transcrita con su confianza estimada por Whisper."""

    text: str
    probability: float = 1.0


@dataclass(slots=True)
class CorrectionEvent:
    """Registro de una corrección aplicada (útil para diagnóstico y pruebas)."""

    source: str
    replacement: str
    reason: str
    score: float = 1.0


@dataclass(slots=True)
class CorrectionResult:
    """Texto corregido y detalle de cambios realizados."""

    text: str
    events: list[CorrectionEvent] = field(default_factory=list)


def default_settings_path() -> Path:
    """Ruta estándar para guardar preferencias locales de usuario."""
    if sys.platform.startswith("win"):
        base = Path(os.environ.get("APPDATA") or (Path.home() / "AppData" / "Roaming"))
        return base / "TraduccionViva" / "settings.json"
    xdg = os.environ.get("XDG_CONFIG_HOME")
    base = Path(xdg) if xdg else (Path.home() / ".config")
    return base / "traduccionviva" / "settings.json"


def load_user_settings(path: Path | None = None) -> dict[str, object]:
    """Carga preferencias persistidas si existen; devuelve {} ante ausencia o error."""
    target = path or default_settings_path()
    if not target.exists():
        return {}
    try:
        data = json.loads(target.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def save_user_settings(data: dict[str, object], path: Path | None = None) -> bool:
    """Guarda preferencias de usuario en JSON UTF-8 de forma segura."""
    target = path or default_settings_path()
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(data, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        return True
    except OSError:
        return False


def parse_glossary_terms(raw_text: str) -> list[str]:
    """Extrae términos únicos desde texto separado por comas, punto y coma o saltos de línea."""
    if not raw_text:
        return []
    seen: set[str] = set()
    terms: list[str] = []
    for piece in _TERM_SPLIT_RE.split(raw_text):
        cleaned = " ".join(piece.split()).strip()
        if not cleaned:
            continue
        key = cleaned.lower()
        if key not in seen:
            seen.add(key)
            terms.append(cleaned)
    return terms


def parse_correction_rules(raw_text: str) -> list[tuple[str, str]]:
    """Parsea reglas explícitas del tipo `incorrecto -> correcto` (una por línea)."""
    if not raw_text:
        return []
    rules: list[tuple[str, str]] = []
    seen: set[str] = set()
    for line in raw_text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        parts = _RULE_SPLIT_RE.split(stripped, maxsplit=1)
        if len(parts) != 2:
            continue
        src = " ".join(parts[0].split()).strip()
        dst = " ".join(parts[1].split()).strip()
        if not src or not dst:
            continue
        key = src.lower()
        if key not in seen:
            seen.add(key)
            rules.append((src, dst))
    # Reglas más largas primero para que frases multi-palabra ganen sobre palabras sueltas.
    rules.sort(key=lambda pair: len(pair[0]), reverse=True)
    return rules


def build_initial_prompt(
    glossary_terms: list[str],
    recent_sentences: list[str],
    max_chars: int = 240,
) -> str | None:
    """Construye un `initial_prompt` compacto para guiar a Whisper con vocabulario y contexto."""
    parts: list[str] = []

    if glossary_terms:
        vocab_budget = max_chars // 2 if recent_sentences else max_chars
        selected: list[str] = []
        used = 0
        for term in glossary_terms:
            addition = len(term) + (2 if selected else 0)
            if used + addition > vocab_budget:
                break
            selected.append(term)
            used += addition
        if selected:
            parts.append(", ".join(selected) + ".")

    if recent_sentences:
        remaining = max_chars - sum(len(p) + 1 for p in parts)
        if remaining > 24:
            tail = " ".join(s.strip() for s in recent_sentences[-2:] if s.strip())
            if len(tail) > remaining:
                tail = tail[-remaining:].lstrip()
                # Evita empezar a mitad de una palabra al recortar por la izquierda.
                space_idx = tail.find(" ")
                if 0 < space_idx < len(tail) - 12:
                    tail = tail[space_idx + 1 :]
            if tail:
                parts.append(tail)

    prompt = " ".join(parts).strip()
    return prompt or None


def build_hotwords(glossary_terms: list[str], max_terms: int = 40) -> str | None:
    """Formatea términos clave para el parámetro `hotwords` de faster-whisper."""
    if not glossary_terms:
        return None
    picked = glossary_terms[:max_terms]
    return " ".join(picked).strip() or None


def is_prompt_echo(transcript: str, prompt: str | None) -> bool:
    """Detecta si Whisper devolvió como alucinación el propio `initial_prompt`."""
    if not transcript or not prompt:
        return False
    norm_t = re.sub(r"[^a-z0-9\s]", "", transcript.lower()).strip()
    norm_p = re.sub(r"[^a-z0-9\s]", "", prompt.lower()).strip()
    if not norm_t or not norm_p:
        return False
    if norm_t == norm_p:
        return True
    # Si la transcripción es una copia exacta del prefijo de vocabulario (> 20 chars)
    if len(norm_t) >= 20 and norm_t in norm_p:
        return True
    return False


def _collapse_repeats(text: str) -> str:
    if not text:
        return ""
    out = [text[0]]
    for ch in text[1:]:
        if ch != out[-1]:
            out.append(ch)
    return "".join(out)


def phonetic_key(word: str, accent_tolerant: bool = False) -> str:
    """Genera una clave fonética en inglés optimizada para confusiones frecuentes de acento.

    En modo `accent_tolerant=True`, colapsa confusiones habituales en inglés indio y otros
    acentos no nativos: v/w, th/t/d, p/b, k/g, f/v, s/z/sh y reducciones vocálicas.
    """
    w = re.sub(r"[^a-z0-9]", "", word.lower())
    if not w:
        return ""

    # Reglas ortográficas comunes del inglés
    replacements = (
        ("tion", "xn"),
        ("sion", "xn"),
        ("tial", "xl"),
        ("cial", "xl"),
        ("ough", "o"),
        ("eigh", "a"),
        ("igh", "i"),
        ("ph", "f"),
        ("gh", ""),
        ("kn", "n"),
        ("wr", "r"),
        ("wh", "w"),
        ("ck", "k"),
        ("qu", "kw"),
        ("ch", "x"),
        ("sh", "x"),
        ("th", "t"),
        ("dh", "d"),
        ("sch", "sk"),
        ("dg", "j"),
        ("ce", "se"),
        ("ci", "si"),
        ("cy", "sy"),
        ("ge", "je"),
        ("gi", "ji"),
        ("gy", "jy"),
    )
    for old, new in replacements:
        w = w.replace(old, new)

    w = w.replace("c", "k").replace("q", "k").replace("z", "s")
    # 'y' funciona como vocal en posición media/final
    if len(w) > 1:
        w = w[0] + w[1:].replace("y", "i")

    # Quita 'e' muda final antes de normalizar vocales (ej. "cache" -> "cach" == "cash")
    if len(w) > 2 and w.endswith("e") and not w.endswith(("ee", "ie")):
        w = w[:-1]

    if accent_tolerant:
        # Confusiones típicas de acento indio / no nativo:
        # v <-> w, t <-> d (retroflejas), p <-> b, k <-> g, j <-> z/s, vocales cortas
        w = (
            w.replace("w", "v")
            .replace("d", "t")
            .replace("b", "p")
            .replace("g", "k")
            .replace("x", "s")
        )

    # Conserva la primera letra intacta (aunque sea vocal) y normaliza vocales internas
    first = w[0]
    rest = re.sub(r"[aeiou]+", "a", w[1:])
    w = first + rest

    return _collapse_repeats(w)


def word_similarity(observed: str, candidate: str) -> float:
    """Combina similitud fonética estricta, fonética tolerante a acento y similitud de texto."""
    obs_clean = re.sub(r"[^a-z0-9]", "", observed.lower())
    cand_clean = re.sub(r"[^a-z0-9]", "", candidate.lower())
    if not obs_clean or not cand_clean:
        return 0.0
    if obs_clean == cand_clean:
        return 1.0

    # Diferencia extrema de longitud evita emparejar palabras que nada que ver.
    len_ratio = min(len(obs_clean), len(cand_clean)) / max(len(obs_clean), len(cand_clean))
    if len_ratio < 0.45:
        return 0.0

    char_sim = SequenceMatcher(None, obs_clean, cand_clean).ratio()
    strict_obs = phonetic_key(obs_clean, accent_tolerant=False)
    strict_cand = phonetic_key(cand_clean, accent_tolerant=False)
    strict_sim = SequenceMatcher(None, strict_obs, strict_cand).ratio()

    loose_obs = phonetic_key(obs_clean, accent_tolerant=True)
    loose_cand = phonetic_key(cand_clean, accent_tolerant=True)
    loose_sim = SequenceMatcher(None, loose_obs, loose_cand).ratio()

    # Coincidencia fonética exacta (ej. "cash" vs "cache", "jayra" vs "Jira",
    # "vebhook" vs "webhook")
    if strict_obs and strict_obs == strict_cand:
        return max(0.92, 0.45 * strict_sim + 0.35 * loose_sim + 0.20 * char_sim)
    if loose_obs and loose_obs == loose_cand and char_sim >= 0.45:
        return max(0.86, 0.40 * strict_sim + 0.40 * loose_sim + 0.20 * char_sim)

    return 0.42 * strict_sim + 0.33 * loose_sim + 0.25 * char_sim


def _match_case(replacement: str, original_sample: str) -> str:
    """Preserva mayúscula inicial si la palabra reemplazada iniciaba oración."""
    if not replacement or not original_sample:
        return replacement
    # Si el término del glosario ya tiene casing especial (Jira, GitHub, API, kubectl), respétalo.
    if any(ch.isupper() for ch in replacement[1:]) or replacement.isupper():
        return replacement
    if original_sample[0].isupper() and replacement[0].islower():
        return replacement[0].upper() + replacement[1:]
    return replacement


def _split_token_edges(token: str) -> tuple[str, str, str]:
    match = _WORD_EDGE_RE.match(token)
    if not match:
        return "", token, ""
    return match.group(1), match.group(2), match.group(3)


def apply_explicit_rules(
    text: str,
    rules: list[tuple[str, str]],
) -> CorrectionResult:
    """Aplica reglas exactas de reemplazo (soportando frases de varias palabras)."""
    if not text or not rules:
        return CorrectionResult(text=text)

    updated = text
    events: list[CorrectionEvent] = []
    for src, dst in rules:
        pattern = re.compile(rf"(?<!\w){re.escape(src)}(?!\w)", flags=re.IGNORECASE)

        def _repl(match: re.Match[str], target: str = dst, source_rule: str = src) -> str:
            matched_text = match.group(0)
            chosen = _match_case(target, matched_text)
            events.append(
                CorrectionEvent(
                    source=matched_text,
                    replacement=chosen,
                    reason=f"rule:{source_rule}",
                    score=1.0,
                )
            )
            return chosen

        updated = pattern.sub(_repl, updated)

    return CorrectionResult(text=updated, events=events)


def _best_glossary_match(
    observed_core: str,
    glossary_terms: list[str],
    min_score: float,
) -> tuple[str, float] | None:
    obs_lower = observed_core.lower()
    best_term: str | None = None
    best_score = 0.0
    for term in glossary_terms:
        if term.lower() == obs_lower:
            return None  # Ya está bien escrita
        score = word_similarity(observed_core, term)
        if score > best_score:
            best_score = score
            best_term = term
    if best_term is not None and best_score >= min_score:
        return best_term, best_score
    return None


def correct_transcript(
    text: str,
    glossary_terms: list[str],
    correction_rules: list[tuple[str, str]] | None = None,
    words: list[WordObservation] | None = None,
    phonetic_enabled: bool = True,
    confidence_threshold: float = 0.72,
) -> CorrectionResult:
    """Corrige una transcripción en inglés usando reglas explícitas y comparador fonético.

    1. Primero aplica reglas explícitas `incorrecto -> correcto`.
    2. Después, si `phonetic_enabled` y hay términos en `glossary_terms`, compara
       tokens individuales y pares adyacentes contra el glosario. Cuando Whisper provee
       probabilidades por palabra (`words`), relaja el umbral solo en palabras dudosas
       y exige coincidencia casi exacta en palabras de alta confianza.
    """
    if not text.strip():
        return CorrectionResult(text=text)

    events: list[CorrectionEvent] = []
    current = text

    if correction_rules:
        rule_res = apply_explicit_rules(current, correction_rules)
        current = rule_res.text
        events.extend(rule_res.events)

    if not phonetic_enabled or not glossary_terms:
        return CorrectionResult(text=current, events=events)

    # Separa términos de 1 palabra y multi-palabra del glosario
    single_terms = [t for t in glossary_terms if " " not in t]
    multi_terms = [t for t in glossary_terms if " " in t]

    raw_tokens = _TOKEN_SCAN_RE.findall(current)
    if not raw_tokens:
        return CorrectionResult(text=current, events=events)

    # Construye un mapa aproximado de probabilidades por posición/palabra desde Whisper
    prob_by_index: list[float] = []
    if words:
        obs_queue = [
            (re.sub(r"[^a-z0-9]", "", w.text.lower()), float(w.probability))
            for w in words
            if w.text.strip()
        ]
        cursor = 0
        for tok in raw_tokens:
            norm = re.sub(r"[^a-z0-9]", "", tok.lower())
            found_prob = 0.65  # si fue modificada por una regla previa, neutral
            for probe in range(cursor, min(len(obs_queue), cursor + 4)):
                if obs_queue[probe][0] == norm:
                    found_prob = obs_queue[probe][1]
                    cursor = probe + 1
                    break
            prob_by_index.append(found_prob)
    else:
        # Sin timestamps de Whisper, asumimos confianza moderada para exigir match fuerte.
        prob_by_index = [0.75] * len(raw_tokens)

    out_tokens: list[str] = []
    i = 0
    n = len(raw_tokens)

    while i < n:
        tok = raw_tokens[i]
        lead, core, trail = _split_token_edges(tok)
        prob = prob_by_index[i]

        # A) Intentar unir 2 tokens adyacentes contra un término de 1 palabra o multi-palabra
        # Ej: "the ploy" -> "deploy", "back end" -> "backend", "cube control" -> "kubectl"
        if i + 1 < n and not trail:
            next_tok = raw_tokens[i + 1]
            next_lead, next_core, next_trail = _split_token_edges(next_tok)
            if not next_lead and core and next_core:
                pair_prob = min(prob, prob_by_index[i + 1])
                merged_no_space = core + next_core
                merged_spaced = f"{core} {next_core}"

                # 1. Contra términos multi-palabra del glosario
                if multi_terms:
                    multi_min = 0.76 if pair_prob < confidence_threshold else 0.86
                    match_multi = _best_glossary_match(merged_spaced, multi_terms, multi_min)
                    if match_multi is not None:
                        cand, score = match_multi
                        chosen = _match_case(cand, core)
                        out_tokens.append(f"{lead}{chosen}{next_trail}")
                        events.append(
                            CorrectionEvent(
                                source=f"{core} {next_core}",
                                replacement=chosen,
                                reason="phonetic-bigram-multi",
                                score=round(score, 3),
                            )
                        )
                        i += 2
                        continue

                # 2. Contra términos de 1 palabra (ej. Whisper partió "deploy" en "the ploy")
                if single_terms and len(merged_no_space) >= 5:
                    # Requiere señal fuerte para fusionar 2 palabras en 1
                    merge_min = 0.82 if pair_prob < confidence_threshold else 0.90
                    match_merged = _best_glossary_match(merged_no_space, single_terms, merge_min)
                    if match_merged is not None:
                        cand, score = match_merged
                        # Evita fusionar dos palabras cotidianas si ambas tienen muy alta confianza
                        both_common_confident = (
                            core.lower() in _ENGLISH_STOPWORDS
                            and next_core.lower() in _ENGLISH_STOPWORDS
                        )
                        if not both_common_confident:
                            chosen = _match_case(cand, core)
                            out_tokens.append(f"{lead}{chosen}{next_trail}")
                            events.append(
                                CorrectionEvent(
                                    source=f"{core} {next_core}",
                                    replacement=chosen,
                                    reason="phonetic-merge",
                                    score=round(score, 3),
                                )
                            )
                            i += 2
                            continue

        # B) Comparación de palabra individual contra términos simples del glosario
        core_lower = core.lower()
        if (
            single_terms
            and len(core_lower) >= 3
            and core_lower not in _ENGLISH_STOPWORDS
        ):
            # Si Whisper dudó de esta palabra, somos más receptivos; si estaba seguro,
            # solo corregimos homófonos / coincidencias fonéticas casi exactas (ej. cash -> cache).
            min_score = 0.76 if prob < confidence_threshold else 0.90
            match_single = _best_glossary_match(core, single_terms, min_score)
            if match_single is not None:
                cand, score = match_single
                chosen = _match_case(cand, core)
                out_tokens.append(f"{lead}{chosen}{trail}")
                reason = (
                    "phonetic-low-conf"
                    if prob < confidence_threshold
                    else "phonetic-exact"
                )
                events.append(
                    CorrectionEvent(
                        source=core,
                        replacement=chosen,
                        reason=reason,
                        score=round(score, 3),
                    )
                )
                i += 1
                continue

        out_tokens.append(tok)
        i += 1

    return CorrectionResult(text=" ".join(out_tokens), events=events)
