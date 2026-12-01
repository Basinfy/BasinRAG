"""CSR-style BM25 (Robertson/Sparck Jones) with optional disk persistence.

Calibrated hyperparameters: k1=1.2, b=0.75.
"""
from __future__ import annotations

import json
import math
import os
from importlib.metadata import PackageNotFoundError, version as package_version
from threading import local
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np

from ..core.ids import tokenize

K1 = 1.2
B = 0.75

_STOP = {
    # Portuguese
    "a", "o", "os", "as", "um", "uma", "de", "da", "do", "das", "dos", "e", "ou",
    "em", "no", "na", "nos", "nas", "para", "por", "com", "que", "se", "nao", "não",
    # English
    "the", "and", "or", "of", "to", "in", "on", "for", "is", "are", "was", "were",
    "be", "as", "at", "by", "an", "this", "that", "it", "from", "with",
    # Spanish
    "el", "la", "los", "las", "un", "una", "unos", "unas", "del", "al", "en", "para",
    "por", "con", "que", "se", "no", "y", "o", "pero",
    # French
    "le", "la", "les", "un", "une", "des", "du", "de", "dans", "pour", "par", "avec",
    "que", "qui", "ne", "pas", "et", "ou", "sur", "ce", "cette",
    # German
    "der", "die", "das", "den", "dem", "des", "ein", "eine", "einer", "einem", "einen",
    "und", "oder", "in", "im", "für", "mit", "von", "zu", "ist", "sind", "nicht", "auf",
    # Italian
    "il", "la", "lo", "i", "gli", "le", "un", "uno", "una", "di", "del", "della",
    "in", "nel", "nella", "per", "con", "che", "non", "e", "ed", "sono",
    # Russian
    "и", "в", "во", "не", "что", "он", "на", "я", "с", "со", "как", "а", "то",
    "все", "она", "так", "его", "но", "да", "ты", "к", "у", "же", "вы", "за",
    "бы", "по", "только", "ее", "мне", "было", "вот", "от", "меня", "еще", "нет",
    "о", "из", "ему", "теперь", "когда", "даже", "ну", "вдруг", "ли", "если",
    "уже", "или", "ни", "быть", "был", "до", "вас", "там", "потом", "себя", "для",
    # CJK single particles / stop tokens
    "的", "了", "和", "是", "就", "都", "而", "及", "與", "着",
    "の", "に", "は", "を", "た", "が", "で", "て", "と", "し", "れ", "さ",
    "이", "그", "저", "것", "수", "등", "들", "및", "에", "와", "과",
}

_STOP_BY_LANG = {
    "pt": set("a o os as um uma de da do das dos e ou em no na nos nas para por com que se nao não".split()),
    "en": set("the and or of to in on for is are was were be as at by an this that it from with".split()),
    "es": set("el la los las un una unos unas del al en para por con que se no y o pero".split()),
    "fr": set("le la les un une des du de dans pour par avec que qui ne pas et ou sur ce cette".split()),
    "de": set("der die das den dem des ein eine einer einem einen und oder in im für mit von zu ist sind nicht auf".split()),
    "it": set("il la lo i gli le un uno una di del della in nel nella per con che non e ed sono".split()),
    "ru": set("и в во не что он на я с со как а то все она так его но да ты к у же вы за бы по только".split()),
    "zh": set("的 了 和 是 就 都 而 及 與 着".split()),
    "ja": set("の に は を た が で て と し れ さ".split()),
    "ko": set("이 그 저 것 수 등 들 및 에 와 과".split()),
}

_LANG_TO_SNOWBALL = {
    "en": "english",
    "pt": "portuguese",
    "es": "spanish",
    "fr": "french",
    "de": "german",
    "it": "italian",
    "ru": "russian",
}

_STEMMERS = local()


def current_stemmer_version(enabled: bool) -> str:
    if not enabled:
        return "disabled"
    try:
        return f"snowballstemmer-{package_version('snowballstemmer')}"
    except PackageNotFoundError as exc:
        raise RuntimeError(
            "BM25 stemming requires the optional dependency; install basinrag[nlp]."
        ) from exc


def _get_stemmer(lang: str):
    cache = getattr(_STEMMERS, "cache", None)
    if cache is None:
        cache = {}
        _STEMMERS.cache = cache
    if lang in cache:
        return cache[lang]
    if lang in ("zh", "ja", "ko"):
        cache[lang] = None
        return None
    try:
        import snowballstemmer

        snowball_name = _LANG_TO_SNOWBALL.get(lang)
        if snowball_name:
            stemmer = snowballstemmer.stemmer(snowball_name)
            cache[lang] = stemmer
            return stemmer
    except Exception:
        pass
    cache[lang] = False
    return False


def _apply_stemmer(stemmer: Any, token: str) -> str:
    stem_word = getattr(stemmer, "stemWord", None)
    if callable(stem_word):
        return str(stem_word(token))
    stem = getattr(stemmer, "stem", None)
    if callable(stem):
        return str(stem(token))
    return token


_PT_INDICATORS = {
    "de", "da", "do", "das", "dos", "em", "no", "na", "nos", "nas",
    "para", "por", "com", "que", "se", "nao", "não", "um", "uma",
    "os", "as", "ou", "como", "mais", "mas", "ao", "aos", "este",
    "esta", "esse", "essa", "isso", "isto", "pelo", "pela", "sobre",
}
_EN_INDICATORS = {
    "the", "and", "or", "of", "to", "in", "on", "for", "is", "are",
    "was", "were", "be", "been", "as", "at", "by", "an", "this",
    "that", "it", "from", "with", "which", "there", "have", "has",
}
_ES_INDICATORS = {
    "el", "la", "los", "las", "un", "una", "unos", "unas", "del",
    "al", "en", "para", "por", "con", "que", "como", "pero", "este",
    "esta", "estos", "estas", "sobre", "entre", "también", "tambien",
}
_FR_INDICATORS = {
    "le", "la", "les", "un", "une", "des", "du", "de", "dans",
    "pour", "par", "avec", "sur", "est", "sont", "cette", "ce",
    "ces", "qui", "que", "mais", "aussi",
}
_DE_INDICATORS = {
    "der", "die", "das", "den", "dem", "des", "ein", "eine", "einer",
    "einem", "einen", "und", "oder", "in", "im", "für", "mit",
    "von", "zu", "ist", "sind", "nicht", "auf", "auch",
}
_IT_INDICATORS = {
    "il", "la", "lo", "i", "gli", "le", "un", "uno", "una", "del",
    "della", "dei", "degli", "delle", "in", "nel", "nella", "per",
    "con", "che", "sono", "questo", "questa", "anche",
}


def detect_language(text: str, default: Optional[str] = None) -> Optional[str]:
    """Detect language across 10 supported languages (EN, PT, ES, ZH, JA, DE, FR, RU, KO, IT)."""
    if not text:
        return default
    lower = text.lower()

    # 1. Non-Latin scripts (require >= 2 script chars or >= 25% of letters so
    # isolated symbols like α or a stray Cyrillic/CJK citation don't hijack English text)
    letters = sum(1 for c in lower if c.isalpha())
    ru_cnt = sum(1 for c in lower if "\u0400" <= c <= "\u04ff")
    ko_cnt = sum(1 for c in lower if ("\uac00" <= c <= "\ud7af") or ("\u1100" <= c <= "\u11ff"))
    ja_cnt = sum(1 for c in lower if ("\u3040" <= c <= "\u309f") or ("\u30a0" <= c <= "\u30ff"))
    zh_cnt = sum(1 for c in lower if "\u4e00" <= c <= "\u9fff")
    min_non_latin = max(2, int(letters * 0.25))
    if ru_cnt and (ru_cnt >= min_non_latin or ru_cnt == letters):
        return "ru"
    if ko_cnt and (ko_cnt >= min_non_latin or ko_cnt == letters):
        return "ko"
    if ja_cnt and (ja_cnt >= min_non_latin or ja_cnt + zh_cnt == letters):
        return "ja"
    if zh_cnt and (zh_cnt >= min_non_latin or zh_cnt == letters):
        return "zh"

    # 2. Lexical indicators first for Latin scripts so a single loanword diacritic
    # (e.g. 'français' in French or 'Schrödinger' in English) does not misclassify.
    words = set(tokenize(lower))
    scores = {
        "pt": len(words & _PT_INDICATORS),
        "en": len(words & _EN_INDICATORS),
        "es": len(words & _ES_INDICATORS),
        "fr": len(words & _FR_INDICATORS),
        "de": len(words & _DE_INDICATORS),
        "it": len(words & _IT_INDICATORS),
    }
    best_lang, best_score = max(scores.items(), key=lambda x: x[1])
    tied = [lang for lang, sc in scores.items() if sc == best_score]
    if best_score > 0 and len(tied) == 1:
        return best_lang

    # 3. Distinctive diacritics for short phrases or lexical ties
    if any(c in lower for c in "ñ¿¡"):
        return "es"
    if any(c in lower for c in "äöüß"):
        return "de"
    if any(c in lower for c in "œæëïù"):
        return "fr"
    if any(c in lower for c in "çãõ"):
        return "pt"

    if best_score > 0:
        return best_lang

    if any(c in lower for c in "áéíóúâêôà"):
        return "pt"

    return default


def stem_token(tok: str, lang: Optional[str] = None) -> str:
    if not tok:
        return ""
    tok_lower = tok.lower()
    if lang in ("zh", "ja", "ko"):
        return tok_lower
    if len(tok) <= 3:
        return tok_lower

    if lang:
        stemmer = _get_stemmer(lang)
        if stemmer:
            try:
                return _apply_stemmer(stemmer, tok_lower)
            except Exception:
                return tok_lower
        return tok_lower

    # Uncertain language means no language-specific stemming.
    return tok_lower



def bm25_node_text(node_data: Mapping[str, Any]) -> str:
    """Compose lexical BM25 text from body plus semantic/structural metadata.

    Intentionally ignores opaque IDs (e.g., numeric SciFact ``doc_id`` or raw
    ``source``) so flat controls stay bit-for-bit invariant while code and
    titled documents surface path, symbol, title, and section terms.
    """
    text = str(node_data.get("text") or "")
    meta = node_data.get("metadata") or {}
    if not isinstance(meta, Mapping):
        return text
    header_parts: List[str] = []
    file_path = str(meta.get("file_path") or "").strip()
    if file_path:
        norm_path = file_path.replace("\\", "/")
        header_parts.append(norm_path)
        header_parts.append(norm_path.replace("/", " "))
    for key in ("symbol", "parent_symbol", "title", "section"):
        val = str(meta.get(key) or "").strip()
        if val and val not in header_parts:
            header_parts.append(val)
    if not header_parts:
        return text
    return " ".join(header_parts) + "\n" + text


class BM25Index:
    def __init__(self, *, stemming: bool = False) -> None:
        self.doc_ids: List[str] = []
        self.avgdl: float = 0.0
        self.n: int = 0
        self.df: Dict[str, int] = {}
        self.build_id: str = ""
        self.corpus_lang: str = "pt"
        self.stemming = bool(stemming)
        self.stemmer_version = current_stemmer_version(self.stemming)
        self._terms: List[str] = []
        self._term_to_idx: Dict[str, int] = {}
        self._term_pointers: np.ndarray = np.zeros(1, dtype=np.uint32)
        self._postings_doc_ids: np.ndarray = np.empty(0, dtype=np.uint32)
        self._postings_tf: np.ndarray = np.empty(0, dtype=np.float32)
        self._doc_len_arr: np.ndarray = np.empty(0, dtype=np.float32)
        self._doc_len_pending: List[int] = []
        self._raw_postings: Optional[Dict[str, List[Tuple[int, int]]]] = None
        self._delta_postings: Dict[str, List[Tuple[int, int]]] = {}
        self._lang_counts: Dict[str, int] = {}
        self._total_doc_len: int = 0
        self._csr_dirty: bool = False

    @property
    def doc_len(self) -> List[int]:
        base = [int(v) for v in self._doc_len_arr.tolist()]
        if self._doc_len_pending:
            base.extend(self._doc_len_pending)
        return base

    @doc_len.setter
    def doc_len(self, value: Sequence[int]) -> None:
        vals = [int(v) for v in value]
        self._doc_len_arr = np.asarray(vals, dtype=np.float32)
        self._doc_len_pending = []
        self._total_doc_len = sum(vals)

    @property
    def postings(self) -> Dict[str, List[Tuple[int, int]]]:
        """Reconstruct Python postings dict on demand from CSR arrays (zero steady-state duplication)."""
        if self._raw_postings is not None:
            return self._raw_postings
        if self._csr_dirty:
            self._compile_csr()
        out: Dict[str, List[Tuple[int, int]]] = {}
        for tid, term in enumerate(self._terms):
            start = int(self._term_pointers[tid])
            end = int(self._term_pointers[tid + 1])
            if end > start:
                docs = self._postings_doc_ids[start:end].tolist()
                tfs = self._postings_tf[start:end].tolist()
                out[term] = [(int(d), int(tf)) for d, tf in zip(docs, tfs)]
        return out

    @postings.setter
    def postings(self, value: Optional[Dict[str, List[Tuple[int, int]]]]) -> None:
        if value is None:
            self._raw_postings = None
            return
        self._raw_postings = value
        self._delta_postings.clear()
        self._csr_dirty = True

    def _flush_doc_len_pending(self) -> None:
        if not self._doc_len_pending:
            return
        pending = np.asarray(self._doc_len_pending, dtype=np.float32)
        self._doc_len_arr = (
            np.concatenate((self._doc_len_arr, pending))
            if self._doc_len_arr.size
            else pending
        )
        self._doc_len_pending.clear()

    def _compile_csr_from_postings(
        self, postings_map: Mapping[str, Sequence[Sequence[Any]]]
    ) -> None:
        """Compile a postings mapping directly into contiguous NumPy CSR arrays."""
        self._flush_doc_len_pending()
        if self.n == 0 or not postings_map:
            self._terms = []
            self._term_to_idx = {}
            self._term_pointers = np.zeros(1, dtype=np.uint32)
            self._postings_doc_ids = np.empty(0, dtype=np.uint32)
            self._postings_tf = np.empty(0, dtype=np.float32)
            self._raw_postings = None
            self._delta_postings.clear()
            self._csr_dirty = False
            return

        terms = [term for term, pairs in postings_map.items() if pairs]
        self._terms = terms
        self._term_to_idx = {term: idx for idx, term in enumerate(terms)}
        pointers = np.zeros(len(terms) + 1, dtype=np.uint32)
        total = 0
        for idx, term in enumerate(terms):
            pointers[idx] = total
            total += len(postings_map[term])
        pointers[len(terms)] = total

        doc_ids_arr = np.empty(total, dtype=np.uint32)
        tf_arr = np.empty(total, dtype=np.float32)
        offset = 0
        for term in terms:
            pairs = postings_map[term]
            m = len(pairs)
            if m:
                doc_ids_arr[offset : offset + m] = [int(pair[0]) for pair in pairs]
                tf_arr[offset : offset + m] = [float(pair[1]) for pair in pairs]
                offset += m

        self._term_pointers = pointers
        self._postings_doc_ids = doc_ids_arr
        self._postings_tf = tf_arr
        self._raw_postings = None
        self._delta_postings.clear()
        self._csr_dirty = False

    def _compile_csr(self) -> None:
        """Compile raw or incremental delta postings into contiguous NumPy CSR arrays."""
        self._flush_doc_len_pending()
        if self._raw_postings is not None:
            self._compile_csr_from_postings(self._raw_postings)
            return
        if not self._delta_postings:
            if self.n == 0:
                self._terms = []
                self._term_to_idx = {}
                self._term_pointers = np.zeros(1, dtype=np.uint32)
                self._postings_doc_ids = np.empty(0, dtype=np.uint32)
                self._postings_tf = np.empty(0, dtype=np.float32)
            self._csr_dirty = False
            return

        old_terms = self._terms
        old_term_to_idx = self._term_to_idx
        old_ptrs = self._term_pointers
        old_docs = self._postings_doc_ids
        old_tfs = self._postings_tf

        new_terms = list(old_terms)
        for term in self._delta_postings:
            if term not in old_term_to_idx:
                new_terms.append(term)

        pointers = np.zeros(len(new_terms) + 1, dtype=np.uint32)
        total = 0
        for idx, term in enumerate(new_terms):
            pointers[idx] = total
            old_idx = old_term_to_idx.get(term)
            if old_idx is not None:
                total += int(old_ptrs[old_idx + 1] - old_ptrs[old_idx])
            delta_pairs = self._delta_postings.get(term)
            if delta_pairs:
                total += len(delta_pairs)
        pointers[len(new_terms)] = total

        doc_ids_arr = np.empty(total, dtype=np.uint32)
        tf_arr = np.empty(total, dtype=np.float32)
        offset = 0
        for term in new_terms:
            old_idx = old_term_to_idx.get(term)
            if old_idx is not None:
                s = int(old_ptrs[old_idx])
                e = int(old_ptrs[old_idx + 1])
                span = e - s
                if span:
                    doc_ids_arr[offset : offset + span] = old_docs[s:e]
                    tf_arr[offset : offset + span] = old_tfs[s:e]
                    offset += span
            delta_pairs = self._delta_postings.get(term)
            if delta_pairs:
                m = len(delta_pairs)
                doc_ids_arr[offset : offset + m] = [int(i) for i, _ in delta_pairs]
                tf_arr[offset : offset + m] = [float(tf) for _, tf in delta_pairs]
                offset += m

        self._terms = new_terms
        self._term_to_idx = {term: idx for idx, term in enumerate(new_terms)}
        self._term_pointers = pointers
        self._postings_doc_ids = doc_ids_arr
        self._postings_tf = tf_arr
        self._delta_postings.clear()
        self._csr_dirty = False

    def _tokenize_document(self, text: str) -> Tuple[Optional[str], Dict[str, int]]:
        lang = detect_language(text)
        stops = _STOP_BY_LANG.get(lang, set()) if lang is not None else set()
        tf: Dict[str, int] = {}
        for tok in tokenize(text):
            if lang is not None and tok in stops:
                continue
            if self.stemming and lang is not None:
                tok = stem_token(tok, lang=lang)
            tf[tok] = tf.get(tok, 0) + 1
        return lang, tf

    def add_document(self, doc_id: str, text: str) -> None:
        """Incrementally append one document without keeping a full Python postings copy."""
        if self._raw_postings is not None:
            self._compile_csr()
        doc_idx = self.n
        self.doc_ids.append(str(doc_id))
        self.n += 1
        lang, tf = self._tokenize_document(text)
        if lang is not None:
            self._lang_counts[lang] = self._lang_counts.get(lang, 0) + 1
            self.corpus_lang = max(self._lang_counts.items(), key=lambda x: x[1])[0]
        length = sum(tf.values()) or 1
        self._doc_len_pending.append(length)
        self._total_doc_len += length
        self.avgdl = self._total_doc_len / self.n
        for term, count in tf.items():
            self.df[term] = self.df.get(term, 0) + 1
            self._delta_postings.setdefault(term, []).append((doc_idx, count))
        self._csr_dirty = True

    def build(self, doc_ids: Sequence[str], texts: Sequence[str]) -> None:
        self.doc_ids = list(doc_ids)
        self.df = {}
        self.n = len(self.doc_ids)
        self._lang_counts = {}
        self._doc_len_pending = []
        self._raw_postings = None
        self._delta_postings.clear()
        self._total_doc_len = 0
        if self.n == 0:
            self.avgdl = 0.0
            self._doc_len_arr = np.empty(0, dtype=np.float32)
            self._compile_csr_from_postings({})
            return

        doc_lens: List[int] = []
        postings: Dict[str, List[Tuple[int, int]]] = {}
        for i, text in enumerate(texts):
            lang, tf = self._tokenize_document(text)
            if lang is not None:
                self._lang_counts[lang] = self._lang_counts.get(lang, 0) + 1
            length = sum(tf.values()) or 1
            doc_lens.append(length)
            for term, count in tf.items():
                self.df[term] = self.df.get(term, 0) + 1
                postings.setdefault(term, []).append((i, count))

        if self._lang_counts:
            self.corpus_lang = max(self._lang_counts.items(), key=lambda x: x[1])[0]
        else:
            self.corpus_lang = "pt"
        self._total_doc_len = sum(doc_lens)
        self.avgdl = self._total_doc_len / self.n
        self._doc_len_arr = np.asarray(doc_lens, dtype=np.float32)
        self._compile_csr_from_postings(postings)

    def _idf(self, term: str) -> float:
        df = self.df.get(term, 0)
        return math.log((self.n - df + 0.5) / (df + 0.5) + 1.0)

    def score(
        self,
        query: str,
        top_k: int = 10,
        *,
        term_weights: Optional[Mapping[str, float]] = None,
        allowed_doc_ids: Optional[Set[str]] = None,
    ) -> List[Tuple[str, float]]:
        if self.n == 0 or top_k <= 0:
            return []
        if allowed_doc_ids is not None and not allowed_doc_ids:
            return []
        if self._csr_dirty or self._raw_postings is not None:
            self._compile_csr()

        detected_lang = detect_language(query)
        # Uncertain language never strips stopwords, but when stemming is enabled
        # short queries without stopwords fall back to corpus_lang for stem alignment.
        stop_lang = detected_lang
        stem_lang = detected_lang or getattr(self, "corpus_lang", None)

        scores = np.zeros(self.n, dtype=np.float64)
        avgdl = self.avgdl or 1.0
        has_hit = False
        for term in tokenize(query):
            if stop_lang is not None and term in _STOP_BY_LANG.get(stop_lang, set()):
                continue
            raw_term = term
            if self.stemming and stem_lang is not None:
                term = stem_token(term, lang=stem_lang)
            tid = self._term_to_idx.get(term)
            if tid is None:
                continue
            start = int(self._term_pointers[tid])
            end = int(self._term_pointers[tid + 1])
            if end <= start:
                continue
            has_hit = True
            idf = self._idf(term)
            w = 1.0
            if term_weights:
                raw_w = term_weights.get(raw_term, term_weights.get(term, 1.0))
                w = max(0.1, min(4.0, float(raw_w)))
            doc_indices = self._postings_doc_ids[start:end]
            tfs = self._postings_tf[start:end]
            dls = self._doc_len_arr[doc_indices]
            denom = tfs + K1 * (1.0 - B + B * dls / avgdl)
            contrib = (idf * w) * (tfs * (K1 + 1.0) / denom)
            scores[doc_indices] += contrib

        if not has_hit:
            return []
        nonzero = np.flatnonzero(scores > 0.0)
        if nonzero.size == 0:
            return []
        if allowed_doc_ids is not None:
            filtered = [int(i) for i in nonzero if self.doc_ids[int(i)] in allowed_doc_ids]
            if not filtered:
                return []
            cand_idx = np.asarray(filtered, dtype=np.intp)
        else:
            cand_idx = nonzero

        k = int(top_k)
        if k < cand_idx.size:
            cand_scores = scores[cand_idx]
            part = np.argpartition(-cand_scores, k - 1)
            kth_score = float(cand_scores[part[k - 1]])
            head = part[:k]
            tail = part[k:]
            tail_ties = tail[cand_scores[tail] >= kth_score]
            if tail_ties.size:
                shortlist = cand_idx[np.concatenate((head, tail_ties))]
            else:
                shortlist = cand_idx[head]
        else:
            shortlist = cand_idx

        ranked = sorted(
            ((int(i), float(scores[int(i)])) for i in shortlist),
            key=lambda x: (-x[1], self.doc_ids[x[0]]),
        )[:k]
        return [(self.doc_ids[i], s) for i, s in ranked]

    def expansion_terms(
        self,
        query: str,
        feedback_texts: Sequence[str],
        n_terms: int = 8,
    ) -> List[str]:
        """TF*IDF pseudo-relevance query expansion from top feedback hits (no LLM).

        Ranks non-query feedback terms by ``tf * idf``. This is a lightweight
        TF*IDF pseudo-relevance heuristic, not probabilistic Lavrenko-Croft RM3
        query-likelihood interpolation.
        """
        if self.n == 0 or not feedback_texts or n_terms <= 0:
            return []
        lang = detect_language(query) or getattr(self, "corpus_lang", None)
        stops = _STOP_BY_LANG.get(lang, set()) if lang else set()
        query_terms = set()
        for tok in tokenize(query):
            if lang is not None and tok in stops:
                continue
            if self.stemming and lang is not None:
                tok = stem_token(tok, lang=lang)
            query_terms.add(tok)
        tf: Dict[str, int] = {}
        for text in feedback_texts:
            for tok in tokenize(text or ""):
                if lang is not None and tok in stops:
                    continue
                if self.stemming and lang is not None:
                    tok = stem_token(tok, lang=lang)
                if tok in query_terms or len(tok) < 3 or tok not in self.df:
                    continue
                tf[tok] = tf.get(tok, 0) + 1
        ranked = sorted(
            tf.items(),
            key=lambda item: (item[1] * self._idf(item[0]), item[0]),
            reverse=True,
        )
        return [term for term, _ in ranked[: int(n_terms)]]

    def to_dict(self, build_id: str = "") -> Dict[str, Any]:
        """Serialize the BM25 index to a JSON-compatible dictionary."""
        if self._csr_dirty or self._raw_postings is not None:
            self._compile_csr()
        resolved_build_id = str(build_id or self.build_id)
        self.build_id = resolved_build_id
        postings_payload: Dict[str, List[List[int]]] = {}
        for tid, term in enumerate(self._terms):
            start = int(self._term_pointers[tid])
            end = int(self._term_pointers[tid + 1])
            if end > start:
                docs = self._postings_doc_ids[start:end].tolist()
                tfs = self._postings_tf[start:end].tolist()
                postings_payload[term] = [[int(d), int(tf)] for d, tf in zip(docs, tfs)]
        return {
            "doc_ids": list(self.doc_ids),
            "doc_len": self.doc_len,
            "avgdl": self.avgdl,
            "n": self.n,
            "df": dict(self.df),
            "postings": postings_payload,
            "buildId": resolved_build_id,
            "corpus_lang": getattr(self, "corpus_lang", "pt"),
            "stemming": self.stemming,
            "stemmer_version": self.stemmer_version,
        }

    def _load_payload(self, payload: Mapping[str, Any]) -> None:
        self.doc_ids = list(payload["doc_ids"])
        raw_doc_len = [int(v) for v in payload["doc_len"]]
        self._doc_len_arr = np.asarray(raw_doc_len, dtype=np.float32)
        self._doc_len_pending = []
        self._total_doc_len = sum(raw_doc_len)
        self.avgdl = float(payload["avgdl"])
        self.n = int(payload["n"])
        self.df = {k: int(v) for k, v in payload["df"].items()}
        self.build_id = str(payload.get("buildId", "") or "")
        self.corpus_lang = str(payload.get("corpus_lang", "pt"))
        self.stemming = bool(payload.get("stemming", False))
        self.stemmer_version = str(payload.get("stemmer_version", "disabled"))
        self._lang_counts = {}
        raw_postings = payload.get("postings") or {}
        self._compile_csr_from_postings(raw_postings)

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "BM25Index":
        """Reconstruct a CSR-backed BM25Index from a serialized dictionary."""
        index = cls(stemming=False)
        index._load_payload(payload)
        return index

    def save(self, path: str, build_id: str = "") -> None:
        payload = self.to_dict(build_id=build_id)
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f)

    def load(self, path: str) -> bool:
        if not os.path.exists(path):
            return False
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        self._load_payload(payload)
        return True
