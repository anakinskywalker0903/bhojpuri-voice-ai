# 06 — Text Processing, Unicode & Devanagari Fundamentals

> **Prerequisites:** [05 — Spectrograms and Mel-Spectrograms](05_spectrograms.md)  
> **Interactive Notebook:** [`notebooks/04_text_processing.ipynb`](../../notebooks/04_text_processing.ipynb)  
> **Verification Status:** All Unicode inspection, normalization, `regex` `\X` grapheme segmentation, cleaning, tokenization, and 4 Matplotlib visualizations were executed and verified in `.venv`.

---

## 1. Concept

Just as neural speech models cannot consume raw air pressure directly, they also cannot consume raw Devanagari strings directly. Every character, vowel sign (matra), nasalization mark, and conjunct must be converted into consistent integer tokens. Understanding **Unicode code points**, **UTF-8 encoding**, **NFC/NFD normalization**, **grapheme clusters**, and **tokenization** prevents silent bugs—like splitting matras off consonants or treating identically spelled words as different tokens.

---

## 2. Explanation

### 1. Unicode, Code Points & UTF-8
- **Unicode:** Assigns every character and combining mark a unique integer **code point** (`U+XXXX`). The Devanagari block spans `U+0900`–`U+097F`.
- **UTF-8:** Encodes code points into bytes (1 byte for ASCII like spaces/`?`; **3 bytes** for Devanagari characters).
- **Multiple Code Points per Visible Character:** In Devanagari, a syllable like `रे` is two code points: `र` (`U+0930`) + `े` (`U+0947`, `DEVANAGARI VOWEL SIGN E`).

### 2. Devanagari Structure vs. Phonemes
Devanagari is an **abugida**, not a 1-to-1 phonetic alphabet:
- **Matras** (`ो`, `ु`, `ी`) attach to consonants.
- **Nasalization marks** (`ँ` Chandrabindu, `ं` Anusvara) modify vowels/syllables.
- **Conjuncts** use Virama/Halant (`्`, `U+094D`) to suppress the inherent vowel and join consonants (e.g., `प्र` = `प` + `्` + `र`).
- **Why Code Points $\neq$ Phonemes:** Consonants carry an implicit schwa unless cancelled by `्` or a matra, and whether a schwa is pronounced or deleted depends on regional dialect phonology (Western Bihar Bhojpuri vs. Standard Hindi), not Unicode.

### 3. Unicode Normalization (NFC vs. NFD)
- `unicodedata.normalize("NFC", text)` and `NFD` standardize canonically equivalent sequences.
- Notably, precomposed Nukta characters like `ड़` (`U+095C`) are in the Unicode Composition Exclusion table, so `NFC` normalizes `ल\u095cका` (`len=4`) into `ल\u0921\u093cका` (`len=5`: `DDA` + `NUKTA`). Standardizing to `NFC` ensures consistent string matching without discarding marks.

### 4. Grapheme Segmentation (`regex` `\X`) & Word Regex Pitfall
- **Code-point segmentation (`list(text)`):** Breaks `रे` into `['र', 'े']`.
- **Grapheme segmentation (`regex.findall(r"\X", text)`):** Keeps consonant+matra/virama clusters intact (`'रे'`, `'प्र'`).
- **Word segmentation:** Using `\p{L}+` alone **breaks Devanagari words** because matras are Unicode combining marks (`\p{M}`), not letters (`\p{L}`). Using `[\p{L}\p{M}]+` keeps words like `घरे`, `जाइब`, and `बानी` intact.

### 5. Tokenization Trade-offs & Text-to-Time Alignment
- **Code-point** tokens give a tiny vocabulary but long sequences; **grapheme** tokens shorten sequences while keeping orthographic units intact; **word** tokens are shortest but suffer from Out-Of-Vocabulary (OOV) failures on Bhojpuri inflections.
- In TTS (like FastSpeech 2), each text/phoneme token is aligned to a duration in audio frames/seconds.

---

## 3. Mathematics

### UTF-8 Byte Length & Sequence Length
For a string of $L_{\text{ascii}}$ ASCII characters and $L_{\text{dev}}$ Devanagari code points:

$$\text{UTF-8 Bytes} = 1 \cdot L_{\text{ascii}} + 3 \cdot L_{\text{dev}}$$

In Transformer-based TTS/ASR, self-attention memory scales quadratically with token sequence length $L$:

$$\text{Attention Memory} \propto O(L^2)$$

Hence shorter, phonetically/orthographically clean token sequences directly save VRAM on our 4 GB RTX 3050.

---

## 4. Examples (Verified in `notebooks/04_text_processing.ipynb`)

1. **Unicode Inspection (`"हम घरे जाइब।"`):**
   - `len(text)` = `12` code points; UTF-8 = `32` bytes (10 Devanagari $\times 3$ B + 2 spaces $\times 1$ B).
   - `घरे` = `U+0918` (`GHA`) + `U+0930` (`RA`) + `U+0947` (`VOWEL SIGN E`).
2. **NFC Normalization on `ल\u095cका`:**
   - Input `len=4` $\rightarrow$ `NFC` `len=5` (`['U+0932', 'U+0921', 'U+093C', 'U+0915', 'U+093E']`).
3. **Grapheme vs. Code-Point Counts:**
   - `"हम घरे जाइब।"` $\rightarrow$ `12` code points, `10` graphemes, `3` whitespace words.
   - `"प्रणाम भोजपुरी"` $\rightarrow$ `14` code points, `8` graphemes, `2` words.
4. **Tokenization on `"हम घरे जाइब। रउआ कइसन बानी?"`:**
   - Code-point tokens: `27` | Grapheme tokens: `23` | Word+punct tokens (`[\p{L}\p{M}]+|[।?!,]`): `8`.

---

## 5. Python Implementation

Excerpt from [`notebooks/04_text_processing.ipynb`](../../notebooks/04_text_processing.ipynb) (executed cleanly in `.venv`):

```python
import unicodedata
import regex

def clean_devanagari_text(text: str) -> str:
    """Normalize to NFC and clean whitespace/punctuation spacing without altering Devanagari marks."""
    text = unicodedata.normalize("NFC", text)
    text = regex.sub(r"\s+", " ", text).strip()
    text = regex.sub(r"\s+([।?!,])", r"\1", text)
    return text

s = clean_devanagari_text("  हम   घरे  जाइब  ।  ")
graphemes = regex.findall(r"\X", s)
words = regex.findall(r"[\p{L}\p{M}]+|[।?!,]", s)
```

---

## 6. Project Connection

- **Preserving Western Bihar Bhojpuri Orthography:** Cleaning pipelines must never strip Nukta (`़`), Chandrabindu (`ँ`), Anusvara (`ं`), or Virama (`्`), as they distinguish lexical and dialectal forms.
- **Preparation for Milestone 2 (Text Normalization & G2P):** Understanding why `Unicode code points != phonemes` prepares us to build an authentic Bhojpuri G2P module rather than assuming Devanagari spelling equals pronunciation.

---

## 7. Key Takeaways

- Devanagari code points take 3 bytes each in UTF-8, and single visible syllables often span 2–4 code points.
- Always normalize text (e.g., `NFC`) before tokenizing so canonically equivalent strings match.
- Use `regex` `\X` for grapheme clusters and `[\p{L}\p{M}]+` (not `\p{L}+`) when matching Devanagari words.
- Unicode code points are orthographic units, **not** phonemes.

---

## 8. Knowledge Check

1. Why does `"हम घरे जाइब।"` have `len() == 12` in Python, `10` grapheme clusters (`\X`), and `32` UTF-8 bytes?
2. Why does `regex.findall(r"\p{L}+", "घरे")` split `"घरे"` into `"घर"` instead of keeping the whole word?
3. What is the role of `DEVANAGARI SIGN VIRAMA` (`्`, `U+094D`) in `"प्रणाम"`?
4. Why is `U+095C` (`ड़`) converted to two code points (`U+0921` + `U+093C`) even under `NFC` normalization?
5. Why should a TTS/ASR system never equate Devanagari Unicode code points directly with phonemes?
6. How does token sequence length $L$ affect Transformer attention memory on a 4 GB GPU?

---

## 9. References

- [Python `unicodedata` Documentation](https://docs.python.org/3/library/unicodedata.html)
- [Unicode Devanagari Block (`U+0900`–`U+097F`)](https://unicode.org/charts/PDF/U0900.pdf)
- [PyPI `regex` Package (`\X` Grapheme Clusters)](https://pypi.org/project/regex/)
- [Notebook: `04_text_processing.ipynb`](../../notebooks/04_text_processing.ipynb)
