# Research Notes: Western Bihar Bhojpuri & Speech Synthesis

## 1. Dialect Linguistic Profile: Western Bihar Bhojpuri

### Geographic & Cultural Boundaries
The target dialect of this project is **Western Bihar Bhojpuri**, specifically spoken in:
- **Shahabad Division:** Bhojpur (Ara), Buxar, Rohtas (Sasaram), Kaimur (Bhabua).
- **Saran Division:** Saran (Chhapra), Siwan, Gopalganj.

This dialect represents the historical core ("Standard Bhojpuri" or *Southern Standard Bhojpuri* in Grierson's linguistic classification), distinct from:
1. **Eastern UP Bhojpuri:** Spoken in Varanasi (Banarasi), Gorakhpur, Azamgarh, and Deoria. Eastern UP varieties exhibit lexical shifts (e.g., using *तुहूँ* / *तोहके* more frequently, different verbal inflection, and heavy influence of Awadhi and Hindustani).
2. **Magahi:** Spoken in Patna, Gaya, Jehanabad, Nalanda (characterized by verbal ending in *-ai*, pronoun *हम* vs *अपने*).
3. **Maithili:** Spoken in Tirhut and Mithila regions with complex pronominal verb inflections.

---

### Key Linguistic & Phonetic Markers of Ara / Buxar / Chhapra Bhojpuri

#### A. Pronouns & Honorifics
- **Second-Person Honorific:** `रउआ` (*Rau'aa*) or `रउरे` (*Raure*) is the defining marker of Western Bihar respect, compared to `आप` (*Aap* in Hindi) or `तूँ / तुहूँ` in colloquial Eastern UP.
- **First-Person Plural:** `हमनी के` (*Hamni ke*) or `हमन सब` (*Haman sab*).
- **Demonstrative Pronouns:** Distinct proximate `ई` (*I*) and distal `ऊ` (*U*).

#### B. Verbal Conjugations & Aspect
- **Future Tense Marker:** Characteristic `-ब` (*-ba*) suffix:
  - *हम जाइब* (*Ham jaaib* — I will go)
  - *रउआ खाइब* (*Rau'aa khaaib* — You [honorific] will eat)
  - *ऊ करिहें* (*U karihen* — He/She [honorific] will do)
- **Past Tense Marker:** Characteristic `-ल` (*-la*) suffix:
  - *ऊ गइल* (*U gail* — He went)
  - *रउआ सुनलीं* (*Rau'aa sunleen* — You heard)
- **Definite / Diminutive Enclitics:** Heavy use of `-वा` (*-wa*) and `-इया` (*-iya*):
  - *किताब* $\rightarrow$ *किताबवा* (*kitab-wa*)
  - *लइका* $\rightarrow$ *लइकवा* (*laika-wa*)
  - *गाड़ी* $\rightarrow$ *गड़िये* (*gariya*)

#### C. Phonology & Schwa Behavior (Why Hindi G2P Fails)
- **The Hindi Fallacy:** In Modern Standard Hindi (MSH), terminal schwas (/ə/) are systematically deleted (*राम* is pronounced /raːm/). Medial schwas are deleted according to the standard Hindi schwa-deletion rule ($V_1 C_1 \mathbf{ə} C_2 V_2 \rightarrow V_1 C_1 C_2 V_2$ under certain metric constraints).
- **Bhojpuri Schwa & Vowel Retention:**
  - In Bhojpuri, vowels at word boundaries often retain slight length or color, or induce epenthesis.
  - Vowel length shortening is pervasive in multi-syllabic derivation: e.g., *पानी* (/paːniː/) $\rightarrow$ *पनिया* (/panijaː/), where the initial long /aː/ shortens to short /a/.
  - Retroflex flaps (`ड़` /ɽ/ and `ढ़` /ɽʱ/) are strongly flapped and cannot be merged with dental or retroflex stops (/ɖ/, /ɖʱ/).
  - Intonation is characterized by pitch prominence on root morphemes with rising interrogative terminal cadences.

---

## 2. Speech Dataset Investigation

> [!IMPORTANT]
> Strict Project Directive: No datasets are to be downloaded without prior authorization.

### Investigation Focus 1: IISc SYSPIN Bhojpuri Dataset
The Indian Institute of Science (IISc), Bangalore, under the SYSPIN (Speech Synthesis in Indic Languages) project, curated studio-quality multi-hour single-speaker speech datasets for several Indian languages, including Bhojpuri.

#### Critical Investigation Checklist for SYSPIN:
1. **License & Terms of Use:**
   - Is it released under Creative Commons (e.g., CC-BY 4.0, CC-BY-NC 4.0), or does it require institutional licensing?
   - What are the terms regarding derived model weights (weights trained on the corpus)?
2. **Speaker Profile & Native Dialect:**
   - Is the recorded speaker a native of Western Bihar (Bhojpur/Ara/Buxar/Saran), or from Eastern UP?
   - Is the speaker male or female? Are there multiple speakers or a single primary voice?
   - How natural is the accent? (Does the speaker exhibit hyper-articulated "read speech" with Standard Hindi phonetics, or authentic Bhojpuri rhythm?)
3. **Acoustic Characteristics:**
   - Sample rate (typically 48 kHz studio WAV).
   - Dynamic range and signal-to-noise ratio (SNR).
   - Total clean duration (typically 20–40 hours for SYSPIN corpora).
4. **Text / Transcript Quality:**
   - Are transcripts written in pure Bhojpuri with regional lexicon, or are they Sanskritized/Hindi texts translated word-for-word?
   - Presence of punctuation and sentence boundary alignment.

### Investigation Focus 2: Supplementary Corpora
1. **OpenSLR 89 (Large Bhojpuri ASR Corpus):**
   - Primarily crowdsourced read/telephonic speech collected for ASR.
   - Typically noisy, varying microphone conditions; useful for acoustic pre-training or ASR, but sub-optimal for baseline TTS training without rigorous acoustic cleaning.
2. **Mozilla Common Voice (Bhojpuri):**
   - Community-recorded clips; wide speaker diversity, but heterogeneous sampling rates, variable room acoustics, and uneven dialect representation.
3. **IndicTTS (IIT Madras):**
   - Multi-language synthesis corpus; check availability and dialect representation for Bhojpuri.

---

## 3. Speech Synthesis Architecture Landscape

### Acoustic Model Comparison (Constrained to 4GB VRAM)

| Architecture | Model Family | Strengths | Limitations under 4GB VRAM | Suitability Score |
| :--- | :--- | :--- | :--- | :--- |
| **FastSpeech 2** | Non-autoregressive Transformer | Stable training, explicit pitch/duration control, fast inference, no exposure bias | Requires phoneme-duration alignments (MFA), $O(L^2)$ attention memory | **High** (Strong candidate for baseline) |
| **Matcha-TTS** | Flow Matching (ODE) | Extremely fast inference, small parameter count (~20M), high quality | Slower training iterations, requires duration target | **High** (Secondary candidate) |
| **VITS** | End-to-end VAE + GAN | State-of-the-art naturalness, alignment learned internally (Monotonic Alignment Search) | Highly VRAM-intensive (joint generator + discriminator + posterior encoder) | **Low–Medium** (Risk of OOM on 4GB) |
| **Tacotron 2** | Autoregressive RNN/Seq2Seq | Flexible prosody | Very slow inference, exposure bias, attention alignment failures during training | **Low** (Legacy architecture) |

### Neural Vocoder Comparison

| Vocoder | Architecture | VRAM Footprint | Quality / Artifacts | Strategy on RTX 3050 |
| :--- | :--- | :--- | :--- | :--- |
| **HiFi-GAN (V1)** | MRF + MPD + MSD GAN | High during joint discriminator training (~4–6 GB without gradient checkpointing) | High fidelity, crisp transients | Pre-trained universal checkpoint fine-tuning with small segment size ($L=8192$) |
| **HiFi-GAN (V2/V3)** | Slimmed channel dimensions | Moderate (~2–3 GB) | Slight loss in high-frequency detail compared to V1 | Excellent fallback if V1 encounters OOM |
| **BigVGAN-v2** | Periodic activation functions (Snake) | High | SOTA audio out-of-distribution robustness | Memory-heavy; best evaluated in inference-only or freeze mode |

---

## 4. Next Research Action Items (Milestone 1)
1. Inspect the official IISc SYSPIN documentation, data card, and licensing agreements.
2. Review 100 sample transcript sentences from the SYSPIN dataset to evaluate lexical and phonological adherence to Western Bihar Bhojpuri.
3. Determine whether Montreal Forced Aligner (MFA) has an existing Bhojpuri acoustic model or if a Hindi acoustic model adapted with a custom Bhojpuri lexicon is required.
