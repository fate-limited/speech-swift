# Book To Voice changes to speech-swift

This is `fate-limited/speech-swift`, a fork of
[soniqo/speech-swift](https://github.com/soniqo/speech-swift) (Apache License
2.0) used by the Book To Voice iOS app. The original `LICENSE` and
`ThirdPartyNotices/` are kept. Every file changed here starts with a
"Modified for Book To Voice" (or "Added for Book To Voice") line, as the
Apache licence asks.

Only the English Kokoro text-to-sound code (`Sources/KokoroTTS`) is changed.

## Branches and tags

- `main`: mirrors upstream `main`. Never commit to it.
- `booktovoice`: upstream's release tag plus the changes below. The app
  depends on this branch through tags.
- Tags: `<upstream version>-btv.<n>`, e.g. `0.0.30-btv.1` is upstream v0.0.30
  plus our changes, first release.
- `fix/g2p-decoder-positions`: the guesser fix alone, on top of upstream
  v0.0.30, ready to offer upstream as a pull request (not yet sent).

## Pulling in upstream updates

```bash
git fetch upstream --tags
git checkout booktovoice
git merge vX.Y.Z           # merge, never rebase: no history rewriting
swift test --filter KokoroSuffixRuleTests
git tag X.Y.Z-btv.1 && git push origin booktovoice --tags
```

Then update the version in the Book To Voice Xcode project, run the app's
Voice Lab survey and `tools/g2p-check` there, and listen.

## Changes

Based on upstream v0.0.30 (commit 8effd8f).

### 1. The fallback guesser (BART G2P) reads positions correctly

`Phonemizer.swift`, `bartG2P`.

- **Bug:** the decoder's `position_ids` started at 0. The model is a BART
  export, whose position table reserves its first two rows (66 rows for 64
  positions). The exported encoder adds that offset itself, but the decoder
  doesn't, so every position was shifted and guesses came out garbled.
- **Fix:** positions start at 2 (`g2pDecoderPositionOffset`).
- **Effect:** on 400 dictionary words guessed as if they were unknown, exact
  matches went from 0.8% to 67.5%, and sound errors per word from 3.31 to
  0.38.
- Also reads the output through its real strides, not assuming packed rows.
  This gives the same result today; it protects against Core ML padding the
  rows on some device.

### 2. Word-ending rules (-s, -ed, -ing)

`Phonemizer.swift`, `stemS`, `stemEd`, `stemIng` and their endings. Ported
from misaki (Kokoro's reference library, Apache 2.0; see
`ThirdPartyNotices/misaki.txt`).

- **-s:** tries the word minus "s" first. Before, "ambulances" was built from
  "ambulanc" + "es" (not a word) and then "ambulance" + "z", with no extra
  syllable. It now gets the extra syllable after s, z, sh, zh, ch and j:
  "ambulances", "churches", "judges".
- **-ed:** tries the word minus "d" first. Before, about 19,000 words like
  "completed", "created" and "arrived" were never found and went to the
  guesser, and "hated" and "rated" were built from "hat" and "rat". Endings
  follow misaki: "t" after voiceless sounds (now including "ch": "watched"),
  an extra syllable after t and d, and the American flap ("completed" →
  kəmplˈiɾᵻd, as the dictionary writes "repeated").
- **-ing:** the American flap ("getting" → ɡˈɛɾɪŋ) and misaki's
  doubled-letter rule.
- **-ed and -ing use a word's verb pronunciation** if it has one: "lived" is
  built from the verb "live" (lˈɪv), not the adjective (lˈIv).
- Kept from speech-swift: "-ied" → "-y" ("carried") and the doubled-letter
  "-ed" rule ("planned"), tried after misaki's steps.

### 3. "I" and the letter "a"

`Phonemizer.swift`, `specialCase`.

- "I" was written "aɪ" (two separate sounds); Kokoro's vocabulary has a single
  symbol, "I", which the dictionaries use. It is now "ˌI", as misaki writes it.
- The letter "a" (not the article) was "eɪ"; it is now "ˈA".

### 4. British dictionaries

`Phonemizer.swift` and `KokoroTTS.swift`.

- New `KokoroTTSModel.loadDictionaries(from:british:)` and
  `usesBritishDictionaries`, so an app can switch to misaki's British
  dictionaries for the British voices (`bf_*`, `bm_*`). The files are not in
  the Hugging Face model repositories; the app downloads them.
- With British dictionaries, the suffix rules use British endings (no flap,
  "ɪ" not "ᵻ"), and "of" is "ɒv".

### 5. Start and end markers: Kokoro's silent 0, not ";" and ":"

`Phonemizer.swift`, `bosId` / `eosId`.

- **Bug:** every call was sent as `[1, …, 2]`. In Kokoro's vocabulary 1 is
  ";" and 2 is ":" (it has no symbol 0). Kokoro's own `KModel.forward` wraps
  the phonemes in 0 at both ends (`[[0, *input_ids, 0]]`). So the voice read
  every sentence as "; He closed the door. :", and a colon at the end means
  "more is coming": sentence ends came out unfinished, often rising.
- **Fix:** both markers are 0. The G2P guesser keeps its own 1 / 2.
- **Effect** (28 English voices × 4 statements, measured on the Mac with
  Book To Voice's `tools/voice-check`): sentence ends fall further below the
  sentence's average pitch (−3.2 → −3.7 semitones), and end above it in 6 of
  112 clips instead of 11. Repeat runs differ by about 0.4 semitones (the
  voice adds random noise), so this is a real but modest improvement. A short
  lift on the very last sound remains in some voices (af_heart, af_bella,
  am_adam); it doesn't change with this fix.

### 6. Real punctuation reaches the voice

`Phonemizer.swift`, `splitWords`, `punctuationToPhoneme`.

- Passed through: `, . ! ? ; : … ( ) “ ”` (all in Kokoro's vocabulary).
- "..." becomes "…"; "--", "–" and "―" become "—"; a hyphen with spaces
  around it is a dash, one inside a word is silent.
- A straight `"` becomes “ or ” by position; `[ ]` become `( )`.

### 7. Context rules from misaki (grammar and the next word)

`Phonemizer.swift`, `englishTokens`, `resolveEntry`, `specialCase`,
`tagWords`, `refineTag`. Ported from misaki (Apache 2.0).

- Words are resolved right to left, so each knows whether the next sound is a
  vowel and whether it ends a phrase.
- "the" is "ði" before a vowel sound; "to" is "tʊ" before a vowel, "tə"
  before a consonant and stressed at the end of a phrase; "a", "an", "in",
  "am", "by", "of", "used to" follow misaki.
- Words with a stressed form (`None` in the dictionary: "can", "will") get it
  at the end of a phrase.
- Apple's part-of-speech tags are mapped to the dictionary's Penn tags (NN,
  VB, JJ, RB…), so "read", "live" and "close" pick the right entry. "read"
  after "will", "to" or at the start of a sentence is present; after "was",
  "had" or in narration it is past ("rɛd").

### 8. Reporting what each model pass was given

`KokoroTTS.swift`: `ModelCall`, `synthesizeReporting`, `plannedCalls`,
`tokenCount(for:)`, `phonemes(for:)`, `englishTokens(for:)`,
`passTokenBudget`. Lets the app log the exact text, phonemes and token count
of every pass, and plan its own cuts with real token counts.

### Tests

`Tests/KokoroTTSTests/KokoroSuffixRuleTests.swift` (changes 2–4) and
`KokoroContextRuleTests.swift` (changes 5–7): unit tests using small
dictionaries in a temporary folder (no download needed).
`Tests/KokoroTTSTests/KokoroG2PE2ETests.swift`: checks the guesser against 20
dictionary words (downloads only the guesser files; fails without change 1).

## Known differences from misaki not addressed here

- Apple's tagger is not misaki's spaCy tagger, so tags are sometimes wrong;
  past and present "read" use a simple rule (change 7).
- Contractions are expanded.
