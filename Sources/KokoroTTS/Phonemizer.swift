// Modified for Book To Voice (fate-limited/speech-swift): see CHANGES.md.

import CoreML
import Foundation
import NaturalLanguage

/// Multilingual phonemizer for Kokoro TTS.
///
/// English: dictionary lookup → suffix stemming → CoreML BART G2P fallback.
/// Words are tagged one by one and resolved from the end of the text to the
/// start (as misaki does), so pronunciations can depend on grammar ("I live",
/// "a live show") and on the next word ("the apple", "to go").
/// Chinese/Japanese/Italian: dedicated language-specific phonemizers.
/// French/Spanish/Portuguese/Hindi: pronunciation dictionary + rule-based G2P.
/// German: number/abbreviation normalization, `dict_de.json` (shipped with the
/// German voice bundles), inflection/compound fallbacks and rule-based G2P in
/// the espeak-ng convention the German voices were trained on.
public final class KokoroPhonemizer {

    /// IPA symbol → token ID mapping (from vocab_index.json).
    private let vocab: [String: Int]

    /// Reverse mapping for debugging.
    private let idToToken: [Int: String]

    /// Gold dictionary (high-confidence entries).
    private var goldDict: [String: DictEntry] = [:]

    /// Silver dictionary (lower-confidence entries).
    private var silverDict: [String: DictEntry] = [:]

    /// True when the British dictionaries (`gb_gold.json`, `gb_silver.json`)
    /// are loaded. The suffix rules then use British endings: no American
    /// "t" flap, and "ɪ" rather than "ᵻ" in "-es" and "-ed".
    public private(set) var usesBritishDictionaries = false

    /// German pronunciation dictionary (`dict_de.json`), loaded with the
    /// German voice bundles. Empty for the multilingual bundle, where the
    /// German rules alone still produce German phonemes.
    private var germanDict: [String: String] = [:]

    /// CoreML G2P encoder model.
    private var g2pEncoder: MLModel?

    /// CoreML G2P decoder model.
    private var g2pDecoder: MLModel?

    /// G2P vocabulary mappings.
    private var graphemeToId: [String: Int] = [:]
    private var idToPhoneme: [Int: String] = [:]
    private var g2pBosId: Int = 1
    private var g2pEosId: Int = 2
    private var g2pPadId: Int = 0

    /// NL tagger for POS tagging (heteronym resolution).
    private let tagger = NLTagger(tagSchemes: [.lexicalClass])

    /// Pad token ID (0).
    public let padId: Int = 0

    /// Start-of-sequence token ID.
    ///
    /// Book To Voice fix: 0, as in Kokoro's own `KModel.forward`
    /// (`[[0, *input_ids, 0]]`). Kokoro's vocabulary has no symbol 0 and uses
    /// 1 for ";" and 2 for ":", so the earlier 1 / 2 made every call read as
    /// "; … :" and the voice ended each sentence on an unfinished, rising note.
    /// (The G2P model has its own start/end ids: `g2pBosId` / `g2pEosId`.)
    public let bosId: Int = 0

    /// End-of-sequence token ID (0, see `bosId`).
    public let eosId: Int = 0

    /// Dictionary entry: either a simple phoneme string or POS-tagged heteronym.
    enum DictEntry {
        case simple(String)
        case heteronym([String: String])
    }

    /// Initialize with a vocabulary mapping.
    public init(vocab: [String: Int]) {
        self.vocab = vocab
        self.idToToken = Dictionary(uniqueKeysWithValues: vocab.map { ($1, $0) })
    }

    /// Load vocabulary from vocab_index.json.
    ///
    /// Format: `{"vocab": {"symbol": id, ...}, "metadata": {...}}`
    public static func loadVocab(from url: URL) throws -> KokoroPhonemizer {
        let data = try Data(contentsOf: url)
        let json = try JSONSerialization.jsonObject(with: data)

        // Support both flat {sym: id} and nested {vocab: {sym: id}} formats
        let vocab: [String: Int]
        if let nested = json as? [String: Any], let v = nested["vocab"] as? [String: Int] {
            vocab = v
        } else if let flat = json as? [String: Int] {
            vocab = flat
        } else {
            throw NSError(domain: "KokoroTTS", code: -1,
                userInfo: [NSLocalizedDescriptionKey: "Invalid vocab_index.json format"])
        }
        return KokoroPhonemizer(vocab: vocab)
    }

    /// Load pronunciation dictionaries from directory.
    ///
    /// With `british: true` this reads misaki's `gb_gold.json` and
    /// `gb_silver.json`, which are not part of the Hugging Face model
    /// repositories: the caller must put them in `directory` first. The
    /// dictionaries are replaced, not added to, so only one set is in memory;
    /// entries from `addPronunciations` are discarded and must be added again.
    public func loadDictionaries(from directory: URL, british: Bool = false) throws {
        let prefix = british ? "gb" : "us"
        let goldURL = directory.appendingPathComponent("\(prefix)_gold.json")
        let silverURL = directory.appendingPathComponent("\(prefix)_silver.json")

        if FileManager.default.fileExists(atPath: goldURL.path) {
            goldDict = try parseDictionary(from: goldURL)
            growDictionary(&goldDict)
            usesBritishDictionaries = british
        }
        if FileManager.default.fileExists(atPath: silverURL.path) {
            silverDict = try parseDictionary(from: silverURL)
            growDictionary(&silverDict)
        }
    }

    /// Injects custom `word -> IPA` pronunciations into the gold dictionary.
    ///
    /// `resolveWord` consults `goldDict` before the silver dict, stemming, and the
    /// neural `bartG2P` fallback, so entries added here take precedence over all
    /// three. Proper nouns absent from the shipped dictionaries are otherwise
    /// guessed from *English* spelling rules and come out badly wrong for
    /// non-Anglo names. The function words in `specialCase` — the, a, an, to, of,
    /// i — resolve earlier still and cannot be overridden this way.
    ///
    /// Keys are matched lowercased and must be single words: text is split on
    /// whitespace and punctuation before resolution, so a key containing a space,
    /// hyphen, or apostrophe is never looked up. Register the parts separately.
    ///
    /// IPA must use symbols present in the model vocabulary — unknown characters
    /// are silently dropped by `tokenize`.
    ///
    /// English only. `tokenize` routes zh, ja, it, fr, es, pt, and hi to their
    /// own phonemizers, none of which consult `goldDict`, so entries added here
    /// are a no-op for those languages.
    ///
    /// Not synchronized: `tokenize` reads `goldDict` without a lock, so register
    /// entries before synthesis starts running concurrently.
    ///
    /// Call this after `loadDictionaries(from:)`, which replaces the gold
    /// dictionary wholesale and would discard entries added before it.
    public func addPronunciations(_ entries: [String: String]) {
        for (word, ipa) in entries {
            goldDict[word.lowercased()] = .simple(ipa)
        }
    }

    /// Load the German dictionary (`dict_de.json`, flat `{"word": "phonemes"}`)
    /// when the bundle ships one.
    public func loadGermanDictionary(from directory: URL) throws {
        let url = directory.appendingPathComponent("dict_de.json")
        guard FileManager.default.fileExists(atPath: url.path) else { return }
        let data = try Data(contentsOf: url)
        germanDict = try JSONDecoder().decode([String: String].self, from: data)
    }

    /// Number of entries in the loaded German dictionary.
    public var germanDictionarySize: Int { germanDict.count }

    /// Load separate G2P encoder + decoder CoreML models.
    public func loadG2PModels(encoderURL: URL, decoderURL: URL, vocabURL: URL) throws {
        let config = MLModelConfiguration()
        config.computeUnits = .cpuOnly
        g2pEncoder = try MLModel(contentsOf: encoderURL, configuration: config)
        g2pDecoder = try MLModel(contentsOf: decoderURL, configuration: config)

        // Load G2P vocabulary
        if FileManager.default.fileExists(atPath: vocabURL.path) {
            let data = try Data(contentsOf: vocabURL)
            if let json = try JSONSerialization.jsonObject(with: data) as? [String: Any] {
                if let g2id = json["grapheme_to_id"] as? [String: Int] {
                    graphemeToId = g2id
                }
                if let id2p = json["id_to_phoneme"] as? [String: String] {
                    idToPhoneme = Dictionary(uniqueKeysWithValues: id2p.compactMap { k, v in
                        Int(k).map { ($0, v) }
                    })
                }
                g2pBosId = (json["bos_token_id"] as? Int) ?? 1
                g2pEosId = (json["eos_token_id"] as? Int) ?? 2
                g2pPadId = (json["pad_token_id"] as? Int) ?? 0
            }
        }
    }

    /// Legacy single-model G2P loading (backward compat).
    public func loadG2PModel(from url: URL) throws {
        let config = MLModelConfiguration()
        config.computeUnits = .cpuOnly
        g2pEncoder = try MLModel(contentsOf: url, configuration: config)
    }

    // MARK: - Multilingual Phonemizers

    private lazy var chinesePhonemizer = ChinesePhonemizer()
    private lazy var japanesePhonemizer = JapanesePhonemizer()
    private lazy var hindiPhonemizer = HindiPhonemizer()
    private lazy var frenchPhonemizer = LatinPhonemizer(language: .french)
    private lazy var spanishPhonemizer = LatinPhonemizer(language: .spanish)
    private lazy var portuguesePhonemizer = LatinPhonemizer(language: .portuguese)
    private lazy var italianPhonemizer = LatinPhonemizer(language: .italian)
    private lazy var germanPhonemizer = GermanPhonemizer()

    // MARK: - Tokenization

    /// Convert text to phoneme token IDs using language-appropriate phonemizer.
    public func tokenize(_ text: String, maxLength: Int = 510, language: String = "en") -> [Int] {
        ids(forPhonemes: phonemes(for: text, language: language), maxLength: maxLength)
    }

    /// The token IDs for a phoneme string: start marker, one ID per symbol
    /// the voice knows (others are dropped), end marker.
    public func ids(forPhonemes phonemes: String, maxLength: Int = 510) -> [Int] {
        var ids = [bosId]
        for char in phonemes {
            if let id = vocab[String(char)] { ids.append(id) }
        }
        ids.append(eosId)
        if ids.count > maxLength {
            ids = Array(ids.prefix(maxLength - 1)) + [eosId]
        }
        return ids
    }

    /// The phoneme string `tokenize` would turn into IDs.
    public func phonemes(for text: String, language: String = "en") -> String {
        let phonemes: String
        switch language {
        case "zh", "cmn", "chinese", "mandarin":
            phonemes = chinesePhonemizer.phonemize(text)
        case "ja", "japanese":
            phonemes = japanesePhonemizer.phonemize(text)
        case "it", "italian":
            phonemes = phonemizeWithDict(text, dict: PronunciationDicts.it, fallback: italianPhonemizer)
        case "fr", "french":
            phonemes = phonemizeWithDict(text, dict: PronunciationDicts.fr, fallback: frenchPhonemizer)
        case "es", "spanish":
            phonemes = phonemizeWithDict(text, dict: PronunciationDicts.es, fallback: spanishPhonemizer)
        case "pt", "portuguese":
            phonemes = phonemizeWithDict(text, dict: PronunciationDicts.pt, fallback: portuguesePhonemizer)
        case "hi", "hindi":
            phonemes = phonemizeWithDict(text, dict: PronunciationDicts.hi, fallback: hindiPhonemizer)
        case "de", "deu", "german":
            phonemes = germanPhonemizer.phonemize(text, dictionary: germanDict)
        default:
            phonemes = textToPhonemes(text)
        }
        return phonemes
    }

    /// The phonemes the voice will actually receive: `phonemes` without the
    /// symbols missing from its vocabulary.
    public func voicePhonemes(for text: String, language: String = "en") -> String {
        String(phonemes(for: text, language: language).filter { vocab[String($0)] != nil })
    }

    /// Pad token IDs to a fixed length.
    public func pad(_ ids: [Int], to length: Int) -> [Int] {
        if ids.count >= length { return Array(ids.prefix(length)) }
        return ids + [Int](repeating: padId, count: length - ids.count)
    }

    // MARK: - Dictionary-Based Phonemization

    /// Phonemize text using dictionary lookup with rule-based fallback.
    /// Words found in the dictionary use pre-computed IPA with correct stress placement.
    /// Unknown words fall back to the language-specific rule-based G2P.
    private func phonemizeWithDict(_ text: String, dict: [String: String], fallback: LatinPhonemizer) -> String {
        var result = ""
        var lastWasWord = false

        for ch in text {
            if ch.isWhitespace {
                if lastWasWord { result += " " }
                lastWasWord = false
            } else if ch.isPunctuation || ch.isSymbol {
                if let mapped = punctuationToPhoneme(String(ch)) {
                    result += mapped
                }
                lastWasWord = false
            } else if ch.isLetter || ch == "'" || ch == "'" {
                // Accumulate word characters — handled below
                continue
            }
        }

        // Split into words and look up each one
        let words = text.components(separatedBy: .whitespaces).filter { !$0.isEmpty }
        result = ""
        lastWasWord = false

        for word in words {
            // Strip trailing punctuation
            var clean = word.lowercased()
            var trailing = ""
            while let last = clean.last, last.isPunctuation || last.isSymbol {
                trailing = String(last) + trailing
                clean = String(clean.dropLast())
            }
            var leading = ""
            while let first = clean.first, first.isPunctuation || first.isSymbol {
                leading += String(first)
                clean = String(clean.dropFirst())
            }

            // Leading punctuation
            for ch in leading {
                if let mapped = mapPunctuation(ch) { result += mapped }
            }

            if !clean.isEmpty {
                if lastWasWord { result += " " }
                // Dictionary lookup, then fallback
                if let ipa = dict[clean] {
                    result += ipa
                } else {
                    result += fallback.phonemizeWord(clean)
                }
                lastWasWord = true
            }

            // Trailing punctuation
            for ch in trailing {
                if let mapped = mapPunctuation(ch) { result += mapped }
                lastWasWord = false
            }
        }

        return result
    }

    /// Dictionary-based phonemization for Hindi (uses HindiPhonemizer as fallback).
    private func phonemizeWithDict(_ text: String, dict: [String: String], fallback: HindiPhonemizer) -> String {
        let words = text.components(separatedBy: .whitespaces).filter { !$0.isEmpty }
        var result = ""
        var lastWasWord = false

        for word in words {
            var clean = word
            var trailing = ""
            while let last = clean.last, last.isPunctuation || last.isSymbol {
                trailing = String(last) + trailing
                clean = String(clean.dropLast())
            }

            if !clean.isEmpty {
                if lastWasWord { result += " " }
                if let ipa = dict[clean] {
                    result += ipa
                } else {
                    result += fallback.phonemizeWord(clean)
                }
                lastWasWord = true
            }

            for ch in trailing {
                if let mapped = mapPunctuation(ch) { result += mapped }
                lastWasWord = false
            }
        }

        return result
    }

    private func mapPunctuation(_ ch: Character) -> String? {
        switch ch {
        case ",", "，": return ","
        case ".", "。": return "."
        case "!", "！": return "!"
        case "?", "？": return "?"
        case ";", "；": return ";"
        case ":": return ":"
        case "।": return "."
        default: return nil
        }
    }

    // MARK: - Text-to-Phoneme Pipeline

    func textToPhonemes(_ text: String) -> String {
        englishTokens(text).map(\.phonemes).joined()
    }

    /// One word, space or punctuation mark of English text, with its grammar
    /// tag (Penn Treebank style, as misaki's spaCy tags) and its sounds.
    public struct EnglishToken: Sendable, Equatable {
        public enum Kind: Sendable { case word, space, punctuation }
        public let text: String
        public let kind: Kind
        public let tag: String?
        public internal(set) var phonemes: String
    }

    /// The text's words and marks with their sounds. Words are resolved from
    /// the end of the text to the start, as misaki does, so a word can depend
    /// on the one after it: "the" and "to" before a vowel, and the stressed
    /// forms some dictionary words use at the end of a phrase ("I can." →
    /// kˈæn, "I can go" → kæn).
    public func englishTokens(_ text: String) -> [EnglishToken] {
        let normalized = normalizeText(text)
        let pieces = splitWords(normalized)
        let tags = tagWords(normalized, pieces: pieces)
        var tokens: [EnglishToken] = pieces.enumerated().map { index, piece in
            let kind: EnglishToken.Kind = piece.text.allSatisfy(\.isWhitespace) ? .space
                : piece.text.allSatisfy({ $0.isPunctuation || $0.isSymbol }) ? .punctuation : .word
            return EnglishToken(text: piece.text, kind: kind, tag: kind == .word ? tags[index] : nil, phonemes: "")
        }
        var context = WordContext()
        for index in tokens.indices.reversed() {
            switch tokens[index].kind {
            case .space:
                tokens[index].phonemes = " "
            case .punctuation:
                let mark = punctuationToPhoneme(tokens[index].text, previous: index > 0 ? pieces[index - 1].text : nil,
                                                next: index + 1 < pieces.count ? pieces[index + 1].text : nil)
                tokens[index].phonemes = mark ?? ""
                // A pause mark ends the phrase; quotes don't (misaki's NON_QUOTE_PUNCTS).
                if let mark, mark.contains(where: { Self.phraseEndMarks.contains($0) }) {
                    context = WordContext()
                }
            case .word:
                let tag = refineTag(tokens[index].tag, word: tokens[index].text, at: index, in: tokens)
                let phonemes = resolveWord(tokens[index].text, pos: tag, context: context) ?? ""
                tokens[index].phonemes = phonemes
                context = WordContext(after: phonemes, word: tokens[index].text, previous: context)
            }
        }
        return tokens
    }

    /// What follows a word, for the rules that depend on it (misaki's `TokenContext`).
    struct WordContext {
        /// True if the next word starts with a vowel sound, false if with a
        /// consonant, nil at the end of a phrase (before . , ; — and so on).
        var futureVowel: Bool?
        /// True if the next word is "to".
        var futureTo = false

        init() {}

        init(after phonemes: String, word: String, previous: WordContext) {
            futureVowel = previous.futureVowel
            for c in phonemes {
                if KokoroPhonemizer.vowelSounds.contains(c) { futureVowel = true; break }
                if KokoroPhonemizer.consonantSounds.contains(c) { futureVowel = false; break }
                if KokoroPhonemizer.phraseEndMarks.contains(c) { futureVowel = nil; break }
            }
            futureTo = word.lowercased() == "to"
        }
    }

    /// misaki's `VOWELS`, `CONSONANTS` and the pause marks of `NON_QUOTE_PUNCTS`.
    static let vowelSounds: Set<Character> = Set("AIOQWYaiuæɑɒɔəɛɜɪʊʌᵻ")
    static let consonantSounds: Set<Character> = Set("bdfhjklmnpstvwzðŋɡɹɾʃʒʤʧθ")
    static let phraseEndMarks: Set<Character> = Set(";:,.!?—…")

    // MARK: - Word Resolution

    private func resolveWord(_ word: String, pos: String?, context: WordContext = WordContext()) -> String? {
        let lower = word.lowercased()
        if let special = specialCase(lower, pos: pos, context: context) { return special }
        if let entry = lookupDict(lower, pos: pos, context: context) { return entry }
        if let stemmed = stemAndLookup(lower) { return stemmed }
        if let g2p = bartG2P(lower) { return g2p }
        return lower
    }

    private func lookupDict(_ word: String, pos: String?, context: WordContext? = nil) -> String? {
        if let entry = goldDict[word] { return resolveEntry(entry, pos: pos, context: context) }
        if let entry = silverDict[word] { return resolveEntry(entry, pos: pos, context: context) }
        return nil
    }

    /// misaki's `Lexicon.lookup` for words with several pronunciations: the
    /// stressed "None" form at the end of a phrase, else the exact tag
    /// ("VBD"), else its parent ("VERB"), else "DEFAULT".
    private func resolveEntry(_ entry: DictEntry, pos: String?, context: WordContext? = nil) -> String {
        switch entry {
        case .simple(let phonemes):
            return phonemes
        case .heteronym(let posMap):
            if let context, context.futureVowel == nil, let stressed = posMap["None"] { return stressed }
            if let pos, let phonemes = posMap[pos] { return phonemes }
            if let parent = Self.parentTag(pos), let phonemes = posMap[parent] { return phonemes }
            return posMap["DEFAULT"] ?? posMap.values.first ?? ""
        }
    }

    /// misaki's `get_parent_tag`: VB* → VERB, NN* → NOUN, RB* → ADV, JJ* → ADJ.
    static func parentTag(_ tag: String?) -> String? {
        guard let tag else { return nil }
        if tag.hasPrefix("VB") { return "VERB" }
        if tag.hasPrefix("NN") { return "NOUN" }
        if tag.hasPrefix("RB") || tag.hasPrefix("ADV") { return "ADV" }
        if tag.hasPrefix("JJ") || tag.hasPrefix("ADJ") { return "ADJ" }
        return tag
    }

    // MARK: - Special Cases

    /// Ported from misaki's `get_special_case` (Apache 2.0; see
    /// ThirdPartyNotices/misaki.txt).
    private func specialCase(_ word: String, pos: String?, context: WordContext = WordContext()) -> String? {
        switch word {
        case "the":
            // "thee" before a vowel sound: "the apple", "the hour".
            return context.futureVowel == true ? "ði" : "ðə"
        case "a":
            if pos == "DT" { return "ɐ" }
            // The letter "A": Kokoro's vocabulary writes the "ay" sound as
            // the single symbol "A" (as the dictionaries do), not "eɪ".
            return "ˈA"
        case "an": return "ɐn"
        case "to":
            // "tuh" before a consonant, "too" before a vowel; the dictionary's
            // own form at the end of a phrase ("where to?").
            switch context.futureVowel {
            case true?: return "tʊ"
            case false?: return "tə"
            case nil: return lookupDict("to", pos: nil) ?? "tˈu"
            }
        case "in":
            // Stressed at the end of a phrase ("come in.") or when not a preposition.
            return (context.futureVowel == nil || pos != "IN" ? "ˈ" : "") + "ɪn"
        case "am":
            if context.futureVowel == nil { return lookupDict("am", pos: nil) ?? "ˈæm" }
            return "ɐm"
        case "by":
            return Self.parentTag(pos) == "ADV" ? "bˈI" : nil
        case "used":
            // "used to" (a past habit, or "get used to") is "yoost".
            guard let entry = goldDict["used"], case .heteronym(let forms) = entry else { return nil }
            return context.futureTo ? forms["VBD"] : forms["DEFAULT"]
        case "of": return usesBritishDictionaries ? "ɒv" : "ʌv"
        // "I" is the single symbol "I" in Kokoro's vocabulary, with
        // secondary stress, as misaki writes it; "aɪ" is two other sounds.
        case "i": return "ˌI"
        default: return nil
        }
    }

    // MARK: - Suffix Stemming
    //
    // The -s, -ed and -ing rules are ported from misaki (Kokoro's reference
    // G2P library), `misaki/en.py`: `Lexicon.stem_s`/`_s`, `stem_ed`/`_ed` and
    // `stem_ing`/`_ing`. Copyright hexgrad, Apache License 2.0; see
    // ThirdPartyNotices/misaki.txt. Changes from misaki: a word counts as known
    // only if it is in the gold or silver dictionary; "-ed" and "-ing" build on
    // a word's verb pronunciation when it has one (so "lived" uses the verb
    // "live", not the adjective); and speech-swift's "-ied" → "-y" and
    // doubled-consonant "-ed" steps are kept, after misaki's own.

    /// Sounds after which an American "t" becomes a flap ("ɾ") before an
    /// unstressed vowel: misaki's `US_TAUS`.
    private static let usFlapAfter: Set<Character> = Set("AIOWYiuæɑəɛɪɹʊʌ")

    private func stemAndLookup(_ word: String) -> String? {
        if let result = stemS(word) { return result }
        if let result = stemEd(word) { return result }
        if let result = stemIng(word) { return result }
        return nil
    }

    private func isKnown(_ word: String) -> Bool {
        goldDict[word] != nil || silverDict[word] != nil
    }

    /// A known word's sounds, preferring its verb pronunciation if it has one.
    private func verbSounds(_ word: String) -> String? {
        lookupDict(word, pos: "VERB")
    }

    /// "-s": try the word minus "s" first (so "ambulances" is built from
    /// "ambulance"), then minus "es", then "-ies" → "-y".
    private func stemS(_ word: String) -> String? {
        guard word.count >= 3, word.hasSuffix("s") else { return nil }
        let stem: String
        if !word.hasSuffix("ss"), isKnown(String(word.dropLast())) {
            stem = String(word.dropLast())
        } else if word.count > 4, word.hasSuffix("es"), !word.hasSuffix("ies"), isKnown(String(word.dropLast(2))) {
            stem = String(word.dropLast(2))
        } else if word.count > 4, word.hasSuffix("ies"), isKnown(String(word.dropLast(3)) + "y") {
            stem = String(word.dropLast(3)) + "y"
        } else {
            return nil
        }
        return lookupDict(stem, pos: nil).flatMap(sEnding)
    }

    /// misaki `_s`: "s" after p t k f θ; an extra syllable after s z ʃ ʒ ʧ ʤ;
    /// otherwise "z".
    func sEnding(_ stem: String) -> String? {
        guard let last = stem.last else { return nil }
        if "ptkfθ".contains(last) { return stem + "s" }
        if "szʃʒʧʤ".contains(last) { return stem + (usesBritishDictionaries ? "ɪ" : "ᵻ") + "z" }
        return stem + "z"
    }

    /// "-ed": try the word minus "d" first (so "completed" is built from
    /// "complete" and "hated" from "hate", not "hat"), then minus "ed", then
    /// "-ied" → "-y", then a doubled final consonant ("planned" → "plan").
    private func stemEd(_ word: String) -> String? {
        guard word.count >= 4, word.hasSuffix("d") else { return nil }
        var stem: String?
        if !word.hasSuffix("dd"), isKnown(String(word.dropLast())) {
            stem = String(word.dropLast())
        } else if word.count > 4, word.hasSuffix("ed"), !word.hasSuffix("eed"), isKnown(String(word.dropLast(2))) {
            stem = String(word.dropLast(2))
        } else if word.hasSuffix("ied"), isKnown(String(word.dropLast(3)) + "y") {
            stem = String(word.dropLast(3)) + "y"
        } else if word.hasSuffix("ed") {
            let chars = Array(word.dropLast(2))
            if chars.count >= 2, chars[chars.count - 1] == chars[chars.count - 2] {
                let undoubled = String(chars.dropLast())
                if isKnown(undoubled) { stem = undoubled }
            }
        }
        guard let stem else { return nil }
        return verbSounds(stem).flatMap(edEnding)
    }

    /// misaki `_ed`: "t" after p k f θ ʃ s ʧ; an extra syllable after d and
    /// t, where an American t after a vowel or r becomes the flap
    /// ("completed" → kəmplˈiɾᵻd); otherwise "d".
    func edEnding(_ stem: String) -> String? {
        guard let last = stem.last else { return nil }
        if "pkfθʃsʧ".contains(last) { return stem + "t" }
        if last == "d" { return stem + (usesBritishDictionaries ? "ɪ" : "ᵻ") + "d" }
        if last != "t" { return stem + "d" }
        let chars = Array(stem)
        if usesBritishDictionaries || chars.count < 2 { return stem + "ɪd" }
        if Self.usFlapAfter.contains(chars[chars.count - 2]) { return String(stem.dropLast()) + "ɾᵻd" }
        return stem + "ᵻd"
    }

    /// "-ing": the word minus "ing", then plus "e" ("making" → "make"), then
    /// a doubled final consonant or "-cking" ("running" → "run").
    private func stemIng(_ word: String) -> String? {
        guard word.count >= 5, word.hasSuffix("ing") else { return nil }
        let base = String(word.dropLast(3))
        let stem: String
        if word.count > 5, isKnown(base) {
            stem = base
        } else if isKnown(base + "e") {
            stem = base + "e"
        } else if word.count > 5, Self.endsWithDoubledConsonantIng(word), isKnown(String(word.dropLast(4))) {
            stem = String(word.dropLast(4))
        } else {
            return nil
        }
        return verbSounds(stem).flatMap(ingEnding)
    }

    /// misaki's `([bcdgklmnprstvxz])\1ing$|cking$`.
    static func endsWithDoubledConsonantIng(_ word: String) -> Bool {
        if word.hasSuffix("cking") { return true }
        let chars = Array(word.dropLast(3))
        guard chars.count >= 2, let last = chars.last, chars[chars.count - 2] == last else { return false }
        return "bcdgklmnprstvxz".contains(last)
    }

    /// misaki `_ing`: "ɪŋ", with the American flap after a vowel or r
    /// ("getting" → ɡˈɛɾɪŋ). British stems ending in "ə" or "ː" are left to
    /// the guesser, as misaki does (it would need a linking "r").
    func ingEnding(_ stem: String) -> String? {
        guard let last = stem.last else { return nil }
        if usesBritishDictionaries {
            if last == "ə" || last == "ː" { return nil }
            return stem + "ɪŋ"
        }
        let chars = Array(stem)
        if last == "t", chars.count > 1, Self.usFlapAfter.contains(chars[chars.count - 2]) {
            return String(stem.dropLast()) + "ɾɪŋ"
        }
        return stem + "ɪŋ"
    }

    // MARK: - BART G2P Neural Fallback

    /// The G2P model is a BART export, and BART's learned position embeddings
    /// reserve their first two rows: position `i` is row `i + 2` (the table
    /// has 66 rows for 64 positions). The exported encoder adds this offset
    /// itself; the exported decoder takes `position_ids` as given, so they must
    /// start at 2. Starting them at 0 shifts every position and the guesses
    /// come out garbled (0.8% of dictionary words guessed exactly, against
    /// 67.5% with the offset).
    static let g2pDecoderPositionOffset = 2

    /// Use the CoreML BART encoder-decoder to phonemize an OOV word.
    private func bartG2P(_ word: String) -> String? {
        guard let encoder = g2pEncoder, let decoder = g2pDecoder else { return nil }
        guard !graphemeToId.isEmpty else { return nil }

        // Encode graphemes
        var inputIds: [Int32] = [Int32(g2pBosId)]
        for char in word {
            let s = String(char)
            if let id = graphemeToId[s] {
                inputIds.append(Int32(id))
            } else if let id = graphemeToId[s.lowercased()] {
                inputIds.append(Int32(id))
            } else {
                inputIds.append(Int32(graphemeToId["<unk>"] ?? 3))
            }
        }
        inputIds.append(Int32(g2pEosId))

        let seqLen = inputIds.count
        guard seqLen <= 64 else { return nil }

        do {
            // Run encoder
            let encInput = try MLMultiArray(shape: [1, seqLen as NSNumber], dataType: .int32)
            let encPtr = encInput.dataPointer.assumingMemoryBound(to: Int32.self)
            for i in 0..<seqLen { encPtr[i] = inputIds[i] }

            let encFeatures = try MLDictionaryFeatureProvider(dictionary: [
                "input_ids": MLFeatureValue(multiArray: encInput),
            ])
            let encOutput = try encoder.prediction(from: encFeatures)
            guard let hiddenStates = encOutput.featureValue(for: "encoder_hidden_states")?.multiArrayValue else {
                return nil
            }

            // Autoregressive decoding
            var decoderIds: [Int32] = [Int32(g2pBosId)]
            let maxDecLen = 64

            for _ in 0..<maxDecLen {
                let decLen = decoderIds.count

                let decInput = try MLMultiArray(shape: [1, decLen as NSNumber], dataType: .int32)
                let decPtr = decInput.dataPointer.assumingMemoryBound(to: Int32.self)
                for i in 0..<decLen { decPtr[i] = decoderIds[i] }

                let posIds = try MLMultiArray(shape: [1, decLen as NSNumber], dataType: .int32)
                let posPtr = posIds.dataPointer.assumingMemoryBound(to: Int32.self)
                for i in 0..<decLen { posPtr[i] = Int32(i + Self.g2pDecoderPositionOffset) }

                let mask = try MLMultiArray(shape: [1, decLen as NSNumber, decLen as NSNumber], dataType: .float32)
                let maskPtr = mask.dataPointer.assumingMemoryBound(to: Float.self)
                for i in 0..<decLen {
                    for j in 0..<decLen {
                        maskPtr[i * decLen + j] = (j <= i) ? 0.0 : -Float.greatestFiniteMagnitude
                    }
                }

                let decFeatures = try MLDictionaryFeatureProvider(dictionary: [
                    "decoder_input_ids": MLFeatureValue(multiArray: decInput),
                    "encoder_hidden_states": MLFeatureValue(multiArray: hiddenStates),
                    "position_ids": MLFeatureValue(multiArray: posIds),
                    "causal_mask": MLFeatureValue(multiArray: mask),
                ])

                let decOutput = try decoder.prediction(from: decFeatures)
                guard let logits = decOutput.featureValue(for: "logits")?.multiArrayValue else {
                    break
                }

                // Greedy: take argmax of last position. Read through the
                // array's strides rather than assuming [1, decLen, vocab] is
                // packed: Core ML may pad rows on some devices.
                let vocabSize = logits.shape.last!.intValue
                let strides = logits.strides.map(\.intValue)
                let lastOffset = (decLen - 1) * strides[strides.count - 2]
                let vocabStride = strides[strides.count - 1]
                var maxId = 0
                var maxVal: Float = -.infinity
                if logits.dataType == .float16 {
                    let lPtr = logits.dataPointer.assumingMemoryBound(to: Float16.self)
                    for v in 0..<vocabSize {
                        let val = Float(lPtr[lastOffset + v * vocabStride])
                        if val > maxVal { maxVal = val; maxId = v }
                    }
                } else {
                    let lPtr = logits.dataPointer.assumingMemoryBound(to: Float.self)
                    for v in 0..<vocabSize {
                        let val = lPtr[lastOffset + v * vocabStride]
                        if val > maxVal { maxVal = val; maxId = v }
                    }
                }

                if maxId == g2pEosId { break }
                decoderIds.append(Int32(maxId))
            }

            // Convert IDs to phonemes
            var result = ""
            for id in decoderIds.dropFirst() { // skip BOS
                let intId = Int(id)
                if intId != g2pPadId && intId != g2pBosId && intId != g2pEosId,
                   let phoneme = idToPhoneme[intId] {
                    result += phoneme
                }
            }
            return result.isEmpty ? nil : result
        } catch {
            return nil
        }
    }

    // MARK: - Text Normalization

    private func normalizeText(_ text: String) -> String {
        var result = text
        let contractions: [(String, String)] = [
            ("can't", "can not"), ("won't", "will not"), ("don't", "do not"),
            ("doesn't", "does not"), ("didn't", "did not"), ("isn't", "is not"),
            ("aren't", "are not"), ("wasn't", "was not"), ("weren't", "were not"),
            ("couldn't", "could not"), ("wouldn't", "would not"), ("shouldn't", "should not"),
            ("haven't", "have not"), ("hasn't", "has not"), ("hadn't", "had not"),
            ("i'm", "i am"), ("i've", "i have"), ("i'll", "i will"), ("i'd", "i would"),
            ("you're", "you are"), ("you've", "you have"), ("you'll", "you will"),
            ("he's", "he is"), ("she's", "she is"), ("it's", "it is"),
            ("we're", "we are"), ("we've", "we have"), ("we'll", "we will"),
            ("they're", "they are"), ("they've", "they have"), ("they'll", "they will"),
            ("that's", "that is"), ("there's", "there is"), ("let's", "let us"),
        ]
        let lower = result.lowercased()
        for (contraction, expansion) in contractions {
            if lower.contains(contraction) {
                result = result.replacingOccurrences(of: contraction, with: expansion, options: .caseInsensitive)
            }
        }
        while result.contains("  ") {
            result = result.replacingOccurrences(of: "  ", with: " ")
        }
        return result.trimmingCharacters(in: .whitespaces)
    }

    /// A piece of text from `splitWords`, with where it starts (in characters).
    struct TextPiece {
        let text: String
        let offset: Int
    }

    /// Words, single spaces and single punctuation marks, in order. Three
    /// dots become one ellipsis, and "--" one dash.
    func splitWords(_ text: String) -> [TextPiece] {
        var pieces: [TextPiece] = []
        var current = ""
        var currentStart = 0
        let chars = Array(text)
        var index = 0
        func flush() {
            if !current.isEmpty { pieces.append(TextPiece(text: current, offset: currentStart)); current = "" }
        }
        while index < chars.count {
            let char = chars[index]
            if char.isWhitespace {
                flush()
                pieces.append(TextPiece(text: " ", offset: index))
            } else if char.isPunctuation || char.isSymbol {
                flush()
                if char == ".", index + 2 < chars.count, chars[index + 1] == ".", chars[index + 2] == "." {
                    pieces.append(TextPiece(text: "…", offset: index))
                    index += 3
                    continue
                }
                if char == "-", index + 1 < chars.count, chars[index + 1] == "-" {
                    pieces.append(TextPiece(text: "—", offset: index))
                    index += 2
                    continue
                }
                pieces.append(TextPiece(text: String(char), offset: index))
            } else {
                if current.isEmpty { currentStart = index }
                current.append(char)
            }
            index += 1
        }
        flush()
        return pieces
    }

    /// The symbol the voice gets for a punctuation mark, or nil if it's not
    /// spoken. Kokoro was trained on misaki's output, which keeps
    /// `; : , . ! ? — … " “ ” ( )`, so these all reach the voice and shape
    /// its pauses and intonation. A hyphen inside a word ("well-known") is
    /// silent; one standing between spaces is a dash.
    private func punctuationToPhoneme(_ text: String, previous: String? = nil, next: String? = nil) -> String? {
        switch text {
        case ",", ".", "!", "?", ";", ":", "…", "(", ")", "“", "”":
            return text
        case "—", "–", "―":
            return "—"
        case "-":
            let spaced = (previous == nil || previous == " ") && (next == nil || next == " ")
            return spaced ? "—" : nil
        case "\"":
            // A straight quote opens after a space (or at the start), else closes.
            return previous == nil || previous == " " || previous == "(" ? "“" : "”"
        case "[": return "("
        case "]": return ")"
        default: return nil
        }
    }

    // MARK: - POS Tagging

    /// A Penn Treebank-style tag for each word piece (nil for spaces and
    /// marks), from Apple's word classes. misaki's dictionaries file their
    /// alternative pronunciations under these tags (VERB, NOUN, ADJ, ADV, DT,
    /// VBD…). Each word is tagged where it stands, so "I live" and "a live
    /// show" get different tags.
    func tagWords(_ text: String, pieces: [TextPiece]) -> [String?] {
        var tagAtOffset: [Int: String] = [:]
        tagger.string = text
        tagger.enumerateTags(in: text.startIndex..<text.endIndex, unit: .word, scheme: .lexicalClass,
                             options: [.omitWhitespace, .omitPunctuation]) { tag, range in
            if let tag, let penn = Self.pennTag(tag) {
                tagAtOffset[text.distance(from: text.startIndex, to: range.lowerBound)] = penn
            }
            return true
        }
        return pieces.map { tagAtOffset[$0.offset] }
    }

    static func pennTag(_ tag: NLTag) -> String? {
        switch tag {
        case .noun: return "NN"
        case .verb: return "VB"
        case .adjective: return "JJ"
        case .adverb: return "RB"
        case .pronoun: return "PRP"
        case .determiner: return "DT"
        case .preposition: return "IN"
        case .particle: return "RP"
        case .conjunction: return "CC"
        case .number: return "CD"
        case .interjection: return "UH"
        case .classifier, .idiom, .otherWord: return nil
        default: return nil
        }
    }

    /// Apple's tagger doesn't tell past from present, but a few dictionary
    /// words need it ("read": rˈid / rˈɛd; "wound": wˈund / wˈWnd). A verb
    /// is the base form (the dictionary's DEFAULT) after "to", a modal or
    /// "do", after "let"/"please", or as the first word of a sentence (an
    /// order: "Read this."); otherwise, in a book's usual past-tense
    /// narration, it's past (VBD). After "have"/"be" forms it's a past
    /// participle (VBN).
    func refineTag(_ tag: String?, word: String, at index: Int, in tokens: [EnglishToken]) -> String? {
        guard tag == "VB", Self.tenseSensitiveWords.contains(word.lowercased()) else { return tag }
        var previousWord: String?
        var position = index - 1
        while position >= 0 {
            let token = tokens[position]
            if token.kind == .word { previousWord = token.text.lowercased(); break }
            if token.kind == .punctuation, Self.phraseEndMarks.contains(where: { token.text.contains($0) }) { break }
            position -= 1
        }
        guard let previous = previousWord?.replacingOccurrences(of: "\u{02BC}", with: "'")
            .replacingOccurrences(of: "\u{2019}", with: "'") else { return "VB" }
        if Self.baseFormBefore.contains(previous) { return "VB" }
        if Self.participleBefore.contains(previous) { return "VBN" }
        return "VBD"
    }

    static let tenseSensitiveWords: Set<String> = ["read", "reread", "wound"]
    static let baseFormBefore: Set<String> = [
        "to", "will", "would", "shall", "should", "can", "could", "may", "might", "must",
        "do", "does", "did", "don't", "doesn't", "didn't", "won't", "wouldn't", "can't", "cannot",
        "couldn't", "shouldn't", "mustn't", "let", "please", "i'll", "you'll", "we'll", "they'll", "he'll", "she'll",
    ]
    static let participleBefore: Set<String> = [
        "have", "has", "had", "having", "i've", "you've", "we've", "they've", "be", "been", "being",
        "is", "are", "was", "were", "am", "get", "got", "gets", "getting",
    ]

    // MARK: - Dictionary Parsing

    private func parseDictionary(from url: URL) throws -> [String: DictEntry] {
        let data = try Data(contentsOf: url)
        guard let json = try JSONSerialization.jsonObject(with: data) as? [String: Any] else { return [:] }
        var dict = [String: DictEntry]()
        for (key, value) in json {
            if let phonemes = value as? String {
                dict[key] = .simple(phonemes)
            } else if let posMap = value as? [String: String?] {
                var resolved = [String: String]()
                for (pos, pron) in posMap {
                    if let p = pron { resolved[pos] = p }
                }
                if !resolved.isEmpty { dict[key] = .heteronym(resolved) }
            }
        }
        return dict
    }

    private func growDictionary(_ dict: inout [String: DictEntry]) {
        var additions = [String: DictEntry]()
        for (key, entry) in dict {
            if key == key.lowercased() && !key.isEmpty {
                let capitalized = key.prefix(1).uppercased() + key.dropFirst()
                if dict[capitalized] == nil { additions[capitalized] = entry }
            }
            if key.first?.isUppercase == true {
                let lower = key.lowercased()
                if dict[lower] == nil { additions[lower] = entry }
            }
        }
        for (key, entry) in additions { dict[key] = entry }
    }
}
