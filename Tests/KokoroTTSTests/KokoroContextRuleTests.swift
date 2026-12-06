// Added for Book To Voice (fate-limited/speech-swift): see CHANGES.md.

import XCTest
@testable import KokoroTTS

/// English rules that depend on grammar or on the next word, and the
/// punctuation that reaches the voice. Small dictionaries in a temporary
/// folder; no model download needed.
final class KokoroContextRuleTests: XCTestCase {

    private var folder: URL!
    private var phonemizer: KokoroPhonemizer!

    override func setUpWithError() throws {
        folder = FileManager.default.temporaryDirectory
            .appendingPathComponent("KokoroContextRuleTests-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        let gold: [String: Any] = [
            "apple": "ˈæpᵊl", "book": "bˈʊk", "go": "ɡˈO", "eat": "ˈit", "he": "hi", "she": "ʃi",
            "it": "ɪt", "here": "hˈɪɹ", "show": "ʃˈO", "paused": "pˈɔzd", "then": "ðˈɛn", "left": "lˈɛft",
            "yes": "jˈɛs", "said": "sˈɛd", "where": "wˈɛɹ", "will": ["DEFAULT": "wɪl", "None": "wˈɪl"],
            "can": ["DEFAULT": "kæn", "None": "kˈæn"], "we": "wi", "they": "ðA", "was": "wʌz",
            "read": ["ADJ": "ɹˈɛd", "DEFAULT": "ɹˈid", "VBD": "ɹˈɛd", "VBN": "ɹˈɛd", "VBP": "ɹˈɛd"],
            "live": ["DEFAULT": "lˈIv", "VERB": "lˈɪv"],
            "close": ["DEFAULT": "klˈOs", "NOUN": "klˈOz", "VERB": "klˈOz"],
            "door": "dˈɔɹ", "please": "plˈiz", "music": "mjˈuzɪk", "in": "ɪn", "come": "kˈʌm",
            "used": ["DEFAULT": "jˈuzd", "VBD": "jˈust"], "to": "tˈu", "letter": "lˈɛɾəɹ",
            "town": "tˈWn", "near": "nˈɪɹ", "very": "vˈɛɹi", "the": "ðə",
        ]
        try JSONSerialization.data(withJSONObject: gold).write(to: folder.appendingPathComponent("us_gold.json"))
        var vocab: [String: Int] = ["<pad>": 0, "<bos>": 1, "<eos>": 2]
        for (index, symbol) in " !\"(),.:;?—“”…".map(String.init).enumerated() { vocab[symbol] = 10 + index }
        phonemizer = KokoroPhonemizer(vocab: vocab)
        try phonemizer.loadDictionaries(from: folder)
    }

    override func tearDownWithError() throws {
        try? FileManager.default.removeItem(at: folder)
    }

    private func sounds(_ text: String) -> String { phonemizer.textToPhonemes(text) }

    func testTheBeforeAVowel() {
        XCTAssertEqual(sounds("the apple"), "ði ˈæpᵊl")
        XCTAssertEqual(sounds("the book"), "ðə bˈʊk")
    }

    func testToBeforeAVowelAndAtTheEnd() {
        XCTAssertEqual(sounds("to go"), "tə ɡˈO")
        XCTAssertEqual(sounds("to eat"), "tʊ ˈit")
        XCTAssertEqual(sounds("where to?"), "wˈɛɹ tˈu?")
    }

    func testStressedFormAtTheEndOfAPhrase() {
        XCTAssertEqual(sounds("we can go"), "wi kæn ɡˈO")
        XCTAssertEqual(sounds("we can."), "wi kˈæn.")
    }

    func testReadInPastNarrationAndAfterAModal() {
        XCTAssertTrue(sounds("She read the letter.").contains("ɹˈɛd"))
        XCTAssertTrue(sounds("She will read the letter.").contains("ɹˈid"))
        XCTAssertTrue(sounds("He was read the letter.").contains("ɹˈɛd"))
        XCTAssertTrue(sounds("Please read it.").contains("ɹˈid"))
    }

    func testLiveAsAVerbAndAsAnAdjective() {
        XCTAssertTrue(sounds("They live here.").contains("lˈɪv"))
        XCTAssertTrue(sounds("He went to the live show.").contains("lˈIv"))
    }

    func testCloseAsAVerb() {
        XCTAssertTrue(sounds("Please close the door.").contains("klˈOz"))
    }

    func testUsedTo() {
        XCTAssertTrue(sounds("We used to go.").contains("jˈust"))
    }

    func testRealPunctuationReachesTheVoice() {
        let result = sounds("He paused — then left... \"Yes,\" she said (very near).")
        for mark in ["—", "…", "“", "”", "(", ")", ",", "."] {
            XCTAssertTrue(result.contains(mark), "missing \(mark) in \(result)")
        }
        XCTAssertTrue(sounds("He paused--then left.").contains("—"))
        // A hyphen inside a word is silent.
        XCTAssertFalse(sounds("well-known").contains("—"))
    }

    func testFinalMarkReachesTheVoice() {
        for text in ["Come here.", "Come here?", "Come here!", "“Come here.”", "Come here…"] {
            let ids = phonemizer.tokenize(text)
            let voiced = phonemizer.voicePhonemes(for: text)
            XCTAssertTrue(voiced.contains(where: { ".?!…".contains($0) }), "no final mark in \(voiced) for \(text)")
            XCTAssertEqual(ids.first, phonemizer.bosId)
            XCTAssertEqual(ids.last, phonemizer.eosId)
        }
    }

    /// Kokoro starts and ends every call with id 0 (no symbol). Ids 1 and 2
    /// are ";" and ":", which made the voice end sentences as if unfinished.
    func testStartAndEndMarkersAreKokorosSilentZero() {
        XCTAssertEqual(phonemizer.bosId, 0)
        XCTAssertEqual(phonemizer.eosId, 0)
        let ids = phonemizer.tokenize("Come here.")
        XCTAssertEqual(ids.first, 0)
        XCTAssertEqual(ids.last, 0)
        XCTAssertFalse(ids.dropFirst().dropLast().contains(0))
    }
}
