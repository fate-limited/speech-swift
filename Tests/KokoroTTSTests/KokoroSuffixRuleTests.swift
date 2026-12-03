// Added for Book To Voice (fate-limited/speech-swift): see CHANGES.md.

import XCTest
@testable import KokoroTTS

/// English suffix rules, special words and British dictionaries. Uses small
/// dictionaries written to a temporary folder, so no model download is needed.
final class KokoroSuffixRuleTests: XCTestCase {

    private var folder: URL!

    override func setUpWithError() throws {
        folder = FileManager.default.temporaryDirectory
            .appendingPathComponent("KokoroSuffixRuleTests-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        try write("us_gold.json", [
            "ambulance": "ˈæmbjələns",
            "church": "ʧˈɜɹʧ",
            "judge": "ʤˈʌʤ",
            "cat": "kˈæt",
            "dog": "dˈɔɡ",
            "complete": "kəmplˈit",
            "hate": "hˈAt",
            "hat": "hˈæt",
            "rat": "ɹˈæt",
            "rate": "ɹˈAt",
            "decide": "dəsˈId",
            "hope": "hˈOp",
            "watch": "wˈɑʧ",
            "arrive": "əɹˈIv",
            "plan": "plˈæn",
            "carry": "kˈɛɹi",
            "make": "mˈAk",
            "get": "ɡˈɛt",
            "run": "ɹˈʌn",
            "live": ["DEFAULT": "lˈIv", "VERB": "lˈɪv"],
        ])
        try write("gb_gold.json", [
            "complete": "kəmplˈiːt",
            "church": "ʧˈɜːʧ",
            "decide": "dɪsˈId",
            "get": "ɡˈɛt",
        ])
    }

    override func tearDownWithError() throws {
        try? FileManager.default.removeItem(at: folder)
    }

    private func write(_ name: String, _ entries: [String: Any]) throws {
        let data = try JSONSerialization.data(withJSONObject: entries)
        try data.write(to: folder.appendingPathComponent(name))
    }

    private func phonemizer(british: Bool = false) throws -> KokoroPhonemizer {
        let phonemizer = KokoroPhonemizer(vocab: ["<pad>": 0, "<bos>": 1, "<eos>": 2])
        try phonemizer.loadDictionaries(from: folder, british: british)
        return phonemizer
    }

    // MARK: - "-s"

    func testPluralAfterSibilantAddsSyllable() throws {
        let p = try phonemizer()
        // Regression: "ambulances" used to be "ambulance" + "z" (no extra syllable).
        XCTAssertEqual(p.textToPhonemes("ambulances"), "ˈæmbjələnsᵻz")
        XCTAssertEqual(p.textToPhonemes("churches"), "ʧˈɜɹʧᵻz")
        XCTAssertEqual(p.textToPhonemes("judges"), "ʤˈʌʤᵻz")
    }

    func testPluralVoicedAndVoiceless() throws {
        let p = try phonemizer()
        XCTAssertEqual(p.textToPhonemes("cats"), "kˈæts")
        XCTAssertEqual(p.textToPhonemes("dogs"), "dˈɔɡz")
        XCTAssertEqual(p.textToPhonemes("carries"), "kˈɛɹiz")
    }

    // MARK: - "-ed"

    func testEdTriesWordMinusDFirst() throws {
        let p = try phonemizer()
        // Regression: "completed" was not found ("complet" is not a word) and
        // "hated"/"rated" were built from "hat"/"rat".
        XCTAssertEqual(p.textToPhonemes("completed"), "kəmplˈiɾᵻd")
        XCTAssertEqual(p.textToPhonemes("hated"), "hˈAɾᵻd")
        XCTAssertEqual(p.textToPhonemes("rated"), "ɹˈAɾᵻd")
        XCTAssertEqual(p.textToPhonemes("arrived"), "əɹˈIvd")
    }

    func testEdEndings() throws {
        let p = try phonemizer()
        XCTAssertEqual(p.textToPhonemes("decided"), "dəsˈIdᵻd")
        XCTAssertEqual(p.textToPhonemes("hoped"), "hˈOpt")
        // Regression: "ʧ" was missing from the voiceless sounds.
        XCTAssertEqual(p.textToPhonemes("watched"), "wˈɑʧt")
        XCTAssertEqual(p.textToPhonemes("planned"), "plˈænd")
        XCTAssertEqual(p.textToPhonemes("carried"), "kˈɛɹid")
    }

    func testEdUsesVerbPronunciation() throws {
        let p = try phonemizer()
        XCTAssertEqual(p.textToPhonemes("lived"), "lˈɪvd")
    }

    // MARK: - "-ing"

    func testIngEndings() throws {
        let p = try phonemizer()
        XCTAssertEqual(p.textToPhonemes("making"), "mˈAkɪŋ")
        XCTAssertEqual(p.textToPhonemes("getting"), "ɡˈɛɾɪŋ")
        XCTAssertEqual(p.textToPhonemes("running"), "ɹˈʌnɪŋ")
        XCTAssertEqual(p.textToPhonemes("living"), "lˈɪvɪŋ")
    }

    // MARK: - Special words

    func testPronounIAndLetterAUseKokoroSymbols() throws {
        let p = try phonemizer()
        XCTAssertEqual(p.textToPhonemes("i"), "ˌI")
        XCTAssertEqual(p.textToPhonemes("I"), "ˌI")
        XCTAssertEqual(p.textToPhonemes("A"), "ˈA")
    }

    // MARK: - British

    func testBritishDictionariesAndEndings() throws {
        let p = try phonemizer(british: true)
        XCTAssertTrue(p.usesBritishDictionaries)
        XCTAssertEqual(p.textToPhonemes("completed"), "kəmplˈiːtɪd")
        XCTAssertEqual(p.textToPhonemes("decided"), "dɪsˈIdɪd")
        XCTAssertEqual(p.textToPhonemes("churches"), "ʧˈɜːʧɪz")
        XCTAssertEqual(p.textToPhonemes("getting"), "ɡˈɛtɪŋ")
        XCTAssertEqual(p.textToPhonemes("of"), "ɒv")
    }

    func testSwitchingBackToAmerican() throws {
        let p = try phonemizer(british: true)
        try p.loadDictionaries(from: folder, british: false)
        XCTAssertFalse(p.usesBritishDictionaries)
        XCTAssertEqual(p.textToPhonemes("completed"), "kəmplˈiɾᵻd")
    }

    func testMissingBritishFilesKeepAmerican() throws {
        try FileManager.default.removeItem(at: folder.appendingPathComponent("gb_gold.json"))
        let p = try phonemizer()
        try p.loadDictionaries(from: folder, british: true)
        XCTAssertFalse(p.usesBritishDictionaries)
        XCTAssertEqual(p.textToPhonemes("completed"), "kəmplˈiɾᵻd")
    }

    // MARK: - G2P

    func testG2PDecoderPositionsStartAtTwo() {
        // BART reserves the first two rows of its position table; see
        // `g2pDecoderPositionOffset`.
        XCTAssertEqual(KokoroPhonemizer.g2pDecoderPositionOffset, 2)
    }
}
