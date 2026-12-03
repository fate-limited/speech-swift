// Added for Book To Voice (fate-limited/speech-swift): see CHANGES.md. Also offered upstream.


import XCTest
@testable import KokoroTTS
import AudioCommon

/// Regression test for the BART G2P fallback's decoder positions.
/// Downloads only the G2P files (not the voice model).
/// Run with: swift test --filter E2EKokoroG2PTests
final class E2EKokoroG2PTests: XCTestCase {

    /// Words from us_gold.json with their dictionary phonemes. With no
    /// dictionaries loaded, every word goes to the G2P model.
    private let dictionaryWords: [(String, String)] = [
        ("lanyard", "lˈænjəɹd"),
        ("parceled", "pˈɑɹsəld"),
        ("squashed", "skwˈɔʃt"),
        ("gramicidin", "ɡɹˌæməsˈIdᵊn"),
        ("wipeable", "wˈIpəbəl"),
        ("murmurous", "mˈɜɹməɹəs"),
        ("wheel", "wˈil"),
        ("infuser", "ɪnfjˈuzəɹ"),
        ("atropine", "ˈætɹəpˌin"),
        ("doorsill", "dˈɔɹsɪl"),
        ("implantation", "ˌɪmpləntˈAʃən"),
        ("monohull", "mˈɑnəhˌʌl"),
        ("reportage", "ɹəpˈɔɹɾɪʤ"),
        ("autochthons", "ɔtˈɑkθənz"),
        ("ciliolate", "sˈɪliələt"),
        ("canoness", "kˈænənəs"),
        ("oafishly", "ˈOfɪʃli"),
        ("superstation", "sˈupəɹstˌAʃən"),
        ("geography", "ʤiˈɑɡɹəfi"),
        ("swarthier", "swˈɔɹðiəɹ"),
    ]

    func testG2PFallbackIsCloseToDictionary() async throws {
        let modelId = KokoroTTSModel.defaultModelId
        let dir = try HuggingFaceDownloader.getCacheDirectory(for: modelId)
        try await HuggingFaceDownloader.downloadWeights(
            modelId: modelId, to: dir,
            additionalFiles: ["G2PEncoder.mlmodelc/**", "G2PDecoder.mlmodelc/**", "g2p_vocab.json", "vocab_index.json"])

        let phonemizer = try KokoroPhonemizer.loadVocab(from: dir.appendingPathComponent("vocab_index.json"))
        try phonemizer.loadG2PModels(
            encoderURL: dir.appendingPathComponent("G2PEncoder.mlmodelc", isDirectory: true),
            decoderURL: dir.appendingPathComponent("G2PDecoder.mlmodelc", isDirectory: true),
            vocabURL: dir.appendingPathComponent("g2p_vocab.json"))

        var errors = 0
        for (word, expected) in dictionaryWords {
            let guess = phonemizer.textToPhonemes(word)
            let distance = Self.editDistance(Self.unstressed(guess), Self.unstressed(expected))
            print("\(word): \(guess) (dictionary \(expected), \(distance) off)")
            errors += distance
        }
        let perWord = Double(errors) / Double(dictionaryWords.count)
        // Decoder positions starting at 0 gave about 3.3 wrong sounds per word.
        XCTAssertLessThan(perWord, 1.0, "G2P guesses are far from the dictionary: \(perWord) errors per word")
    }

    private static func unstressed(_ phonemes: String) -> [Character] {
        Array(phonemes.filter { $0 != "ˈ" && $0 != "ˌ" })
    }

    private static func editDistance(_ a: [Character], _ b: [Character]) -> Int {
        if a.isEmpty { return b.count }
        if b.isEmpty { return a.count }
        var row = Array(0...b.count)
        for i in 1...a.count {
            var previous = row[0]
            row[0] = i
            for j in 1...b.count {
                let current = row[j]
                row[j] = min(row[j] + 1, row[j - 1] + 1, previous + (a[i - 1] == b[j - 1] ? 0 : 1))
                previous = current
            }
        }
        return row[b.count]
    }
}
