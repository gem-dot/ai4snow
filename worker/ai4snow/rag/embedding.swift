import Foundation
import NaturalLanguage

// UTF-8 JSON lines in, one normalized vector per line. Same binary for build and lookup.
let models = ["zh": NLEmbedding.sentenceEmbedding(for: .simplifiedChinese),
              "en": NLEmbedding.sentenceEmbedding(for: .english)]
while let line = readLine() {
    guard let pair = try? JSONDecoder().decode([String].self, from: Data(line.utf8)),
          pair.count == 2, let model = models[pair[0]] ?? nil,
          let vector = model.vector(for: pair[1]) else {
        print("[]")
        fflush(stdout)
        continue
    }
    let norm = max(1e-12, sqrt(vector.reduce(0) { $0 + $1 * $1 }))
    let data = try JSONEncoder().encode(vector.map { Float($0 / norm) })
    print(String(decoding: data, as: UTF8.self))
    fflush(stdout)
}
