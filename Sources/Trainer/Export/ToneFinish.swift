// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors
//
// The tone finish of a trained capture: black and white level from the capture's own photos, then a gentle S curve
// about their median brightness. One curve for the three channels, so there is no white balance in it. It is applied
// once, to the finished model, just before the PLY and the thumbnail are made from it
// (`TrainingDriver.exportInstantGS`), and to the colours of the finished mesh; training, the scores and the mesh's
// geometry see the model as trained. The PLY's header carries the
// four numbers (`plyComment`), so that it can be undone (`PLYReader.readTrainedGaussianPLY`).
//
// On a model the base colour (0.5 + C0·f_dc) goes through the curve, and the higher SH coefficients are multiplied by
// the curve's derivative there: exact for the levels, first order in the view-dependent part for the S curve. It acts
// on the decoded float values of a `SplatTable`, never on InstantGS's 8-bit SH codes, so nothing is quantized again.

import Foundation
import MLX

public struct ToneFinish: Equatable, Sendable {
    /// The input that becomes 0, and the one that becomes 1.
    public var black: Float
    public var white: Float
    /// Where the S curve is steepest (after the levels), and its slope there. It leaves 0 and 1 where they are.
    public var pivot: Float
    public var slope: Float

    public init(black: Float, white: Float, pivot: Float, slope: Float) {
        self.black = black
        self.white = white
        self.pivot = pivot
        self.slope = slope
    }

    /// Whether the developer switch (CLI `TONE`, the app's `SPLATELIER_TONE`) leaves the finish on: unless it is 0 or
    /// off.
    public static func isOn(setting: String?) -> Bool {
        !["0", "off", "no", "false"].contains(setting?.lowercased() ?? "")
    }

    // MARK: The curve

    /// `x` after the levels and the S curve. Not clamped: the S curve is the identity outside [0, 1].
    public func callAsFunction(_ x: Float) -> Float { sCurve((x - black) / (white - black)) }

    /// The derivative at `x`.
    public func derivative(_ x: Float) -> Float {
        sCurveDerivative((x - black) / (white - black)) / (white - black)
    }

    /// The input the curve takes to `y`.
    public func inverse(_ y: Float) -> Float {
        var x = y
        if y > 0, y < 1 {
            // The curve is monotone and keeps 0 and 1.
            var lo: Float = 0, hi: Float = 1
            for _ in 0..<26 {
                x = 0.5 * (lo + hi)
                if sCurve(x) < y { lo = x } else { hi = x }
            }
        }
        return x * (white - black) + black
    }

    private func sCurve(_ x: Float) -> Float {
        let u = Swift.min(1, Swift.max(0, x))
        let r = u < pivot ? u / pivot : (1 - u) / (1 - pivot)
        return x + (slope - 1) * (u - pivot) * r * r
    }

    private func sCurveDerivative(_ x: Float) -> Float {
        guard x >= 0, x <= 1 else { return 1 }
        let below = x < pivot
        let r = below ? x / pivot : (1 - x) / (1 - pivot)
        let d = below ? 1 / pivot : -1 / (1 - pivot)
        return 1 + (slope - 1) * (r * r + 2 * (x - pivot) * r * d)
    }

    // MARK: From the photos

    /// The photos' luma has to spread at least this much (standard deviation), or there is no finish.
    static let minContrast = 0.02

    /// How many photos the finish looks at, and about how wide it makes them.
    static let sampleCount = 40, sampleWidth = 216

    /// The photos to look at, of `count` in time order: spread evenly, without the first 5 %.
    public static func sampleIndices(count: Int) -> [Int] {
        guard count > 1 else { return Array(0..<count) }
        let n = Swift.min(count, sampleCount), first = Double(count) * 0.05, last = Double(count - 1)
        return (0..<n).map { Int(first + (last - first) * Double($0) / Double(n - 1)) }
    }

    /// The finish for a capture with these photos (`sampleIndices` of all, each read once; [H, W, 3] uint8, or float in [0, 1]). nil,
    /// which means none, for fewer than two photos and for photos without contrast (all black, all white).
    public init?(photos: some Collection<MLXArray>) {
        guard photos.count > 1 else { return nil }
        var statistics = Statistics()
        for photo in photos {
            let factor = Swift.max(1, Int((Double(photo.shape[1]) / Double(Self.sampleWidth)).rounded()))
            let small = AreaResampling.resample(photo, num: 1, den: factor)
            statistics.add(MLX.round(MLX.clip(small, min: 0, max: 1) * 255).asType(.uint8).reshaped([-1]).asArray(UInt8.self))
        }
        self.init(statistics)
    }

    /// The finish for these pixels (8-bit RGB triples), of at least two photos.
    init?(pixels: [UInt8]) {
        var statistics = Statistics()
        statistics.add(pixels)
        self.init(statistics)
    }

    private init?(_ s: Statistics) {
        guard s.count > 0, s.contrast >= Self.minContrast else { return nil }
        func clip(_ x: Double, _ lo: Double, _ hi: Double) -> Double { Swift.min(hi, Swift.max(lo, x)) }
        // At most 0.05 at each end, and the white end only if the brightest pixels stay below 0.93.
        let black = clip(s.luma(quantile: 0.005) - 0.02, 0, 0.05)
        let white = 1 - clip(0.93 - s.brightest(quantile: 0.995), 0, 0.05)
        let range = white - black
        self.init(black: Float(black), white: Float(white),
                  pivot: Float(clip((s.luma(quantile: 0.5) - black) / range, 0.35, 0.65)),
                  slope: Float(clip(0.25 / (s.contrast / range), 1, 1.2)))
    }

    /// Histograms of the pixels' luma (Rec. 709 weights on the sRGB values) and of their largest channel.
    private struct Statistics {
        /// The luma in 1/10000 of an 8-bit step is a whole number; bins of 100 of those (4e-5 of the range).
        private var lumas = [Int](repeating: 0, count: 25_501)
        private var largest = [Int](repeating: 0, count: 256)
        private var sum = 0.0, squares = 0.0
        private(set) var count = 0

        mutating func add(_ rgb: [UInt8]) {
            for i in stride(from: 0, to: rgb.count - 2, by: 3) {
                let r = Int(rgb[i]), g = Int(rgb[i + 1]), b = Int(rgb[i + 2])
                let y = 2126 * r + 7152 * g + 722 * b
                lumas[y / 100] += 1
                largest[Swift.max(r, Swift.max(g, b))] += 1
                let v = Double(y) / 2_550_000
                sum += v
                squares += v * v
            }
            count += rgb.count / 3
        }

        /// Standard deviation of the luma.
        var contrast: Double {
            let mean = sum / Double(count)
            return Swift.max(0, squares / Double(count) - mean * mean).squareRoot()
        }

        func luma(quantile q: Double) -> Double { quantile(q, of: lumas) / 25_500 }
        func brightest(quantile q: Double) -> Double { quantile(q, of: largest) / 255 }

        /// In bins; between two pixels linearly, as numpy's percentile.
        private func quantile(_ q: Double, of histogram: [Int]) -> Double {
            let rank = q * Double(count - 1), lower = Int(rank)
            let a = bin(ofRank: lower, in: histogram), b = bin(ofRank: Swift.min(lower + 1, count - 1), in: histogram)
            return Double(a) + Double(b - a) * (rank - Double(lower))
        }

        private func bin(ofRank rank: Int, in histogram: [Int]) -> Int {
            var below = 0
            for (i, n) in histogram.enumerated() {
                below += n
                if below > rank { return i }
            }
            return histogram.count - 1
        }
    }

    // MARK: The PLY header

    /// What the header line starts with. The viewer keeps the line in an edited copy (`SplatViewerFileFilter`).
    static let commentStart = "comment splatelier: tone finish applied; "

    /// The header line of a PLY that has the finish.
    public var plyComment: String {
        Self.commentStart + "black \(black), white \(white), pivot \(pivot), slope \(slope)"
    }

    /// The finish a PLY header (the text before `end_header`) says the splats have, nil without one.
    public init?(plyHeader header: String) {
        let lines = header.split(whereSeparator: \.isNewline).map { $0.trimmingCharacters(in: .whitespaces) }
        guard let line = lines.first(where: { $0.hasPrefix(Self.commentStart) }) else { return nil }
        var values: [String: Float] = [:]
        for part in line.dropFirst(Self.commentStart.count).split(separator: ",") {
            let words = part.split(separator: " ")
            if words.count == 2 { values[String(words[0])] = Float(words[1]) }
        }
        guard let black = values["black"], let white = values["white"], let pivot = values["pivot"],
              let slope = values["slope"], white > black, pivot > 0, pivot < 1 else { return nil }
        self.init(black: black, white: white, pivot: pivot, slope: slope)
    }
}

extension SplatTable {
    /// Applies the finish to the colours (`ToneFinish`). Not twice: nothing in the table says that it has it.
    public mutating func apply(_ finish: ToneFinish) {
        let c0 = GaussianModel.shC0, rc = restCoeffs
        for i in 0..<sh0.count {
            let x = 0.5 + c0 * sh0[i]
            sh0[i] = (finish(x) - 0.5) / c0
            let gain = finish.derivative(x)
            for c in 0..<rc { shRest[i * rc + c] *= gain }
        }
    }
}

extension TriangleMesh {
    /// Applies the finish to the vertex colours, which stay in [0, 1].
    public mutating func apply(_ finish: ToneFinish) {
        for i in colors.indices {
            for ch in 0..<3 { colors[i][ch] = Swift.min(1, Swift.max(0, finish(colors[i][ch]))) }
        }
    }
}

extension GaussianModel {
    /// The model before `finish` was applied to it.
    func undoing(_ finish: ToneFinish) -> GaussianModel {
        let bands = shN.shape[1]
        var base = sh0.asArray(Float.self), rest = shN.asArray(Float.self)
        for i in 0..<count {
            for ch in 0..<3 {
                let x = finish.inverse(0.5 + Self.shC0 * base[i * 3 + ch])
                base[i * 3 + ch] = (x - 0.5) / Self.shC0
                let gain = finish.derivative(x)
                for b in 0..<bands { rest[(i * bands + b) * 3 + ch] /= gain }
            }
        }
        let m = shallowCopy()
        m.sh0 = MLXArray(base, [count, 3])
        m.shN = MLXArray(rest, [count, bands, 3])
        return m
    }
}

extension PLYReader {
    /// `readGaussianPLY` with the tone finish that the header records undone: the model as trained, for scores against
    /// the photos.
    public static func readTrainedGaussianPLY(url: URL) throws -> GaussianModel {
        let model = try readGaussianPLY(url: url)
        guard let finish = toneFinish(url: url) else { return model }
        return model.undoing(finish)
    }

    /// The tone finish that a PLY's header records.
    public static func toneFinish(url: URL) -> ToneFinish? { PLYAxes.header(of: url).flatMap(ToneFinish.init(plyHeader:)) }
}
