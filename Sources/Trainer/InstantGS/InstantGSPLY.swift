// SPDX-License-Identifier: AGPL-3.0-only AND Apache-2.0
// Copyright 2026 Splatelier contributors
//
// PLY I/O of the InstantGS port (utils/ply_utils.py read_ply / write_ply, scene/gaussian_model.py save_ply /
// load_ply and interface/gaussian_model.cpp packModelPly / loadModelPly / shRestFromPly of InstantGS, Apache-2.0,
// Copyright 2026 Jongyoon Kim and Jungdam Won), plus the float PLY Splatelier's eval and viewer load.
//
// Upstream's format: vertex x y z f_dc_0..2 (float), f_rest_0..44 (int8 codes, channel-major: 0..14 red,
// 15..29 green, 30..44 blue), opacity scale_0..2 rot_0..3 (float), then an element f_rest_exponent with one int8
// exponent per 32 vertices and f_rest column (value = code × 2^exponent). load_ply also takes float f_rest
// columns and quantizes them per block. The float PLY is the standard 3DGS layout with f_rest = code × 2^exponent
// (the reference run's converter), optionally with Splatelier's turned-axes header comment.

import Foundation

public enum InstantGSPLY {
    public enum Error: Swift.Error, CustomStringConvertible {
        case bad(String)
        public var description: String {
            switch self { case .bad(let s): return s }
        }
    }

    static let restNames = (0..<45).map { "f_rest_\($0)" }
    static let exponentElement = "f_rest_exponent"
    static let minBlockExponent = -126

    /// construct_list_of_attributes: the six property groups.
    static let groups: [[String]] = [["x", "y", "z"], ["f_dc_0", "f_dc_1", "f_dc_2"], restNames, ["opacity"],
                                     ["scale_0", "scale_1", "scale_2"], ["rot_0", "rot_1", "rot_2", "rot_3"]]

    // MARK: write

    /// save_ply: upstream's int8 SH-rest format (pack_model_ply + write_ply).
    public static func writeUpstream(_ p: InstantGSParameters, to url: URL) throws {
        let n = p.count
        let blocks = InstantGSParameters.wholeExponentBlocks(n) / 32
        var header = "ply\nformat binary_little_endian 1.0\nelement vertex \(n)\n"
        for (k, group) in groups.enumerated() {
            for name in group { header += "property \(k == 2 ? "char" : "float") \(name)\n" }
        }
        header += "element \(exponentElement) \(blocks)\n"
        for name in restNames { header += "property char \(name)\n" }
        header += "end_header\n"
        let vertexBytes = 24 + 45 + 32
        var data = Data(header.utf8)
        var body = [UInt8](repeating: 0, count: n * vertexBytes + blocks * 45)
        body.withUnsafeMutableBytes { raw in
            for g in 0..<n {
                var o = g * vertexBytes
                func put(_ v: Float) { raw.storeBytes(of: v.bitPattern.littleEndian, toByteOffset: o, as: UInt32.self); o += 4 }
                for k in 0..<3 { put(p.xyz[g * 3 + k]) }
                for k in 0..<3 { put(p.dc[g * 3 + k]) }
                for ch in 0..<3 {
                    for c in 0..<15 {
                        raw[o] = UInt8(bitPattern: p.shRest[InstantGSParameters.codeOffset(g, coefficient: c, channel: ch)])
                        o += 1
                    }
                }
                put(p.opacity[g])
                for k in 0..<3 { put(p.scaling[g * 3 + k]) }
                for k in 0..<4 { put(p.rotation[g * 4 + k]) }
            }
            var o = n * vertexBytes
            for b in 0..<blocks {
                for ch in 0..<3 {
                    for c in 0..<15 {
                        raw[o] = UInt8(bitPattern: p.shRest[InstantGSParameters.exponentOffset(block: b, coefficient: c, channel: ch)])
                        o += 1
                    }
                }
            }
        }
        data.append(contentsOf: body)
        try write(data, to: url)
    }

    /// The float 3DGS PLY: x y z f_dc_0..2 f_rest_0..44 opacity scale_0..2 rot_0..3, all float, f_rest dequantized.
    /// `turned` adds `PLYAxes.turnedComment` (a scene exported in the turned axes, so Splatelier's PLYReader turns
    /// the model back to the capture's Y-up world).
    public static func writeFloat(_ p: InstantGSParameters, to url: URL, turned: Bool) throws {
        let n = p.count
        var header = "ply\nformat binary_little_endian 1.0\n"
        if turned { header += PLYAxes.turnedComment + "\n" }
        header += "element vertex \(n)\n"
        for group in groups { for name in group { header += "property float \(name)\n" } }
        header += "end_header\n"
        let floatsPerVertex = 59
        var body = [Float](repeating: 0, count: n * floatsPerVertex)
        for g in 0..<n {
            var o = g * floatsPerVertex
            for k in 0..<3 { body[o] = p.xyz[g * 3 + k]; o += 1 }
            for k in 0..<3 { body[o] = p.dc[g * 3 + k]; o += 1 }
            for ch in 0..<3 {
                for c in 0..<15 {
                    let code = p.shRest[InstantGSParameters.codeOffset(g, coefficient: c, channel: ch)]
                    let e = Int(p.shRest[InstantGSParameters.exponentOffset(block: g / 32, coefficient: c, channel: ch)])
                    body[o] = Float(code) * Float(sign: .plus, exponent: e, significand: 1)
                    o += 1
                }
            }
            body[o] = p.opacity[g]; o += 1
            for k in 0..<3 { body[o] = p.scaling[g * 3 + k]; o += 1 }
            for k in 0..<4 { body[o] = p.rotation[g * 4 + k]; o += 1 }
        }
        var data = Data(header.utf8)
        body.withUnsafeBytes { data.append(contentsOf: $0) }
        try write(data, to: url)
    }

    static func write(_ data: Data, to url: URL) throws {
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        try data.write(to: url, options: .atomic)
    }

    // MARK: read

    struct Property { var name: String; var type: String; var offset: Int }
    struct Element { var name: String; var count: Int; var properties: [Property] = []; var stride = 0; var start = 0 }

    static let typeSizes: [String: Int] = [
        "char": 1, "uchar": 1, "short": 2, "ushort": 2, "int": 4, "uint": 4, "float": 4, "double": 8,
        "int8": 1, "uint8": 1, "int16": 2, "uint16": 2, "int32": 4, "uint32": 4, "float32": 4, "float64": 8]
    static let canonical: [String: String] = [
        "int8": "char", "uint8": "uchar", "int16": "short", "uint16": "ushort", "int32": "int", "uint32": "uint",
        "float32": "float", "float64": "double"]

    /// read_ply: the binary little-endian elements (comments and obj_info skipped).
    static func readElements(_ data: Data, path: String) throws -> [Element] {
        var elements: [Element] = []
        var position = 0
        func line() throws -> String {
            guard let nl = data[position...].firstIndex(of: 0x0a), nl - position < 4096 else {
                throw Error.bad("\(path): header line too long or missing")
            }
            let s = String(decoding: data[position...nl], as: UTF8.self)
            position = nl + 1
            return s
        }
        guard try line() == "ply\n" else { throw Error.bad("\(path): first line must be ply") }
        guard try line() == "format binary_little_endian 1.0\n" else {
            throw Error.bad("\(path): format line must be format binary_little_endian 1.0")
        }
        while true {
            let text = try line()
            let words = text.split(whereSeparator: { $0 == " " || $0 == "\n" || $0 == "\t" || $0 == "\r" }).map(String.init)
            if words == ["end_header"] { break }
            if words.first == "comment" || words.first == "obj_info" { continue }
            if words.count == 3, words[0] == "element", let c = Int(words[2]), c >= 0 {
                elements.append(Element(name: words[1], count: c))
            } else if words.count == 3, words[0] == "property", let size = typeSizes[words[1]], !elements.isEmpty {
                let type = canonical[words[1]] ?? words[1]
                elements[elements.count - 1].properties.append(
                    Property(name: words[2], type: type, offset: elements[elements.count - 1].stride))
                elements[elements.count - 1].stride += size
            } else {
                throw Error.bad("\(path): header line must be an element or a scalar property, got \(text.prefix(80))")
            }
        }
        for k in elements.indices {
            elements[k].start = position
            position += elements[k].count * elements[k].stride
        }
        guard position <= data.count else { throw Error.bad("\(path): file shorter than its header says") }
        return elements
    }

    /// load_ply: upstream's int8 format (with f_rest_exponent) or float f_rest columns (quantized per block).
    public static func read(_ url: URL) throws -> InstantGSParameters {
        let data = try Data(contentsOf: url)
        let path = url.path
        let elements = try readElements(data, path: path)
        guard let vertex = elements.first(where: { $0.name == "vertex" }) else { throw Error.bad("\(path): no vertex element") }
        let n = vertex.count
        func columns(_ names: [String], allowed: [String]) throws -> (offsets: [Int], type: String) {
            var type: String?
            var offsets: [Int] = []
            for name in names {
                guard let p = vertex.properties.first(where: { $0.name == name }), allowed.contains(p.type),
                      type == nil || type == p.type else {
                    let expected = allowed.map { $0 == "float" ? "all float32" : "all signed bytes" }.joined(separator: " or ")
                    throw Error.bad("\(path): vertex \(names[0])..\(names.last!) must be \(expected), got \(name)")
                }
                type = p.type
                offsets.append(p.offset)
            }
            return (offsets, type!)
        }
        let cols = try groups.enumerated().map { k, names in
            try columns(names, allowed: k == 2 ? ["float", "char"] : ["float"])
        }
        let blocksTotal = InstantGSParameters.wholeExponentBlocks(n)
        var params = InstantGSParameters(
            count: n, xyz: [Float](repeating: 0, count: n * 3), opacity: [Float](repeating: 0, count: n),
            scaling: [Float](repeating: 0, count: n * 3), rotation: [Float](repeating: 0, count: n * 4),
            dc: [Float](repeating: 0, count: n * 3), shRest: [Int8](repeating: 0, count: blocksTotal * 47))
        var restValues = [Float](repeating: 0, count: blocksTotal * 45)   // [padded N, 45] channel-major
        var restCodes = [Int8](repeating: 0, count: blocksTotal * 45)
        let int8Rest = cols[2].type == "char"
        data.withUnsafeBytes { raw in
            for g in 0..<n {
                let row = vertex.start + g * vertex.stride
                func f(_ offset: Int) -> Float { Float(bitPattern: UInt32(littleEndian: raw.loadUnaligned(fromByteOffset: row + offset, as: UInt32.self))) }
                for k in 0..<3 { params.xyz[g * 3 + k] = f(cols[0].offsets[k]) }
                for k in 0..<3 { params.dc[g * 3 + k] = f(cols[1].offsets[k]) }
                for j in 0..<45 {
                    if int8Rest { restCodes[g * 45 + j] = raw.load(fromByteOffset: row + cols[2].offsets[j], as: Int8.self) }
                    else { restValues[g * 45 + j] = f(cols[2].offsets[j]) }
                }
                params.opacity[g] = f(cols[3].offsets[0])
                for k in 0..<3 { params.scaling[g * 3 + k] = f(cols[4].offsets[k]) }
                for k in 0..<4 { params.rotation[g * 4 + k] = f(cols[5].offsets[k]) }
            }
        }
        let blocks = blocksTotal / 32
        var exponents = [Int8](repeating: 0, count: blocks * 45)   // [blocks, channel, coefficient]
        if int8Rest {
            guard let e = elements.first(where: { $0.name == exponentElement }) else {
                throw Error.bad("\(path): int8 f_rest needs a \(exponentElement) element")
            }
            guard e.count == blocks else { throw Error.bad("\(path): \(exponentElement) count must be \(blocks), got \(e.count)") }
            var offsets: [Int] = []
            for name in restNames {
                guard let p = e.properties.first(where: { $0.name == name }), p.type == "char" else {
                    throw Error.bad("\(path): \(exponentElement) f_rest_0..f_rest_44 must be all signed bytes, got \(name)")
                }
                offsets.append(p.offset)
            }
            var minimum = Int(Int8.max)
            data.withUnsafeBytes { raw in
                for b in 0..<blocks {
                    for j in 0..<45 {
                        let v = raw.load(fromByteOffset: e.start + b * e.stride + offsets[j], as: Int8.self)
                        exponents[b * 45 + j] = v
                        minimum = Swift.min(minimum, Int(v))
                    }
                }
            }
            if blocks > 0 && minimum < minBlockExponent {
                throw Error.bad("\(path): \(exponentElement) values must be at least \(minBlockExponent), got \(minimum)")
            }
        } else {
            // shRestBlockExponents: the smallest exponent whose int8 codes reach the block's largest magnitude,
            // then codes = round(value × 2^-exponent) (round half to even).
            for b in 0..<blocks {
                for j in 0..<45 {
                    var amax: Float = 0
                    for lane in 0..<32 { amax = Swift.max(amax, abs(restValues[(b * 32 + lane) * 45 + j])) }
                    let bits = amax.bitPattern
                    let biased = Int(bits >> 23)
                    let e = Swift.max((bits & 0x7fffff) <= 0x7e0000 ? biased - (127 + 6) : biased - (127 + 5), minBlockExponent)
                    exponents[b * 45 + j] = Int8(e)
                    let scale = Float(sign: .plus, exponent: -e, significand: 1)
                    for lane in 0..<32 {
                        let g = b * 32 + lane
                        restCodes[g * 45 + j] = Int8((restValues[g * 45 + j] * scale).rounded(.toNearestOrEven))
                    }
                }
            }
        }
        for g in 0..<n {
            for ch in 0..<3 {
                for c in 0..<15 {
                    params.shRest[InstantGSParameters.codeOffset(g, coefficient: c, channel: ch)] = restCodes[g * 45 + ch * 15 + c]
                }
            }
        }
        for b in 0..<blocks {
            for ch in 0..<3 {
                for c in 0..<15 {
                    params.shRest[InstantGSParameters.exponentOffset(block: b, coefficient: c, channel: ch)] = exponents[b * 45 + ch * 15 + c]
                }
            }
        }
        return params
    }
}
