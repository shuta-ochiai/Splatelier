// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors

import Foundation

/// A minimal reader of NumPy `.npy` files (little-endian, C order), for the InstantGS parity checks against
/// arrays dumped from the CUDA reference.
public struct NPYFile {
    public let descr: String
    public let shape: [Int]
    public let data: Data   // raw element bytes

    public enum Error: Swift.Error { case badHeader(String) }

    public init(url: URL) throws {
        let all = try Data(contentsOf: url)
        guard all.count > 10, all[0] == 0x93, String(decoding: all[1..<6], as: UTF8.self) == "NUMPY" else {
            throw Error.badHeader(url.path)
        }
        let major = all[6]
        let headerLength: Int
        let headerStart: Int
        if major == 1 {
            headerLength = Int(all[8]) | (Int(all[9]) << 8)
            headerStart = 10
        } else {
            headerLength = Int(all[8]) | (Int(all[9]) << 8) | (Int(all[10]) << 16) | (Int(all[11]) << 24)
            headerStart = 12
        }
        let header = String(decoding: all[headerStart..<(headerStart + headerLength)], as: UTF8.self)
        func value(_ key: String) -> String? {
            guard let r = header.range(of: "'\(key)':") else { return nil }
            return String(header[r.upperBound...]).trimmingCharacters(in: .whitespaces)
        }
        guard let d = value("descr"), let s = value("shape") else { throw Error.badHeader(header) }
        descr = String(d.dropFirst().prefix { $0 != "'" })
        let inner = s.dropFirst().prefix { $0 != ")" }
        shape = inner.split(separator: ",").compactMap { Int($0.trimmingCharacters(in: .whitespaces)) }
        data = all.subdata(in: (headerStart + headerLength)..<all.count)
    }

    /// The array `name` of a folder of dumps (`<folder>/<name>.npy`).
    init(in folder: URL, _ name: String) throws { try self.init(url: NPYFolder(folder).url(name)) }

    public var count: Int { shape.reduce(1, *) }

    public func array<T>(_ type: T.Type) -> [T] {
        data.withUnsafeBytes { raw in Array(raw.bindMemory(to: T.self).prefix(count)) }
    }

    public func floats() -> [Float] {
        switch descr {
        case "<f4": return array(Float.self)
        case "<f2": return array(Float16.self).map { Float($0) }
        case "<f8": return array(Double.self).map { Float($0) }
        default: fatalError("NPYFile.floats: unsupported \(descr)")
        }
    }
}

/// A folder of arrays dumped from the reference, each `<name>.npy`: `try npy("xyz")` reads one.
struct NPYFolder {
    let folder: URL
    init(_ folder: URL) { self.folder = folder }

    func url(_ name: String) -> URL { folder.appendingPathComponent(name + ".npy") }
    func has(_ name: String) -> Bool { FileManager.default.fileExists(atPath: url(name).path) }
    func callAsFunction(_ name: String) throws -> NPYFile { try NPYFile(url: url(name)) }
}
