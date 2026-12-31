// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors
//
// The switches (environment variables) a command reads, through one small reader, so the test for "off" and the
// number parsing are written once. A switch that is not set, or whose value is not of the kind asked for, reads as
// nil / false: the caller keeps its default. Where a command treats a value differently (off only on "0", an error
// for a bad value, a non-number that means something), it reads the raw value with the subscript and says so.

import Foundation

struct EnvironmentSwitches {
    private let values: [String: String]

    /// The process's environment, or `values` in its place.
    init(_ values: [String: String] = ProcessInfo.processInfo.environment) {
        self.values = values
    }

    /// The value as it is set, nil if the switch is not set.
    subscript(name: String) -> String? { values[name] }

    /// The switch is set to 0, off, no or false, in any case.
    func isOff(_ name: String) -> Bool {
        ["0", "off", "no", "false"].contains(values[name]?.lowercased() ?? "")
    }

    /// The switch is set to 1, on, yes or true, in any case.
    func flag(_ name: String) -> Bool {
        ["1", "on", "yes", "true"].contains(values[name]?.lowercased() ?? "")
    }

    /// The value as a number, nil if it is not one.
    func float(_ name: String) -> Float? { values[name].flatMap { Float($0) } }

    /// The value as a whole number, nil if it is not one.
    func int(_ name: String) -> Int? { values[name].flatMap { Int($0) } }

    /// The value as a number inside `range`, nil if it is not a number or lies outside.
    func float<R: RangeExpression<Float>>(_ name: String, in range: R) -> Float? {
        float(name).flatMap { range.contains($0) ? $0 : nil }
    }

    /// The value as a whole number inside `range`, nil if it is not one or lies outside.
    func int<R: RangeExpression<Int>>(_ name: String, in range: R) -> Int? {
        int(name).flatMap { range.contains($0) ? $0 : nil }
    }

    /// The numbers of a comma-separated value, in order, without the entries that are not numbers.
    func floats(_ name: String) -> [Float]? {
        values[name]?.split(separator: ",").compactMap { Float($0) }
    }
}
