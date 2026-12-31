// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Splatelier contributors
//
// Whether the system only took the GPU away from a command buffer (`InstantGSGPUAbort`), and the test hook that makes
// healthy work count as such.

import Foundation
import Metal

/// The errors of a command buffer that the system ended although nothing is wrong with the work in it. Metal reports
/// most of them as `MTLCommandBufferError.internal`, whose documentation says that the low-level code is in the
/// description; the codes themselves are not documented (the names are the ones the descriptions carry).
public enum InstantGSGPUAbort: Int, Sendable {
    /// It ran for too long.
    case timeout = 2
    /// It made no progress for too long.
    case hang = 3
    /// It was in the way when the GPU recovered from an error of other work.
    case innocentVictim = 5
    /// The app was in the background.
    case background = 6
    /// The user interface had to wait for it.
    case impactingInteractivity = 14

    /// nil: another error (a page fault, no memory, an invalid resource, access revoked after too many errors, …), which
    /// the same work would meet again.
    public init?(_ error: Error) {
        let e = error as NSError
        guard e.domain == MTLCommandBufferErrorDomain else { return nil }
        let underlying = e.userInfo[NSUnderlyingErrorKey] as? NSError
        if let code = underlying.flatMap({ $0.domain == "IOGPUCommandQueueErrorDomain" ? $0.code : nil })
            ?? Self.lowLevelCode(in: e.localizedDescription) {
            guard let known = Self(rawValue: code) else { return nil }
            self = known
        } else if e.code == Int(MTLCommandBufferError.timeout.rawValue) {
            self = .timeout
        } else if e.code == Int(MTLCommandBufferError.notPermitted.rawValue) {
            self = .background
        } else {
            return nil
        }
    }

    /// The code in "… (0000000e:kIOGPUCommandBufferCallbackErrorImpactingInteractivity)".
    static func lowLevelCode(in description: String) -> Int? {
        guard let r = description.range(of: "\\([0-9a-fA-F]{8}:kIOGPU", options: .regularExpression) else { return nil }
        return Int(description[r].dropFirst().prefix(8), radix: 16)
    }
}

/// Test hook: work that counts as aborted by the system, chosen by stage and place in it: "poses@3,MVS@1x3" (x3: three
/// times in a row; a place of 0 takes the first of that stage). It is not the real thing: the GPU does all the work.
struct InstantGSAbortInjection {
    struct Point: Equatable {
        var stage: String
        var iteration: Int
        var times = 1
        /// Errors other than the system's aborts, for the tests.
        var lowLevelCode = InstantGSGPUAbort.impactingInteractivity.rawValue
    }
    struct Claim: @unchecked Sendable {
        var error: Error
    }
    var points: [Point] = []

    static func parse(_ list: String) -> [Point] {
        list.split(separator: ",").compactMap { item in
            let parts = item.split(separator: "@")
            guard parts.count == 2 else { return nil }
            let numbers = parts[1].split(separator: "x").compactMap { Int($0) }
            guard let iteration = numbers.first else { return nil }
            return Point(stage: String(parts[0]), iteration: iteration, times: numbers.count > 1 ? numbers[1] : 1)
        }
    }

    mutating func claim(stage: String, iteration: Int) -> Claim? {
        guard let i = points.firstIndex(where: {
            $0.times > 0 && $0.stage == stage && ($0.iteration == iteration || $0.iteration == 0) }) else { return nil }
        points[i].times -= 1
        return Claim(error: Self.error(points[i].lowLevelCode))
    }

    /// An error as Metal reports an abort with a low-level code.
    static func error(_ code: Int) -> NSError {
        NSError(domain: MTLCommandBufferErrorDomain, code: Int(MTLCommandBufferError.internal.rawValue), userInfo: [
            NSLocalizedDescriptionKey: String(format: "injected (%08x:kIOGPUCommandBufferCallbackErrorInjected)", code),
            NSUnderlyingErrorKey: NSError(domain: "IOGPUCommandQueueErrorDomain", code: code)])
    }
}
