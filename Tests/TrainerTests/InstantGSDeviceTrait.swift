// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors

import Testing

/// For tests that commit work on `InstantGSDevice.shared`: only one of them runs at a time, across all suites. The
/// device's command errors, and the aborts a test injects, belong to whichever training is running.
struct InstantGSDeviceTrait: SuiteTrait, TestTrait, TestScoping {
    private actor Turn {
        private var taken = false
        private var waiting: [CheckedContinuation<Void, Never>] = []

        func take() async {
            guard taken else { return taken = true }
            await withCheckedContinuation { waiting.append($0) }
        }
        func pass() {
            if waiting.isEmpty { taken = false } else { waiting.removeFirst().resume() }
        }
    }
    private static let turn = Turn()

    var isRecursive: Bool { true }

    func provideScope(for test: Test, testCase: Test.Case?, performing body: @Sendable () async throws -> Void) async throws {
        guard testCase != nil else { return try await body() }
        await Self.turn.take()
        let result: Result<Void, Error>
        do { result = .success(try await body()) } catch { result = .failure(error) }
        await Self.turn.pass()
        try result.get()
    }
}

extension Trait where Self == InstantGSDeviceTrait {
    static var instantGSDevice: Self { Self() }
}
