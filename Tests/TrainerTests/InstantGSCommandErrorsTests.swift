// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors

import Foundation
import Metal
import Testing
@testable import Trainer

struct InstantGSCommandErrorsTests {
    private func failure(_ order: Int, code: Int = 14) -> InstantGSCommandFailure {
        InstantGSCommandFailure(stage: "test", iteration: 1, underlying: InstantGSAbortInjection.error(code), gpuSeconds: 0,
                                order: order)
    }

    /// Whatever order they are noted in, the one committed first is the cause of the others.
    @Test func throwsTheFirstErrorOnce() throws {
        let errors = InstantGSCommandErrors()
        try errors.check()
        errors.record(failure(2))
        errors.record(failure(1))
        errors.record(failure(3))
        #expect(errors.hasFailure)
        let thrown = #expect(throws: InstantGSCommandFailure.self) { try errors.check() }
        #expect(thrown?.order == 1)
        try errors.check()
        errors.record(failure(4))
        errors.clear()
        try errors.check()
    }

    @Test func aCompletedCommandLeavesNone() throws {
        let queue = try #require(MTLCreateSystemDefaultDevice()?.makeCommandQueue())
        let errors = InstantGSCommandErrors()
        let cb = try #require(queue.makeCommandBuffer())
        errors.watch(cb, "test")
        cb.commit()
        errors.settle()
        #expect(cb.status == .completed)
        try errors.check(cb)
    }

    @Test func anInjectedAbortFailsItsCommandBufferOnly() throws {
        let queue = try #require(MTLCreateSystemDefaultDevice()?.makeCommandQueue())
        let errors = InstantGSCommandErrors()
        errors.injections.points = InstantGSAbortInjection.parse("geometry@7,photo step@3x2,nonsense")
        #expect(errors.injections.points == [.init(stage: "geometry", iteration: 7), .init(stage: "photo step", iteration: 3, times: 2)])
        func fails(_ stage: String, _ iteration: Int) throws -> Bool {
            let cb = try #require(queue.makeCommandBuffer())
            errors.iteration = iteration
            errors.watch(cb, stage)
            cb.commit()
            cb.waitUntilCompleted()
            guard let failure = errors.take() else { return false }
            return failure.stage == stage && failure.iteration == iteration
                && InstantGSGPUAbort(failure) == .impactingInteractivity
        }
        #expect(try !fails("photo step", 7))
        #expect(try fails("geometry", 7))
        #expect(try !fails("geometry", 7))
        #expect(try fails("photo step", 3))
        #expect(try fails("photo step", 3))
        #expect(try !fails("photo step", 3))
    }

    @Test func tellsTheSystemsAbortsFromOtherErrors() {
        func metal(_ code: MTLCommandBufferError.Code, _ description: String = "", underlying: Int? = nil) -> InstantGSGPUAbort? {
            var info: [String: Any] = [NSLocalizedDescriptionKey: description]
            if let underlying { info[NSUnderlyingErrorKey] = NSError(domain: "IOGPUCommandQueueErrorDomain", code: underlying) }
            return InstantGSGPUAbort(NSError(domain: MTLCommandBufferErrorDomain, code: Int(code.rawValue), userInfo: info))
        }
        let interactivity = "Impacting Interactivity (0000000e:kIOGPUCommandBufferCallbackErrorImpactingInteractivity)"
        #expect(metal(.internal, interactivity, underlying: 14) == .impactingInteractivity)
        #expect(metal(.internal, interactivity) == .impactingInteractivity)
        #expect(metal(.internal, underlying: 14) == .impactingInteractivity)
        #expect(metal(.internal, underlying: 5) == .innocentVictim)
        #expect(metal(.timeout) == .timeout)
        #expect(metal(.notPermitted) == .background)
        #expect(metal(.internal) == nil)
        #expect(metal(.pageFault, "Caused GPU Address Fault Error (0000000b:kIOGPUCommandBufferCallbackErrorPageFault)") == nil)
        #expect(metal(.outOfMemory, "Insufficient Memory (00000008:kIOGPUCommandBufferCallbackErrorOutOfMemory)") == nil)
        // Shut out after too many errors: trying again makes it worse.
        #expect(metal(.accessRevoked, underlying: 4) == nil)
        #expect(InstantGSGPUAbort(NSError(domain: "IOGPUCommandQueueErrorDomain", code: 14)) == nil)
    }
}
