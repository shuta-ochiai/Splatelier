// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors

import Foundation
import Metal
import ObjectiveC

/// Makes command buffers end as if the system had aborted them, whoever encodes them (MLX offers no hook for it): the
/// chosen ones run without their dispatches, so what they should have written stays whatever the memory held, and
/// report the error Metal reports for an abort. Only those the arming thread commits count; use a stream of its own there
/// (`Stream.withNewDefaultStream`), so that no other test's work is in them.
enum MetalAborts {
    private struct State {
        var thread: pthread_t?
        var committed = 0
        var chosen: Set<Int> = []
        var code = 14
        var aborted = 0
    }
    private static let lock = NSLock()
    nonisolated(unsafe) private static var state = State()
    nonisolated(unsafe) private static var mark = 0

    /// Counts this thread's command buffers from here on and aborts the `chosen` ones (1 = the next one committed), with
    /// Metal's low-level `code` (14: the user interface had to wait; 6: in the background; 3: a hang …).
    static func arm(_ chosen: Set<Int> = [], code: Int = 14) {
        _ = installed
        lock.withLock { state = State(thread: pthread_self(), chosen: chosen, code: code) }
    }

    /// Stops; returns how many command buffers were committed since `arm`, and how many of them were aborted.
    @discardableResult
    static func disarm() -> (committed: Int, aborted: Int) {
        lock.withLock { defer { state = State() }; return (state.committed, state.aborted) }
    }

    private static func isOurs(_ s: State) -> Bool { s.thread.map { pthread_equal($0, pthread_self()) != 0 } ?? false }

    /// Whether the command buffer this thread is encoding is a chosen one.
    private static var encodingChosen: Bool { lock.withLock { isOurs(state) && state.chosen.contains(state.committed + 1) } }

    private static let installed: Void = {
        let buffer = MTLCreateSystemDefaultDevice()!.makeCommandQueue()!.makeCommandBuffer()!
        let encoder = buffer.makeComputeCommandEncoder()!
        let bufferClass: AnyClass = object_getClass(buffer)!, encoderClass: AnyClass = object_getClass(encoder)!
        encoder.endEncoding()

        func replace(_ type: AnyClass, _ name: String, _ make: (IMP, Selector) -> Any) {
            let selector = NSSelectorFromString(name), method = class_getInstanceMethod(type, selector)!
            let implementation = imp_implementationWithBlock(make(method_getImplementation(method), selector))
            // On the class itself, also when the method is inherited.
            if !class_addMethod(type, selector, implementation, method_getTypeEncoding(method)) {
                method_setImplementation(method, implementation)
            }
        }
        typealias Commit = @convention(c) (AnyObject, Selector) -> Void
        replace(bufferClass, "commit") { old, selector in
            { (cb: AnyObject) in
                let code: Int? = lock.withLock {
                    guard isOurs(state) else { return nil }
                    state.committed += 1
                    guard state.chosen.contains(state.committed) else { return nil }
                    state.aborted += 1
                    return state.code
                }
                if let code { objc_setAssociatedObject(cb, &mark, error(code), .OBJC_ASSOCIATION_RETAIN) }
                unsafeBitCast(old, to: Commit.self)(cb, selector)
            } as @convention(block) (AnyObject) -> Void
        }
        typealias Status = @convention(c) (AnyObject, Selector) -> UInt
        replace(bufferClass, "status") { old, selector in
            { (cb: AnyObject) in
                let status = unsafeBitCast(old, to: Status.self)(cb, selector)
                return status == MTLCommandBufferStatus.completed.rawValue && objc_getAssociatedObject(cb, &mark) != nil
                    ? MTLCommandBufferStatus.error.rawValue : status
            } as @convention(block) (AnyObject) -> UInt
        }
        typealias Failure = @convention(c) (AnyObject, Selector) -> NSError?
        replace(bufferClass, "error") { old, selector in
            { (cb: AnyObject) in
                objc_getAssociatedObject(cb, &mark) as? NSError ?? unsafeBitCast(old, to: Failure.self)(cb, selector)
            } as @convention(block) (AnyObject) -> NSError?
        }
        typealias Dispatch = @convention(c) (AnyObject, Selector, MTLSize, MTLSize) -> Void
        for name in ["dispatchThreads:threadsPerThreadgroup:", "dispatchThreadgroups:threadsPerThreadgroup:"] {
            replace(encoderClass, name) { old, selector in
                { (encoder: AnyObject, grid: MTLSize, group: MTLSize) in
                    if !encodingChosen { unsafeBitCast(old, to: Dispatch.self)(encoder, selector, grid, group) }
                } as @convention(block) (AnyObject, MTLSize, MTLSize) -> Void
            }
        }
    }()

    private static func error(_ code: Int) -> NSError {
        let description = String(format: "Injected (%08x:kIOGPUCommandBufferCallbackErrorInjected)", code)
        return NSError(domain: MTLCommandBufferErrorDomain, code: Int(MTLCommandBufferError.internal.rawValue), userInfo: [
            NSLocalizedDescriptionKey: description,
            NSUnderlyingErrorKey: NSError(domain: "IOGPUCommandQueueErrorDomain", code: code)])
    }
}
