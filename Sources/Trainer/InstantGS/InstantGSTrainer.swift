// SPDX-License-Identifier: AGPL-3.0-only AND Apache-2.0
// Copyright 2026 Splatelier contributors
//
// The InstantGS training loop (train.py train(), scene/__init__.py Scene and scene/cameras.py CameraSet for
// training, instantgs/__init__.py prepare_training_state, training/training.cpp, train_step.cpp, execution.cpp,
// optimizer.cpp and optimizer_kernels.cu of InstantGS, Apache-2.0, Copyright 2026 Jongyoon Kim and Jungdam Won):
// prepare (image stacks per resolution, camera batches, structure tensors), train_step, densify_and_prune and
// finalize_training, with the optimizer's learning-rate tables, double-buffered entropy counters and the EMA tail.

import Darwin
import Foundation
import Metal

public enum InstantGSTrainerError: Swift.Error, CustomStringConvertible {
    case unsupported(String)
    case noBatch(Int)
    case targetsReleased(Int)
    case statisticsWindow

    public var description: String {
        switch self {
        case .unsupported(let what): return "InstantGS trainer: \(what)"
        case .noBatch(let i): return "InstantGS trainer: no camera batch for iteration \(i)"
        case .targetsReleased(let i): return "InstantGS trainer: iteration \(i) draws released downscaled targets"
        case .statisticsWindow: return "statistics window must be below 65536 views, got more"
        }
    }
}

/// What train.py reports after training.
public struct InstantGSTrainingReport {
    public var iterations: Int
    public var gaussianCount: Int
    /// train.py's train_time: the loop and finalize_training (which waits for the GPU).
    public var trainSeconds: Double
    /// Scene + prepare_training_state (image decode and downscale, initial storage, structure tensors).
    public var prepareSeconds: Double
    public var structureTensorSeconds: Double
    /// Peak of `MTLDevice.currentAllocatedSize`, sampled after every step and density event.
    public var peakAllocatedBytes: Int
    /// The process's peak physical footprint (unified memory) when the report was made.
    public var peakPhysicalFootprint: UInt64
}

/// EmaSchedule: update weights β^-k inside a segment and commit weights β^k; a segment ends before an fp16
/// residual could exceed `residualBudget` times its largest step.
struct InstantGSEMASchedule {
    let windowSteps: Int
    var segmentSteps = 0
    var updateWeights: [Float] = []
    var commitWeights: [Float] = []

    static let halfMaxFinite = 65504.0

    init(beta: Double, windowSteps: Int, residualBudget: Double) {
        self.windowSteps = windowSteps
        guard beta != 0, windowSteps != 0 else { return }
        let stepBeta = Double(Float(beta))
        let maxWeight = Self.halfMaxFinite / residualBudget
        segmentSteps = 1 + Int(Foundation.log(maxWeight) / -Foundation.log(stepBeta))
        let count = Swift.min(windowSteps, segmentSteps)
        updateWeights = (0..<count).map { Float(Foundation.pow(stepBeta, -Double($0))) }
        commitWeights = (0...count).map { Float(Foundation.pow(stepBeta, Double($0))) }
    }
}

public final class InstantGSTrainer {
    public let options: InstantGSOptions
    public let scene: InstantGSScene
    public let schedule: InstantGSSchedule
    public let model: InstantGSModel
    public let densifier: InstantGSDensifier
    public var storage: InstantGSStorage { model.storage }
    /// Insertion points for a later training variant; empty = upstream's method.
    public var hooks = InstantGSTrainingHooks()
    /// Goes on after a command buffer that the system aborted (not upstream); nil: every GPU error ends the training.
    public var recovery: InstantGSRecovery?
    /// The parts of a training variant that keep something from one iteration to the next.
    var parts: [any InstantGSTrainingPart] = []
    /// The app variant's near plane (InstantGSVariant.nearPlane) for training draws and frequency statistics; nil:
    /// upstream's 0.2. Set before the first step.
    public var nearPlane: Float? = nil
    /// The InstantGS app path's memory plan (`InstantGSAppMemoryPlan.lean`, not upstream; set at init): buffers
    /// shared or released earlier, same kernels and results. false: upstream's allocations.
    public let leanMemory: Bool
    public private(set) var structureTensorSeconds = 0.0
    public private(set) var prepareSeconds = 0.0
    public private(set) var peakAllocatedBytes = 0
    /// ActiveShDegree: the SH degree of the last step (the final degree after finalize_training).
    public var activeSHDegree: Int { model.activeSHDegree }

    let dev: InstantGSDevice
    let stepper: InstantGSStepper
    let entropy: InstantGSEntropyCounters
    let tail: InstantGSEMASchedule
    let freqSettings: InstantGSFreqSettings
    let seed: UInt64
    let background: SIMD3<Float>
    let finalSHDegree: Int

    /// One camera's image stacks: upstream uploads the training images as one uint8 [N, 3, H, W] stack per image
    /// size (cameras in camera order), and downscales every stack to each resolution of the schedule.
    struct Stack {
        var buffer: MTLBuffer?
        let width: Int, height: Int
        var imageBytes: Int { 3 * width * height }
    }
    /// [resolution index][shape group]
    var stacks: [[Stack]] = []
    /// Camera order (row → view index) and each row's shape group and index in its group's stack.
    var cameraOrder: [Int] = []
    var rowShape: [Int] = []
    var rowImageIndex: [Int] = []
    /// View index → row (`photo`).
    private var rowOfView: [Int] = []

    /// TrainingCameraBatch
    struct CameraBatch {
        var cameras: [InstantGSCamera]
        var level: Int
        var group: Int
        var rows: [Int]
        var imageIndices: [Int]
        var views: [Int] = []
        var settings: InstantGSSchedule.IterationSettings
        var freqCameras: [InstantGSFreqCamera]?
        var downscaledTarget: Bool
        var emaOrder: InstantGSSchedule.EmaOrder
        /// The tile-order cache entry of each camera (per view and image size).
        var tileIndices: [Int] = []
    }
    let tileOrders = InstantGSTileOrderCache()
    var batches: [CameraBatch?] = []
    var freqDraws: [Int] = []

    /// EmaBinding
    struct EMABinding {
        var opacity: MTLBuffer
        var scaling: MTLBuffer
        var count: Int
        var steps = 0
        var baseStep = 0
    }
    var ema: EMABinding?
    var lastEMACommand: MTLCommandBuffer?

    /// ReplayLog: the training calls since the last overflow check, replayed from the first overflowed one.
    /// OptimizerCheckpoint: the EMA step count and the entropy slots at the call's binding.
    struct Checkpoint {
        var emaSteps: Int?
        var entropyLast: Int
        var entropySlot: Int
    }
    struct TrainingCall {
        var iteration: Int
        var checkpoint: Checkpoint
        /// TileCacheStates at the call's first draw.
        var tileStates: [Int]
    }
    var replayLog: [Int64: TrainingCall] = [:]
    var nextSequence: Int64 = 0
    var openCall: Int64?
    var pairReplay: InstantGSPairReplay { stepper.raster.replay }
    /// Pair overflows replayed, and the training calls encoded again for them.
    public private(set) var overflowReplays = 0
    public private(set) var replayedCalls = 0

    /// Scene(...) for training and prepare_training_state: the initial storage (create_from_pcd, setup_training
    /// and the initial Morton gather) or `storage` (a reference snapshot to continue from), the training images and
    /// their downscaled stacks, the camera batches of every iteration and the structure tensors of the
    /// frequency-statistics draws.
    public init(scene: InstantGSScene, options: InstantGSOptions, device: InstantGSDevice = .shared,
                storage loaded: InstantGSStorage? = nil, seed: UInt32 = 0, leanMemory: Bool = false) throws {
        let start = Date()
        self.leanMemory = leanMemory
        self.scene = scene
        self.options = options
        dev = device
        device.commandErrors.clear()
        device.commandErrors.iteration = 0
        let schedule = InstantGSSchedule(options: options)
        self.schedule = schedule
        if let loaded {
            model = InstantGSModel.training(storage: loaded, scene: scene, options: options)
        } else {
            // A pool of its own: what the setup autoreleases keeps its scratch, its first tensors and the probe tensors
            // alive until the pool drains, which was after the whole training.
            model = try autoreleasepool {
                try InstantGSModel.setupTraining(scene: scene, options: options, schedule: schedule, device: device) {
                    storage, coefficients in
                    try InstantGSDensifier.gatherInitialGaussians(storage, shRestCoefficients: coefficients)
                }
            }
        }
        densifier = InstantGSDensifier(storage: model.storage, schedule: schedule, options: options,
                                       extent: Double(scene.radius))
        stepper = InstantGSStepper(device: device, extent: scene.radius)
        stepper.raster.state.growthHeadroom = !leanMemory
        if leanMemory {
            stepper.raster.state.beforeReplacing = { [weak stepper] in stepper?.lastCommandBuffer?.waitUntilCompleted() }
        }
        model.storage.workBufferHeadroom = !leanMemory
        model.storage.zeroesScratchOnGPU = leanMemory
        if leanMemory { model.storage.releaseGatherScratch() }
        entropy = InstantGSEntropyCounters(device: device)
        tail = InstantGSEMASchedule(beta: schedule.emaDecay, windowSteps: schedule.windowSteps, residualBudget: 256)
        freqSettings = InstantGSFreqSettings(options: options)
        self.seed = UInt64(seed)
        background = options.whiteBackground ? SIMD3<Float>(1, 1, 1) : .zero
        finalSHDegree = schedule.settings.last?.shDegree ?? 0
        ProcessMemoryProbe.markToStandardError("InstantGS storage (capacity \(model.storage.capacity))")

        try autoreleasepool { try loadImages(seed: seed) }
        ProcessMemoryProbe.markToStandardError("InstantGS image stacks")
        try autoreleasepool { try prepareCameraBatches(seed: seed) }
        ProcessMemoryProbe.markToStandardError("InstantGS camera batches")
        try autoreleasepool { try computeStructureTensors() }
        ProcessMemoryProbe.markToStandardError("InstantGS camera batches + structure tensors")
        try setPairOverflowReplay(true)
        densifier.pairOverflow = stepper.raster.replay.overflowFlag
        try settle()
        sampleAllocation()
        prepareSeconds = Date().timeIntervalSince(start)
    }

    deinit { ProcessMemoryProbe.markToStandardError("InstantGS trainer deinit") }

    // MARK: CameraSet.load

    /// decode_images + upload_camera_images + downscale_camera_images: the training images in camera order, one
    /// stack per image size, and each stack downscaled (torch-CUDA antialiased bilinear) to every scale.
    func loadImages(seed: UInt32) throws {
        let views = scene.views
        let order = InstantGSCameraBatches.cameraOrder(viewCount: views.count, testCount: scene.testViews.count,
                                                       seed: seed).order
        cameraOrder = order
        var shapes: [(width: Int, height: Int)] = []
        var shapeIndex: [String: Int] = [:]
        var counts: [Int] = []
        rowShape = []
        rowImageIndex = []
        for view in order {
            // image_shape(size, resolution): the decoded (and, if it differs, resized) size of each image.
            let file = try views[view].memoryImage.map { (width: $0.width, height: $0.height) }
                ?? InstantGSScene.imageSize(views[view].imagePath)
            let size = InstantGSScene.imageShape(width: file.width, height: file.height, resolution: scene.resolution)
            let key = "\(size.width)x\(size.height)"
            let group = shapeIndex[key] ?? {
                shapeIndex[key] = shapes.count
                shapes.append(size)
                counts.append(0)
                return shapes.count - 1
            }()
            rowShape.append(group)
            rowImageIndex.append(counts[group])
            counts[group] += 1
        }
        var full: [Stack] = []
        for (g, shape) in shapes.enumerated() {
            full.append(Stack(buffer: dev.buffer(UInt8.self, count: counts[g] * 3 * shape.width * shape.height),
                              width: shape.width, height: shape.height))
        }
        // decode_images: one worker per image (the prefetch's process pool), straight into the stack. Images held in
        // memory (a scene built from a capture) are loaded one at a time: their loaders may use MLX.
        let paths = order.map { views[$0].imagePath }
        let memoryImages = order.map { views[$0].memoryImage }
        let targets = (0..<order.count).map { row -> (address: UInt, width: Int, height: Int) in
            let stack = full[rowShape[row]]
            return (UInt(bitPattern: stack.buffer!.contents() + rowImageIndex[row] * stack.imageBytes), stack.width,
                    stack.height)
        }
        let failures = InstantGSLockedErrors()
        let resolution = scene.resolution
        if memoryImages.contains(where: { $0 != nil }) {
            for row in 0..<order.count {
                let image = try memoryImages[row].map {
                    InstantGSScene.atResolution((try $0.load(), $0.width, $0.height), resolution: resolution)
                } ?? InstantGSScene.loadImageCHW(paths[row], resolution: resolution)
                let target = targets[row]
                guard image.width == target.width && image.height == target.height else {
                    throw InstantGSScene.Error.decode(paths[row].path)
                }
                image.bytes.withUnsafeBytes { raw in
                    _ = memcpy(UnsafeMutableRawPointer(bitPattern: target.address)!, raw.baseAddress!, raw.count)
                }
            }
        } else {
            DispatchQueue.concurrentPerform(iterations: order.count) { row in
                do {
                    let image = try InstantGSScene.loadImageCHW(paths[row], resolution: resolution)
                    let target = targets[row]
                    guard image.width == target.width && image.height == target.height else {
                        throw InstantGSScene.Error.decode(paths[row].path)
                    }
                    image.bytes.withUnsafeBytes { raw in
                        _ = memcpy(UnsafeMutableRawPointer(bitPattern: target.address)!, raw.baseAddress!, raw.count)
                    }
                } catch {
                    failures.append(error)
                }
            }
        }
        if let failure = failures.first { throw failure }
        stacks = [full]
        for (scale, _) in schedule.resolutionSchedule {
            var level: [Stack] = []
            for (g, source) in full.enumerated() {
                let w = InstantGSScene.lowSize(source.width, scale: scale)
                let h = InstantGSScene.lowSize(source.height, scale: scale)
                let stack = Stack(buffer: dev.buffer(UInt8.self, count: counts[g] * 3 * w * h), width: w, height: h)
                let src = UInt(bitPattern: source.buffer!.contents()), dst = UInt(bitPattern: stack.buffer!.contents())
                let (sw, sh, sBytes, dBytes) = (source.width, source.height, source.imageBytes, stack.imageBytes)
                DispatchQueue.concurrentPerform(iterations: counts[g]) { i in
                    let input = UnsafePointer<UInt8>(bitPattern: src)! + i * sBytes
                    let output = UnsafeMutablePointer<UInt8>(bitPattern: dst)! + i * dBytes
                    InstantGSScene.downscale(input, width: sw, height: sh, into: output, toWidth: w, toHeight: h, fused: true)
                }
                level.append(stack)
            }
            stacks.append(level)
        }
    }

    /// The training photo of a scene view at the size the draws of view `like` have when they are `width` × `height`
    /// (uint8 CHW: buffer, byte offset, its own width and height); nil when that resolution is not held (any more).
    /// Not upstream: the app variant's multi-view terms read a neighbour's photo.
    func photo(view: Int, like: Int, width: Int, height: Int) -> (MTLBuffer, Int, Int, Int)? {
        if rowOfView.count != cameraOrder.count {
            rowOfView = [Int](repeating: 0, count: cameraOrder.count)
            for (row, v) in cameraOrder.enumerated() { rowOfView[v] = row }
        }
        guard view < rowOfView.count, like < rowOfView.count else { return nil }
        let own = rowShape[rowOfView[like]], row = rowOfView[view]
        for level in stacks where level[own].width == width && level[own].height == height {
            let stack = level[rowShape[row]]
            guard let buffer = stack.buffer else { continue }
            return (buffer, rowImageIndex[row] * stack.imageBytes, stack.width, stack.height)
        }
        return nil
    }

    // MARK: prepare_training_state

    /// sample_camera_batches + trainingDrawPlan + makeCameraBatch (without the frequency cameras, which need the
    /// structure tensors), and statisticsWindowsFit.
    func prepareCameraBatches(seed: UInt32) throws {
        let views = scene.views
        var rowOf = [Int](repeating: 0, count: views.count)
        for (row, view) in cameraOrder.enumerated() { rowOf[view] = row }
        let viewShapes = (0..<views.count).map { rowShape[rowOf[$0]] }
        let sampled = InstantGSCameraBatches.sample(viewCount: views.count, schedule: schedule,
                                                    iterations: options.iterations, seed: seed, viewShapes: viewShapes,
                                                    testCount: scene.testViews.count)
        batches = [CameraBatch?](repeating: nil, count: schedule.steps.count)
        var tileEntry: [SIMD3<Int>: Int] = [:]                   // cameraTileLayout: (view, height, width)
        for (k, drawn) in sampled.enumerated() {
            let iteration = k + 1
            let settings = schedule.settings[iteration]
            let rows = drawn.map { rowOf[$0] }
            let level = settings.resolutionIndex
            let group = rowShape[rows[0]]
            let stack = stacks[level][group]
            let cameras = drawn.map { views[$0].camera.resized(width: stack.width, height: stack.height) }
            batches[iteration] = CameraBatch(
                cameras: cameras, level: level, group: group, rows: rows, imageIndices: rows.map { rowImageIndex[$0] },
                settings: settings, freqCameras: nil, downscaledTarget: schedule.steps[iteration].downscaledTarget,
                emaOrder: schedule.steps[iteration].emaOrder)
            batches[iteration]!.views = drawn
            batches[iteration]!.tileIndices = zip(drawn, cameras).map { view, camera in
                let key = SIMD3(view, camera.height, camera.width)
                if let index = tileEntry[key] { return index }
                let index = tileOrders.add(tiles: ((camera.width + 15) / 16) * ((camera.height + 7) / 8))
                tileEntry[key] = index
                return index
            }
        }
        tileOrders.allocate(device: dev.device)
        // statisticsWindowsFit
        let limit = 65535
        var gradientViews = 0, freqViews = 0
        for iteration in 1..<options.iterations {
            guard let batch = batches[iteration] else { continue }
            if batch.settings.collectDensificationStats { gradientViews += batch.cameras.count }
            if batch.settings.collectFrequencyStats { freqViews += batch.cameras.count }
            if gradientViews > limit || freqViews > limit { throw InstantGSTrainerError.statisticsWindow }
            let kind = schedule.steps[iteration].kind
            if kind != .none { gradientViews = 0 }
            if kind == .structure || kind == .structureWithOptimizerPrune { freqViews = 0 }
        }
    }

    /// groupStructureCameras + timedStructureTensors, then the frequency cameras of each frequency-statistics draw
    /// (maps, view rotations, seed hashes freqSeedHash(seed ^ (iteration · 8 + view))).
    func computeStructureTensors() throws {
        let rows = cameraOrder.count
        let groupCount = stacks[0].count
        var draws: [(iteration: Int, cameras: [Int])] = []
        for iteration in 1..<options.iterations {
            guard let batch = batches[iteration] else { continue }
            draws.append((iteration, batch.rows.map { batch.level * rows + $0 }))
        }
        let groups = InstantGSStructureTensor.groupCameras(
            draws: draws, collectFrequencyStats: { self.schedule.settings[$0].collectFrequencyStats },
            imageStackIndex: { key in
                let level = key / rows, row = key % rows
                return (level * groupCount + self.rowShape[row], self.rowImageIndex[row])
            })
        let structure = InstantGSStructureTensor(device: dev)
        structure.sharesScratch = leanMemory
        let maps = try structure.compute(groups: groups) { stackID in
            let stack = self.stacks[stackID / groupCount][stackID % groupCount]
            return (stack.buffer!, stack.height, stack.width)
        }
        structureTensorSeconds = structure.elapsedSeconds
        ProcessMemoryProbe.markToStandardError("InstantGS structure tensor maps")
        for (iteration, keys) in draws where schedule.settings[iteration].collectFrequencyStats {
            guard var batch = batches[iteration] else { continue }
            batch.freqCameras = keys.enumerated().map { v, key in
                let camera = batch.cameras[v]
                return InstantGSFreqCamera(map: maps[key]!, viewRotation: camera.viewRotation,
                                           seedHash: InstantGSStatistics.seedHash(seed: seed, iteration: iteration, view: v),
                                           tanFovX: camera.tanFovX, tanFovY: camera.tanFovY)
            }
            batches[iteration] = batch
            freqDraws.append(iteration)
        }
    }

    // MARK: optimizer (EMA tail)

    /// Optimizer::needsEmaRebase / rebaseEma: rescale the residuals at the end of a segment.
    func rebaseEMAIfNeeded() throws {
        guard ema != nil, ema!.steps < tail.windowSteps, ema!.steps - ema!.baseStep == tail.segmentSteps else { return }
        try checkPairOverflow(consume: false)
        guard var binding = ema else { return }
        let weight = tail.commitWeights[binding.steps - binding.baseStep]
        try encodeEMA("igs_rescale_ema", binding: binding, weight: weight)
        binding.baseStep = binding.steps
        ema = binding
    }

    /// Optimizer::startEma: zeroed fp16 residuals for the live Gaussians.
    func startEMA() {
        let count = storage.count
        let opacity = dev.buffer(Float16.self, count: count)
        let scaling = dev.buffer(Float16.self, count: 3 * count)
        memset(opacity.contents(), 0, opacity.length)
        memset(scaling.contents(), 0, scaling.length)
        ema = EMABinding(opacity: opacity, scaling: scaling, count: count)
    }

    /// Optimizer::finishEma: commit param += β^k · residual.
    func finishEMA() throws {
        guard let binding = ema else { return }
        if binding.steps != 0 {
            let weight = tail.commitWeights[binding.steps - binding.baseStep]
            if storage.count != binding.count { throw InstantGSTrainerError.unsupported("Gaussians moved under the EMA") }
            let cb = dev.queue.makeCommandBuffer()!
            let e = cb.igsEncoder("ema commit")
            e.setBuffer(storage.opacity, offset: 0, index: 0)
            e.setBuffer(storage.scale, offset: 0, index: 1)
            e.setBuffer(binding.opacity, offset: 0, index: 2)
            e.setBuffer(binding.scaling, offset: 0, index: 3)
            e.setU32(UInt32(binding.count), index: 4)
            var w = weight
            e.setBytes(&w, length: 4, index: 5)
            e.dispatch(try dev.pipeline("igs_commit_ema"), groups: (binding.count + 255) / 256, threads: 256)
            e.endEncoding()
            dev.commandErrors.watch(cb, "EMA")
            cb.commit()
            lastEMACommand = cb
        }
        ema = nil
    }

    func encodeEMA(_ kernel: String, binding: EMABinding, weight: Float) throws {
        let cb = dev.queue.makeCommandBuffer()!
        let e = cb.igsEncoder("ema")
        e.setBuffer(binding.opacity, offset: 0, index: 0)
        e.setBuffer(binding.scaling, offset: 0, index: 1)
        e.setU32(UInt32(binding.count), index: 2)
        var w = weight
        e.setBytes(&w, length: 4, index: 3)
        e.dispatch(try dev.pipeline(kernel), groups: (binding.count + 255) / 256, threads: 256)
        e.endEncoding()
        dev.commandErrors.watch(cb, "EMA")
        cb.commit()
        lastEMACommand = cb
    }

    // MARK: TrainingState

    /// The step settings of `iteration` (MainAdamBindArgs + the draw arguments).
    func stepSettings(_ iteration: Int, _ batch: CameraBatch) -> InstantGSStepSettings {
        let st = batch.settings
        let o = options
        let rates = InstantGSStepRates.at(
            step: iteration,
            lrs: (xyz: model.xyzLR[iteration], dc: o.featureLR, opacity: o.opacityLR, scale: model.scalingLR[iteration],
                  rotation: model.rotationLR[iteration], sh: o.featureRestLR),
            beta1: o.adamBeta1, beta2: o.adamBeta2)
        var settings = InstantGSStepSettings(
            degree: st.shDegree, collectDensificationStats: st.collectDensificationStats,
            collectFrequencyStats: st.collectFrequencyStats && batch.freqCameras != nil,
            entropyWeight: Float(st.entropyWeight), sparse: st.useSparseAdam, scaleReg: Float(st.scaleReg),
            rates: rates, beta1: Float(o.adamBeta1), beta2: Float(o.adamBeta2), eps: Float(o.adamEps),
            adamStep: iteration, lambdaDSSIM: Float(o.lambdaDSSIM), lambdaL2: Float(o.lambdaL2))
        settings.compactBoxMult = Float(o.compactBoxMult)
        settings.background = background
        settings.freqTransmittanceThreshold = o.freqTransmittanceThreshold
        settings.densificationStatsBound = storage.hasDensificationStatistics
        settings.nearPlane = nearPlane
        return settings
    }

    /// TrainingState::train_step.
    public func trainStep(_ iteration: Int) throws {
        guard iteration < batches.count, let batch = batches[iteration] else { throw InstantGSTrainerError.noBatch(iteration) }
        // bindTrainingStep: a new call in the replay log; render(): the draw retried after replaying an overflow.
        if leanMemory { storage.releaseFinishedEvent() }
        traceAllocation(iteration, "start")
        try rebaseEMAIfNeeded()
        let sequence = nextSequence
        nextSequence += 1
        openCall = sequence
        let tileStates = batch.tileIndices.map { tileOrders.encoded($0) }
        while true {
            replayLog[sequence] = TrainingCall(iteration: iteration, checkpoint: checkpoint(batch), tileStates: tileStates)
            do {
                try encodeTrainingCall(iteration, sequence: sequence, tileStates: tileStates, replay: false)
                tileOrders.commit(batch.tileIndices, states: tileStates)
                break
            } catch let overflow as InstantGSPairOverflow {
                try replayTrainingCalls(from: overflow.call)
            }
        }
        openCall = nil
        model.activeSHDegree = batch.settings.shDegree             // sh_degree->value
        if ema != nil { ema!.steps += 1 }                          // consumeStep
        if batch.emaOrder == .afterAdamWithoutDensity {
            try checkPairOverflow(consume: true)
            startEMA()
        }
        sampleAllocation()
        traceAllocation(iteration, "encoded")
        if Self.allocationTrace == 2 {
            try stepper.waitForLastStep()
            traceAllocation(iteration, "completed")
        }
    }

    /// MEM_PROBE_TRACE=1: the allocation at the start and the end of every step's encoding; 2: also after waiting for the
    /// step, which tells the buffers of commands still in flight from the ones something else keeps.
    static let allocationTrace = Int(ProcessInfo.processInfo.environment["MEM_PROBE_TRACE"] ?? "") ?? 0

    func traceAllocation(_ iteration: Int, _ label: String) {
        guard Self.allocationTrace > 0 else { return }
        let items = memoryBreakdown()
        func mb(_ prefix: String) -> Double {
            Double(items.filter { $0.name.hasPrefix(prefix) }.map(\.bytes).reduce(0, +)) / 1_048_576
        }
        FileHandle.standardError.write(Data(String(
            format: "[trace] %d %@ allocated %.0f listed %.0f unlisted %.0f | forward %.0f geometry %.0f scratch %.0f temps %.0f\n",
            iteration, label, mb("Metal's"), mb("total of"), mb("not in the list"), mb("forward state"),
            mb("geometry term: work"), mb("storage gather"), mb("storage work")).utf8))
    }

    /// Optimizer::bindStep's checkpoint for a call of `batch`.
    func checkpoint(_ batch: CameraBatch) -> Checkpoint {
        Checkpoint(emaSteps: ema?.steps, entropyLast: entropy.lastSlot,
                   entropySlot: batch.settings.entropyWeight != 0 ? entropy.nextSlot() : -1)
    }

    /// Optimizer::restore: the entropy slot of the call cleared, the entropy and EMA state of its binding.
    func restore(_ c: Checkpoint) {
        if c.entropySlot >= 0 {
            let cb = dev.queue.makeCommandBuffer()!
            let blit = cb.makeBlitCommandEncoder()!
            let bytes = InstantGSEntropyCounters.views * 4
            blit.fill(buffer: entropy.counts, range: (c.entropySlot * bytes)..<((c.entropySlot + 1) * bytes), value: 0)
            blit.endEncoding()
            dev.commandErrors.watch(cb, "entropy counters")
            cb.commit()
        }
        entropy.lastSlot = c.entropyLast
        if let steps = c.emaSteps, ema != nil { ema!.steps = steps }
    }

    /// replayTrainingCalls: every logged call from `call` up to the last completed one is encoded again (the
    /// overflow flag made their backward, optimizer and statistics kernels skip themselves).
    func replayTrainingCalls(from start: Int64) throws {
        overflowReplays += 1
        var call = start
        while true {
            guard let first = replayLog[call] else { throw InstantGSTrainerError.unsupported("training call \(call) is not in the replay log") }
            restore(first.checkpoint)
            do {
                let lastCompleted = nextSequence - 1 - (openCall != nil ? 1 : 0)
                if call <= lastCompleted {
                    for c in call...lastCompleted {
                        try rebaseEMAIfNeeded()
                        guard var logged = replayLog[c], let batch = batches[logged.iteration] else { continue }
                        logged.checkpoint = checkpoint(batch)
                        replayLog[c] = logged
                        try encodeTrainingCall(logged.iteration, sequence: c, tileStates: logged.tileStates, replay: true)
                        replayedCalls += 1
                        if ema != nil { ema!.steps += 1 }
                    }
                }
                if openCall != nil { try rebaseEMAIfNeeded() }
                break
            } catch let again as InstantGSPairOverflow {
                call = again.call
            }
        }
    }

    /// CheckPairOverflowCUDA: replays overflowed calls (Consume: every pending count; CheckOnly: only when one
    /// overflowed), then clears the replay log.
    func checkPairOverflow(consume: Bool) throws {
        while true {
            if !consume, try !pairReplay.trainingOverflowed() { break }
            let call = try pairReplay.checkPairOverflow()
            if call < 0 { break }
            pairReplay.clearPairOverflow()
            try replayTrainingCalls(from: call)
        }
        replayLog.removeAll()
    }

    /// SetPairOverflowReplayEnabledCUDA.
    func setPairOverflowReplay(_ on: Bool) throws {
        try pairReplay.setReplayEnabled(on)
        replayLog.removeAll()
        nextSequence = 0
    }

    /// The step of one training call (the forward, loss, backward, optimizer and statistics in one command buffer).
    func encodeTrainingCall(_ iteration: Int, sequence: Int64, tileStates: [Int], replay: Bool) throws {
        guard let batch = batches[iteration] else { throw InstantGSTrainerError.noBatch(iteration) }
        let tileOrder = tileOrders.draw(batch.tileIndices, states: tileStates, replay: replay)
        let settings = stepSettings(iteration, batch)
        let emaStep = ema.map {
            InstantGSStepEMA(opacity: $0.opacity, scaling: $0.scaling, weight: tail.updateWeights[$0.steps - $0.baseStep])
        }
        if let binding = ema, binding.count != storage.count {
            throw InstantGSTrainerError.unsupported("Gaussians moved under the EMA")
        }
        guard let stackBuffer = stacks[batch.level][batch.group].buffer else {
            throw InstantGSTrainerError.targetsReleased(iteration)
        }
        let stack = stacks[batch.level][batch.group]
        let targets = InstantGSStepTargets(buffer: stackBuffer, offsets: batch.imageIndices.map { $0 * stack.imageBytes })
        let s = storage
        var frequencySettings = freqSettings
        frequencySettings.nearPlane = nearPlane
        let frequency = settings.collectFrequencyStats ? batch.freqCameras.map {
            InstantGSStepFrequencyStatistics(cameras: $0, settings: frequencySettings, freqStats: s.freqStats,
                                             probeCount: s.probeCount, probeLossgradSum: s.probeLossgrad,
                                             probeSlot: s.probeSlot, probes: densifier.probes)
        } : nil
        _ = try stepper.encodeStep(storage: s, cameras: batch.cameras, targets: targets, settings: settings,
                                   entropy: entropy, ema: emaStep, frequency: frequency, iteration: iteration,
                                   trainingCall: sequence, tileOrder: tileOrder, hooks: hooks, viewIndices: batch.views)
    }

    /// TrainingState::densify_and_prune: pending pair counts checked (and overflowed calls replayed) first.
    public func densifyAndPrune(_ iteration: Int, log: (String) -> Void = { _ in }) throws {
        guard let event = densifier.event(iteration: iteration) else { return }
        InstantGSProfiler.shared?.phase = "density"
        try checkPairOverflow(consume: event.plan.movesGaussians || event.plan.emaOrder == .afterDensity)
        try stepper.waitForLastStep()
        if let recovery, freesInputs(iteration) {
            let position = InstantGSTrainingPosition(iteration: iteration, stepDone: true)
            if recovery.position != position { try takeSnapshot(at: position, log: log) }
        }
        if iteration == schedule.downscaledReleaseIteration {
            // draw->targets.clear() for the downscaled draws: their image stacks are freed.
            for level in 1..<stacks.count { for g in stacks[level].indices { stacks[level][g].buffer = nil } }
        }
        try densifier.densifyAndPrune(iteration: iteration)
        if ProcessMemoryProbe.shared != nil {
            // The event's own peak: `peakAllocatedBytes` is sampled after the gather scratch is gone.
            let now = dev.device.currentAllocatedSize
            if now > peakEventBytes { peakEventBytes = now; peakEventBreakdown = memoryBreakdown() }
        }
        if leanMemory { storage.releaseGatherScratch() }
        if event.plan.invalidatesTileOrder { tileOrders.invalidate() }
        // moves_gaussians: the step binds the storage's current buffers every iteration, so the SH Adam needs no
        // re-registration.
        if iteration == densifier.settings.structureStatsUntil {
            for index in freqDraws { batches[index]?.freqCameras = nil }
            freqDraws.removeAll()
        }
        if event.plan.emaOrder == .afterDensity { startEMA() }
        sampleAllocation()
    }

    /// TrainingState::finalize_training: the final SH degree, the EMA commit, and a wait for the GPU.
    public func finalizeTraining() throws {
        model.activeSHDegree = finalSHDegree
        InstantGSProfiler.shared?.phase = "finalize"
        try checkPairOverflow(consume: true)
        pairReplay.drain()                                         // DrainPairCountsCUDA
        try setPairOverflowReplay(false)
        try finishEMA()
        try synchronize()
    }

    /// Waits for every command buffer committed so far, after replaying any pending pair overflow.
    public func synchronize() throws {
        if pairReplay.replayTraining { try checkPairOverflow(consume: true) }
        try storage.sync()
        for cb in [stepper.lastCommandBuffer, lastEMACommand].compactMap({ $0 }) {
            cb.waitUntilCompleted()
            try dev.commandErrors.check(cb)
        }
        let cb = dev.queue.makeCommandBuffer()!
        cb.commit()
        cb.waitUntilCompleted()
        try dev.commandErrors.check()
    }

    /// train.py's loop: train_step(i) for i in 1..<iterations, densify_and_prune at density iterations, then
    /// finalize_training. `progress` sees each finished iteration, with `recovery` those it repeats again.
    @discardableResult
    public func train(progress: ((Int) -> Void)? = nil, log: (String) -> Void = { _ in }) throws -> InstantGSTrainingReport {
        let start = Date()
        dev.commandErrors.clear()
        attachChecks()
        defer { dev.commandErrors.injections.partialWrites = nil }
        var next = InstantGSTrainingPosition(iteration: 1)
        try autoreleasepool { try takeSnapshot(at: next, log: log) }
        while true {
            do {
                dev.commandErrors.iteration = next.iteration
                guard next.iteration < options.iterations else {
                    try autoreleasepool { try finalizeTraining() }
                    break
                }
                try autoreleasepool {
                    if Self.scramblesWork { try scrambleWork() }
                    if !next.stepDone {
                        try trainStep(next.iteration)
                        next.stepDone = true
                    }
                    if schedule.densityEvents[next.iteration] != nil {
                        if Self.scramblesWork { try scrambleWork() }
                        try densifyAndPrune(next.iteration, log: log)
                    }
                }
                progress?(next.iteration)
                next = InstantGSTrainingPosition(iteration: next.iteration + 1)
                if let recovery, recovery.isDue { try autoreleasepool { try takeSnapshot(at: next, log: log) } }
            } catch {
                next = try autoreleasepool { try recover(from: error, at: next, log: log) }
            }
        }
        dev.commandErrors.iteration = 0
        if ProcessMemoryProbe.shared != nil {
            for (label, items) in [("at the Metal peak", peakBreakdown), ("at the largest density event", peakEventBreakdown)] {
                for item in items {
                    FileHandle.standardError.write(Data(String(format: "[mem]   %@: %@ %.1f MB\n", label, item.name,
                                                               Double(item.bytes) / 1_048_576).utf8))
                }
            }
        }
        let seconds = Date().timeIntervalSince(start)
        if let profiler = InstantGSProfiler.shared {
            if InstantGSProfiler.logsKernels { profiler.kernelTimes(wallSeconds: seconds).forEach(log) }
            if InstantGSProfiler.logsLongest { profiler.longestTimes().forEach(log) }
        }
        return report(trainSeconds: seconds)
    }

    public func report(trainSeconds: Double) -> InstantGSTrainingReport {
        sampleAllocation()
        return InstantGSTrainingReport(
            iterations: options.iterations, gaussianCount: storage.count, trainSeconds: trainSeconds,
            prepareSeconds: prepareSeconds, structureTensorSeconds: structureTensorSeconds,
            peakAllocatedBytes: peakAllocatedBytes, peakPhysicalFootprint: Self.peakPhysicalFootprint())
    }

    /// After training, for a trainer that will only be rendered from (the app path's lean memory plan): the image
    /// stacks, camera batches and structure-tensor maps, the forward state of the training draws, tile orders, EMA
    /// residuals and the storage's moments, statistics and work buffers are released; the parameters stay.
    public func releaseTrainingBuffers() throws {
        try synchronize()
        stacks = []
        batches = []
        freqDraws = []
        stepper.raster.state.removeAll()
        tileOrders.buffer = nil
        ema = nil
        storage.keepParametersOnly()
    }

    /// GaussianParameters of the live Gaussians (after `synchronize`).
    public func parameters() throws -> InstantGSParameters {
        try synchronize()
        return InstantGSParameters(storage: storage)
    }

    func sampleAllocation() {
        let now = dev.device.currentAllocatedSize
        if now > peakAllocatedBytes, ProcessMemoryProbe.shared != nil { peakBreakdown = memoryBreakdown() }
        peakAllocatedBytes = Swift.max(peakAllocatedBytes, now)
    }

    /// Buffers of a training variant for `memoryBreakdown`: name and bytes, detail lines with two leading spaces.
    public var memorySources: [() -> [(name: String, bytes: Int)]] = []

    /// With the memory probe on: the trainer's buffers when the Metal allocation last peaked.
    public private(set) var peakBreakdown: [(name: String, bytes: Int)] = []
    /// The same at the largest allocation seen inside a density event, before its gather scratch is dropped.
    public private(set) var peakEventBreakdown: [(name: String, bytes: Int)] = []
    private var peakEventBytes = 0

    /// The trainer's Metal buffers by kind (memory diagnostics): storage tensors, gather scratch and work buffers,
    /// the image stack of each resolution, the forward state's largest buffers, tile orders, structure-tensor maps,
    /// EMA residuals.
    public func memoryBreakdown() -> [(name: String, bytes: Int)] {
        var items: [(name: String, bytes: Int)] = []
        let s = storage.allocatedBytes
        items.append(("storage tensors (capacity \(storage.capacity), count \(storage.count))", s.tensors))
        items.append(("storage gather scratch", s.scratch))
        items.append(("storage work buffers", s.temps))
        for (level, stacks) in stacks.enumerated() {
            let bytes = stacks.compactMap { $0.buffer?.length }.reduce(0, +)
            if bytes > 0 { items.append(("image stack level \(level)", bytes)) }
        }
        let forward = stepper.raster.state.allocatedBytes.sorted { $0.bytes > $1.bytes }
        items.append(("forward state (\(forward.count) buffers; draw \(stepper.raster.state.W)x\(stepper.raster.state.H) "
                      + "B\(stepper.raster.state.B), sort capacity \(stepper.raster.state.sortCapacity), bucket capacity "
                      + "\(stepper.raster.state.bucketCapacity))", forward.map(\.bytes).reduce(0, +)))
        for f in forward where f.bytes >= 1 << 20 { items.append(("  forward " + f.name, f.bytes)) }
        for t in InstantGSStorage.Tensor.allCases where storage.defined(t) {
            items.append(("  storage \(t)", storage.buffer(t).length))
        }
        items.append(("tile orders", tileOrders.buffer?.length ?? 0))
        var maps = Set<ObjectIdentifier>(), mapBytes = 0
        for index in freqDraws {
            for camera in batches[index]?.freqCameras ?? [] where maps.insert(ObjectIdentifier(camera.map.buffer)).inserted {
                mapBytes += camera.map.buffer.length
            }
        }
        items.append(("structure-tensor maps", mapBytes))
        items.append(("EMA residuals", ema.map { $0.opacity.length + $0.scaling.length } ?? 0))
        items.append(("optimizer prune workspace", densifier.optimizerPruneWorkspace?.length ?? 0))
        for source in memorySources { items += source() }
        let mlx = ProcessMemoryProbe.mlxBytes()
        items.append(("MLX arrays (captured frames, MVS depth targets)", mlx.active))
        items.append(("MLX buffer cache", mlx.cache))
        let known = items.filter { !$0.name.hasPrefix("  ") }.map(\.bytes).reduce(0, +)
        items.append(("total of the above", known))
        items.append(("Metal's allocated size", dev.device.currentAllocatedSize))
        items.append(("not in the list (replaced buffers still in flight, pipelines, command queues)",
                      dev.device.currentAllocatedSize - known))
        return items
    }

    /// task_vm_info's ledger_phys_footprint_peak.
    public static func peakPhysicalFootprint() -> UInt64 {
        ProcessMemoryProbe.footprint().peak
    }
}

/// RenderState (interface/render.cpp): the byte render of trained Gaussians at a camera, as render.py writes it.
public final class InstantGSRenderer {
    let raster: InstantGSRasterizer
    let extent: Float
    public var compactBoxMult: Float = 1
    public var background: SIMD3<Float> = .zero
    /// The app variant's near plane; nil: upstream's 0.2.
    public var nearPlane: Float? = nil

    public init(device: InstantGSDevice = .shared, extent: Float) {
        raster = InstantGSRasterizer(device: device)
        self.extent = extent
    }

    /// One view, uint8 CHW [3, H, W].
    public func render(_ scene: InstantGSSceneBuffers, camera: InstantGSCamera) throws -> [UInt8] {
        var draw = InstantGSRasterizer.DrawSettings(depthScale: extent)
        draw.compactBoxMult = compactBoxMult
        draw.background = background
        draw.nearPlane = nearPlane
        draw.training = false
        // forwardRender: a capacity draw whose pairs overflowed is drawn again (with the grown capacity).
        try raster.forward(scene: scene, cameras: [camera], settings: draw)
        let slot = raster.state.pairSlot
        if slot >= 0 && raster.replay.single.consumeRender(slot) {
            try raster.forward(scene: scene, cameras: [camera], settings: draw)
        }
        let n = 3 * camera.width * camera.height
        return raster.state.buffer("color_bytes", bytes: n).array(UInt8.self, count: n)
    }
}

/// Errors collected from concurrent workers.
final class InstantGSLockedErrors: @unchecked Sendable {
    private let lock = NSLock()
    private var errors: [Swift.Error] = []

    func append(_ error: Swift.Error) {
        lock.lock()
        errors.append(error)
        lock.unlock()
    }

    var first: Swift.Error? {
        lock.lock()
        defer { lock.unlock() }
        return errors.first
    }
}
