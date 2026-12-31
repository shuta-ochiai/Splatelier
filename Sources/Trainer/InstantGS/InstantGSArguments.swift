// SPDX-License-Identifier: AGPL-3.0-only AND Apache-2.0
// Copyright 2026 Splatelier contributors
//
// Command-line arguments of the InstantGS port (arguments/__init__.py add_scene_arguments, add_training_arguments
// and check_arguments of InstantGS, Apache-2.0, Copyright 2026 Jongyoon Kim and Jungdam Won): every training
// argument under its upstream name, full_eval.py's `--preset quality`, and upstream's argument checks.

import Foundation

public enum InstantGSArgumentError: Swift.Error, CustomStringConvertible {
    case unknown(String)
    case missingValue(String)
    case badValue(String, String)
    case invalid(String)

    public var description: String {
        switch self {
        case .unknown(let name): return "unknown InstantGS argument \(name)"
        case .missingValue(let name): return "argument \(name) needs a value"
        case .badValue(let name, let value): return "argument \(name): bad value \(value)"
        case .invalid(let message): return "argument \(message)"
        }
    }
}

extension InstantGSOptions {
    static var doubleArguments: [String: WritableKeyPath<InstantGSOptions, Double>] { [
        "pcd_init_opacity": \.pcdInitOpacity, "position_lr_init": \.positionLRInit,
        "position_lr_final": \.positionLRFinal, "feature_lr": \.featureLR, "feature_rest_lr": \.featureRestLR,
        "opacity_lr": \.opacityLR, "scaling_lr_init": \.scalingLRInit, "scaling_lr_final": \.scalingLRFinal,
        "rotation_lr_init": \.rotationLRInit, "rotation_lr_final": \.rotationLRFinal, "adam_beta1": \.adamBeta1,
        "adam_beta2": \.adamBeta2, "adam_eps": \.adamEps, "ema_decay": \.emaDecay, "lambda_dssim": \.lambdaDSSIM,
        "lambda_l2": \.lambdaL2, "lambda_opacity_entropy": \.lambdaOpacityEntropy, "lambda_scale_reg": \.lambdaScaleReg,
        "densify_grad_abs_threshold": \.densifyGradAbsThreshold,
        "densify_grad_consistency_threshold_mult": \.densifyGradConsistencyThresholdMult,
        "densify_prune_min_opacity": \.densifyPruneMinOpacity, "densify_child_shrink": \.densifyChildShrink,
        "densify_child_offset": \.densifyChildOffset, "densify_child_opacity_scale": \.densifyChildOpacityScale,
        "opacity_reset_decay": \.opacityResetDecay, "structure_grad_threshold": \.structureGradThreshold,
        "structure_grad_abs_threshold": \.structureGradAbsThreshold, "percent_dense": \.percentDense,
        "importance_score_threshold": \.importanceScoreThreshold, "split_ratio_threshold": \.splitRatioThreshold,
        "split_ratio_grad_threshold": \.splitRatioGradThreshold,
        "structure_child_scale_power": \.structureChildScalePower,
        "structure_child_opacity_scale": \.structureChildOpacityScale, "prune_ratio_threshold": \.pruneRatioThreshold,
        "prune_min_opacity": \.pruneMinOpacity, "prune_max_scale": \.pruneMaxScale,
        "optimizer_prune_fraction": \.optimizerPruneFraction, "probe_radius": \.probeRadius,
        "probe_split_ratio_threshold": \.probeSplitRatioThreshold,
        "probe_loss_ratio_threshold": \.probeLossRatioThreshold, "freq_opacity_threshold": \.freqOpacityThreshold,
        "freq_transmittance_threshold": \.freqTransmittanceThreshold, "eta_high_threshold": \.etaHighThreshold,
        "eta_low_threshold": \.etaLowThreshold, "compact_box_mult": \.compactBoxMult,
    ] }
    static var intArguments: [String: WritableKeyPath<InstantGSOptions, Int>] { [
        "initial_capacity": \.initialCapacity, "iterations": \.iterations, "sparse_adam_from_iter": \.sparseAdamFromIter,
        "opacity_entropy_window": \.opacityEntropyWindow, "opacity_entropy_stride": \.opacityEntropyStride,
        "densification_interval": \.densificationInterval, "densify_from_iter": \.densifyFromIter,
        "densify_until_iter": \.densifyUntilIter, "structure_densification_interval": \.structureDensificationInterval,
        "opacity_reset_after_structure_densify": \.opacityResetAfterStructureDensify,
        "freq_stats_interval": \.freqStatsInterval,
    ] }
    static var intListArguments: [String: WritableKeyPath<InstantGSOptions, [Int]>] { [
        "sh_degree_iterations": \.shDegreeIterations, "res_downscale_until_iter": \.resDownscaleUntilIter,
        "batch_sizes": \.batchSizes, "batch_size_until_iter": \.batchSizeUntilIter, "prune_iterations": \.pruneIterations,
    ] }
    static var doubleListArguments: [String: WritableKeyPath<InstantGSOptions, [Double]>] { [
        "res_downscales": \.resDownscales,
    ] }
    static var flagArguments: [String: WritableKeyPath<InstantGSOptions, Bool>] { [
        "white_background": \.whiteBackground, "no_sample_bbox_faces": \.noSampleBboxFaces,
    ] }

    /// `--<upstream_argument> value...` (lists take every value up to the next `--`), `-w` for
    /// `--white_background`, and `--preset quality` applied first so later arguments override it.
    public static func parse(_ arguments: [String]) throws -> InstantGSOptions {
        var options = InstantGSOptions()
        var tokens = arguments
        if let p = tokens.firstIndex(of: "--preset") {
            guard p + 1 < tokens.count else { throw InstantGSArgumentError.missingValue("--preset") }
            switch tokens[p + 1] {
            case "quality": options = .quality
            case "default": break
            default: throw InstantGSArgumentError.badValue("--preset", tokens[p + 1])
            }
            tokens.removeSubrange(p...(p + 1))
        }
        var i = 0
        while i < tokens.count {
            let token = tokens[i]
            let name = token == "-w" ? "white_background" : token.hasPrefix("--") ? String(token.dropFirst(2)) : ""
            guard !name.isEmpty else { throw InstantGSArgumentError.unknown(token) }
            i += 1
            var values: [String] = []
            while i < tokens.count, !tokens[i].hasPrefix("--"), tokens[i] != "-w" {
                values.append(tokens[i])
                i += 1
            }
            func one() throws -> String {
                guard values.count == 1 else { throw InstantGSArgumentError.missingValue(token) }
                return values[0]
            }
            if let path = flagArguments[name] {
                guard values.isEmpty else { throw InstantGSArgumentError.badValue(token, values.joined(separator: " ")) }
                options[keyPath: path] = true
            } else if let path = doubleArguments[name] {
                let text = try one()
                guard let v = Double(text) else { throw InstantGSArgumentError.badValue(token, text) }
                options[keyPath: path] = v
            } else if let path = intArguments[name] {
                let text = try one()
                guard let v = Int(text) else { throw InstantGSArgumentError.badValue(token, text) }
                options[keyPath: path] = v
            } else if let path = intListArguments[name] {
                options[keyPath: path] = try values.map {
                    guard let v = Int($0) else { throw InstantGSArgumentError.badValue(token, $0) }
                    return v
                }
            } else if let path = doubleListArguments[name] {
                options[keyPath: path] = try values.map {
                    guard let v = Double($0) else { throw InstantGSArgumentError.badValue(token, $0) }
                    return v
                }
            } else {
                throw InstantGSArgumentError.unknown(token)
            }
        }
        try options.check()
        return options
    }

    /// check_arguments for one scene job.
    public func check() throws {
        func require(_ valid: Bool, _ name: String, _ expected: String, _ value: Any) throws {
            if !valid { throw InstantGSArgumentError.invalid("\(name): must be \(expected), got \(value)") }
        }
        func increasing(_ v: [Int]) -> Bool { zip(v, v.dropFirst()).allSatisfy { $0 < $1 } }
        try require(0 < pcdInitOpacity && pcdInitOpacity < 1, "--pcd_init_opacity", "in (0, 1)", pcdInitOpacity)
        try require(0 <= pruneMaxScale && pruneMaxScale < .infinity, "--prune_max_scale", "finite and at least 0",
                    pruneMaxScale)
        for (name, value) in [("--lambda_dssim", lambdaDSSIM), ("--probe_split_ratio_threshold", probeSplitRatioThreshold)] {
            try require(0 <= value && value <= 1, name, "in [0, 1]", value)
        }
        for (name, value) in [("--adam_beta1", adamBeta1), ("--ema_decay", emaDecay)] {
            try require(0 <= Float(value) && Float(value) < 1, name, "in [0, 1) as float32", value)
        }
        try require(0 < Float(adamBeta2) && Float(adamBeta2) < 1, "--adam_beta2", "in (0, 1) as float32", adamBeta2)
        try require(Float(adamEps) > 0, "--adam_eps", "above 0 as float32", adamEps)
        for (name, start, end) in [("position", positionLRInit, positionLRFinal),
                                   ("scaling", scalingLRInit, scalingLRFinal),
                                   ("rotation", rotationLRInit, rotationLRFinal)] {
            try require((start == 0 && end == 0) || (0 < start && start < .infinity && 0 < end && end < .infinity),
                        "--\(name)_lr_init", "finite and above 0 like --\(name)_lr_final, or both 0", "\(start) and \(end)")
        }
        for (name, value) in [("--iterations", iterations), ("--freq_stats_interval", freqStatsInterval),
                              ("--densification_interval", densificationInterval),
                              ("--structure_densification_interval", structureDensificationInterval),
                              ("--opacity_entropy_stride", opacityEntropyStride)] {
            try require(value >= 1, name, "at least 1", value)
        }
        try require(shDegreeIterations.count == 3, "--sh_degree_iterations", "3 iterations", shDegreeIterations)
        try require(batchSizes.count == 1 + batchSizeUntilIter.count, "--batch_size_until_iter",
                    "one iteration per --batch_sizes value but the last", batchSizeUntilIter)
        try require(batchSizes.allSatisfy { 1 <= $0 && $0 <= 8 }, "--batch_sizes", "in [1, 8]", batchSizes)
        try require(resDownscales.count == resDownscaleUntilIter.count, "--res_downscale_until_iter",
                    "one iteration per --res_downscales value", resDownscaleUntilIter)
        try require(resDownscales.allSatisfy { 1 <= $0 && $0 < .infinity }, "--res_downscales", "finite and at least 1",
                    resDownscales)
        if resDownscales.count > 1 {
            let reversed = Array(resDownscales.reversed())
            try require(resDownscales.last! > 1 && zip(reversed, reversed.dropFirst()).allSatisfy { $0 < $1 },
                        "--res_downscales", "strictly decreasing and above 1", resDownscales)
            try require(resDownscaleUntilIter.last! <= iterations, "--res_downscale_until_iter",
                        "at most --iterations \(iterations)", resDownscaleUntilIter)
        }
        try require(pruneIterations.allSatisfy { $0 < iterations }, "--prune_iterations",
                    "below --iterations \(iterations)", pruneIterations)
        for (name, steps) in [("--sh_degree_iterations", shDegreeIterations), ("--batch_size_until_iter", batchSizeUntilIter),
                              ("--res_downscale_until_iter", resDownscaleUntilIter), ("--prune_iterations", pruneIterations)] {
            try require(steps.isEmpty || (steps[0] >= 1 && increasing(steps)), name, "at least 1 and strictly increasing",
                        steps)
        }
        let structure = Array(InstantGSSchedule.densificationRange(self, interval: structureDensificationInterval))
        try require(!(optimizerPruneFraction != 0 && (structure.last ?? 0) > 32767), "--optimizer_prune_fraction",
                    "0 with structure densification after iteration 32767", optimizerPruneFraction)
    }
}
