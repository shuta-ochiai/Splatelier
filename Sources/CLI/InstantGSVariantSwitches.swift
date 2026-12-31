// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Splatelier contributors
//
// The switches (environment variables) of the InstantGS app variant, as `train-capture` with TRAINER=instantgs-app and
// `train-posed` with --trainer app read them. They are applied to `InstantGSVariant.app` in this order. A value that is not a number, or
// is outside the range given, leaves the setting as it is unless noted.
//
//   IGS_VARIANT_GEO=0              no geometric regularization (0, off, no or false)
//   IGS_VARIANT_NEAR=<m>           the near plane (e.g. upstream's 0.2)
//   IGS_VARIANT_EVERY=<n>          the interval of the regularized iterations (n >= 1)
//   IGS_VARIANT_VIEWS=<k>          the views per regularized iteration (k >= 1)
//   IGS_VARIANT_START=<fraction>   the start of the regularization's window (>= 0)
//   IGS_VARIANT_END=<fraction>     the end of its window (> 0)
//   IGS_VARIANT_NORMAL=<w>         the normal weight (>= 0)
//   IGS_VARIANT_MVS=<w>            the MVS depth weight (>= 0)
//   IGS_VARIANT_TRUNC=<t>          the MVS truncation; a value that is not a number turns the truncation off
//   IGS_VARIANT_SAMPLES=<n>        the samples across (n >= 8)
//   IGS_VARIANT_DEPTH_ITERS=<n>    the bisection steps of the surface depth (n >= 1)
//   IGS_VARIANT_NATIVE=0           Splatelier's MLX path instead of the native kernels (0, off, no or false; any
//                                  other value keeps the native kernels)
//   IGS_VARIANT_GAINS=1 / 0        Splatelier's per-view photometric gains on / off (off: 0, off, no or false)
//   IGS_VARIANT_CAP=<n>            soft cap on the live Gaussian count (no growth once an event starts at n or more;
//                                  default InstantGSVariant.appGaussianCap); 0: none
//   IGS_VARIANT_FS=<weight>        the free-space term on the views with MVS depth (default
//                                  InstantGSVariant.appFreeSpace, weight 4; 0: off)
//   IGS_VARIANT_FS_START=<fraction>, IGS_VARIANT_FS_EVERY=<n>, IGS_VARIANT_FS_VIEWS=<k>,
//   IGS_VARIANT_FS_MARGIN=<m>,<fraction>
//                                  its start, interval, views per draw and margin (nothing while the term is off)
//   IGS_VARIANT_ITERS=n<count>     the iteration count, upstream's schedule scaled to it
//   IGS_VARIANT_MV=<photo>[,<cycle>]
//                                  the weights of the multi-view terms (InstantGSMultiView; default
//                                  InstantGSVariant.appMultiView, whose cycle weight stays when only <photo> is
//                                  given); 0: off
//   IGS_VARIANT_MV_START=<fraction>, IGS_VARIANT_MV_SAMPLES=<n>, IGS_VARIANT_MV_PATCH=<radius>[,<step>],
//   IGS_VARIANT_MV_VIEWS=<k>       their start, samples across while they run (n >= 8), patch and neighbours per view
//
// The trainer itself reads the diagnostics IGS_VARIANT_CHECK, IGS_VARIANT_ALPHA_CHECK and IGS_VARIANT_TRACE
// (Sources/Trainer/InstantGS).

import Foundation
import Trainer
import Capture

extension InstantGSVariant {
    /// The app's variant (`InstantGSVariant.app` with the app's geometric regularization) with the switches of `env`
    /// applied, in the order of the table above.
    static func fromEnvironment(_ env: EnvironmentSwitches) -> InstantGSVariant {
        var variant = InstantGSVariant.app(geometry: CaptureTraining.AppPreset.geometryRegularization)
        variant.apply(env)
        return variant
    }

    /// Applies the switches of `env`, in the order of the table above.
    mutating func apply(_ env: EnvironmentSwitches) {
        var variant = self
        defer { self = variant }
        if env.isOff("IGS_VARIANT_GEO") { variant.geometry = nil }
        if let v = env.float("IGS_VARIANT_NEAR") { variant.nearPlane = v }
        if let v = env.int("IGS_VARIANT_EVERY", in: 1...) { variant.geometry?.every = v }
        if let v = env.int("IGS_VARIANT_VIEWS", in: 1...) { variant.geometryViews = v }
        if let v = env.float("IGS_VARIANT_START", in: 0...) { variant.geometry?.startFraction = v }
        if let v = env.float("IGS_VARIANT_END"), v > 0 { variant.geometryEndFraction = v }
        if let v = env.float("IGS_VARIANT_NORMAL", in: 0...) { variant.geometry?.normalWeight = v }
        if let v = env.float("IGS_VARIANT_MVS", in: 0...) { variant.geometry?.mvsDepthWeight = v }
        if let v = env["IGS_VARIANT_TRUNC"] { variant.geometry?.mvsTruncation = Float(v) }
        if let v = env.int("IGS_VARIANT_SAMPLES", in: 8...) { variant.geometry?.sampleWidth = v }
        if let v = env.int("IGS_VARIANT_DEPTH_ITERS", in: 1...) { variant.geometry?.depth.bisectionIterations = v }
        if env["IGS_VARIANT_NATIVE"] != nil {
            variant.nativeGeometry = !env.isOff("IGS_VARIANT_NATIVE")
        }
        if env["IGS_VARIANT_GAINS"] != nil {
            variant.photometricGains = env.isOff("IGS_VARIANT_GAINS") ? nil : PhotometricGainConfig()
        }
        if let v = env.int("IGS_VARIANT_CAP", in: 0...) { variant.gaussianCap = v > 0 ? v : nil }
        if let v = env.float("IGS_VARIANT_FS") {
            if v > 0 { var fs = variant.freeSpace ?? InstantGSFreeSpaceConfig(); fs.weight = v; variant.freeSpace = fs }
            else { variant.freeSpace = nil }
        }
        if let v = env.float("IGS_VARIANT_FS_START", in: 0...) { variant.freeSpace?.startFraction = v }
        if let v = env.int("IGS_VARIANT_FS_EVERY", in: 1...) { variant.freeSpace?.every = v }
        if let v = env.int("IGS_VARIANT_FS_VIEWS", in: 1...) { variant.freeSpace?.views = v }
        if let v = env.floats("IGS_VARIANT_FS_MARGIN"), v.count == 2 {
            variant.freeSpace?.marginAbs = v[0]; variant.freeSpace?.marginRel = v[1]
        }
        if let v = env["IGS_VARIANT_ITERS"]?.lowercased(), v.hasPrefix("n"), let n = Int(v.dropFirst()) {
            variant.iterations = n
        }
        if let w = env.floats("IGS_VARIANT_MV"), let photo = w.first {
            if photo > 0 || (w.count > 1 && w[1] > 0) {
                var m = variant.multiView ?? InstantGSMultiViewConfig()
                m.photoWeight = photo
                if w.count > 1 { m.cycleWeight = w[1] }
                variant.multiView = m
            } else {
                variant.multiView = nil
            }
        }
        if let v = env.float("IGS_VARIANT_MV_START", in: 0...) { variant.multiView?.startFraction = v }
        if let v = env.int("IGS_VARIANT_MV_SAMPLES", in: 8...) { variant.multiView?.sampleWidth = v }
        if let v = env.floats("IGS_VARIANT_MV_PATCH"), let r = v.first, r >= 1 {
            variant.multiView?.patchRadius = Int(r)
            if v.count > 1, v[1] >= 1 { variant.multiView?.patchStep = Int(v[1]) }
        }
        if let v = env.int("IGS_VARIANT_MV_VIEWS", in: 1...) { variant.multiView?.neighbours = v }
    }
}
