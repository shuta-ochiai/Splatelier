// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors

import Capture
import Testing
import Trainer
@testable import CLI

/// The app variant trains with the multi-view terms; `IGS_VARIANT_MV` turns them off or sets their weights.
@Test
func multiViewTermsAreOnUnlessSwitchedOff() throws {
    let app = try #require(InstantGSVariant.fromEnvironment(EnvironmentSwitches([:])).multiView)
    #expect(app == InstantGSVariant.appMultiView)
    #expect(CaptureTraining.AppPreset.instantGS().variant.multiView == app)
    #expect(app.photoWeight == 0.15 && app.cycleWeight == 0.005 && app.startFraction == 0.6)
    #expect(InstantGSVariant.fromEnvironment(EnvironmentSwitches(["IGS_VARIANT_MV": "0"])).multiView == nil)
    let photo = try #require(InstantGSVariant.fromEnvironment(EnvironmentSwitches(["IGS_VARIANT_MV": "0.6"])).multiView)
    #expect(photo.photoWeight == 0.6 && photo.cycleWeight == app.cycleWeight)
    let both = try #require(InstantGSVariant.fromEnvironment(EnvironmentSwitches(["IGS_VARIANT_MV": "0.6,0.02"])).multiView)
    #expect(both.photoWeight == 0.6 && both.cycleWeight == 0.02)
}
