// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors

#if os(macOS)

import Testing
@testable import CLI

@Test
func renderPathReadsItsLayers() throws {
    let layers = try renderPathLayers(["splats=/a/m.ply", "shaded=/a/with=sign.obj"])
    #expect(layers.map(\.layer) == [.splats, .shaded])
    #expect(layers.map(\.file.path) == ["/a/m.ply", "/a/with=sign.obj"])
    for wrong in ["/a/m.ply", "photo=/a/m.png", "mesh="] {
        #expect(throws: RenderPathError.self, "\(wrong)") { try renderPathLayers([wrong]) }
    }
}

#endif
