// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors
//
// `render-path <cameras.json> <outDir> <layer>=<file>...`: a model along a camera path as the app's
// viewer draws it (SplatViewerPathRenderer), one PNG per camera. The layers are splats=<model.ply>,
// mesh=<mesh.obj> (vertex colors) and shaded=<mesh.obj> (gray); each writes
// <outDir>/<layer>/NNNN.png. The cameras are those of a <model>.cams.json.
//
// env: PATH_SUPERSAMPLE=<n>      draws the mesh n times larger and averages (default 2)
//      PATH_BACKGROUND=<rrggbb>  color where there is no mesh (default 000000)

#if os(macOS)

import CoreGraphics
import Foundation
import ImageIO
import SplatViewerKit
import UniformTypeIdentifiers

struct RenderPathError: Error, CustomStringConvertible {
    let description: String
}

/// `<layer>=<file>` arguments, in order.
func renderPathLayers(_ arguments: [String]) throws -> [(layer: SplatViewerPathRenderer.Layer, file: URL)] {
    try arguments.map { argument in
        let parts = argument.split(separator: "=", maxSplits: 1).map(String.init)
        guard parts.count == 2, let layer = SplatViewerPathRenderer.Layer(rawValue: parts[0]) else {
            throw RenderPathError(description: "expected splats=<ply>, mesh=<obj> or shaded=<obj>, got \(argument)")
        }
        return (layer, URL(fileURLWithPath: parts[1]))
    }
}

@MainActor
func runRenderPath(camerasURL: URL, outDir: URL, layers: [String], log: (String) -> Void) async throws {
    let env = ProcessInfo.processInfo.environment
    let supersample = max(1, env["PATH_SUPERSAMPLE"].flatMap { Int($0) } ?? 2)
    let hex = env["PATH_BACKGROUND"].flatMap { UInt32($0, radix: 16) } ?? 0
    let background = SIMD3(Double(hex >> 16 & 255), Double(hex >> 8 & 255), Double(hex & 255)) / 255
    let cameras = try JSONDecoder().decode([SplatViewerPathCamera].self, from: Data(contentsOf: camerasURL))
    let renderer = try SplatViewerPathRenderer()
    var loadedMesh: URL?
    for (layer, file) in try renderPathLayers(layers) {
        if layer == .splats {
            try await renderer.loadSplats(file)
        } else if loadedMesh != file {
            try renderer.loadMesh(file)
            loadedMesh = file
        }
        let folder = outDir.appendingPathComponent(layer.rawValue)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        for (i, camera) in cameras.enumerated() {
            let rgba = try await renderer.render(
                layer, camera: camera, supersample: layer == .splats ? 1 : supersample, background: background)
            try writeRGBA(rgba, width: camera.width, height: camera.height,
                          to: folder.appendingPathComponent(String(format: "%04d.png", i)))
        }
        log("render-path: \(cameras.count) pictures in \(folder.path)")
    }
}

private func writeRGBA(_ rgba: [UInt8], width: Int, height: Int, to url: URL) throws {
    var pixels = rgba
    guard let context = CGContext(
        data: &pixels, width: width, height: height, bitsPerComponent: 8, bytesPerRow: width * 4,
        space: CGColorSpace(name: CGColorSpace.sRGB)!, bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue),
        let image = context.makeImage(),
        let destination = CGImageDestinationCreateWithURL(url as CFURL, UTType.png.identifier as CFString, 1, nil)
    else { throw RenderPathError(description: "cannot write \(url.path)") }
    CGImageDestinationAddImage(destination, image, nil)
    guard CGImageDestinationFinalize(destination) else {
        throw RenderPathError(description: "cannot write \(url.path)")
    }
}

#endif
