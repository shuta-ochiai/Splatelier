// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors

import CoreGraphics
import Foundation
import ImageIO
import MLX
import Testing
import UniformTypeIdentifiers
@testable import Trainer

/// A PNG with a different color per pixel loads as [H, W, 3] in [0, 1] with the top row first, so
/// swapped channels, a transpose or a flip would show.
@Test
func imageLoaderRoundTripsColors() throws {
    let (width, height) = (4, 3)
    var rgba = (0..<(width * height)).flatMap { (i: Int) -> [UInt8] in [UInt8(i % width * 85), UInt8(i / width * 127), 128, 255] }
    let image = try #require(rgba.withUnsafeMutableBytes {
        CGContext(data: $0.baseAddress, width: width, height: height, bitsPerComponent: 8, bytesPerRow: width * 4,
                  space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue)?.makeImage()
    })
    let url = FileManager.default.temporaryDirectory.appendingPathComponent("imgload_\(UUID().uuidString).png")
    defer { try? FileManager.default.removeItem(at: url) }
    let destination = try #require(CGImageDestinationCreateWithURL(url as CFURL, UTType.png.identifier as CFString, 1, nil))
    CGImageDestinationAddImage(destination, image, nil)
    #expect(CGImageDestinationFinalize(destination))

    let loaded = try ImageLoader.loadRGB(url: url)
    #expect(loaded.shape == [height, width, 3])
    let expected: [Float] = rgba.indices.filter { $0 % 4 != 3 }.map { Float(rgba[$0]) / 255 }
    #expect(maxAbsDiff(loaded, MLXArray(expected)) < 1.0 / 255 + 1e-4)
}
