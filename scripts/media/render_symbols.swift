// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors
//
// Pictures (black on clear) of the system symbols on the app's capture screen, for the README video:
//   xcrun swift render_symbols.swift <folder> <name>=<symbol>:<weight> ...
// They are drawn from macOS each time and not checked in.

import AppKit

let weights: [String: NSFont.Weight] = ["regular": .regular, "medium": .medium, "semibold": .semibold]
let folder = URL(fileURLWithPath: CommandLine.arguments[1])
for argument in CommandLine.arguments.dropFirst(2) {
    let parts = argument.split(whereSeparator: { $0 == "=" || $0 == ":" }).map(String.init)
    guard parts.count == 3, let weight = weights[parts[2]],
          let symbol = NSImage(systemSymbolName: parts[1], accessibilityDescription: nil)?
              .withSymbolConfiguration(.init(pointSize: 100, weight: weight)),
          let bitmap = NSBitmapImageRep(
              bitmapDataPlanes: nil, pixelsWide: Int(symbol.size.width.rounded(.up)),
              pixelsHigh: Int(symbol.size.height.rounded(.up)), bitsPerSample: 8, samplesPerPixel: 4,
              hasAlpha: true, isPlanar: false, colorSpaceName: .deviceRGB, bytesPerRow: 0, bitsPerPixel: 0)
    else {
        print("no such symbol: \(argument)")
        exit(1)
    }
    NSGraphicsContext.current = NSGraphicsContext(bitmapImageRep: bitmap)
    symbol.draw(in: NSRect(origin: .zero, size: symbol.size))
    try bitmap.representation(using: .png, properties: [:])!
        .write(to: folder.appendingPathComponent(parts[0] + ".png"))
}
