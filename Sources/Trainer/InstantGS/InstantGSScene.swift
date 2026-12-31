// SPDX-License-Identifier: AGPL-3.0-only AND Apache-2.0
// Copyright 2026 Splatelier contributors
//
// Scene input of the InstantGS port: COLMAP binary reading, cameras and scene radius
// (scene/dataset_readers.py, scene/cameras.py, utils/colmap.py, utils/graphics_utils.py), camera transforms
// (interface/camera.cpp packCameraTransforms) and the antialiased downscale of the target images
// (camera.cpp downscaleImageStack: torch's _upsample_bilinear2d_aa on [0,1] floats, rounded to bytes).
// Ported from InstantGS (Apache-2.0, Copyright 2026 Jongyoon Kim and Jungdam Won).

import CoreGraphics
import Foundation
import ImageIO

/// A training image held in memory instead of a file (a scene built from a capture without writing one): its size
/// and a loader of its CHW bytes as `InstantGSScene.loadImageCHW(_:)` would decode them from the written file. The
/// trainer calls the loaders one at a time (they may use MLX, which is not safe to call concurrently).
public struct InstantGSMemoryImage {
    public var width: Int
    public var height: Int
    public var load: () throws -> [UInt8]

    public init(width: Int, height: Int, load: @escaping () throws -> [UInt8]) {
        self.width = width
        self.height = height
        self.load = load
    }
}

public struct InstantGSScene {
    public struct View {
        public var name: String           // image name stem
        public var imagePath: URL
        public var camera: InstantGSCamera
        public var rotation: [Double]      // R = qvec2rotmat(qvec)ᵀ, row-major
        public var translation: [Double]   // tvec
        public var fovX: Double
        public var fovY: Double
        /// The image in memory; `imagePath` is then only its name.
        public var memoryImage: InstantGSMemoryImage? = nil
    }

    public var views: [View]               // training views, sorted by image name
    public var testViews: [View] = []      // `eval`: every 8th view in name order
    public var points: [Float]             // [N, 3]
    public var colors: [Float]             // [N, 3] in [0, 1]
    public var radius: Float
    /// `--resolution` (-1: images wider than 1600 px are decoded at 1600 wide), see `imageShape`.
    public var resolution = -1

    public enum Error: Swift.Error { case badFile(String), unsupportedModel(Int32), decode(String) }

    // MARK: COLMAP binary

    private struct Reader {
        let data: Data
        var offset = 0
        mutating func read<T>(_ type: T.Type) -> T {
            let v = data.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: offset, as: T.self) }
            offset += MemoryLayout<T>.size
            return v
        }
        mutating func string() -> String {
            var bytes: [UInt8] = []
            while true {
                let b: UInt8 = read(UInt8.self)
                if b == 0 { break }
                bytes.append(b)
            }
            return String(decoding: bytes, as: UTF8.self)
        }
    }

    static func qvec2rotmat(_ q: [Double]) -> [Double] {
        let w = q[0], x = q[1], y = q[2], z = q[3]
        return [1 - 2 * y * y - 2 * z * z, 2 * x * y - 2 * w * z, 2 * z * x + 2 * w * y,
                2 * x * y + 2 * w * z, 1 - 2 * x * x - 2 * z * z, 2 * y * z - 2 * w * x,
                2 * z * x - 2 * w * y, 2 * y * z + 2 * w * x, 1 - 2 * x * x - 2 * y * y]
    }

    /// read_colmap_scene_info: cameras and images from `sparse/0`, views sorted by image name, and the point cloud
    /// (`sparse/0/points3D.ply`) when `requirePointCloud` (training; a render-only scene needs no points).
    /// With `eval`, every 8th view in name order is held out (`testViews`) and the radius comes from the rest, as
    /// upstream's `--eval` split does.
    public static func load(directory: URL, images: String = "images", requirePointCloud: Bool = true,
                            eval: Bool = false) throws -> InstantGSScene {
        let sparse = directory.appendingPathComponent("sparse/0")
        var cr = Reader(data: try Data(contentsOf: sparse.appendingPathComponent("cameras.bin")))
        var intrinsics: [Int32: (model: Int32, width: Int, height: Int, params: [Double])] = [:]
        let cameraCount = cr.read(UInt64.self)
        for _ in 0..<cameraCount {
            let id = cr.read(Int32.self)
            let model = cr.read(Int32.self)
            let width = Int(cr.read(UInt64.self))
            let height = Int(cr.read(UInt64.self))
            let paramCount: Int
            switch model {
            case 0: paramCount = 3   // SIMPLE_PINHOLE
            case 1: paramCount = 4   // PINHOLE
            default: throw Error.unsupportedModel(model)
            }
            var params: [Double] = []
            for _ in 0..<paramCount { params.append(cr.read(Double.self)) }
            intrinsics[id] = (model, width, height, params)
        }
        var ir = Reader(data: try Data(contentsOf: sparse.appendingPathComponent("images.bin")))
        let imageCount = ir.read(UInt64.self)
        var views: [View] = []
        for _ in 0..<imageCount {
            _ = ir.read(Int32.self)
            var q: [Double] = []
            for _ in 0..<4 { q.append(ir.read(Double.self)) }
            var t: [Double] = []
            for _ in 0..<3 { t.append(ir.read(Double.self)) }
            let cameraID = ir.read(Int32.self)
            let name = ir.string()
            let points2D = ir.read(UInt64.self)
            ir.offset += Int(points2D) * 24
            guard let intr = intrinsics[cameraID] else { throw Error.badFile("camera \(cameraID)") }
            views.append(colmapView(imageName: name,
                                    imagePath: directory.appendingPathComponent(images).appendingPathComponent(name),
                                    qvec: q, tvec: t, cameraModel: intr.model, width: intr.width,
                                    height: intr.height, params: intr.params))
        }
        views.sort { $0.name < $1.name }
        var testViews: [View] = []
        if eval {
            testViews = stride(from: 0, to: views.count, by: 8).map { views[$0] }
            views = views.indices.filter { $0 % 8 != 0 }.map { views[$0] }
        }
        // Upstream converts points3D.bin into a points3D.ply cache on first load, or trains from the converted
        // arrays when the folder is not writable; the port never writes into the scene and reads the binary
        // directly when the cache is absent (same float32 positions and colour / 255).
        let plyURL = sparse.appendingPathComponent("points3D.ply")
        let (points, colors) = !requirePointCloud ? ([], [])
            : FileManager.default.fileExists(atPath: plyURL.path) ? try readPointsPLY(plyURL)
            : try readPointsBinary(sparse.appendingPathComponent("points3D.bin"))
        let radius = sceneRadius(views)
        var scene = InstantGSScene(views: views, points: points, colors: colors, radius: radius)
        scene.testViews = testViews
        return scene
    }

    /// One view as `load` makes it from its images.bin record (`qvec` w x y z, `tvec`) and its camera (COLMAP model 0
    /// SIMPLE_PINHOLE or 1 PINHOLE, `params` as stored), named after the stem of its stored image name.
    public static func colmapView(imageName: String, imagePath: URL, qvec q: [Double], tvec t: [Double], cameraModel: Int32, width: Int,
                                  height: Int, params: [Double]) -> View {
        let fx = params[0], fy = cameraModel == 0 ? params[0] : params[1]
        let m = qvec2rotmat(q)
        let R = [m[0], m[3], m[6], m[1], m[4], m[7], m[2], m[5], m[8]]  // transpose
        let fovX = 2 * atan(Double(width) / (2 * fx))
        let fovY = 2 * atan(Double(height) / (2 * fy))
        let stem = (imageName as NSString).deletingPathExtension
        let camera = Self.camera(rotation: R, translation: t, fovX: fovX, fovY: fovY, width: width, height: height)
        return View(name: stem, imagePath: imagePath, camera: camera, rotation: R, translation: t, fovX: fovX, fovY: fovY)
    }

    /// packCameraTransforms: world-to-camera from R (passed transposed) and T in double, the round trip
    /// through two inverses, then float32.
    static func camera(rotation R: [Double], translation T: [Double], fovX: Double, fovY: Double,
                       width: Int, height: Int) -> InstantGSCamera {
        var w2c = [Double](repeating: 0, count: 16)
        for row in 0..<3 {
            for col in 0..<3 { w2c[row * 4 + col] = R[col * 3 + row] }
            w2c[row * 4 + 3] = T[row]
        }
        w2c[15] = 1
        let transform = invert4(invert4(w2c))
        var view = [Float](repeating: 0, count: 16)
        for row in 0..<4 {
            for col in 0..<4 { view[row * 4 + col] = Float(transform[col * 4 + row]) }
        }
        var center = [Float](repeating: 0, count: 3)
        var rotation = [Float](repeating: 0, count: 9)
        for row in 0..<3 {
            let second = R[row * 3 + 1] * T[1]
            let c = 0.0 + fmaD(R[row * 3 + 2], T[2], fmaD(R[row * 3 + 0], T[0], second))
            center[row] = Float(-c)
            for col in 0..<3 { rotation[row * 3 + col] = Float(transform[row * 4 + col]) }
        }
        return InstantGSCamera(worldView: view, center: SIMD3(center[0], center[1], center[2]), viewRotation: rotation,
                               tanFovX: Float(tan(fovX / 2)), tanFovY: Float(tan(fovY / 2)),
                               width: width, height: height)
    }

    static func fmaD(_ a: Double, _ b: Double, _ c: Double) -> Double { c.addingProduct(a, b) }

    /// 4×4 inverse in double (Gauss-Jordan with partial pivoting, as LAPACK's getrf/getri up to rounding).
    static func invert4(_ m: [Double]) -> [Double] {
        var a = m
        var inv = [Double](repeating: 0, count: 16)
        for i in 0..<4 { inv[i * 4 + i] = 1 }
        for col in 0..<4 {
            var pivot = col
            for r in (col + 1)..<4 where abs(a[r * 4 + col]) > abs(a[pivot * 4 + col]) { pivot = r }
            if pivot != col {
                for k in 0..<4 {
                    a.swapAt(col * 4 + k, pivot * 4 + k)
                    inv.swapAt(col * 4 + k, pivot * 4 + k)
                }
            }
            let d = a[col * 4 + col]
            for k in 0..<4 {
                a[col * 4 + k] /= d
                inv[col * 4 + k] /= d
            }
            for r in 0..<4 where r != col {
                let f = a[r * 4 + col]
                if f == 0 { continue }
                for k in 0..<4 {
                    a[r * 4 + k] -= f * a[col * 4 + k]
                    inv[r * 4 + k] -= f * inv[col * 4 + k]
                }
            }
        }
        return inv
    }

    /// get_scene_radius: float32 world-to-camera, its inverse's translation, max distance to the mean × 1.1.
    static func sceneRadius(_ views: [View]) -> Float {
        var centers: [[Float]] = []
        for v in views {
            var w2c = [Double](repeating: 0, count: 16)
            for row in 0..<3 {
                for col in 0..<3 { w2c[row * 4 + col] = Double(Float(v.rotation[col * 3 + row])) }
                w2c[row * 4 + 3] = Double(Float(v.translation[row]))
            }
            w2c[15] = 1
            let inv = invert4(w2c)
            centers.append([Float(inv[3]), Float(inv[7]), Float(inv[11])])
        }
        var mean: [Float] = [0, 0, 0]
        for c in centers { for k in 0..<3 { mean[k] += c[k] } }
        for k in 0..<3 { mean[k] /= Float(centers.count) }
        var maxDist: Float = 0
        for c in centers {
            let d = ((c[0] - mean[0]) * (c[0] - mean[0]) + (c[1] - mean[1]) * (c[1] - mean[1])
                     + (c[2] - mean[2]) * (c[2] - mean[2])).squareRoot()
            maxDist = Swift.max(maxDist, d)
        }
        return maxDist * 1.1
    }

    /// points3D.ply (upstream's cache: x y z nx ny nz float, red green blue uchar).
    static func readPointsPLY(_ url: URL) throws -> ([Float], [Float]) {
        let data = try Data(contentsOf: url)
        guard let headerEnd = data.range(of: Data("end_header\n".utf8)) else { throw Error.badFile(url.path) }
        let header = String(decoding: data[..<headerEnd.lowerBound], as: UTF8.self)
        var count = 0
        var props: [(String, String)] = []
        for line in header.split(separator: "\n") {
            let parts = line.split(separator: " ")
            if parts.count == 3, parts[0] == "element", parts[1] == "vertex" { count = Int(parts[2]) ?? 0 }
            if parts.count == 3, parts[0] == "property" { props.append((String(parts[1]), String(parts[2]))) }
        }
        let sizes: [String: Int] = ["float": 4, "uchar": 1, "double": 8, "int": 4]
        var offsets: [String: (Int, String)] = [:]
        var stride = 0
        for (t, n) in props {
            offsets[n] = (stride, t)
            stride += sizes[t] ?? 4
        }
        var points = [Float](repeating: 0, count: count * 3)
        var colors = [Float](repeating: 0, count: count * 3)
        data.withUnsafeBytes { raw in
            let base = headerEnd.upperBound
            for i in 0..<count {
                let row = base + i * stride
                for (k, n) in ["x", "y", "z"].enumerated() {
                    points[i * 3 + k] = raw.loadUnaligned(fromByteOffset: row + offsets[n]!.0, as: Float.self)
                }
                for (k, n) in ["red", "green", "blue"].enumerated() {
                    colors[i * 3 + k] = Float(Double(raw.load(fromByteOffset: row + offsets[n]!.0, as: UInt8.self)) / 255.0)
                }
            }
        }
        return (points, colors)
    }

    /// A point's colour channel as the points3D.bin path reads it (byte / 255 in double, then float32).
    public static func colmapColor(_ byte: UInt8) -> Float { Float(Double(byte) / 255.0) }

    /// points3D.bin (utils/colmap.py read_points3d_binary: id u64, xyz 3×f64, rgb 3×u8, error f64, track length u64,
    /// then (image id, point2D index) i32 pairs), as the no-cache path of dataset_readers.py uses it.
    static func readPointsBinary(_ url: URL) throws -> ([Float], [Float]) {
        var r = Reader(data: try Data(contentsOf: url))
        let count = Int(r.read(UInt64.self))
        var points = [Float](repeating: 0, count: count * 3)
        var colors = [Float](repeating: 0, count: count * 3)
        for i in 0..<count {
            _ = r.read(UInt64.self)
            for k in 0..<3 { points[i * 3 + k] = Float(r.read(Double.self)) }
            for k in 0..<3 { colors[i * 3 + k] = colmapColor(r.read(UInt8.self)) }
            _ = r.read(Double.self)
            let track = Int(r.read(UInt64.self))
            r.offset += track * 8
        }
        return (points, colors)
    }

    // MARK: images

    /// The image as uint8 CHW, decoded without colour conversion (PIL's convert("RGB") of an 8-bit PNG).
    /// The pixel size of an image file (from its header).
    public static func imageSize(_ url: URL) throws -> (width: Int, height: Int) {
        guard let source = CGImageSourceCreateWithURL(url as CFURL, nil),
              let properties = CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as? [CFString: Any],
              let width = properties[kCGImagePropertyPixelWidth] as? Int,
              let height = properties[kCGImagePropertyPixelHeight] as? Int
        else { throw Error.decode(url.path) }
        return (width, height)
    }

    /// image_prefetch.image_shape: the decoded size of a `width` × `height` image for `--resolution` (1, 2, 4, 8
    /// divide the size with Python's round-half-even; another positive value is the width; -1 limits the width to
    /// 1600). Python's float division and int() truncation.
    public static func imageShape(width: Int, height: Int, resolution: Int) -> (width: Int, height: Int) {
        if [1, 2, 4, 8].contains(resolution) {
            let h = (Double(height) / Double(resolution)).rounded(.toNearestOrEven)
            let w = (Double(width) / Double(resolution)).rounded(.toNearestOrEven)
            return (Swift.max(1, Int(w)), Swift.max(1, Int(h)))
        }
        let scale = resolution != -1 ? Double(width) / Double(resolution) : Swift.max(1, Double(width) / 1600)
        return (Int(Double(width) / scale), Swift.max(1, Int(Double(height) / scale)))
    }

    /// A decoded image at `--resolution`: image_loader.cpp's decode, resized with Pillow's bicubic resample when the
    /// shape differs (`pillowResize`).
    public static func loadImageCHW(_ url: URL, resolution: Int) throws -> (bytes: [UInt8], width: Int, height: Int) {
        atResolution(try loadImageCHW(url), resolution: resolution)
    }

    /// A decoded CHW image resized as `loadImageCHW(_:resolution:)` resizes the file's.
    public static func atResolution(_ image: (bytes: [UInt8], width: Int, height: Int), resolution: Int)
        -> (bytes: [UInt8], width: Int, height: Int) {
        let shape = imageShape(width: image.width, height: image.height, resolution: resolution)
        if shape.width == image.width && shape.height == image.height { return image }
        return (pillowResize(image.bytes, width: image.width, height: image.height, toWidth: shape.width,
                             toHeight: shape.height), shape.width, shape.height)
    }

    /// Pillow's resample weights of one axis (image_loader.cpp ResizeWeights): the bicubic filter (a = −0.5) widened
    /// by the downscale factor, normalised and rounded to 22-bit fixed point. Output i sums inputs first[i]...
    static func pillowWeights(inSize: Int, outSize: Int) -> (first: [Int], weights: [[Int32]]) {
        func bicubic(_ v: Double) -> Double {
            let a = -0.5
            let x = Swift.abs(v)
            if x < 1.0 { return ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0 }
            return x < 2.0 ? (((x - 5.0) * x + 8.0) * x - 4.0) * a : 0.0
        }
        let scale = Double(inSize) / Double(outSize)
        let filterScale = Swift.max(scale, 1.0), inverse = 1.0 / filterScale, support = 2.0 * filterScale
        var first = [Int](repeating: 0, count: outSize)
        var weights = [[Int32]](repeating: [], count: outSize)
        for i in 0..<outSize {
            let center = (Double(i) + 0.5) * scale
            let lo = Swift.max(Int(center - support + 0.5), 0)
            let hi = Swift.min(Int(center + support + 0.5), inSize)
            var window = [Double](repeating: 0, count: Swift.max(0, hi - lo))
            var sum = 0.0
            for k in lo..<Swift.max(lo, hi) {
                window[k - lo] = bicubic((Double(k) - center + 0.5) * inverse)
                sum += window[k - lo]
            }
            first[i] = lo
            weights[i] = window.map { w in
                let weight = w / sum * Double(1 << 22)
                return Int32(weight + (weight < 0 ? -0.5 : 0.5))
            }
        }
        return (first, weights)
    }

    /// Pillow's bicubic resize of a CHW uint8 RGB image (upstream's image_loader resizeImage, "the weights and their
    /// rounding are those of Pillow"): the horizontal pass into 8-bit rows, then the vertical pass, each pixel
    /// Σ input · weight + 2^21 shifted right by 22 and clipped to [0, 255].
    public static func pillowResize(_ src: [UInt8], width: Int, height: Int, toWidth ow: Int, toHeight oh: Int) -> [UInt8] {
        let horizontal = pillowWeights(inSize: width, outSize: ow)
        let vertical = pillowWeights(inSize: height, outSize: oh)
        func clip8(_ v: Int32) -> UInt8 { UInt8(Swift.max(0, Swift.min(255, v >> 22))) }
        var rows = [UInt8](repeating: 0, count: 3 * height * ow)
        var out = [UInt8](repeating: 0, count: 3 * oh * ow)
        src.withUnsafeBufferPointer { s in
            rows.withUnsafeMutableBufferPointer { r in
                for c in 0..<3 {
                    for y in 0..<height {
                        let row = s.baseAddress! + (c * height + y) * width
                        for x in 0..<ow {
                            var acc: Int32 = 1 << 21
                            let w = horizontal.weights[x], lo = horizontal.first[x]
                            for k in 0..<w.count { acc &+= Int32(row[lo + k]) &* w[k] }
                            r[(c * height + y) * ow + x] = clip8(acc)
                        }
                    }
                }
            }
        }
        rows.withUnsafeBufferPointer { r in
            out.withUnsafeMutableBufferPointer { o in
                for c in 0..<3 {
                    for y in 0..<oh {
                        let w = vertical.weights[y], lo = vertical.first[y]
                        for x in 0..<ow {
                            var acc: Int32 = 1 << 21
                            for k in 0..<w.count { acc &+= Int32(r[(c * height + lo + k) * ow + x]) &* w[k] }
                            o[(c * oh + y) * ow + x] = clip8(acc)
                        }
                    }
                }
            }
        }
        return out
    }

    public static func loadImageCHW(_ url: URL) throws -> (bytes: [UInt8], width: Int, height: Int) {
        guard let source = CGImageSourceCreateWithURL(url as CFURL, nil),
              let image = CGImageSourceCreateImageAtIndex(source, 0, nil),
              let provider = image.dataProvider, let data = provider.data,
              image.bitsPerComponent == 8
        else { throw Error.decode(url.path) }
        let w = image.width, h = image.height
        let bpp = image.bitsPerPixel / 8
        let rowBytes = image.bytesPerRow
        let ptr = CFDataGetBytePtr(data)!
        var out = [UInt8](repeating: 0, count: 3 * w * h)
        for y in 0..<h {
            for x in 0..<w {
                let p = ptr + y * rowBytes + x * bpp
                for c in 0..<3 { out[(c * h + y) * w + x] = bpp >= 3 ? p[c] : p[0] }
            }
        }
        return (out, w, h)
    }

    /// downscaleImageStack: bytes / 255 → antialiased bilinear resize (align_corners false) → clamp, ×255 + 0.5,
    /// truncate. `fused` replicates PyTorch's CUDA `_upsample_bilinear2d_aa` as nvcc compiles it (contracted weight
    /// spans, FMA accumulation of the horizontal then the vertical pass); otherwise every product is rounded before
    /// it is added (the plain float reading of the code).
    public static func downscale(_ bytes: [UInt8], width: Int, height: Int, toWidth ow: Int, toHeight oh: Int,
                                 fused: Bool = true) -> [UInt8] {
        var out = [UInt8](repeating: 0, count: 3 * ow * oh)
        bytes.withUnsafeBufferPointer { src in
            out.withUnsafeMutableBufferPointer { dst in
                downscale(src.baseAddress!, width: width, height: height, into: dst.baseAddress!, toWidth: ow,
                          toHeight: oh, fused: fused)
            }
        }
        return out
    }

    /// The antialiased bilinear weights of one axis (upsample_bilinear2d_aa's _compute_weights_span and
    /// _compute_weights). `fused` follows nvcc's contraction of the float code: centre = scale·(i + 0.5) feeds
    /// xmin, xsize and xmin − centre through fused multiply-adds (the centre is never rounded on its own); the filter
    /// argument (j + xmin − centre + 0.5)·invscale and 1 − |x| are rounded at each step. This reproduces the
    /// reference run's downscaled images (every target byte of the step-1 draw).
    struct AxisWeights {
        var start: [Int], size: [Int], weights: [Float], stride: Int

        init(inSize: Int, outSize: Int, fused: Bool) {
            let scale = Float(inSize) / Float(outSize)
            let support: Float = scale >= 1 ? (fused ? Float(1.0 * Double(scale)) : 1.0 * scale) : 1.0
            let invscale: Float = scale >= 1 ? (fused ? Float(1.0 / Double(scale)) : 1.0 / scale) : 1.0
            stride = Int(support.rounded(.up)) * 2 + 1
            start = [Int](repeating: 0, count: outSize)
            size = [Int](repeating: 0, count: outSize)
            weights = [Float](repeating: 0, count: outSize * stride)
            for i in 0..<outSize {
                let half = Float(i) + 0.5
                let center = scale * half
                let xmin: Int, xsize: Int, xminMCenter: Float
                if fused {
                    xmin = Swift.max(Int(Float(-support).addingProduct(scale, half) + 0.5), 0)
                    xsize = Swift.min(Int(support.addingProduct(scale, half) + 0.5), inSize) - xmin
                    xminMCenter = Float(xmin).addingProduct(-scale, half)
                } else {
                    xmin = Swift.max(Int(center - support + 0.5), 0)
                    xsize = Swift.min(Int(center + support + 0.5), inSize) - xmin
                    xminMCenter = Float(xmin) - center
                }
                precondition(xsize <= stride)
                var total: Float = 0
                for j in 0..<xsize {
                    var x = (Float(j) + xminMCenter + 0.5) * invscale
                    if x < 0 { x = -x }
                    let v: Float = x < 1 ? 1 - x : 0
                    weights[i * stride + j] = v
                    total += v
                }
                if total != 0 { for j in 0..<xsize { weights[i * stride + j] /= total } }
                start[i] = xmin
                size[i] = xsize
            }
        }
    }

    /// One CHW image into `out` (3 × oh × ow bytes).
    static func downscale(_ bytes: UnsafePointer<UInt8>, width: Int, height: Int, into out: UnsafeMutablePointer<UInt8>,
                          toWidth ow: Int, toHeight oh: Int, fused: Bool) {
        let wx = AxisWeights(inSize: width, outSize: ow, fused: fused)
        let wy = AxisWeights(inSize: height, outSize: oh, fused: fused)
        var rows = [Float](repeating: 0, count: wy.stride)
        for c in 0..<3 {
            let plane = bytes + c * height * width
            for oy in 0..<oh {
                let y0 = wy.start[oy], ny = wy.size[oy], wyo = oy * wy.stride
                for ox in 0..<ow {
                    let x0 = wx.start[ox], nx = wx.size[ox], wxo = ox * wx.stride
                    var acc: Float = 0
                    if fused {
                        // Horizontal pass per row, then vertical, each starting with a product and FMA after.
                        for jy in 0..<ny {
                            let row = plane + (y0 + jy) * width + x0
                            var t: Float = 0
                            for jx in 0..<nx {
                                let v = Float(row[jx]) / 255.0
                                t = jx == 0 ? v * wx.weights[wxo] : t.addingProduct(v, wx.weights[wxo + jx])
                            }
                            rows[jy] = t
                        }
                        for jy in 0..<ny {
                            acc = jy == 0 ? rows[0] * wy.weights[wyo] : acc.addingProduct(rows[jy], wy.weights[wyo + jy])
                        }
                    } else {
                        for jy in 0..<ny {
                            let row = plane + (y0 + jy) * width + x0
                            var t: Float = 0
                            for jx in 0..<nx {
                                let p = wx.weights[wxo + jx] * (Float(row[jx]) / 255.0)
                                t += p
                            }
                            let q = wy.weights[wyo + jy] * t
                            acc += q
                        }
                    }
                    let v = Swift.min(Swift.max(acc, 0), 1) * 255 + 0.5
                    out[(c * oh + oy) * ow + ox] = UInt8(Swift.min(255, Int(v)))
                }
            }
        }
    }

    /// low_size: max(1, nearbyint(size / scale)), nearbyint rounding half to even.
    public static func lowSize(_ size: Int, scale: Double) -> Int {
        Swift.max(1, Int((Double(size) / scale).rounded(.toNearestOrEven)))
    }
}

extension InstantGSScene {
    /// A scene of training `views` (and held-out `testViews`) with `points` / `colors` ([N, 3], colours in [0, 1]) and
    /// the radius `load` computes from the training views.
    public init(views: [View], points: [Float], colors: [Float], testViews: [View] = []) {
        self.init(views: views, points: points, colors: colors, radius: Self.sceneRadius(views))
        self.testViews = testViews
    }
}
