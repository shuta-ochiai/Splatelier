// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors
//
// `floater-eval <dataset.valset> <outDir> [label=]<model.ply>...`: how much of each trained model floats in the
// air in front of the surfaces the capture measured, on the views train-capture held out (EVAL_SPLIT=<run>.split.json;
// else EVAL_HOLDOUT, default 8, as in training). Held-out PSNR and the mesh metrics barely see floaters, so this
// compares the model's own compositing with the view's MVS depth (the geometry stage is redone from the valset, so all
// models of one call are measured against the same depth maps):
//
//   test depth D   the view's MVS depth map, eroded: each map pixel takes the nearest valid depth of its 5×5
//                  neighbourhood (and none with fewer than half of it valid), so a silhouette's misplacement by a
//                  pixel or two and the depth step behind an object do not count; render pixels look up the map
//                  pixel under their centre.
//   splat depth t  where a Gaussian's density peaks along the pixel's ray (t = rᵀΣ⁻¹μ / rᵀΣ⁻¹r in the camera
//                  frame, within 3 of its largest σ of its centre's depth): a surface-aligned splat seen at a grazing
//                  angle sits on its plane, where its centre's depth would not.
//   floating α     the share of the pixel's colour from foreground Gaussians with D − t ≥ margin(D), the
//                  composite's own weights (Σ T·α over them; the sum over a prefix of the depth order is 1 − T);
//                  margin(D) = max(2 cm, 3 % of D) (FLOATER_MARGIN=<abs m>,<rel>), a few times the MVS maps'
//                  disagreement with the meshes (the meshes' MVS agreement is reported within 1 %).
//   near / far     split at max(30 cm, 25 % of D) in front of D (FLOATER_BAND=<abs m>,<rel>): near is the haze
//                  around objects, far the stray splats in mid-air or before the camera.
// Reported per model and renderer profile over the pixels with a test depth: mean floating α (near / far), the
// share of pixels whose floating α exceeds 0.1 and 0.3, the share of pixels with a test depth, and raw PSNR of the
// full composite (background rows included) against the photo. Per model: free-space Gaussians, those whose centre
// lies in front of the test depth (by the margin) in at least 3 views and in at least half of the views where it
// projects onto a test depth (all views with an MVS map, training ones included; opacity ≥ 0.1).
//
// Renderer profiles (the same Gaussians composited with each renderer's conventions):
//   splatelier  Splatelier's renderer, as the app's earlier trainer used it (gs_math.slang, rasterize.slang): 2D dilation 0.3 px², no opacity
//               compensation, near 0.01, alpha cut below 4/255, clamp 0.99, frustum clamp gsplat's.
//   instantgs   InstantGS's rasterizer (igs_forward.metal): 2D filter 0.1 px² with the opacity compensation
//               √(det Σ / det Σ_filtered), near 0.2 or the near plane the PLY header records (the app variant
//               trains with 0.01), alpha cut below 1/256, clamp 255/256, frustum clamp 1.3 tan(fov).
//   viewer      the app's viewer (MetalSplatter SplatProcessing.metal): near 0.05, splats drawn to 3σ, no clamp,
//               splats whose centre lies outside 1.2× the frame dropped. 2D filter, compensation and alpha cut are
//               the ones an InstantGS PLY records (SplatViewerFileFilter), else dilation 0.3 px² without either.
// A model's training profile is instantgs when its PLY header carries InstantGS's comment, else splatelier. A model
// trained with a near plane below the viewer's also gets instantgs-near0.05 (its training profile at near 0.05).
// All profiles stop a pixel at transmittance 1e-4 and composite over black (the background rows of a PLY with a
// background sidecar are drawn, but never count as floating).
//
// Image sheets (FLOATER_SHEETS=<n>, default 3): for the n held-out views with the most floating α (largest over the
// models, training profile), rows = models, columns = photo | render and overlay with the training profile | render
// and overlay with the viewer profile. Overlay: the render in grey, red = near floating α, yellow = far floating α
// (full colour at 0.5), blue tint = no test depth. FLOATER_SHEET_SCALE (default 0.5) scales the panels.
// FLOATER_SCALE (default 1) scales the render relative to the frames. Writes <outDir>/floaters.json.

import CoreGraphics
import CoreText
import Foundation
import ImageIO
import MLX
import MLXFast
import simd
import Trainer
import Capture
import UniformTypeIdentifiers

/// A renderer's compositing conventions (see the file comment).
struct FloaterProfile: Codable {
    var name: String
    var filter: Float
    var compensate: Bool
    var near: Float
    var alphaMin: Float
    var alphaMax: Float
    /// Largest Mahalanobis distance drawn (radius of the binned box and, for the viewer, the fragment bound).
    var extent: Float
    /// Fragments beyond `extent` dropped (the viewer's quad); else only the alpha cut applies.
    var boundedFragments: Bool
    /// Frustum clamp of the EWA Jacobian: 1.3 tan(fov) (3DGS, InstantGS, MetalSplatter) or gsplat's.
    var symmetricClamp: Bool
    /// MetalSplatter's cull of splats whose projected centre lies outside 1.2× the frame.
    var centreCull: Bool
    /// The size gate of `alphaMin` as a fraction of the image width (an earlier InstantGS app variant's, from the
    /// PLY comment): splats whose projected major-axis standard deviation is at most this
    /// times the render width keep 1/256. nil: every splat takes `alphaMin`.
    var cutMinSigmaOfWidth: Float? = nil

    static let splatelier = FloaterProfile(name: "splatelier", filter: 0.3, compensate: false, near: 0.01,
                                           alphaMin: 4.0 / 255, alphaMax: 0.99, extent: 3.33, boundedFragments: false,
                                           symmetricClamp: false, centreCull: false)
    static func instantGS(near: Float) -> FloaterProfile {
        FloaterProfile(name: "instantgs", filter: 0.1, compensate: true, near: near, alphaMin: 1.0 / 256,
                       alphaMax: 255.0 / 256, extent: 3.33, boundedFragments: false, symmetricClamp: true,
                       centreCull: false)
    }
    /// The app's viewer on a model with this training profile.
    static func viewer(for training: FloaterProfile) -> FloaterProfile {
        var p = FloaterProfile(name: "viewer", filter: 0.3, compensate: false, near: 0.05, alphaMin: 0,
                               alphaMax: 1, extent: 3, boundedFragments: true, symmetricClamp: true,
                               centreCull: true)
        guard training.name == "instantgs" else { return p }
        p.filter = training.filter
        p.compensate = training.compensate
        // The viewer has one cut for all splats: with a size gate in the PLY, the one of the splats below the gate.
        p.alphaMin = training.cutMinSigmaOfWidth == nil ? training.alphaMin : Swift.min(training.alphaMin, 1.0 / 256)
        return p
    }
}

/// The floater test's thresholds (see the file comment).
struct FloaterThresholds: Codable {
    var marginAbs: Float = 0.02, marginRel: Float = 0.03
    var bandAbs: Float = 0.30, bandRel: Float = 0.25
    var minFreeViews = 3
    var minOpacity: Float = 0.1

    func margin(_ d: Float) -> Float { Swift.max(marginAbs, marginRel * d) }
}

enum FloaterKernels {
    static let header = """
        constant float kC0 = 0.28209479177387814f;
        constant float kC1 = 0.4886025119029199f;
        constant float kC2[5] = {1.0925484305920792f, -1.0925484305920792f, 0.31539156525252005f,
            -1.0925484305920792f, 0.5462742152960396f};
        constant float kC3[7] = {-0.5900435899266435f, 2.890611442640554f, -0.4570457994644658f,
            0.3731763325901154f, -0.4570457994644658f, 1.445305721320277f, -0.5900435899266435f};
        """

    /// One thread per Gaussian: the profile's projection, conic, opacity, radius and colour, and the camera-frame
    /// inverse covariance for the splat depth. rec[i] = (conic a, b, c, opacity, r, g, b, A00, A01, A02, A11, A12,
    /// A22, b0, b1, b2, z lo, z hi, foreground, alpha cut).
    static let preprocess = MLXFast.metalKernel(
        name: "floater_preprocess",
        inputNames: ["means", "quats", "log_scales", "logit_opacities", "sh0", "shn", "cam", "prof", "counts"],
        outputNames: ["means2d", "radii", "depths", "rec"],
        source: """
            uint i = thread_position_in_grid.x;
            int n = counts[0], rest_bands = counts[1], degree = counts[2], fg = counts[3];
            if (i >= uint(n)) return;
            means2d[2 * i] = 0.0f; means2d[2 * i + 1] = 0.0f;
            radii[2 * i] = 0; radii[2 * i + 1] = 0;
            depths[i] = 0.0f;
            for (int k = 0; k < 20; ++k) rec[20 * i + k] = 0.0f;
            const float filt = prof[0], near = prof[2], alpha_min = prof[3], extent = prof[5];
            const bool compensate = prof[1] > 0.5f, symmetric = prof[6] > 0.5f, centre_cull = prof[7] > 0.5f;
            const float fx = cam[16], fy = cam[17], cx = cam[18], cy = cam[19], W = cam[20], H = cam[21];
            const float3 mw = float3(means[3 * i], means[3 * i + 1], means[3 * i + 2]);
            float3 m;
            m.x = cam[0] * mw.x + cam[1] * mw.y + cam[2] * mw.z + cam[3];
            m.y = cam[4] * mw.x + cam[5] * mw.y + cam[6] * mw.z + cam[7];
            m.z = cam[8] * mw.x + cam[9] * mw.y + cam[10] * mw.z + cam[11];
            if (!(m.z > near) || !(m.z < 1e10f)) return;
            // Rotation (w, x, y, z) and scales; M = R_cam · R_q · S.
            float qw = quats[4 * i], qx = quats[4 * i + 1], qy = quats[4 * i + 2], qz = quats[4 * i + 3];
            const float qn = rsqrt(max(qw * qw + qx * qx + qy * qy + qz * qz, 1e-30f));
            qw *= qn; qx *= qn; qy *= qn; qz *= qn;
            float Rq[9] = {1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qw * qz), 2 * (qx * qz + qw * qy),
                           2 * (qx * qy + qw * qz), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qw * qx),
                           2 * (qx * qz - qw * qy), 2 * (qy * qz + qw * qx), 1 - 2 * (qx * qx + qy * qy)};
            const float3 s = float3(exp(log_scales[3 * i]), exp(log_scales[3 * i + 1]), exp(log_scales[3 * i + 2]));
            float Mc[9];   // R_cam · R_q (columns = the Gaussian's axes in the camera frame)
            for (int r = 0; r < 3; ++r)
                for (int c = 0; c < 3; ++c)
                    Mc[3 * r + c] = cam[4 * r] * Rq[c] + cam[4 * r + 1] * Rq[3 + c] + cam[4 * r + 2] * Rq[6 + c];
            float S[6], A[6];   // Σ_cam and Σ_cam⁻¹ (00, 01, 02, 11, 12, 22)
            const float3 s2 = s * s;
            const float3 is2 = 1.0f / max(s2, float3(1e-30f));
            int idx = 0;
            for (int r = 0; r < 3; ++r)
                for (int c = r; c < 3; ++c) {
                    S[idx] = Mc[3 * r] * Mc[3 * c] * s2.x + Mc[3 * r + 1] * Mc[3 * c + 1] * s2.y
                        + Mc[3 * r + 2] * Mc[3 * c + 2] * s2.z;
                    A[idx] = Mc[3 * r] * Mc[3 * c] * is2.x + Mc[3 * r + 1] * Mc[3 * c + 1] * is2.y
                        + Mc[3 * r + 2] * Mc[3 * c + 2] * is2.z;
                    ++idx;
                }
            // EWA projection with the profile's frustum clamp.
            const float rz = 1.0f / m.z, rz2 = rz * rz;
            const float tanx = 0.5f * W / fx, tany = 0.5f * H / fy;
            float limxp, limxn, limyp, limyn;
            if (symmetric) { limxp = limxn = 1.3f * tanx; limyp = limyn = 1.3f * tany; }
            else {
                limxp = (W - cx) / fx + 0.3f * tanx; limxn = cx / fx + 0.3f * tanx;
                limyp = (H - cy) / fy + 0.3f * tany; limyn = cy / fy + 0.3f * tany;
            }
            const float tx = m.z * min(limxp, max(-limxn, m.x * rz));
            const float ty = m.z * min(limyp, max(-limyn, m.y * rz));
            const float j00 = fx * rz, j02 = -fx * tx * rz2, j11 = fy * rz, j12 = -fy * ty * rz2;
            const float t00 = j00 * S[0] + j02 * S[2], t01 = j00 * S[1] + j02 * S[4], t02 = j00 * S[2] + j02 * S[5];
            const float t11 = j11 * S[3] + j12 * S[4], t12 = j11 * S[4] + j12 * S[5];
            const float c00 = t00 * j00 + t02 * j02, c01 = t01 * j11 + t02 * j12;
            const float c11 = t11 * j11 + t12 * j12;
            const float det0 = max(1e-6f, c00 * c11 - c01 * c01);
            const float a = c00 + filt, b = c01, c = c11 + filt;
            const float det = a * c - b * b;
            if (!(det > 0.0f)) return;
            float opac = 1.0f / (1.0f + exp(-logit_opacities[i]));
            if (compensate) opac *= sqrt(det0 / det);
            const float px = fx * m.x * rz + cx, py = fy * m.y * rz + cy;
            if (centre_cull && (abs(px - 0.5f * W) > 0.6f * W || abs(py - 0.5f * H) > 0.6f * H)) return;
            // The size-gated cut: a splat whose major-axis standard deviation is at most prof[8] pixels keeps 1/256.
            float amin = alpha_min;
            if (prof[8] > 0.0f && alpha_min > 0.0f) {
                const float major = 0.5f * (a + c) + sqrt(0.25f * (a - c) * (a - c) + b * b);
                if (!(major > prof[8] * prof[8])) amin = 1.0f / 256.0f;
            }
            float e = extent;
            if (amin > 0.0f) {
                if (opac < amin) return;
                e = min(extent, sqrt(2.0f * log(opac / amin)));
            }
            int rx = int(ceil(e * sqrt(max(0.0f, a)))), ry = int(ceil(e * sqrt(max(0.0f, c))));
            const float maxr = 4.0f * max(W, H);
            if (float(rx) > maxr || float(ry) > maxr) return;
            means2d[2 * i] = px; means2d[2 * i + 1] = py;
            radii[2 * i] = rx; radii[2 * i + 1] = ry;
            depths[i] = m.z;
            // Colour: SH of the view direction, + 0.5, clamped at 0.
            float3 d = mw - float3(cam[22], cam[23], cam[24]);
            d *= rsqrt(max(dot(d, d), 1e-24f));
            const float x = d.x, y = d.y, z = d.z;
            float3 col = kC0 * float3(sh0[3 * i], sh0[3 * i + 1], sh0[3 * i + 2]);
            #define SHN(k) float3(shn[(i * rest_bands + (k)) * 3], shn[(i * rest_bands + (k)) * 3 + 1], \\
                shn[(i * rest_bands + (k)) * 3 + 2])
            if (degree >= 1 && rest_bands >= 3)
                col += -kC1 * y * SHN(0) + kC1 * z * SHN(1) - kC1 * x * SHN(2);
            if (degree >= 2 && rest_bands >= 8) {
                const float xx = x * x, yy = y * y, zz = z * z;
                col += kC2[0] * x * y * SHN(3) + kC2[1] * y * z * SHN(4) + kC2[2] * (2 * zz - xx - yy) * SHN(5)
                    + kC2[3] * x * z * SHN(6) + kC2[4] * (xx - yy) * SHN(7);
            }
            if (degree >= 3 && rest_bands >= 15) {
                const float xx = x * x, yy = y * y, zz = z * z;
                col += kC3[0] * y * (3 * xx - yy) * SHN(8) + kC3[1] * x * y * z * SHN(9)
                    + kC3[2] * y * (4 * zz - xx - yy) * SHN(10) + kC3[3] * z * (2 * zz - 3 * xx - 3 * yy) * SHN(11)
                    + kC3[4] * x * (4 * zz - xx - yy) * SHN(12) + kC3[5] * z * (xx - yy) * SHN(13)
                    + kC3[6] * x * (xx - 3 * yy) * SHN(14);
            }
            #undef SHN
            col = max(col + 0.5f, float3(0.0f));
            const float inv_det = 1.0f / det;
            device float* o = rec + 20 * i;
            o[0] = c * inv_det; o[1] = -b * inv_det; o[2] = a * inv_det; o[3] = opac;
            o[4] = col.x; o[5] = col.y; o[6] = col.z;
            for (int k = 0; k < 6; ++k) o[7 + k] = A[k];
            o[13] = A[0] * m.x + A[1] * m.y + A[2] * m.z;
            o[14] = A[1] * m.x + A[3] * m.y + A[4] * m.z;
            o[15] = A[2] * m.x + A[4] * m.y + A[5] * m.z;
            const float smax = max(s.x, max(s.y, s.z));
            o[16] = m.z - 3.0f * smax; o[17] = m.z + 3.0f * smax;
            o[18] = int(i) < fg ? 1.0f : 0.0f;
            o[19] = amin;
            """,
        header: header)

    /// One thread per pixel: the composite with the profile's alpha, and the floating weights against the pixel's
    /// test depth (0: none).
    static let raster = MLXFast.metalKernel(
        name: "floater_raster",
        inputNames: ["means2d", "rec", "flatten_ids", "tile_offsets", "dtest", "fp", "ip"],
        outputNames: ["color", "alpha", "fnear", "ffar", "edepth", "fgalpha"],
        source: """
            uint2 p = thread_position_in_grid.xy;
            int W = ip[0], H = ip[1], tiles_x = ip[2], tile = ip[3];
            if (p.x >= uint(W) || p.y >= uint(H)) return;
            const float fx = fp[0], fy = fp[1], cx = fp[2], cy = fp[3];
            const float alpha_max = fp[5], max_power = fp[6];   // fp[4]: the profile cut (each splat's in rec[19])
            const float m_abs = fp[7], m_rel = fp[8], b_abs = fp[9], b_rel = fp[10];
            const int t = int(p.y) / tile * tiles_x + int(p.x) / tile;
            const int start = tile_offsets[t], end = tile_offsets[t + 1];
            const float px = float(p.x) + 0.5f, py = float(p.y) + 0.5f;
            const float3 ray = float3((px - cx) / fx, (py - cy) / fy, 1.0f);
            const int pix = int(p.y) * W + int(p.x);
            const float D = dtest[pix];
            const float margin = max(m_abs, m_rel * D), band = max(b_abs, b_rel * D);
            float T = 1.0f, near = 0.0f, far = 0.0f, wd = 0.0f, ws = 0.0f;
            float3 acc = float3(0.0f);
            for (int k = start; k < end; ++k) {
                const int g = flatten_ids[k];
                const float dx = px - means2d[2 * g], dy = py - means2d[2 * g + 1];
                const device float* r = rec + 20 * g;
                const float power = 0.5f * (r[0] * dx * dx + r[2] * dy * dy) + r[1] * dx * dy;
                if (power < 0.0f || power > max_power) continue;
                const float alpha = min(alpha_max, r[3] * exp(-power));
                if (alpha < r[19] || alpha <= 0.0f) continue;
                const float next_T = T * (1.0f - alpha);
                if (next_T < 1e-4f) break;
                const float w = T * alpha;
                acc += w * float3(r[4], r[5], r[6]);
                if (r[18] > 0.5f) {
                    const float num = ray.x * r[13] + ray.y * r[14] + ray.z * r[15];
                    const float den = r[7] * ray.x * ray.x + r[10] * ray.y * ray.y + r[12] * ray.z * ray.z
                        + 2.0f * (r[8] * ray.x * ray.y + r[9] * ray.x * ray.z + r[11] * ray.y * ray.z);
                    float ts = den > 0.0f ? num / den : 0.5f * (r[16] + r[17]);
                    ts = clamp(ts, r[16], r[17]);
                    wd += w * ts; ws += w;
                    if (D > 0.0f) {
                        const float gap = D - ts;
                        if (gap >= band) far += w;
                        else if (gap >= margin) near += w;
                    }
                }
                T = next_T;
            }
            color[3 * pix] = acc.x; color[3 * pix + 1] = acc.y; color[3 * pix + 2] = acc.z;
            alpha[pix] = 1.0f - T;
            fnear[pix] = near; ffar[pix] = far;
            edepth[pix] = ws > 0.0f ? wd / ws : 0.0f;
            fgalpha[pix] = ws;
            """)
}

/// A model under evaluation: every row of its PLY (the background rows last) and its training profile.
struct FloaterModel {
    let label: String
    let model: GaussianModel
    let foregroundCount: Int
    let training: FloaterProfile
    /// The cameras of the run that trained the model (`<model>.cams.json` beside the PLY, MESH_CAMERAS_OUT), if any:
    /// poses differ between runs (up to a few pixels on some captures), so a model is rendered from its own poses.
    var cameras: [MeshCamera]? = nil
}

/// One render of a model with a profile.
struct FloaterRender {
    let color: MLXArray      // [H, W, 3], clipped to [0, 1]
    let near: [Float]
    let far: [Float]
    /// Foreground alpha (1 − T over every row drawn) and the foreground's weighted mean splat depth.
    let alpha: [Float]
    let depth: [Float]
    /// The foreground rows' own alpha (Σ T·α over them; the background rows lie behind them all).
    var fgAlpha: [Float] = []
}

enum FloaterEvaluation {
    static func loadModel(_ spec: String) throws -> FloaterModel {
        let parts = spec.split(separator: "=", maxSplits: 1).map(String.init)
        let url = URL(fileURLWithPath: parts.count == 2 ? parts[1] : parts[0])
        let label = parts.count == 2 ? parts[0] : url.deletingPathExtension().lastPathComponent
        let model = try PLYReader.readTrainedGaussianPLY(url: url)
        var background = 0
        if let count = try? PLYWriter.readBackgroundSidecar(siblingOf: url) {
            background = Swift.min(Swift.max(0, count), model.count)
        }
        // The training profile from the PLY header (InstantGSRendererConventions' comment and its near plane).
        let data = try Data(contentsOf: url)
        let headerEnd = data.range(of: Data("end_header\n".utf8))?.lowerBound ?? data.startIndex
        let header = String(decoding: data[data.startIndex..<headerEnd], as: UTF8.self)
        var training = FloaterProfile.splatelier
        if let line = header.split(separator: "\n").first(where: { $0.contains("trained by InstantGS") }) {
            var near = InstantGSRendererConventions.nearPlane
            if let r = line.range(of: "near ") {
                let rest = line[r.upperBound...]
                near = Float(rest.prefix { "0123456789.e-".contains($0) }) ?? near
            }
            training = .instantGS(near: near)
            if let cut = InstantGSRendererConventions.alphaCut(fromComment: line) { training.alphaMin = cut }
            if let gate = InstantGSRendererConventions.alphaCutMinSigma(fromComment: line) {
                training.cutMinSigmaOfWidth = gate.sigma / Float(gate.width)
            }
        }
        var m = FloaterModel(label: label, model: model, foregroundCount: model.count - background, training: training)
        let camsURL = url.deletingPathExtension().appendingPathExtension("cams.json")
        if ProcessInfo.processInfo.environment["FLOATER_OWN_POSES"] != "0",
           let data = try? Data(contentsOf: camsURL) {
            m.cameras = try JSONDecoder().decode([MeshCamera].self, from: data)
        }
        return m
    }

    /// The model's own camera for a held-out frame: by timestamp, or else (older camera files) the nearest pose when it
    /// is unambiguous (within 5 cm and 2°, and the next nearest at least twice as far). nil: none matched.
    static func ownCamera(_ m: FloaterModel, frame f: CapturedFrame) -> MeshCamera? {
        guard let cams = m.cameras else { return nil }
        if let c = cams.first(where: { $0.timestamp.map { abs($0 - f.timestamp) < 1e-4 } ?? false }) { return c }
        func pose(_ v: [Float]) -> (r: simd_float3x3, c: SIMD3<Float>) {
            let r = simd_float3x3(rows: [SIMD3(v[0], v[1], v[2]), SIMD3(v[4], v[5], v[6]), SIMD3(v[8], v[9], v[10])])
            return (r, -(r.transpose * SIMD3(v[3], v[7], v[11])))
        }
        let ref = pose(f.viewmat)
        // `score` ranks the cameras: a degree counts as much as a centimetre.
        struct Candidate { var camera: MeshCamera; var metres: Float; var degrees: Float; var score: Float }
        var candidates: [Candidate] = []
        for c in cams where c.timestamp == nil {
            let p = pose(c.viewmat)
            let q: simd_float3x3 = p.r * ref.r.transpose
            let trace: Float = q[0][0] + q[1][1] + q[2][2]
            let halved: Float = (trace - 1) / 2
            let cosA: Float = Swift.max(-1, Swift.min(1, halved))
            let radians: Float = acos(cosA)
            let degrees: Float = radians * 180 / Float.pi
            let metres: Float = simd_length(p.c - ref.c)
            candidates.append(Candidate(camera: c, metres: metres, degrees: degrees, score: metres + 0.01 * degrees))
        }
        candidates.sort { $0.score < $1.score }
        guard let best = candidates.first, best.metres < 0.05, best.degrees < 2 else { return nil }
        if candidates.count > 1, candidates[1].score < 2 * best.score { return nil }
        return best.camera
    }

    /// The map's test depth: the nearest valid depth of each pixel's 5×5 neighbourhood, 0 where under half of it is
    /// valid or the pixel itself has none.
    static func erode(_ map: CostVolumeMVS.DepthView) -> [Float] {
        let w = map.width, h = map.height
        var out = [Float](repeating: 0, count: w * h)
        for y in 0..<h {
            for x in 0..<w where map.depth[y * w + x] > 0 {
                var best = Float.infinity, valid = 0, total = 0
                for dy in -2...2 {
                    let yy = y + dy
                    guard yy >= 0, yy < h else { continue }
                    for dx in -2...2 {
                        let xx = x + dx
                        guard xx >= 0, xx < w else { continue }
                        total += 1
                        let d = map.depth[yy * w + xx]
                        if d > 0 { valid += 1; best = Swift.min(best, d) }
                    }
                }
                if 2 * valid >= total { out[y * w + x] = best }
            }
        }
        return out
    }

    /// The test depth at every render pixel (the map pixel under its centre).
    static func testDepth(eroded: [Float], map: CostVolumeMVS.DepthView, width: Int, height: Int,
                          intrinsics k: Intrinsics) -> [Float] {
        var out = [Float](repeating: 0, count: width * height)
        let m = map.intrinsics
        for y in 0..<height {
            let v = Int(((Float(y) + 0.5 - k.cy) / k.fy * m.fy + m.cy).rounded(.down))
            guard v >= 0, v < map.height else { continue }
            for x in 0..<width {
                let u = Int(((Float(x) + 0.5 - k.cx) / k.fx * m.fx + m.cx).rounded(.down))
                guard u >= 0, u < map.width else { continue }
                out[y * width + x] = eroded[v * map.width + u]
            }
        }
        return out
    }

    static func render(_ m: FloaterModel, profile: FloaterProfile, viewmat: [Float], intrinsics k: Intrinsics,
                       width: Int, height: Int, testDepth: [Float], thresholds: FloaterThresholds,
                       tileSize: Int = 16) -> FloaterRender {
        let model = m.model
        let n = model.count
        let vm = viewmat
        // campos = −Rᵀ t
        let campos = (0..<3).map { c in -(vm[c] * vm[3] + vm[4 + c] * vm[7] + vm[8 + c] * vm[11]) }
        let cam = MLXArray(Array(vm.prefix(12)) + [0, 0, 0, 1]
                           + [k.fx, k.fy, k.cx, k.cy, Float(width), Float(height)] + campos + [0, 0, 0, 0, 0, 0, 0])
        let prof = MLXArray([profile.filter, profile.compensate ? 1 : 0, profile.near, profile.alphaMin,
                             profile.alphaMax, profile.extent, profile.symmetricClamp ? 1 : 0,
                             profile.centreCull ? 1 : 0, (profile.cutMinSigmaOfWidth ?? 0) * Float(width)] as [Float])
        let restBands = model.shN.shape[1]
        let degree = restBands >= 15 ? 3 : restBands >= 8 ? 2 : restBands >= 3 ? 1 : 0
        let counts = MLXArray([Int32(n), Int32(restBands), Int32(degree), Int32(m.foregroundCount)])
        let out = FloaterKernels.preprocess(
            [model.means.reshaped([n * 3]), model.quats.reshaped([n * 4]), model.logScales.reshaped([n * 3]),
             model.logitOpacities.reshaped([n]), model.sh0.reshaped([n * 3]), model.shN.reshaped([n * restBands * 3]),
             cam, prof, counts],
            grid: ((n + 255) / 256 * 256, 1, 1), threadGroup: (256, 1, 1),
            outputShapes: [[n * 2], [n * 2], [n], [n * 20]], outputDTypes: [.float32, .int32, .float32, .float32])
        let means2d = out[0].reshaped([n, 2]), radii = out[1].reshaped([n, 2]), depths = out[2]
        let bin = TileBinning.bin(means2d: means2d, radii: radii, depths: depths, imageWidth: width,
                                  imageHeight: height, tileSize: tileSize)
        let pixels = width * height
        guard bin.flattenIds.shape[0] > 0 else {
            let zero = [Float](repeating: 0, count: pixels)
            return FloaterRender(color: MLXArray.zeros([height, width, 3]), near: zero, far: zero, alpha: zero,
                                 depth: zero, fgAlpha: zero)
        }
        let maxPower = profile.boundedFragments ? 0.5 * profile.extent * profile.extent : Float.greatestFiniteMagnitude
        let fp = MLXArray([k.fx, k.fy, k.cx, k.cy, profile.alphaMin, profile.alphaMax, maxPower,
                           thresholds.marginAbs, thresholds.marginRel, thresholds.bandAbs, thresholds.bandRel] as [Float])
        let ip = MLXArray([Int32(width), Int32(height), Int32(bin.numTilesX), Int32(tileSize)])
        let r = FloaterKernels.raster(
            [out[0], out[3], bin.flattenIds, bin.tileOffsets, MLXArray(testDepth), fp, ip],
            grid: ((width + 15) / 16 * 16, (height + 15) / 16 * 16, 1), threadGroup: (16, 16, 1),
            outputShapes: [[pixels * 3], [pixels], [pixels], [pixels], [pixels], [pixels]],
            outputDTypes: [.float32, .float32, .float32, .float32, .float32, .float32])
        let color = MLX.clip(r[0].reshaped([height, width, 3]), min: 0, max: 1)
        eval(color, r[1], r[2], r[3], r[4], r[5])
        return FloaterRender(color: color, near: r[2].asArray(Float.self), far: r[3].asArray(Float.self),
                             alpha: r[1].asArray(Float.self), depth: r[4].asArray(Float.self),
                             fgAlpha: r[5].asArray(Float.self))
    }

    /// Free-space Gaussians of `m` (see the file comment) over `maps` (each with its eroded test depth).
    static func freeSpace(_ m: FloaterModel, maps: [(map: CostVolumeMVS.DepthView, eroded: MLXArray)],
                          thresholds: FloaterThresholds) -> (count: Int, considered: Int, opacityShare: Double) {
        let n = m.foregroundCount
        guard n > 0 else { return (0, 0, 0) }
        let means = m.model.means[0..<n]
        let opac = MLX.sigmoid(m.model.logitOpacities[0..<n])
        var obs = MLXArray.zeros([n], dtype: .int32), free = MLXArray.zeros([n], dtype: .int32)
        for (j, item) in maps.enumerated() {
            let vm = item.map.viewmat, k = item.map.intrinsics
            let R = MLXArray([vm[0], vm[4], vm[8], vm[1], vm[5], vm[9], vm[2], vm[6], vm[10]], [3, 3])   // Rᵀ
            let c = MLX.matmul(means, R) + MLXArray([vm[3], vm[7], vm[11]])
            let z = c[0..., 2]
            let zs = MLX.maximum(z, MLXArray(Float(1e-6)))
            let u = MLX.floor(c[0..., 0] / zs * k.fx + k.cx), v = MLX.floor(c[0..., 1] / zs * k.fy + k.cy)
            let inside = (z .> 0.05) .&& (u .>= 0) .&& (v .>= 0) .&& (u .< Float(item.map.width))
                .&& (v .< Float(item.map.height))
            let idx = MLX.which(inside, v * Float(item.map.width) + u, MLXArray(Float(0))).asType(.int32)
            let d = MLX.which(inside, item.eroded.take(idx), MLXArray(Float(0)))
            let valid = d .> 0
            let margin = MLX.maximum(MLXArray(thresholds.marginAbs), thresholds.marginRel * d)
            obs = obs + valid.asType(.int32)
            free = free + (valid .&& (z .< d - margin)).asType(.int32)
            if j % 16 == 15 { eval(obs, free) }
        }
        let considered = opac .>= thresholds.minOpacity
        let floating = considered .&& (free .>= Int32(thresholds.minFreeViews)) .&& (2 * free .>= obs)
        let count = floating.asType(.int32).sum().item(Int32.self)
        let total = considered.asType(.int32).sum().item(Int32.self)
        let share = (MLX.which(floating, opac, MLXArray(Float(0))).sum()
                     / MLX.maximum(MLX.which(considered, opac, MLXArray(Float(0))).sum(), MLXArray(Float(1e-12))))
            .item(Float.self)
        return (Int(count), Int(total), Double(share))
    }
}

/// Per model and profile, the sums over the views.
struct FloaterStats: Codable {
    var model: String
    var profile: String
    var views = 0
    var validPixels = 0
    var pixels = 0
    var sumNear = 0.0
    var sumFar = 0.0
    var over01 = 0
    var over03 = 0
    var psnr: [Double] = []
    /// Per view: SSIM of the render against the photo (11×11 Gaussian window, mean over the frame).
    var ssim: [Double] = []
    /// Per view: mean floating α over its valid pixels.
    var perView: [Double] = []
    /// Over every pixel: the foreground's transmittance (1 − its own alpha) summed, and the pixels where it exceeds 0.05.
    var sumForegroundT = 0.0
    var foregroundTOver005 = 0
    var meanForegroundT: Double { sumForegroundT / Double(Swift.max(1, pixels)) }
    var shareForegroundT005: Double { Double(foregroundTOver005) / Double(Swift.max(1, pixels)) }

    var meanFloat: Double { (sumNear + sumFar) / Double(Swift.max(1, validPixels)) }
    var meanNear: Double { sumNear / Double(Swift.max(1, validPixels)) }
    var meanFar: Double { sumFar / Double(Swift.max(1, validPixels)) }
    var share01: Double { Double(over01) / Double(Swift.max(1, validPixels)) }
    var share03: Double { Double(over03) / Double(Swift.max(1, validPixels)) }
    var coverage: Double { Double(validPixels) / Double(Swift.max(1, pixels)) }
    var meanPSNR: Double { psnr.reduce(0, +) / Double(Swift.max(1, psnr.count)) }
    var meanSSIM: Double { ssim.reduce(0, +) / Double(Swift.max(1, ssim.count)) }

    mutating func add(_ r: FloaterRender, testDepth: [Float], photo: MLXArray) {
        views += 1
        pixels += testDepth.count
        var valid = 0, n = 0.0, f = 0.0, o1 = 0, o3 = 0
        for i in testDepth.indices where testDepth[i] > 0 {
            valid += 1
            n += Double(r.near[i]); f += Double(r.far[i])
            let t = r.near[i] + r.far[i]
            if t > 0.1 { o1 += 1 }
            if t > 0.3 { o3 += 1 }
        }
        validPixels += valid; sumNear += n; sumFar += f; over01 += o1; over03 += o3
        for a in r.fgAlpha {
            let t = 1 - Double(a)
            sumForegroundT += t
            if t > 0.05 { foregroundTOver005 += 1 }
        }
        perView.append(valid > 0 ? (n + f) / Double(valid) : 0)
        let mse = ((r.color - photo) * (r.color - photo)).mean().item(Float.self)
        psnr.append(10 * log10(1 / Double(Swift.max(mse, 1e-10))))
        ssim.append(Double(SSIM.ssim(r.color, photo).item(Float.self)))
    }
}

/// An RGBA8 canvas for the image sheets, with CoreText labels.
final class FloaterSheet {
    let width: Int, height: Int
    var rgba: [UInt8]

    init(width: Int, height: Int) {
        self.width = width
        self.height = height
        rgba = [UInt8](repeating: 255, count: width * height * 4)
    }

    /// Draws a float image [h, w, 3] (host, row-major) box-downscaled by `factor` at (x0, y0).
    func draw(_ pixels: [Float], w: Int, h: Int, factor: Int, x0: Int, y0: Int) {
        let ow = w / factor, oh = h / factor
        for y in 0..<oh {
            for x in 0..<ow {
                var acc = SIMD3<Float>.zero
                for dy in 0..<factor { for dx in 0..<factor {
                    let i = ((y * factor + dy) * w + x * factor + dx) * 3
                    acc += SIMD3(pixels[i], pixels[i + 1], pixels[i + 2])
                } }
                acc /= Float(factor * factor)
                let tx = x0 + x, ty = y0 + y
                guard tx >= 0, ty >= 0, tx < width, ty < height else { continue }
                let o = (ty * width + tx) * 4
                for c in 0..<3 { rgba[o + c] = UInt8((Swift.max(0, Swift.min(1, acc[c])) * 255).rounded()) }
                rgba[o + 3] = 255
            }
        }
    }

    func write(to url: URL, labels: [(text: String, x: Int, y: Int)]) throws {
        let cs = CGColorSpace(name: CGColorSpace.sRGB)!
        try rgba.withUnsafeMutableBytes { raw in
            guard let ctx = CGContext(data: raw.baseAddress, width: width, height: height, bitsPerComponent: 8,
                                      bytesPerRow: width * 4, space: cs,
                                      bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue) else {
                throw CocoaError(.fileWriteUnknown)
            }
            let font = CTFontCreateWithName("Helvetica-Bold" as CFString, 18, nil)
            for l in labels {
                let attrs: [NSAttributedString.Key: Any] = [
                    NSAttributedString.Key(kCTFontAttributeName as String): font,
                    NSAttributedString.Key(kCTForegroundColorAttributeName as String): CGColor(red: 1, green: 1, blue: 1, alpha: 1),
                ]
                let line = CTLineCreateWithAttributedString(NSAttributedString(string: l.text, attributes: attrs))
                let bounds = CTLineGetImageBounds(line, ctx)
                // CoreGraphics' origin is bottom left.
                let baseY = CGFloat(height - l.y - 20)
                ctx.setFillColor(CGColor(red: 0, green: 0, blue: 0, alpha: 0.6))
                ctx.fill(CGRect(x: CGFloat(l.x) - 3, y: baseY - 5, width: bounds.width + 10, height: 26))
                ctx.textPosition = CGPoint(x: CGFloat(l.x) + 2, y: baseY)
                CTLineDraw(line, ctx)
            }
            guard let image = ctx.makeImage(),
                  let dest = CGImageDestinationCreateWithURL(url as CFURL, UTType.png.identifier as CFString, 1, nil)
            else { throw CocoaError(.fileWriteUnknown) }
            CGImageDestinationAddImage(dest, image, nil)
            guard CGImageDestinationFinalize(dest) else { throw CocoaError(.fileWriteUnknown) }
        }
    }
}

func runFloaterEvaluation(valsetURL: URL, outDir: URL, modelSpecs: [String], log: (String) -> Void) throws {
    if ProcessInfo.processInfo.environment["SPLATELIER_SH_DEGREE"] == nil { GaussianModel.configuredShDegree = 3 }
    try FileManager.default.createDirectory(at: outDir, withIntermediateDirectories: true)
    let run = try FloaterEvaluationRun(valsetURL: valsetURL, outDir: outDir, modelSpecs: modelSpecs, log: log)
    let stats = run.renderHeldOut(log: log)
    run.printTable(stats)
    let free = run.freeSpace(log: log)
    let sheets = try run.writeSheets(stats, log: log)
    try run.writeCrops(stats, log: log)
    try run.writeSummary(stats, free: free, sheets: sheets)
}

/// The parts of `runFloaterEvaluation`: the models and held-out views it loads, and what it makes of them.
private struct FloaterEvaluationRun {
    /// A held-out frame with an MVS map: the size and pinhole it is rendered at, and its test depth.
    struct HeldOut { let frame: CapturedFrame; let width: Int; let height: Int; let k: Intrinsics; let depth: [Float] }
    /// Each model's statistics per profile, by `key(_:_:)`.
    typealias Stats = [String: FloaterStats]
    static func key(_ m: FloaterModel, _ p: FloaterProfile) -> String { m.label + "|" + p.name }

    let env = ProcessInfo.processInfo.environment
    let outDir: URL
    var thresholds = FloaterThresholds()
    /// The sheets' downscale from the render.
    let sheetFactor: Int
    let models: [FloaterModel]
    /// The held-out frames, and those of them with an MVS map.
    let frames: [CapturedFrame]
    let heldOut: [HeldOut]
    /// The MVS map of every view, and its eroded depth.
    let maps: [CostVolumeMVS.DepthView]
    let eroded: [[Float]]

    // MARK: load

    init(valsetURL: URL, outDir: URL, modelSpecs: [String], log: (String) -> Void) throws {
        self.outDir = outDir
        if let s = env["FLOATER_MARGIN"]?.split(separator: ",").compactMap({ Float($0) }), s.count == 2 {
            thresholds.marginAbs = s[0]; thresholds.marginRel = s[1]
        }
        if let s = env["FLOATER_BAND"]?.split(separator: ",").compactMap({ Float($0) }), s.count == 2 {
            thresholds.bandAbs = s[0]; thresholds.bandRel = s[1]
        }
        let renderScale = env["FLOATER_SCALE"].flatMap { Float($0) } ?? 1
        sheetFactor = Swift.max(1, Int((1 / (env["FLOATER_SHEET_SCALE"].flatMap { Float($0) } ?? 0.5)).rounded()))

        models = try modelSpecs.map(FloaterEvaluation.loadModel)
        for m in models {
            log("floater-eval: \(m.label): \(m.foregroundCount) foreground + \(m.model.count - m.foregroundCount) background "
                + "rows, training profile \(m.training.name) (near \(m.training.near))")
        }
        let scene = try CaptureDatasetStore.load(from: valsetURL)
        let geometry = try prepareTrainingGeometry(scene: scene, log: { _ in })
        frames = try EvaluationSplit.frames(
            geometry: geometry, defaultEvery: env["EVAL_HOLDOUT"].flatMap { Int($0) } ?? 8)?.heldOut ?? []
        var mapsByPose: [[Float]: CostVolumeMVS.DepthView] = [:]
        maps = try geometry.depthViews()
        for map in maps { mapsByPose[map.viewmat] = map }
        eroded = maps.map { FloaterEvaluation.erode($0) }
        var erodedByPose: [[Float]: [Float]] = [:]
        for (map, e) in zip(maps, eroded) { erodedByPose[map.viewmat] = e }
        log(String(format: "floater-eval: %d held-out views, %d MVS maps; margin max(%.0f cm, %.0f%%), near band to "
                   + "max(%.0f cm, %.0f%%) in front", frames.count, maps.count, 100 * thresholds.marginAbs,
                   100 * thresholds.marginRel, 100 * thresholds.bandAbs, 100 * thresholds.bandRel))
        func view(_ f: CapturedFrame) -> HeldOut? {
            guard let map = mapsByPose[f.viewmat], let eroded = erodedByPose[f.viewmat] else { return nil }
            let w = Int((Float(f.width) * renderScale).rounded()), h = Int((Float(f.height) * renderScale).rounded())
            let sx = Float(w) / Float(f.width), sy = Float(h) / Float(f.height)
            let k = (fx: f.intrinsics.fx * sx, fy: f.intrinsics.fy * sy, cx: f.intrinsics.cx * sx, cy: f.intrinsics.cy * sy)
            return HeldOut(frame: f, width: w, height: h, k: k,
                           depth: FloaterEvaluation.testDepth(eroded: eroded, map: map, width: w, height: h, intrinsics: k))
        }
        heldOut = frames.compactMap(view)
        for m in models where m.cameras != nil {
            let matched = heldOut.filter { FloaterEvaluation.ownCamera(m, frame: $0.frame) != nil }.count
            log("floater-eval: \(m.label): own poses for \(matched) of \(heldOut.count) held-out views")
        }
    }

    /// The profiles of each model: its training profile and the viewer's, then the other two.
    func profiles(_ m: FloaterModel) -> [FloaterProfile] {
        var list = [m.training, .viewer(for: m.training)]
        if m.training.name != "splatelier" { list.append(.splatelier) }
        if m.training.name != "instantgs" { list.append(.instantGS(near: 0.01)) }
        if m.training.name == "instantgs" && m.training.near < 0.05 {
            // The training profile with the viewer's near plane: what the near plane alone changes.
            var p = m.training
            p.name = "instantgs-near0.05"
            p.near = 0.05
            list.append(p)
        }
        return list
    }

    /// The camera a model is rendered from: its own run's pose of the frame when its camera file has it, else this
    /// run's (the test depth stays this run's MVS map of the frame).
    func camera(_ m: FloaterModel, _ v: HeldOut) -> (viewmat: [Float], k: Intrinsics) {
        guard let c = FloaterEvaluation.ownCamera(m, frame: v.frame) else { return (v.frame.viewmat, v.k) }
        let sx = Float(v.width) / Float(c.width), sy = Float(v.height) / Float(c.height)
        return (c.viewmat, (fx: c.intrinsics[0] * sx, fy: c.intrinsics[1] * sy, cx: c.intrinsics[2] * sx,
                            cy: c.intrinsics[3] * sy))
    }

    /// The frame's image at the size it is rendered at.
    func photo(_ v: HeldOut) -> MLXArray {
        var img = v.frame.imageFloat
        if v.width != v.frame.width || v.height != v.frame.height {
            let f = Swift.max(1, v.frame.width / v.width)
            img = img[0..<(v.height * f), 0..<(v.width * f)].reshaped([v.height, f, v.width, f, 3]).mean(axes: [1, 3])
        }
        return img
    }

    // MARK: render and measure

    func renderHeldOut(log: (String) -> Void) -> Stats {
        var stats: Stats = [:]
        let t0 = Date()
        withMLXCacheLimit {
            for (vi, v) in heldOut.enumerated() {
                let p = photo(v)
                for m in models {
                    for prof in profiles(m) {
                        let r = FloaterEvaluation.render(m, profile: prof, viewmat: camera(m, v).viewmat, intrinsics: camera(m, v).k,
                                                         width: v.width, height: v.height, testDepth: v.depth,
                                                         thresholds: thresholds)
                        let key = Self.key(m, prof)
                        var s = stats[key] ?? FloaterStats(model: m.label, profile: prof.name)
                        s.add(r, testDepth: v.depth, photo: p)
                        stats[key] = s
                    }
                }
                if vi % 10 == 9 { log(String(format: "  %d/%d views, %.1f s", vi + 1, heldOut.count, Date().timeIntervalSince(t0))) }
            }
        }
        log(String(format: "floater-eval: renders %.1f s", Date().timeIntervalSince(t0)))
        return stats
    }

    func pad(_ s: String, _ n: Int) -> String { s.count >= n ? s : s + String(repeating: " ", count: n - s.count) }

    func printTable(_ stats: Stats) {
        print(String(format: "floater-eval: %d held-out views with MVS depth of %d; margin max(%g m, %g·D), near band to "
                     + "max(%g m, %g·D)", heldOut.count, frames.count, thresholds.marginAbs, thresholds.marginRel,
                     thresholds.bandAbs, thresholds.bandRel))
        print(pad("model", 18) + pad("profile", 20)
              + " float α   near    far    >0.1    >0.3   MVS px    PSNR   SSIM    fg T  T>0.05")
        for m in models {
            for prof in profiles(m) {
                guard let s = stats[Self.key(m, prof)] else { continue }
                print(pad(m.label, 18) + pad(prof.name + (prof.name == m.training.name ? "*" : ""), 20)
                      + String(format: " %7.4f %7.4f %7.4f %6.2f%% %6.2f%% %6.1f%% %7.3f %7.4f %6.4f %6.2f%%", s.meanFloat,
                               s.meanNear, s.meanFar, 100 * s.share01, 100 * s.share03, 100 * s.coverage, s.meanPSNR,
                               s.meanSSIM, s.meanForegroundT, 100 * s.shareForegroundT005))
            }
        }
    }

    /// Free-space Gaussians over every view with an MVS map, by model.
    func freeSpace(log: (String) -> Void) -> [String: (count: Int, considered: Int, opacityShare: Double)] {
        let t0 = Date()
        let mapsMLX = zip(maps, eroded).map { (map: $0.0, eroded: MLXArray($0.1)) }
        var free: [String: (count: Int, considered: Int, opacityShare: Double)] = [:]
        for m in models {
            let r = FloaterEvaluation.freeSpace(m, maps: mapsMLX, thresholds: thresholds)
            free[m.label] = r
            print(pad(m.label, 18) + String(format: "free-space Gaussians %d of %d with opacity ≥ %.2f (%.2f%%, %.2f%% of their opacity)",
                                            r.count, r.considered, thresholds.minOpacity,
                                            100 * Double(r.count) / Double(Swift.max(1, r.considered)), 100 * r.opacityShare))
        }
        log(String(format: "floater-eval: free space %.1f s", Date().timeIntervalSince(t0)))
        return free
    }

    // MARK: sheets

    func panelSize(_ v: HeldOut) -> (width: Int, height: Int) { (v.width / sheetFactor, v.height / sheetFactor) }

    /// Sheets of the views with the most floating α (largest over the models, training profile), and of the first of
    /// them the foreground and the background alone. Returns the sheets' paths.
    func writeSheets(_ stats: Stats, log: (String) -> Void) throws -> [String] {
        let sheetCount = env["FLOATER_SHEETS"].flatMap { Int($0) } ?? 3
        var order = heldOut.indices.map { i -> (Int, Double) in
            (i, models.map { stats[Self.key($0, $0.training)]?.perView[i] ?? 0 }.max() ?? 0)
        }
        order.sort { $0.1 > $1.1 }
        var sheets: [String] = []
        for (rank, (vi, _)) in order.prefix(sheetCount).enumerated() {
            let v = heldOut[vi]
            let (pw, ph) = panelSize(v)
            let sheet = FloaterSheet(width: pw * 5, height: ph * models.count)
            let p = photo(v).reshaped([v.height * v.width * 3]).asArray(Float.self)
            var labels: [(text: String, x: Int, y: Int)] = []
            for (row, m) in models.enumerated() {
                sheet.draw(p, w: v.width, h: v.height, factor: sheetFactor, x0: 0, y0: row * ph)
                labels.append((m.label + " — photo", 6, row * ph + 6))
                for (col, prof) in [m.training, FloaterProfile.viewer(for: m.training)].enumerated() {
                    let r = withMLXCacheLimit {
                        FloaterEvaluation.render(m, profile: prof, viewmat: camera(m, v).viewmat, intrinsics: camera(m, v).k,
                                                 width: v.width, height: v.height, testDepth: v.depth,
                                                 thresholds: thresholds)
                    }
                    let c = r.color.reshaped([v.height * v.width * 3]).asArray(Float.self)
                    if env["FLOATER_DUMP"] == "1" {
                        // Raw float32 maps for inspection: test depth, near, far, splat depth, alpha.
                        var raw = Data()
                        for a in [v.depth, r.near, r.far, r.depth, r.alpha] { a.withUnsafeBytes { raw.append(contentsOf: $0) } }
                        try raw.write(to: outDir.appendingPathComponent(String(format: "dump_view%02d_%@_%@_%dx%d.f32", vi,
                                                                                 m.label, prof.name, v.width, v.height)))
                    }
                    let (overlay, mean) = Self.floatingOverlay(v, render: r, color: c)
                    let x0 = pw * (1 + 2 * col)
                    sheet.draw(c, w: v.width, h: v.height, factor: sheetFactor, x0: x0, y0: row * ph)
                    sheet.draw(overlay, w: v.width, h: v.height, factor: sheetFactor, x0: x0 + pw, y0: row * ph)
                    labels.append(("render, \(prof.name)" + (col == 0 ? " (training)" : ""), x0 + 6, row * ph + 6))
                    labels.append((String(format: "floating α %.3f (%@)", mean, prof.name),
                                   x0 + pw + 6, row * ph + 6))
                }
            }
            let url = outDir.appendingPathComponent(String(format: "sheet%d_view%02d.png", rank + 1, vi))
            try sheet.write(to: url, labels: labels)
            if rank == 0 {
                try writeForegroundSheet(v, index: vi)
                try writeBackgroundPanels(v, index: vi)
            }
            sheets.append(url.path)
            log("wrote \(url.path)")
        }
        return sheets
    }

    /// The render in grey with its floating α in front of the measured depth: near in red, far in yellow, pixels without
    /// depth in blue. And the mean floating α over the pixels with depth.
    static func floatingOverlay(_ v: HeldOut, render r: FloaterRender, color c: [Float]) -> (overlay: [Float], mean: Double) {
        var overlay = [Float](repeating: 0, count: c.count)
        var valid = 0, sum = 0.0
        for i in 0..<(v.width * v.height) {
            let luma = 0.299 * c[3 * i] + 0.587 * c[3 * i + 1] + 0.114 * c[3 * i + 2]
            var px = SIMD3<Float>(repeating: 0.25 + 0.5 * luma)
            if v.depth[i] > 0 {
                valid += 1
                sum += Double(r.near[i] + r.far[i])
                let kn = Swift.min(1, r.near[i] / 0.5), kf = Swift.min(1, r.far[i] / 0.5)
                px = px * (1 - kn) + kn * SIMD3(1, 0.1, 0.1)
                px = px * (1 - kf) + kf * SIMD3(1, 0.9, 0.1)
            } else {
                px = px * SIMD3(0.55, 0.6, 0.9)
            }
            overlay[3 * i] = px.x; overlay[3 * i + 1] = px.y; overlay[3 * i + 2] = px.z
        }
        return (overlay, sum / Double(Swift.max(1, valid)))
    }

    /// The foreground rows alone over magenta (where a background shows through), the model's training profile, one panel
    /// per model.
    func writeForegroundSheet(_ v: HeldOut, index vi: Int) throws {
        let (pw, ph) = panelSize(v)
        let fgSheet = FloaterSheet(width: pw * models.count, height: ph)
        var fgLabels: [(String, Int, Int)] = []
        for (k, m) in models.enumerated() {
            let all = m.model, n = m.foregroundCount
            let fgModel = n == all.count ? all
                : GaussianModel(means: all.means[0..<n], quats: all.quats[0..<n], logScales: all.logScales[0..<n],
                                logitOpacities: all.logitOpacities[0..<n], sh0: all.sh0[0..<n],
                                shN: all.shN[0..<n])
            let fg = FloaterModel(label: m.label, model: fgModel, foregroundCount: n, training: m.training,
                                  cameras: m.cameras)
            let r = withMLXCacheLimit {
                FloaterEvaluation.render(fg, profile: m.training, viewmat: camera(m, v).viewmat, intrinsics: camera(m, v).k,
                                         width: v.width, height: v.height, testDepth: v.depth, thresholds: thresholds)
            }
            var c = r.color.reshaped([v.height * v.width * 3]).asArray(Float.self)
            var tSum = 0.0, over = 0
            for i in 0..<(v.width * v.height) {
                let t = Swift.max(0, 1 - r.fgAlpha[i])
                tSum += Double(t); if t > 0.05 { over += 1 }
                c[3 * i] = Swift.min(1, c[3 * i] + t); c[3 * i + 2] = Swift.min(1, c[3 * i + 2] + t)
            }
            fgSheet.draw(c, w: v.width, h: v.height, factor: sheetFactor, x0: k * pw, y0: 0)
            let px = Double(v.width * v.height)
            fgLabels.append((String(format: "%@: foreground, T %.3f, T > 0.05 %.1f%%", m.label, tSum / px,
                                    100 * Double(over) / px), k * pw + 6, 6))
        }
        try fgSheet.write(to: outDir.appendingPathComponent(String(format: "foreground_view%02d.png", vi)),
                          labels: fgLabels)
    }

    /// The background rows alone (a baked SH background) with the viewer profile, one picture per model that has them.
    func writeBackgroundPanels(_ v: HeldOut, index vi: Int) throws {
        let (pw, ph) = panelSize(v)
        for m in models where m.foregroundCount < m.model.count {
            let all = m.model, lo = m.foregroundCount, hi = all.count
            let bgModel = GaussianModel(means: all.means[lo..<hi], quats: all.quats[lo..<hi],
                                        logScales: all.logScales[lo..<hi],
                                        logitOpacities: all.logitOpacities[lo..<hi], sh0: all.sh0[lo..<hi],
                                        shN: all.shN[lo..<hi])
            let bg = FloaterModel(label: m.label, model: bgModel, foregroundCount: 0, training: m.training,
                                  cameras: m.cameras)
            let r = withMLXCacheLimit {
                FloaterEvaluation.render(bg, profile: .viewer(for: m.training), viewmat: camera(m, v).viewmat, intrinsics: camera(m, v).k,
                                         width: v.width, height: v.height, testDepth: v.depth, thresholds: thresholds)
            }
            let c = r.color.reshaped([v.height * v.width * 3]).asArray(Float.self)
            let panel = FloaterSheet(width: pw, height: ph)
            panel.draw(c, w: v.width, h: v.height, factor: sheetFactor, x0: 0, y0: 0)
            let bgURL = outDir.appendingPathComponent(String(format: "background_%@_view%02d.png", m.label, vi))
            try panel.write(to: bgURL, labels: [("\(m.label): background rows only", 6, 6)])
        }
    }

    // MARK: crops

    /// Crops at full render resolution (FLOATER_CROPS=<views>, default 2; FLOATER_CROP=<px>, default 320): for the
    /// views where the first model's SSIM exceeds the second's most (training profiles), a textured window (largest
    /// photo gradient) and the window where that SSIM gap is largest. Rows are the models; columns the photo, then the
    /// training profile, the viewer and the other trainer's profile, each labelled with its SSIM over the window.
    func writeCrops(_ stats: Stats, log: (String) -> Void) throws {
        let cropCount = env["FLOATER_CROPS"].flatMap { Int($0) } ?? 2
        let cropSize = env["FLOATER_CROP"].flatMap { Int($0) } ?? 320
        if cropCount > 0, !models.isEmpty {
            var cropOrder = heldOut.indices.map { i -> (Int, Double) in
                guard models.count > 1, let a = stats[Self.key(models[0], models[0].training)]?.ssim[i],
                      let b = stats[Self.key(models[1], models[1].training)]?.ssim[i] else { return (i, 0) }
                return (i, a - b)
            }
            cropOrder.sort { $0.1 > $1.1 }
            for (vi, gap) in cropOrder.prefix(cropCount) {
                let v = heldOut[vi]
                let w = v.width, h = v.height, cs = Swift.min(cropSize, w, h)
                let p = photo(v)
                let pHost = p.reshaped([w * h * 3]).asArray(Float.self)
                let renders = models.map { renderForCrops($0, v, photo: p) }
                var gradient = [Float](repeating: 0, count: w * h)
                func luma(_ i: Int) -> Float { 0.299 * pHost[3 * i] + 0.587 * pHost[3 * i + 1] + 0.114 * pHost[3 * i + 2] }
                for y in 0..<(h - 1) {
                    for x in 0..<(w - 1) {
                        let i = y * w + x
                        gradient[i] = abs(luma(i + 1) - luma(i)) + abs(luma(i + w) - luma(i))
                    }
                }
                var windows: [(name: String, x: Int, y: Int)] = []
                let t = Self.bestWindow(gradient, width: w, height: h, side: cs)
                windows.append(("textured", t.x, t.y))
                if models.count > 1 {
                    let a = renders[0][0].ssimMap, b = renders[1][0].ssimMap
                    let g = Self.bestWindow(zip(a, b).map { $0 - $1 }, width: w, height: h, side: cs)
                    windows.append(("ssimgap", g.x, g.y))
                }
                for win in windows {
                    func crop(_ px: [Float]) -> [Float] {
                        var out = [Float](repeating: 0, count: cs * cs * 3)
                        for y in 0..<cs {
                            let src = ((win.y + y) * w + win.x) * 3
                            for k in 0..<(cs * 3) { out[y * cs * 3 + k] = px[src + k] }
                        }
                        return out
                    }
                    func cropSSIM(_ map: [Float]) -> Double {
                        var acc = 0.0
                        for y in 0..<cs { for x in 0..<cs { acc += Double(map[(win.y + y) * w + win.x + x]) } }
                        return acc / Double(cs * cs)
                    }
                    let sheet = FloaterSheet(width: cs * 4, height: cs * models.count)
                    var labels: [(text: String, x: Int, y: Int)] = []
                    let pc = crop(pHost)
                    for (row, m) in models.enumerated() {
                        sheet.draw(pc, w: cs, h: cs, factor: 1, x0: 0, y0: row * cs)
                        labels.append((m.label + " — photo", 6, row * cs + 6))
                        for (col, r) in renders[row].enumerated() {
                            sheet.draw(crop(r.color), w: cs, h: cs, factor: 1, x0: (col + 1) * cs, y0: row * cs)
                            labels.append((String(format: "%@ SSIM %.3f", r.name, cropSSIM(r.ssimMap)), (col + 1) * cs + 6,
                                           row * cs + 6))
                        }
                    }
                    let url = outDir.appendingPathComponent(String(format: "crop_view%02d_%@_%d_%d.png", vi, win.name,
                                                                   win.x, win.y))
                    try sheet.write(to: url, labels: labels)
                    log(String(format: "wrote %@ (view SSIM gap %.4f)", url.path, gap))
                }
            }
        }
    }

    /// A model's columns of the crops of view `v`: the training profile, the viewer and the other trainer's profile, each
    /// with its SSIM map against the photo.
    func renderForCrops(_ m: FloaterModel, _ v: HeldOut, photo: MLXArray)
        -> [(name: String, color: [Float], ssimMap: [Float])] {
        var row: [(name: String, color: [Float], ssimMap: [Float])] = []
        let cols = [m.training, FloaterProfile.viewer(for: m.training),
                    m.training.name == "instantgs" ? FloaterProfile.splatelier : .instantGS(near: 0.01)]
        for prof in cols {
            let (c, sm) = withMLXCacheLimit { () -> ([Float], [Float]) in
                let r = FloaterEvaluation.render(m, profile: prof, viewmat: camera(m, v).viewmat, intrinsics: camera(m, v).k,
                                                 width: v.width, height: v.height, testDepth: v.depth,
                                                 thresholds: thresholds)
                let map = SSIM.ssimMap(r.color, photo).mean(axis: -1)
                return (r.color.reshaped([v.width * v.height * 3]).asArray(Float.self),
                        map.reshaped([v.width * v.height]).asArray(Float.self))
            }
            row.append((prof.name, c, sm))
        }
        return row
    }

    /// The window of `side` px with the largest summed score (integral image, 8-px steps).
    static func bestWindow(_ score: [Float], width w: Int, height h: Int, side cs: Int) -> (x: Int, y: Int) {
        var ii = [Double](repeating: 0, count: (w + 1) * (h + 1))
        for y in 0..<h {
            var rowSum = 0.0
            for x in 0..<w {
                rowSum += Double(score[y * w + x])
                ii[(y + 1) * (w + 1) + x + 1] = ii[y * (w + 1) + x + 1] + rowSum
            }
        }
        func windowSum(_ x: Int, _ y: Int) -> Double {
            ii[(y + cs) * (w + 1) + x + cs] - ii[y * (w + 1) + x + cs] - ii[(y + cs) * (w + 1) + x] + ii[y * (w + 1) + x]
        }
        var top = (x: 0, y: 0), topSum = -Double.infinity
        for y in stride(from: 0, through: h - cs, by: 8) {
            for x in stride(from: 0, through: w - cs, by: 8) {
                let s = windowSum(x, y)
                if s > topSum { topSum = s; top = (x, y) }
            }
        }
        return top
    }

    // MARK: floaters.json

    func writeSummary(_ stats: Stats, free: [String: (count: Int, considered: Int, opacityShare: Double)],
                      sheets: [String]) throws {
        var summary: [String: Any] = [
            "views": heldOut.count, "heldOut": frames.count,
            "margin": [thresholds.marginAbs, thresholds.marginRel], "band": [thresholds.bandAbs, thresholds.bandRel],
            "sheets": sheets,
        ]
        var rows: [[String: Any]] = []
        for m in models {
            for prof in profiles(m) {
                guard let s = stats[Self.key(m, prof)] else { continue }
                rows.append(["model": m.label, "profile": prof.name, "training": prof.name == m.training.name,
                             "float": s.meanFloat, "near": s.meanNear, "far": s.meanFar, "over01": s.share01,
                             "over03": s.share03, "coverage": s.coverage, "psnr": s.meanPSNR, "perView": s.perView,
                             "ssim": s.meanSSIM, "ssimPerView": s.ssim, "psnrPerView": s.psnr,
                             "foregroundT": s.meanForegroundT, "foregroundTOver005": s.shareForegroundT005])
            }
            if let f = free[m.label] {
                rows.append(["model": m.label, "profile": "free-space", "count": f.count, "considered": f.considered,
                             "opacityShare": f.opacityShare, "gaussians": m.foregroundCount])
            }
        }
        summary["rows"] = rows
        let json = try JSONSerialization.data(withJSONObject: summary, options: [.prettyPrinted, .sortedKeys])
        try json.write(to: outDir.appendingPathComponent("floaters.json"))
    }
}
