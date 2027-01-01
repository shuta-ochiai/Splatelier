// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Splatelier contributors
//
// About sheet: version, links and the open source licenses the app ships with.

import SwiftUI
import UIKit
import Trainer

/// The version the app shows, read from Info.plist (the release version).
enum AppVersion {
    /// "0.1.0"
    static var plain: String {
        (Bundle.main.object(forInfoDictionaryKey: "CFBundleShortVersionString") as? String)
            ?? Splatelier.version
    }

    /// "v0.1.0"
    static var full: String { "v" + plain }

    /// "v0.1.0 (412)": with the build number (CFBundleVersion), which App Store Connect and
    /// TestFlight list builds by. Just `full` when the build was not stamped.
    static var withBuild: String {
        guard let build = Splatelier.build else { return full }
        return "\(full) (\(build.number))"
    }
}

private struct LicenseEntry: Identifiable {
    let name: String
    let license: String
    let file: String  // bundled `Licenses/<file>.txt`
    var id: String { file }
}

private let licenseEntries: [LicenseEntry] = [
    LicenseEntry(name: "Splatelier", license: "AGPL-3.0", file: "Splatelier"),
    // The trainer: a Swift and Metal port of InstantGS's code.
    LicenseEntry(name: "InstantGS", license: "Apache-2.0", file: "InstantGS"),
    LicenseEntry(name: "MLX Swift", license: "MIT", file: "mlx-swift"),
    LicenseEntry(name: "MLX", license: "MIT", file: "mlx"),
    LicenseEntry(name: "MLX C", license: "MIT", file: "mlx-c"),
    LicenseEntry(name: "{fmt}", license: "MIT", file: "fmt"),
    LicenseEntry(name: "JSON for Modern C++", license: "MIT", file: "nlohmann-json"),
    LicenseEntry(name: "metal-cpp", license: "Apache-2.0", file: "metal-cpp"),
    LicenseEntry(name: "Swift Numerics", license: "Apache-2.0", file: "swift-numerics"),
    LicenseEntry(name: "spz-swift", license: "MIT", file: "spz-swift"),
    LicenseEntry(name: "MetalSplatter", license: "MIT", file: "MetalSplatter"),
    LicenseEntry(name: "cadmpeg", license: "Apache-2.0", file: "cadmpeg"),
    // The wide-angle loop closure: its matcher is built in.
    LicenseEntry(name: "FlexGlue", license: "MIT", file: "FlexGlue"),
]

/// The licenses to list: the DINOv3 License covers the descriptor's weights, which only a build with
/// the FlexGlue models bundled carries (never the App Store version).
@MainActor private var shownLicenseEntries: [LicenseEntry] {
    licenseEntries + (TrainingViewModel.bundledWideLoopModels != nil
        ? [LicenseEntry(name: "DINOv3 (FlexGlue's descriptor)", license: "DINOv3 License", file: "DINOv3")]
        : [])
}

struct AboutView: View {
    @Environment(\.dismiss) private var dismiss

    private let repoURL = URL(string: "https://github.com/shuta-ochiai/Splatelier")!
    private let issuesURL = URL(string: "https://github.com/shuta-ochiai/Splatelier/issues/new/choose")!

    var body: some View {
        NavigationStack {
            List {
                header
                    .listRowBackground(Color.clear)
                if AppFeatures.projectLinks {
                    Section {
                        Link(destination: repoURL) {
                            Label("Source code on GitHub", systemImage: "chevron.left.forwardslash.chevron.right")
                        }
                        Link(destination: issuesURL) {
                            Label("Report a problem", systemImage: "exclamationmark.bubble")
                        }
                    }
                }
                Section {
                    ForEach(shownLicenseEntries) { entry in
                        NavigationLink {
                            LicenseTextView(entry: entry)
                        } label: {
                            HStack {
                                Text(entry.name)
                                Spacer()
                                Text(entry.license).foregroundStyle(.secondary)
                            }
                        }
                    }
                } header: {
                    Text("Open source licenses")
                } footer: {
                    if TrainingViewModel.bundledWideLoopModels != nil {
                        Text("The wide-angle loop closure's models include DINOv3, used under the DINOv3 License. Extracting, decompiling or reverse-engineering the bundled models is not permitted.")
                    }
                }
            }
            .scrollContentBackground(.hidden)
            .appBackground()
            .navigationTitle("About")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .topBarTrailing) {
                    Button("Done") { dismiss() }
                }
            }
        }
    }

    private var header: some View {
        VStack(spacing: 6) {
            Text("Splatelier")
                .font(.system(size: 30, weight: .semibold, design: .serif))
            Text(AppVersion.withBuild)
                .font(.subheadline.monospacedDigit())
                .foregroundStyle(.secondary)
            Text("Capture, train and view 3D Gaussian splats on your \(UIDevice.current.model).")
                .font(.footnote)
                .foregroundStyle(.secondary)
                .multilineTextAlignment(.center)
                .padding(.top, 4)
        }
        .frame(maxWidth: .infinity)
        .padding(.vertical, 12)
    }
}

private struct LicenseTextView: View {
    let entry: LicenseEntry

    private var text: String {
        Bundle.main.url(forResource: entry.file, withExtension: "txt", subdirectory: "Licenses")
            .flatMap { try? String(contentsOf: $0, encoding: .utf8) }
            ?? Bundle.main.url(forResource: entry.file, withExtension: "txt")
                .flatMap { try? String(contentsOf: $0, encoding: .utf8) }
            ?? String(localized: "License text not found.")
    }

    var body: some View {
        ScrollView {
            Text(text)
                .font(.system(.footnote, design: .monospaced))
                .frame(maxWidth: .infinity, alignment: .leading)
                .padding()
                .textSelection(.enabled)
        }
        .appBackground()
        .navigationTitle(entry.name)
        .navigationBarTitleDisplayMode(.inline)
    }
}
