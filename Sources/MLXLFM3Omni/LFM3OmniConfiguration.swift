import Foundation
import MLXToolKit

/// Init-time configuration for `LFM3OmniPackage` (C9): which build, which revision, where the
/// models folder is. Everything per call rides the request.
public struct LFM3OmniConfiguration: PackageConfiguration, ModelStorable, FootprintConfigured {
    public var model: LFM3OmniModel
    /// Weights revision; `nil` uses the build's pinned revision.
    public var revision: String?
    public var memoryBudgetBytes: UInt64?
    /// The engine-chosen models folder (the caller holds security-scoped access). Not `Codable`.
    public var modelsRootDirectory: URL?

    public init(model: LFM3OmniModel = .default, revision: String? = nil,
                memoryBudgetBytes: UInt64? = nil, modelsRootDirectory: URL? = nil) {
        self.model = model
        self.revision = revision
        self.memoryBudgetBytes = memoryBudgetBytes
        self.modelsRootDirectory = modelsRootDirectory
    }

    public var weightsRepo: String { model.weightsRepo }
    public var effectiveRevision: String { revision ?? model.pinnedRevision }

    public var residentBytesHint: UInt64? { model.residentBytes }
    public var peakActivationBytesHint: UInt64? { model.peakActivationBytes }

    private enum CodingKeys: String, CodingKey {
        case model, revision, memoryBudgetBytes
    }
}

extension LFM3OmniConfiguration: WeightSourcing {
    /// One source, the whole snapshot of the configured build. The speech codec
    /// (`audio_tokenizer/`) comes with it; this package never loads it.
    public var weightSources: [WeightSource] {
        [WeightSource(role: "checkpoint", repo: weightsRepo, revision: effectiveRevision)]
    }

    /// The hub snapshot when it satisfies the source, else the flat repo folder, else `nil`
    /// (and `load()` downloads).
    public func resolvedModelDirectory(storeRoot: URL?) -> URL? {
        let store = ModelStore(root: storeRoot)
        if let snapshot = store.snapshotDirectory(for: weightsRepo, revision: effectiveRevision),
           WeightSourceProbe.snapshot(snapshot, satisfies: nil) {
            return snapshot
        }
        if let flat = store.directory(for: weightsRepo),
           WeightSourceProbe.flatDirectory(flat, satisfies: nil) {
            return flat
        }
        return nil
    }
}
