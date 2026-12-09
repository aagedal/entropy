"""C5-swift-swiftui: Swift + SwiftUI @MainActor state bugfix & feature task (macOS / SwiftPM)."""

from __future__ import annotations

import platform
import shutil
import subprocess
from pathlib import Path

SCENARIO_META = {
    "title": "Swift + SwiftUI async state bugfix & view bindings (SwiftPM, hidden grading)",
    "writable": True,
    "min_max_steps": 40,
    "prompt": (
        "This SwiftPM package (`SessionMonitorKit`, run via `swift test`) implements a local coding-agent "
        "session queue & SwiftUI monitor view.\n"
        "Fix the state bugs and implement the missing features across `Sources/SessionMonitorKit/`:\n"
        "1. **Out-of-order async search race (`SessionStore.swift`)**: `applySearch(query:fetcher:)` "
        "can overwrite a newer query's results when an older async fetch finishes later. Track a monotonic "
        "search generation (and cancel any superseded task) so stale results are always discarded.\n"
        "2. **Undo/redo stack bugs (`UndoStack.swift` + `SessionStore.swift`)**: "
        "Recording a new snapshot after `undo()` must clear the redo stack, and `undo()` / `redo()` "
        "must restore both `sessions` AND `selectedSessionID` cleanly.\n"
        "3. **Pinned-only filter & batch archive (`FilterEngine.swift`, `SessionStore.swift`, `SessionQueueView.swift`)**: "
        "Add `showPinnedOnly: Bool` filtering (excluding archived sessions unless `includeArchived == true`), "
        "implement `archiveCompleted()` on `SessionStore` (pushing an undo snapshot before mutating and clearing "
        "`selectedSessionID` if the selected item was archived), and wire the pinned-only toggle + Archive Completed "
        "button into `SessionQueueView` (under `#if canImport(SwiftUI)`).\n\n"
        "Run `swift test` (and `swift build` on macOS) to verify everything compiles and passes."
    ),
}

FILES: dict[str, str] = {
    "Package.swift": """// swift-tools-version: 5.9
import PackageDescription

let package = Package(
    name: "SessionMonitorKit",
    platforms: [.macOS(.v14), .iOS(.v17)],
    products: [
        .library(name: "SessionMonitorKit", targets: ["SessionMonitorKit"]),
    ],
    targets: [
        .target(name: "SessionMonitorKit"),
        .testTarget(name: "SessionMonitorKitTests", dependencies: ["SessionMonitorKit"]),
    ]
)
""",
    "Sources/SessionMonitorKit/Models.swift": """import Foundation

public enum SessionStatus: String, Sendable, Equatable, Codable {
    case queued
    case running
    case completed
    case failed
}

public struct AgentSession: Identifiable, Sendable, Equatable, Codable {
    public let id: String
    public var title: String
    public var status: SessionStatus
    public var pinned: Bool
    public var archived: Bool
    public var tokensUsed: Int

    public init(
        id: String,
        title: String,
        status: SessionStatus = .queued,
        pinned: Bool = false,
        archived: Bool = false,
        tokensUsed: Int = 0
    ) {
        self.id = id
        self.title = title
        self.status = status
        self.pinned = pinned
        self.archived = archived
        self.tokensUsed = tokensUsed
    }
}
""",
    "Sources/SessionMonitorKit/FilterEngine.swift": """import Foundation

public struct SessionFilter: Sendable, Equatable {
    public var query: String
    public var showPinnedOnly: Bool
    public var includeArchived: Bool

    public init(query: String = "", showPinnedOnly: Bool = false, includeArchived: Bool = false) {
        self.query = query
        self.showPinnedOnly = showPinnedOnly
        self.includeArchived = includeArchived
    }
}

public enum FilterEngine {
    public static func apply(sessions: [AgentSession], filter: SessionFilter) -> [AgentSession] {
        let needle = filter.query.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return sessions.filter { session in
            // TODO: respect `filter.includeArchived` and `filter.showPinnedOnly`.
            if !needle.isEmpty && !session.title.lowercased().contains(needle) {
                return false
            }
            return true
        }
    }
}
""",
    "Sources/SessionMonitorKit/UndoStack.swift": """import Foundation

public struct UndoStack<State: Equatable>: Sendable {
    private var past: [State] = []
    private var future: [State] = []

    public init() {}

    public var canUndo: Bool { !past.isEmpty }
    public var canRedo: Bool { !future.isEmpty }

    public mutating func record(_ snapshot: State) {
        past.append(snapshot)
        // BUG: forgets to clear `future` redo branch when a new edit occurs!
    }

    public mutating func undo(current: State) -> State? {
        guard let prev = past.popLast() else { return nil }
        future.append(current)
        return prev
    }

    public mutating func redo(current: State) -> State? {
        guard let next = future.popLast() else { return nil }
        past.append(current)
        return next
    }
}
""",
    "Sources/SessionMonitorKit/SessionStore.swift": """import Foundation

public struct SessionSnapshot: Equatable, Sendable {
    public let sessions: [AgentSession]
    public let selectedSessionID: String?

    public init(sessions: [AgentSession], selectedSessionID: String?) {
        self.sessions = sessions
        self.selectedSessionID = selectedSessionID
    }
}

@MainActor
public final class SessionStore {
    public private(set) var sessions: [AgentSession]
    public var selectedSessionID: String?
    public var filter: SessionFilter
    public private(set) var searchResults: [AgentSession]
    public private(set) var lastAppliedQuery: String = ""

    private var undoStack = UndoStack<SessionSnapshot>()

    public init(sessions: [AgentSession] = [], filter: SessionFilter = SessionFilter()) {
        self.sessions = sessions
        self.filter = filter
        self.searchResults = FilterEngine.apply(sessions: sessions, filter: filter)
    }

    public var visibleSessions: [AgentSession] {
        FilterEngine.apply(sessions: sessions, filter: filter)
    }

    public var canUndo: Bool { undoStack.canUndo }
    public var canRedo: Bool { undoStack.canRedo }

    public func togglePin(id: String) {
        guard let idx = sessions.firstIndex(where: { $0.id == id }) else { return }
        undoStack.record(SessionSnapshot(sessions: sessions, selectedSessionID: selectedSessionID))
        sessions[idx].pinned.toggle()
    }

    /// Archives all non-archived `.completed` sessions; returns how many sessions were archived.
    @discardableResult
    public func archiveCompleted() -> Int {
        // TODO: push undo snapshot, archive completed sessions, clear selectedSessionID if archived.
        return 0
    }

    @discardableResult
    public func undo() -> Bool {
        let cur = SessionSnapshot(sessions: sessions, selectedSessionID: selectedSessionID)
        guard let prev = undoStack.undo(current: cur) else { return false }
        sessions = prev.sessions
        // BUG: does not restore `selectedSessionID`!
        return true
    }

    @discardableResult
    public func redo() -> Bool {
        let cur = SessionSnapshot(sessions: sessions, selectedSessionID: selectedSessionID)
        guard let next = undoStack.redo(current: cur) else { return false }
        sessions = next.sessions
        // BUG: does not restore `selectedSessionID`!
        return true
    }

    /// Executes an async search fetcher and applies its results only if this call is still the latest query.
    public func applySearch(
        query: String,
        fetcher: @escaping @Sendable (String) async -> [AgentSession]
    ) async {
        // BUG: out-of-order slower query can overwrite a newer query's results!
        let fetched = await fetcher(query)
        self.lastAppliedQuery = query
        self.searchResults = fetched
    }
}
""",
    "Sources/SessionMonitorKit/SessionQueueView.swift": """#if canImport(SwiftUI)
import SwiftUI

@MainActor
public struct SessionQueueView: View {
    public let store: SessionStore
    @State private var pinnedOnly: Bool = false

    public init(store: SessionStore) {
        self.store = store
    }

    public var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack {
                Toggle("Pinned Only", isOn: $pinnedOnly)
                    .onChange(of: pinnedOnly) { _, newValue in
                        store.filter.showPinnedOnly = newValue
                    }
                Spacer()
                Button("Archive Completed") {
                    store.archiveCompleted()
                }
                Button("Undo") {
                    store.undo()
                }
                .disabled(!store.canUndo)
            }
            List(store.visibleSessions) { session in
                HStack {
                    Text(session.title)
                    Spacer()
                    Text(session.status.rawValue)
                        .font(.caption)
                }
            }
        }
        .padding()
    }
}
#endif
""",
    "Tests/SessionMonitorKitTests/SmokeTests.swift": """import XCTest
@testable import SessionMonitorKit

final class SmokeTests: XCTestCase {
    @MainActor
    func testInitialVisibleSessions() {
        let store = SessionStore(sessions: [
            AgentSession(id: "1", title: "Refactor LSP", status: .running, pinned: true),
            AgentSession(id: "2", title: "Bench S4", status: .completed, pinned: false),
        ])
        XCTAssertEqual(store.visibleSessions.count, 2)
    }
}
""",
}

HIDDEN_GRADING_TEST = """import XCTest
@testable import SessionMonitorKit

final class HiddenGradingTests: XCTestCase {
    @MainActor
    func testOutOfOrderSearchDiscardsStaleResult() async {
        let store = SessionStore()
        let first = Task {
            await store.applySearch(query: "slow-old") { _ in
                try? await Task.sleep(nanoseconds: 120_000_000)
                return [AgentSession(id: "stale", title: "Stale")]
            }
        }
        try? await Task.sleep(nanoseconds: 20_000_000)
        let second = Task {
            await store.applySearch(query: "fast-new") { _ in
                return [AgentSession(id: "fresh", title: "Fresh")]
            }
        }
        await second.value
        await first.value

        XCTAssertEqual(store.lastAppliedQuery, "fast-new")
        XCTAssertEqual(store.searchResults.map(\\.id), ["fresh"])
    }

    @MainActor
    func testUndoRedoClearsRedoBranchAndRestoresSelection() {
        let store = SessionStore(sessions: [
            AgentSession(id: "1", title: "A", status: .completed, pinned: false),
            AgentSession(id: "2", title: "B", status: .running, pinned: false),
        ])
        store.selectedSessionID = "1"
        let archived = store.archiveCompleted()
        XCTAssertEqual(archived, 1)
        XCTAssertNil(store.selectedSessionID, "archiving selected session must clear selection")
        XCTAssertEqual(store.visibleSessions.map(\\.id), ["2"])

        XCTAssertTrue(store.undo())
        XCTAssertEqual(store.selectedSessionID, "1", "undo must restore selectedSessionID")
        XCTAssertEqual(store.visibleSessions.map(\\.id), ["1", "2"])
        XCTAssertTrue(store.canRedo)

        // New edit after undo must clear redo stack!
        store.togglePin(id: "2")
        XCTAssertFalse(store.canRedo, "new mutation after undo must clear redo branch")
    }

    @MainActor
    func testPinnedOnlyAndArchivedFiltering() {
        let store = SessionStore(sessions: [
            AgentSession(id: "1", title: "Alpha", status: .running, pinned: true, archived: false),
            AgentSession(id: "2", title: "Alpha Beta", status: .completed, pinned: false, archived: false),
            AgentSession(id: "3", title: "Alpha Old", status: .completed, pinned: true, archived: true),
        ])
        store.filter = SessionFilter(query: "alpha", showPinnedOnly: true, includeArchived: false)
        XCTAssertEqual(store.visibleSessions.map(\\.id), ["1"])

        store.filter.includeArchived = true
        XCTAssertEqual(store.visibleSessions.map(\\.id), ["1", "3"])
    }
}
"""


def prepare(dst_dir: Path) -> Path:
    workspace = dst_dir / "SessionMonitorKit"
    for rel, content in FILES.items():
        p = workspace / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
    return workspace


def verify(workspace: Path, _target_dir: Path) -> tuple[bool | None, str]:
    if not shutil.which("swift"):
        return None, "skipped (swift toolchain not installed on this host)"

    hidden_path = workspace / "Tests" / "SessionMonitorKitTests" / "HiddenGradingTests.swift"
    hidden_path.parent.mkdir(parents=True, exist_ok=True)
    hidden_path.write_text(HIDDEN_GRADING_TEST, encoding="utf-8")
    try:
        res = subprocess.run(
            ["swift", "test"],
            cwd=str(workspace),
            capture_output=True,
            text=True,
            timeout=180,
        )
    except subprocess.TimeoutExpired:
        return False, "swift test verification timed out"
    out = res.stdout + "\n" + res.stderr
    if res.returncode != 0:
        tail = out.strip().splitlines()[-8:]
        return False, "swift test failed: " + " | ".join(tail)[:220]
    if "HiddenGradingTests" not in out:
        return False, "HiddenGradingTests did not execute"
    mode = "macOS Swift+SwiftUI" if platform.system() == "Darwin" else "Linux pure-Swift"
    return True, f"pass ({mode}, smoke + 3/3 hidden tests)"
