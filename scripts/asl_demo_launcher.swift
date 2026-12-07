import AppKit
import AVFoundation
import Foundation

func fail(_ message: String) -> Never {
    let alert = NSAlert()
    alert.messageText = "Unable to open ASL Translation"
    alert.informativeText = message
    alert.alertStyle = .warning
    alert.runModal()
    exit(1)
}

let root = Bundle.main.bundleURL.deletingLastPathComponent().deletingLastPathComponent()
let python = root.appendingPathComponent(".venv/bin/python")
if !FileManager.default.isExecutableFile(atPath: python.path) {
    fail("The project environment was not found at \(python.path). Keep this app in the project's dist folder and follow the README setup instructions.")
}
let authorization = AVCaptureDevice.authorizationStatus(for: .video)
if authorization == .notDetermined {
    let finished = DispatchSemaphore(value: 0)
    AVCaptureDevice.requestAccess(for: .video) { _ in finished.signal() }
    while finished.wait(timeout: .now() + 0.1) == .timedOut {
        RunLoop.current.run(until: Date(timeIntervalSinceNow: 0.05))
    }
}
if AVCaptureDevice.authorizationStatus(for: .video) != .authorized {
    fail("Allow ASL Translation to use the camera in System Settings → Privacy & Security → Camera, then reopen the app.")
}
let process = Process()
process.executableURL = python
process.arguments = ["-m", "asl_translate.desktop"]
process.currentDirectoryURL = root
let logs = root.appendingPathComponent("logs")
try? FileManager.default.createDirectory(at: logs, withIntermediateDirectories: true)
let logPath = logs.appendingPathComponent("desktop-app.log")
FileManager.default.createFile(atPath: logPath.path, contents: nil)
let log = try? FileHandle(forWritingTo: logPath)
if let log {
    try? log.truncate(atOffset: 0)
    process.standardOutput = log
    process.standardError = log
}
do {
    try process.run()
    process.waitUntilExit()
    if process.terminationStatus != 0 {
        let details = (try? String(contentsOf: logPath, encoding: .utf8)) ?? ""
        fail("The demo exited with an error. See \(logPath.path).\n\n\(details.suffix(1500))")
    }
} catch {
    fail("Could not start the demo: \(error.localizedDescription)")
}
