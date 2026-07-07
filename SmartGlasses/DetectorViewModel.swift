// DetectorViewModel.swift
import Foundation
import Combine
import SwiftUI
import CoreML
import Vision
import AVFoundation
import UIKit

// MARK: - Detection model
struct Detection: Identifiable, Equatable {
    let id    = UUID()
    var label: String
    var conf:  Float
    var x1, y1, x2, y2: Float
    var distance: Float?

    static func == (lhs: Detection, rhs: Detection) -> Bool { lhs.id == rhs.id }
}

// MARK: - Constants
private enum C {
    static let focalLength:        Float        = 230.0
    static let realWidthMotor:     Float        = 70.0
    static let realWidthMobil:     Float        = 170.0
    static let confGate:           Float        = 0.50
    static let iouThreshold:       Float        = 0.50
    static let numAnchors:         Int          = 1344
    static let inputSize:          Float        = 256.0
    static let emaAlpha:           Float        = 0.35
    static let distAlpha:          Float        = 0.35
    static let requiredConsecutive: Int         = 2
    static let gracePeriod:        TimeInterval = 2.0
    static let uiRefreshHz:        TimeInterval = 1.0 / 15.0
    static let ttsMinInterval:     TimeInterval = 2.0
    static let ttsMinDistDelta:    Float        = 1.0
}

// MARK: - ViewModel
final class DetectorViewModel: NSObject, ObservableObject {

    // ── Published (main thread only) ──────────────────────────────
    @Published var detections:        [Detection]    = []
    @Published var status:            String         = "Siap"
    @Published var statusColor:       Color          = .gray
    @Published var isDetecting:       Bool           = false
    @Published var lastProcessingMs:  Int            = 0
    @Published var manualThreshold:   Float          = 0.50
    @Published var adaptiveThreshold: Float          = 0.50
    @Published var streamImage:       UIImage?       = nil
    @Published var lastDistance:      [String:Float] = [:]
    @Published var streamFPS:         Int            = 0

    // ── IP ────────────────────────────────────────────────────────
    var ip: String {
        get { UserDefaults.standard.string(forKey: "camera_ip") ?? "172.20.10.2" }
        set { UserDefaults.standard.set(newValue, forKey: "camera_ip") }
    }

    // ── Pipeline flags (protected by stateQueue) ──────────────────
    // FIX: renamed from _isFetching etc. to bgFetching etc.
    // Underscore prefix clashes with @Published synthesized backing stores.
    private let stateQueue   = DispatchQueue(label: "com.sg.state")
    private var bgFetching   = false
    private var bgInferring  = false
    private var bgPendingJPEG: Data?

    private var isFetching: Bool {
        get { stateQueue.sync { bgFetching } }
        set { stateQueue.sync { bgFetching = newValue } }
    }
    private var isInferring: Bool {
        get { stateQueue.sync { bgInferring } }
        set { stateQueue.sync { bgInferring = newValue } }
    }

    // ── Timers (main RunLoop) ─────────────────────────────────────
    private var fetchTimer:  Timer?
    private var streamTimer: Timer?

    // ── HTTP session ──────────────────────────────────────────────
    private lazy var session: URLSession = {
        let cfg = URLSessionConfiguration.default
        cfg.timeoutIntervalForRequest  = 0.6
        cfg.timeoutIntervalForResource = 0.6
        // Completions run on a background OperationQueue, NOT main thread
        return URLSession(configuration: cfg,
                          delegate: nil,
                          delegateQueue: OperationQueue())
    }()

    // ── CoreML ────────────────────────────────────────────────────
    private var mlModel: VNCoreMLModel?

    // ── Detection bookkeeping (processQueue only) ─────────────────
    private var smoothedBoxes:     [String: Detection] = [:]
    private var consecutiveCount:  [String: Int]       = [:]
    private var lastSpokenDist:    [String: Float]     = [:]
    private var lastTtsTime:       [String: Date]      = [:]
    private var lastDetectionTime: Date?
    private var noDetectCount      = 0
    private var lastUiUpdate       = Date.distantPast

    // FPS tracking
    private var lastFrameTime: Date?
    private var fpsSamples = [Double]()

    // ── GCD queues ────────────────────────────────────────────────
    private let inferQueue   = DispatchQueue(label: "com.sg.infer",   qos: .userInteractive)
    private let processQueue = DispatchQueue(label: "com.sg.process", qos: .userInteractive)

    // ── TTS (main thread only) ────────────────────────────────────
    private let tts      = AVSpeechSynthesizer()
    private var ttsQueue = [String]()
    private var ttsBusy  = false

    // ── Background-safe copies of published values ────────────────
    // FIX: renamed from _adaptiveThreshold etc. to bgAdaptiveThreshold etc.
    // Swift auto-synthesises a stored property named _foo for @Published var foo,
    // so any manual _foo declaration causes "invalid redeclaration" errors.
    private var bgAdaptiveThreshold: Float          = 0.50
    private var bgManualThreshold:   Float          = 0.50
    private var bgDetections:        [Detection]    = []
    private var bgLastDistance:      [String:Float] = [:]

    private var cancellables = Set<AnyCancellable>()

    // MARK: - Init
    override init() {
        super.init()
        tts.delegate = self

        // Mirror slider changes into background-safe copy
        $manualThreshold
            .sink { [weak self] val in
                self?.processQueue.async { self?.bgManualThreshold = val }
            }
            .store(in: &cancellables)

        loadModel()
    }

    // MARK: - Model loading
    private func loadModel() {
        guard let url = Bundle.main.url(forResource: "best", withExtension: "mlmodelc")
                     ?? Bundle.main.url(forResource: "best", withExtension: "mlmodel") else {
            print("❌ CoreML model not found"); return
        }
        DispatchQueue.global(qos: .userInitiated).async { [weak self] in
            do {
                let cfg = MLModelConfiguration()
                cfg.computeUnits = .all
                let model   = try MLModel(contentsOf: url, configuration: cfg)
                let vnModel = try VNCoreMLModel(for: model)
                DispatchQueue.main.async { self?.mlModel = vnModel }
                print("✅ CoreML loaded (ANE+GPU+CPU)")
            } catch {
                print("❌ Model error: \(error)")
            }
        }
    }

    // MARK: - Start / Stop
    func startDetection() {
        guard !isDetecting else { return }
        isDetecting   = true
        bgFetching    = false
        bgInferring   = false
        noDetectCount = 0
        status        = "Deteksi dimulai"
        statusColor   = Color(UIColor.systemBlue)
        startInferenceLoop()
        startDisplayLoop()
    }

    func stopDetection() {
        isDetecting = false
        DispatchQueue.main.async { [weak self] in
            self?.fetchTimer?.invalidate();  self?.fetchTimer  = nil
            self?.streamTimer?.invalidate(); self?.streamTimer = nil
        }
        processQueue.async { [weak self] in
            self?.bgLastDistance.removeAll()
            self?.lastSpokenDist.removeAll()
            self?.smoothedBoxes.removeAll()
            self?.consecutiveCount.removeAll()
            self?.lastDetectionTime = nil
            self?.bgDetections = []
        }
        DispatchQueue.main.async { [weak self] in
            self?.lastDistance.removeAll()
            self?.detections  = []
            self?.streamImage = nil
            self?.status      = "Deteksi dihentikan"
            self?.statusColor = Color(UIColor.systemGray)
            self?.ttsQueue.removeAll()
            self?.tts.stopSpeaking(at: .immediate)
            self?.ttsBusy = false
        }
    }

    func refreshStream() {
        DispatchQueue.main.async { [weak self] in
            self?.streamTimer?.invalidate()
            self?.startDisplayLoop()
        }
    }

    // MARK: - Inference loop (~30 Hz)
    private func startInferenceLoop() {
        fetchTimer = Timer.scheduledTimer(withTimeInterval: 0.033,
                                          repeats: true) { [weak self] _ in
            self?.triggerInferenceFetch()
        }
    }

    private func triggerInferenceFetch() {
        guard isDetecting, !isFetching, !isInferring else { return }
        isFetching = true

        guard let url = URL(string: "http://\(ip)/capture") else {
            isFetching = false; return
        }
        session.dataTask(with: url) { [weak self] data, _, error in
            guard let self = self else { return }
            self.isFetching = false
            guard let data = data, error == nil, !self.isInferring else { return }
            self.stateQueue.sync { self.bgPendingJPEG = data }
            self.runInference()
        }.resume()
    }

    // MARK: - Display loop (~15 Hz)
    private func startDisplayLoop() {
        streamTimer = Timer.scheduledTimer(withTimeInterval: 0.066,
                                           repeats: true) { [weak self] _ in
            self?.triggerDisplayFetch()
        }
    }

    private func triggerDisplayFetch() {
        guard isDetecting,
              let url = URL(string: "http://\(ip)/capture") else { return }
        session.dataTask(with: url) { [weak self] data, _, _ in
            guard let self = self, let data = data else { return }

            // FPS tracking
            let now = Date()
            if let last = self.lastFrameTime {
                let delta = now.timeIntervalSince(last)
                if delta > 0 {
                    self.fpsSamples.append(1.0 / delta)
                    if self.fpsSamples.count > 10 { self.fpsSamples.removeFirst() }
                    let avg = Int(self.fpsSamples.reduce(0,+) / Double(self.fpsSamples.count))
                    DispatchQueue.main.async { self.streamFPS = avg }
                }
            }
            self.lastFrameTime = now

            if let img = UIImage(data: data) {
                DispatchQueue.main.async { self.streamImage = img }
            }
        }.resume()
    }

    // MARK: - CoreML inference
    private func runInference() {
        let jpeg: Data? = stateQueue.sync { bgPendingJPEG }
        guard let jpeg = jpeg,
              let model = mlModel,
              let cgImage = UIImage(data: jpeg)?.cgImage else {
            isInferring = false; return
        }
        stateQueue.sync { bgPendingJPEG = nil }
        isInferring = true

        let start = Date()
        inferQueue.async { [weak self] in
            guard let self = self else { return }
            defer { self.isInferring = false }

            let request = VNCoreMLRequest(model: model) { [weak self] req, _ in
                guard let self = self,
                      let results = req.results,
                      let obs     = results.first as? VNCoreMLFeatureValueObservation,
                      let arr     = obs.featureValue.multiArrayValue else { return }

                let elapsed    = Int(Date().timeIntervalSince(start) * 1000)
                let candidates = self.parseAnchors(arr)
                let detected   = self.perClassNMS(candidates)
                self.processQueue.async { self.integrate(detected, elapsedMs: elapsed) }
            }
            request.imageCropAndScaleOption = .scaleFill
            try? VNImageRequestHandler(cgImage: cgImage, options: [:]).perform([request])
        }
    }

    // MARK: - Anchor parsing
    private func parseAnchors(_ arr: MLMultiArray) -> [Detection] {
        let n   = C.numAnchors
        let ptr = UnsafeMutablePointer<Float32>(OpaquePointer(arr.dataPointer))
        var out = [Detection]()
        out.reserveCapacity(16)

        for i in 0..<n {
            let sMobil = ptr[4 * n + i]
            let sMotor = ptr[5 * n + i]
            for (score, label) in [(sMobil, "mobil"), (sMotor, "motor")] {
                guard score >= C.confGate else { continue }
                let cx = ptr[0 * n + i] / C.inputSize
                let cy = ptr[1 * n + i] / C.inputSize
                let w  = ptr[2 * n + i] / C.inputSize
                let h  = ptr[3 * n + i] / C.inputSize
                guard isValidBox(w: w, h: h) else { continue }
                out.append(Detection(label: label, conf: score,
                                     x1: cx-w/2, y1: cy-h/2,
                                     x2: cx+w/2, y2: cy+h/2))
            }
        }
        return out
    }

    private func isValidBox(w: Float, h: Float) -> Bool {
        guard w >= 0.05, h >= 0.05 else { return false }
        let ar = w / h
        return ar >= 0.4 && ar <= 4.0 && w * h <= 0.50
    }

    // MARK: - Per-class NMS
    private func perClassNMS(_ boxes: [Detection]) -> [Detection] {
        var byClass = [String: [Detection]]()
        for b in boxes { byClass[b.label, default: []].append(b) }
        var kept = [Detection]()
        for (_, cls) in byClass {
            var remaining = cls.sorted { $0.conf > $1.conf }
            while !remaining.isEmpty {
                let best = remaining.removeFirst()
                kept.append(best)
                remaining.removeAll { iou(best, $0) > C.iouThreshold }
            }
        }
        return kept.sorted { $0.conf > $1.conf }
    }

    private func iou(_ a: Detection, _ b: Detection) -> Float {
        let ix1   = max(a.x1, b.x1), iy1 = max(a.y1, b.y1)
        let ix2   = min(a.x2, b.x2), iy2 = min(a.y2, b.y2)
        let inter = max(0, ix2-ix1) * max(0, iy2-iy1)
        let union = (a.x2-a.x1)*(a.y2-a.y1) + (b.x2-b.x1)*(b.y2-b.y1) - inter
        return union > 0 ? inter/union : 0
    }

    // MARK: - Integration (runs on processQueue — never on main)
    private func integrate(_ detected: [Detection], elapsedMs: Int) {
        // Use bgAdaptiveThreshold / bgManualThreshold — NOT the @Published vars
        let adaptMin = max(0, bgManualThreshold - 0.10)
        let adaptMax = min(1, bgManualThreshold + 0.10)
        let filtered = detected.filter { $0.conf >= bgAdaptiveThreshold }

        if filtered.isEmpty {
            noDetectCount += 1
            if noDetectCount >= 3 {
                bgAdaptiveThreshold = max(adaptMin, bgAdaptiveThreshold - 0.03)
            }
        } else {
            noDetectCount       = 0
            bgAdaptiveThreshold = min(adaptMax, bgAdaptiveThreshold + 0.02)
        }

        var bestByLabel = [String: Detection]()
        for d in filtered {
            if bestByLabel[d.label] == nil || d.conf > bestByLabel[d.label]!.conf {
                bestByLabel[d.label] = d
            }
        }
        for label in consecutiveCount.keys {
            if bestByLabel[label] == nil {
                consecutiveCount[label] = max(0, (consecutiveCount[label] ?? 0) - 1)
            }
        }

        var confirmed = [Detection]()
        for (label, var det) in bestByLabel {
            consecutiveCount[label] = (consecutiveCount[label] ?? 0) + 1
            if let prev = smoothedBoxes[label] {
                let a  = C.emaAlpha
                det.x1 = prev.x1*(1-a) + det.x1*a
                det.y1 = prev.y1*(1-a) + det.y1*a
                det.x2 = prev.x2*(1-a) + det.x2*a
                det.y2 = prev.y2*(1-a) + det.y2*a
            }
            smoothedBoxes[label] = det
            if (consecutiveCount[label] ?? 0) >= C.requiredConsecutive {
                confirmed.append(det)
            }
        }

        let now = Date()
        if !confirmed.isEmpty { lastDetectionTime = now }
        let withinGrace = lastDetectionTime.map {
            now.timeIntervalSince($0) < C.gracePeriod
        } ?? false

        let isGhost = confirmed.isEmpty
        // Use bgDetections (background copy) — NOT self.detections (@Published)
        var updated: [Detection] = isGhost
            ? (withinGrace ? bgDetections : [])
            : confirmed

        var newDist     = bgLastDistance
        var ttsMessages = [String]()

        for i in 0..<updated.count {
            let label = updated[i].label
            let boxW  = (updated[i].x2 - updated[i].x1) * C.inputSize
            guard boxW > 0 else { continue }

            let realW = label == "motor" ? C.realWidthMotor : C.realWidthMobil
            var distM = (realW * C.focalLength / boxW) / 100.0
            if let prev = newDist[label] {
                distM = prev * (1 - C.distAlpha) + distM * C.distAlpha
            }
            newDist[label]      = distM
            updated[i].distance = distM

            if !isGhost {
                let prevSpoken = lastSpokenDist[label]
                let lastTts    = lastTtsTime[label]
                let stale   = lastTts == nil || now.timeIntervalSince(lastTts!) >= C.ttsMinInterval
                let changed = prevSpoken == nil || abs(distM - prevSpoken!) > C.ttsMinDistDelta
                if stale && changed {
                    ttsMessages.append("\(label) di depan, jarak \(distanceCategory(distM))")
                    lastSpokenDist[label] = distM
                    lastTtsTime[label]    = now
                }
            }
        }

        // Save bg copies
        bgDetections   = updated
        bgLastDistance = newDist

        let shouldUpdate    = now.timeIntervalSince(lastUiUpdate) >= C.uiRefreshHz
        if shouldUpdate { lastUiUpdate = now }

        let snapAdaptive  = bgAdaptiveThreshold
        let snapUpdated   = updated
        let snapDist      = newDist
        let snapStop      = isGhost && !withinGrace

        // Push to main — only value-type snapshots, no @Published reads
        DispatchQueue.main.async { [weak self] in
            guard let self = self else { return }
            self.lastDistance      = snapDist
            self.lastProcessingMs  = elapsedMs
            self.adaptiveThreshold = snapAdaptive

            if snapStop {
                self.ttsQueue.removeAll()
                if self.tts.isSpeaking { self.tts.stopSpeaking(at: .immediate) }
                self.ttsBusy = false
            } else {
                for msg in ttsMessages { self.enqueueTTS(msg) }
            }

            if shouldUpdate {
                self.detections = snapUpdated
                self.updateStatus(snapUpdated)
            }
        }
    }

    private func updateStatus(_ dets: [Detection]) {
        guard !dets.isEmpty else {
            status      = "Tidak ada objek terdeteksi"
            statusColor = Color(UIColor.systemGray)
            return
        }
        let closest = dets.min { ($0.distance ?? .infinity) < ($1.distance ?? .infinity) }!
        let d       = closest.distance ?? 0
        let extra   = dets.count > 1 ? " (+\(dets.count-1) lainnya)" : ""
        status      = "Terdeteksi \(closest.label) — \(String(format:"%.1f",d)) m\(extra)"
        statusColor = swiftColor(d)
    }

    // MARK: - Helpers
    func distanceCategory(_ m: Float) -> String {
        m < 5 ? "Bahaya! Sangat dekat" : m < 15 ? "Peringatan: Dekat" : "Aman"
    }

    func swiftColor(_ m: Float) -> Color {
        m < 5  ? Color(UIColor.systemRed)
               : m < 15 ? Color(UIColor.systemOrange)
                         : Color(UIColor.systemGreen)
    }

    func uiColor(_ m: Float) -> UIColor {
        m < 5 ? .systemRed : m < 15 ? .systemOrange : .systemGreen
    }

    // MARK: - TTS (main thread only)
    private func enqueueTTS(_ text: String) {
        ttsQueue.append(text)
        if !ttsBusy { flushTTS() }
    }

    fileprivate func flushTTS() {
        guard !ttsQueue.isEmpty else { ttsBusy = false; return }
        ttsBusy = true
        let utt = AVSpeechUtterance(string: ttsQueue.removeFirst())
        utt.voice = AVSpeechSynthesisVoice(language: "id-ID")
        utt.rate  = 0.45
        tts.speak(utt)
    }
}

// MARK: - AVSpeechSynthesizerDelegate
extension DetectorViewModel: AVSpeechSynthesizerDelegate {
    nonisolated func speechSynthesizer(_ s: AVSpeechSynthesizer,
                                       didFinish u: AVSpeechUtterance) {
        DispatchQueue.main.async { [weak self] in self?.flushTTS() }
    }
    nonisolated func speechSynthesizer(_ s: AVSpeechSynthesizer,
                                       didCancel u: AVSpeechUtterance) {
        DispatchQueue.main.async { [weak self] in self?.flushTTS() }
    }
}
