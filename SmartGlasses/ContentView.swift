// ContentView.swift
import SwiftUI
import UIKit

// MARK: - Root view
struct ContentView: View {
    @StateObject private var vm = DetectorViewModel()
    @State private var showSettings = false

    var body: some View {
        NavigationView {
            ScrollView {
                VStack(spacing: 16) {
                    CameraCardView(vm: vm)
                    StatusCardView(vm: vm)
                    DetectionDetailCards(vm: vm)
                    ThresholdCardView(vm: vm)
                    ControlButtons(vm: vm)
                }
                .padding(16)
            }
            .background(Color(.systemGroupedBackground))
            .navigationTitle("Deteksi Kendaraan")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItemGroup(placement: .navigationBarTrailing) {
                    Button { vm.refreshStream() } label: {
                        Image(systemName: "arrow.clockwise")
                    }
                    Button { showSettings = true } label: {
                        Image(systemName: "gearshape")
                    }
                }
            }
            .sheet(isPresented: $showSettings) {
                SettingsSheet(vm: vm)
            }
        }
        .onAppear {
            DispatchQueue.main.asyncAfter(deadline: .now() + 0.5) {
                vm.startDetection()
            }
        }
    }
}

// MARK: - Camera card
struct CameraCardView: View {
    @ObservedObject var vm: DetectorViewModel

    var statsText: String {
        vm.lastProcessingMs > 0
            ? "\(vm.streamFPS) FPS | Frame: \(vm.lastProcessingMs) ms"
            : "Menghitung..."
    }

    var body: some View {
        ZStack(alignment: .topLeading) {
            Group {
                if let img = vm.streamImage {
                    Image(uiImage: img)
                        .resizable()
                        .scaledToFill()
                } else {
                    Color(.systemGray5)
                        .overlay(
                            VStack(spacing: 12) {
                                Image(systemName: "videocam.slash")
                                    .font(.system(size: 48))
                                    .foregroundColor(.red)
                                Text("Stream tidak tampil")
                                    .font(.callout.weight(.medium))
                                    .foregroundColor(.red)
                            }
                        )
                }
            }
            .frame(maxWidth: .infinity)
            .aspectRatio(4/3, contentMode: .fit)
            .clipped()

            BoundingBoxOverlay(detections: vm.detections,
                               distances: vm.lastDistance)
                .frame(maxWidth: .infinity)
                .aspectRatio(4/3, contentMode: .fit)
                .allowsHitTesting(false)

            Text(statsText)
                .font(.system(size: 12, weight: .bold))
                .foregroundColor(.white)
                .padding(.horizontal, 8).padding(.vertical, 4)
                .background(Color.black.opacity(0.65))
                .cornerRadius(8)
                .padding(8)

            if !vm.detections.isEmpty {
                Text("\(vm.detections.count) objek")
                    .font(.system(size: 12, weight: .bold))
                    .foregroundColor(.white)
                    .padding(.horizontal, 8).padding(.vertical, 4)
                    .background(Color.blue.opacity(0.8))
                    .cornerRadius(8)
                    .frame(maxWidth: .infinity, alignment: .trailing)
                    .padding(8)
            }
        }
        .cornerRadius(16)
        .shadow(radius: 8, y: 2)
    }
}

// MARK: - Bounding box overlay
struct BoundingBoxOverlay: UIViewRepresentable {
    let detections: [Detection]
    let distances:  [String: Float]

    func makeUIView(context: Context) -> DetectionOverlayUIView { DetectionOverlayUIView() }

    func updateUIView(_ uiView: DetectionOverlayUIView, context: Context) {
        uiView.update(detections: detections, distances: distances)
    }
}

final class DetectionOverlayUIView: UIView {
    private var detections: [Detection]     = []
    private var distances:  [String: Float] = [:]
    private let colors: [String: UIColor]   = ["mobil": .cyan, "motor": .orange]

    override init(frame: CGRect) {
        super.init(frame: frame)
        backgroundColor = .clear
        isOpaque        = false
    }
    required init?(coder: NSCoder) { fatalError() }

    func update(detections: [Detection], distances: [String: Float]) {
        self.detections = detections
        self.distances  = distances
        setNeedsDisplay()
    }

    override func draw(_ rect: CGRect) {
        guard let ctx = UIGraphicsGetCurrentContext() else { return }
        ctx.clear(rect)

        let streamRatio: CGFloat = 4.0 / 3.0
        let canvasRatio = rect.width / rect.height
        let drawW, drawH, offsetX, offsetY: CGFloat
        if canvasRatio > streamRatio {
            drawH = rect.height; drawW = drawH * streamRatio
            offsetX = (rect.width - drawW) / 2; offsetY = 0
        } else {
            drawW = rect.width; drawH = drawW / streamRatio
            offsetX = 0; offsetY = (rect.height - drawH) / 2
        }

        for det in detections {
            let color = colors[det.label] ?? .red
            let box   = CGRect(
                x: offsetX + CGFloat(det.x1) * drawW,
                y: offsetY + CGFloat(det.y1) * drawH,
                width:  CGFloat(det.x2 - det.x1) * drawW,
                height: CGFloat(det.y2 - det.y1) * drawH
            )
            ctx.setStrokeColor(color.cgColor)
            ctx.setLineWidth(3)
            ctx.addPath(UIBezierPath(roundedRect: box, cornerRadius: 4).cgPath)
            ctx.strokePath()

            let dist  = distances[det.label]
            let txt   = dist != nil
                ? "\(det.label) \(Int(det.conf*100))% | \(String(format:"%.1f",dist!))m"
                : "\(det.label) \(Int(det.conf*100))%"
            let attrs: [NSAttributedString.Key: Any] = [
                .font:            UIFont.boldSystemFont(ofSize: 13),
                .foregroundColor: UIColor.white,
                .backgroundColor: color.withAlphaComponent(0.75)
            ]
            let str  = NSAttributedString(string: txt, attributes: attrs)
            str.draw(at: CGPoint(x: box.minX, y: box.minY - str.size().height - 2))
        }
    }
}

// MARK: - Status card
struct StatusCardView: View {
    @ObservedObject var vm: DetectorViewModel

    private var iconName: String {
        if vm.status.contains("Bahaya")     { return "exclamationmark.triangle.fill" }
        if vm.status.contains("Peringatan") { return "info.circle.fill" }
        if vm.status.contains("Terdeteksi") { return "checkmark.circle.fill" }
        return "magnifyingglass"
    }

    var body: some View {
        HStack(spacing: 16) {
            Image(systemName: iconName)
                .font(.system(size: 28))
                .foregroundColor(vm.statusColor)
                .frame(width: 52, height: 52)
                .background(vm.statusColor.opacity(0.15))
                .cornerRadius(10)
            VStack(alignment: .leading, spacing: 4) {
                Text("Status")
                    .font(.caption.weight(.medium))
                    .foregroundColor(.secondary)
                Text(vm.status)
                    .font(.subheadline.weight(.semibold))
                    .lineLimit(2)
            }
            Spacer()
        }
        .padding(16)
        .background(Color(.secondarySystemGroupedBackground))
        .cornerRadius(12)
    }
}

// MARK: - Per-detection detail cards
struct DetectionDetailCards: View {
    @ObservedObject var vm: DetectorViewModel
    var body: some View {
        ForEach(vm.detections) { det in
            DetectionDetailCard(detection: det, vm: vm)
        }
    }
}

struct DetectionDetailCard: View {
    let detection: Detection
    @ObservedObject var vm: DetectorViewModel

    private var dist: Float?      { vm.lastDistance[detection.label] }
    private var cardColor: Color  {
        guard let d = dist else { return .gray }
        return vm.swiftColor(d)
    }
    private var distText: String  {
        guard let d = dist else { return "-- m" }
        return String(format: "%.1f m", d)
    }
    private var catText: String   {
        guard let d = dist else { return "--" }
        return vm.distanceCategory(d)
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack(spacing: 8) {
                Circle().fill(cardColor).frame(width: 10, height: 10)
                Text("Detail Deteksi — \(detection.label)")
                    .font(.subheadline.weight(.medium))
                    .foregroundColor(.secondary)
            }
            HStack {
                VStack(alignment: .leading, spacing: 4) {
                    Text("Jenis").font(.caption).foregroundColor(.secondary)
                    Text(detection.label.uppercased())
                        .font(.callout.weight(.bold)).foregroundColor(.blue)
                }
                Spacer()
                VStack(alignment: .center, spacing: 4) {
                    Text("Confidence").font(.caption).foregroundColor(.secondary)
                    Text("\(Int(detection.conf * 100))%")
                        .font(.callout.weight(.bold)).foregroundColor(.yellow)
                }
                Spacer()
                VStack(alignment: .trailing, spacing: 4) {
                    Text("Jarak").font(.caption).foregroundColor(.secondary)
                    Text(distText).font(.callout.weight(.bold)).foregroundColor(cardColor)
                }
            }
            HStack {
                Spacer()
                Text(catText)
                    .font(.caption.weight(.semibold))
                    .foregroundColor(cardColor)
                    .padding(.horizontal, 12).padding(.vertical, 6)
                    .overlay(RoundedRectangle(cornerRadius: 8).stroke(cardColor, lineWidth: 2))
                    .background(cardColor.opacity(0.1))
                    .cornerRadius(8)
            }
        }
        .padding(16)
        .background(Color(.secondarySystemGroupedBackground))
        .cornerRadius(12)
    }
}

// MARK: - Threshold card
struct ThresholdCardView: View {
    @ObservedObject var vm: DetectorViewModel

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack {
                Text("Threshold Confidence").font(.subheadline.weight(.semibold))
                Spacer()
                VStack(alignment: .trailing, spacing: 4) {
                    Text("Manual: \(Int(vm.manualThreshold * 100))%")
                        .font(.system(size: 11, weight: .bold)).foregroundColor(.blue)
                        .padding(.horizontal, 8).padding(.vertical, 3)
                        .background(Color.blue.opacity(0.1)).cornerRadius(6)
                    Text("Adaptif: \(Int(vm.adaptiveThreshold * 100))%")
                        .font(.system(size: 11, weight: .bold)).foregroundColor(.orange)
                        .padding(.horizontal, 8).padding(.vertical, 3)
                        .background(Color.orange.opacity(0.1)).cornerRadius(6)
                }
            }
            Slider(value: Binding(
                get: { Double(vm.manualThreshold) },
                set: { vm.manualThreshold = Float($0); vm.adaptiveThreshold = Float($0) }
            ), in: 0...1)
            .accentColor(.blue)
        }
        .padding(16)
        .background(Color(.secondarySystemGroupedBackground))
        .cornerRadius(12)
    }
}

// MARK: - Control buttons
struct ControlButtons: View {
    @ObservedObject var vm: DetectorViewModel

    var body: some View {
        HStack(spacing: 12) {
            Button { vm.startDetection() } label: {
                Label("Mulai", systemImage: "play.fill")
                    .font(.callout.weight(.semibold))
                    .foregroundColor(.white)
                    .frame(maxWidth: .infinity)
                    .padding(.vertical, 14)
                    .background(
                        LinearGradient(
                            colors: [Color(red:0.15,green:0.39,blue:0.92),
                                     Color(red:0.15,green:0.39,blue:0.92).opacity(0.8)],
                            startPoint: .topLeading, endPoint: .bottomTrailing
                        )
                    )
                    .cornerRadius(12)
            }
            .disabled(vm.isDetecting)
            .opacity(vm.isDetecting ? 0.5 : 1.0)

            Button { vm.stopDetection() } label: {
                Label("Berhenti", systemImage: "stop.fill")
                    .font(.callout.weight(.semibold))
                    .foregroundColor(vm.isDetecting ? .red : .gray)
                    .frame(maxWidth: .infinity)
                    .padding(.vertical, 14)
                    .overlay(
                        RoundedRectangle(cornerRadius: 12)
                            .stroke(vm.isDetecting ? Color.red : Color.gray.opacity(0.4),
                                    lineWidth: 2)
                    )
            }
            .disabled(!vm.isDetecting)
        }
        .padding(.bottom, 8)
    }
}

// MARK: - Settings sheet
struct SettingsSheet: View {
    @ObservedObject var vm: DetectorViewModel
    @Environment(\.dismiss) private var dismiss
    @State private var ipInput: String = ""

    var body: some View {
        NavigationView {
            Form {
                Section {
                    HStack {
                        Image(systemName: "antenna.radiowaves.left.and.right")
                            .foregroundColor(.blue)
                        TextField("Alamat IP ESP32", text: $ipInput)
                            .keyboardType(.decimalPad)
                            .autocorrectionDisabled()
                    }
                } header: {
                    Text("Pengaturan Kamera ESP32")
                } footer: {
                    Text("Contoh: 192.168.1.100")
                }
            }
            .navigationTitle("Pengaturan")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) {
                    Button("Batal") { dismiss() }
                }
                ToolbarItem(placement: .confirmationAction) {
                    Button("Simpan") {
                        let t = ipInput.trimmingCharacters(in: .whitespaces)
                        if !t.isEmpty { vm.ip = t; vm.stopDetection() }
                        dismiss()
                    }
                }
            }
        }
        .onAppear { ipInput = vm.ip }
    }
}
