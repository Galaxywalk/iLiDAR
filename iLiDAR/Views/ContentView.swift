import SwiftUI
import UIKit

enum PreviewMode: String, CaseIterable {
    case overlay2D = "2D"
    case pointCloud3D = "3D"
}

struct ContentView: View {
    @StateObject private var manager = CameraManager()

    var body: some View {
        MainStreamView(manager: manager, transport: manager.transport)
            .onAppear {
                UIApplication.shared.isIdleTimerDisabled = true
            }
            .onDisappear {
                UIApplication.shared.isIdleTimerDisabled = false
            }
    }
}

private struct MainStreamView: View {
    @ObservedObject var manager: CameraManager
    @ObservedObject var transport: StreamTransport

    @State private var previewMode: PreviewMode = .overlay2D
    @State private var minDepth: Float = 0.1
    @State private var maxDepth: Float = 5.0
    @State private var showingSettings = false

    // 3D Point Cloud interactive camera state
    @State private var yaw: Float = 0.0
    @State private var pitch: Float = 0.0
    @State private var dragStartYaw: Float = 0.0
    @State private var dragStartPitch: Float = 0.0
    @State private var zoom: Float = 1.0
    @State private var baseZoom: Float = 1.0

    var body: some View {
        ZStack {
            Color.black.ignoresSafeArea()

            VStack(spacing: 0) {
                ZStack(alignment: .top) {
                    viewportContent
                    statusHUD
                }
                .frame(maxWidth: .infinity, maxHeight: .infinity)

                bottomBar
            }
        }
        .sheet(isPresented: $showingSettings) {
            SettingsSheet(
                manager: manager,
                transport: transport,
                minDepth: $minDepth,
                maxDepth: $maxDepth
            )
        }
    }

    @ViewBuilder
    private var viewportContent: some View {
        if let error = manager.errorMessage {
            VStack(spacing: 12) {
                Image(systemName: "exclamationmark.triangle.fill")
                    .font(.system(size: 44))
                    .foregroundColor(.orange)
                Text("LiDAR Unavailable")
                    .font(.headline)
                    .foregroundColor(.white)
                Text(error)
                    .font(.caption)
                    .foregroundColor(.secondary)
                    .multilineTextAlignment(.center)
                    .padding(.horizontal, 32)
            }
        } else if manager.dataAvailable {
            switch previewMode {
            case .overlay2D:
                DepthOverlay(manager: manager, maxDepth: $maxDepth, minDepth: $minDepth)
                    .aspectRatio(
                        calcAspect(orientation: viewOrientation, texture: manager.capturedData.depth),
                        contentMode: .fit
                    )
                    .clipped()
            case .pointCloud3D:
                MetalPointCloudView(
                    rotationAngle: 0,
                    maxDepth: $maxDepth,
                    minDepth: $minDepth,
                    yaw: yaw,
                    pitch: pitch,
                    zoom: zoom,
                    capturedData: manager.capturedData
                )
                .gesture(
                    DragGesture()
                        .onChanged { value in
                            yaw = dragStartYaw + Float(value.translation.width) * 0.008
                            pitch = max(-1.2, min(1.2, dragStartPitch + Float(value.translation.height) * 0.008))
                        }
                        .onEnded { _ in
                            dragStartYaw = yaw
                            dragStartPitch = pitch
                        }
                )
                .simultaneousGesture(
                    MagnificationGesture()
                        .onChanged { scale in
                            zoom = max(0.4, min(4.0, baseZoom * Float(scale)))
                        }
                        .onEnded { _ in
                            baseZoom = zoom
                        }
                )
                .onTapGesture(count: 2) {
                    yaw = 0
                    pitch = 0
                    dragStartYaw = 0
                    dragStartPitch = 0
                    zoom = 1.0
                    baseZoom = 1.0
                }
            }
        } else {
            VStack(spacing: 12) {
                ProgressView()
                    .tint(.white)
                Text("Initializing LiDAR...")
                    .font(.subheadline)
                    .foregroundColor(.secondary)
            }
        }
    }

    private var statusHUD: some View {
        HStack(alignment: .top) {
            VStack(alignment: .leading, spacing: 6) {
                HStack(spacing: 6) {
                    Circle()
                        .fill(statusColor)
                        .frame(width: 8, height: 8)
                    Text(statusTitle)
                        .font(.caption.monospaced().weight(.semibold))
                        .foregroundColor(.white)
                }
                .padding(.horizontal, 10)
                .padding(.vertical, 6)
                .background(.ultraThinMaterial, in: Capsule())

                if transport.state.isConnected && manager.isStreamingEnabled {
                    Text(String(format: "%.1f FPS · %.2f MB/s%@",
                                transport.sentFPS,
                                transport.throughputMBps,
                                manager.useLZ4Compression ? " · LZ4" : ""))
                        .font(.caption2.monospaced())
                        .foregroundColor(.green)
                        .padding(.horizontal, 10)
                        .padding(.vertical, 5)
                        .background(.ultraThinMaterial, in: Capsule())
                }
            }
            Spacer()
        }
        .padding(.horizontal, 16)
        .padding(.top, 12)
    }

    private var statusTitle: String {
        let base: String
        switch transport.state {
        case .listening(let port):
            if let ip = transport.localIPAddress {
                base = "LISTEN \(ip):\(port)"
            } else {
                base = "LISTEN :\(port)"
            }
        default:
            base = transport.state.badgeText
        }
        #if targetEnvironment(simulator)
        return "SIM · \(base)"
        #else
        return base
        #endif
    }

    private var statusColor: Color {
        switch transport.state {
        case .connected:
            return manager.isStreamingEnabled ? .green : .yellow
        case .listening:
            return .cyan
        case .connecting:
            return .orange
        case .idle:
            return .gray
        case .failed:
            return .red
        }
    }

    private var bottomBar: some View {
        HStack(spacing: 12) {
            ControlPill(
                icon: previewMode == .overlay2D ? "photo.stack" : "cube.fill",
                label: previewMode == .overlay2D ? "2D RGB-D" : "3D Cloud",
                active: true,
                tint: previewMode == .overlay2D ? .cyan : .purple
            ) {
                previewMode = (previewMode == .overlay2D) ? .pointCloud3D : .overlay2D
            }

            ControlPill(
                icon: "waveform.path.ecg",
                label: "Smooth",
                active: manager.isFilteringDepth,
                tint: .blue
            ) {
                manager.isFilteringDepth.toggle()
            }

            ControlPill(
                icon: manager.isStreamingEnabled ? "dot.radiowaves.left.and.right" : "pause.circle",
                label: manager.isStreamingEnabled ? "Stream ON" : "Paused",
                active: manager.isStreamingEnabled,
                tint: .green
            ) {
                manager.isStreamingEnabled.toggle()
            }

            ControlPill(
                icon: "slider.horizontal.3",
                label: "Config",
                active: false,
                tint: .white
            ) {
                transport.refreshNetworkInfo()
                showingSettings = true
            }
        }
        .padding(.horizontal, 16)
        .padding(.vertical, 12)
        .background(Color(.secondarySystemBackground).opacity(0.95))
    }
}

private struct ControlPill: View {
    let icon: String
    let label: String
    let active: Bool
    let tint: Color
    let action: () -> Void

    var body: some View {
        Button(action: action) {
            VStack(spacing: 4) {
                Image(systemName: icon)
                    .font(.system(size: 18, weight: .semibold))
                Text(label)
                    .font(.caption2.weight(.medium))
            }
            .foregroundColor(active ? tint : .secondary)
            .frame(maxWidth: .infinity)
            .padding(.vertical, 8)
            .background(
                RoundedRectangle(cornerRadius: 10)
                    .fill(active ? tint.opacity(0.16) : Color.clear)
            )
        }
        .buttonStyle(.plain)
    }
}

private struct SettingsSheet: View {
    @ObservedObject var manager: CameraManager
    @ObservedObject var transport: StreamTransport
    @Binding var minDepth: Float
    @Binding var maxDepth: Float

    @Environment(\.dismiss) private var dismiss
    @State private var portText: String = ""

    var body: some View {
        NavigationStack {
            Form {
                connectionSection
                streamSection
                depthRangeSection
            }
            .navigationTitle("iLiDAR Stream")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .confirmationAction) {
                    Button("Done") { dismiss() }
                }
            }
            .onAppear {
                portText = String(transport.port)
            }
        }
    }

    private var connectionSection: some View {
        Section {
            Picker("Mode", selection: $transport.mode) {
                ForEach(ConnectionMode.allCases) { item in
                    Text(item.rawValue).tag(item)
                }
            }
            .pickerStyle(.segmented)

            HStack {
                Text("TCP Port")
                Spacer()
                TextField("5678", text: $portText)
                    .keyboardType(.numberPad)
                    .multilineTextAlignment(.trailing)
                    .frame(width: 90)
                    .onSubmit(commitPort)
            }

            if transport.mode == .listen {
                VStack(alignment: .leading, spacing: 6) {
                    Label(
                        "Wi-Fi: \(transport.localIPAddress ?? "Unavailable"):\(transport.port)",
                        systemImage: "wifi"
                    )
                    .font(.subheadline.monospaced())
                    Label(
                        "USB: iproxy \(transport.port) \(transport.port) → ilidar connect --usb",
                        systemImage: "cable.connector"
                    )
                    .font(.caption.monospaced())
                    .foregroundColor(.secondary)
                }
                if transport.state.isConnected {
                    Button("Disconnect Peer", role: .destructive) {
                        transport.disconnectActiveConnection()
                    }
                }
            } else {
                if !transport.discoveredPeers.isEmpty {
                    ForEach(transport.discoveredPeers) { peer in
                        Button {
                            transport.connect(to: peer)
                        } label: {
                            HStack {
                                Label(peer.name, systemImage: "desktopcomputer")
                                Spacer()
                                Text("Connect")
                                    .font(.caption)
                                    .foregroundColor(.accentColor)
                            }
                        }
                    }
                }

                TextField("PC Host / IP", text: $transport.host)
                    .keyboardType(.numbersAndPunctuation)
                    .textInputAutocapitalization(.never)
                    .autocorrectionDisabled()

                if transport.state.isConnected {
                    Button("Disconnect", role: .destructive) {
                        transport.disconnectActiveConnection()
                    }
                } else {
                    Button("Connect to \(transport.host):\(transport.port)") {
                        commitPort()
                        transport.connectToConfiguredHost()
                    }
                }
            }
        } header: {
            Text("Connection")
        } footer: {
            Text("Listen mode lets your PC pull data over USB (iproxy) or auto-discover this iPhone via Bonjour with zero IP setup.")
        }
    }

    private var streamSection: some View {
        Section("Stream Encoding") {
            VStack(alignment: .leading, spacing: 6) {
                HStack {
                    Text("Frame Rate")
                    Spacer()
                    Text("\(manager.targetFPS) FPS")
                        .monospacedDigit()
                        .foregroundColor(.secondary)
                }
                Slider(
                    value: Binding(
                        get: { Double(manager.targetFPS) },
                        set: { manager.targetFPS = Int($0.rounded()) }
                    ),
                    in: 1...30,
                    step: 1
                )
            }

            VStack(alignment: .leading, spacing: 6) {
                HStack {
                    Text("RGB JPEG Quality")
                    Spacer()
                    Text(String(format: "%.2f", manager.jpegQuality))
                        .monospacedDigit()
                        .foregroundColor(.secondary)
                }
                Slider(value: $manager.jpegQuality, in: 0.2...0.9, step: 0.05)
            }

            Toggle("Lossless LZ4 Depth Compression", isOn: $manager.useLZ4Compression)
            Toggle("Temporal-Spatial Depth Smoothing", isOn: $manager.isFilteringDepth)
        }
    }

    private var depthRangeSection: some View {
        Section("Visualization Depth Range") {
            VStack(alignment: .leading) {
                HStack {
                    Text("Min Depth")
                    Spacer()
                    Text(String(format: "%.2f m", minDepth)).monospacedDigit()
                }
                Slider(
                    value: Binding(
                        get: { minDepth },
                        set: { newVal in
                            minDepth = newVal
                            if maxDepth < newVal + 0.1 {
                                maxDepth = min(15.0, newVal + 0.1)
                            }
                        }
                    ),
                    in: 0.0...14.8,
                    step: 0.05
                )
            }
            VStack(alignment: .leading) {
                HStack {
                    Text("Max Depth")
                    Spacer()
                    Text(String(format: "%.2f m", maxDepth)).monospacedDigit()
                }
                Slider(
                    value: Binding(
                        get: { maxDepth },
                        set: { newVal in
                            maxDepth = newVal
                            if minDepth > newVal - 0.1 {
                                minDepth = max(0.0, newVal - 0.1)
                            }
                        }
                    ),
                    in: 0.2...15.0,
                    step: 0.1
                )
            }
        }
    }

    private func commitPort() {
        if let parsed = UInt16(portText), parsed > 0 {
            if transport.port != parsed {
                transport.port = parsed
                if transport.mode == .listen {
                    transport.startListening()
                }
            }
        } else {
            portText = String(transport.port)
        }
    }
}
