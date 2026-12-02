import Metal
import SwiftUI
import UIKit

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
    let transport: StreamTransport

    @State private var minDepth: Float = 0.1
    @State private var maxDepth: Float = 5.0
    @State private var showingSettings = false

    var body: some View {
        ZStack {
            Color.black.ignoresSafeArea()

            VStack(spacing: 0) {
                ZStack(alignment: .top) {
                    viewportContent
                        .frame(maxWidth: .infinity, maxHeight: .infinity)
                    StatusHUDView(
                        manager: manager,
                        transport: transport,
                        metrics: transport.metrics
                    )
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
                Text(verbatim: error)
                    .font(.caption)
                    .foregroundColor(.secondary)
                    .multilineTextAlignment(.center)
                    .padding(.horizontal, 32)
            }
        } else if manager.dataAvailable {
            DepthOverlay(capturedData: manager.capturedData, maxDepth: $maxDepth, minDepth: $minDepth)
                .aspectRatio(portraitAspectRatio(for: manager.capturedData.depth), contentMode: .fit)
                .clipped()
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

    private var bottomBar: some View {
        HStack(spacing: 12) {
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

    private func portraitAspectRatio(for texture: MTLTexture?) -> CGFloat {
        guard let texture, texture.width > 0 else { return 0.75 }
        return CGFloat(texture.height) / CGFloat(texture.width)
    }
}

private struct StatusHUDView: View {
    @ObservedObject var manager: CameraManager
    @ObservedObject var transport: StreamTransport
    @ObservedObject var metrics: StreamMetrics

    var body: some View {
        HStack(alignment: .top) {
            VStack(alignment: .leading, spacing: 6) {
                HStack(spacing: 6) {
                    Circle()
                        .fill(statusColor)
                        .frame(width: 8, height: 8)
                    Text(verbatim: statusTitle)
                        .font(.caption.monospaced().weight(.semibold))
                        .foregroundColor(.white)
                }
                .padding(.horizontal, 10)
                .padding(.vertical, 6)
                .background(.ultraThinMaterial, in: Capsule())

                if transport.state.isConnected && manager.isStreamingEnabled {
                    Text(verbatim: String(
                        format: "%.1f FPS · %.2f MB/s · %@",
                        metrics.sentFPS,
                        metrics.throughputMBps,
                        manager.rgbResolution.label
                    ))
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
                base = "LISTEN \(ip):\(String(port))"
            } else {
                base = "LISTEN :\(String(port))"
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
                Text(verbatim: label)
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
    @State private var showingAddServer: Bool = false
    @State private var sliderFPS: Double = 15
    @State private var sliderQuality: Double = 0.45

    var body: some View {
        NavigationStack {
            Form {
                connectionSection
                if transport.mode == .connect {
                    savedServersSection
                }
                streamSection
                depthRangeSection
            }
            .navigationTitle("iLiDAR Stream")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .confirmationAction) {
                    Button("Done") {
                        commitPort()
                        dismiss()
                    }
                }
            }
            .onAppear {
                portText = String(transport.port)
                sliderFPS = Double(manager.targetFPS)
                sliderQuality = Double(manager.jpegQuality)
            }
            .onDisappear {
                commitPort()
            }
            .sheet(isPresented: $showingAddServer) {
                AddServerSheet(transport: transport)
            }
        }
    }

    private var connectionSection: some View {
        Section {
            Picker("Mode", selection: $transport.mode) {
                ForEach(ConnectionMode.allCases) { item in
                    Text(verbatim: item.rawValue).tag(item)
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
                let portStr = String(transport.port)
                VStack(alignment: .leading, spacing: 6) {
                    HStack(spacing: 8) {
                        Image(systemName: "wifi")
                        Text(verbatim: "Wi-Fi: \(transport.localIPAddress ?? "Unavailable"):\(portStr)")
                            .font(.subheadline.monospaced())
                    }
                    HStack(spacing: 8) {
                        Image(systemName: "cable.connector")
                            .foregroundColor(.secondary)
                        Text(verbatim: "USB: ilidar connect --usb (plug & play)")
                            .font(.caption.monospaced())
                            .foregroundColor(.secondary)
                    }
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
                                Image(systemName: "desktopcomputer")
                                Text(verbatim: peer.name)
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
                    Button {
                        commitPort()
                        transport.connectToConfiguredHost()
                    } label: {
                        Text(verbatim: "Connect to \(transport.host):\(String(transport.port))")
                    }
                }
            }
        } header: {
            Text("Connection")
        }
    }

    private var savedServersSection: some View {
        Section {
            ForEach(transport.savedServers) { server in
                Button {
                    portText = String(server.port)
                    transport.selectAndConnect(server)
                } label: {
                    HStack {
                        VStack(alignment: .leading, spacing: 2) {
                            Text(verbatim: server.name)
                                .foregroundColor(.primary)
                            Text(verbatim: "\(server.ip):\(String(server.port))")
                                .font(.caption.monospaced())
                                .foregroundColor(.secondary)
                        }
                        Spacer()
                        if server.ip == transport.host && server.port == transport.port {
                            Image(systemName: "checkmark.circle.fill")
                                .foregroundColor(.accentColor)
                        }
                    }
                }
            }
            .onDelete(perform: transport.removeSavedServers)

            Button {
                showingAddServer = true
            } label: {
                Label("Add Saved Server", systemImage: "plus.circle")
            }
        } header: {
            Text("Saved Servers")
        } footer: {
            Text("Tap a saved server to connect immediately, or swipe left to delete.")
        }
    }

    private var streamSection: some View {
        Section("Stream Encoding") {
            Picker("RGB Resolution", selection: $manager.rgbResolution) {
                ForEach(RGBResolution.allCases) { res in
                    Text(verbatim: res.label).tag(res)
                }
            }

            VStack(alignment: .leading, spacing: 6) {
                HStack {
                    Text("Frame Rate")
                    Spacer()
                    Text(verbatim: "\(String(Int(sliderFPS.rounded()))) FPS")
                        .monospacedDigit()
                        .foregroundColor(.secondary)
                }
                Slider(
                    value: Binding(
                        get: { sliderFPS },
                        set: { newVal in
                            sliderFPS = newVal
                            let fps = max(1, min(30, Int(newVal.rounded())))
                            if manager.targetFPS != fps {
                                manager.targetFPS = fps
                            }
                        }
                    ),
                    in: 1...30,
                    step: 1
                )
            }

            VStack(alignment: .leading, spacing: 6) {
                HStack {
                    Text("RGB Video Quality")
                    Spacer()
                    Text(verbatim: String(format: "%.2f", sliderQuality))
                        .monospacedDigit()
                        .foregroundColor(.secondary)
                }
                Slider(
                    value: Binding(
                        get: { sliderQuality },
                        set: { newVal in
                            sliderQuality = newVal
                            let stepped = (Float(newVal) * 20.0).rounded() / 20.0
                            if abs(manager.jpegQuality - stepped) > 0.001 {
                                manager.jpegQuality = stepped
                            }
                        }
                    ),
                    in: 0.2...0.9,
                    step: 0.05
                )
            }

            Toggle("Temporal-Spatial Depth Smoothing", isOn: $manager.isFilteringDepth)
        }
    }

    private var depthRangeSection: some View {
        Section("Visualization Depth Range") {
            VStack(alignment: .leading) {
                HStack {
                    Text("Min Depth")
                    Spacer()
                    Text(verbatim: String(format: "%.2f m", minDepth)).monospacedDigit()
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
                    Text(verbatim: String(format: "%.2f m", maxDepth)).monospacedDigit()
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
        let digits = portText.filter(\.isNumber)
        if let parsed = UInt16(digits), parsed > 0 {
            if transport.port != parsed {
                transport.port = parsed
                if transport.mode == .listen {
                    transport.startListening()
                }
            }
            portText = String(parsed)
        } else {
            portText = String(transport.port)
        }
    }
}

private struct AddServerSheet: View {
    @ObservedObject var transport: StreamTransport
    @Environment(\.dismiss) private var dismiss

    @State private var name: String = ""
    @State private var ip: String = ""
    @State private var port: String = "5678"

    var body: some View {
        NavigationStack {
            Form {
                TextField("Server Name (e.g., Lab PC)", text: $name)
                TextField("IP Address (e.g., 192.168.1.100)", text: $ip)
                    .keyboardType(.numbersAndPunctuation)
                    .textInputAutocapitalization(.never)
                    .autocorrectionDisabled()
                TextField("Port (e.g., 5678)", text: $port)
                    .keyboardType(.numberPad)
            }
            .navigationTitle("Save Server")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) {
                    Button("Cancel") { dismiss() }
                }
                ToolbarItem(placement: .confirmationAction) {
                    Button("Save") {
                        let parsedPort = UInt16(port.filter(\.isNumber)) ?? 5678
                        transport.saveServer(name: name, ip: ip, port: parsedPort)
                        transport.host = ip.trimmingCharacters(in: .whitespacesAndNewlines)
                        transport.port = parsedPort
                        dismiss()
                    }
                    .disabled(ip.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
                }
            }
        }
    }
}
