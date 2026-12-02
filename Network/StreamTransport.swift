import Combine
import Darwin
import Foundation
import Network
import QuartzCore
import UIKit

enum ConnectionMode: String, CaseIterable, Identifiable {
    case listen = "Listen (USB / Auto)"
    case connect = "Connect to PC"

    var id: String { rawValue }
}

struct SavedServer: Identifiable, Codable, Equatable {
    var id: UUID = UUID()
    var name: String
    var ip: String
    var port: UInt16
}

struct DiscoveredPeer: Identifiable, Hashable {
    let id: String
    let name: String
    let endpoint: NWEndpoint
}

enum TransportState: Equatable {
    case idle
    case listening(port: UInt16)
    case connecting
    case connected(peer: String)
    case failed(String)

    var isConnected: Bool {
        if case .connected = self { return true }
        return false
    }

    var badgeText: String {
        switch self {
        case .idle:
            return "IDLE"
        case .listening(let port):
            return "READY :\(String(port))"
        case .connecting:
            return "CONNECTING"
        case .connected(let peer):
            return peer.isEmpty ? "CONNECTED" : "CONNECTED · \(peer)"
        case .failed:
            return "ERROR"
        }
    }
}

final class StreamMetrics: ObservableObject {
    @Published fileprivate(set) var sentFPS: Double = 0
    @Published fileprivate(set) var throughputMBps: Double = 0
}

final class StreamTransport: ObservableObject {
    @Published var mode: ConnectionMode {
        didSet {
            guard oldValue != mode else { return }
            UserDefaults.standard.set(mode.rawValue, forKey: Keys.mode)
            applyCurrentMode()
        }
    }
    @Published var host: String {
        didSet {
            guard oldValue != host else { return }
            UserDefaults.standard.set(host, forKey: Keys.host)
        }
    }
    @Published var port: UInt16 {
        didSet {
            guard oldValue != port else { return }
            UserDefaults.standard.set(Int(port), forKey: Keys.port)
        }
    }
    @Published private(set) var savedServers: [SavedServer] = []

    @Published private(set) var state: TransportState = .idle
    @Published private(set) var discoveredPeers: [DiscoveredPeer] = []
    @Published private(set) var localIPAddress: String?
    let metrics = StreamMetrics()

    private enum Keys {
        static let mode = "ilidar.connectionMode"
        static let host = "ilidar.remoteHost"
        static let port = "ilidar.port"
        static let savedServers = "ilidar.savedServers"
    }

    static let bonjourServiceType = "_ilidar._tcp"
    private let maxInFlightFrames = 2

    private let transportQueue = DispatchQueue(label: "com.ilidar.transport", qos: .userInitiated)
    private let slotLock = NSLock()
    private var inFlightFrames = 0
    private var isSocketReady = false
    private var connectionGeneration: UInt64 = 0

    private var listener: NWListener?
    private var browser: NWBrowser?
    private var activeConnection: NWConnection?
    private var activeObserver: NSObjectProtocol?
    private let deviceName: String

    var onPeerConnected: (() -> Void)?

    private var statsWindowStart: TimeInterval = CACurrentMediaTime()
    private var statsFramesSent: Int = 0
    private var statsBytesSent: Int = 0

    init() {
        let defaults = UserDefaults.standard
        let savedMode = defaults.string(forKey: Keys.mode)
            .flatMap(ConnectionMode.init(rawValue:)) ?? .listen
        let savedHost = defaults.string(forKey: Keys.host) ?? "192.168.1.100"
        let savedPort = defaults.integer(forKey: Keys.port)

        self.mode = savedMode
        self.host = savedHost
        self.port = (1...65535).contains(savedPort) ? UInt16(savedPort) : 5678
        self.deviceName = UIDevice.current.name
        self.localIPAddress = Self.currentWiFiAddress()

        loadSavedServers()
        applyCurrentMode()

        self.activeObserver = NotificationCenter.default.addObserver(
            forName: UIApplication.didBecomeActiveNotification,
            object: nil,
            queue: .main
        ) { [weak self] _ in
            self?.handleDidBecomeActive()
        }
    }

    deinit {
        if let activeObserver {
            NotificationCenter.default.removeObserver(activeObserver)
        }
        stopAll()
    }

    // MARK: - Saved Server History

    func saveServer(name: String, ip: String, port: UInt16) {
        let trimmedName = name.trimmingCharacters(in: .whitespacesAndNewlines)
        let trimmedIP = ip.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmedIP.isEmpty else { return }
        let displayName = trimmedName.isEmpty ? trimmedIP : trimmedName

        if let idx = savedServers.firstIndex(where: { $0.ip == trimmedIP && $0.port == port }) {
            savedServers[idx].name = displayName
            let updated = savedServers.remove(at: idx)
            savedServers.insert(updated, at: 0)
        } else {
            savedServers.insert(SavedServer(name: displayName, ip: trimmedIP, port: port), at: 0)
        }
        persistSavedServers()
    }

    func removeSavedServers(at offsets: IndexSet) {
        for index in offsets.sorted(by: >) {
            savedServers.remove(at: index)
        }
        persistSavedServers()
    }

    func selectAndConnect(_ server: SavedServer) {
        host = server.ip
        port = server.port
        saveServer(name: server.name, ip: server.ip, port: server.port)
        connectToConfiguredHost()
    }

    private func loadSavedServers() {
        let defaults = UserDefaults.standard
        if let data = defaults.data(forKey: Keys.savedServers),
           let decoded = try? JSONDecoder().decode([SavedServer].self, from: data),
           !decoded.isEmpty {
            savedServers = decoded
            return
        }
        savedServers = [
            SavedServer(name: "Local PC", ip: host, port: port)
        ]
        persistSavedServers()
    }

    private func persistSavedServers() {
        if let data = try? JSONEncoder().encode(savedServers) {
            UserDefaults.standard.set(data, forKey: Keys.savedServers)
        }
    }

    // MARK: - Mode & Foreground Recovery

    private func handleDidBecomeActive() {
        localIPAddress = Self.currentWiFiAddress()
        let currentMode = mode
        let currentPort = port
        transportQueue.async { [weak self] in
            guard let self else { return }
            switch currentMode {
            case .listen:
                guard !self.hasReadyConnection else { return }
                let needsRestart: Bool = {
                    guard let listener = self.listener else { return true }
                    switch listener.state {
                    case .ready:
                        return false
                    default:
                        return true
                    }
                }()
                if needsRestart {
                    self.startListeningOnQueue(port: currentPort)
                }
            case .connect:
                if !self.hasReadyConnection {
                    self.startBrowsingOnQueue()
                }
            }
        }
    }

    func applyCurrentMode() {
        localIPAddress = Self.currentWiFiAddress()
        switch mode {
        case .listen:
            startListening()
        case .connect:
            stopListening()
            disconnectActiveConnection()
            startBrowsing()
            publishState(.idle)
        }
    }

    func startListening() {
        let listenPort = port
        transportQueue.async { [weak self] in
            self?.startListeningOnQueue(port: listenPort)
        }
    }

    private func startListeningOnQueue(port listenPort: UInt16) {
        stopBrowsingOnQueue()
        stopListeningOnQueue()
        closeConnectionOnQueue()

        guard let nwPort = NWEndpoint.Port(rawValue: listenPort) else {
            publishState(.failed("Invalid port"))
            return
        }

        do {
            let listener = try NWListener(using: Self.makeTCPParameters(), on: nwPort)
            listener.service = NWListener.Service(name: deviceName, type: Self.bonjourServiceType)
            listener.stateUpdateHandler = { [weak self] newState in
                guard let self, self.listener === listener else { return }
                switch newState {
                case .ready, .waiting:
                    if !self.hasReadyConnection {
                        self.publishState(.listening(port: listenPort))
                    }
                case .failed(let error):
                    self.publishState(.failed(error.localizedDescription))
                default:
                    break
                }
            }
            listener.newConnectionHandler = { [weak self] incoming in
                self?.acceptIncomingConnection(incoming)
            }
            self.listener = listener
            listener.start(queue: transportQueue)
        } catch {
            publishState(.failed(error.localizedDescription))
        }
    }

    private func stopListening() {
        transportQueue.async { [weak self] in
            self?.stopListeningOnQueue()
        }
    }

    func connectToConfiguredHost() {
        let targetHost = host.trimmingCharacters(in: .whitespacesAndNewlines)
        let targetPort = port
        guard !targetHost.isEmpty, let nwPort = NWEndpoint.Port(rawValue: targetPort) else {
            publishState(.failed("Invalid host or port"))
            return
        }
        let existingName = savedServers.first(where: { $0.ip == targetHost && $0.port == targetPort })?.name ?? targetHost
        saveServer(name: existingName, ip: targetHost, port: targetPort)

        let endpoint = NWEndpoint.hostPort(host: NWEndpoint.Host(targetHost), port: nwPort)
        connect(to: endpoint, label: "\(targetHost):\(String(targetPort))")
    }

    func connect(to peer: DiscoveredPeer) {
        connect(to: peer.endpoint, label: peer.name)
    }

    private func connect(to endpoint: NWEndpoint, label: String) {
        transportQueue.async { [weak self] in
            guard let self else { return }
            self.closeConnectionOnQueue()
            self.publishState(.connecting)

            let connection = NWConnection(to: endpoint, using: Self.makeTCPParameters())
            self.configureAndStart(connection: connection, peerLabel: label, resumeListeningOnClose: false)
        }
    }

    func disconnectActiveConnection() {
        transportQueue.async { [weak self] in
            guard let self else { return }
            self.closeConnectionOnQueue()
            if self.mode == .listen, self.listener != nil {
                self.publishState(.listening(port: self.port))
            } else {
                self.publishState(.idle)
            }
        }
    }

    func refreshNetworkInfo() {
        localIPAddress = Self.currentWiFiAddress()
        if mode == .connect {
            startBrowsing()
        }
    }

    private func startBrowsing() {
        transportQueue.async { [weak self] in
            self?.startBrowsingOnQueue()
        }
    }

    private func startBrowsingOnQueue() {
        stopBrowsingOnQueue()
        let browser = NWBrowser(
            for: .bonjour(type: Self.bonjourServiceType, domain: nil),
            using: Self.makeTCPParameters()
        )
        browser.browseResultsChangedHandler = { [weak self] results, _ in
            let peers: [DiscoveredPeer] = results.compactMap { result in
                guard case .service(let name, _, _, _) = result.endpoint else { return nil }
                return DiscoveredPeer(id: "\(name)-\(result.endpoint)", name: name, endpoint: result.endpoint)
            }.sorted { $0.name < $1.name }
            DispatchQueue.main.async {
                self?.discoveredPeers = peers
            }
        }
        self.browser = browser
        browser.start(queue: transportQueue)
    }

    // MARK: - Generation-Safe Frame Backpressure & Transmission

    func tryAcquireSendSlot() -> UInt64? {
        slotLock.lock()
        defer { slotLock.unlock() }
        guard isSocketReady, inFlightFrames < maxInFlightFrames else { return nil }
        inFlightFrames += 1
        return connectionGeneration
    }

    func isGenerationActive(_ generation: UInt64) -> Bool {
        slotLock.lock()
        defer { slotLock.unlock() }
        return isSocketReady && connectionGeneration == generation
    }

    func releaseSendSlot(for generation: UInt64) {
        slotLock.lock()
        if connectionGeneration == generation {
            inFlightFrames = max(0, inFlightFrames - 1)
        }
        slotLock.unlock()
    }

    func sendEncodedPacket(_ packet: Data, for generation: UInt64) {
        transportQueue.async { [weak self] in
            guard let self,
                  let conn = self.activeConnection,
                  self.isGenerationActive(generation) else {
                self?.releaseSendSlot(for: generation)
                return
            }
            let byteCount = packet.count
            conn.send(content: packet, completion: .contentProcessed { [weak self] error in
                guard let self else { return }
                self.releaseSendSlot(for: generation)
                if let error {
                    self.handleConnectionClosed(conn, reason: error.localizedDescription)
                } else if self.isGenerationActive(generation) {
                    self.recordSentPacket(bytes: byteCount)
                }
            })
        }
    }

    // MARK: - Internal Connection Lifecycle

    private var hasReadyConnection: Bool {
        slotLock.lock()
        defer { slotLock.unlock() }
        return isSocketReady
    }

    private func activateNewConnectionGeneration() {
        slotLock.lock()
        connectionGeneration &+= 1
        inFlightFrames = 0
        isSocketReady = true
        slotLock.unlock()
    }

    private func deactivateConnectionGeneration() {
        slotLock.lock()
        connectionGeneration &+= 1
        inFlightFrames = 0
        isSocketReady = false
        slotLock.unlock()
    }

    private func acceptIncomingConnection(_ incoming: NWConnection) {
        closeConnectionOnQueue()
        let label = Self.describeEndpoint(incoming.endpoint)
        configureAndStart(connection: incoming, peerLabel: label, resumeListeningOnClose: true)
    }

    private func configureAndStart(connection: NWConnection, peerLabel: String, resumeListeningOnClose: Bool) {
        activeConnection = connection
        connection.stateUpdateHandler = { [weak self] newState in
            guard let self, self.activeConnection === connection else { return }
            switch newState {
            case .ready:
                self.onPeerConnected?()
                self.resetTelemetryOnQueue()
                self.publishState(.connected(peer: peerLabel))
                self.sendSessionHandshake(on: connection)
                self.activateNewConnectionGeneration()
                self.startReceiveLoop(on: connection, resumeListeningOnClose: resumeListeningOnClose)
            case .failed(let error):
                self.handleConnectionClosed(
                    connection,
                    reason: error.localizedDescription,
                    resumeListening: resumeListeningOnClose
                )
            case .cancelled:
                self.deactivateConnectionGeneration()
            default:
                break
            }
        }
        connection.start(queue: transportQueue)
    }

    private func sendSessionHandshake(on connection: NWConnection) {
        let formatter = DateFormatter()
        formatter.dateFormat = "yyyyMMdd_HHmmss"
        let sessionPacket = StreamProtocol.encodeSessionInfo(
            deviceName: deviceName,
            sessionID: formatter.string(from: Date())
        )
        connection.send(content: sessionPacket, completion: .contentProcessed { _ in })
    }

    private func startReceiveLoop(on connection: NWConnection, resumeListeningOnClose: Bool) {
        connection.receive(minimumIncompleteLength: 1, maximumLength: 4096) { [weak self] _, _, isComplete, error in
            guard let self, self.activeConnection === connection else { return }
            if isComplete || error != nil {
                self.handleConnectionClosed(
                    connection,
                    reason: error?.localizedDescription,
                    resumeListening: resumeListeningOnClose
                )
                return
            }
            self.startReceiveLoop(on: connection, resumeListeningOnClose: resumeListeningOnClose)
        }
    }

    private func handleConnectionClosed(
        _ connection: NWConnection,
        reason: String?,
        resumeListening: Bool = true
    ) {
        guard activeConnection === connection else { return }
        closeConnectionOnQueue()
        if mode == .listen && resumeListening && listener != nil {
            publishState(.listening(port: port))
        } else if let reason, !reason.isEmpty {
            publishState(.failed(reason))
        } else {
            publishState(.idle)
        }
    }

    private func recordSentPacket(bytes: Int) {
        statsFramesSent += 1
        statsBytesSent += bytes
        let now = CACurrentMediaTime()
        let elapsed = now - statsWindowStart
        guard elapsed >= 0.5 else { return }
        let fps = Double(statsFramesSent) / elapsed
        let mbps = (Double(statsBytesSent) / (1024.0 * 1024.0)) / elapsed
        statsWindowStart = now
        statsFramesSent = 0
        statsBytesSent = 0
        DispatchQueue.main.async { [weak self] in
            self?.metrics.sentFPS = fps
            self?.metrics.throughputMBps = mbps
        }
    }

    private func resetTelemetryOnQueue() {
        statsWindowStart = CACurrentMediaTime()
        statsFramesSent = 0
        statsBytesSent = 0
        DispatchQueue.main.async { [weak self] in
            self?.metrics.sentFPS = 0
            self?.metrics.throughputMBps = 0
        }
    }

    private func closeConnectionOnQueue() {
        deactivateConnectionGeneration()
        activeConnection?.stateUpdateHandler = nil
        activeConnection?.cancel()
        activeConnection = nil
        resetTelemetryOnQueue()
    }

    private func stopListeningOnQueue() {
        listener?.stateUpdateHandler = nil
        listener?.newConnectionHandler = nil
        listener?.cancel()
        listener = nil
    }

    private func stopBrowsingOnQueue() {
        browser?.browseResultsChangedHandler = nil
        browser?.cancel()
        browser = nil
        DispatchQueue.main.async { [weak self] in
            self?.discoveredPeers = []
        }
    }

    private func stopAll() {
        listener?.cancel()
        browser?.cancel()
        activeConnection?.cancel()
    }

    private func publishState(_ newState: TransportState) {
        DispatchQueue.main.async { [weak self] in
            self?.state = newState
            self?.localIPAddress = Self.currentWiFiAddress()
        }
    }

    private static func makeTCPParameters() -> NWParameters {
        let tcp = NWProtocolTCP.Options()
        tcp.noDelay = true
        tcp.enableKeepalive = true
        tcp.keepaliveIdle = 2
        let params = NWParameters(tls: nil, tcp: tcp)
        params.allowLocalEndpointReuse = true
        return params
    }

    private static func describeEndpoint(_ endpoint: NWEndpoint) -> String {
        switch endpoint {
        case .hostPort(let host, _):
            let raw = "\(host)"
            if raw.hasPrefix("127.") || raw == "::1" {
                return "USB"
            }
            return raw.components(separatedBy: "%").first ?? raw
        case .service(let name, _, _, _):
            return name
        default:
            return "Peer"
        }
    }

    static func currentWiFiAddress() -> String? {
        var ifaddr: UnsafeMutablePointer<ifaddrs>?
        guard getifaddrs(&ifaddr) == 0, let firstAddr = ifaddr else { return nil }
        defer { freeifaddrs(ifaddr) }

        var fallback: String?
        var cursor: UnsafeMutablePointer<ifaddrs>? = firstAddr
        while let current = cursor {
            let interface = current.pointee
            cursor = interface.ifa_next
            guard let sa = interface.ifa_addr, sa.pointee.sa_family == UInt8(AF_INET) else { continue }
            let name = String(cString: interface.ifa_name)
            var hostBuffer = [CChar](repeating: 0, count: Int(NI_MAXHOST))
            let result = getnameinfo(
                sa,
                socklen_t(sa.pointee.sa_len),
                &hostBuffer,
                socklen_t(hostBuffer.count),
                nil,
                0,
                NI_NUMERICHOST
            )
            guard result == 0 else { continue }
            let ip = String(cString: hostBuffer)
            if name == "en0" {
                return ip
            }
            if !ip.hasPrefix("127.") && fallback == nil {
                fallback = ip
            }
        }
        return fallback
    }
}
