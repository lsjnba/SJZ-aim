// Named-device AVFoundation capture. No audio, recordings, camera probing or mouse output.
import Foundation
import AVFoundation
import CoreMedia
import CoreVideo
import Accelerate
import Darwin

struct Failure: Error, CustomStringConvertible { let description: String }
func elapsed(_ now: UInt64, _ then: UInt64) -> UInt64 { now >= then ? now - then : 0 }
func fourCC(_ n: FourCharCode) -> String {
    String(bytes: [UInt8((n >> 24) & 255), UInt8((n >> 16) & 255), UInt8((n >> 8) & 255), UInt8(n & 255)], encoding: .ascii) ?? "unknown"
}
func devices() -> [AVCaptureDevice] {
    var seen = Set<String>()
    return (AVCaptureDevice.devices(for: .video) + AVCaptureDevice.devices(for: .muxed))
        .filter { seen.insert($0.uniqueID).inserted }
        .sorted { $0.uniqueID.compare($1.uniqueID) == .orderedAscending }
}
func authorization() -> String {
    switch AVCaptureDevice.authorizationStatus(for: .video) {
    case .authorized: return "authorized"
    case .notDetermined: return "notDetermined"
    case .restricted: return "restricted"
    default: return "denied"
    }
}
final class Events: @unchecked Sendable {
    let lock = NSLock(); let status: URL?
    init(_ path: String?) { status = path.map { URL(fileURLWithPath: $0) } }
    func emit(_ event: String, _ fields: [String: Any] = [:]) {
        lock.lock(); defer { lock.unlock() }
        var row = fields; row["event"] = event
        guard let data = try? JSONSerialization.data(withJSONObject: row, options: [.sortedKeys]) else { return }
        FileHandle.standardOutput.write(data); FileHandle.standardOutput.write(Data([10]))
        if let url = status { try? data.write(to: url, options: .atomic) }
    }
}
final class Stop: @unchecked Sendable {
    private let lock = NSLock(); private var value = false
    func request() { lock.lock(); value = true; lock.unlock() }
    var requested: Bool { lock.lock(); defer { lock.unlock() }; return value }
}
// BGRA bytes are treated as RGBA solely to drop the fourth byte: output stays B,G,R.
func copyBGR(_ source: UnsafeMutableRawPointer, _ stride: Int, _ target: UnsafeMutableRawPointer, _ w: Int, _ h: Int) -> Bool {
    var input = vImage_Buffer(data: source, height: vImagePixelCount(h), width: vImagePixelCount(w), rowBytes: stride)
    var output = vImage_Buffer(data: target, height: vImagePixelCount(h), width: vImagePixelCount(w), rowBytes: w * 3)
    return vImageConvert_RGBA8888toRGB888(&input, &output, vImage_Flags(kvImageNoFlags)) == kvImageNoError
}
// Keep the capture output in native NV12. AVFoundation's BGRA output path can
// silently deliver only ~30FPS even when activeVideoMinFrameDuration says 60.
final class NV12Converter {
    let width: Int; let height: Int; let bgra: UnsafeMutableRawPointer
    var info709 = vImage_YpCbCrToARGB(), info601 = vImage_YpCbCrToARGB()
    var matrix = "BT.709 (HD fallback)"
    init(_ w: Int, _ h: Int) throws {
        width = w; height = h; bgra = .allocate(byteCount: w * h * 4, alignment: 64)
        var range = vImage_YpCbCrPixelRange(Yp_bias: 16, CbCr_bias: 128, YpRangeMax: 235, CbCrRangeMax: 240,
                                           YpMax: 255, YpMin: 0, CbCrMax: 255, CbCrMin: 0)
        let a = vImageConvert_YpCbCrToARGB_GenerateConversion(kvImage_YpCbCrToARGBMatrix_ITU_R_709_2, &range, &info709, kvImage420Yp8_CbCr8, kvImageARGB8888, vImage_Flags(kvImageNoFlags))
        let b = vImageConvert_YpCbCrToARGB_GenerateConversion(kvImage_YpCbCrToARGBMatrix_ITU_R_601_4, &range, &info601, kvImage420Yp8_CbCr8, kvImageARGB8888, vImage_Flags(kvImageNoFlags))
        guard a == kvImageNoError && b == kvImageNoError else { bgra.deallocate(); throw Failure(description: "NV12颜色转换初始化失败") }
    }
    func convert(_ pixel: CVPixelBuffer) -> Bool {
        guard let y = CVPixelBufferGetBaseAddressOfPlane(pixel, 0), let uv = CVPixelBufferGetBaseAddressOfPlane(pixel, 1) else { return false }
        var luma = vImage_Buffer(data: y, height: vImagePixelCount(height), width: vImagePixelCount(width), rowBytes: CVPixelBufferGetBytesPerRowOfPlane(pixel, 0))
        var chroma = vImage_Buffer(data: uv, height: vImagePixelCount(height / 2), width: vImagePixelCount(width / 2), rowBytes: CVPixelBufferGetBytesPerRowOfPlane(pixel, 1))
        var dest = vImage_Buffer(data: bgra, height: vImagePixelCount(height), width: vImagePixelCount(width), rowBytes: width * 4)
        let attachment = CVBufferCopyAttachment(pixel, kCVImageBufferYCbCrMatrixKey, nil) as? String
        let use601 = attachment == (kCVImageBufferYCbCrMatrix_ITU_R_601_4 as String)
        matrix = use601 ? "BT.601" : (attachment ?? "BT.709 (HD fallback)")
        if let attachment = attachment, !use601 && attachment != (kCVImageBufferYCbCrMatrix_ITU_R_709_2 as String) { return false }
        var info = use601 ? info601 : info709
        let map: [UInt8] = [3, 2, 1, 0] // ARGB -> BGRA, then drop A for existing BGR protocol.
        return map.withUnsafeBufferPointer {
            vImageConvert_420Yp8_CbCr8ToARGB8888(&luma, &chroma, &dest, &info, $0.baseAddress, 255, vImage_Flags(kvImageNoFlags)) == kvImageNoError
        }
    }
    deinit { bgra.deallocate() }
}
final class SharedFrames {
    let fd: Int32; let memory: UnsafeMutableRawPointer; let size: Int; let width: Int; let height: Int
    var sequence: UInt64 = 0; var index = 0
    init(_ path: String, _ w: Int, _ h: Int) throws {
        width = w; height = h; size = 64 + w * h * 3 * 2
        fd = open(path, O_RDWR | O_CREAT, S_IRUSR | S_IWUSR)
        guard fd >= 0 else { throw Failure(description: "无法创建共享内存: errno=\(errno)") }
        guard ftruncate(fd, off_t(size)) == 0 else { Darwin.close(fd); throw Failure(description: "共享内存分配失败") }
        let p = mmap(nil, size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0)
        guard let p = p, p != MAP_FAILED else { Darwin.close(fd); throw Failure(description: "共享内存映射失败") }
        memory = p; memset(memory, 0, size); header(0, 0)
    }
    func put<T: FixedWidthInteger>(_ n: T, _ offset: Int) {
        var value = n.littleEndian
        withUnsafeBytes(of: &value) { memory.advanced(by: offset).copyMemory(from: $0.baseAddress!, byteCount: $0.count) }
    }
    func header(_ seq: UInt64, _ ts: UInt64) {
        memory.storeBytes(of: UInt32(0x31534644).littleEndian, as: UInt32.self) // DFS1
        put(seq, 4); put(ts, 12); put(UInt32(width), 20); put(UInt32(height), 24)
        put(UInt32(width * 3), 28); put(UInt32(0), 32); put(UInt32(index), 36)
    }
    func write(_ base: UnsafeMutableRawPointer, _ stride: Int, _ ts: UInt64) -> Bool {
        put(sequence + 1, 4)
        let target = memory.advanced(by: 64 + index * width * height * 3)
        guard copyBGR(base, stride, target, width, height) else { put(sequence, 4); return false }
        // Publish completed buffer metadata before publishing its even sequence.
        put(ts, 12); put(UInt32(index), 36); put(sequence + 2, 4)
        sequence += 2; index ^= 1; return true
    }
    deinit { munmap(memory, size); Darwin.close(fd) }
}
final class Collector: NSObject, AVCaptureVideoDataOutputSampleBufferDelegate, @unchecked Sendable {
    let path: String; let width: Int; let height: Int; let log: Events
    var enabled = false; var writer: SharedFrames?; var frames = 0; var dropped = 0; var bad = 0
    var converter: NV12Converter?
    var first: UInt64 = 0; var last: UInt64 = 0; var previousReport: UInt64 = 0
    var fatal: String?
    init(_ path: String, _ w: Int, _ h: Int, _ log: Events) { self.path = path; width = w; height = h; self.log = log }
    func captureOutput(_ output: AVCaptureOutput, didOutput sample: CMSampleBuffer, from connection: AVCaptureConnection) {
        guard enabled else { return }
        guard let pixel = CMSampleBufferGetImageBuffer(sample),
              CVPixelBufferGetWidth(pixel) == width, CVPixelBufferGetHeight(pixel) == height,
              CVPixelBufferGetPixelFormatType(pixel) == kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange,
              CVPixelBufferGetPlaneCount(pixel) == 2 else { bad += 1; return }
        guard CVPixelBufferLockBaseAddress(pixel, .readOnly) == kCVReturnSuccess else { bad += 1; return }
        defer { CVPixelBufferUnlockBaseAddress(pixel, .readOnly) }
        do {
            if converter == nil { converter = try NV12Converter(width, height) }
        }
        catch { fatal = String(describing: error); return }
        guard converter!.convert(pixel) else { fatal = "NV12转换失败或色彩矩阵不支持：\(converter!.matrix)"; return }
        do { if writer == nil { writer = try SharedFrames(path, width, height) } }
        catch { fatal = String(describing: error); return }
        let now = DispatchTime.now().uptimeNanoseconds
        guard writer!.write(converter!.bgra, width * 4, now) else { bad += 1; return }
        frames += 1; last = now
        if first == 0 {
            first = now; previousReport = now
            log.emit("ready", ["message": "已收到采集卡真实首帧", "width": width, "height": height, "frames": frames, "shm": path, "pixel_format": "NV12", "color_matrix": converter!.matrix])
        }
        if now - previousReport >= 2_000_000_000 { previousReport = now; log.emit("stats", statistics()) }
    }
    func captureOutput(_ output: AVCaptureOutput, didDrop sample: CMSampleBuffer, from connection: AVCaptureConnection) { if enabled { dropped += 1 } }
    func statistics() -> [String: Any] {
        ["frames": frames, "measured_fps": frames > 1 && last > first ? Double(frames - 1) * 1e9 / Double(last - first) : 0,
         "last_frame_ns": last, "dropped_callbacks": dropped, "bad_buffers": bad, "width": width, "height": height]
    }
}
func run() throws {
    let argv = Array(CommandLine.arguments.dropFirst()); var args: [String: String] = [:]
    if argv == ["--list-devices"] {
        let rows: [[String: Any]] = devices().enumerated().map { i, d in
            let size = CMVideoFormatDescriptionGetDimensions(d.activeFormat.formatDescription)
            return ["index": i, "name": d.localizedName, "uniqueID": d.uniqueID, "model_id": d.modelID,
                    "w": Int(size.width), "h": Int(size.height), "connected": d.isConnected]
        }
        let data = try JSONSerialization.data(withJSONObject: ["authorization": authorization(), "devices": rows, "video_stream_opened": false])
        print(String(data: data, encoding: .utf8)!); return
    }
    if argv == ["--self-test"] {
        var pixels: [UInt8] = [10,20,30,255,40,50,60,255]; var out = [UInt8](repeating: 0, count: 6)
        let ok = pixels.withUnsafeMutableBytes { a in out.withUnsafeMutableBytes { b in copyBGR(a.baseAddress!, 8, b.baseAddress!, 2, 1) } }
        guard ok && out == [10,20,30,40,50,60] && elapsed(10, 11) == 0 else { throw Failure(description: "像素转换/时钟边界自检失败") }
        var pixel: CVPixelBuffer?
        guard CVPixelBufferCreate(kCFAllocatorDefault, 2, 2, kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange, nil, &pixel) == kCVReturnSuccess, let pixel = pixel else { throw Failure(description: "NV12自检缓冲创建失败") }
        CVPixelBufferLockBaseAddress(pixel, []); defer { CVPixelBufferUnlockBaseAddress(pixel, []) }
        let converter = try NV12Converter(2, 2)
        let y = CVPixelBufferGetBaseAddressOfPlane(pixel, 0)!, uv = CVPixelBufferGetBaseAddressOfPlane(pixel, 1)!
        memset(y, 63, CVPixelBufferGetBytesPerRowOfPlane(pixel, 0) * 2)
        uv.storeBytes(of: UInt8(102), as: UInt8.self); uv.advanced(by: 1).storeBytes(of: UInt8(240), as: UInt8.self)
        guard converter.convert(pixel) else { throw Failure(description: "NV12红色转换自检失败") }
        let red = Array(UnsafeRawBufferPointer(start: converter.bgra, count: 4))
        guard red[0] <= 5 && red[1] <= 5 && red[2] >= 250 && red[3] == 255 else { throw Failure(description: "BT.709颜色或通道顺序自检失败: \(red)") }
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("native-shm-selftest-" + UUID().uuidString)
        do {
            let writer = try SharedFrames(url.path, 2, 1)
            let wrote = pixels.withUnsafeMutableBytes { writer.write($0.baseAddress!, 8, 123) }
            let bytes = Array(UnsafeRawBufferPointer(start: writer.memory, count: 70))
            guard wrote && Array(bytes[0..<4]) == [68,70,83,49] && bytes[4] == 2 && bytes[12] == 123 && Array(bytes[64..<70]) == out else { throw Failure(description: "共享内存协议自检失败") }
        }
        try FileManager.default.removeItem(at: url)
        print("{\"conversion_selftest\":true,\"shared_memory_selftest\":true,\"clock_boundary_selftest\":true,\"camera_opened\":false}"); return
    }
    guard argv.count % 2 == 0 else { throw Failure(description: "参数必须为键值对") }
    let allowed = Set(["--name", "--uid", "--width", "--height", "--fps", "--shm", "--status", "--seconds"])
    for i in stride(from: 0, to: argv.count, by: 2) { guard allowed.contains(argv[i]) else { throw Failure(description: "未知参数 \(argv[i])") }; args[argv[i]] = argv[i+1] }
    let w = Int(args["--width"] ?? "1920") ?? 0, h = Int(args["--height"] ?? "1080") ?? 0
    let fps = Double(args["--fps"] ?? "60") ?? 0, seconds = Double(args["--seconds"] ?? "0") ?? 0
    guard w > 0 && h > 0 && w <= 7680 && h <= 4320 && fps > 0 && fps <= 240, let path = args["--shm"] else { throw Failure(description: "无效采集参数") }
    let log = Events(args["--status"])
    if authorization() == "notDetermined" {
        log.emit("permission", ["message": "macOS将请求相机访问；请自行选择是否允许。程序不会代您授权或修改系统设置。"])
        let answer = DispatchSemaphore(value: 0)
        AVCaptureDevice.requestAccess(for: .video) { _ in answer.signal() }
        guard answer.wait(timeout: .now() + 60) == .success else { throw Failure(description: "等待用户相机授权超时；没有打开其他摄像头。") }
    }
    guard authorization() == "authorized" else { throw Failure(description: "当前采集进程没有相机授权（\(authorization())）；请在系统相机权限中手动授权视觉控制台或其启动宿主。本程序不会更改权限。") }
    let name = args["--name"] ?? "Live Gamer Ultra-Video"
    let matches = devices().filter { d in d.localizedName == name && (args["--uid"].map { d.uniqueID == $0 } ?? true) }
    guard matches.count == 1 else { throw Failure(description: "目标采集卡未唯一匹配：\(name)（\(matches.count)台）；不会改用本机摄像头或模拟画面。") }
    let device = matches[0]
    var chosen: (AVCaptureDevice.Format, AVFrameRateRange)?
    for f in device.formats {
        let dim = CMVideoFormatDescriptionGetDimensions(f.formatDescription)
        guard dim.width == Int32(w), dim.height == Int32(h), fourCC(CMFormatDescriptionGetMediaSubType(f.formatDescription)) == "420v" else { continue }
        if let range = f.videoSupportedFrameRateRanges.first(where: { abs($0.maxFrameRate - fps) < 0.01 }) { chosen = (f, range); break }
    }
    guard let (format, range) = chosen else { throw Failure(description: "采集卡未宣告\(w)×\(h) NV12/\(fps)FPS；不会自动降低主屏分辨率。") }
    try FileManager.default.createDirectory(atPath: (path as NSString).deletingLastPathComponent, withIntermediateDirectories: true)
    let lockfd = open(path + ".lock", O_RDWR | O_CREAT, S_IRUSR | S_IWUSR)
    guard lockfd >= 0 else { throw Failure(description: "采集桥锁文件创建失败") }
    defer { Darwin.close(lockfd) }
    guard flock(lockfd, LOCK_EX | LOCK_NB) == 0 else { throw Failure(description: "已有采集桥使用此画面通道，请勿重复启动。") }
    let session = AVCaptureSession(), output = AVCaptureVideoDataOutput()
    let queue = DispatchQueue(label: "capture.native.frames"), collector = Collector(path, w, h, log)
    let oldFormat = device.activeFormat, oldMin = device.activeVideoMinFrameDuration, oldMax = device.activeVideoMaxFrameDuration
    var configured = false
    defer {
        if session.isRunning { session.stopRunning() }; queue.sync { collector.enabled = false; collector.writer = nil }
        if configured {
            do { try device.lockForConfiguration(); device.activeFormat = oldFormat; device.activeVideoMinFrameDuration = oldMin; device.activeVideoMaxFrameDuration = oldMax; device.unlockForConfiguration() }
            catch { log.emit("restore_error", ["message": String(describing: error)]) }
        }
    }
    session.beginConfiguration()
    var configuring = true
    defer { if configuring { session.commitConfiguration() } }
    let input = try AVCaptureDeviceInput(device: device)
    guard session.canAddInput(input), session.canAddOutput(output) else { throw Failure(description: "采集会话无法添加输入或输出") }
    session.addInput(input); session.addOutput(output)
    output.videoSettings = [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange]
    output.alwaysDiscardsLateVideoFrames = true; output.setSampleBufferDelegate(collector, queue: queue)
    func configure() throws { try device.lockForConfiguration(); defer { device.unlockForConfiguration() }; device.activeFormat = format; device.activeVideoMinFrameDuration = range.minFrameDuration; device.activeVideoMaxFrameDuration = range.minFrameDuration }
    try configure(); configured = true; session.commitConfiguration(); configuring = false; session.startRunning()
    let afterStart = CMTimeGetSeconds(device.activeVideoMinFrameDuration)
    try configure() // AVFoundation can reset the chosen rate during startRunning.
    log.emit("configured", ["device": device.localizedName, "uniqueID": device.uniqueID, "width": w, "height": h,
         "requested_fps": fps, "after_start_duration_s": afterStart,
         "reapplied_duration_s": CMTimeGetSeconds(device.activeVideoMinFrameDuration), "message": "采集会话已配置，等待真实首帧；配置值不等于实测帧率"])
    queue.sync { collector.enabled = true }
    let stop = Stop(); signal(SIGTERM, SIG_IGN); signal(SIGINT, SIG_IGN)
    let term = DispatchSource.makeSignalSource(signal: SIGTERM, queue: .global()), interrupt = DispatchSource.makeSignalSource(signal: SIGINT, queue: .global())
    term.setEventHandler { stop.request() }; interrupt.setEventHandler { stop.request() }; term.resume(); interrupt.resume()
    defer { term.cancel(); interrupt.cancel() }
    let start = DispatchTime.now().uptimeNanoseconds; var lastWaiting: UInt64 = 0
    while !stop.requested {
        Thread.sleep(forTimeInterval: 0.1)
        let state = queue.sync { (collector.frames, collector.last, collector.fatal) }
        // Read the clock AFTER the synchronized snapshot: a callback may otherwise
        // publish a timestamp newer than 'now', underflowing unsigned subtraction.
        let now = DispatchTime.now().uptimeNanoseconds
        if let error = state.2 { throw Failure(description: error) }
        if (state.1 == 0 ? elapsed(now, start) > 3_000_000_000 : elapsed(now, state.1) > 2_000_000_000), elapsed(now, lastWaiting) > 3_000_000_000 {
            lastWaiting = now; log.emit("waiting", ["frames": state.0, "message": "进程仍在运行，但尚无新视频帧；请核对采集卡HDMI输入/信号模式或其他应用占用，不是模型加载失败。"])
        }
        if seconds > 0 && Double(now - start) / 1e9 >= seconds { break }
    }
    session.stopRunning(); let stats = queue.sync { collector.statistics() }; log.emit("stopped", stats)
}
do { try run() } catch {
    Events(nil).emit("error", ["message": String(describing: error)])
    fputs("采集桥错误：\(error)\n", stderr); exit(2)
}
