import CoreML
import Foundation

let arguments = CommandLine.arguments
let devices = MLModel.availableComputeDevices.map { device in
    switch device {
    case .cpu: return "CPU"
    case .gpu: return "GPU"
    case .neuralEngine: return "Neural Engine"
    @unknown default: return String(describing: device)
    }
}
guard arguments.count == 4 else {
    print("Core ML compute devices: \(devices)")
    print("Usage: swift coreml_probe.swift model.mlpackage rgb-f32.bin expected-f32.bin")
    exit(0)
}

let package = URL(fileURLWithPath: arguments[1])
let rgb = try Data(contentsOf: URL(fileURLWithPath: arguments[2]))
let reference = try Data(contentsOf: URL(fileURLWithPath: arguments[3]))
let shape: [NSNumber] = [1, 1, 512, 512, 3]
let input = try MLMultiArray(shape: shape, dataType: .float32)
guard rgb.count == input.count * MemoryLayout<Float>.stride else {
    fatalError("Invalid RGB input size")
}
input.withUnsafeMutableBufferPointer(ofType: Float.self) { buffer, _ in
    let bytes = UnsafeMutableRawBufferPointer(buffer)
    guard rgb.copyBytes(to: bytes) == rgb.count else { fatalError("Incomplete RGB input") }
}

let config = MLModelConfiguration()
config.computeUnits = .all
let compiled = try MLModel.compileModel(at: package)
let model = try MLModel(contentsOf: compiled, configuration: config)
let features = try MLDictionaryFeatureProvider(dictionary: ["rgb": input])
func predict() throws -> (MLFeatureProvider, Double) {
    let start = DispatchTime.now()
    let result = try model.prediction(from: features)
    let elapsedMs = Double(DispatchTime.now().uptimeNanoseconds - start.uptimeNanoseconds) / 1e6
    return (result, elapsedMs)
}
let (result, firstMs) = try predict()
let warmTimes = try (0..<3).map { _ in try predict().1 }
guard let name = result.featureNames.first,
      let output = result.featureValue(for: name)?.multiArrayValue,
      reference.count == output.count * MemoryLayout<Float>.stride
else { fatalError("Invalid Core ML output") }

var maxError: Float = 0
var sumError = 0.0
reference.withUnsafeBytes { bytes in
    let ref = bytes.bindMemory(to: Float.self)
    for i in 0..<output.count {
        let error = abs(output[i].floatValue - ref[i])
        maxError = max(maxError, error)
        sumError += Double(error)
    }
}
let stats: [String: Any] = [
    "available_devices": devices, "configured_compute_units": "all",
    "output_shape": output.shape, "first_pass_ms": firstMs,
    "warm_ms": warmTimes, "median_warm_ms": warmTimes.sorted()[1],
    "mae": sumError / Double(output.count), "max_error": maxError,
]
let json = try JSONSerialization.data(withJSONObject: stats, options: [.prettyPrinted, .sortedKeys])
print(String(decoding: json, as: UTF8.self))
