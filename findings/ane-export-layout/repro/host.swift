import CoreAI
import Darwin
import Foundation

struct Input: Decodable { let name: String; let shape: [Int]; let path: String }
struct Arm: Decodable { let name: String; let model: String; let inputs: [Input]; let output_shape: [Int] }
struct Config: Decodable { let arms: [Arm]; let controls: Int; let skip: Double; let seconds: Double; let schedule: [Int] }
struct Failure: Error { let text: String }

@main struct Host {
    static func now() -> UInt64 { DispatchTime.now().uptimeNanoseconds }
    static func save(_ value: Any, _ url: URL) throws { try JSONSerialization.data(withJSONObject: value, options: [.sortedKeys]).write(to: url, options: .atomic) }

    static func load(_ input: Input) throws -> NDArray {
        let data = try Data(contentsOf: URL(fileURLWithPath: input.path))
        let count = input.shape.reduce(1, *)
        guard data.count == count * 2 else { throw Failure(text: "input_size:" + input.name) }
        var strides = [Int](repeating: 1, count: input.shape.count)
        for i in (0..<strides.count - 1).reversed() { strides[i] = strides[i + 1] * input.shape[i + 1] }
        var array = NDArray(shape: input.shape, scalarType: .float16, strides: strides)
        array.mutableView(as: Float16.self).withUnsafeMutablePointer { p, _, _ in
            data.withUnsafeBytes { p.update(from: $0.bindMemory(to: Float16.self).baseAddress!, count: count) }
        }
        return array
    }

    static func copy(_ array: NDArray, _ shape: [Int]) throws -> Data {
        guard array.scalarType == .float16 else { throw Failure(text: "output_dtype") }
        return try array.view(as: Float16.self).withUnsafePointer { p, s, st in
            guard (0..<s.count).map({ s[$0] }) == shape else { throw Failure(text: "output_shape") }
            let strides = (0..<st.count).map { st[$0] }
            var out = [Float16](repeating: 0, count: shape.reduce(1, *))
            for i in 0..<out.count {
                var rest = i, offset = 0
                for axis in (0..<shape.count).reversed() { offset += (rest % shape[axis]) * strides[axis]; rest /= shape[axis] }
                out[i] = p[offset]
            }
            return out.withUnsafeBytes { Data($0) }
        }
    }

    static func main() async {
        let out = URL(fileURLWithPath: CommandLine.arguments[2])
        do {
            let config = try JSONDecoder().decode(Config.self, from: Data(contentsOf: URL(fileURLWithPath: CommandLine.arguments[1])))
            try save(["pid": getpid()], out.appendingPathComponent("ready.json"))
            while !FileManager.default.fileExists(atPath: out.appendingPathComponent("go").path) { try await Task.sleep(for: .milliseconds(20)) }
            var calls: [() async throws -> NDArray] = []
            var keep: [Any] = []
            var arms: [[String: Any]] = []
            for arm in config.arms {
                let start = now()
                let model = try await AIModel(contentsOf: URL(fileURLWithPath: arm.model), options: SpecializationOptions(preferredComputeUnitKind: .neuralEngine))
                guard let function = try model.loadFunction(named: "main") else { throw Failure(text: "no_main:" + arm.name) }
                let loaded = now()
                keep.append(model)
                let output = function.descriptor.outputNames[0]
                var inputs: [String: NDArray] = [:]
                for input in arm.inputs { inputs[input.name] = try load(input) }
                let fixed = inputs
                calls.append {
                    var result = try await function.run(inputs: fixed)
                    guard let array = result.remove(output)?.ndArray else { throw Failure(text: "missing_output") }
                    return array
                }
                try await Task.sleep(for: .milliseconds(200))
                let first = now()
                var last = try await calls[calls.count - 1]()
                let firstOutput = try copy(last, arm.output_shape)
                for _ in 1..<config.controls { last = try await calls[calls.count - 1]() }
                let end = now()
                let repeated = try copy(last, arm.output_shape) == firstOutput
                try firstOutput.write(to: out.appendingPathComponent(arm.name + ".raw"))
                try await Task.sleep(for: .milliseconds(200))
                arms.append(["name": arm.name, "load_ns": loaded - start, "start_ns": first, "end_ns": end, "calls": config.controls, "repeat_identical": repeated])
                try save(arms, out.appendingPathComponent("progress.json"))
            }
            try save(arms, out.appendingPathComponent("controls.json"))
            guard !config.schedule.isEmpty else { return }
            while !FileManager.default.fileExists(atPath: out.appendingPathComponent("bench").path) { try await Task.sleep(for: .milliseconds(20)) }
            var blocks: [[String: Any]] = []
            for index in config.schedule {
                let call = calls[index]
                let skipUntil = now() + UInt64(config.skip * 1e9)
                while now() < skipUntil { _ = try await call() }
                let start = now()
                let stop = start + UInt64(config.seconds * 1e9)
                var latencies: [UInt64] = []
                var previous = start
                repeat { _ = try await call(); let t = now(); latencies.append(t - previous); previous = t } while previous < stop
                latencies.sort()
                blocks.append(["arm": config.arms[index].name, "start_ns": start, "end_ns": previous, "calls": latencies.count,
                               "p50_ns": latencies[latencies.count / 2], "p95_ns": latencies[latencies.count * 95 / 100]])
            }
            try save(blocks, out.appendingPathComponent("blocks.json"))
        } catch {
            try? save(["error": String(describing: error)], out.appendingPathComponent("error.json"))
            exit(1)
        }
    }
}
