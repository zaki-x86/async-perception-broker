# The Architecture: "The Async Perception Broker"

In a standard (linear) CUDA program, the CPU is often idle while the GPU works, and vice versa. In our new architecture, we use Pipeline Interleaving. While the GPU is processing Frame 1, the CPU is already uploading Frame 2.

## System Overview

The Async Perception Broker is a multi-sensor, multi-stream CUDA processing system designed for real-time robotics applications. It handles multiple sensors running at different frequencies, load-balances them across GPU execution lanes, and processes vision data asynchronously.

### Key Features

- **Multi-Stream Processing**: Multiple independent CUDA streams for parallel execution
- **Load Balancing**: Sensors are distributed across workers using modulo-based routing
- **Frame Dropping**: Real-time system drops frames when workers are busy to maintain freshness
- **Thread-Safe**: Mutex-protected workers ensure safe concurrent access
- **Pinned Memory**: Fast DMA transfers using CUDA pinned host memory
- **Vision Processing**: Actual GPU kernels (threshold processing) applied to sensor data

## Architecture Flow

```mermaid
graph TD
    subgraph "Host (CPU) - Producer Layer"
        S0[Sensor 0: 60Hz] --> LB[Load Balancer]
        S1[Sensor 1: 30Hz] --> LB
        S2[Sensor 2: 10Hz] --> LB
        LB --> |"sensorId % numWorkers"| W1[Worker 0]
        LB --> |"sensorId % numWorkers"| W2[Worker 1]
    end

    subgraph "PerceptionBroker - Dispatch Layer"
        W1 --> |"try_lock()"| M1[Mutex 0]
        W2 --> |"try_lock()"| M2[Mutex 1]
        M1 -->|"Busy?"| DF[Dropped Frames Counter]
        M2 -->|"Busy?"| DF
    end

    subgraph "PCIe Bus - Transport Layer (DMA)"
        M1 --> |"cudaMemcpyAsync"| D1[Device Buffer 0]
        M2 --> |"cudaMemcpyAsync"| D2[Device Buffer 1]
    end

    subgraph "Device (GPU) - Execution Layer"
        subgraph "CUDA Stream 0"
            D1 --> K1[Threshold Kernel]
            K1 --> Out1[Pinned Output 0]
        end
        subgraph "CUDA Stream 1"
            D2 --> K2[Threshold Kernel]
            K2 --> Out2[Pinned Output 1]
        end
    end

    subgraph "Host (CPU) - Consumer Layer"
        Out1 -- "cudaMemcpyAsync" --> Fusion[Fusion Engine]
        Out2 -- "cudaMemcpyAsync" --> Fusion
    end

    style S0 fill:#f9f,stroke:#333
    style S1 fill:#f9f,stroke:#333
    style S2 fill:#f9f,stroke:#333
    style K1 fill:#00ff00,stroke:#333
    style K2 fill:#00ff00,stroke:#333
    style DF fill:#ff9999,stroke:#333
```

## Class Diagram

```mermaid
classDiagram
    class PerceptionBroker {
        -vector~unique_ptr~ManagedWorker~ managedWorkers
        -atomic~uint32_t~ droppedFrames
        +PerceptionBroker(int numStreams, size_t sizePerFrame)
        +dispatch(int sensorId, const float* h_inputData)
        +synchronizeAll()
        +getDroppedFrames() uint32_t
    }

    class ManagedWorker {
        -unique_ptr~StreamWorker~ worker
        -mutex mtx
    }

    class StreamWorker {
        -cudaStream_t stream
        -float* d_buffer
        -float* h_pinned_output
        -size_t size
        -int id
        +StreamWorker(int workerId, size_t bufferSize)
        +processAsync(const float* h_input)
    }

    class MockSensor {
        -int id
        -float frequency
        -atomic~bool~ running
        -thread workerThread
        -function~void(int, const float*)~ onDataReceived
        +MockSensor(int sensorId, float freq, callback)
        +start()
        +stop()
    }

    class VisionKernels {
        <<namespace>>
        +applyThresholdAsync(float* d_data, int n, float threshold, cudaStream_t stream)
    }

    PerceptionBroker *-- ManagedWorker : Contains
    ManagedWorker *-- StreamWorker : Owns
    StreamWorker ..> VisionKernels : Calls
    MockSensor ..> PerceptionBroker : Dispatches to
```

## Implementation Details

### PerceptionBroker

The central broker manages multiple `ManagedWorker` instances, each containing:
- A `StreamWorker` for GPU processing
- A `std::mutex` for thread-safe access

**Load Balancing**: Sensors are assigned to workers using `sensorId % numWorkers`, providing simple round-robin distribution.

**Frame Dropping**: When a worker is busy (mutex locked), incoming frames are dropped and the `droppedFrames` counter is incremented. This maintains real-time performance by prioritizing fresh data.

### StreamWorker

Each worker owns:
- A dedicated CUDA stream for asynchronous execution
- Device memory buffer (`d_buffer`) for GPU processing
- Pinned host memory (`h_pinned_output`) for fast DMA transfers

**Processing Pipeline**:
1. Async upload: `cudaMemcpyAsync` (Host → Device)
2. Kernel dispatch: `VisionKernels::applyThresholdAsync`
3. Async download: `cudaMemcpyAsync` (Device → Host)

### VisionKernels

The `VisionKernels` namespace provides GPU-accelerated vision processing:
- **Threshold Kernel**: Applies threshold filtering with normalization
  - Values below threshold → 0.0
  - Values above threshold → normalized to [0.0, 1.0] range

### MockSensor

Simulates real sensors with configurable frequencies:
- Generates random float data (1024 elements per frame)
- Runs in separate threads at specified Hz rates
- Calls broker's `dispatch()` method with sensor data

## Example Usage

```cpp
// Initialize broker with 2 GPU execution lanes
auto broker = std::make_shared<PerceptionBroker>(2, 1024 * sizeof(float));

// Create sensors at different frequencies
sensors.push_back(std::make_unique<MockSensor>(0, 60.0f, callback));  // Fast
sensors.push_back(std::make_unique<MockSensor>(1, 30.0f, callback));  // Medium
sensors.push_back(std::make_unique<MockSensor>(2, 10.0f, callback));  // Slow

// Start streaming
for (auto& s : sensors) s->start();

// Run for specified duration
std::this_thread::sleep_for(std::chrono::seconds(5));

// Cleanup and report
for (auto& s : sensors) s->stop();
broker->synchronizeAll();
std::cout << "Dropped frames: " << broker->getDroppedFrames() << std::endl;
```

## Performance Characteristics

- **Parallelism**: Multiple streams enable concurrent GPU processing
- **Overlap**: CPU-GPU work overlap via async operations
- **Real-Time**: Frame dropping ensures system responsiveness
- **Observability**: Dropped frame counter for monitoring system health