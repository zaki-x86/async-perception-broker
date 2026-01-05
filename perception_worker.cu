#include <mutex>
#include <memory>
#include <vector>
#include <cstdio>
#include <cuda_runtime.h>
#include "utils.cu"
#include "stream_worker.cu"

class PerceptionBroker {
private:
    struct ManagedWorker {
        std::unique_ptr<StreamWorker> worker;
        std::mutex mtx; // Protects the CUDA stream and buffers
    };

    std::vector<std::unique_ptr<ManagedWorker>> managedWorkers;
    std::atomic<uint32_t> droppedFrames;
public:
    PerceptionBroker(int numStreams, size_t sizePerFrame) {
        for (int i = 0; i < numStreams; ++i) {
            auto mw = std::make_unique<ManagedWorker>();
            mw->worker = std::make_unique<StreamWorker>(i, sizePerFrame);
            managedWorkers.push_back(std::move(mw));
        }
    }

    void dispatch(int sensorId, const float* h_inputData) {
        // Simple Load Balancing: Map sensor to worker
        int workerIdx = sensorId % managedWorkers.size();
        auto& mw = managedWorkers[workerIdx];

        // Try to lock the worker. If it's busy, in a real robot we might 
        // drop the frame (LIFO) to maintain "Real-Time" freshness.
        if (mw->mtx.try_lock()) {
            mw->worker->processAsync(h_inputData);
            mw->mtx.unlock();
        } else {
            // Log a "Dropped Frame" - classic robotics observability
            printf("Sensor %d: GPU worker %d busy, dropping frame\n", sensorId, workerIdx);
            droppedFrames++;
        }
    }

    void synchronizeAll() {
        // Wait for all streams to finish
        gpuErrchk(cudaDeviceSynchronize());
    }

    uint32_t getDroppedFrames() const {
        return droppedFrames.load();
    }
};