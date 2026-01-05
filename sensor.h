#include <thread>
#include <chrono>
#include <atomic>
#include <functional>
#include <vector>
#include <cstdlib>

class MockSensor {
private:
    int id;
    float frequency; // Hz
    std::atomic<bool> running{false};
    std::thread workerThread;
    
    // Callback to the broker
    std::function<void(int, const float*)> onDataReceived;

public:
    MockSensor(int sensorId, float freq, std::function<void(int, const float*)> callback)
        : id(sensorId), frequency(freq), onDataReceived(callback) {}

    void start() {
        running = true;
        workerThread = std::thread([this]() {
            // Allocate a buffer for this sensor's "frame"
            std::vector<float> frameData(1024); 
            
            while (running) {
                // Simulate data generation (e.g., a sine wave or random noise)
                for (int i = 0; i < 1024; ++i) {
                    frameData[i] = static_cast<float>(rand()) / static_cast<float>(RAND_MAX);
                    printf("Sensor %d: Frame -> [ %f, %f, %f, %f, %f, %f, %f, %f, %f, %f ]\n", id, frameData[0], frameData[1], frameData[2], frameData[3], frameData[4], frameData[5], frameData[6], frameData[7], frameData[8], frameData[9]);
                }

                // Push to the Broker
                onDataReceived(id, frameData.data());

                // Control the frequency (e.g., 30Hz = 33.3ms sleep)
                std::this_thread::sleep_for(std::chrono::milliseconds(static_cast<int>(1000 / frequency)));
            }
        });
    }

    void stop() {
        running = false;
        if (workerThread.joinable()) {
            workerThread.join();
        }
    }
};