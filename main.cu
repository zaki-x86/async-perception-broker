#include <iostream>
#include <memory>
#include <vector>
#include <thread>
#include <chrono>

#include "sensor.h"
#include "perception_worker.cu"


int main() {
    const size_t frameSize = 1024 * sizeof(float);
    
    // Initialize the Broker (2 GPU execution lanes)
    auto broker = std::make_shared<PerceptionBroker>(2, frameSize);

    // Create 3 Mock Sensors running at different speeds
    std::vector<std::unique_ptr<MockSensor>> sensors;
    
    // Sensor 0: Fast (60Hz)
    sensors.push_back(std::make_unique<MockSensor>(0, 60.0f, 
        [&](int id, const float* data) { broker->dispatch(id, data); }));

    // Sensor 1: Medium (30Hz)
    sensors.push_back(std::make_unique<MockSensor>(1, 30.0f, 
        [&](int id, const float* data) { broker->dispatch(id, data); }));

    // Sensor 2: Slow (10Hz)
    sensors.push_back(std::make_unique<MockSensor>(2, 10.0f, 
        [&](int id, const float* data) { broker->dispatch(id, data); }));

    // Start streaming
    for (auto& s : sensors) s->start();

    // Let it run for 5 seconds
    std::this_thread::sleep_for(std::chrono::seconds(5));

    // Cleanup
    for (auto& s : sensors) s->stop();
    broker->synchronizeAll();

    std::cout << "Streaming session finished." << std::endl;
    std::cout << "Dropped frames: " << broker->getDroppedFrames() << std::endl;
    return 0;
}