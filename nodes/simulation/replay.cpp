// Deterministic, headless retarget replay. One JSON command per line. Sample
// the physics *before* applying each command, without wall-clock or ZMQ jitter.
#include "simulation.hpp"
#include <cmath>
#include <iostream>
#include <stdexcept>

int main(int argc, char** argv) {
    try {
        if (argc != 2 && !(argc == 3 && std::string(argv[2]) == "--no-feedforward"))
            throw std::runtime_error("usage: simulation_replay MODEL.xml [--no-feedforward]");
        simulation::Simulation sim(argv[1]);
        sim.setRetargetFeedforward(argc == 2);
        if (std::abs(sim.model()->opt.timestep - .001) > 1e-12)
            throw std::runtime_error("replay requires 1 ms timestep");
        aviator::Message cmd{};
        cmd.topic = aviator::Topic::retarget_joints;
        auto& h = cmd.header;
        h.publisher_id = "retarget";
        h.clock_id = sim.clock();
        h.session_id = "replay";
        h.sequence = 0;
        std::uint64_t now = 0;
        std::string line;
        while (std::getline(std::cin, line)) {
            cmd.body = simulation::Json::parse(line);
            h.valid = cmd.body.at("valid").get<bool>();
            h.sample_mono_us = cmd.body.at("sample_mono_us").get<std::uint64_t>();
            ++h.sequence;
            const auto arrival = cmd.body.value("control_mono_us", h.sample_mono_us);
            if (!now) now = arrival;
            if (arrival > now + 10000000)
                throw std::runtime_error("recording gap above 10 s");
            for (; now < arrival; now += 1000) sim.step(now);
            if (!sim.retarget(cmd, now))
                throw std::runtime_error("rejected command " + std::to_string(h.sequence));
            std::cout << sim.state(false, now).body.at("arms").dump() << '\n';
        }
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
