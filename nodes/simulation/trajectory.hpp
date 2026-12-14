#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

namespace simulation {
// Two causal moving averages after a slew limiter. A bounded input velocity V
// gives |accel| <= 2V/(N dt) and |jerk| <= 4V/(N M dt^2). Averages keep the
// reference inside the convex hull of the bounded input, even on reversals.
class Trajectory {
    struct Average {
        std::vector<double> buffer;
        size_t cursor = 0;
        double sum = 0;
        void reset(size_t n, double value) {
            buffer.assign(n, value);
            sum = value*n;
            cursor = 0;
        }
        double push(double value) {
            sum += value - buffer[cursor];
            buffer[cursor] = value;
            cursor = (cursor + 1) % buffer.size();
            return sum / buffer.size();
        }
    } first_, second_;
    double slew_ = 0, goal_ = 0, max_step_ = 0;
public:
    using Limits = std::array<double, 3>;
    Limits limits{};
    static bool valid(const Limits& l, double dt) {
        for (double x : l) if (!std::isfinite(x) || x <= 0) return false;
        return dt > 0 && l[0] <= 10 && l[1] <= 500 && l[2] <= 100000 &&
               2*l[0]/(l[1]*dt) <= 512 && 4*l[0]/(l[2]*dt*dt) <= 512*512;
    }
    void reset(double position, const Limits& l, double dt) {
        limits = l;
        slew_ = goal_ = position;
        max_step_ = l[0]*dt;
        const double area = 4*l[0]/(l[2]*dt*dt);
        const double n = std::ceil(std::max(2*l[0]/(l[1]*dt), std::sqrt(area)));
        first_.reset(static_cast<size_t>(n), position);
        second_.reset(static_cast<size_t>(std::ceil(area/n)), position);
    }
    void set(double goal) { goal_ = goal; }
    double advance() {
        slew_ += std::clamp(goal_ - slew_, -max_step_, max_step_);
        return second_.push(first_.push(slew_));
    }
};
}
