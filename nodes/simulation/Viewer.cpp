#include "Logger.hpp"
#include "Viewer.hpp"
#include "runtime.hpp"
#include <stdexcept>
#include <algorithm>
#include <cstdlib>

namespace aviator {
Viewer &Viewer::self(GLFWwindow *window) {
    return *static_cast<Viewer *>(glfwGetWindowUserPointer(window));
}
Viewer::Viewer(mjModel *model) : model_(model) {
    const int left = mj_name2id(model, mjOBJ_BODY, "AR5-5_07L-W4C4A2_base");
    const int right = mj_name2id(model, mjOBJ_BODY, "AR5-5_07R-W4C4A2_base");
    arm_body_.resize(model->nbody);
    for (int i = 1; i < model->nbody; ++i)
        arm_body_[i] = i == left || i == right || arm_body_[model->body_parentid[i]];
    if (!glfwInit()) throw std::runtime_error("GLFW initialization failed; use --headless");
    window_ = glfwCreateWindow(1200, 900, "GoRobot | Dual arms  [C] Scene  [R] Reset", nullptr, nullptr);
    if (!window_) { glfwTerminate(); throw std::runtime_error("Cannot create viewer"); }
    glfwMakeContextCurrent(window_);
    glfwSwapInterval(1);
    mjv_defaultOption(&option_);
    mjv_defaultScene(&scene_); mjr_defaultContext(&context_);
    mjv_makeScene(model_, &scene_, 2000); mjr_makeContext(model_, &context_, mjFONTSCALE_150);
    resetCamera();
    glfwSetWindowUserPointer(window_, this);
    glfwSetMouseButtonCallback(window_, mouseButton);
    glfwSetCursorPosCallback(window_, mouseMove);
    glfwSetScrollCallback(window_, scroll);
    glfwSetKeyCallback(window_, key);
    glfwSetWindowFocusCallback(window_, focus);
    aviator::Logger::info("Camera: left drag rotate | right drag pan | Shift changes drag axis | wheel/middle drag "
        "zoom | C toggle cockpit | R reset view | Esc quit");
}
Viewer::~Viewer() {
    glfwMakeContextCurrent(window_);
    mjr_freeContext(&context_); mjv_freeScene(&scene_);
    glfwDestroyWindow(window_); glfwTerminate();
}
void Viewer::resetCamera() {
    mjv_defaultCamera(&camera_);
    camera_.azimuth = arms_only_ ? 152 : 90;
    camera_.elevation = arms_only_ ? -25 : -20;
    camera_.distance = arms_only_ ? 1.28 : 3.0;
    camera_.lookat[0] = arms_only_ ? -0.70 : -0.4;
    camera_.lookat[2] = arms_only_ ? 0.0 : 0.1;
    if (arms_only_ && std::getenv("GOROBOT_PAIRED_VIEW")) {
        camera_.distance = 2.12;
        camera_.lookat[2] = 0.1;
    }
}
void Viewer::mouseButton(GLFWwindow *window, int button, int action, int) {
    auto &v = self(window);
    const bool down = action == GLFW_PRESS;
    if (button == GLFW_MOUSE_BUTTON_LEFT) v.left_ = down;
    if (button == GLFW_MOUSE_BUTTON_MIDDLE) v.middle_ = down;
    if (button == GLFW_MOUSE_BUTTON_RIGHT) v.right_ = down;
    glfwGetCursorPos(window, &v.last_x_, &v.last_y_);
}
void Viewer::mouseMove(GLFWwindow *window, double x, double y) {
    auto &v = self(window);
    const double dx = x - v.last_x_, dy = y - v.last_y_;
    v.last_x_ = x; v.last_y_ = y;
    if (!v.left_ && !v.middle_ && !v.right_) return;
    int width, height;
    glfwGetWindowSize(window, &width, &height);
    if (height <= 0) return;
    const bool shift = glfwGetKey(window, GLFW_KEY_LEFT_SHIFT) == GLFW_PRESS ||
                       glfwGetKey(window, GLFW_KEY_RIGHT_SHIFT) == GLFW_PRESS;
    const mjtMouse action = v.right_ ? (shift ? mjMOUSE_MOVE_H : mjMOUSE_MOVE_V) :
        v.left_ ? (shift ? mjMOUSE_ROTATE_H : mjMOUSE_ROTATE_V) : mjMOUSE_ZOOM;
    // Same camera mapping as MuJoCo's bundled sample/basic.cc.
    mjv_moveCamera(v.model_, action, dx / height, dy / height, &v.scene_, &v.camera_);
}
void Viewer::scroll(GLFWwindow *window, double, double y) {
    auto &v = self(window);
    mjv_moveCamera(v.model_, mjMOUSE_ZOOM, 0, -0.05 * y, &v.scene_, &v.camera_);
}
void Viewer::key(GLFWwindow *window, int key, int, int action, int) {
    if (action != GLFW_PRESS) return;
    if (key == GLFW_KEY_C) {
        auto& v = self(window);
        v.arms_only_ = !v.arms_only_;
        v.resetCamera();
    }
    if (key == GLFW_KEY_R) self(window).resetCamera(); // does not reset robot/physics
    if (key == GLFW_KEY_ESCAPE) glfwSetWindowShouldClose(window, GLFW_TRUE);
}
void Viewer::focus(GLFWwindow *window, int focused) {
    if (!focused) {
        auto &v = self(window);
        v.left_ = v.middle_ = v.right_ = false;
    }
}
bool Viewer::draw(mjData *data, std::mutex &mutex) {
    glfwPollEvents();
    if (glfwWindowShouldClose(window_)) return false;
    mjrRect viewport{0, 0, 0, 0};
    glfwGetFramebufferSize(window_, &viewport.width, &viewport.height);
    if (viewport.width <= 0 || viewport.height <= 0) return true;
    { // Only the scene snapshot holds the physics lock; input/GPU/vsync do not.
        std::lock_guard<std::mutex> guard(mutex);
        mjv_updateScene(model_, data, &option_, nullptr, &camera_, mjCAT_ALL, &scene_);
    }
    // Filter the viewer snapshot only. Physics and the simulated camera still
    // see the unmodified AVIATOR environment, including all contact geometry.
    if (arms_only_) {
        auto* end = std::remove_if(scene_.geoms, scene_.geoms + scene_.ngeom, [&](const mjvGeom& g) {
            if (g.objtype == mjOBJ_SITE) return true;
            if (g.objtype != mjOBJ_GEOM || g.objid < 0) return false;
            const int body = model_->geom_bodyid[g.objid];
            return body != 0 && !arm_body_[body];
        });
        scene_.ngeom = static_cast<int>(end - scene_.geoms);
    }
    mjr_render(viewport, &scene_, &context_);
    if (recording_) capture(viewport);
    glfwSwapBuffers(window_);
    return true;
}

void Viewer::record(zmq::context_t &context, const char *endpoint) {
    recording_ = zmq::socket_t(context, zmq::socket_type::push);
    recording_.set(zmq::sockopt::linger, 0);
    recording_.set(zmq::sockopt::sndhwm, 2);
    recording_.set(zmq::sockopt::immediate, 1);
    recording_.connect(endpoint);
}

void Viewer::capture(mjrRect viewport) {
    const auto now = monotonic_us();
    if (now < capture_due_) return;
    capture_due_ = now + 33333;
    if (!(recording_.get(zmq::sockopt::events) & ZMQ_POLLOUT)) return;
    // Four bytes per pixel keep OpenGL rows aligned even after a window resize.
    const int w = viewport.width, h = viewport.height;
    zmq::message_t pixels(size_t(w) * h * 4);
    glReadPixels(0, 0, w, h, GL_BGRA, GL_UNSIGNED_BYTE, pixels.data());
    const auto header = nlohmann::json{{"view", "sim"}, {"us", monotonic_us()}, {"w", w}, {"h", h}}.dump();
    if (recording_.send(zmq::buffer(header), zmq::send_flags::dontwait | zmq::send_flags::sndmore))
        (void)recording_.send(pixels, zmq::send_flags::dontwait);
}
}
