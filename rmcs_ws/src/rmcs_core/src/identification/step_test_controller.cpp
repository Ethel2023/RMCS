#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include <pluginlib/class_list_macros.hpp>
#include <rclcpp/logging.hpp>
#include <rclcpp/node.hpp>
#include <rmcs_executor/component.hpp>
#include <rmcs_msgs/switch.hpp>
#include <rmcs_utility/csv_writer.hpp>

#include "controller/pid/pid_calculator.hpp"

namespace rmcs_core::controller::identification {

namespace {

using Clock = std::chrono::steady_clock;

constexpr auto kFlushInterval = std::chrono::duration<double>(0.1);

template <typename T>
T require_parameter(rclcpp::Node& node, const std::string& name) {
    if (!node.has_parameter(name))
        throw std::runtime_error("Missing required parameter: " + name);
    return node.get_parameter(name).get_value<T>();
}

void load_optional_parameter(rclcpp::Node& node, const std::string& name, double& value) {
    node.get_parameter(name, value);
}

void configure_pid_limits(
    rclcpp::Node& node, const std::string& prefix, pid::PidCalculator& calculator) {
    load_optional_parameter(node, prefix + "_integral_min", calculator.integral_min);
    load_optional_parameter(node, prefix + "_integral_max", calculator.integral_max);
    load_optional_parameter(node, prefix + "_integral_split_min", calculator.integral_split_min);
    load_optional_parameter(node, prefix + "_integral_split_max", calculator.integral_split_max);
    load_optional_parameter(node, prefix + "_output_min", calculator.output_min);
    load_optional_parameter(node, prefix + "_output_max", calculator.output_max);
}

std::string normalize_target(std::string target) {
    while (!target.empty() && target.back() == '/')
        target.pop_back();

    if (target.empty())
        throw std::runtime_error("Parameter 'target' cannot be empty");

    if (target.front() != '/')
        target.insert(target.begin(), '/');

    return target;
}

std::string interface_name(const std::string& target, std::string_view suffix) {
    return target + "/" + std::string{suffix};
}

std::string sanitize_file_component(std::string_view text) {
    std::string sanitized;
    sanitized.reserve(text.size());

    for (const char ch : text) {
        if (std::isalnum(static_cast<unsigned char>(ch)))
            sanitized.push_back(ch);
        else
            sanitized.push_back('_');
    }

    if (sanitized.empty())
        sanitized = "target";

    return sanitized;
}

double wrap_to_pi(double angle) {
    constexpr double kPi = std::numbers::pi_v<double>;
    angle = std::remainder(angle, 2.0 * kPi);
    if (angle <= -kPi)
        angle += 2.0 * kPi;
    return angle;
}

enum class RemoteMode {
    kIdle,
    kTestCommand,
};

RemoteMode decode_remote_mode(rmcs_msgs::Switch switch_left, rmcs_msgs::Switch switch_right) {
    using rmcs_msgs::Switch;
    if (switch_left == Switch::MIDDLE && switch_right == Switch::UP)
        return RemoteMode::kTestCommand;
    return RemoteMode::kIdle;
}

enum class StepPhase {
    kHoming,
    kInitialHold,
    kStepHold,
    kResetHold,
};

std::string_view phase_name(StepPhase phase) {
    switch (phase) {
    case StepPhase::kHoming: return "homing";
    case StepPhase::kInitialHold: return "initial";
    case StepPhase::kStepHold: return "step";
    case StepPhase::kResetHold: return "reset";
    }
    return "unknown";
}

} // namespace

class StepTestController
    : public rmcs_executor::Component
    , public rclcpp::Node {
public:
    StepTestController()
        : Node(
              get_component_name(),
              rclcpp::NodeOptions{}.automatically_declare_parameters_from_overrides(true))
        , target_(normalize_target(require_parameter<std::string>(*this, "target")))
        , initial_setpoint_(require_parameter<double>(*this, "initial_setpoint"))
        , initial_hold_time_s_(require_parameter<double>(*this, "initial_hold_time"))
        , step_hold_time_s_(require_parameter<double>(*this, "step_hold_time"))
        , reset_hold_time_s_(require_parameter<double>(*this, "reset_hold_time"))
        , initial_hold_duration_(initial_hold_time_s_)
        , step_hold_duration_(step_hold_time_s_)
        , reset_hold_duration_(reset_hold_time_s_)
        , homing_tolerance_(require_parameter<double>(*this, "homing_tolerance"))
        , homing_settle_time_s_(require_parameter<double>(*this, "homing_settle_time"))
        , homing_settle_duration_(homing_settle_time_s_)
        , control_torque_name_(interface_name(target_, "control_torque"))
        , measured_torque_name_(interface_name(target_, "torque"))
        , measured_velocity_name_(interface_name(target_, "velocity_imu"))
        , measured_angle_name_(interface_name(target_, "angle")) {
        step_setpoints_ = get_parameter("step_setpoints").as_double_array();

        if (!std::isfinite(initial_setpoint_))
            throw std::runtime_error("initial_setpoint must be finite");
        if (!std::isfinite(initial_hold_time_s_) || initial_hold_time_s_ <= 0.0)
            throw std::runtime_error("initial_hold_time must be finite and positive");
        if (!std::isfinite(step_hold_time_s_) || step_hold_time_s_ <= 0.0)
            throw std::runtime_error("step_hold_time must be finite and positive");
        if (!std::isfinite(reset_hold_time_s_) || reset_hold_time_s_ <= 0.0)
            throw std::runtime_error("reset_hold_time must be finite and positive");
        if (!std::isfinite(homing_tolerance_) || homing_tolerance_ <= 0.0)
            throw std::runtime_error("homing_tolerance must be finite and positive");
        if (!std::isfinite(homing_settle_time_s_) || homing_settle_time_s_ <= 0.0)
            throw std::runtime_error("homing_settle_time must be finite and positive");
        if (step_setpoints_.empty())
            throw std::runtime_error("step_setpoints must not be empty");
        for (const double value : step_setpoints_) {
            if (!std::isfinite(value))
                throw std::runtime_error("step_setpoints entries must be finite");
        }

        position_pid_.kp = require_parameter<double>(*this, "position_kp");
        position_pid_.ki = require_parameter<double>(*this, "position_ki");
        position_pid_.kd = require_parameter<double>(*this, "position_kd");
        velocity_pid_.kp = require_parameter<double>(*this, "velocity_kp");
        velocity_pid_.ki = require_parameter<double>(*this, "velocity_ki");
        velocity_pid_.kd = require_parameter<double>(*this, "velocity_kd");

        configure_pid_limits(*this, "position", position_pid_);
        configure_pid_limits(*this, "velocity", velocity_pid_);

        homing_position_pid_.kp = require_parameter<double>(*this, "homing_position_kp");
        homing_position_pid_.ki = require_parameter<double>(*this, "homing_position_ki");
        homing_position_pid_.kd = require_parameter<double>(*this, "homing_position_kd");
        homing_velocity_pid_.kp = require_parameter<double>(*this, "homing_velocity_kp");
        homing_velocity_pid_.ki = require_parameter<double>(*this, "homing_velocity_ki");
        homing_velocity_pid_.kd = require_parameter<double>(*this, "homing_velocity_kd");

        configure_pid_limits(*this, "homing_position", homing_position_pid_);
        configure_pid_limits(*this, "homing_velocity", homing_velocity_pid_);

        register_input("/predefined/update_count", update_count_);
        register_input("/predefined/timestamp", timestamp_);
        register_input("/remote/switch/left", switch_left_);
        register_input("/remote/switch/right", switch_right_);
        register_input(measured_torque_name_, measured_torque_);
        register_input(measured_velocity_name_, measured_velocity_);
        register_input(measured_angle_name_, measured_angle_);

        register_output(control_torque_name_, control_torque_, nan_);
    }

    ~StepTestController() override { stop_test(true); }

    void before_updating() override {
        position_pid_.reset();
        velocity_pid_.reset();
        homing_position_pid_.reset();
        homing_velocity_pid_.reset();
        stop_test(true);

        *control_torque_ = nan_;
        angle_tracking_initialized_ = false;
        homing_settled_start_valid_ = false;
        last_switch_left_ = rmcs_msgs::Switch::UNKNOWN;
        last_switch_right_ = rmcs_msgs::Switch::UNKNOWN;
    }

    void update() override {
        update_angle_tracking(*measured_angle_);

        const auto current_switch_left = *switch_left_;
        const auto current_switch_right = *switch_right_;
        const auto remote_mode = decode_remote_mode(current_switch_left, current_switch_right);

        if (remote_mode == RemoteMode::kTestCommand
            && should_start_test(current_switch_left, current_switch_right))
            start_test();

        switch (remote_mode) {
        case RemoteMode::kTestCommand: handle_test_command(); break;
        case RemoteMode::kIdle: handle_idle(); break;
        }

        last_switch_left_ = current_switch_left;
        last_switch_right_ = current_switch_right;
    }

private:
    static constexpr double nan_ = std::numeric_limits<double>::quiet_NaN();

    void update_angle_tracking(double raw_angle) {
        current_wrapped_angle_ = wrap_to_pi(raw_angle);

        if (!angle_tracking_initialized_) {
            current_continuous_angle_ = current_wrapped_angle_;
            last_wrapped_angle_ = current_wrapped_angle_;
            angle_tracking_initialized_ = true;
            return;
        }

        current_continuous_angle_ += wrap_to_pi(current_wrapped_angle_ - last_wrapped_angle_);
        last_wrapped_angle_ = current_wrapped_angle_;
    }

    void handle_test_command() {
        if (!test_setpoint_valid_) {
            *control_torque_ = nan_;
            return;
        }

        *control_torque_ = calculate_pid_output(active_setpoint_);

        if (!test_active_)
            return;

        update_step_phase();
        if (test_active_)
            log_sample();
    }

    bool should_start_test(
        rmcs_msgs::Switch current_switch_left, rmcs_msgs::Switch current_switch_right) const {
        using rmcs_msgs::Switch;
        return last_switch_left_ == Switch::MIDDLE && last_switch_right_ == Switch::MIDDLE
            && current_switch_left == Switch::MIDDLE && current_switch_right == Switch::UP;
    }

    bool start_test() {
        stop_test(true);

        const auto path = build_csv_path();
        try {
            csv_writer_.open(path);
            csv_writer_.write_row(
                "update_count", "elapsed_s", control_torque_name_, measured_torque_name_,
                measured_velocity_name_, measured_angle_name_, "phase", "step_index", "setpoint");
            csv_writer_.flush();
        } catch (const std::exception& exception) {
            const auto path_string = path.string();
            RCLCPP_ERROR(
                get_logger(), "Failed to start step test log '%s': %s", path_string.c_str(),
                exception.what());
            return false;
        }

        current_csv_path_ = path;
        test_start_time_ = *timestamp_;
        phase_start_time_ = *timestamp_;
        next_flush_time_ =
            test_start_time_ + std::chrono::duration_cast<Clock::duration>(kFlushInterval);

        active_step_index_ = 0;
        active_setpoint_ = initial_setpoint_;
        active_phase_ = StepPhase::kHoming;
        test_setpoint_valid_ = true;
        test_active_ = true;
        homing_settled_start_valid_ = false;

        position_pid_.reset();
        velocity_pid_.reset();
        homing_position_pid_.reset();
        homing_velocity_pid_.reset();

        const auto path_string = current_csv_path_.string();
        RCLCPP_INFO(
            get_logger(), "Started multi-step test with automatic homing, %zu steps, log=%s",
            step_setpoints_.size(), path_string.c_str());
        return true;
    }

    void update_step_phase() {
        switch (active_phase_) {
        case StepPhase::kHoming: {
            update_homing_phase();
            return;
        }
        case StepPhase::kInitialHold: {
            if (*timestamp_ - phase_start_time_ < initial_hold_duration_)
                return;
            begin_step();
            return;
        }
        case StepPhase::kResetHold: {
            if (*timestamp_ - phase_start_time_ < reset_hold_duration_)
                return;
            begin_step();
            return;
        }
        case StepPhase::kStepHold: {
            if (*timestamp_ - phase_start_time_ < step_hold_duration_)
                return;
            advance_after_step();
            return;
        }
        }
    }

    void update_homing_phase() {
        const double position_error = wrap_to_pi(initial_setpoint_ - current_continuous_angle_);
        const bool position_reached = std::abs(position_error) <= homing_tolerance_;

        if (!position_reached) {
            homing_settled_start_valid_ = false;
            return;
        }

        if (!homing_settled_start_valid_) {
            homing_settled_start_ = *timestamp_;
            homing_settled_start_valid_ = true;
            return;
        }

        if (*timestamp_ - homing_settled_start_ < homing_settle_duration_)
            return;

        active_phase_ = StepPhase::kInitialHold;
        phase_start_time_ = *timestamp_;
        position_pid_.reset();
        velocity_pid_.reset();
    }

    void begin_step() {
        active_phase_ = StepPhase::kStepHold;
        active_setpoint_ = step_setpoints_[active_step_index_];
        phase_start_time_ = *timestamp_;
        position_pid_.reset();
        velocity_pid_.reset();
    }

    void advance_after_step() {
        if (active_step_index_ + 1 >= step_setpoints_.size()) {
            finish_test_sequence();
            return;
        }

        ++active_step_index_;
        active_phase_ = StepPhase::kResetHold;
        active_setpoint_ = initial_setpoint_;
        phase_start_time_ = *timestamp_;
        position_pid_.reset();
        velocity_pid_.reset();
    }

    double calculate_pid_output(double setpoint) {
        if (active_phase_ == StepPhase::kHoming)
            return calculate_homing_output();

        const double position_error = wrap_to_pi(setpoint - current_continuous_angle_);
        const double velocity_setpoint = position_pid_.update(position_error);
        return velocity_pid_.update(velocity_setpoint - *measured_velocity_);
    }

    double calculate_homing_output() {
        const double position_error = wrap_to_pi(initial_setpoint_ - current_continuous_angle_);
        const double velocity_setpoint = homing_position_pid_.update(position_error);
        return homing_velocity_pid_.update(velocity_setpoint - *measured_velocity_);
    }

    void log_sample() {
        const double elapsed_s =
            std::max(0.0, std::chrono::duration<double>(*timestamp_ - test_start_time_).count());

        csv_writer_.write_row(
            *update_count_, elapsed_s, *control_torque_, *measured_torque_, *measured_velocity_,
            current_wrapped_angle_, phase_name(active_phase_), active_step_index_,
            wrap_to_pi(active_setpoint_));

        if (*timestamp_ >= next_flush_time_) {
            csv_writer_.flush();
            while (*timestamp_ >= next_flush_time_) {
                next_flush_time_ += std::chrono::duration_cast<Clock::duration>(kFlushInterval);
            }
        }
    }

    void finish_test_sequence() {
        test_active_ = false;
        close_csv();

        RCLCPP_INFO(
            get_logger(), "Step test finished at setpoint=%.6f rad",
            wrap_to_pi(active_setpoint_));
    }

    void handle_idle() {
        stop_test(true);
        position_pid_.reset();
        velocity_pid_.reset();
        homing_position_pid_.reset();
        homing_velocity_pid_.reset();
        homing_settled_start_valid_ = false;
        *control_torque_ = nan_;
    }

    void stop_test(bool clear_setpoint_hold) {
        close_csv();
        test_active_ = false;
        if (clear_setpoint_hold)
            test_setpoint_valid_ = false;
    }

    void close_csv() {
        if (!csv_writer_.is_open())
            return;

        csv_writer_.flush();
        csv_writer_.close();
        current_csv_path_.clear();
    }

    std::filesystem::path build_csv_path() const {
        const auto file_name = std::string{"step_test_controller_"}
                             + sanitize_file_component(target_) + "_step_"
                             + std::to_string(*update_count_) + ".csv";
        return std::filesystem::path{"/tmp"} / file_name;
    }

    const std::string target_;
    const double initial_setpoint_;
    const double initial_hold_time_s_;
    const double step_hold_time_s_;
    const double reset_hold_time_s_;
    const std::chrono::duration<double> initial_hold_duration_;
    const std::chrono::duration<double> step_hold_duration_;
    const std::chrono::duration<double> reset_hold_duration_;
    const double homing_tolerance_;
    const double homing_settle_time_s_;
    const std::chrono::duration<double> homing_settle_duration_;

    const std::string control_torque_name_;
    const std::string measured_torque_name_;
    const std::string measured_velocity_name_;
    const std::string measured_angle_name_;

    std::vector<double> step_setpoints_;

    InputInterface<std::size_t> update_count_;
    InputInterface<Clock::time_point> timestamp_;
    InputInterface<rmcs_msgs::Switch> switch_left_;
    InputInterface<rmcs_msgs::Switch> switch_right_;
    InputInterface<double> measured_torque_;
    InputInterface<double> measured_velocity_;
    InputInterface<double> measured_angle_;

    OutputInterface<double> control_torque_;

    pid::PidCalculator position_pid_;
    pid::PidCalculator velocity_pid_;
    pid::PidCalculator homing_position_pid_;
    pid::PidCalculator homing_velocity_pid_;

    bool angle_tracking_initialized_ = false;
    double last_wrapped_angle_ = 0.0;
    double current_wrapped_angle_ = 0.0;
    double current_continuous_angle_ = 0.0;

    double active_setpoint_ = 0.0;
    StepPhase active_phase_ = StepPhase::kInitialHold;
    std::size_t active_step_index_ = 0;
    bool test_setpoint_valid_ = false;
    bool test_active_ = false;
    Clock::time_point test_start_time_{};
    Clock::time_point phase_start_time_{};
    Clock::time_point next_flush_time_{};
    Clock::time_point homing_settled_start_{};
    bool homing_settled_start_valid_ = false;
    rmcs_utility::CsvWriter csv_writer_;
    std::filesystem::path current_csv_path_;

    rmcs_msgs::Switch last_switch_left_ = rmcs_msgs::Switch::UNKNOWN;
    rmcs_msgs::Switch last_switch_right_ = rmcs_msgs::Switch::UNKNOWN;
};

} // namespace rmcs_core::controller::identification

PLUGINLIB_EXPORT_CLASS(
    rmcs_core::controller::identification::StepTestController, rmcs_executor::Component)
