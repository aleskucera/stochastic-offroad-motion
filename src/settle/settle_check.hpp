#pragma once

#include <cmath>

#include "settle/settle.cuh"

namespace som {

// Checks for the inputs of the settle, to run once on the host before anything reaches a kernel.
// The settle itself checks nothing: a robot with two wheels or a setting of zero rounds gives
// numbers that look like results.
//
// Each function returns nullptr if the input is fine, and otherwise one sentence that says what
// is wrong with it.

// pi / 2 [rad]. Written with the digits that round to the same float as pi / 2 does.
const float QUARTER_TURN = 1.5707964f;

// A value that can be used as a length or an angle: not infinite and not NaN.
inline bool is_number(float value) { return std::isfinite(value); }

inline const char* robot_problem(const Robot& robot) {
  if (robot.n_wheels < 3 || robot.n_wheels > MAX_WHEELS) {
    return "n_wheels must be between 3 and MAX_WHEELS";
  }
  if (!(robot.wheel_radius > 0) || !is_number(robot.wheel_radius)) {
    return "wheel_radius must be a positive number";
  }
  if (!(robot.wheel_width >= 0) || !is_number(robot.wheel_width)) {
    return "wheel_width must be a number, 0 or above";
  }
  for (int i = 0; i < robot.n_wheels; ++i) {
    if (!is_number(robot.wheels[i].x) || !is_number(robot.wheels[i].y)) {
      return "a wheel position is not a number";
    }
  }

  // The body stands on three wheels that are not on one line; settle skips every other triple
  bool has_usable_triple = false;
  for (int i = 0; i < robot.n_wheels; ++i) {
    for (int j = i + 1; j < robot.n_wheels; ++j) {
      for (int k = j + 1; k < robot.n_wheels; ++k) {
        Wheel a = robot.wheels[i];
        Wheel b = robot.wheels[j];
        Wheel c = robot.wheels[k];
        float det = (b.x - a.x) * (c.y - a.y) - (c.x - a.x) * (b.y - a.y);
        has_usable_triple = has_usable_triple || fabsf(det) >= MIN_HUB_TRIANGLE_DET;
      }
    }
  }
  if (!has_usable_triple) {
    return "all wheels are on one line, so no three of them can carry the body";
  }

  // A belly is optional, and so is each of its rectangles, but half a rectangle is a mistake
  for (int i = 0; i < MAX_BELLIES; ++i) {
    const Belly& belly = robot.bellies[i];
    if (belly.nx == 0 && belly.ny == 0) {
      continue;
    }
    if (belly.nx < 2 || belly.ny < 2) {
      return "belly.nx and belly.ny must both be 0 (rectangle not used) or both at least 2";
    }
    if (!(belly.x_min < belly.x_max) || !(belly.y_min < belly.y_max)) {
      return "a belly rectangle must have x_min < x_max and y_min < y_max";
    }
    if (!is_number(belly.x_min) || !is_number(belly.x_max) || !is_number(belly.y_min) ||
        !is_number(belly.y_max) || !is_number(belly.z)) {
      return "a belly dimension is not a number";
    }
  }

  // Limits left out of a robot description are all zero, and would allow only a perfectly level
  // body. A level body must be strictly inside both ranges, which catches that.
  const Limits& limits = robot.limits;
  if (!(limits.roll_min < 0 && limits.roll_max > 0)) {
    return "the limits must have roll_min < 0 < roll_max; limits left out are all zero";
  }
  if (!(limits.pitch_min < 0 && limits.pitch_max > 0)) {
    return "the limits must have pitch_min < 0 < pitch_max; limits left out are all zero";
  }
  if (!(limits.roll_min > -QUARTER_TURN && limits.roll_max < QUARTER_TURN &&
        limits.pitch_min > -QUARTER_TURN && limits.pitch_max < QUARTER_TURN)) {
    return "the roll and pitch limits must be within a quarter turn, in radians";
  }
  if (!is_number(limits.clearance_min)) {
    return "limits.clearance_min is not a number";
  }

  return nullptr;
}

inline const char* settings_problem(const SettleSettings& settings) {
  if (!(settings.max_contact_angle > 0 && settings.max_contact_angle <= QUARTER_TURN)) {
    return "max_contact_angle must be above 0 and at most a quarter turn, in radians";
  }
  if (settings.n_side < 1) {
    return "n_side must be at least 1";
  }
  if (settings.n_rounds < 1) {
    return "n_rounds must be at least 1";
  }
  if (settings.n_across < 1) {
    return "n_across must be at least 1";
  }
  return nullptr;
}

}  // namespace som
