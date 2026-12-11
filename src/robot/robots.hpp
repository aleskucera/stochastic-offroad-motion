#pragma once

#include "robot/robot.cuh"

namespace som {

// Degrees to radians, so that the limits below can be read in degrees.
inline float radians(float degrees) { return degrees * 3.14159265358979f / 180.0f; }

// Helhest: two driven front wheels and one rear wheel. The body origin is on the front axle,
// midway between the front wheels, at the height of the hubs.
inline Robot helhest() {
  Robot robot = {};
  robot.n_wheels = 3;
  robot.wheels[0] = {0.0f, 0.365f};   // left
  robot.wheels[1] = {0.0f, -0.365f};  // right
  robot.wheels[2] = {-0.75f, 0.0f};   // rear
  robot.wheel_radius = 0.35f;         // [m]

  // The belly is one rectangle around everything on the underside of the frame, measured on the
  // 3D model: the frame runs at 0.10 m below the hubs from x = -0.83 to +0.20, 0.56 wide at the
  // front; the covers around the front axle reach 0.297 to each side, and bolt heads hang down
  // to 0.106. Beside the narrow tail the rectangle claims room that is not there: the safe side.
  // The ruler measurement of the chassis boxes puts the front edge at +0.11 instead of +0.20;
  // which one is right has not been checked on the robot, and the larger belly is the safe one.
  robot.belly.x_min = -0.85f;  // [m]
  robot.belly.x_max = 0.20f;   // [m]
  robot.belly.y_min = -0.30f;  // [m]
  robot.belly.y_max = 0.30f;   // [m]
  robot.belly.z = -0.11f;      // [m] below the hubs: 0.24 above flat ground
  // Sample points 0.05 m apart, for a map with cells of 0.05 m or larger
  robot.belly.nx = 22;
  robot.belly.ny = 13;

  // What a planner may commit to, inside what the robot survives
  robot.limits.roll_min = -radians(30.0f);   // [rad]
  robot.limits.roll_max = radians(30.0f);    // [rad]
  robot.limits.pitch_min = -radians(40.0f);  // [rad] climbing: nose up = NEGATIVE pitch
  robot.limits.pitch_max = radians(25.0f);   // [rad] descending: the robot is front-heavy
  robot.limits.clearance_min = 0.05f;        // [m]
  return robot;
}

}  // namespace som
