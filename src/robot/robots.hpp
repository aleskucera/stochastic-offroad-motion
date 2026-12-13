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
  robot.wheel_width = 0.10f;          // [m]

  // The underside, measured on the 3D model, is a box with a forked tail. The box runs at 0.10
  // below the hubs from x = -0.29 to +0.20, 0.56 wide; the covers around the front axle reach
  // 0.297 to each side, and bolt heads hang down to 0.106. Behind it the frame narrows to two
  // rails, 0.10 to each side of the middle, which end at x = -0.83; the rear wheel runs between
  // them. The belly is three rectangles, so that none lies over the rear wheel, whose own ground
  // would hit it: the wheel is 0.05 to each side, and at the height of the belly its front is at
  // x = -0.418.
  // The ruler measurement of the chassis boxes puts the front edge at +0.11 instead of +0.20;
  // which one is right has not been checked on the robot, and the larger belly is the safe one.
  //
  // The box, and the start of the narrowing behind it; its rear corners claim room that is not
  // there: the safe side
  robot.bellies[0].x_min = -0.41f;  // [m]
  robot.bellies[0].x_max = 0.20f;   // [m]
  robot.bellies[0].y_min = -0.30f;  // [m]
  robot.bellies[0].y_max = 0.30f;   // [m]
  robot.bellies[0].z = -0.11f;      // [m] below the hubs: 0.24 above flat ground
  robot.bellies[0].nx = 14;
  robot.bellies[0].ny = 13;
  // The left rail, with the brackets on its outer side and the end of the narrowing
  robot.bellies[1].x_min = -0.85f;  // [m]
  robot.bellies[1].x_max = -0.41f;  // [m]
  robot.bellies[1].y_min = 0.08f;   // [m]
  robot.bellies[1].y_max = 0.22f;   // [m]
  robot.bellies[1].z = -0.11f;      // [m]
  robot.bellies[1].nx = 10;
  robot.bellies[1].ny = 4;
  // The right rail
  robot.bellies[2] = robot.bellies[1];
  robot.bellies[2].y_min = -0.22f;  // [m]
  robot.bellies[2].y_max = -0.08f;  // [m]
  // Sample points of all three are 0.05 m apart, for a map with cells of 0.05 m or larger

  // What a planner may commit to, inside what the robot survives
  robot.limits.roll_min = -radians(30.0f);   // [rad]
  robot.limits.roll_max = radians(30.0f);    // [rad]
  robot.limits.pitch_min = -radians(40.0f);  // [rad] climbing: nose up = NEGATIVE pitch
  robot.limits.pitch_max = radians(25.0f);   // [rad] descending: the robot is front-heavy
  robot.limits.clearance_min = 0.05f;        // [m]
  return robot;
}

// Pyros: four steered wheels, two in front and two behind. The body origin is midway between the
// four hubs, at their height. Wheel order: front left, front right, rear left, rear right.
//
// Where the numbers come from: the 3D model of the robot (pyros-3d-model, 2026-12), not the
// robot itself. The wheel radius and width are measured on the wheel mesh. The wheelbase, the
// track and the hub height are NOT in the model: its description reads them from
// config/pyro_vehicle.yaml, which was not available. They are inferred here:
//   - wheelbase 1.537: the chassis mesh is mounted 0.7685 from the body center, and the brackets
//     in the wheel arches sit at +-0.76;
//   - track 1.27, good to about 0.03: a 0.33 wheel clears the gussets in the arch only with its
//     center 0.64 or more to the side, and the model's collision box, 1.5 wide, puts the wheel
//     centers at 0.635;
//   - hubs 0.02 below the model's origin: the collision box ends 0.35 below it. The origin here
//     is at hub height, so every height of the model is 0.02 higher here.
// Replace them when the file or a tape measure is at hand.
inline Robot pyros() {
  Robot robot = {};
  robot.n_wheels = 4;
  robot.wheels[0] = {0.7685f, 0.635f};    // front left
  robot.wheels[1] = {0.7685f, -0.635f};   // front right
  robot.wheels[2] = {-0.7685f, 0.635f};   // rear left
  robot.wheels[3] = {-0.7685f, -0.635f};  // rear right
  robot.wheel_radius = 0.33f;             // [m]
  robot.wheel_width = 0.23f;              // [m]

  // The underside of the model is a cross, because the wheels sit in arches of the body: a strip
  // down the middle, 0.34 to each side, from the rear at x = -1.11 to a plate ahead of the nose
  // at +1.23; and pods between the wheels of each side, x within 0.37, out to 0.725. The belly
  // is three rectangles that, together with the wheels, fill the footprint of the robot. They
  // reach up to the wheels and stop 0.01 short of them, so that none lies under a wheel, whose
  // own ground would hit it, and they do not overlap, so that no ground is sampled twice. Where
  // they are larger than the strip and the pods they claim room that is not there: the safe
  // side. Only the corners ahead of the front wheels and behind the rear wheels are left out,
  // where the body has nothing.
  //
  // The strip, widened to the wheels' inner faces at 0.52, at the height of its lowest part, the
  // front plate. It also holds the inner part of the pods, which are higher.
  robot.bellies[0].x_min = -1.11f;  // [m]
  robot.bellies[0].x_max = 1.23f;   // [m]
  robot.bellies[0].y_min = -0.51f;  // [m]
  robot.bellies[0].y_max = 0.51f;   // [m]
  robot.bellies[0].z = -0.17f;      // [m] below the hubs: 0.16 above flat ground
  robot.bellies[0].nx = 48;
  robot.bellies[0].ny = 22;
  // The outer end of the left pod, in line with the wheels, which reach to 0.4385 from the
  // middle. It starts one sample spacing outside the strip. The pods are 0.14 below the hubs and
  // their fins 0.16; this is the fins.
  robot.bellies[1].x_min = -0.43f;  // [m]
  robot.bellies[1].x_max = 0.43f;   // [m]
  robot.bellies[1].y_min = 0.56f;   // [m]
  robot.bellies[1].y_max = 0.725f;  // [m]
  robot.bellies[1].z = -0.16f;      // [m] below the hubs: 0.17 above flat ground
  robot.bellies[1].nx = 19;
  robot.bellies[1].ny = 5;
  // The outer end of the right pod
  robot.bellies[2] = robot.bellies[1];
  robot.bellies[2].y_min = -0.725f;  // [m]
  robot.bellies[2].y_max = -0.56f;   // [m]
  // Sample points of all three are 0.05 m apart, for a map with cells of 0.05 m or larger

  // Roll: the maker's catalogue (VOP CZ, TAROS PYRO) gives a transverse slope of at most 30 deg.
  // Pitch: NOT from any source. The catalogue gives no climbing limit and nothing gives the height
  // of the center of mass; 30 deg is a choice, to be replaced by a measured limit.
  robot.limits.roll_min = -radians(30.0f);   // [rad]
  robot.limits.roll_max = radians(30.0f);    // [rad]
  robot.limits.pitch_min = -radians(30.0f);  // [rad] climbing: nose up = NEGATIVE pitch
  robot.limits.pitch_max = radians(30.0f);   // [rad] descending
  robot.limits.clearance_min = 0.05f;        // [m]
  return robot;
}

}  // namespace som
