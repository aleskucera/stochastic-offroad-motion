#pragma once

#include <cmath>

#include "heightmap.cuh"
#include "pose.cuh"
#include "robot.cuh"
#include "wheel.cuh"

struct Placement {
  float x, y;               // position of the body origin on the map [m]
  float yaw;                // heading [rad]
  float steer[MAX_WHEELS];  // steering angle of each wheel, in the robot's wheel order [rad]
};

struct BodyRest {
  float z;      // height of the body origin in the map frame [m]
  float roll;   // [rad]
  float pitch;  // [rad]
  bool valid;   // false if no rigid pose reaches the hub heights; the pose is then a placeholder
};

struct SettleSettings {
  float max_contact_angle;  // [rad]
  int n_side;               // rim samples on each side of the wheel bottom
  int n_rounds;             // how many times the pose is refined
};

struct TripleRest {
  BodyRest rest;
  bool in_bounds;  // false if a wheel sample fell outside the map
};

struct WheelTriple {
  int index[3];  // which three wheels carry the body
};

// Largest allowed value of rise_forward^2 + rise_left^2, see body_rest_from_hub_heights. A real
// pose never exceeds 1, which is a tilt of 90 degrees; this stops just short of it (about 88
// degrees), where the angle formulas are still safe from rounding.
const float MAX_RISE_SQUARED = 0.999f;

// Finds the body height, roll and pitch that put three wheel hubs at given heights.
//
// w0, w1, w2 are hub positions in the body frame; h0, h1, h2 are the heights those hubs must
// have in the map frame. The hubs must not lie on one line.
//
// A body point (x, y, 0) is at height  z + x * rise_forward + y * rise_left  on the map, where
// rise_forward = -sin(pitch) and rise_left = sin(roll) * cos(pitch). Three hubs give three such
// equations; they are solved for z and the two rises, which are then turned into angles.
//
// If the heights differ by more than a rigid body allows (a wall or a cliff between two wheels),
// no pose exists. The result is then marked invalid and holds a steep but finite pose.
__host__ __device__ inline BodyRest body_rest_from_hub_heights(Wheel w0, float h0, Wheel w1,
                                                               float h1, Wheel w2, float h2) {
  // From hub 0 to the other two hubs: the step on the body, and the step in height
  float dx1 = w1.x - w0.x;
  float dy1 = w1.y - w0.y;
  float dh1 = h1 - h0;
  float dx2 = w2.x - w0.x;
  float dy2 = w2.y - w0.y;
  float dh2 = h2 - h0;

  // Twice the area of the hub triangle; zero when the hubs lie on one line
  float det = dx1 * dy2 - dx2 * dy1;

  // How much the body rises per meter forward and per meter to the left
  float rise_forward = (dh1 * dy2 - dh2 * dy1) / det;
  float rise_left = (dx1 * dh2 - dx2 * dh1) / det;

  // The two rises are components of a unit vector (the map's vertical, seen from the body), so
  // for a real pose their squares sum to at most 1. Beyond the limit, shrink both to the limit
  // so that the angles below stay finite.
  float rise_squared = rise_forward * rise_forward + rise_left * rise_left;
  bool valid = rise_squared <= MAX_RISE_SQUARED;
  if (!valid) {
    float shrink = sqrtf(MAX_RISE_SQUARED / rise_squared);
    rise_forward *= shrink;
    rise_left *= shrink;
  }

  // Hub 0 is at h0, so the origin is lower by what the body rises on the way to hub 0
  float z = h0 - w0.x * rise_forward - w0.y * rise_left;

  float pitch = -asinf(rise_forward);
  float roll = asinf(rise_left / cosf(pitch));

  return {z, roll, pitch, valid};
}

// Finds how the body rests when it stands on three chosen wheels at a given placement.
//
// Starts from a level body and refines it settings.n_rounds times: place the three hubs on the
// map using the current roll and pitch, ask wheel_contact how high each hub must be there, and
// solve for the body pose that puts the hubs at those heights. The in_bounds and valid flags
// describe the last round that ran.
//
// If a round finds no rigid pose, the refinement stops there and the result is invalid. The
// placeholder pose of such a round is not a real pose, and a further round started from it could
// land all three wheels on one level and report a valid rest that does not exist.
//
// settings.n_rounds must be at least 1; with 0 the result is the level starting pose at height 0.
// The three wheels must not lie on one line.
__host__ __device__ inline TripleRest settle_on_three_wheels(const HeightMap& map,
                                                             const Robot& robot,
                                                             const Placement& placement,
                                                             const SettleSettings& settings,
                                                             WheelTriple triple) {
  // The three carrying wheels and the map heading of each; these do not change between rounds
  Wheel wheel[3];
  float heading[3];
  for (int k = 0; k < 3; ++k) {
    wheel[k] = robot.wheels[triple.index[k]];
    heading[k] = placement.yaw + placement.steer[triple.index[k]];
  }

  BodyRest rest = {0, 0, 0, true};  // start level
  bool in_bounds = true;
  float hub_height[3];

  for (int round = 0; round < settings.n_rounds; ++round) {
    BodyPose pose = {placement.x, placement.y, rest.z, placement.yaw, rest.pitch, rest.roll};

    // How high must each hub be, where the current pose puts it on the map?
    in_bounds = true;
    for (int k = 0; k < 3; ++k) {
      Vec3 hub = body_to_map(pose, {wheel[k].x, wheel[k].y, 0});
      WheelContact contact = wheel_contact(map, hub.x, hub.y, heading[k], robot.wheel_radius,
                                           settings.max_contact_angle, settings.n_side);
      hub_height[k] = contact.center_height;
      in_bounds = in_bounds && contact.in_bounds;
    }

    // The body pose that puts the three hubs at those heights
    rest = body_rest_from_hub_heights(wheel[0], hub_height[0], wheel[1], hub_height[1], wheel[2],
                                      hub_height[2]);
    if (!rest.valid) {
      break;
    }
  }

  return {rest, in_bounds};
}
