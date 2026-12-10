#pragma once

#include <cmath>

#include "common/pose.cuh"
#include "robot/robot.cuh"
#include "robot/wheel.cuh"
#include "terrain/heightmap.cuh"

namespace som {

const int MAX_RESTS = MAX_WHEELS - 2;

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
  bool in_bounds;   // false if a wheel sample fell outside the map
  float last_step;  // how far the pose moved in the last round [m] and [rad]; small when settled
};

struct WheelTriple {
  int index[3];  // which three wheels carry the body
};

struct Settle {
  TripleRest rest[MAX_RESTS];  // the poses the robot can rock between, best first
  float clearance[MAX_RESTS];  // underside above the ground at each rest [m]; see body_clearance
  float gap[MAX_RESTS];        // smallest gap among the wheels each rest leaves out [m]
  int n_rests;                 // robot.n_wheels - 2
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
// last_step tells whether the refinement settled: it is how far the pose moved in the final
// round. Beside a wall or a curb edge the rounds can swing between two poses forever, because a
// tilted body pulls its hubs inward and a wheel then loses, and regains, its hold on the edge.
// last_step then stays large (centimeters to a meter) and the rest must not be trusted; on
// ordinary ground it is far below a millimeter. After a single round it compares with the level
// start at height 0, so it is large as well. It is not meaningful for an invalid rest.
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
  float last_step = INFINITY;  // not known to be settled until a round says so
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
    BodyRest previous = rest;
    rest = body_rest_from_hub_heights(wheel[0], hub_height[0], wheel[1], hub_height[1], wheel[2],
                                      hub_height[2]);
    if (!rest.valid) {
      break;
    }

    // How far this round moved the pose: the largest change among height, roll and pitch
    last_step = fmaxf(fabsf(rest.z - previous.z),
                      fmaxf(fabsf(rest.roll - previous.roll), fabsf(rest.pitch - previous.pitch)));
  }

  return {rest, in_bounds, last_step};
}

// How far a wheel is above the ground when the body is in the given rest [m].
//
// Meant for the wheel that the rest does not stand on. The body is rigid, so that wheel's hub is
// already fixed by the rest. Positive: the wheel hangs in the air. Zero: it just touches.
// Negative: it would be under the ground, so the body cannot be in this rest.
//
// The answer depends on the terrain under this wheel, so triple_rest.in_bounds is cleared if any
// of the wheel's samples fell outside the map.
__host__ __device__ inline float wheel_gap(const HeightMap& map, const Robot& robot,
                                           const Placement& placement,
                                           const SettleSettings& settings, TripleRest& triple_rest,
                                           int wheel_number) {
  // Where the rest puts the hub
  BodyRest rest = triple_rest.rest;
  BodyPose pose = {placement.x, placement.y, rest.z, placement.yaw, rest.pitch, rest.roll};
  Wheel wheel = robot.wheels[wheel_number];
  Vec3 hub = body_to_map(pose, {wheel.x, wheel.y, 0});

  // How high the hub would have to be there for the wheel to rest on the ground
  float heading = placement.yaw + placement.steer[wheel_number];
  WheelContact contact = wheel_contact(map, hub.x, hub.y, heading, robot.wheel_radius,
                                       settings.max_contact_angle, settings.n_side);
  triple_rest.in_bounds = triple_rest.in_bounds && contact.in_bounds;

  return hub.z - contact.center_height;
}

// How far the underside of the body is above the ground when the body is in the given rest [m]:
// the smallest height above the terrain among the belly's sample points, measured straight up.
// Negative: the body would be in the ground, so the robot cannot stand on its wheels like this.
// INFINITY if the robot has no belly.
//
// triple_rest.in_bounds is cleared if any sample point fell outside the map.
__host__ __device__ inline float body_clearance(const HeightMap& map, const Robot& robot,
                                                const Placement& placement,
                                                TripleRest& triple_rest) {
  BodyRest rest = triple_rest.rest;
  BodyPose pose = {placement.x, placement.y, rest.z, placement.yaw, rest.pitch, rest.roll};
  Belly belly = robot.belly;

  float clearance = INFINITY;
  for (int iy = 0; iy < belly.ny; ++iy) {
    for (int ix = 0; ix < belly.nx; ++ix) {
      // Evenly spread, with the first and the last point on the edges of the rectangle
      float x = belly.x_min + (belly.x_max - belly.x_min) * ix / (belly.nx - 1);
      float y = belly.y_min + (belly.y_max - belly.y_min) * iy / (belly.ny - 1);

      Vec3 point = body_to_map(pose, {x, y, belly.z});
      HeightSample ground = sample_height(map, point.x, point.y);
      triple_rest.in_bounds = triple_rest.in_bounds && ground.in_bounds;

      clearance = fminf(clearance, point.z - ground.height);
    }
  }
  return clearance;
}

// Below this, three hubs count as lying on one line and cannot carry the body. It is twice the
// area of the hub triangle [m^2]; on a real robot that is a few tenths.
const float MIN_HUB_TRIANGLE_DET = 1e-6f;

// Finds every pose in which the robot can rest at a given placement.
//
// A rigid body stands on three wheels. A triple of wheels is a rest if no other wheel would be
// under the ground, that is, if the smallest gap among the wheels it leaves out is not negative.
// On uneven ground a robot with n wheels has at most n - 2 such triples and can rock between
// them; on a plane they all describe the same pose. It has fewer when a wheel cannot reach the
// ground in any rest, as a middle wheel of a six-wheel robot over a dip.
//
// Every triple is settled and scored by that smallest gap, and the n - 2 best are returned, best
// first. Taking the best n - 2, and not those with a gap >= 0, needs no tolerance on flat ground,
// where every gap is zero up to rounding. A returned candidate is a real rest only if its `valid`
// flag is set and its gap is not clearly negative; summarize_settle draws that line.
//
// With three wheels nothing is left out: one rest is returned and its gap is INFINITY.
//
// Each returned rest also gets its clearance, the height of the body's underside above the
// ground; see body_clearance. A rest with a negative clearance is a pose the wheels allow but the
// body does not: the robot would lie on its belly there.
__host__ __device__ inline Settle settle(const HeightMap& map, const Robot& robot,
                                         const Placement& placement,
                                         const SettleSettings& settings) {
  // Every slot starts invalid, unsettled and with the worst gap, so any real rest replaces it
  Settle result;
  result.n_rests = robot.n_wheels - 2;
  for (int slot = 0; slot < result.n_rests; ++slot) {
    result.rest[slot] = {{0, 0, 0, false}, false, INFINITY};
    result.gap[slot] = -INFINITY;
  }

  // Every triple of wheels i < j < k, each exactly once
  for (int i = 0; i < robot.n_wheels; ++i) {
    for (int j = i + 1; j < robot.n_wheels; ++j) {
      for (int k = j + 1; k < robot.n_wheels; ++k) {
        Wheel a = robot.wheels[i];
        Wheel b = robot.wheels[j];
        Wheel c = robot.wheels[k];
        float det = (b.x - a.x) * (c.y - a.y) - (c.x - a.x) * (b.y - a.y);
        if (fabsf(det) < MIN_HUB_TRIANGLE_DET) {
          continue;
        }

        TripleRest triple_rest =
            settle_on_three_wheels(map, robot, placement, settings, {{i, j, k}});

        // Smallest gap among the wheels this triple leaves out; an invalid rest ranks last
        float min_gap = -INFINITY;
        if (triple_rest.rest.valid) {
          min_gap = INFINITY;
          for (int other = 0; other < robot.n_wheels; ++other) {
            if (other == i || other == j || other == k) {
              continue;
            }
            float gap = wheel_gap(map, robot, placement, settings, triple_rest, other);
            min_gap = fminf(min_gap, gap);
          }
        }

        // Insert into the list of the best rests: find the first slot this one beats, move that
        // slot and the ones after it down by one (from the bottom up), and take its place
        for (int slot = 0; slot < result.n_rests; ++slot) {
          if (min_gap > result.gap[slot]) {
            for (int s = result.n_rests - 1; s > slot; --s) {
              result.rest[s] = result.rest[s - 1];
              result.gap[s] = result.gap[s - 1];
            }
            result.rest[slot] = triple_rest;
            result.gap[slot] = min_gap;
            break;
          }
        }
      }
    }
  }

  // The clearance of the rests that were kept, measured once the ranking is final. An invalid
  // rest has no pose to measure and gets the worst value.
  for (int slot = 0; slot < result.n_rests; ++slot) {
    result.clearance[slot] = -INFINITY;
    if (result.rest[slot].rest.valid) {
      result.clearance[slot] = body_clearance(map, robot, placement, result.rest[slot]);
    }
  }

  return result;
}

}  // namespace som
