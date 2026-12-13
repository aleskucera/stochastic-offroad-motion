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
  int n_across;             // lines of rim samples across the tread; 1 is the centerline only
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

// Finds the body height, roll and pitch of the plane through three hubs, given where each hub
// is on the map: `forward` and `left` are its horizontal distances from the body origin, along
// the heading and to the left of it, and `height` is its height in the map frame. The three
// points must not lie on one vertical plane.
//
// body_rest_from_hub_heights measures the same plane along the tilted body, where a hub is
// further from the origin than its horizontal distance. This one measures it over the ground,
// which is how the terrain under the hubs is laid out: on a plane of any slope the hub heights
// give the right pose at once, wherever the current pose has put the hubs.
//
// The slopes are the tangents of the tilt: slope_forward = -tan(pitch), and slope_left =
// tan(roll) / cos(pitch). The result is invalid beyond the same tilt as in
// body_rest_from_hub_heights, about 88 degrees.
__host__ __device__ inline BodyRest body_rest_from_hub_points(const float forward[3],
                                                              const float left[3],
                                                              const float height[3]) {
  // From hub 0 to the other two hubs, over the ground and in height
  float df1 = forward[1] - forward[0];
  float dl1 = left[1] - left[0];
  float dh1 = height[1] - height[0];
  float df2 = forward[2] - forward[0];
  float dl2 = left[2] - left[0];
  float dh2 = height[2] - height[0];

  // Twice the area of the hub triangle as seen from above
  float det = df1 * dl2 - df2 * dl1;

  // How much the plane rises per meter forward and per meter to the left, over the ground
  float slope_forward = (dh1 * dl2 - dh2 * dl1) / det;
  float slope_left = (df1 * dh2 - df2 * dh1) / det;

  // sin(tilt)^2 = slope^2 / (1 + slope^2), so the limit on the rises is this limit on the slopes
  float slope_squared = slope_forward * slope_forward + slope_left * slope_left;
  bool valid = slope_squared <= MAX_RISE_SQUARED / (1.0f - MAX_RISE_SQUARED);

  // Hub 0 is at height[0], so the origin is lower by what the plane rises on the way to hub 0
  float z = height[0] - forward[0] * slope_forward - left[0] * slope_left;

  float pitch = -atanf(slope_forward);
  float roll = atanf(slope_left * cosf(pitch));

  return {z, roll, pitch, valid};
}

// Finds how the body rests when it stands on three chosen wheels at a given placement.
//
// Starts from a level body and refines it settings.n_rounds times: place the three hubs on the
// map using the current roll and pitch, ask wheel_contact how high each hub must be there, and
// take the pose of the plane through the three hubs at those heights. The in_bounds and valid
// flags describe the last round that ran.
//
// The plane is fitted to where the hubs are on the map, not to their places on the body (see
// body_rest_from_hub_points). Fitted along the body, the pose would close in on the rest by a
// factor of only tan(slope)^2 per round: 6 rounds would read a 41 degree plane as 36 degrees.
//
// If the hub heights of a round differ by more than a rigid body allows, the refinement stops
// there and the result is invalid. The placeholder pose of such a round is not a real pose, and
// a further round started from it could land all three wheels on one level and report a valid
// rest that does not exist. The first round places the hubs as for a level body, so a plane
// steeper than 45 degrees is reported as invalid too.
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
  float hub_forward[3];  // where each hub is on the map, from the body origin: along the heading
  float hub_left[3];     // and to the left of it [m]

  float cos_yaw = cosf(placement.yaw);
  float sin_yaw = sinf(placement.yaw);

  for (int round = 0; round < settings.n_rounds; ++round) {
    BodyPose pose = {placement.x, placement.y, rest.z, placement.yaw, rest.pitch, rest.roll};

    // How high must each hub be, where the current pose puts it on the map?
    in_bounds = true;
    for (int k = 0; k < 3; ++k) {
      Vec3 hub = body_to_map(pose, {wheel[k].x, wheel[k].y, 0});
      WheelContact contact =
          wheel_contact(map, hub.x, hub.y, heading[k], robot.wheel_radius, robot.wheel_width,
                        settings.max_contact_angle, settings.n_side, settings.n_across);
      hub_height[k] = contact.center_height;
      in_bounds = in_bounds && contact.in_bounds;

      // The step from the body origin to the hub, turned from the map axes to the heading
      float dx = hub.x - placement.x;
      float dy = hub.y - placement.y;
      hub_forward[k] = dx * cos_yaw + dy * sin_yaw;
      hub_left[k] = -dx * sin_yaw + dy * cos_yaw;
    }

    // Can a rigid body have its hubs at those heights at all? If not, stop with the placeholder
    BodyRest previous = rest;
    rest = body_rest_from_hub_heights(wheel[0], hub_height[0], wheel[1], hub_height[1], wheel[2],
                                      hub_height[2]);
    if (!rest.valid) {
      break;
    }

    // The pose of the plane through the hubs where they are on the map
    rest = body_rest_from_hub_points(hub_forward, hub_left, hub_height);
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
  WheelContact contact =
      wheel_contact(map, hub.x, hub.y, heading, robot.wheel_radius, robot.wheel_width,
                    settings.max_contact_angle, settings.n_side, settings.n_across);
  triple_rest.in_bounds = triple_rest.in_bounds && contact.in_bounds;

  return hub.z - contact.center_height;
}

// How far the underside of the body is above the ground when the body is in the given rest [m]:
// the smallest height above the terrain among the sample points of all belly rectangles,
// measured straight up.
// Negative: the body would be in the ground, so the robot cannot stand on its wheels like this.
// INFINITY if the robot has no belly.
//
// triple_rest.in_bounds is cleared if any sample point fell outside the map.
__host__ __device__ inline float body_clearance(const HeightMap& map, const Robot& robot,
                                                const Placement& placement,
                                                TripleRest& triple_rest) {
  BodyRest rest = triple_rest.rest;
  BodyPose pose = {placement.x, placement.y, rest.z, placement.yaw, rest.pitch, rest.roll};

  float clearance = INFINITY;
  for (int i = 0; i < MAX_BELLIES; ++i) {
    Belly belly = robot.bellies[i];  // a rectangle that is not used has no sample points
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
