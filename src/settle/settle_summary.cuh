#pragma once

#include "settle/settle.cuh"

namespace som {

// What a planner needs to know about one placement: the worst case over every real rest, the
// poses the robot can rock between. Only floats and ints, so the layout is the same on the host
// and the device.
struct SettleSummary {
  float z_min, z_max;          // body height [m]
  float roll_min, roll_max;    // [rad]
  float pitch_min, pitch_max;  // [rad]; nose-up is negative
  float clearance;             // smallest height of the underside above the ground [m]
  float rocking_gap;           // how far a wheel lifts when the robot rocks [m]: the largest gap
                               // of the rests; 0 for three wheels, which cannot rock
  float last_step;             // largest last_step of the rests; small when all of them settled
  int valid;                   // 1 if the robot can stand here; otherwise the numbers mean nothing
  int in_bounds;               // 1 if no sample of any real rest fell outside the map
  int feasible;                // 1 if valid and every real rest is inside the robot's limits
};

// A pose whose gap is below this has a wheel under the ground and is not a rest [m]. On flat
// ground every gap is zero up to rounding, so the limit must be below zero.
const float MIN_REAL_GAP = -1e-3f;

// Reduces every rest of a placement to one summary. The result does not depend on the order of
// the rests.
//
// settle returns n - 2 candidates, and each is one of three things:
//
//   a real rest      a rigid pose with no wheel under the ground. Only these enter the summary.
//   not a rest       a rigid pose that would put another wheel under the ground. It is skipped.
//                    A robot with more than four wheels often has fewer than n - 2 real rests:
//                    a middle wheel over lower ground hangs in every one of them.
//   no pose at all   the three wheels cannot be on the ground together, as with one wheel past
//                    the edge of a deep drop. The robot might stand on its other wheels or tip
//                    over the edge; that depends on its center of mass, which the model does not
//                    have. The placement is invalid: the safe side.
//
// The placement is valid if no candidate is of the third kind and at least one is a real rest.
//
// `feasible` compares the ranges with robot.limits. It does not look at last_step or in_bounds:
// whether an unsettled rest or a guessed height is acceptable is the caller's decision.
__host__ __device__ inline SettleSummary summarize_settle(const Settle& rests, const Robot& robot) {
  SettleSummary summary;
  summary.z_min = INFINITY;
  summary.z_max = -INFINITY;
  summary.roll_min = INFINITY;
  summary.roll_max = -INFINITY;
  summary.pitch_min = INFINITY;
  summary.pitch_max = -INFINITY;
  summary.clearance = INFINITY;
  summary.rocking_gap = -INFINITY;
  summary.last_step = 0;
  summary.valid = 1;
  summary.in_bounds = 1;

  int n_real = 0;
  for (int slot = 0; slot < rests.n_rests; ++slot) {
    const TripleRest& triple_rest = rests.rest[slot];
    const BodyRest& rest = triple_rest.rest;

    if (!rest.valid) {
      summary.valid = 0;  // no pose at all
      continue;
    }
    if (rests.gap[slot] < MIN_REAL_GAP) {
      continue;  // not a rest
    }
    ++n_real;

    summary.z_min = fminf(summary.z_min, rest.z);
    summary.z_max = fmaxf(summary.z_max, rest.z);
    summary.roll_min = fminf(summary.roll_min, rest.roll);
    summary.roll_max = fmaxf(summary.roll_max, rest.roll);
    summary.pitch_min = fminf(summary.pitch_min, rest.pitch);
    summary.pitch_max = fmaxf(summary.pitch_max, rest.pitch);
    summary.clearance = fminf(summary.clearance, rests.clearance[slot]);
    summary.last_step = fmaxf(summary.last_step, triple_rest.last_step);
    summary.rocking_gap = fmaxf(summary.rocking_gap, rests.gap[slot]);

    if (!triple_rest.in_bounds) {
      summary.in_bounds = 0;
    }
  }
  if (n_real == 0) {
    summary.valid = 0;
  }

  // A robot with three wheels has one rest and nothing left out; its gap is infinite, and it
  // cannot rock.
  if (rests.n_rests == 1) {
    summary.rocking_gap = 0;
  }

  const Limits& limits = robot.limits;
  bool inside = summary.roll_min >= limits.roll_min && summary.roll_max <= limits.roll_max &&
                summary.pitch_min >= limits.pitch_min && summary.pitch_max <= limits.pitch_max &&
                summary.clearance >= limits.clearance_min;
  summary.feasible = (summary.valid && inside) ? 1 : 0;

  return summary;
}

}  // namespace som
