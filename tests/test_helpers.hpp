#pragma once

// The robots and the terrain that more than one test file uses.

#include <cmath>

#include "robot/robot.cuh"

const float PI = 3.14159265358979f;

// The robots below have no underside and no limits; a test that needs either adds it with
// with_belly or with_limits. Zero sample points mean "no belly". Limits of all zeros allow only
// a perfectly level body, so nothing that reads the limits can pass by accident.
const som::Belly NO_BELLY = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0, 0};
const som::Limits NO_LIMITS = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

// Helhest: two front wheels and one rear wheel. Wheel order: left, right, rear.
const float HELHEST_HALF_TRACK = 0.365f;  // [m]
const float HELHEST_REAR = 0.75f;         // [m] the rear wheel is this far behind the origin
const som::Robot HELHEST = {
    {{0.0f, HELHEST_HALF_TRACK}, {0.0f, -HELHEST_HALF_TRACK}, {-HELHEST_REAR, 0.0f}, {0.0f, 0.0f}},
    3,
    0.35f,
    0.0f,  // wheel_width: the thin disc that the closed forms describe
    {NO_BELLY},
    NO_LIMITS};

// Taros: four wheels, origin at the center. Wheel order: front left, front right, rear left,
// rear right.
const float TAROS_WHEELBASE = 2.0f;  // [m] also the distance between the outer axles of SIX
const float TAROS_TRACK = 1.5f;      // [m]
const som::Robot TAROS = {{{1.0f, 0.75f}, {1.0f, -0.75f}, {-1.0f, 0.75f}, {-1.0f, -0.75f}},
                          4,
                          0.39f,
                          0.0f,  // wheel_width: the thin disc that the closed forms describe
                          {NO_BELLY},
                          NO_LIMITS};

// A rigid robot with six wheels in two rows: Taros with a middle axle. Wheel order: front left,
// front right, middle left, middle right, rear left, rear right.
const som::Robot SIX = {
    {{1.0f, 0.75f}, {1.0f, -0.75f}, {0.0f, 0.75f}, {0.0f, -0.75f}, {-1.0f, 0.75f}, {-1.0f, -0.75f}},
    6,
    0.39f,
    0.0f,  // wheel_width: the thin disc that the closed forms describe
    {NO_BELLY},
    NO_LIMITS};

// Gentle bumps with no symmetry, for the tests that have no closed form.
inline float bumps(float x, float y) {
  return 0.10f * sinf(0.9f * x) + 0.08f * cosf(1.1f * y) + 0.05f * sinf(0.7f * x + 1.3f * y);
}

// The bumps, with a plateau 3 m high over one corner of a map that covers x from -1 to 7 and y
// from 2 to 8. A robot with wheels on both sides of its edge has no rigid rest, and a wheel that
// only just reaches the edge makes the refinement swing between two poses.
inline float bumps_and_plateau(float x, float y) {
  return bumps(x, y) + ((x > 4.5f && y > 5.5f) ? 3.0f : 0.0f);
}

// Undersides for the robots above, 0.14 to 0.15 m below the hubs and sampled every 0.1 m.
const som::Belly HELHEST_BELLY = {-0.6f, 0.1f, -0.25f, 0.25f, -0.15f, 8, 6};
const som::Belly TAROS_BELLY = {-0.9f, 0.9f, -0.5f, 0.5f, -0.14f, 19, 11};

inline som::Robot with_belly(som::Robot robot, som::Belly belly) {
  robot.bellies[0] = belly;
  return robot;
}

inline som::Robot with_limits(som::Robot robot, som::Limits limits) {
  robot.limits = limits;
  return robot;
}
