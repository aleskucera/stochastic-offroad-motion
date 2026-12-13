// Tests for summarize_settle, which reduces every rest of a placement to what a planner reads.
//
// The function only combines numbers, so most tests hand it rests written out by hand and
// compare with a summary worked out by hand. The last tests go through settle on a real map, to
// check that the two fit together.

#include <cmath>
#include <cstdio>

#include "settle/settle_summary.cuh"
#include "test_helpers.hpp"

using namespace som;

const float TOLERANCE = 2e-5f;  // [m] and [rad]

int failures = 0;

void check_value(const char* name, float got, float want) {
  bool ok = got == want || fabsf(got - want) < TOLERANCE;
  if (!ok) {
    ++failures;
  }
  printf("  %-44s %9.6f (want %9.6f)  %s\n", name, got, want, ok ? "ok" : "FAIL");
}

void check_flag(const char* name, int got, int want) {
  bool ok = got == want;
  if (!ok) {
    ++failures;
  }
  printf("  %-44s %d (want %d)  %s\n", name, got, want, ok ? "ok" : "FAIL");
}

// Limits that none of the hand-written rests below comes near
const Limits WIDE = {-1.0f, 1.0f, -1.0f, 1.0f, 0.0f};

// Two rests in which every number is different, and where the smallest and the largest of each
// quantity are spread over both rests: rest 0 has the larger height and pitch, rest 1 the larger
// roll. A summary that reads one rest only gets something wrong.
Settle two_rests() {
  Settle rests;
  rests.n_rests = 2;
  rests.rest[0] = {{1.2f, -0.10f, 0.20f, true}, true, 1e-6f};  // z, roll, pitch, valid
  rests.rest[1] = {{1.0f, 0.30f, -0.40f, true}, true, 2e-3f};
  rests.clearance[0] = 0.15f;
  rests.clearance[1] = 0.07f;
  rests.gap[0] = 0.05f;
  rests.gap[1] = 0.02f;
  return rests;
}

// TEST 1: every field of the summary, from two rests written out by hand.
void test_by_hand() {
  printf("summary: two rests by hand\n");
  SettleSummary got = summarize_settle(two_rests(), with_limits(TAROS, WIDE));

  check_value("z_min", got.z_min, 1.0f);
  check_value("z_max", got.z_max, 1.2f);
  check_value("roll_min", got.roll_min, -0.10f);
  check_value("roll_max", got.roll_max, 0.30f);
  check_value("pitch_min", got.pitch_min, -0.40f);
  check_value("pitch_max", got.pitch_max, 0.20f);
  check_value("clearance (the smaller)", got.clearance, 0.07f);
  check_value("rocking_gap (the larger gap)", got.rocking_gap, 0.05f);
  check_value("last_step (the larger)", got.last_step, 2e-3f);
  check_flag("valid", got.valid, 1);
  check_flag("in_bounds", got.in_bounds, 1);
  check_flag("feasible", got.feasible, 1);
}

bool same_summary(const SettleSummary& a, const SettleSummary& b) {
  return a.z_min == b.z_min && a.z_max == b.z_max && a.roll_min == b.roll_min &&
         a.roll_max == b.roll_max && a.pitch_min == b.pitch_min && a.pitch_max == b.pitch_max &&
         a.clearance == b.clearance && a.rocking_gap == b.rocking_gap &&
         a.last_step == b.last_step && a.valid == b.valid && a.in_bounds == b.in_bounds &&
         a.feasible == b.feasible;
}

// TEST 2: the order of the rests does not matter.
// The CPU and the GPU can return two rests with equal gaps in either order, so a summary that
// depended on the order would differ between them. Four different rests are handed over in all
// 24 orders; every summary must be the same, bit for bit.
void test_order() {
  printf("summary: the order of the rests does not matter\n");
  Settle base;
  base.n_rests = 4;
  base.rest[0] = {{1.2f, -0.10f, 0.20f, true}, true, 1e-6f};
  base.rest[1] = {{1.0f, 0.30f, -0.40f, true}, true, 2e-3f};
  base.rest[2] = {{1.1f, 0.05f, 0.25f, true}, true, 5e-4f};
  base.rest[3] = {{0.9f, -0.20f, 0.00f, true}, true, 0.0f};
  const float clearance[4] = {0.15f, 0.07f, 0.11f, 0.20f};
  const float gap[4] = {0.05f, 0.02f, 0.05f, 0.00f};
  for (int slot = 0; slot < 4; ++slot) {
    base.clearance[slot] = clearance[slot];
    base.gap[slot] = gap[slot];
  }
  const Robot robot = with_limits(SIX, WIDE);
  const SettleSummary want = summarize_settle(base, robot);
  check_value("rocking_gap of the base order", want.rocking_gap, 0.05f);
  check_value("clearance of the base order", want.clearance, 0.07f);

  int orders = 0;
  int different = 0;
  for (int a = 0; a < 4; ++a) {
    for (int b = 0; b < 4; ++b) {
      for (int c = 0; c < 4; ++c) {
        for (int d = 0; d < 4; ++d) {
          if (a == b || a == c || a == d || b == c || b == d || c == d) {
            continue;
          }
          const int from[4] = {a, b, c, d};
          Settle shuffled = base;
          for (int slot = 0; slot < 4; ++slot) {
            shuffled.rest[slot] = base.rest[from[slot]];
            shuffled.clearance[slot] = base.clearance[from[slot]];
            shuffled.gap[slot] = base.gap[from[slot]];
          }
          ++orders;
          different += !same_summary(summarize_settle(shuffled, robot), want);
        }
      }
    }
  }
  check_flag("orders tried", orders, 24);
  check_flag("orders with a different summary", different, 0);
}

// TEST 3: valid, and which candidates count.
// settle hands over n - 2 candidates. One with no pose at all makes the placement invalid. One
// with a pose that puts a wheel under the ground is not a rest and is skipped: nothing about it
// may reach the summary. At least one real rest must be left.
void test_valid() {
  printf("summary: valid, and which candidates count\n");
  const Robot robot = with_limits(TAROS, WIDE);

  // No pose at all, in either slot
  Settle rests = two_rests();
  rests.rest[1].rest.valid = false;
  check_flag("second candidate has no pose", summarize_settle(rests, robot).valid, 0);
  check_flag("  and then not feasible", summarize_settle(rests, robot).feasible, 0);
  rests = two_rests();
  rests.rest[0].rest.valid = false;
  check_flag("first candidate has no pose", summarize_settle(rests, robot).valid, 0);

  // A gap of zero up to rounding is a wheel that touches the ground: still a rest
  rests = two_rests();
  rests.gap[1] = -1e-6f;
  check_value("gap of -0.001 mm: still counted", summarize_settle(rests, robot).z_min, 1.0f);
  rests.gap[1] = MIN_REAL_GAP / 2;
  check_value("gap half way to the limit: counted", summarize_settle(rests, robot).z_min, 1.0f);
  check_flag("the limit is below zero", MIN_REAL_GAP < 0.0f, true);

  // The second candidate puts a wheel under the ground. It is off the map and did not settle,
  // too, so every one of its numbers would show if it leaked into the summary.
  rests = two_rests();
  rests.gap[1] = MIN_REAL_GAP * 2;
  rests.rest[1].in_bounds = false;
  rests.rest[1].last_step = 0.5f;
  SettleSummary got = summarize_settle(rests, robot);
  printf("  second candidate is not a rest\n");
  check_flag("  valid", got.valid, 1);
  check_value("  z_min", got.z_min, 1.2f);
  check_value("  z_max", got.z_max, 1.2f);
  check_value("  roll_min", got.roll_min, -0.10f);
  check_value("  roll_max", got.roll_max, -0.10f);
  check_value("  pitch_min", got.pitch_min, 0.20f);
  check_value("  pitch_max", got.pitch_max, 0.20f);
  check_value("  clearance", got.clearance, 0.15f);
  check_value("  rocking_gap", got.rocking_gap, 0.05f);
  check_value("  last_step", got.last_step, 1e-6f);
  check_flag("  in_bounds", got.in_bounds, 1);
  check_flag("  feasible", got.feasible, 1);

  // A limit that only the skipped candidate breaks does not count against the placement
  Limits limits = WIDE;
  limits.roll_max = 0.0f;  // the skipped candidate has roll 0.30, the real rest -0.10
  check_flag("  a limit only it would break: feasible",
             summarize_settle(rests, with_limits(TAROS, limits)).feasible, 1);

  // The same with the first candidate skipped
  rests = two_rests();
  rests.gap[0] = MIN_REAL_GAP * 2;
  got = summarize_settle(rests, robot);
  check_flag("first candidate is not a rest: valid", got.valid, 1);
  check_value("  z_max", got.z_max, 1.0f);
  check_value("  rocking_gap", got.rocking_gap, 0.02f);

  // No real rest left
  rests.gap[1] = MIN_REAL_GAP * 2;
  got = summarize_settle(rests, robot);
  check_flag("no candidate is a rest: valid", got.valid, 0);
  check_flag("  feasible", got.feasible, 0);

  // Not a rest and no pose together: the missing pose still decides
  rests = two_rests();
  rests.gap[0] = MIN_REAL_GAP * 2;
  rests.rest[1].rest.valid = false;
  check_flag("one not a rest, one without a pose", summarize_settle(rests, robot).valid, 0);
}

// TEST 4: in_bounds and last_step are reported, not judged. A placement off the map, or one
// that did not settle, can still be valid and feasible: the caller decides what to do with it.
void test_reported_not_judged() {
  printf("summary: in_bounds and last_step do not decide feasibility\n");
  const Robot robot = with_limits(TAROS, WIDE);

  Settle rests = two_rests();
  rests.rest[1].in_bounds = false;
  SettleSummary got = summarize_settle(rests, robot);
  check_flag("second rest off the map: in_bounds", got.in_bounds, 0);
  check_flag("  valid", got.valid, 1);
  check_flag("  feasible", got.feasible, 1);

  rests = two_rests();
  rests.rest[0].in_bounds = false;
  check_flag("first rest off the map: in_bounds", summarize_settle(rests, robot).in_bounds, 0);

  rests = two_rests();
  rests.rest[0].last_step = 0.4f;  // swinging beside a wall
  got = summarize_settle(rests, robot);
  check_value("a rest that did not settle: last_step", got.last_step, 0.4f);
  check_flag("  valid", got.valid, 1);
  check_flag("  feasible", got.feasible, 1);
}

// TEST 5: each of the five limits, one at a time.
// The summary of two_rests() has roll from -0.10 to 0.30, pitch from -0.40 to 0.20 and a
// clearance of 0.07. Each limit is set just outside that (still feasible), exactly on it (still
// feasible: touching a limit is allowed), and just inside it (not feasible). The worst roll is
// in one rest and the worst pitch in the other, so every rest has to be looked at.
void test_limits() {
  printf("summary: each limit\n");
  const float margin = 0.01f;

  struct Case {
    const char* name;
    float Limits::* limit;  // which limit
    float at;               // the value the summary reaches
    float outward;          // +1 if a larger limit is looser, -1 if a smaller one is
  };
  const Case cases[] = {
      {"roll_min", &Limits::roll_min, -0.10f, -1.0f},
      {"roll_max", &Limits::roll_max, 0.30f, 1.0f},
      {"pitch_min", &Limits::pitch_min, -0.40f, -1.0f},
      {"pitch_max", &Limits::pitch_max, 0.20f, 1.0f},
      {"clearance_min", &Limits::clearance_min, 0.07f, -1.0f},
  };

  for (const Case& c : cases) {
    char name[60];
    Limits limits = WIDE;

    limits.*c.limit = c.at + c.outward * margin;
    snprintf(name, sizeof(name), "%s just loose enough", c.name);
    check_flag(name, summarize_settle(two_rests(), with_limits(TAROS, limits)).feasible, 1);

    limits.*c.limit = c.at;
    snprintf(name, sizeof(name), "%s exactly reached", c.name);
    check_flag(name, summarize_settle(two_rests(), with_limits(TAROS, limits)).feasible, 1);

    limits.*c.limit = c.at - c.outward * margin;
    snprintf(name, sizeof(name), "%s just too tight", c.name);
    SettleSummary got = summarize_settle(two_rests(), with_limits(TAROS, limits));
    check_flag(name, got.feasible, 0);
    check_flag("  and still valid", got.valid, 1);
  }
}

// TEST 6: a robot with three wheels, a robot without a belly, and a body in the ground.
void test_special_values() {
  printf("summary: three wheels, no belly, body in the ground\n");

  // What settle returns for three wheels: one rest, nothing left out, an infinite gap
  Settle one;
  one.n_rests = 1;
  one.rest[0] = {{0.75f, 0.02f, -0.03f, true}, true, 0.0f};
  one.clearance[0] = 0.2f;
  one.gap[0] = INFINITY;
  SettleSummary got = summarize_settle(one, with_limits(HELHEST, WIDE));
  check_value("three wheels: rocking_gap", got.rocking_gap, 0.0f);
  check_value("three wheels: z_min", got.z_min, 0.75f);
  check_value("three wheels: z_max", got.z_max, 0.75f);
  check_flag("three wheels: feasible", got.feasible, 1);

  // No belly: the clearance is infinite and passes any limit
  Limits high = WIDE;
  high.clearance_min = 10.0f;
  Settle rests = two_rests();
  rests.clearance[0] = INFINITY;
  rests.clearance[1] = INFINITY;
  got = summarize_settle(rests, with_limits(TAROS, high));
  check_flag("no belly: clearance infinite", got.clearance == INFINITY, true);
  check_flag("no belly: feasible", got.feasible, 1);

  // The body in the ground at one rest: the wheels allow the pose, the body does not
  rests = two_rests();
  rests.clearance[0] = -0.05f;
  got = summarize_settle(rests, with_limits(TAROS, WIDE));
  check_value("body in the ground: clearance", got.clearance, -0.05f);
  check_flag("body in the ground: valid", got.valid, 1);
  check_flag("body in the ground: feasible", got.feasible, 0);
}

// ---------------------------------------------------------------------------------------------
// Through settle, on a map
// ---------------------------------------------------------------------------------------------

// The map covers x from -1 to 7 and y from 2 to 8.
const int NX = 160;
const int NY = 120;
const float CELL = 0.05f;   // [m]
const float X_MIN = -1.0f;  // [m]
const float Y_MIN = 2.0f;   // [m]

float heights[NX * NY];
const HeightMap map = {heights, NX, NY, X_MIN, Y_MIN, CELL};

template <typename Terrain>
void fill(Terrain terrain) {
  for (int iy = 0; iy < NY; ++iy) {
    for (int ix = 0; ix < NX; ++ix) {
      heights[iy * NX + ix] = terrain(X_MIN + (ix + 0.5f) * CELL, Y_MIN + (iy + 0.5f) * CELL);
    }
  }
}

const SettleSettings FINE = {70.0f * PI / 180.0f, 512, 20, 1};
const Limits ROOMY = {-0.5f, 0.5f, -0.5f, 0.5f, 0.05f};
const Placement PLACEMENT = {3.0f, 5.0f, 0.0f, {}};
const float GROUND = 0.4f;

// The ground under the front left wheel of a robot at PLACEMENT, and only there, is at `height`.
void fill_under_front_left(float height) {
  fill([&](float x, float y) {
    bool there = x - PLACEMENT.x > 0.3f && y - PLACEMENT.y > 0.35f;
    return there ? height : GROUND;
  });
}

// TEST 7: level ground. Every rest is the same pose, so every range has no width.
void test_settle_flat() {
  printf("summary through settle: level ground\n");
  fill([](float, float) { return GROUND; });

  const Robot robots[] = {with_limits(with_belly(HELHEST, HELHEST_BELLY), ROOMY),
                          with_limits(with_belly(TAROS, TAROS_BELLY), ROOMY),
                          with_limits(with_belly(SIX, TAROS_BELLY), ROOMY)};
  for (const Robot& robot : robots) {
    SettleSummary got = summarize_settle(settle(map, robot, PLACEMENT, FINE), robot);
    printf("  %d wheels\n", robot.n_wheels);
    check_value("  z_min", got.z_min, GROUND + robot.wheel_radius);
    check_value("  z_max", got.z_max, GROUND + robot.wheel_radius);
    check_value("  roll_min", got.roll_min, 0.0f);
    check_value("  roll_max", got.roll_max, 0.0f);
    check_value("  pitch_min", got.pitch_min, 0.0f);
    check_value("  pitch_max", got.pitch_max, 0.0f);
    check_value("  clearance", got.clearance, robot.wheel_radius + robot.bellies[0].z);
    check_value("  rocking_gap", got.rocking_gap, 0.0f);
    check_value("  last_step", got.last_step, 0.0f);
    check_flag("  valid", got.valid, 1);
    check_flag("  in_bounds", got.in_bounds, 1);
    check_flag("  feasible", got.feasible, 1);
  }
}

// TEST 8: Taros with its front left wheel on a bump of height d.
// It has two rests. In one it is pitched nose-up by asin(d / wheelbase) and not rolled; in the
// other it is rolled left side up by asin(d / track) and not pitched. The body origin is d / 2
// higher in both, and the wheel left out hangs d above the ground. So each range runs from zero
// to one of those angles.
void test_settle_bump() {
  printf("summary through settle: Taros, front left wheel on a bump\n");
  const float bump = 0.1f;
  fill_under_front_left(GROUND + bump);
  const float nose_up = -asinf(bump / TAROS_WHEELBASE);
  const float left_up = asinf(bump / TAROS_TRACK);

  Robot robot = with_limits(TAROS, ROOMY);
  SettleSummary got = summarize_settle(settle(map, robot, PLACEMENT, FINE), robot);
  check_value("z_min", got.z_min, GROUND + TAROS.wheel_radius + bump / 2);
  check_value("z_max", got.z_max, GROUND + TAROS.wheel_radius + bump / 2);
  check_value("pitch_min (nose up)", got.pitch_min, nose_up);
  check_value("pitch_max", got.pitch_max, 0.0f);
  check_value("roll_min", got.roll_min, 0.0f);
  check_value("roll_max (left side up)", got.roll_max, left_up);
  check_value("rocking_gap", got.rocking_gap, bump);
  check_flag("valid", got.valid, 1);
  check_flag("feasible with roomy limits", got.feasible, 1);

  // Each rest alone breaks one limit: the pitched rest, then the rolled one
  robot.limits.pitch_min = nose_up / 2;
  check_flag("nose-up limit at half the pitch",
             summarize_settle(settle(map, robot, PLACEMENT, FINE), robot).feasible, 0);
  robot.limits = ROOMY;
  robot.limits.roll_max = left_up / 2;
  check_flag("roll limit at half the roll",
             summarize_settle(settle(map, robot, PLACEMENT, FINE), robot).feasible, 0);

  // Limits of all zeros, what a robot written without limits has, allow no tilt at all
  robot.limits = NO_LIMITS;
  check_flag("limits of all zeros",
             summarize_settle(settle(map, robot, PLACEMENT, FINE), robot).feasible, 0);
}

// TEST 9: no rest at all, and one rest missing.
void test_settle_invalid() {
  printf("summary through settle: a cliff and a drop under one wheel\n");
  const Robot robot = with_limits(with_belly(TAROS, TAROS_BELLY), ROOMY);

  // A cliff across the robot: no triple of wheels has a rest
  fill([](float x, float) { return x >= 3.0f ? 3.0f : 0.0f; });
  SettleSummary got = summarize_settle(settle(map, robot, PLACEMENT, FINE), robot);
  check_flag("cliff: valid", got.valid, 0);
  check_flag("cliff: feasible", got.feasible, 0);

  // The ground under one wheel is 2.4 m lower: measured ground, such as a ditch or a ledge, not
  // a cell without data. The robot has a rest on the other three wheels, but its second rest
  // does not exist. Whether it would stand or tip over the edge depends on its center of mass,
  // which the model does not have, so the placement is rejected: the safe side.
  fill_under_front_left(GROUND - 2.4f);
  got = summarize_settle(settle(map, robot, PLACEMENT, FINE), robot);
  check_flag("drop: valid", got.valid, 0);
  check_flag("drop: feasible", got.feasible, 0);
}

// TEST 10: six wheels on uneven ground, where the robot often has fewer than four rests.
// For every placement, all 18 usable wheel triples are settled here, one by one, and those that
// are real rests are summarized by hand: the ranges of their poses. The summary of settle must
// give the same ranges and must be valid. settle keeps only four candidates; this checks that
// they always include every different real rest, and that the others are left out.
void test_settle_six_wheels() {
  printf("summary through settle: six wheels, against every triple\n");
  fill(bumps);
  const Robot robot = with_limits(SIX, {-1.0f, 1.0f, -1.0f, 1.0f, 0.0f});
  const SettleSettings settings = {70.0f * PI / 180.0f, 64, 12, 1};

  unsigned int state = 3;
  auto random_between = [&](float low, float high) {
    state = state * 1664525u + 1013904223u;
    return low + (high - low) * ((state >> 8) / 16777216.0f);
  };

  const int n_placements = 300;
  int invalid = 0;
  int ranges_differ = 0;
  int fewer_than_four = 0;
  for (int i = 0; i < n_placements; ++i) {
    // Far enough from the edges that every wheel is on the map
    Placement placement = {};
    placement.x = random_between(1.0f, 5.0f);
    placement.y = random_between(4.0f, 6.0f);
    placement.yaw = random_between(-PI, PI);

    Settle candidates = settle(map, robot, placement, settings);
    SettleSummary got = summarize_settle(candidates, robot);
    int real_candidates = 0;
    for (int slot = 0; slot < candidates.n_rests; ++slot) {
      real_candidates += candidates.rest[slot].rest.valid && candidates.gap[slot] >= MIN_REAL_GAP;
    }
    fewer_than_four += real_candidates < 4;

    float z_min = INFINITY, z_max = -INFINITY;
    float roll_min = INFINITY, roll_max = -INFINITY;
    float pitch_min = INFINITY, pitch_max = -INFINITY;
    for (int a = 0; a < 6; ++a) {
      for (int b = a + 1; b < 6; ++b) {
        for (int c = b + 1; c < 6; ++c) {
          Wheel wa = robot.wheels[a], wb = robot.wheels[b], wc = robot.wheels[c];
          float det = (wb.x - wa.x) * (wc.y - wa.y) - (wc.x - wa.x) * (wb.y - wa.y);
          if (fabsf(det) < 1e-6f) {
            continue;  // three wheels of one row
          }
          TripleRest rest = settle_on_three_wheels(map, robot, placement, settings, {{a, b, c}});
          if (!rest.rest.valid) {
            continue;
          }
          float smallest_gap = INFINITY;
          for (int other = 0; other < 6; ++other) {
            if (other != a && other != b && other != c) {
              smallest_gap =
                  fminf(smallest_gap, wheel_gap(map, robot, placement, settings, rest, other));
            }
          }
          if (smallest_gap < MIN_REAL_GAP) {
            continue;
          }
          z_min = fminf(z_min, rest.rest.z);
          z_max = fmaxf(z_max, rest.rest.z);
          roll_min = fminf(roll_min, rest.rest.roll);
          roll_max = fmaxf(roll_max, rest.rest.roll);
          pitch_min = fminf(pitch_min, rest.rest.pitch);
          pitch_max = fmaxf(pitch_max, rest.rest.pitch);
        }
      }
    }

    // Two real rests can be the same pose up to the gap limit of 1 mm over a 2 m robot
    const float same = 2e-3f;
    bool agree = fabsf(got.z_min - z_min) < same && fabsf(got.z_max - z_max) < same &&
                 fabsf(got.roll_min - roll_min) < same && fabsf(got.roll_max - roll_max) < same &&
                 fabsf(got.pitch_min - pitch_min) < same && fabsf(got.pitch_max - pitch_max) < same;
    invalid += !got.valid;
    ranges_differ += !agree;
  }

  check_flag("placements tried", n_placements, 300);
  check_flag("invalid placements", invalid, 0);
  check_flag("placements whose ranges differ", ranges_differ, 0);
  // Without these the test would say nothing about skipped candidates
  printf("  %-44s %d (want at least 30)  %s\n", "placements with fewer than four real rests",
         fewer_than_four, fewer_than_four >= 30 ? "ok" : "FAIL");
  failures += fewer_than_four < 30;
}

int main() {
  test_by_hand();
  test_order();
  test_valid();
  test_reported_not_judged();
  test_limits();
  test_special_values();
  test_settle_flat();
  test_settle_bump();
  test_settle_invalid();
  test_settle_six_wheels();

  if (failures == 0) {
    printf("test_settle_summary: all checks passed\n");
    return 0;
  }
  printf("test_settle_summary: %d check(s) FAILED\n", failures);
  return 1;  // a non-zero exit code is how ctest sees a failure
}
