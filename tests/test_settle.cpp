// Tests for body_rest_from_hub_heights, body_rest_from_hub_points, settle_on_three_wheels,
// wheel_gap, body_clearance and settle, and for last_step, the measure of whether the refinement
// settled. Every expected value comes from geometry, not from another implementation: level
// ground, a tilted plane (where the rest pose has a closed form), a step between the axles, one
// wheel on a bump, and properties that must hold on any ground (every hub ends at the height its
// wheel asks for; no wheel of a rest is under the ground; moving the world moves the result).
//
// Runs on the CPU: the functions are __host__ __device__, so the same code runs in a kernel.

#include <algorithm>
#include <cmath>
#include <cstdio>

#include "settle/settle.cuh"
#include "test_helpers.hpp"

using namespace som;

// Not square and not at the world origin, so a swapped axis or a forgotten x_min shows up.
// The map covers x from -1 to 7 and y from 2 to 8.
const int NX = 160;
const int NY = 120;
const float CELL = 0.05f;   // [m]
const float X_MIN = -1.0f;  // [m]
const float Y_MIN = 2.0f;   // [m]

const float TOLERANCE = 2e-5f;  // [m] and [rad]

const WheelTriple HELHEST_TRIPLE = {{0, 1, 2}};

// Many rim samples and many rounds, so that neither limits the accuracy of a closed form.
const SettleSettings FINE = {70.0f * PI / 180.0f, 512, 20, 1};

int failures = 0;
float heights[NX * NY];
const HeightMap map = {heights, NX, NY, X_MIN, Y_MIN, CELL};

// World position of the center of cell (ix, iy): where that cell's height sits.
float center_x(int ix) { return X_MIN + (ix + 0.5f) * CELL; }
float center_y(int iy) { return Y_MIN + (iy + 0.5f) * CELL; }

// Fills the map with terrain(x, y).
template <typename Terrain>
void fill(Terrain terrain) {
  for (int iy = 0; iy < NY; ++iy) {
    for (int ix = 0; ix < NX; ++ix) {
      heights[iy * NX + ix] = terrain(center_x(ix), center_y(iy));
    }
  }
}

void check_rest(const char* name, BodyRest got, float want_z, float want_pitch, float want_roll,
                bool want_valid) {
  bool ok = fabsf(got.z - want_z) < TOLERANCE && fabsf(got.pitch - want_pitch) < TOLERANCE &&
            fabsf(got.roll - want_roll) < TOLERANCE && got.valid == want_valid;
  if (!ok) {
    ++failures;
  }
  printf("  %-34s z %9.6f (%9.6f)  pitch %9.6f (%9.6f)  roll %9.6f (%9.6f)  valid %d (%d)  %s\n",
         name, got.z, want_z, got.pitch, want_pitch, got.roll, want_roll, got.valid, want_valid,
         ok ? "ok" : "FAIL");
}

void check_flag(const char* name, bool got, bool want) {
  bool ok = got == want;
  if (!ok) {
    ++failures;
  }
  printf("  %-34s %d (want %d)  %s\n", name, got, want, ok ? "ok" : "FAIL");
}

void check_small(const char* name, float got, float limit) {
  bool ok = fabsf(got) < limit;
  if (!ok) {
    ++failures;
  }
  printf("  %-34s %.2e (limit %.0e)  %s\n", name, got, limit, ok ? "ok" : "FAIL");
}

// ---------------------------------------------------------------------------------------------
// body_rest_from_hub_heights
// ---------------------------------------------------------------------------------------------

// TEST 1: hub heights that can be solved by looking at the robot from the side or from behind.
void test_rest_by_hand() {
  printf("body rest: cases solved by hand\n");
  const Wheel left = HELHEST.wheels[0];
  const Wheel right = HELHEST.wheels[1];
  const Wheel rear = HELHEST.wheels[2];

  check_rest("all hubs at 1.2", body_rest_from_hub_heights(left, 1.2f, right, 1.2f, rear, 1.2f),
             1.2f, 0.0f, 0.0f, true);

  // Seen from the side: the rear hub is 0.2 lower at 0.75 behind, so the nose points up by
  // asin(0.2 / 0.75), which is a NEGATIVE pitch. The origin is between the front hubs.
  check_rest("rear hub 0.2 lower", body_rest_from_hub_heights(left, 1.2f, right, 1.2f, rear, 1.0f),
             1.2f, -asinf(0.2f / HELHEST_REAR), 0.0f, true);

  // Seen from behind: the left hub is 0.1 above and the right 0.1 below the origin, across a
  // track of 0.73, so the body rolls left side up by asin(0.2 / 0.73). The rear hub is on the
  // roll axis and stays at the origin's height.
  check_rest("left hub 0.2 above the right",
             body_rest_from_hub_heights(left, 1.3f, right, 1.1f, rear, 1.2f), 1.2f, 0.0f,
             asinf(0.2f / (2.0f * HELHEST_HALF_TRACK)), true);
}

// TEST 2: choose a pose, compute where it puts the hubs, and ask for the pose back.
// body_to_map is a separate piece with its own sign conventions, so this also checks that the
// two agree on what roll and pitch mean. Any three wheels of a rigid robot, in any order, must
// give the same pose.
void test_rest_round_trip() {
  printf("body rest: pose -> hub heights -> pose\n");
  const BodyPose pose = {3.0f, 5.0f, 1.7f, 0.9f, -0.25f, 0.15f};
  float hub_height[4];
  for (int i = 0; i < 4; ++i) {
    hub_height[i] = body_to_map(pose, {TAROS.wheels[i].x, TAROS.wheels[i].y, 0.0f}).z;
  }

  auto check_triple = [&](const char* name, int i0, int i1, int i2) {
    check_rest(name,
               body_rest_from_hub_heights(TAROS.wheels[i0], hub_height[i0], TAROS.wheels[i1],
                                          hub_height[i1], TAROS.wheels[i2], hub_height[i2]),
               pose.z, pose.pitch, pose.roll, true);
  };

  check_triple("wheels 0 1 2", 0, 1, 2);
  check_triple("wheels 0 1 3", 0, 1, 3);
  check_triple("wheels 0 2 3", 0, 2, 3);
  check_triple("wheels 1 2 3", 1, 2, 3);
  check_triple("wheels 3 0 2 (other order)", 3, 0, 2);
  check_triple("wheels 2 1 0 (other order)", 2, 1, 0);
}

// TEST 3: the valid flag.
// The rear hub is 0.75 from the front axle, so it can be at most 0.75 lower or higher. The limit
// in the code is just short of that (rise_forward^2 <= 0.999, a drop of about 0.7496).
void test_rest_valid() {
  printf("body rest: valid flag\n");
  const Wheel left = HELHEST.wheels[0];
  const Wheel right = HELHEST.wheels[1];
  const Wheel rear = HELHEST.wheels[2];

  auto rest_with_rear_drop = [&](float drop) {
    return body_rest_from_hub_heights(left, 2.0f, right, 2.0f, rear, 2.0f - drop);
  };

  check_flag("rear 0.70 lower", rest_with_rear_drop(0.70f).valid, true);
  check_flag("rear 0.74 lower", rest_with_rear_drop(0.74f).valid, true);
  check_flag("rear 0.76 lower", rest_with_rear_drop(0.76f).valid, false);
  check_flag("rear 3.00 lower", rest_with_rear_drop(3.00f).valid, false);
  check_flag("rear 3.00 higher", rest_with_rear_drop(-3.00f).valid, false);

  BodyRest cliff = rest_with_rear_drop(3.00f);
  check_flag("placeholder pose is finite",
             std::isfinite(cliff.z) && std::isfinite(cliff.pitch) && std::isfinite(cliff.roll),
             true);
}

// ---------------------------------------------------------------------------------------------
// settle_on_three_wheels
// ---------------------------------------------------------------------------------------------

// TEST: body_rest_from_hub_points, the pose of the plane through three hubs given where they are
// on the map. Round trip: choose a pose, place the Helhest hubs with body_to_map at heading 0
// (forward is then map x and left is map y), and the function must return the pose. Then the
// limit of about 88 degrees: a plane of 80 degrees is a pose, one of 89 degrees is not.
void test_rest_from_points() {
  printf("rest from hub points\n");
  const float poses[][3] = {{0.4f, 0.0f, 0.0f},  {1.2f, 0.3f, 0.0f},    {1.2f, 0.0f, -0.25f},
                            {0.7f, -0.6f, 0.4f}, {-0.3f, 0.75f, -0.5f}, {2.0f, -1.1f, 0.9f}};
  for (const float* want : poses) {
    const BodyPose pose = {0.0f, 0.0f, want[0], 0.0f, want[1], want[2]};
    float forward[3], left[3], height[3];
    for (int k = 0; k < 3; ++k) {
      Vec3 hub = body_to_map(pose, {HELHEST.wheels[k].x, HELHEST.wheels[k].y, 0});
      forward[k] = hub.x;
      left[k] = hub.y;
      height[k] = hub.z;
    }
    char name[64];
    snprintf(name, sizeof name, "pitch %5.2f roll %5.2f", want[1], want[2]);
    check_rest(name, body_rest_from_hub_points(forward, left, height), want[0], want[1], want[2],
               true);
  }

  // Hubs spread level on the map, at heights of a plane rising forward
  const float forward[3] = {0.0f, 0.0f, -0.75f};
  const float left[3] = {0.365f, -0.365f, 0.0f};
  for (float deg : {80.0f, 89.0f}) {
    const float slope = tanf(deg * PI / 180.0f);
    const float height[3] = {0.0f, 0.0f, -0.75f * slope};
    char name[64];
    snprintf(name, sizeof name, "plane of %.0f degrees: valid", deg);
    check_flag(name, body_rest_from_hub_points(forward, left, height).valid, deg < 88.0f);
  }
}

// TEST 4: flat ground at height c.
// The body is level and its origin is one wheel radius above the ground, whatever the heading
// and whatever the steering. One map is below zero.
void test_settle_flat() {
  printf("settle: flat ground\n");
  const Placement straight = {2.0f, 5.0f, 0.0f, {0.0f, 0.0f, 0.0f, 0.0f}};
  const Placement turned = {2.0f, 5.0f, 2.2f, {0.0f, 0.0f, 0.0f, 0.0f}};
  const Placement steered = {3.0f, 5.0f, -0.7f, {0.4f, -0.3f, 1.1f, -0.9f}};

  auto check_at = [&](const char* name, const Robot& robot, const Placement& placement,
                      WheelTriple triple, float ground) {
    TripleRest got = settle_on_three_wheels(map, robot, placement, FINE, triple);
    check_rest(name, got.rest, ground + robot.wheel_radius, 0.0f, 0.0f, true);
    check_flag("  in_bounds", got.in_bounds, true);
  };

  fill([](float, float) { return 0.4f; });
  check_at("Helhest, heading +x", HELHEST, straight, HELHEST_TRIPLE, 0.4f);
  check_at("Helhest, arbitrary heading", HELHEST, turned, HELHEST_TRIPLE, 0.4f);
  check_at("Taros 0 1 3, steered", TAROS, steered, {{0, 1, 3}}, 0.4f);

  fill([](float, float) { return -2.0f; });
  check_at("Helhest, ground below zero", HELHEST, turned, HELHEST_TRIPLE, -2.0f);
}

// The geometry behind tests 5 to 7. On the plane z = a*x + b*y + c, a body heading along yaw
// sees the slope g_f = a*cos(yaw) + b*sin(yaw) ahead of itself and g_l = -a*sin(yaw) + b*cos(yaw)
// to its left. A wheel heading along the slope g rests with its hub r*sqrt(1 + g^2) above the
// plane (see test_wheel.cu). If all three wheels have the same heading, all three hubs are the
// same distance above the plane, so the hub plane is parallel to the ground:
//
//   pitch = -atan(g_f)                 the forward axis climbs with slope g_f
//   roll  = atan(g_l * cos(pitch))     the left axis lies in the ground plane
//   z     = plane height under the origin + r*sqrt(1 + g^2)
const float PLANE_A = 0.20f;   // slope along x; different from B so the axes cannot be confused
const float PLANE_B = -0.10f;  // slope along y
const float PLANE_C = 1.0f;

float plane(float x, float y) { return PLANE_A * x + PLANE_B * y + PLANE_C; }

// TEST 5: a tilted plane, wheels not steered.
void test_settle_plane() {
  printf("settle: tilted plane, wheels straight\n");
  fill(plane);

  auto check_at = [&](const char* name, const Robot& robot, WheelTriple triple, float yaw) {
    Placement placement = {3.1f, 4.8f, yaw, {0.0f, 0.0f, 0.0f, 0.0f}};
    float g_f = PLANE_A * cosf(yaw) + PLANE_B * sinf(yaw);
    float g_l = -PLANE_A * sinf(yaw) + PLANE_B * cosf(yaw);
    float pitch = -atanf(g_f);
    TripleRest got = settle_on_three_wheels(map, robot, placement, FINE, triple);
    check_rest(name, got.rest,
               plane(placement.x, placement.y) + robot.wheel_radius * sqrtf(1.0f + g_f * g_f),
               pitch, atanf(g_l * cosf(pitch)), true);
  };

  check_at("Helhest, heading +x", HELHEST, HELHEST_TRIPLE, 0.0f);
  check_at("Helhest, heading +y", HELHEST, HELHEST_TRIPLE, PI / 2);
  check_at("Helhest, heading -x", HELHEST, HELHEST_TRIPLE, PI);
  check_at("Helhest, arbitrary heading", HELHEST, HELHEST_TRIPLE, 0.6f);
  check_at("Taros 0 1 2", TAROS, {{0, 1, 2}}, -1.9f);
  check_at("Taros 1 2 3", TAROS, {{1, 2, 3}}, -1.9f);
  check_at("Taros 3 0 2 (other order)", TAROS, {{3, 0, 2}}, -1.9f);
}

// TEST 6: a tilted plane, the three carrying wheels steered by the same angle.
// The hub plane is still parallel to the ground, but its distance from the ground follows the
// slope along the WHEEL heading. The fourth wheel is steered differently: it does not carry the
// body, so its angle must not matter. A triple that skips a wheel shows whether each wheel gets
// its own steering angle.
void test_settle_plane_steered() {
  printf("settle: tilted plane, carrying wheels steered alike\n");
  fill(plane);
  const float yaw = 0.3f;
  const float steer = 0.5f;
  const float other = -1.2f;
  const float g_f = PLANE_A * cosf(yaw) + PLANE_B * sinf(yaw);
  const float g_l = -PLANE_A * sinf(yaw) + PLANE_B * cosf(yaw);
  const float g_wheel = PLANE_A * cosf(yaw + steer) + PLANE_B * sinf(yaw + steer);
  const float pitch = -atanf(g_f);
  const float roll = atanf(g_l * cosf(pitch));

  auto check_at = [&](const char* name, WheelTriple triple, int idle_wheel) {
    Placement placement = {3.1f, 4.8f, yaw, {steer, steer, steer, steer}};
    placement.steer[idle_wheel] = other;
    TripleRest got = settle_on_three_wheels(map, TAROS, placement, FINE, triple);
    check_rest(
        name, got.rest,
        plane(placement.x, placement.y) + TAROS.wheel_radius * sqrtf(1.0f + g_wheel * g_wheel),
        pitch, roll, true);
  };

  check_at("Taros 0 1 2, wheel 3 idle", {{0, 1, 2}}, 3);
  check_at("Taros 0 1 3, wheel 2 idle", {{0, 1, 3}}, 2);
  check_at("Taros 0 2 3, wheel 1 idle", {{0, 2, 3}}, 1);
  check_at("Taros 1 2 3, wheel 0 idle", {{1, 2, 3}}, 0);
}

// TEST 7: one round is enough on a plane, however steep.
// The first round places the hubs as if the body were level. On a plane the hub heights then
// rise by exactly g_f per HORIZONTAL meter forward and g_l per horizontal meter to the left, and
// the settle fits the pose to the hubs where they are on the map, so one round gives the rest of
// test 5: pitch = -atan(g_f), roll = atan(g_l * cos(pitch)). Fitted along the body instead, one
// round would give pitch = -asin(g_f), and a plane of 40 degrees would need dozens of rounds.
// The planes go up to a slope of 44 degrees; from 45 on the level start finds no rigid pose.
void test_settle_one_round() {
  printf("settle: plane, one round\n");
  const SettleSettings one_round = {FINE.max_contact_angle, FINE.n_side, 1, 1};
  const SettleSettings two_rounds = {FINE.max_contact_angle, FINE.n_side, 2, 1};
  const float slopes_deg[] = {12.0f, 30.0f, 40.0f, 44.0f};
  const float directions[] = {0.0f, 0.9f, 2.4f};  // where the plane rises to [rad]
  const float yaws[] = {0.6f, -1.3f, 3.0f};
  for (float slope_deg : slopes_deg) {
    for (float direction : directions) {
      const float slope = tanf(slope_deg * PI / 180.0f);
      const float a = slope * cosf(direction);
      const float b = slope * sinf(direction);
      // Zero at the middle of the map, so that large heights do not cost digits
      fill([a, b](float x, float y) { return a * (x - 3.0f) + b * (y - 5.0f); });
      for (float yaw : yaws) {
        const Placement placement = {3.1f, 4.8f, yaw, {0.0f, 0.0f, 0.0f, 0.0f}};
        const float g_f = a * cosf(yaw) + b * sinf(yaw);
        const float g_l = -a * sinf(yaw) + b * cosf(yaw);
        const float pitch = -atanf(g_f);
        const float roll = atanf(g_l * cosf(pitch));
        const float z = a * (placement.x - 3.0f) + b * (placement.y - 5.0f) +
                        HELHEST.wheel_radius * sqrtf(1.0f + g_f * g_f);

        char name[64];
        snprintf(name, sizeof name, "%2.0f deg to %.1f, yaw %4.1f", slope_deg, direction, yaw);
        TripleRest got = settle_on_three_wheels(map, HELHEST, placement, one_round, HELHEST_TRIPLE);
        check_rest(name, got.rest, z, pitch, roll, true);

        // A second round must not move it
        TripleRest again =
            settle_on_three_wheels(map, HELHEST, placement, two_rounds, HELHEST_TRIPLE);
        check_small("  second round moves it by", again.last_step, 1e-5f);
      }
    }
  }
}

// TEST 7b: wide wheels on a plane.
// Every wheel of an unsteered robot has the same heading, so on a plane every wheel is lifted by
// the same amount: half its width times the slope across it, measured over the ground. The body
// rises by that and keeps its roll and pitch.
void test_settle_plane_wide_wheels() {
  printf("settle: plane, wide wheels\n");
  Robot wide = HELHEST;
  wide.wheel_width = 0.10f;
  const SettleSettings settings = {FINE.max_contact_angle, FINE.n_side, 6, 3};
  for (float slope_deg : {10.0f, 30.0f}) {
    for (float direction : {0.0f, 0.9f, 2.4f}) {
      const float slope = tanf(slope_deg * PI / 180.0f);
      const float a = slope * cosf(direction);
      const float b = slope * sinf(direction);
      fill([a, b](float x, float y) { return a * (x - 3.0f) + b * (y - 5.0f); });
      for (float yaw : {0.6f, -1.3f, 3.0f}) {
        const Placement placement = {3.1f, 4.8f, yaw, {0.0f, 0.0f, 0.0f, 0.0f}};
        const float g_f = a * cosf(yaw) + b * sinf(yaw);
        const float g_l = -a * sinf(yaw) + b * cosf(yaw);
        const float pitch = -atanf(g_f);
        const float roll = atanf(g_l * cosf(pitch));
        const float z = a * (placement.x - 3.0f) + b * (placement.y - 5.0f) +
                        HELHEST.wheel_radius * sqrtf(1.0f + g_f * g_f) +
                        0.5f * wide.wheel_width * fabsf(g_l);

        char name[64];
        snprintf(name, sizeof name, "%2.0f deg to %.1f, yaw %4.1f", slope_deg, direction, yaw);
        TripleRest got = settle_on_three_wheels(map, wide, placement, settings, HELHEST_TRIPLE);
        check_rest(name, got.rest, z, pitch, roll, true);
      }
    }
  }
}

// TEST 8: a step between the front axle and the rear wheel.
// The front wheels stand on the upper level and the rear wheel on the lower one, each on locally
// flat ground, so every hub is one radius above its own level. Seen from the side, the rear hub
// is `drop` lower at 0.75 behind: pitch = -asin(drop / 0.75), no roll, origin at upper + r.
// The rim samples are kept short (30 degrees) so that no wheel reaches the step itself. The
// rear hub moves forward as the body pitches, so this needs the refinement rounds.
void test_settle_step() {
  printf("settle: step between the axles\n");
  const SettleSettings settings = {30.0f * PI / 180.0f, 64, 20, 1};
  const float upper = 1.5f;
  const float drop = 0.3f;
  const float want_pitch = -asinf(drop / HELHEST_REAR);

  // Heading +x: the step runs along y, 0.35 behind the front axle
  fill([&](float x, float) { return x >= 3.65f ? upper : upper - drop; });
  TripleRest along_x =
      settle_on_three_wheels(map, HELHEST, {4.0f, 5.0f, 0.0f, {}}, settings, HELHEST_TRIPLE);
  check_rest("heading +x", along_x.rest, upper + HELHEST.wheel_radius, want_pitch, 0.0f, true);

  // Heading +y: the same step turned by a quarter turn
  fill([&](float, float y) { return y >= 4.65f ? upper : upper - drop; });
  TripleRest along_y =
      settle_on_three_wheels(map, HELHEST, {3.0f, 5.0f, PI / 2, {}}, settings, HELHEST_TRIPLE);
  check_rest("heading +y", along_y.rest, upper + HELHEST.wheel_radius, want_pitch, 0.0f, true);
}

// TEST 9: a cliff between the front axle and the rear wheel.
// The lower level is 2 m down, but the rear hub is only 0.75 from the front axle: no pose puts
// all three wheels on the ground, so the result must be marked invalid, however many rounds run.
void test_settle_cliff() {
  printf("settle: cliff between the axles\n");
  fill([](float x, float) { return x >= 3.65f ? 1.5f : -0.5f; });
  const Placement placement = {4.0f, 5.0f, 0.0f, {}};

  for (int n_rounds = 1; n_rounds <= 6; ++n_rounds) {
    SettleSettings settings = {30.0f * PI / 180.0f, 64, n_rounds, 1};
    char name[40];
    snprintf(name, sizeof(name), "valid after %d round(s)", n_rounds);
    check_flag(name,
               settle_on_three_wheels(map, HELHEST, placement, settings, HELHEST_TRIPLE).rest.valid,
               false);
  }
}

// TEST 10: uneven ground, where no closed form exists.
// Whatever the pose is, it is a rest only if every carrying hub is exactly at the height its
// wheel asks for at that place and heading. The check uses the pieces settle is built from, but
// not its loop: it asks whether the answer is a fixed point. Each wheel is steered differently,
// so a wheel that gets another wheel's steering angle ends at the wrong height.
void test_settle_hubs_at_required_heights() {
  printf("settle: every hub at its required height, uneven ground\n");
  fill(bumps);

  auto check_at = [&](const char* name, const Robot& robot, const Placement& placement,
                      WheelTriple triple) {
    TripleRest got = settle_on_three_wheels(map, robot, placement, FINE, triple);
    BodyPose pose = {placement.x,   placement.y,    got.rest.z,
                     placement.yaw, got.rest.pitch, got.rest.roll};
    float worst = 0.0f;
    for (int k = 0; k < 3; ++k) {
      int i = triple.index[k];
      Vec3 hub = body_to_map(pose, {robot.wheels[i].x, robot.wheels[i].y, 0.0f});
      WheelContact contact =
          wheel_contact(map, hub.x, hub.y, placement.yaw + placement.steer[i], robot.wheel_radius,
                        robot.wheel_width, FINE.max_contact_angle, FINE.n_side, FINE.n_across);
      worst = fmaxf(worst, fabsf(hub.z - contact.center_height));
    }
    check_small(name, worst, TOLERANCE);
    check_flag("  valid and in_bounds", got.rest.valid && got.in_bounds, true);
  };

  const Placement helhest_placement = {2.6f, 4.3f, 0.8f, {0.3f, -0.5f, 0.9f, 0.0f}};
  const Placement taros_placement = {3.4f, 5.2f, -2.1f, {0.6f, -0.4f, 1.0f, -0.8f}};
  check_at("Helhest", HELHEST, helhest_placement, HELHEST_TRIPLE);
  check_at("Taros 0 1 2", TAROS, taros_placement, {{0, 1, 2}});
  check_at("Taros 0 1 3", TAROS, taros_placement, {{0, 1, 3}});
  check_at("Taros 0 2 3", TAROS, taros_placement, {{0, 2, 3}});
  check_at("Taros 1 2 3", TAROS, taros_placement, {{1, 2, 3}});
}

// TEST 11: more rounds must not change a converged result.
void test_settle_converged() {
  printf("settle: 10 rounds against 40 rounds, uneven ground\n");
  fill(bumps);
  const Placement placement = {3.4f, 5.2f, -2.1f, {0.6f, -0.4f, 1.0f, -0.8f}};
  const SettleSettings few = {FINE.max_contact_angle, FINE.n_side, 10, 1};
  const SettleSettings many = {FINE.max_contact_angle, FINE.n_side, 40, 1};

  BodyRest want = settle_on_three_wheels(map, TAROS, placement, many, {{0, 1, 3}}).rest;
  BodyRest got = settle_on_three_wheels(map, TAROS, placement, few, {{0, 1, 3}}).rest;
  check_rest("Taros 0 1 3", got, want.z, want.pitch, want.roll, true);
}

// TEST 12: moving the world moves the result with it.
// The same height array is used as a map whose corner is shifted, and the robot is shifted by
// the same amount: the pose must not change. Then the ground is raised by a constant: only z
// changes, by that constant.
void test_settle_moved_world() {
  printf("settle: shifted and raised world, uneven ground\n");
  fill(bumps);
  const Placement placement = {2.6f, 4.3f, 0.8f, {0.3f, -0.5f, 0.9f, 0.0f}};
  BodyRest base = settle_on_three_wheels(map, HELHEST, placement, FINE, HELHEST_TRIPLE).rest;

  const float shift_x = 13.0f;
  const float shift_y = -7.5f;
  const HeightMap shifted_map = {heights, NX, NY, X_MIN + shift_x, Y_MIN + shift_y, CELL};
  Placement shifted = placement;
  shifted.x += shift_x;
  shifted.y += shift_y;
  check_rest("shifted in x and y",
             settle_on_three_wheels(shifted_map, HELHEST, shifted, FINE, HELHEST_TRIPLE).rest,
             base.z, base.pitch, base.roll, true);

  const float raise = 3.0f;
  fill([&](float x, float y) { return bumps(x, y) + raise; });
  check_rest("raised by 3",
             settle_on_three_wheels(map, HELHEST, placement, FINE, HELHEST_TRIPLE).rest,
             base.z + raise, base.pitch, base.roll, true);
}

// TEST 13: the in_bounds flag, on flat ground.
// Helhest heads along +x near the low-x edge of the map. Its rear wheel is 0.75 behind the
// origin and that wheel's last rim sample another r*sin(max_contact_angle) behind the hub, so
// the flag must flip when the origin comes closer to the edge than the sum of the two.
// Near the high-x edge it is the front wheels that reach outside, by their rim samples alone;
// they are the first two wheels of the triple, so a flag kept from the last wheel only is wrong.
void test_settle_in_bounds() {
  printf("settle: in_bounds at the map edge\n");
  fill([](float, float) { return 0.4f; });
  const float reach = HELHEST_REAR + HELHEST.wheel_radius * sinf(FINE.max_contact_angle);
  const float margin = 0.01f;  // [m]

  auto in_bounds_at = [&](float x) {
    return settle_on_three_wheels(map, HELHEST, {x, 5.0f, 0.0f, {}}, FINE, HELHEST_TRIPLE)
        .in_bounds;
  };

  check_flag("middle of the map", in_bounds_at(3.0f), true);
  check_flag("rear wheel just inside", in_bounds_at(X_MIN + reach + margin), true);
  check_flag("rear wheel just outside", in_bounds_at(X_MIN + reach - margin), false);

  const float x_max = X_MIN + NX * CELL;
  const float front_reach = HELHEST.wheel_radius * sinf(FINE.max_contact_angle);
  check_flag("front wheels just inside", in_bounds_at(x_max - front_reach - margin), true);
  check_flag("front wheels just outside", in_bounds_at(x_max - front_reach + margin), false);
}

// ---------------------------------------------------------------------------------------------
// wheel_gap and settle (every rest of the robot)
// ---------------------------------------------------------------------------------------------

// Flat ground at `ground`, raised by `bump` under one corner of a robot that stands at (cx, cy)
// heading +x. The corner is given by the signs of its wheel's x and y in the body frame. The
// raised area starts well inside the wheel's reach, so that wheel stands on it completely, and
// ends well before any other wheel.
void fill_corner_bump(float cx, float cy, float sign_x, float sign_y, float ground, float bump) {
  fill([=](float x, float y) {
    bool raised = sign_x * (x - cx) > 0.3f && sign_y * (y - cy) > 0.35f;
    return raised ? ground + bump : ground;
  });
}

// Height of one hub above the height its wheel needs, computed here from the two basic pieces
// and not with wheel_gap.
float gap_by_hand(const Robot& robot, const Placement& placement, BodyRest rest, int wheel) {
  BodyPose pose = {placement.x, placement.y, rest.z, placement.yaw, rest.pitch, rest.roll};
  Vec3 hub = body_to_map(pose, {robot.wheels[wheel].x, robot.wheels[wheel].y, 0.0f});
  WheelContact contact =
      wheel_contact(map, hub.x, hub.y, placement.yaw + placement.steer[wheel], robot.wheel_radius,
                    robot.wheel_width, FINE.max_contact_angle, FINE.n_side, FINE.n_across);
  return hub.z - contact.center_height;
}

// Index of the returned rest with this pitch and roll, or -1.
int find_rest(const Settle& got, float pitch, float roll) {
  for (int s = 0; s < got.n_rests; ++s) {
    if (fabsf(got.rest[s].rest.pitch - pitch) < TOLERANCE &&
        fabsf(got.rest[s].rest.roll - roll) < TOLERANCE) {
      return s;
    }
  }
  return -1;
}

// TEST 14: wheel_gap, on Taros with one wheel on a 10 cm bump.
// Seen from the hubs, the ground is level except that one wheel must be `bump` higher. A triple
// that leaves out the raised wheel stands level, and the raised wheel would be `bump` deep in
// its ground. Leaving out the wheel diagonally opposite tilts the body up toward the raised
// corner and pushes the opposite corner down by the same amount: also -bump. Leaving out either
// of the other two lifts that wheel off the ground by +bump (the four hubs form a rectangle, so
// the two diagonals have the same midpoint).
void test_wheel_gap() {
  printf("wheel gap: Taros, one wheel on a bump\n");
  const float bump = 0.1f;
  const Placement placement = {3.0f, 5.0f, 0.0f, {}};

  for (int raised = 0; raised < 4; ++raised) {
    Wheel w = TAROS.wheels[raised];
    fill_corner_bump(placement.x, placement.y, w.x > 0 ? 1.0f : -1.0f, w.y > 0 ? 1.0f : -1.0f, 0.4f,
                     bump);
    for (int left_out = 0; left_out < 4; ++left_out) {
      WheelTriple triple;
      for (int k = 0; k < 3; ++k) {
        triple.index[k] = k < left_out ? k : k + 1;
      }
      TripleRest rest = settle_on_three_wheels(map, TAROS, placement, FINE, triple);
      float got = wheel_gap(map, TAROS, placement, FINE, rest, left_out);
      bool on_raised_diagonal = left_out == raised || left_out == 3 - raised;
      char name[48];
      snprintf(name, sizeof(name), "wheel %d raised, wheel %d left out", raised, left_out);
      check_small(name, got - (on_raised_diagonal ? -bump : bump), TOLERANCE);
    }
  }
}

// TEST 15: a robot with three wheels has one rest, the plain three-wheel settle.
void test_all_rests_three_wheels() {
  printf("all rests: three wheels, uneven ground\n");
  fill(bumps);
  const Placement placement = {2.6f, 4.3f, 0.8f, {0.3f, -0.5f, 0.9f}};
  Settle got = settle(map, HELHEST, placement, FINE);
  BodyRest want = settle_on_three_wheels(map, HELHEST, placement, FINE, HELHEST_TRIPLE).rest;

  check_flag("one rest", got.n_rests == 1, true);
  check_rest("equal to the three-wheel settle", got.rest[0].rest, want.z, want.pitch, want.roll,
             true);
  check_flag("no wheel left out: gap is INFINITY", got.gap[0] == INFINITY, true);
}

// TEST 16: flat ground and a tilted plane.
// All wheels touch, so the robot cannot rock: every returned rest is the same pose (the closed
// form of tests 4 and 5) and every gap is zero.
void test_all_rests_cannot_rock() {
  printf("all rests: flat ground and tilted plane\n");
  const Placement placement = {3.1f, 4.8f, 0.6f, {}};

  auto check_all = [&](const char* name, const Robot& robot, float want_z, float want_pitch,
                       float want_roll) {
    Settle got = settle(map, robot, placement, FINE);
    printf("  %s\n", name);
    check_flag("  number of rests", got.n_rests == robot.n_wheels - 2, true);
    for (int s = 0; s < got.n_rests; ++s) {
      check_rest("  rest", got.rest[s].rest, want_z, want_pitch, want_roll, true);
      check_small("  gap", got.gap[s], TOLERANCE);
    }
  };

  fill([](float, float) { return 0.4f; });
  check_all("flat, Taros", TAROS, 0.4f + TAROS.wheel_radius, 0.0f, 0.0f);
  check_all("flat, six wheels", SIX, 0.4f + SIX.wheel_radius, 0.0f, 0.0f);

  fill(plane);
  const float g_f = PLANE_A * cosf(placement.yaw) + PLANE_B * sinf(placement.yaw);
  const float g_l = -PLANE_A * sinf(placement.yaw) + PLANE_B * cosf(placement.yaw);
  const float pitch = -atanf(g_f);
  const float roll = atanf(g_l * cosf(pitch));
  const float height = plane(placement.x, placement.y);
  check_all("plane, Taros", TAROS, height + TAROS.wheel_radius * sqrtf(1.0f + g_f * g_f), pitch,
            roll);
  check_all("plane, six wheels", SIX, height + SIX.wheel_radius * sqrtf(1.0f + g_f * g_f), pitch,
            roll);
}

// TEST 17: Taros with one wheel on a bump: the table with one long leg.
// The body stands on the raised wheel and the wheel diagonally opposite, and rocks about that
// diagonal onto either of the other two wheels. With the raised wheel at the front left:
//
//   on the rear axle:   the front left hub is `bump` above the rear axle, one wheelbase ahead:
//                       pitch = -asin(bump / wheelbase), no roll; the front right wheel is in
//                       the air by `bump`
//   on the right side:  the front left hub is `bump` above the right side, one track to the
//                       left: roll = asin(bump / track), no pitch; the rear left wheel is in the
//                       air by `bump`
//
// In both, the origin is halfway up: ground + r + bump / 2. The other corners mirror the signs.
void test_all_rests_one_wheel_raised() {
  printf("all rests: Taros, one wheel on a bump\n");
  const float ground = 0.4f;
  const float bump = 0.1f;
  const Placement placement = {3.0f, 5.0f, 0.0f, {}};
  const float want_z = ground + TAROS.wheel_radius + bump / 2;

  for (int raised = 0; raised < 4; ++raised) {
    Wheel w = TAROS.wheels[raised];
    float sign_x = w.x > 0 ? 1.0f : -1.0f;
    float sign_y = w.y > 0 ? 1.0f : -1.0f;
    fill_corner_bump(placement.x, placement.y, sign_x, sign_y, ground, bump);
    Settle got = settle(map, TAROS, placement, FINE);
    printf("  wheel %d raised\n", raised);

    int pitched = find_rest(got, -asinf(sign_x * bump / TAROS_WHEELBASE), 0.0f);
    int rolled = find_rest(got, 0.0f, asinf(sign_y * bump / TAROS_TRACK));
    check_flag("  two rests", got.n_rests == 2, true);
    check_flag("  the pitched rest is returned", pitched >= 0, true);
    check_flag("  the rolled rest is returned", rolled >= 0, true);
    if (pitched >= 0 && rolled >= 0) {
      check_small("  pitched: z", got.rest[pitched].rest.z - want_z, TOLERANCE);
      check_small("  pitched: gap", got.gap[pitched] - bump, TOLERANCE);
      check_small("  rolled: z", got.rest[rolled].rest.z - want_z, TOLERANCE);
      check_small("  rolled: gap", got.gap[rolled] - bump, TOLERANCE);
    }
  }
}

// TEST 18: six wheels, the front left wheel on a bump.
// The same two poses as in test 17, but the middle axle changes the gaps and the count:
//
//   pitched, on the rear axle:  the middle wheels are halfway along the body, so they hang in
//                               the air by bump / 2; that is the smallest gap of this rest
//   rolled, on the right side:  all three right wheels touch. Any two of them describe this
//                               pose, so it comes back three times, and each time the third
//                               right wheel is left out with a gap of zero
//
// Four rests are returned, best first: the pitched one, then the rolled one three times.
void test_all_rests_six_wheels() {
  printf("all rests: six wheels, front left wheel on a bump\n");
  const float ground = 0.4f;
  const float bump = 0.1f;
  const Placement placement = {3.0f, 5.0f, 0.0f, {}};
  const float want_z = ground + SIX.wheel_radius + bump / 2;
  fill_corner_bump(placement.x, placement.y, 1.0f, 1.0f, ground, bump);
  Settle got = settle(map, SIX, placement, FINE);

  check_flag("four rests", got.n_rests == 4, true);
  check_rest("best: pitched", got.rest[0].rest, want_z, -asinf(bump / TAROS_WHEELBASE), 0.0f, true);
  check_small("best: gap is half the bump", got.gap[0] - bump / 2, TOLERANCE);
  for (int s = 1; s < 4; ++s) {
    check_rest("then: rolled", got.rest[s].rest, want_z, 0.0f, asinf(bump / TAROS_TRACK), true);
    check_small("then: gap is zero", got.gap[s], TOLERANCE);
  }
}

// TEST 19: uneven ground, where no closed form exists.
// Two properties are checked without using wheel_gap or the order in which settle goes through
// the triples:
//
//   each returned rest is a rest:  no wheel is under the ground, and at least three touch it
//   none is missed:                the returned gaps are the largest n - 2 found by trying every
//                                  triple here, and the next triple after them has a wheel
//                                  clearly under the ground
//
// Each wheel is steered differently, so a wheel that gets another wheel's angle shows up.
void test_all_rests_uneven() {
  printf("all rests: uneven ground\n");
  fill(bumps);
  const float clearly = 1e-3f;  // [m]

  auto check_robot = [&](const char* name, const Robot& robot, const Placement& placement) {
    Settle got = settle(map, robot, placement, FINE);
    printf("  %s\n", name);

    for (int s = 0; s < got.n_rests; ++s) {
      float lowest = INFINITY;
      int touching = 0;
      for (int wheel = 0; wheel < robot.n_wheels; ++wheel) {
        float gap = gap_by_hand(robot, placement, got.rest[s].rest, wheel);
        lowest = fminf(lowest, gap);
        touching += fabsf(gap) < TOLERANCE ? 1 : 0;
      }
      check_flag("  valid and in_bounds", got.rest[s].rest.valid && got.rest[s].in_bounds, true);
      check_flag("  no wheel under the ground", lowest > -TOLERANCE, true);
      check_flag("  at least three wheels touch", touching >= 3, true);
    }

    // Every triple whose hubs are not on one line, scored by its lowest left-out wheel
    float scores[20];
    int n_scores = 0;
    for (int i = 0; i < robot.n_wheels; ++i) {
      for (int j = i + 1; j < robot.n_wheels; ++j) {
        for (int k = j + 1; k < robot.n_wheels; ++k) {
          Wheel a = robot.wheels[i];
          Wheel b = robot.wheels[j];
          Wheel c = robot.wheels[k];
          if (fabsf((b.x - a.x) * (c.y - a.y) - (c.x - a.x) * (b.y - a.y)) < 1e-3f) {
            continue;
          }
          BodyRest rest = settle_on_three_wheels(map, robot, placement, FINE, {{i, j, k}}).rest;
          float lowest = INFINITY;
          for (int wheel = 0; wheel < robot.n_wheels; ++wheel) {
            if (wheel != i && wheel != j && wheel != k) {
              lowest = fminf(lowest, gap_by_hand(robot, placement, rest, wheel));
            }
          }
          scores[n_scores++] = lowest;
        }
      }
    }
    std::sort(scores, scores + n_scores, [](float a, float b) { return a > b; });

    for (int s = 0; s < got.n_rests; ++s) {
      check_small("  gap equals the next largest", got.gap[s] - scores[s], TOLERANCE);
    }
    check_flag("  the smallest returned gap is not negative", got.gap[got.n_rests - 1] > -TOLERANCE,
               true);
    check_flag("  the next triple is clearly not a rest", scores[got.n_rests] < -clearly, true);
  };

  check_robot("Taros", TAROS, {3.4f, 5.2f, -2.1f, {0.6f, -0.4f, 1.0f, -0.8f}});
  check_robot("six wheels", SIX, {3.4f, 5.2f, 0.7f, {0.6f, -0.4f, 0.2f, -0.3f, 1.0f, -0.8f}});
}

// TEST 20: the rear axle over a cliff.
// Every triple of Taros has a wheel on each axle, and the axles are 2 m apart with 5 m of height
// between them, so no triple has a pose. Every returned rest must be marked invalid.
void test_all_rests_cliff() {
  printf("all rests: Taros, rear axle over a cliff\n");
  fill([](float x, float) { return x >= 2.5f ? 1.5f : -3.5f; });
  Settle got = settle(map, TAROS, {3.0f, 5.0f, 0.0f, {}}, FINE);

  check_flag("two rests", got.n_rests == 2, true);
  check_flag("first is invalid", got.rest[0].rest.valid, false);
  check_flag("second is invalid", got.rest[1].rest.valid, false);
}

// TEST 21: one wheel over a deep drop.
// The rear right wheel of Taros has 5 m of air under it. Any triple that stands on it has no
// pose, so only one rest exists: level on the other three wheels, with the fourth wheel hanging
// 5 m above its ground. The second returned rest must be marked invalid, and the real one must
// come first.
void test_all_rests_one_wheel_over_drop() {
  printf("all rests: Taros, one wheel over a drop\n");
  const float ground = 1.5f;
  const float depth = 5.0f;
  const Placement placement = {3.0f, 5.0f, 0.0f, {}};
  fill_corner_bump(placement.x, placement.y, -1.0f, -1.0f, ground, -depth);
  Settle got = settle(map, TAROS, placement, FINE);

  check_rest("first: level on three wheels", got.rest[0].rest, ground + TAROS.wheel_radius, 0.0f,
             0.0f, true);
  check_small("first: gap is the depth", got.gap[0] - depth, TOLERANCE);
  check_flag("second is invalid", got.rest[1].rest.valid, false);
}

// TEST 22: the in_bounds flag, on flat ground.
// Taros heads diagonally (yaw 45 degrees) near the low-y edge, so that its rear right wheel, and
// only that wheel, is the one closest to the edge. When that wheel's samples cross the edge:
//
//   wheel_gap for it must clear the flag of a rest that stands on the other three wheels
//   every rest from settle must be flagged: each one either stands on that wheel or needs its
//   gap to be accepted
void test_all_rests_in_bounds() {
  printf("all rests: in_bounds at the map edge\n");
  fill([](float, float) { return 0.4f; });
  const Placement outside = {3.0f, 3.4f, PI / 4, {}};  // lowest sample of wheel 3 at y = 1.90
  const Placement inside = {3.0f, 3.6f, PI / 4, {}};   // ... at y = 2.10; the map starts at 2

  TripleRest rest = settle_on_three_wheels(map, TAROS, outside, FINE, {{0, 1, 2}});
  check_flag("three wheels inside", rest.in_bounds, true);
  float gap = wheel_gap(map, TAROS, outside, FINE, rest, 3);
  check_flag("after the gap of the wheel outside", rest.in_bounds, false);
  check_small("its gap (the edge height is held)", gap, TOLERANCE);

  Settle got = settle(map, TAROS, outside, FINE);
  check_flag("settle, wheel outside: rest 0", got.rest[0].in_bounds, false);
  check_flag("settle, wheel outside: rest 1", got.rest[1].in_bounds, false);
  got = settle(map, TAROS, inside, FINE);
  check_flag("settle, all inside: rest 0", got.rest[0].in_bounds, true);
  check_flag("settle, all inside: rest 1", got.rest[1].in_bounds, true);
}

// ---------------------------------------------------------------------------------------------
// last_step (whether the refinement settled)
// ---------------------------------------------------------------------------------------------

float largest_change(BodyRest a, BodyRest b) {
  return std::max({fabsf(a.z - b.z), fabsf(a.roll - b.roll), fabsf(a.pitch - b.pitch)});
}

void check_value(const char* name, float got, float want) {
  bool ok = got == want || fabsf(got - want) < TOLERANCE;
  if (!ok) {
    ++failures;
  }
  printf("  %-34s %9.6f (want %9.6f)  %s\n", name, got, want, ok ? "ok" : "FAIL");
}

void check_above(const char* name, float got, float limit) {
  bool ok = got > limit;
  if (!ok) {
    ++failures;
  }
  printf("  %-34s %.2e (want above %.0e)  %s\n", name, got, limit, ok ? "ok" : "FAIL");
}

// TEST 23: last_step on level ground, where every round is known by hand.
// The start is a level body at height 0. Round 1 lifts it to ground + radius and changes no
// angle, so it moves by exactly that much. Round 2 finds the same pose again and moves by 0.
void test_last_step_flat() {
  printf("last_step: level ground\n");
  const float ground = 0.4f;
  fill([&](float, float) { return ground; });
  const Placement placement = {3.0f, 5.0f, 0.6f, {}};
  auto last_step = [&](const Robot& robot, int n_rounds) {
    SettleSettings settings = {FINE.max_contact_angle, FINE.n_side, n_rounds, 1};
    return settle_on_three_wheels(map, robot, placement, settings, {{0, 1, 2}}).last_step;
  };

  check_flag("no round at all: infinite", last_step(HELHEST, 0) == INFINITY, true);
  check_value("Helhest, 1 round", last_step(HELHEST, 1), ground + HELHEST.wheel_radius);
  check_value("Taros, 1 round", last_step(TAROS, 1), ground + TAROS.wheel_radius);
  check_flag("Helhest, 2 rounds: exactly 0", last_step(HELHEST, 2) == 0.0f, true);
  check_flag("Taros, 2 rounds: exactly 0", last_step(TAROS, 2) == 0.0f, true);

  // Ground below the start: round 1 moves the body down, and the step is still a positive size
  const float low_ground = -1.0f;
  fill([&](float, float) { return low_ground; });
  check_value("Helhest, 1 round, ground below 0", last_step(HELHEST, 1),
              -(low_ground + HELHEST.wheel_radius));
  fill([&](float, float) { return ground; });

  // settle hands the value on with each rest
  Settle all = settle(map, TAROS, placement, FINE);
  check_flag("settle, rest 0: exactly 0", all.rest[0].last_step == 0.0f, true);
  check_flag("settle, rest 1: exactly 0", all.rest[1].last_step == 0.0f, true);
}

// TEST 24: last_step is what it claims to be, on any ground.
// Run k - 1 rounds and k rounds as two separate calls; the two poses differ by some amount in
// height, roll and pitch. last_step of the k-round call must be the largest of the three. The
// wheels are steered differently and the robot is tilted, so all three numbers are different.
void test_last_step_is_the_change() {
  printf("last_step: equals the change between k - 1 and k rounds\n");
  struct Case {
    const char* name;
    float (*terrain)(float, float);
    Robot robot;
    Placement placement;
  };
  const Case cases[] = {
      {"plane, Helhest", plane, HELHEST, {3.0f, 5.0f, 0.5f, {0.3f, -0.2f, 0.4f}}},
      {"bumps, Helhest", bumps, HELHEST, {2.6f, 4.4f, 2.1f, {0.3f, -0.2f, 0.4f}}},
      {"bumps, Taros", bumps, TAROS, {3.4f, 5.2f, 0.7f, {0.6f, -0.4f, 0.2f, -0.3f}}},
      {"beside the plateau, Taros", bumps_and_plateau, TAROS, {5.446f, 4.236f, -0.436f, {}}},
  };
  for (const Case& c : cases) {
    fill(c.terrain);
    for (int k : {2, 3, 4}) {
      SettleSettings before = {FINE.max_contact_angle, 64, k - 1, 1};
      SettleSettings after = {FINE.max_contact_angle, 64, k, 1};
      TripleRest a = settle_on_three_wheels(map, c.robot, c.placement, before, {{0, 1, 2}});
      TripleRest b = settle_on_three_wheels(map, c.robot, c.placement, after, {{0, 1, 2}});
      char name[60];
      snprintf(name, sizeof(name), "%s, k = %d", c.name, k);
      check_value(name, b.last_step, largest_change(a.rest, b.rest));
    }
  }
}

// TEST 25: last_step separates a settled rest from one that never settles.
// On the bumps the refinement converges, so after many rounds the last step is tiny. The
// placement beside the plateau was found by a search, not by hand: one wheel only just reaches
// the plateau edge when the body is level, and loses it when the body tilts, so the rounds swing
// between a level and a steep pose forever. It must be flagged after an even and after an odd
// number of rounds, and with coarse and with fine rim sampling.
void test_last_step_separates() {
  printf("last_step: settled against swinging\n");
  fill(bumps);
  TripleRest settled =
      settle_on_three_wheels(map, TAROS, {3.4f, 5.2f, 0.7f, {}}, FINE, {{0, 1, 2}});
  check_small("bumps, 20 rounds", settled.last_step, 1e-5f);

  fill(bumps_and_plateau);
  const Placement swinging = {5.446f, 4.236f, -0.436f, {}};
  for (int n_side : {16, 512}) {
    for (int n_rounds : {6, 7, 40, 41}) {
      SettleSettings settings = {FINE.max_contact_angle, n_side, n_rounds, 1};
      TripleRest rest = settle_on_three_wheels(map, TAROS, swinging, settings, {{0, 1, 2}});
      char name[60];
      snprintf(name, sizeof(name), "plateau, %d samples, %d rounds", n_side, n_rounds);
      check_above(name, rest.last_step, 0.1f);
      check_flag("  and the rest is marked valid", rest.rest.valid, true);
    }
  }
}

// TEST 26: a rest that is not there has an infinite last_step, so that it can never pass for a
// settled one. Zero would be the natural mistake: it is what a forgotten field holds.
void test_last_step_invalid() {
  printf("last_step: invalid rests and empty slots\n");

  // The cliff of TEST 9: no rigid pose in the very first round
  fill([](float x, float) { return x >= 3.65f ? 1.5f : -0.5f; });
  TripleRest cliff =
      settle_on_three_wheels(map, HELHEST, {4.0f, 5.0f, 0.0f, {}}, FINE, HELHEST_TRIPLE);
  check_flag("cliff: invalid", cliff.rest.valid, false);
  check_flag("cliff: infinite", cliff.last_step == INFINITY, true);

  // Taros across the same cliff: no triple has a rest, so both slots stay empty
  Settle all = settle(map, TAROS, {3.65f, 5.0f, 0.0f, {}}, FINE);
  check_flag("Taros across: slot 0 invalid", all.rest[0].rest.valid, false);
  check_flag("Taros across: slot 0 infinite", all.rest[0].last_step == INFINITY, true);
  check_flag("Taros across: slot 1 invalid", all.rest[1].rest.valid, false);
  check_flag("Taros across: slot 1 infinite", all.rest[1].last_step == INFINITY, true);
}

// ---------------------------------------------------------------------------------------------
// body_clearance and the clearance of each rest
// ---------------------------------------------------------------------------------------------

// A belly that is not centered and not square, so that a swapped axis or a wrong sign puts its
// corners somewhere else. Its sample points are 0.1 m apart in both directions: 17 along x from
// -0.9 to 0.7, and 9 along y from -0.5 to 0.3. The body origin is one of them.
const Belly TEST_BELLY = {-0.9f, 0.7f, -0.5f, 0.3f, -0.14f, 17, 9};

// A placement whose body origin is the center of a map cell. Heading +x or +y, every sample
// point of TEST_BELLY is then the center of a cell too, so the height under it is exactly that
// cell's height.
const float ON_CELL_X = 3.025f;
const float ON_CELL_Y = 5.025f;

const float SPIKE = 0.2f;  // [m]

// Flat ground with one cell raised by SPIKE: the cell whose center is (x, y). The height falls
// back to the ground level at the centers of the neighboring cells, 0.05 m away.
void fill_spike(float ground, float x, float y) {
  fill([&](float, float) { return ground; });
  int ix = (int)lroundf((x - X_MIN) / CELL - 0.5f);
  int iy = (int)lroundf((y - Y_MIN) / CELL - 0.5f);
  heights[iy * NX + ix] = ground + SPIKE;
}

// A level body at a given height: the clearance can then be read off by hand.
TripleRest level_rest(float z) { return {{z, 0.0f, 0.0f, true}, true, 0.0f}; }

// TEST 27: a level body over flat ground. The underside is at z + belly.z.
void test_clearance_level() {
  printf("clearance: level body, flat ground\n");
  const float ground = 0.4f;
  const float z = 1.0f;
  fill([&](float, float) { return ground; });
  const Robot robot = with_belly(TAROS, TEST_BELLY);
  const Placement placement = {ON_CELL_X, ON_CELL_Y, 0.0f, {}};

  TripleRest rest = level_rest(z);
  check_value("height above the ground", body_clearance(map, robot, placement, rest),
              z + TEST_BELLY.z - ground);
  check_flag("in bounds", rest.in_bounds, true);

  rest = level_rest(z);
  check_flag("no belly: infinite", body_clearance(map, TAROS, placement, rest) == INFINITY, true);
  check_flag("no belly: in bounds kept", rest.in_bounds, true);

  // Deep in the ground: the number is negative, not clamped
  rest = level_rest(0.0f);
  check_value("body in the ground", body_clearance(map, robot, placement, rest),
              TEST_BELLY.z - ground);
}

// TEST 28: where the belly is. One raised cell lowers the clearance by its full height when it
// is under a sample point, and not at all when it is one sample spacing outside the rectangle.
// Every corner is tried, heading +x and heading +y, so the rectangle has to be in the right
// place, the right way round, and turn with the body.
void test_clearance_extent() {
  printf("clearance: one raised cell under and beside the belly\n");
  const float ground = 0.4f;
  const float z = 1.0f;
  const float clear = z + TEST_BELLY.z - ground;
  const float step = 0.1f;  // the sample spacing
  const Robot robot = with_belly(TAROS, TEST_BELLY);

  struct Spot {
    const char* name;
    float x, y;   // in the body frame
    bool inside;  // is it a sample point of the belly?
  };
  const Belly b = TEST_BELLY;
  const Spot spots[] = {
      {"origin", 0.0f, 0.0f, true},
      {"front left corner", b.x_max, b.y_max, true},
      {"front right corner", b.x_max, b.y_min, true},
      {"rear left corner", b.x_min, b.y_max, true},
      {"rear right corner", b.x_min, b.y_min, true},
      {"ahead of the front edge", b.x_max + step, 0.0f, false},
      {"behind the rear edge", b.x_min - step, 0.0f, false},
      {"left of the left edge", 0.0f, b.y_max + step, false},
      {"right of the right edge", 0.0f, b.y_min - step, false},
      {"beyond the front left corner", b.x_max + step, b.y_max + step, false},
  };

  for (int quarter_turns = 0; quarter_turns < 2; ++quarter_turns) {
    const Placement placement = {ON_CELL_X, ON_CELL_Y, quarter_turns * PI / 2, {}};
    for (const Spot& spot : spots) {
      // Body frame to map: heading +x keeps the axes; heading +y turns x into y and y into -x
      float map_x = quarter_turns == 0 ? ON_CELL_X + spot.x : ON_CELL_X - spot.y;
      float map_y = quarter_turns == 0 ? ON_CELL_Y + spot.y : ON_CELL_Y + spot.x;
      fill_spike(ground, map_x, map_y);

      TripleRest rest = level_rest(z);
      char name[60];
      snprintf(name, sizeof(name), "%s, %s", quarter_turns == 0 ? "+x" : "+y", spot.name);
      check_value(name, body_clearance(map, robot, placement, rest),
                  spot.inside ? clear - SPIKE : clear);
    }
  }
}

// TEST 28b: an underside of several rectangles. The clearance is the smallest over all of them,
// each at its own height, and a rectangle may be in any slot. The second rectangle is ahead of
// TEST_BELLY and 0.04 higher: 3 by 3 points, x from 1.0 to 1.2, y from -0.1 to 0.1.
void test_clearance_several() {
  printf("clearance: an underside of two rectangles\n");
  const float ground = 0.4f;
  const float z = 1.0f;
  const Belly ahead = {1.0f, 1.2f, -0.1f, 0.1f, -0.10f, 3, 3};
  const float clear_first = z + TEST_BELLY.z - ground;  // 0.46
  const float clear_ahead = z + ahead.z - ground;       // 0.50
  Robot robot = with_belly(TAROS, TEST_BELLY);
  robot.bellies[1] = ahead;
  Robot only_last = TAROS;
  only_last.bellies[MAX_BELLIES - 1] = ahead;
  const Placement placement = {ON_CELL_X, ON_CELL_Y, 0.0f, {}};

  struct Spot {
    const char* name;
    float x, y;        // in the body frame
    float both, last;  // the clearance with both rectangles, and with the second one alone
  };
  const Spot spots[] = {
      {"spike under the first", 0.0f, 0.0f, clear_first - SPIKE, clear_ahead},
      {"spike under the second", 1.2f, 0.1f, clear_ahead - SPIKE, clear_ahead - SPIKE},
      {"spike between the two", 0.85f, 0.0f, clear_first, clear_ahead},
      {"spike beside the second", 1.1f, 0.3f, clear_first, clear_ahead},
  };
  for (const Spot& spot : spots) {
    fill_spike(ground, ON_CELL_X + spot.x, ON_CELL_Y + spot.y);
    char name[80];
    TripleRest rest = level_rest(z);
    snprintf(name, sizeof(name), "%s, both rectangles", spot.name);
    check_value(name, body_clearance(map, robot, placement, rest), spot.both);
    rest = level_rest(z);
    snprintf(name, sizeof(name), "%s, the second alone in the last slot", spot.name);
    check_value(name, body_clearance(map, only_last, placement, rest), spot.last);
  }
}

// TEST 29: the known limit. A raised cell halfway between two sample points is not seen: the
// height falls back to the ground level before it reaches either of them. This is why the
// spacing of the belly's samples should not be larger than the map's cell.
void test_clearance_between_samples() {
  printf("clearance: a raised cell between two sample points is not seen (known limit)\n");
  const float ground = 0.4f;
  const float z = 1.0f;
  const Robot robot = with_belly(TAROS, TEST_BELLY);
  const Placement placement = {ON_CELL_X, ON_CELL_Y, 0.0f, {}};

  fill_spike(ground, ON_CELL_X + 0.05f, ON_CELL_Y);
  TripleRest rest = level_rest(z);
  check_value("spacing 0.1 m, cell 0.05 m", body_clearance(map, robot, placement, rest),
              z + TEST_BELLY.z - ground);

  // Twice as many samples: now one of them is on the raised cell
  Belly dense = TEST_BELLY;
  dense.nx = 2 * TEST_BELLY.nx - 1;
  rest = level_rest(z);
  check_value("spacing 0.05 m", body_clearance(map, with_belly(TAROS, dense), placement, rest),
              z + TEST_BELLY.z - ground - SPIKE);
}

// TEST 30: a tilted body on a tilted plane, through settle.
// The hubs are a constant height above the plane, r * sqrt(1 + g_wheel^2), so the body is
// parallel to it. The underside is |belly.z| below the hub plane, measured along the body's
// normal; straight up, two parallel planes that far apart are |belly.z| * sqrt(1 + a^2 + b^2)
// apart. Roll and pitch are both at work here, and so is the z of the belly points.
void test_clearance_plane() {
  printf("clearance: tilted plane\n");
  fill(plane);
  const float steepness = sqrtf(1.0f + PLANE_A * PLANE_A + PLANE_B * PLANE_B);

  for (float yaw : {0.0f, 0.5f, 2.0f}) {
    const float g_f = PLANE_A * cosf(yaw) + PLANE_B * sinf(yaw);
    const Robot robots[] = {with_belly(HELHEST, TEST_BELLY), with_belly(TAROS, TEST_BELLY)};
    for (const Robot& robot : robots) {
      Settle got = settle(map, robot, {3.0f, 5.0f, yaw, {}}, FINE);
      const float want = robot.wheel_radius * sqrtf(1.0f + g_f * g_f) + TEST_BELLY.z * steepness;
      for (int slot = 0; slot < got.n_rests; ++slot) {
        char name[60];
        snprintf(name, sizeof(name), "%d wheels, yaw %.1f, rest %d", robot.n_wheels, yaw, slot);
        check_value(name, got.clearance[slot], want);
      }
    }
  }
}

// TEST 31: settle fills in the clearance of every rest it returns.
void test_clearance_in_settle() {
  printf("clearance: from settle\n");
  const float ground = 0.4f;
  const Placement placement = {ON_CELL_X, ON_CELL_Y, 0.0f, {}};
  const Robot robots[] = {with_belly(HELHEST, TEST_BELLY), with_belly(TAROS, TEST_BELLY),
                          with_belly(SIX, TEST_BELLY)};

  for (const Robot& robot : robots) {
    const float clear = robot.wheel_radius + TEST_BELLY.z;
    char name[60];

    fill([&](float, float) { return ground; });
    Settle flat = settle(map, robot, placement, FINE);
    // A raised cell under the body origin, which no wheel stands on: the rest stays as it was,
    // and only the clearance changes.
    fill_spike(ground, ON_CELL_X, ON_CELL_Y);
    Settle spiked = settle(map, robot, placement, FINE);

    for (int slot = 0; slot < flat.n_rests; ++slot) {
      snprintf(name, sizeof(name), "%d wheels, flat, rest %d", robot.n_wheels, slot);
      check_value(name, flat.clearance[slot], clear);
      snprintf(name, sizeof(name), "%d wheels, raised cell, rest %d", robot.n_wheels, slot);
      check_value(name, spiked.clearance[slot], clear - SPIKE);
      check_flag("  and the rest is still valid", spiked.rest[slot].rest.valid, true);
    }
  }

  // A robot without a belly
  Settle none = settle(map, TAROS, placement, FINE);
  check_flag("no belly: rest 0 infinite", none.clearance[0] == INFINITY, true);
  check_flag("no belly: rest 1 infinite", none.clearance[1] == INFINITY, true);

  // The cliff of TEST 26: no rest, so nothing to measure
  fill([](float x, float) { return x >= 3.65f ? 1.5f : -0.5f; });
  Settle cliff = settle(map, with_belly(TAROS, TEST_BELLY), {3.65f, 5.0f, 0.0f, {}}, FINE);
  check_flag("cliff: slot 0 is -infinity", cliff.clearance[0] == -INFINITY, true);
  check_flag("cliff: slot 1 is -infinity", cliff.clearance[1] == -INFINITY, true);
}

// TEST 32: each clearance belongs to the rest in its own slot.
// Taros with one wheel on a bump has two different rests, one pitched and one rolled, and the
// low edge of the belly is at a different height in each. settle moves rests between slots while
// it ranks them; a clearance measured too early, or for another slot, would not match.
void test_clearance_follows_its_rest() {
  printf("clearance: belongs to its rest\n");
  const Robot robot = with_belly(TAROS, TEST_BELLY);
  const Placement placement = {3.0f, 5.0f, 0.0f, {}};
  fill_corner_bump(placement.x, placement.y, 1.0f, 1.0f, 0.4f, 0.1f);

  Settle got = settle(map, robot, placement, FINE);
  for (int slot = 0; slot < got.n_rests; ++slot) {
    TripleRest rest = got.rest[slot];
    char name[40];
    snprintf(name, sizeof(name), "rest %d", slot);
    check_value(name, got.clearance[slot], body_clearance(map, robot, placement, rest));
  }
  check_above("the two rests differ in clearance", fabsf(got.clearance[0] - got.clearance[1]),
              1e-3f);
}

// TEST 33: a belly that reaches past the map edge clears in_bounds, even when every wheel is
// inside. The heights out there are a guess, so the clearance is one too.
void test_clearance_in_bounds() {
  printf("clearance: in_bounds\n");
  fill([](float, float) { return 0.4f; });
  const float x_max = X_MIN + NX * CELL;

  // The front wheels' rim samples end 0.6 m before the edge; the long nose ends 0.5 m past it
  const Placement placement = {x_max - 2.0f, 5.0f, 0.0f, {}};
  Belly nose = TEST_BELLY;
  nose.x_max = 2.5f;

  Settle inside = settle(map, with_belly(TAROS, TEST_BELLY), placement, FINE);
  Settle outside = settle(map, with_belly(TAROS, nose), placement, FINE);
  for (int slot = 0; slot < 2; ++slot) {
    char name[60];
    snprintf(name, sizeof(name), "belly inside the map, rest %d", slot);
    check_flag(name, inside.rest[slot].in_bounds, true);
    snprintf(name, sizeof(name), "nose past the edge, rest %d", slot);
    check_flag(name, outside.rest[slot].in_bounds, false);
  }
}

int main() {
  test_rest_by_hand();
  test_rest_round_trip();
  test_rest_valid();
  test_rest_from_points();
  test_settle_flat();
  test_settle_plane();
  test_settle_plane_steered();
  test_settle_one_round();
  test_settle_plane_wide_wheels();
  test_settle_step();
  test_settle_cliff();
  test_settle_hubs_at_required_heights();
  test_settle_converged();
  test_settle_moved_world();
  test_settle_in_bounds();
  test_wheel_gap();
  test_all_rests_three_wheels();
  test_all_rests_cannot_rock();
  test_all_rests_one_wheel_raised();
  test_all_rests_six_wheels();
  test_all_rests_uneven();
  test_all_rests_cliff();
  test_all_rests_one_wheel_over_drop();
  test_all_rests_in_bounds();
  test_last_step_flat();
  test_last_step_is_the_change();
  test_last_step_separates();
  test_last_step_invalid();
  test_clearance_level();
  test_clearance_extent();
  test_clearance_several();
  test_clearance_between_samples();
  test_clearance_plane();
  test_clearance_in_settle();
  test_clearance_follows_its_rest();
  test_clearance_in_bounds();

  if (failures == 0) {
    printf("test_settle: all checks passed\n");
    return 0;
  }
  printf("test_settle: %d check(s) FAILED\n", failures);
  return 1;  // a non-zero exit code is how ctest sees a failure
}
