// Tests for the robot descriptions in robot/robots.hpp.
//
// The expected values come from geometry, on terrain where the rest of the robot is known in
// closed form:
//   - on level ground the body is level, one wheel radius above the ground;
//   - on a plane that rises along x, a robot heading up the plane has pitch = -(slope angle) and
//     one heading across it has roll = +-(slope angle), because all its wheels stand equally
//     high above the plane;
//   - a block under the body, away from the wheels, changes the clearance and nothing else.
// The limits are then checked from both sides: one degree inside must be feasible, one degree
// outside must not.

#include <cmath>
#include <cstdio>
#include <vector>

#include "robot/robots.hpp"
#include "settle/settle_check.hpp"
#include "settle/settle_cpu.hpp"

using namespace som;

int failures = 0;

void check(const char* name, bool ok) {
  if (!ok) {
    ++failures;
  }
  printf("  %-58s %s\n", name, ok ? "ok" : "FAIL");
}

void check_close(const char* name, float got, float want, float tolerance) {
  bool ok = fabsf(got - want) <= tolerance;
  if (!ok) {
    ++failures;
  }
  printf("  %-58s got %9.5f  want %9.5f  %s\n", name, got, want, ok ? "ok" : "FAIL");
}

const float PI = 3.14159265358979f;
const float DEG = PI / 180.0f;
const SettleSettings SETTINGS = {70.0f * DEG, 64, 8};

// A map over x and y from -3 to 3 with cells of 0.05 m, filled from a function of the cell center.
const int N = 120;
const float CELL = 0.05f;
const float CORNER = -3.0f;

template <typename F>
std::vector<float> fill(F height) {
  std::vector<float> h(N * N);
  for (int iy = 0; iy < N; ++iy) {
    for (int ix = 0; ix < N; ++ix) {
      h[iy * N + ix] = height(CORNER + (ix + 0.5f) * CELL, CORNER + (iy + 0.5f) * CELL);
    }
  }
  return h;
}

SettleSummary settle_at(const std::vector<float>& h, const Robot& robot, float yaw,
                        const SettleSettings& settings = SETTINGS) {
  HeightMap map = {h.data(), N, N, CORNER, CORNER, CELL};
  Placement placement = {};
  placement.yaw = yaw;
  SettleSummary summary;
  settle_batch_cpu(map, robot, settings, &placement, &summary, 1);
  return summary;
}

// TEST 1: the description passes the host-side check and holds the documented numbers.
void test_description() {
  printf("helhest: the description\n");
  Robot robot = helhest();
  const char* problem = robot_problem(robot);
  if (problem != nullptr) {
    printf("  robot_problem: %s\n", problem);
  }
  check("robot_problem has no complaint", problem == nullptr);
  check("three wheels", robot.n_wheels == 3);
  // The measured Helhest Junior: wheel order left, right, rear
  check_close("wheel radius", robot.wheel_radius, 0.35f, 1e-6f);
  check_close("left wheel x", robot.wheels[0].x, 0.0f, 1e-6f);
  check_close("left wheel y", robot.wheels[0].y, 0.365f, 1e-6f);
  check_close("right wheel x", robot.wheels[1].x, 0.0f, 1e-6f);
  check_close("right wheel y", robot.wheels[1].y, -0.365f, 1e-6f);
  check_close("rear wheel x", robot.wheels[2].x, -0.75f, 1e-6f);
  check_close("rear wheel y", robot.wheels[2].y, 0.0f, 1e-6f);
  check_close("belly below the hubs", robot.belly.z, -0.11f, 1e-6f);
  check_close("roll_max [deg]", robot.limits.roll_max / DEG, 30.0f, 1e-3f);
  check_close("roll_min [deg]", robot.limits.roll_min / DEG, -30.0f, 1e-3f);
  check_close("pitch_min [deg], nose up", robot.limits.pitch_min / DEG, -40.0f, 1e-3f);
  check_close("pitch_max [deg], nose down", robot.limits.pitch_max / DEG, 25.0f, 1e-3f);
  // Sample points of the belly no further apart than a map cell of 0.05 m
  float dx = (robot.belly.x_max - robot.belly.x_min) / (robot.belly.nx - 1);
  float dy = (robot.belly.y_max - robot.belly.y_min) / (robot.belly.ny - 1);
  check("belly samples at most 0.05 m apart", dx <= 0.05f + 1e-6f && dy <= 0.05f + 1e-6f);
}

// TEST 2: level ground at height 0.3, at several headings.
void test_level_ground() {
  printf("helhest: level ground\n");
  Robot robot = helhest();
  std::vector<float> h = fill([](float, float) { return 0.3f; });
  for (float yaw : {0.0f, 0.7f, 2.0f, -2.6f}) {
    SettleSummary s = settle_at(h, robot, yaw);
    check("valid, in bounds and feasible", s.valid == 1 && s.in_bounds == 1 && s.feasible == 1);
    check_close("height: ground + wheel radius", s.z_min, 0.65f, 1e-4f);
    check_close("roll", s.roll_max, 0.0f, 1e-4f);
    check_close("pitch", s.pitch_min, 0.0f, 1e-4f);
    check_close("clearance", s.clearance, 0.24f, 1e-4f);
    check_close("three wheels cannot rock", s.rocking_gap, 0.0f, 1e-6f);
  }
}

// TEST 3: the tilt limits, on planes one degree inside and one degree outside each limit.
// The plane rises along x. Heading +x climbs it (nose up, negative pitch), heading -x descends.
// Heading +y puts the left side on the low side (negative roll), heading -y on the high side.
//
// This test runs 200 rounds. On a plane of slope angle s the pitch of a climbing robot closes in
// on its rest by a factor of only tan(s)^2 per round, from alternating sides: 0.66 at 39 degrees
// and 0.76 at 41. After 8 rounds a 41 degree plane still reads as 38.3 degrees. See "Known
// limits" in ROADMAP.md.
void test_tilt_limits() {
  const SettleSettings many_rounds = {SETTINGS.max_contact_angle, SETTINGS.n_side, 200};
  printf("helhest: tilt limits on planes\n");
  Robot robot = helhest();
  struct Case {
    const char* name;
    float yaw, slope_deg, want_roll_deg, want_pitch_deg;
    int want_feasible;
  };
  const Case cases[] = {
      {"climbing 39 deg", 0.0f, 39.0f, 0.0f, -39.0f, 1},
      {"climbing 41 deg", 0.0f, 41.0f, 0.0f, -41.0f, 0},
      {"descending 24 deg", PI, 24.0f, 0.0f, 24.0f, 1},
      {"descending 26 deg", PI, 26.0f, 0.0f, 26.0f, 0},
      {"left side down 29 deg", PI / 2, 29.0f, -29.0f, 0.0f, 1},
      {"left side down 31 deg", PI / 2, 31.0f, -31.0f, 0.0f, 0},
      {"left side up 29 deg", -PI / 2, 29.0f, 29.0f, 0.0f, 1},
      {"left side up 31 deg", -PI / 2, 31.0f, 31.0f, 0.0f, 0},
  };
  for (const Case& c : cases) {
    float slope = tanf(c.slope_deg * DEG);
    std::vector<float> h = fill([slope](float x, float) { return slope * x; });
    SettleSummary s = settle_at(h, robot, c.yaw, many_rounds);
    printf(" %s\n", c.name);
    check("valid", s.valid == 1);
    check("settled", s.last_step < 1e-4f);
    check_close("roll [deg]", s.roll_min / DEG, c.want_roll_deg, 0.05f);
    check_close("pitch [deg]", s.pitch_min / DEG, c.want_pitch_deg, 0.05f);
    check("clearance is not what decides", s.clearance > robot.limits.clearance_min + 0.05f);
    check(c.want_feasible ? "feasible" : "not feasible", s.feasible == c.want_feasible);
  }
}

// TEST 4: the clearance limit and the extent of the belly, with a block on level ground that no
// wheel touches. The body stays level, so the clearance is 0.24 m minus the height of the block
// when the block is under the belly, and 0.24 m when it is not.
void test_clearance() {
  printf("helhest: clearance over a block\n");
  Robot robot = helhest();
  const float level = 0.24f;  // wheel radius 0.35 - belly 0.11 below the hubs
  struct Case {
    const char* name;
    float x_lo, x_hi, y_lo, y_hi, height, want_clearance;
    int want_feasible;
  };
  const Case cases[] = {
      {"0.18 m block under the middle", -0.35f, -0.25f, -0.05f, 0.05f, 0.18f, level - 0.18f, 1},
      {"0.20 m block under the middle", -0.35f, -0.25f, -0.05f, 0.05f, 0.20f, level - 0.20f, 0},
      {"0.20 m block under the nose", 0.10f, 0.25f, -0.05f, 0.05f, 0.20f, level - 0.20f, 0},
      {"0.20 m block under the side edge", -0.25f, -0.15f, 0.20f, 0.30f, 0.20f, level - 0.20f, 0},
      {"0.20 m block under the tail corner", -0.85f, -0.75f, 0.15f, 0.25f, 0.20f, level - 0.20f, 0},
      {"0.20 m block ahead of the belly", 0.30f, 0.45f, -0.05f, 0.05f, 0.20f, level, 1},
  };
  for (const Case& c : cases) {
    std::vector<float> h = fill([&c](float x, float y) {
      return (x > c.x_lo && x < c.x_hi && y > c.y_lo && y < c.y_hi) ? c.height : 0.0f;
    });
    SettleSummary s = settle_at(h, robot, 0.0f);
    printf(" %s\n", c.name);
    check("valid", s.valid == 1);
    check_close("the body stays level: pitch", s.pitch_min, 0.0f, 1e-4f);
    check_close("the body stays level: roll", s.roll_max, 0.0f, 1e-4f);
    check_close("clearance", s.clearance, c.want_clearance, 1e-4f);
    check(c.want_feasible ? "feasible" : "not feasible", s.feasible == c.want_feasible);
  }
}

int main() {
  test_description();
  test_level_ground();
  test_tilt_limits();
  test_clearance();

  if (failures == 0) {
    printf("test_robots: all checks passed\n");
    return 0;
  }
  printf("test_robots: %d check(s) FAILED\n", failures);
  return 1;  // a non-zero exit code is how ctest sees a failure
}
