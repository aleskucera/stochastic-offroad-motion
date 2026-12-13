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
#include <initializer_list>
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
const SettleSettings SETTINGS = {70.0f * DEG, 64, 6, 1};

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

SettleSummary settle_at(const std::vector<float>& h, const Robot& robot, float yaw) {
  HeightMap map = {h.data(), N, N, CORNER, CORNER, CELL};
  Placement placement = {};
  placement.yaw = yaw;
  SettleSummary summary;
  settle_batch_cpu(map, robot, SETTINGS, &placement, &summary, 1);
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
  // The box, the left rail, the right rail; the last rectangle unused
  const Belly want_bellies[3] = {{-0.41f, 0.20f, -0.30f, 0.30f, -0.11f, 14, 13},
                                 {-0.85f, -0.41f, 0.08f, 0.22f, -0.11f, 10, 4},
                                 {-0.85f, -0.41f, -0.22f, -0.08f, -0.11f, 10, 4}};
  for (int i = 0; i < 3; ++i) {
    const Belly& got = robot.bellies[i];
    const Belly& b = want_bellies[i];
    char name[64];
    snprintf(name, sizeof name, "belly %d, rear edge", i);
    check_close(name, got.x_min, b.x_min, 1e-6f);
    snprintf(name, sizeof name, "belly %d, front edge", i);
    check_close(name, got.x_max, b.x_max, 1e-6f);
    snprintf(name, sizeof name, "belly %d, right edge", i);
    check_close(name, got.y_min, b.y_min, 1e-6f);
    snprintf(name, sizeof name, "belly %d, left edge", i);
    check_close(name, got.y_max, b.y_max, 1e-6f);
    snprintf(name, sizeof name, "belly %d, below the hubs", i);
    check_close(name, got.z, b.z, 1e-6f);
    // Sample points no further apart than a map cell of 0.05 m
    snprintf(name, sizeof name, "belly %d, samples at most 0.05 m apart", i);
    check(name, (got.x_max - got.x_min) / (got.nx - 1) <= 0.05f + 1e-6f &&
                    (got.y_max - got.y_min) / (got.ny - 1) <= 0.05f + 1e-6f);
  }
  check("no further belly rectangle", robot.bellies[3].nx == 0 && robot.bellies[3].ny == 0);
  // No rectangle may lie over the rear wheel, or the ground the wheel stands on would hit it.
  // The rails are beside it; the box ends where the wheel passes below the belly's height.
  const float half_width = 0.5f * robot.wheel_width;
  check("left rail beside the rear wheel", robot.bellies[1].y_min > half_width);
  check("right rail beside the rear wheel", robot.bellies[2].y_max < -half_width);
  const float r = robot.wheel_radius, depth = robot.bellies[0].z;
  check("box ahead of the rear wheel at the belly's height",
        robot.bellies[0].x_min > robot.wheels[2].x + sqrtf(r * r - depth * depth));
  check_close("roll_max [deg]", robot.limits.roll_max / DEG, 30.0f, 1e-3f);
  check_close("roll_min [deg]", robot.limits.roll_min / DEG, -30.0f, 1e-3f);
  check_close("pitch_min [deg], nose up", robot.limits.pitch_min / DEG, -40.0f, 1e-3f);
  check_close("pitch_max [deg], nose down", robot.limits.pitch_max / DEG, 25.0f, 1e-3f);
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
void test_tilt_limits() {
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
    SettleSummary s = settle_at(h, robot, c.yaw);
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
      {"0.20 m block under a tail rail", -0.85f, -0.75f, 0.15f, 0.25f, 0.20f, level - 0.20f, 0},
      // Beside the rails the frame has nothing, and the belly claims nothing
      {"0.20 m block beside the tail", -0.75f, -0.65f, 0.25f, 0.35f, 0.20f, level, 1},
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

// ---------------------------------------------------------------------------------------------
// Pyros
// ---------------------------------------------------------------------------------------------

// TEST 5: the description passes the host-side check and holds the documented numbers.
void test_pyros_description() {
  printf("pyros: the description\n");
  Robot robot = pyros();
  const char* problem = robot_problem(robot);
  if (problem != nullptr) {
    printf("  robot_problem: %s\n", problem);
  }
  check("robot_problem finds nothing", problem == nullptr);
  check("four wheels", robot.n_wheels == 4);
  check_close("wheel radius", robot.wheel_radius, 0.33f, 1e-6f);
  check_close("wheel width", robot.wheel_width, 0.23f, 1e-6f);
  // Wheel order: front left, front right, rear left, rear right
  const float want[4][2] = {
      {0.7685f, 0.635f}, {0.7685f, -0.635f}, {-0.7685f, 0.635f}, {-0.7685f, -0.635f}};
  for (int i = 0; i < 4; ++i) {
    char name[64];
    snprintf(name, sizeof name, "wheel %d, x", i);
    check_close(name, robot.wheels[i].x, want[i][0], 1e-6f);
    snprintf(name, sizeof name, "wheel %d, y", i);
    check_close(name, robot.wheels[i].y, want[i][1], 1e-6f);
  }
  check_close("wheelbase", robot.wheels[0].x - robot.wheels[2].x, 1.537f, 1e-6f);
  check_close("track", robot.wheels[0].y - robot.wheels[1].y, 1.27f, 1e-6f);
  // The strip, the outer end of the left pod, the outer end of the right pod; the last unused
  const Belly want_bellies[3] = {{-1.11f, 1.23f, -0.51f, 0.51f, -0.17f, 48, 22},
                                 {-0.43f, 0.43f, 0.56f, 0.725f, -0.16f, 19, 5},
                                 {-0.43f, 0.43f, -0.725f, -0.56f, -0.16f, 19, 5}};
  for (int i = 0; i < 3; ++i) {
    const Belly& got = robot.bellies[i];
    const Belly& b = want_bellies[i];
    char name[64];
    snprintf(name, sizeof name, "belly %d, rear edge", i);
    check_close(name, got.x_min, b.x_min, 1e-6f);
    snprintf(name, sizeof name, "belly %d, front edge", i);
    check_close(name, got.x_max, b.x_max, 1e-6f);
    snprintf(name, sizeof name, "belly %d, right edge", i);
    check_close(name, got.y_min, b.y_min, 1e-6f);
    snprintf(name, sizeof name, "belly %d, left edge", i);
    check_close(name, got.y_max, b.y_max, 1e-6f);
    snprintf(name, sizeof name, "belly %d, height", i);
    check_close(name, got.z, b.z, 1e-6f);
    // The belly samples must not be further apart than a cell of 0.05 m
    snprintf(name, sizeof name, "belly %d, samples at most 0.05 m apart", i);
    check(name, (got.x_max - got.x_min) / (got.nx - 1) <= 0.05f + 1e-6f &&
                    (got.y_max - got.y_min) / (got.ny - 1) <= 0.05f + 1e-6f);
  }
  check("no further belly rectangle", robot.bellies[3].nx == 0 && robot.bellies[3].ny == 0);
  // No rectangle may lie under a wheel, or the ground the wheel stands on would hit it: the
  // strip stays inside the wheels' inner faces, the pod ends between the front and rear wheels
  check("strip inside the wheels' inner faces",
        robot.bellies[0].y_max < robot.wheels[0].y - 0.5f * robot.wheel_width);
  for (int i = 1; i < 3; ++i) {
    check("pod end behind the front wheels",
          robot.bellies[i].x_max < robot.wheels[0].x - robot.wheel_radius);
    check("pod end ahead of the rear wheels",
          robot.bellies[i].x_min > robot.wheels[2].x + robot.wheel_radius);
  }
  // No ground is sampled twice: the pod ends start outside the strip, no more than one sample
  // spacing away, so that there is no hole either
  check("left pod end outside the strip", robot.bellies[1].y_min > robot.bellies[0].y_max);
  check("right pod end outside the strip", robot.bellies[2].y_max < robot.bellies[0].y_min);
  check("no hole between the strip and the left pod end",
        robot.bellies[1].y_min - robot.bellies[0].y_max <= 0.05f + 1e-6f);
  check("no hole between the strip and the right pod end",
        robot.bellies[0].y_min - robot.bellies[2].y_max <= 0.05f + 1e-6f);
}

// TEST 6: on level ground the body is level, one wheel radius up, the belly 0.16 above it.
void test_pyros_level_ground() {
  printf("pyros: level ground\n");
  Robot robot = pyros();
  std::vector<float> h = fill([](float, float) { return 0.4f; });
  for (float yaw : {0.0f, 1.1f, -2.6f}) {
    SettleSummary s = settle_at(h, robot, yaw);
    check("valid, in bounds, feasible", s.valid && s.in_bounds && s.feasible);
    check_close("height", s.z_min, 0.4f + 0.33f, 1e-5f);
    check_close("height, both rests", s.z_max, 0.4f + 0.33f, 1e-5f);
    check_close("roll", fmaxf(fabsf(s.roll_min), fabsf(s.roll_max)), 0.0f, 1e-5f);
    check_close("pitch", fmaxf(fabsf(s.pitch_min), fabsf(s.pitch_max)), 0.0f, 1e-5f);
    check_close("clearance", s.clearance, 0.16f, 1e-5f);
    check_close("four wheels on a plane do not rock", s.rocking_gap, 0.0f, 1e-5f);
  }
}

// TEST 7: the tilt limits, from both sides. On a plane all four wheels stand equally high above
// it, so a robot heading up it is pitched by the slope angle and one across it is rolled by it.
void test_pyros_tilt_limits() {
  printf("pyros: tilt limits on a plane\n");
  Robot robot = pyros();
  // The clearance must not decide here: on a plane the belly is parallel to the ground
  struct Case {
    const char* name;
    float yaw;    // heading on a plane that rises along +x
    float limit;  // [deg] the limit that this heading meets
  };
  const Case cases[] = {
      {"nose up (heading up the plane)", 0.0f, 30.0f},
      {"nose down (heading down the plane)", PI, 30.0f},
      {"left side up", -PI / 2, 30.0f},
      {"right side up", PI / 2, 30.0f},
  };
  for (const Case& c : cases) {
    for (float off : {-1.0f, 1.0f}) {
      const float slope_deg = c.limit + off;
      const float slope = tanf(slope_deg * DEG);
      std::vector<float> h = fill([slope](float x, float) { return slope * x; });
      SettleSummary s = settle_at(h, robot, c.yaw);
      char name[96];
      snprintf(name, sizeof name, "%s, %.0f deg: settled", c.name, slope_deg);
      check(name, s.valid && s.last_step < 1e-4f);
      const float tilt = fmaxf(fmaxf(fabsf(s.roll_min), fabsf(s.roll_max)),
                               fmaxf(fabsf(s.pitch_min), fabsf(s.pitch_max)));
      snprintf(name, sizeof name, "%s, %.0f deg: tilt", c.name, slope_deg);
      check_close(name, tilt / DEG, slope_deg, 0.01f);
      snprintf(name, sizeof name, "%s, %.0f deg: %s", c.name, slope_deg,
               off < 0 ? "feasible" : "not feasible");
      check(name, (s.feasible != 0) == (off < 0));
    }
  }
}

// TEST 8: a block under the body, away from the wheels. The wheels reach from x = 0.44 to 1.10
// ahead and behind, and their inner faces are 0.52 to the side, so a block within 0.2 of the
// center touches no wheel: the pose stays, and the clearance drops by the block's height.
void test_pyros_clearance() {
  printf("pyros: a block under the body\n");
  Robot robot = pyros();
  auto block = [](float cx, float cy, float half, float height) {
    return fill([=](float x, float y) {
      return fabsf(x - cx) < half && fabsf(y - cy) < half ? height : 0.0f;
    });
  };
  for (float height : {0.05f, 0.10f, 0.12f}) {
    SettleSummary s = settle_at(block(0.0f, 0.0f, 0.2f, height), robot, 0.0f);
    char name[96];
    snprintf(name, sizeof name, "block of %.2f under the middle: height unchanged", height);
    check_close(name, s.z_min, 0.33f, 1e-5f);
    snprintf(name, sizeof name, "block of %.2f under the middle: clearance", height);
    check_close(name, s.clearance, 0.16f - height, 1e-5f);
    // clearance_min is 0.05: 0.11 and 0.06 are enough, 0.04 is not
    snprintf(name, sizeof name, "block of %.2f under the middle: %s", height,
             height < 0.11f ? "feasible" : "not feasible");
    check(name, (s.feasible != 0) == (height < 0.11f));
  }
  // Under the front plate, ahead of the front wheels and between them
  SettleSummary front = settle_at(block(1.2f, 0.0f, 0.1f, 0.10f), robot, 0.0f);
  check_close("block of 0.10 under the front plate: clearance", front.clearance, 0.06f, 1e-5f);
  // Ahead of the belly: nothing
  SettleSummary ahead = settle_at(block(1.5f, 0.0f, 0.1f, 0.10f), robot, 0.0f);
  check_close("block of 0.10 ahead of the robot: clearance", ahead.clearance, 0.16f, 1e-5f);

  // Under a side pod, between the wheels of one side. The first block is under the inner part
  // of the pod, which the widened strip holds, 0.16 above flat ground. The second is under the
  // outer end, in line with the wheels, which has its own rectangle at 0.17.
  SettleSummary pod = settle_at(block(0.0f, 0.45f, 0.07f, 0.10f), robot, 0.0f);
  check_close("block of 0.10 under the inner part of a pod: clearance", pod.clearance, 0.06f,
              1e-5f);
  SettleSummary outer = settle_at(block(0.0f, -0.65f, 0.07f, 0.10f), robot, 0.0f);
  check_close("block of 0.10 under the outer part of a pod: clearance", outer.clearance, 0.07f,
              1e-5f);
  check("block of 0.10 under the outer part of a pod: feasible", outer.feasible != 0);
  SettleSummary high = settle_at(block(0.0f, -0.65f, 0.07f, 0.13f), robot, 0.0f);
  check("block of 0.13 under the outer part of a pod: not feasible", high.feasible == 0);
  // Beside the pod: nothing
  SettleSummary beside = settle_at(block(0.0f, 0.85f, 0.07f, 0.10f), robot, 0.0f);
  check_close("block of 0.10 beside a pod: clearance", beside.clearance, 0.16f, 1e-5f);
  // In a wheel arch, inside the wheel and ahead of the pod: the strip reaches to the wheels, so
  // the block is seen, although the body is higher there. The block is two rows of cells, at
  // y = 0.375 and 0.425, so that the map's interpolation does not reach the wheel's face at 0.52.
  SettleSummary arch = settle_at(block(0.77f, 0.40f, 0.045f, 0.10f), robot, 0.0f);
  check_close("block of 0.10 in a wheel arch: height unchanged", arch.z_min, 0.33f, 1e-5f);
  check_close("block of 0.10 in a wheel arch: clearance", arch.clearance, 0.06f, 1e-5f);
  // The corner ahead of a front wheel is the one part of the footprint that is left out
  SettleSummary corner = settle_at(block(1.20f, 0.65f, 0.045f, 0.10f), robot, 0.0f);
  check_close("block of 0.10 ahead of a front wheel: height unchanged", corner.z_min, 0.33f, 1e-5f);
  check_close("block of 0.10 ahead of a front wheel: clearance", corner.clearance, 0.16f, 1e-5f);
}

int main() {
  test_description();
  test_level_ground();
  test_tilt_limits();
  test_clearance();
  test_pyros_description();
  test_pyros_level_ground();
  test_pyros_tilt_limits();
  test_pyros_clearance();

  if (failures == 0) {
    printf("test_robots: all checks passed\n");
    return 0;
  }
  printf("test_robots: %d check(s) FAILED\n", failures);
  return 1;  // a non-zero exit code is how ctest sees a failure
}
