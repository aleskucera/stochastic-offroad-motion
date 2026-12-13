// Tests for robot_problem and settings_problem, the host-side checks of the settle's inputs.
//
// Each test starts from an input that is fine, breaks one thing, and expects a complaint about
// that thing. The complaint is matched by a word of its sentence, so that a check which fires
// for the wrong reason does not pass.

#include <cmath>
#include <cstdio>
#include <cstring>

#include "settle/settle_check.hpp"
#include "test_helpers.hpp"

using namespace som;

int failures = 0;

// `want` is a word the complaint must contain, or nullptr if there must be no complaint.
void check_problem(const char* name, const char* got, const char* want) {
  bool ok = want == nullptr ? got == nullptr : (got != nullptr && strstr(got, want) != nullptr);
  if (!ok) {
    ++failures;
  }
  printf("  %-40s %s  %s\n", name, got == nullptr ? "(no complaint)" : got, ok ? "ok" : "FAIL");
}

const Limits GOOD_LIMITS = {-0.4f, 0.5f, -0.6f, 0.5f, 0.05f};
const SettleSettings GOOD_SETTINGS = {70.0f * PI / 180.0f, 16, 6, 1};

Robot good_robot() { return with_limits(with_belly(TAROS, TAROS_BELLY), GOOD_LIMITS); }

// TEST 1: inputs that are fine.
void test_fine() {
  printf("check: inputs that are fine\n");
  check_problem("Taros with belly and limits", robot_problem(good_robot()), nullptr);
  check_problem("Helhest", robot_problem(with_limits(HELHEST, GOOD_LIMITS)), nullptr);
  check_problem("six wheels", robot_problem(with_limits(SIX, GOOD_LIMITS)), nullptr);
  check_problem("no belly", robot_problem(with_limits(TAROS, GOOD_LIMITS)), nullptr);
  check_problem("settings", settings_problem(GOOD_SETTINGS), nullptr);

  // The edges of what is allowed
  SettleSettings settings = GOOD_SETTINGS;
  settings.max_contact_angle = PI / 2;
  settings.n_side = 1;
  settings.n_rounds = 1;
  settings.n_across = 1;
  check_problem("smallest counts, a quarter turn", settings_problem(settings), nullptr);
  settings.n_across = 5;
  check_problem("five lines across the tread", settings_problem(settings), nullptr);
  Robot robot = good_robot();
  robot.wheel_width = 0.0f;
  check_problem("a thin wheel", robot_problem(robot), nullptr);
  robot.wheel_width = 0.3f;
  check_problem("a wide wheel", robot_problem(robot), nullptr);
  robot.bellies[0].nx = 2;
  robot.bellies[0].ny = 2;
  check_problem("the smallest belly grid", robot_problem(robot), nullptr);
  robot.limits.clearance_min = -0.02f;  // a robot that may drag its belly a little
  check_problem("a negative clearance limit", robot_problem(robot), nullptr);
}

// TEST 2: the wheels.
void test_wheels() {
  printf("check: wheels\n");
  Robot robot = good_robot();
  robot.n_wheels = 2;
  check_problem("two wheels", robot_problem(robot), "n_wheels");
  robot = good_robot();
  robot.wheel_width = -0.1f;
  check_problem("a negative wheel width", robot_problem(robot), "wheel_width");
  robot.wheel_width = NAN;
  check_problem("a wheel width that is not a number", robot_problem(robot), "wheel_width");
  robot.wheel_width = INFINITY;
  check_problem("an infinite wheel width", robot_problem(robot), "wheel_width");
  robot = good_robot();
  robot.n_wheels = MAX_WHEELS + 1;
  check_problem("one wheel too many", robot_problem(robot), "n_wheels");
  robot.n_wheels = 0;
  check_problem("no wheels", robot_problem(robot), "n_wheels");

  robot = good_robot();
  robot.wheel_radius = 0.0f;
  check_problem("radius zero", robot_problem(robot), "wheel_radius");
  robot.wheel_radius = -0.39f;
  check_problem("radius negative", robot_problem(robot), "wheel_radius");
  robot.wheel_radius = NAN;
  check_problem("radius not a number", robot_problem(robot), "wheel_radius");
  robot.wheel_radius = INFINITY;
  check_problem("radius infinite", robot_problem(robot), "wheel_radius");

  robot = good_robot();
  robot.wheels[2].y = NAN;
  check_problem("a wheel position not a number", robot_problem(robot), "wheel position");

  // Every wheel on the line y = 0
  robot = good_robot();
  for (int i = 0; i < robot.n_wheels; ++i) {
    robot.wheels[i] = {1.0f - i, 0.0f};
  }
  check_problem("four wheels in one row", robot_problem(robot), "one line");

  // Three in a row and one beside it: one usable triple is enough. The wheel beside is the
  // first one, so the last triple looked at is the one in a row.
  robot.wheels[0] = {0.0f, 1.0f};
  check_problem("three in a row and one beside", robot_problem(robot), nullptr);

  // A wheel past n_wheels is not looked at
  robot = with_limits(HELHEST, GOOD_LIMITS);
  robot.wheels[5] = {NAN, NAN};
  check_problem("garbage in an unused wheel slot", robot_problem(robot), nullptr);
}

// TEST 3: the belly.
void test_belly() {
  printf("check: belly\n");
  Robot robot = good_robot();
  robot.bellies[0].nx = 1;
  check_problem("one sample along x", robot_problem(robot), "belly.nx");
  robot = good_robot();
  robot.bellies[0].ny = 0;
  check_problem("samples along x only", robot_problem(robot), "belly.nx");
  robot = good_robot();
  robot.bellies[0].nx = -3;
  check_problem("a negative sample count", robot_problem(robot), "belly.nx");

  robot = good_robot();
  robot.bellies[0].x_min = robot.bellies[0].x_max;
  check_problem("no length", robot_problem(robot), "x_min < x_max");
  robot = good_robot();
  robot.bellies[0].y_min = 0.5f;
  robot.bellies[0].y_max = -0.5f;
  check_problem("left and right swapped", robot_problem(robot), "y_min < y_max");
  robot = good_robot();
  robot.bellies[0].z = NAN;
  check_problem("height not a number", robot_problem(robot), "belly dimension");
  robot = good_robot();
  robot.bellies[0].x_max = INFINITY;
  check_problem("infinite length", robot_problem(robot), "belly dimension");

  // Every rectangle is checked, and an unused one may come before a used one
  robot = good_robot();
  robot.bellies[1] = TAROS_BELLY;
  check_problem("two rectangles", robot_problem(robot), nullptr);
  robot.bellies[1].ny = 1;
  check_problem("one sample along y in the second rectangle", robot_problem(robot), "belly.nx");
  robot = good_robot();
  robot.bellies[MAX_BELLIES - 1] = TAROS_BELLY;
  robot.bellies[MAX_BELLIES - 1].z = NAN;
  check_problem("height of the last rectangle not a number", robot_problem(robot),
                "belly dimension");
  robot = with_limits(TAROS, GOOD_LIMITS);
  robot.bellies[MAX_BELLIES - 1] = TAROS_BELLY;
  check_problem("only the last rectangle used", robot_problem(robot), nullptr);
}

// TEST 4: the limits.
void test_limits() {
  printf("check: limits\n");
  check_problem("limits left out (all zero)", robot_problem(with_belly(TAROS, TAROS_BELLY)),
                "left out");

  Robot robot = good_robot();
  robot.limits.roll_min = 0.4f;  // the sign forgotten
  check_problem("roll_min positive", robot_problem(robot), "roll_min");
  robot = good_robot();
  robot.limits.roll_max = 0.0f;
  check_problem("roll_max zero", robot_problem(robot), "roll_max");
  robot = good_robot();
  robot.limits.pitch_min = 0.6f;  // nose-up is negative
  check_problem("pitch_min positive", robot_problem(robot), "pitch_min");
  robot = good_robot();
  robot.limits.pitch_max = -0.1f;
  check_problem("pitch_max negative", robot_problem(robot), "pitch_max");

  robot = good_robot();
  robot.limits.roll_max = 30.0f;  // degrees by mistake
  check_problem("a limit in degrees", robot_problem(robot), "radians");
  robot = good_robot();
  robot.limits.pitch_min = -INFINITY;
  check_problem("an infinite limit", robot_problem(robot), "radians");
  robot = good_robot();
  robot.limits.roll_min = NAN;
  check_problem("roll_min not a number", robot_problem(robot), "roll_min");
  robot = good_robot();
  robot.limits.clearance_min = NAN;
  check_problem("clearance_min not a number", robot_problem(robot), "clearance_min");
}

// TEST 5: the settings.
void test_settings() {
  printf("check: settings\n");
  SettleSettings settings = GOOD_SETTINGS;
  settings.max_contact_angle = 0.0f;
  check_problem("contact angle zero", settings_problem(settings), "max_contact_angle");
  settings.max_contact_angle = 70.0f;  // degrees by mistake
  check_problem("contact angle in degrees", settings_problem(settings), "max_contact_angle");
  settings.max_contact_angle = NAN;
  check_problem("contact angle not a number", settings_problem(settings), "max_contact_angle");

  settings = GOOD_SETTINGS;
  settings.n_side = 0;
  check_problem("no rim samples beside the bottom", settings_problem(settings), "n_side");
  settings = GOOD_SETTINGS;
  settings.n_rounds = 0;
  check_problem("no rounds", settings_problem(settings), "n_rounds");
  settings.n_rounds = -1;
  check_problem("negative rounds", settings_problem(settings), "n_rounds");
  settings = GOOD_SETTINGS;
  settings.n_across = 0;
  check_problem("no lines across the tread", settings_problem(settings), "n_across");
  settings.n_across = -2;
  check_problem("a negative number of lines", settings_problem(settings), "n_across");
}

int main() {
  test_fine();
  test_wheels();
  test_belly();
  test_limits();
  test_settings();

  if (failures == 0) {
    printf("test_settle_check: all checks passed\n");
    return 0;
  }
  printf("test_settle_check: %d check(s) FAILED\n", failures);
  return 1;  // a non-zero exit code is how ctest sees a failure
}
