// Tests for wheel_contact. Every expected value comes from geometry, not from another
// implementation: a wheel on flat ground, a wheel on a plane (where the resting height has a
// closed form), a symmetry of the sample set, the reach of the samples at the map edge, and the
// width of the wheel (a plane sloping across it, a ridge beside it).
//
// Runs on the CPU: wheel_contact is __host__ __device__, so the same code runs in a kernel.

#include <cmath>
#include <cstdio>
#include <initializer_list>

#include "robot/wheel.cuh"

using namespace som;

const float PI = 3.14159265358979f;

// Not square and not at the world origin, so a swapped axis or a forgotten x_min shows up.
// The map covers x from -1 to 5 and y from 2 to 6.
const int NX = 120;
const int NY = 80;
const float CELL = 0.05f;   // [m]
const float X_MIN = -1.0f;  // [m]
const float Y_MIN = 2.0f;   // [m]

const float RADIUS = 0.3f;                            // [m]
const float MAX_CONTACT_ANGLE = 70.0f * PI / 180.0f;  // [rad]

const float TOLERANCE = 1e-5f;  // [m] and [rad]

int failures = 0;
float heights[NX * NY];
const HeightMap map = {heights, NX, NY, X_MIN, Y_MIN, CELL};

// World position of the center of cell (ix, iy): where that cell's height sits.
float center_x(int ix) { return X_MIN + (ix + 0.5f) * CELL; }
float center_y(int iy) { return Y_MIN + (iy + 0.5f) * CELL; }

// Fills the map with the plane z = a*x + b*y + c.
void fill_plane(float a, float b, float c) {
  for (int iy = 0; iy < NY; ++iy) {
    for (int ix = 0; ix < NX; ++ix) {
      heights[iy * NX + ix] = a * center_x(ix) + b * center_y(iy) + c;
    }
  }
}

void check(const char* name, WheelContact got, float want_height, float want_angle,
           float angle_tolerance, bool want_in_bounds) {
  bool ok = fabsf(got.center_height - want_height) < TOLERANCE &&
            fabsf(got.contact_angle - want_angle) < angle_tolerance &&
            got.in_bounds == want_in_bounds;
  if (!ok) {
    ++failures;
  }
  printf(
      "  %-30s height %9.6f (want %9.6f)  angle %8.5f (want %8.5f)  in_bounds %d (want %d)  %s\n",
      name, got.center_height, want_height, got.contact_angle, want_angle, got.in_bounds,
      want_in_bounds, ok ? "ok" : "FAIL");
}

// TEST 1: flat ground at height c.
// The wheel touches at its bottom, so its center is one radius above the ground, whatever the
// heading. One map is below zero: a maximum that wrongly starts from 0 would return 0 there.
void test_flat() {
  printf("flat ground\n");
  const float x = 1.23f;
  const float y = 4.56f;

  fill_plane(0.0f, 0.0f, 0.4f);
  check("heading +x", wheel_contact(map, x, y, 0.0f, RADIUS, 0.0f, MAX_CONTACT_ANGLE, 8, 1),
        0.4f + RADIUS, 0.0f, TOLERANCE, true);
  check("heading +y", wheel_contact(map, x, y, PI / 2, RADIUS, 0.0f, MAX_CONTACT_ANGLE, 8, 1),
        0.4f + RADIUS, 0.0f, TOLERANCE, true);
  check("arbitrary heading", wheel_contact(map, x, y, -2.5f, RADIUS, 0.0f, MAX_CONTACT_ANGLE, 8, 1),
        0.4f + RADIUS, 0.0f, TOLERANCE, true);

  fill_plane(0.0f, 0.0f, -2.0f);
  check("ground below zero", wheel_contact(map, x, y, 0.7f, RADIUS, 0.0f, MAX_CONTACT_ANGLE, 8, 1),
        -2.0f + RADIUS, 0.0f, TOLERANCE, true);
}

// The geometry behind tests 2 and 3. On the plane z = a*x + b*y + c, a wheel heading along yaw
// sees the slope g = a*cos(yaw) + b*sin(yaw) under itself. The rim point at angle theta would
// touch the plane when the center is at
//
//   h0 + g * r * sin(theta) + r * cos(theta)  =  h0 + r * sqrt(1 + g^2) * cos(theta - atan(g))
//
// where h0 is the plane height under the center. This is largest at theta = atan(g): the wheel
// touches a slope ahead of its center, and rests at h0 + r * sqrt(1 + g^2).
const float PLANE_A = 0.3f;   // slope along x; different from B so the axes cannot be confused
const float PLANE_B = -0.2f;  // slope along y
const float PLANE_C = 1.0f;

float slope_along(float yaw) { return PLANE_A * cosf(yaw) + PLANE_B * sinf(yaw); }

// TEST 2: a plane, with so many samples that one of them is practically at the true contact.
// The height must equal the closed form. The contact angle is only checked loosely: near the
// maximum the candidates differ by less than float rounding, so the winner may be a neighbor.
void test_plane_many_samples() {
  printf("plane, many samples\n");
  fill_plane(PLANE_A, PLANE_B, PLANE_C);
  const float x = 1.23f;
  const float y = 4.56f;
  const float h0 = PLANE_A * x + PLANE_B * y + PLANE_C;
  const int n_side = 512;
  const float angle_tolerance = 0.01f;  // [rad]

  auto check_heading = [&](const char* name, float yaw) {
    float g = slope_along(yaw);
    check(name, wheel_contact(map, x, y, yaw, RADIUS, 0.0f, MAX_CONTACT_ANGLE, n_side, 1),
          h0 + RADIUS * sqrtf(1.0f + g * g), atanf(g), angle_tolerance, true);
  };

  check_heading("heading +x (uphill)", 0.0f);
  check_heading("heading -x (downhill)", PI);
  check_heading("heading +y", PI / 2);
  check_heading("heading -y", -PI / 2);
  check_heading("arbitrary heading", 0.6f);
  // Along the contour line the wheel sees no slope: g = 0 when tan(yaw) = -a / b
  check_heading("heading along the contour", atanf(-PLANE_A / PLANE_B));
}

// TEST 3: a plane, with few samples.
// No sample sits at the true contact, so the wheel comes out too low, and by a known amount.
// The winner is the sample nearest to atan(g); with delta the distance between the two, the
// formula above gives h0 + r * sqrt(1 + g^2) * cos(delta). This checks WHERE the samples are,
// which test 2 cannot see.
void test_plane_few_samples() {
  printf("plane, few samples\n");
  fill_plane(PLANE_A, PLANE_B, PLANE_C);
  const float x = 1.23f;
  const float y = 4.56f;
  const float h0 = PLANE_A * x + PLANE_B * y + PLANE_C;

  auto check_at = [&](const char* name, float yaw, int n_side) {
    float g = slope_along(yaw);
    float step = MAX_CONTACT_ANGLE / n_side;
    float nearest = roundf(atanf(g) / step) * step;
    float delta = nearest - atanf(g);
    check(name, wheel_contact(map, x, y, yaw, RADIUS, 0.0f, MAX_CONTACT_ANGLE, n_side, 1),
          h0 + RADIUS * sqrtf(1.0f + g * g) * cosf(delta), nearest, TOLERANCE, true);
  };

  check_at("heading +x, n_side 1", 0.0f, 1);
  check_at("heading +x, n_side 3", 0.0f, 3);
  check_at("heading +x, n_side 5", 0.0f, 5);
  check_at("heading +x, n_side 9", 0.0f, 9);
  check_at("heading +x, n_side 20", 0.0f, 20);
  check_at("heading +y, n_side 3", PI / 2, 3);
  check_at("heading +y, n_side 5", PI / 2, 5);
  check_at("heading +y, n_side 9", PI / 2, 9);
  check_at("heading +y, n_side 20", PI / 2, 20);
}

// TEST 4: turning the wheel by half a turn, on uneven ground.
// The samples are symmetric about the bottom of the wheel, so the reversed wheel reads the same
// terrain points. It must rest at the same height, touching at the mirrored rim angle.
void test_reversed_heading() {
  printf("reversed heading on uneven ground\n");
  for (int iy = 0; iy < NY; ++iy) {
    for (int ix = 0; ix < NX; ++ix) {
      float cx = center_x(ix);
      float cy = center_y(iy);
      heights[iy * NX + ix] =
          0.2f * sinf(1.3f * cx) + 0.15f * cosf(2.1f * cy) + 0.1f * sinf(0.9f * cx + 1.7f * cy);
    }
  }

  auto check_at = [&](const char* name, float x, float y, float yaw) {
    WheelContact forward = wheel_contact(map, x, y, yaw, RADIUS, 0.0f, MAX_CONTACT_ANGLE, 8, 1);
    WheelContact reversed =
        wheel_contact(map, x, y, yaw + PI, RADIUS, 0.0f, MAX_CONTACT_ANGLE, 8, 1);
    check(name, reversed, forward.center_height, -forward.contact_angle, TOLERANCE, true);
  };

  check_at("point 1", 0.4f, 3.1f, 0.0f);
  check_at("point 2", 2.7f, 4.9f, 1.1f);
  check_at("point 3", 3.9f, 2.8f, -0.8f);
  check_at("point 4", 1.6f, 5.2f, 2.6f);
}

// TEST 5: the in_bounds flag at the map edge, on flat ground.
// The outermost samples are r * sin(max_contact_angle) ahead of and behind the center, so the
// flag must flip when the center comes closer to an edge than that. A thin disc reaches nothing
// sideways. The height stays c + r throughout, because outside the map the edge height is held.
void test_in_bounds() {
  printf("in_bounds at the map edge\n");
  const float c = 0.4f;
  fill_plane(0.0f, 0.0f, c);
  const float x_max = X_MIN + NX * CELL;
  const float reach = RADIUS * sinf(MAX_CONTACT_ANGLE);  // about 0.28 m
  const float margin = 0.01f;                            // [m]
  const float y_mid = 4.0f;

  auto check_at = [&](const char* name, float x, float y, float yaw, bool want_in_bounds) {
    check(name, wheel_contact(map, x, y, yaw, RADIUS, 0.0f, MAX_CONTACT_ANGLE, 8, 1), c + RADIUS,
          0.0f, TOLERANCE, want_in_bounds);
  };

  check_at("middle of the map", 2.0f, y_mid, 0.0f, true);
  check_at("rear sample just inside", X_MIN + reach + margin, y_mid, 0.0f, true);
  check_at("rear sample just outside", X_MIN + reach - margin, y_mid, 0.0f, false);
  check_at("front sample just inside", x_max - reach - margin, y_mid, 0.0f, true);
  check_at("front sample just outside", x_max - reach + margin, y_mid, 0.0f, false);
  check_at("beside the edge, along it", 2.0f, Y_MIN + margin, 0.0f, true);
  check_at("beside the edge, facing it", 2.0f, Y_MIN + margin, PI / 2, false);
  check_at("center outside the map", X_MIN - 1.0f, y_mid, 0.0f, false);
}

// ---------------------------------------------------------------------------------------------
// The width of the wheel
// ---------------------------------------------------------------------------------------------

const float WIDTH = 0.10f;  // [m]

// TEST 6: a wide wheel on a plane.
// Each line of rim samples is the centerline moved sideways, and on a plane moving sideways by d
// changes every height by d times the slope across the wheel. So the line on the higher edge
// wins, and the wheel sits half its width times that slope higher than a thin disc with the same
// samples, with the same contact angle. The slope across is measured over the ground, because
// the wheel is upright.
void test_width_on_a_plane() {
  printf("width: a plane sloping across the wheel\n");
  const float a = 0.30f;
  const float b = -0.18f;
  fill_plane(a, b, 0.7f);
  const float x = 2.1f;
  const float y = 4.2f;
  for (float yaw : {0.0f, PI / 2, 0.8f, -2.3f, 3.0f}) {
    const float across = -a * sinf(yaw) + b * cosf(yaw);  // rise per meter to the left
    WheelContact thin = wheel_contact(map, x, y, yaw, RADIUS, 0.0f, MAX_CONTACT_ANGLE, 8, 1);
    for (int n_across : {2, 3, 5}) {
      char name[64];
      snprintf(name, sizeof name, "yaw %4.1f, %d lines", yaw, n_across);
      check(name, wheel_contact(map, x, y, yaw, RADIUS, WIDTH, MAX_CONTACT_ANGLE, 8, n_across),
            thin.center_height + 0.5f * WIDTH * fabsf(across), thin.contact_angle, TOLERANCE, true);
    }
  }
}

// TEST 7: a ridge one cell wide beside the wheel.
// Flat ground with one raised row of cells, the wheel rolling along it. Between cell centers the
// height is interpolated, so across the ridge the ground is a tent: `ridge` high on the row's
// center line and back to the ground one cell to either side. The wheel rests on the highest
// point under any of its lines, and that point is under the bottom of the wheel because the
// ground does not change along the rolling direction.
void test_width_beside_a_ridge() {
  printf("width: a ridge beside the wheel\n");
  const float ground = 0.2f;
  const float ridge = 0.06f;
  auto tent = [&](float distance) { return ridge * fmaxf(0.0f, 1.0f - fabsf(distance) / CELL); };

  // The ridge along x in row 40, then along y in column 60, so that both axes are tested
  for (int along_y = 0; along_y < 2; ++along_y) {
    for (int iy = 0; iy < NY; ++iy) {
      for (int ix = 0; ix < NX; ++ix) {
        bool on_ridge = along_y ? ix == 60 : iy == 40;
        heights[iy * NX + ix] = ground + (on_ridge ? ridge : 0.0f);
      }
    }
    // `left` is how far the ridge is to the left of the wheel's centerline [m]
    for (float left : {0.0f, 0.02f, 0.05f, 0.07f, 0.12f, -0.05f, -0.07f, -0.12f}) {
      float x, y, yaw;
      if (along_y) {
        yaw = PI / 2;  // rolling along +y; the left of the wheel is -x
        x = center_x(60) + left;
        y = 4.0f;
      } else {
        yaw = 0.0f;  // rolling along +x; the left of the wheel is +y
        x = 2.0f;
        y = center_y(40) - left;
      }
      char name[64];
      const char* axis = along_y ? "along y" : "along x";

      snprintf(name, sizeof name, "%s, ridge %+.2f, thin", axis, left);
      check(name, wheel_contact(map, x, y, yaw, RADIUS, 0.0f, MAX_CONTACT_ANGLE, 8, 1),
            ground + RADIUS + tent(left), 0.0f, TOLERANCE, true);

      // Three lines: at -WIDTH/2, 0 and +WIDTH/2 to the left of the centerline
      float highest =
          fmaxf(tent(left), fmaxf(tent(left - 0.5f * WIDTH), tent(left + 0.5f * WIDTH)));
      snprintf(name, sizeof name, "%s, ridge %+.2f, 3 lines", axis, left);
      check(name, wheel_contact(map, x, y, yaw, RADIUS, WIDTH, MAX_CONTACT_ANGLE, 8, 3),
            ground + RADIUS + highest, 0.0f, TOLERANCE, true);

      // Two lines are the two edges only: a ridge under the middle of the tread, one cell wide,
      // passes between them. This is why the lines must not be further apart than a cell.
      float edges = fmaxf(tent(left - 0.5f * WIDTH), tent(left + 0.5f * WIDTH));
      snprintf(name, sizeof name, "%s, ridge %+.2f, 2 lines", axis, left);
      check(name, wheel_contact(map, x, y, yaw, RADIUS, WIDTH, MAX_CONTACT_ANGLE, 8, 2),
            ground + RADIUS + edges, 0.0f, TOLERANCE, true);
    }
  }
}

// TEST 8: what must not change. One line is the thin disc whatever the width, and a width of
// zero is the thin disc however many lines there are: bit for bit, on ground with no symmetry.
// And a wide wheel turned by half a turn covers the same ground, so it rests at the same height.
void test_width_same_as_thin() {
  printf("width: one line, or no width, is the thin disc\n");
  for (int iy = 0; iy < NY; ++iy) {
    for (int ix = 0; ix < NX; ++ix) {
      float x = center_x(ix);
      float y = center_y(iy);
      heights[iy * NX + ix] = 0.2f * sinf(2.3f * x) * cosf(1.9f * y) + 0.1f * sinf(5.1f * x + y);
    }
  }
  int one_line_differs = 0;
  int no_width_differs = 0;
  int wide_is_lower = 0;
  int wide_is_higher = 0;
  float worst_reversed = 0.0f;
  int n = 0;
  for (float x = 0.0f; x < 4.0f; x += 0.37f) {
    for (float y = 3.0f; y < 5.0f; y += 0.29f) {
      for (float yaw : {0.0f, 0.7f, -1.9f, 2.8f}) {
        WheelContact thin = wheel_contact(map, x, y, yaw, RADIUS, 0.0f, MAX_CONTACT_ANGLE, 8, 1);
        WheelContact one_line =
            wheel_contact(map, x, y, yaw, RADIUS, WIDTH, MAX_CONTACT_ANGLE, 8, 1);
        WheelContact no_width =
            wheel_contact(map, x, y, yaw, RADIUS, 0.0f, MAX_CONTACT_ANGLE, 8, 3);
        WheelContact wide = wheel_contact(map, x, y, yaw, RADIUS, WIDTH, MAX_CONTACT_ANGLE, 8, 3);
        WheelContact reversed =
            wheel_contact(map, x, y, yaw + PI, RADIUS, WIDTH, MAX_CONTACT_ANGLE, 8, 3);
        one_line_differs += one_line.center_height != thin.center_height ||
                            one_line.contact_angle != thin.contact_angle;
        no_width_differs += no_width.center_height != thin.center_height ||
                            no_width.contact_angle != thin.contact_angle;
        // The middle line of three is the thin disc, so a wide wheel is never lower
        wide_is_lower += wide.center_height < thin.center_height;
        wide_is_higher += wide.center_height > thin.center_height + 1e-4f;
        worst_reversed = fmaxf(worst_reversed, fabsf(reversed.center_height - wide.center_height));
        ++n;
      }
    }
  }
  auto check_number = [](const char* name, int got, bool ok) {
    if (!ok) {
      ++failures;
    }
    printf("  %-44s %d  %s\n", name, got, ok ? "ok" : "FAIL");
  };
  check_number("wheels tested", n, n > 300);
  check_number("one line differs from the thin disc", one_line_differs, one_line_differs == 0);
  check_number("no width differs from the thin disc", no_width_differs, no_width_differs == 0);
  check_number("a wide wheel lower than the thin disc", wide_is_lower, wide_is_lower == 0);
  // The test is only worth something if the width matters on this ground
  check_number("a wide wheel higher by over 0.1 mm", wide_is_higher, wide_is_higher > n / 4);
  bool reversed_ok = worst_reversed < TOLERANCE;
  if (!reversed_ok) {
    ++failures;
  }
  printf("  %-44s %.2e  %s\n", "largest change when turned half a turn [m]", worst_reversed,
         reversed_ok ? "ok" : "FAIL");
}

// TEST 9: a wide wheel reaches half its width sideways, so in_bounds flips that far from an
// edge the wheel rolls along.
void test_width_in_bounds() {
  printf("width: in_bounds beside the map edge\n");
  const float c = 0.4f;
  fill_plane(0.0f, 0.0f, c);
  const float margin = 0.01f;  // [m]
  auto check_at = [&](const char* name, float y, float width, int n_across, bool want) {
    check(name, wheel_contact(map, 2.0f, y, 0.0f, RADIUS, width, MAX_CONTACT_ANGLE, 8, n_across),
          c + RADIUS, 0.0f, TOLERANCE, want);
  };
  check_at("thin, just inside the edge", Y_MIN + margin, 0.0f, 1, true);
  check_at("wide, its edge just inside", Y_MIN + 0.5f * WIDTH + margin, WIDTH, 3, true);
  check_at("wide, its edge just outside", Y_MIN + 0.5f * WIDTH - margin, WIDTH, 3, false);
  check_at("wide, two lines, edge outside", Y_MIN + 0.5f * WIDTH - margin, WIDTH, 2, false);
  const float y_max = Y_MIN + NY * CELL;
  check_at("wide, the other edge just outside", y_max - 0.5f * WIDTH + margin, WIDTH, 3, false);
  check_at("wide, the other edge just inside", y_max - 0.5f * WIDTH - margin, WIDTH, 3, true);
}

int main() {
  test_flat();
  test_plane_many_samples();
  test_plane_few_samples();
  test_reversed_heading();
  test_in_bounds();
  test_width_on_a_plane();
  test_width_beside_a_ridge();
  test_width_same_as_thin();
  test_width_in_bounds();

  if (failures == 0) {
    printf("test_wheel: all checks passed\n");
    return 0;
  }
  printf("test_wheel: %d check(s) FAILED\n", failures);
  return 1;  // a non-zero exit code is how ctest sees a failure
}
