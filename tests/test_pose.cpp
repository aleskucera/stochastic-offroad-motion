// Tests for body_to_map. Every expected value comes from geometry, not from another copy of the
// formula: quarter turns whose result can be read off a sketch, the sign of each angle, the
// order of the three rotations, and a comparison with the rotations done one after another about
// the body's own axes.
//
// Runs on the CPU: body_to_map is __host__ __device__, so the same code runs in a kernel.

#include <cmath>
#include <cstdio>

#include "common/pose.cuh"

using namespace som;

const float PI = 3.14159265358979f;
const float QUARTER = PI / 2;  // [rad]

const float TOLERANCE = 1e-5f;  // [m]

int failures = 0;

// The body's three axes as points in the body frame
const Vec3 FORWARD = {1.0f, 0.0f, 0.0f};
const Vec3 LEFT = {0.0f, 1.0f, 0.0f};
const Vec3 UP = {0.0f, 0.0f, 1.0f};

void check_point(const char* name, Vec3 got, Vec3 want) {
  bool ok = fabsf(got.x - want.x) < TOLERANCE && fabsf(got.y - want.y) < TOLERANCE &&
            fabsf(got.z - want.z) < TOLERANCE;
  if (!ok) {
    ++failures;
  }
  printf("  %-34s (%+.4f %+.4f %+.4f) want (%+.4f %+.4f %+.4f)  %s\n", name, got.x, got.y, got.z,
         want.x, want.y, want.z, ok ? "ok" : "FAIL");
}

void check_value(const char* name, float got, float want) {
  bool ok = fabsf(got - want) < TOLERANCE;
  if (!ok) {
    ++failures;
  }
  printf("  %-34s %+.6f (want %+.6f)  %s\n", name, got, want, ok ? "ok" : "FAIL");
}

void check_count(const char* name, int got, int want) {
  bool ok = got == want;
  if (!ok) {
    ++failures;
  }
  printf("  %-34s %d (want %d)  %s\n", name, got, want, ok ? "ok" : "FAIL");
}

// A body at the map origin with the given angles
BodyPose turned(float yaw, float pitch, float roll) { return {0.0f, 0.0f, 0.0f, yaw, pitch, roll}; }

// TEST 1: no rotation. The point is only moved by the position of the body.
void test_translation() {
  printf("pose: no rotation\n");
  const Vec3 point = {0.3f, -0.2f, 0.5f};
  check_point("at the origin", body_to_map(turned(0, 0, 0), point), point);
  check_point("moved", body_to_map({2.0f, -3.0f, 0.7f, 0, 0, 0}, point), {2.3f, -3.2f, 1.2f});
}

// TEST 2: each angle alone, a quarter turn. Where each body axis ends up can be read off a
// sketch of the robot:
//   yaw +90     the robot faces the map's +y; its left side points to -x
//   pitch -90   nose up: the robot stands on its tail, forward points up, its roof points back
//   roll +90    left side up: the robot lies on its right side, its roof points right (-y)
void test_quarter_turns() {
  printf("pose: one quarter turn\n");
  BodyPose pose = turned(QUARTER, 0, 0);
  check_point("yaw +90: forward", body_to_map(pose, FORWARD), {0, 1, 0});
  check_point("yaw +90: left", body_to_map(pose, LEFT), {-1, 0, 0});
  check_point("yaw +90: up", body_to_map(pose, UP), {0, 0, 1});

  pose = turned(0, -QUARTER, 0);
  check_point("pitch -90: forward", body_to_map(pose, FORWARD), {0, 0, 1});
  check_point("pitch -90: left", body_to_map(pose, LEFT), {0, 1, 0});
  check_point("pitch -90: up", body_to_map(pose, UP), {-1, 0, 0});

  pose = turned(0, 0, QUARTER);
  check_point("roll +90: forward", body_to_map(pose, FORWARD), {1, 0, 0});
  check_point("roll +90: left", body_to_map(pose, LEFT), {0, 0, 1});
  check_point("roll +90: up", body_to_map(pose, UP), {0, -1, 0});
}

// TEST 3: the sign of each angle, with a small tilt, as the settle produces it.
// A point at the nose drops with positive pitch; a point on the left side rises with positive
// roll. For a point (x, y, 0) of a body with pitch p and roll r the height is
//   z = -x * sin(p) + y * sin(r) * cos(p)
// which is what the settle relies on when it turns hub heights into a tilt.
void test_signs() {
  printf("pose: the sign of each angle\n");
  check_value("yaw +0.1: nose moves left (y)", body_to_map(turned(0.1f, 0, 0), FORWARD).y,
              sinf(0.1f));
  check_value("pitch +0.1: nose drops (z)", body_to_map(turned(0, 0.1f, 0), FORWARD).z,
              -sinf(0.1f));
  check_value("pitch -0.1: nose rises (z)", body_to_map(turned(0, -0.1f, 0), FORWARD).z,
              sinf(0.1f));
  check_value("roll +0.1: left side rises (z)", body_to_map(turned(0, 0, 0.1f), LEFT).z,
              sinf(0.1f));
  check_value("roll -0.1: left side drops (z)", body_to_map(turned(0, 0, -0.1f), LEFT).z,
              -sinf(0.1f));

  const float pitch = -0.2f;
  const float roll = 0.15f;
  const float x = 1.0f;
  const float y = -0.75f;
  check_value("a hub of a tilted body (z)", body_to_map(turned(0.9f, pitch, roll), {x, y, 0}).z,
              -x * sinf(pitch) + y * sinf(roll) * cosf(pitch));
}

// TEST 4: the order of the rotations. With two quarter turns the result depends on which comes
// first, and the wrong order sends an axis somewhere else entirely.
//   yaw +90, pitch -90   facing +y, then standing on the tail: forward is up, the roof points
//                        back along -y. In the wrong order forward would point along +y.
//   pitch -90, roll +90  standing on the tail, then rolled about the forward axis, which is now
//                        vertical: the left side swings to where the roof was, pointing back.
//   yaw +90, roll +90    facing +y, then lying on the right side: the left side is up, the roof
//                        points to +x.
void test_order() {
  printf("pose: two quarter turns\n");
  BodyPose pose = turned(QUARTER, -QUARTER, 0);
  check_point("yaw, pitch: forward", body_to_map(pose, FORWARD), {0, 0, 1});
  check_point("yaw, pitch: left", body_to_map(pose, LEFT), {-1, 0, 0});
  check_point("yaw, pitch: up", body_to_map(pose, UP), {0, -1, 0});

  pose = turned(0, -QUARTER, QUARTER);
  check_point("pitch, roll: forward", body_to_map(pose, FORWARD), {0, 0, 1});
  check_point("pitch, roll: left", body_to_map(pose, LEFT), {-1, 0, 0});
  check_point("pitch, roll: up", body_to_map(pose, UP), {0, -1, 0});

  pose = turned(QUARTER, 0, QUARTER);
  check_point("yaw, roll: forward", body_to_map(pose, FORWARD), {0, 1, 0});
  check_point("yaw, roll: left", body_to_map(pose, LEFT), {0, 0, 1});
  check_point("yaw, roll: up", body_to_map(pose, UP), {1, 0, 0});
}

// For TEST 5: a vector in double precision, and a rotation of it about any axis.
struct Vec3d {
  double x, y, z;
};

// Rotates v about the unit vector `axis` by `angle`, counterclockwise seen from the tip of the
// axis (Rodrigues' formula).
Vec3d rotate_about(Vec3d v, Vec3d axis, double angle) {
  double c = cos(angle);
  double s = sin(angle);
  double dot = axis.x * v.x + axis.y * v.y + axis.z * v.z;
  Vec3d cross = {axis.y * v.z - axis.z * v.y, axis.z * v.x - axis.x * v.z,
                 axis.x * v.y - axis.y * v.x};
  return {v.x * c + cross.x * s + axis.x * dot * (1 - c),
          v.y * c + cross.y * s + axis.y * dot * (1 - c),
          v.z * c + cross.z * s + axis.z * dot * (1 - c)};
}

// TEST 5: any angles, against the definition in words. The body starts aligned with the map and
// is turned by yaw about the vertical, then by pitch about ITS OWN left axis, as it points after
// the yaw, then by roll about ITS OWN forward axis, as it points after both. Each turn is done
// here with a general rotation about an axis, which shares no formula with body_to_map. A point
// of the body is then its position plus x, y, z along the turned axes.
void test_against_definition() {
  printf("pose: any angles, against turns about the body's own axes\n");
  unsigned int state = 5;
  auto random_between = [&](float low, float high) {
    state = state * 1664525u + 1013904223u;
    return low + (high - low) * ((state >> 8) / 16777216.0f);
  };

  const int n_poses = 500;
  int differ = 0;
  float largest = 0.0f;
  for (int i = 0; i < n_poses; ++i) {
    BodyPose pose = {random_between(-5, 5),       random_between(-5, 5),
                     random_between(-2, 2),       random_between(-PI, PI),
                     random_between(-1.5f, 1.5f), random_between(-1.5f, 1.5f)};
    Vec3 point = {random_between(-2, 2), random_between(-2, 2), random_between(-1, 1)};

    Vec3d forward = {1, 0, 0};
    Vec3d left = {0, 1, 0};
    Vec3d up = {0, 0, 1};
    const Vec3d vertical = {0, 0, 1};
    forward = rotate_about(forward, vertical, pose.yaw);
    left = rotate_about(left, vertical, pose.yaw);
    forward = rotate_about(forward, left, pose.pitch);
    up = rotate_about(up, left, pose.pitch);
    left = rotate_about(left, forward, pose.roll);
    up = rotate_about(up, forward, pose.roll);

    double want_x = pose.x + point.x * forward.x + point.y * left.x + point.z * up.x;
    double want_y = pose.y + point.x * forward.y + point.y * left.y + point.z * up.y;
    double want_z = pose.z + point.x * forward.z + point.y * left.z + point.z * up.z;

    Vec3 got = body_to_map(pose, point);
    float error = fmaxf(fabsf(got.x - (float)want_x),
                        fmaxf(fabsf(got.y - (float)want_y), fabsf(got.z - (float)want_z)));
    largest = fmaxf(largest, error);
    differ += error > TOLERANCE;
  }
  printf("  largest difference %.2e m\n", largest);
  check_count("poses that differ", differ, 0);
}

// TEST 6: the body origin goes to the pose's position, whatever the angles.
void test_origin() {
  printf("pose: the body origin\n");
  check_point("turned every way", body_to_map({2.0f, -3.0f, 0.7f, 1.1f, -0.4f, 0.6f}, {0, 0, 0}),
              {2.0f, -3.0f, 0.7f});
}

int main() {
  test_translation();
  test_quarter_turns();
  test_signs();
  test_order();
  test_against_definition();
  test_origin();

  if (failures == 0) {
    printf("test_pose: all checks passed\n");
    return 0;
  }
  printf("test_pose: %d check(s) FAILED\n", failures);
  return 1;  // a non-zero exit code is how ctest sees a failure
}
