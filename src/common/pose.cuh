#pragma once

#include <cmath>

#include "common/platform.cuh"

namespace som {

struct Vec3 {
  float x, y, z;
};

struct BodyPose {
  float x, y, z;           // position of the body origin in the map frame [m]
  float yaw, pitch, roll;  // [rad]
};

// Converts a point from the body frame to the map frame.
// Body frame: x forward, y left, z up. The body is turned by yaw about the vertical axis,
// then pitch about its left axis, then roll about its forward axis; a nose-up body has
// NEGATIVE pitch. Applied to a point, the three rotations are computed in the reverse order.
__host__ __device__ inline Vec3 body_to_map(const BodyPose& pose, Vec3 point_in_body) {
  float x = point_in_body.x;
  float y = point_in_body.y;
  float z = point_in_body.z;

  float cos_roll = cosf(pose.roll);
  float sin_roll = sinf(pose.roll);
  float cos_pitch = cosf(pose.pitch);
  float sin_pitch = sinf(pose.pitch);
  float cos_yaw = cosf(pose.yaw);
  float sin_yaw = sinf(pose.yaw);

  // Roll, rotate about the forward axis (x).
  float y1 = y * cos_roll - z * sin_roll;
  float z1 = y * sin_roll + z * cos_roll;
  float x1 = x;

  // Pitch, rotate about the left axis (y).
  float x2 = x1 * cos_pitch + z1 * sin_pitch;
  float z2 = -x1 * sin_pitch + z1 * cos_pitch;
  float y2 = y1;

  // Yaw, rotate about the vertical axis (z).
  float x3 = x2 * cos_yaw - y2 * sin_yaw;
  float y3 = x2 * sin_yaw + y2 * cos_yaw;
  float z3 = z2;

  return {pose.x + x3, pose.y + y3, pose.z + z3};
}

}  // namespace som
