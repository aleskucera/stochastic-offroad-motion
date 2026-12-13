#pragma once

#include <cmath>

#include "terrain/heightmap.cuh"

namespace som {

struct WheelContact {
  float center_height;  // height of the wheel center when the wheel rests on the terrain [m]
  float contact_angle;  // where the rim touches: 0 at the bottom, positive toward the front [rad]
  bool in_bounds;       // false if any sample fell outside the map; the result is then a guess
};

// Rests one wheel on the terrain and returns the height of its center.
//
// The wheel is an upright cylinder: it does not lean. Its tread is sampled on n_across lines
// spread evenly across the width, from one face to the other, and each line at 2 * n_side + 1
// angles spread evenly from -max_contact_angle to +max_contact_angle, so the bottom of the wheel
// is always one of the samples. A single line runs down the middle: the thin disc.
//
//   x, y              position of the wheel center in the map frame [m]
//   yaw               rolling direction, measured from the map's +x axis, counterclockwise
//                     seen from above [rad]
//   radius            wheel radius [m], must be positive
//   width             wheel width [m]; 0 for a thin disc
//   max_contact_angle steepest rim angle that counts as a contact [rad], between 0 and pi/2
//   n_side            samples on each side of the bottom, must be at least 1
//   n_across          lines across the tread, must be at least 1
__host__ __device__ inline WheelContact wheel_contact(const HeightMap& m, float x, float y,
                                                      float yaw, float radius, float width,
                                                      float max_contact_angle, int n_side,
                                                      int n_across) {
  float cos_yaw = cosf(yaw);
  float sin_yaw = sinf(yaw);

  float center_height = -INFINITY;
  float contact_angle = 0.0f;
  bool all_in_bounds = true;
  for (int j = 0; j < n_across; ++j) {
    // How far this line is to the left of the wheel's centerline: from -width/2 to +width/2.
    // A single line runs down the middle.
    float across = n_across > 1 ? width * (j / (float)(n_across - 1) - 0.5f) : 0.0f;
    float line_x = x - across * sin_yaw;
    float line_y = y + across * cos_yaw;
    for (int k = -n_side; k <= n_side; ++k) {
      // Angle around the rim, measured from the bottom of the wheel
      float theta = max_contact_angle * k / n_side;

      // The rim point at theta lies s ahead of the center along the ground
      float s = radius * sinf(theta);
      float px = line_x + s * cos_yaw;
      float py = line_y + s * sin_yaw;
      HeightSample sample = sample_height(m, px, py);

      all_in_bounds = all_in_bounds && sample.in_bounds;

      // The rim point is radius * cos(theta) below the center, so this is the center height at
      // which the rim would just touch the terrain here. The wheel cannot go into the ground
      // anywhere, so it rests at the highest of these.
      float candidate = sample.height + radius * cosf(theta);
      if (candidate > center_height) {
        center_height = candidate;
        contact_angle = theta;
      }
    }
  }

  return {center_height, contact_angle, all_in_bounds};
}

}  // namespace som
