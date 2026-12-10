#pragma once

namespace som {

const int MAX_WHEELS = 6;

struct Wheel {
  float x, y;  // hub position in the body frame [m]; all hubs lie in the body's z = 0 plane
};

// The flat underside of the body: a rectangle in the body frame, sampled on a grid of points.
struct Belly {
  float x_min, x_max;  // [m]
  float y_min, y_max;  // [m]
  float z;             // [m] the hubs are at z = 0, so the underside is usually negative
  int nx, ny;          // sample points along x and y, at least 2 each; 0 if the robot has no belly
};

struct Robot {
  Wheel wheels[MAX_WHEELS];
  int n_wheels;        // 3 to MAX_WHEELS
  float wheel_radius;  // [m], the same for every wheel
  Belly belly;
};

}  // namespace som
