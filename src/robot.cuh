#pragma once

const int MAX_WHEELS = 4;

struct Wheel {
  float x, y;  // hub position in the body frame [m]; all hubs lie in the body's z = 0 plane
};

struct Robot {
  Wheel wheels[MAX_WHEELS];
  int n_wheels;        // 3 or 4
  float wheel_radius;  // [m], the same for every wheel
};
