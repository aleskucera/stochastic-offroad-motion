#pragma once

namespace som {

const int MAX_WHEELS = 6;
const int MAX_BELLIES = 4;

struct Wheel {
  float x, y;  // hub position in the body frame [m]; all hubs lie in the body's z = 0 plane
};

// One flat part of the underside of the body: a rectangle in the body frame, sampled on a grid
// of points. An underside that is not one rectangle, such as a body with wheel arches, is made
// of several, each at its own height; they may overlap.
struct Belly {
  float x_min, x_max;  // [m]
  float y_min, y_max;  // [m]
  float z;             // [m] the hubs are at z = 0, so the underside is usually negative
  int nx, ny;  // sample points along x and y, at least 2 each; 0 if the rectangle is not used
};

// What the robot can stand in without tipping over or grounding. A placement is feasible only
// if every rest stays inside all of these.
struct Limits {
  float roll_min, roll_max;    // [rad] positive roll puts the left side up
  float pitch_min, pitch_max;  // [rad] nose-up is negative, so pitch_min is the nose-up limit
  float clearance_min;         // [m] least height of the underside above the ground
};

struct Robot {
  Wheel wheels[MAX_WHEELS];
  int n_wheels;        // 3 to MAX_WHEELS
  float wheel_radius;  // [m], the same for every wheel
  float wheel_width;   // [m], the same for every wheel; 0 for a thin disc
  // The underside; the clearance is the smallest over all rectangles. All unused: no belly.
  Belly bellies[MAX_BELLIES];
  Limits limits;
};

}  // namespace som
