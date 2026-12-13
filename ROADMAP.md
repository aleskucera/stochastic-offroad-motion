# Roadmap

What this library should do in the end, what exists today, and the order of the remaining work.

## Goal

Given a terrain heightmap and a wheeled robot, answer two questions for many candidates at once:

1. **Settle.** If the robot stands at this placement (position, heading, steering angles), what
   is its pose: height, roll and pitch?
2. **Simulation.** If the robot drives this sequence of commands, where does it end up, and how
   does it stand along the way?

The consumer is a planner. It needs the answers to judge candidate paths by risk (for example
the probability of tipping over), not only by the most likely outcome.

Each question has to be answerable in four combinations:

|               | CPU (plain C++)       | GPU (CUDA)                 |
|---------------|-----------------------|----------------------------|
| Deterministic | terrain heights known | terrain heights known      |
| Probabilistic | heights with variance | heights with variance      |

- **Deterministic and probabilistic are two sets of functions.** They share most pieces (the rim
  samples of a wheel, `body_to_map`, the solve for the body rest, the loop over wheel triples).
  They differ where heights are combined: the maximum over rim samples becomes the Clark fold.
  The deterministic functions stay, because they are cheaper and because they are the reference
  the probabilistic ones are checked against.
- **CPU and GPU are one copy of the math.** Every function is `__host__ __device__` in a shared
  header. Only the outer layer differs: a loop on the CPU, a kernel with one thread per
  placement on the GPU. The CPU build works without the CUDA toolkit.

### How it will be used

The library knows nothing about ROS. A node that owns a map creates one object at startup and
then queries it:

```cpp
som::Settler settler(robot, settings, max_cells, max_placements, som::Backend::Gpu);
settler.set_map(map);                    // whenever the mapper publishes a new map
settler.settle(placements, n, results);  // whenever the planner has poses to check
```

- **In:** the map (heights, grid size, corner, cell size; the probabilistic mode adds a variance
  per cell) and placements, either a list of the planner's own candidates or a grid over the map
  and all headings.
- **Out, per placement:** not every rest, but one summary: the body height, the signed range of
  roll and of pitch over all the rests, the smallest clearance under the body, how far the robot
  can rock, whether the refinement settled, and the valid and in-bounds flags. The probabilistic
  mode gives mean and variance of these, and the probability of exceeding limits that the user
  supplies. What counts as a failure is the user's decision, not the library's.
- **Where the results live:** both a call that copies them to host memory and one that leaves
  them in device memory for a planner that runs on the GPU. The device layout is then part of
  the interface, so the result struct holds only floats and ints.
- **Unmeasured cells are the mapper's job.** Every cell must hold a finite height; the mapper
  fills holes before the map gets here. In the probabilistic mode a filled cell should carry a
  large variance, which is how "this ground was guessed" reaches the failure probability.

## Model

- The robot is a rigid body with 3 to 6 wheels of one radius. All hubs lie in the body's
  `z = 0` plane. There is no suspension.
- A wheel is an upright cylinder of the robot's `wheel_width`; a width of 0 is a thin disc. It
  does not lean when the body rolls.
- The underside of the body is up to four flat rectangles, each at its own height. No rectangle
  lies under a wheel: the ground a wheel stands on must not count against the clearance.
- Body frame: x forward, y left, z up. Rotation order yaw, pitch, roll. A nose-up body has
  negative pitch.
- A rigid body stands on three wheels. A robot with `n` wheels has at most `n - 2` rests on
  uneven ground and can rock between them. It has fewer when a wheel cannot reach the ground in
  any rest: on gentle bumps, a quarter of the placements of a six-wheel robot have only two or
  three.

## Layout

Everything is in `namespace som`.

```
src/
  common/    platform.cuh, pose.cuh              used by every part; no robot, no terrain
  terrain/   heightmap.cuh
  robot/     robot.cuh, wheel.cuh, robots.hpp
  settle/    settle.cuh, settle_summary.cuh, settle_check.hpp, settle_cpu.hpp,
             settle_kernel.cuh, settle_kernel.cu
tests/       one test program per part, and test_helpers.hpp with the shared robots and terrains
bench/       timing programs, run by hand
docs/        renders of the robots with the library's wheels, underside and limits drawn over
             their 3D models
```

- `.cuh` is shared math or the GPU interface, `.cu` is compiled by `nvcc`, `.hpp` and `.cpp` are
  CPU only.
- CMake: the header-only target `som`, the GPU library `som_cuda`. CUDA and OpenMP are both
  optional. The build type is Release unless another is given.

## Done

The deterministic settle, on the CPU and on the GPU:

- `terrain/heightmap.cuh`: bilinear `sample_height`.
- `robot/wheel.cuh`: `wheel_contact`, the hub height of a wheel resting on the terrain. The rim
  is sampled on `n_across` lines across the tread, from one face of the wheel to the other.
- `common/pose.cuh`: `body_to_map`.
- `settle/settle.cuh`: `body_rest_from_hub_heights`, `settle_on_three_wheels`, `wheel_gap`, and
  `settle`, which returns every rest of the robot. Each round fits the pose to the hubs where
  they are on the map, so a plane of any slope up to 45 degrees is settled after one round. Each rest carries `last_step`, how far the
  pose moved in the final round, so that a rest that did not settle can be rejected.
- `robot/robot.cuh`: the robot carries its wheel radius and width, its underside (`bellies`, up
  to `MAX_BELLIES` rectangles, each a `Belly` sampled on a grid; one with no sample points is
  not used) and its `Limits` on roll, pitch and clearance.
- `settle/settle.cuh`: the clearance of each rest, the smallest height above the terrain among
  the sample points of all belly rectangles.
- `settle/settle_summary.cuh`: `summarize_settle` reduces the rests of a placement to one
  `SettleSummary`: the signed ranges of roll and pitch, the height, the smallest clearance, the
  rocking gap, the largest `last_step`, and the flags `valid`, `in_bounds` and `feasible`. A
  rest whose left-out wheel would be under the ground is skipped; a wheel triple with no pose
  at all makes the placement invalid. The batch functions return only the summary.
- `settle/settle_check.hpp`: `robot_problem` and `settings_problem`, host-side checks that
  return `nullptr` or one sentence saying what is wrong.
- `robot/robots.hpp`: `helhest()`, the measured Helhest Junior, with a belly of three rectangles
  taken from its 3D model: the box and the two tail rails, with the rear wheel between them.
  `pyros()`, four wheels, with a belly of three rectangles that reach up to the wheels without
  overlapping: the strip down the middle and the outer ends of the two side pods. Its numbers
  come from the 3D model and the maker's catalogue, not from the robot; see step 1 below.
- `settle/settle_cpu.hpp`: `settle_batch_cpu`, a loop over placements, on all cores with OpenMP.
- `settle/settle_kernel.cuh`: the kernel and `settle_launch`, which only starts it on a stream
  and can go into a CUDA graph.
- `settle/settler.hpp`: the `Settler`, the object a caller uses. It takes the robot, the
  settings, the largest map and batch, and the backend (CPU or GPU) once; it allocates once,
  keeps its own copy of the map, and settles batches from host memory (`settle`) or in its own
  buffers, which are device memory on the GPU (`settle_in_place`). Failures are reported by
  `problem()` and by `false`, not by exceptions. One source file serves a build with CUDA and
  one without.

Tests: closed forms and properties for the math (`test_pose`, `test_heightmap`, `test_wheel`,
`test_settle`, `test_settle_summary`), the host-side checks (`test_settle_check`), the Helhest
and Pyros descriptions on planes at their limits and over blocks under and beside each part of
the underside (`test_robots`), and `test_settler`, which
compares both backends of the `Settler` with `settle_batch_cpu` for three robots on two
terrains and checks the reuse, the copies, the size checks and the refusals.

### Measured

`bench/bench_settle.cu`, 10,000 placements, 16 rim samples per side, 6 rounds, on a laptop
(Core Ultra 7 155H, RTX A500). "GPU" is a planner cycle on an existing `Settler`: upload the
placements, launch, wait, download.

The benchmark's own robots are the test robots: thin-disc wheels and no belly.

| Robot      | CPU, 1 thread | CPU, 22 threads | GPU    |
|------------|---------------|-----------------|--------|
| Helhest    | 118 ms        | 19 ms           | 1.4 ms |
| Taros      | 504 ms        | 77 ms           | 5.4 ms |
| Six wheels | 2549 ms       | 352 ms          | 26 ms  |

The robots of `robot/robots.hpp`, with their wheel width and their belly. `n_across` is the
number of lines of rim samples across the tread.

| Robot       | `n_across` | CPU, 1 thread | CPU, 22 threads | GPU     |
|-------------|------------|---------------|-----------------|---------|
| `helhest()` | 1          | 171 ms        | 25 ms           | 2.0 ms  |
| `helhest()` | 3          | 421 ms        | 62 ms           | 4.5 ms  |
| `helhest()` | 5          | 679 ms        | 96 ms           | 7.0 ms  |
| `pyros()`   | 1          | 935 ms        | 129 ms          | 11.5 ms |
| `pyros()`   | 3          | 2168 ms       | 269 ms          | 21.9 ms |
| `pyros()`   | 5          | 3114 ms       | 409 ms          | 32.9 ms |

The belly costs about as much as the wheels did before: for `pyros()`, 1246 sample points for
each of its rests. Every further line across the tread adds the cost of the wheels once more.

Allocating the buffers once saves 0.3 to 0.9 ms per call. The numbers depend on the state of
the machine: the same program has measured 2.4 times slower on the same laptop.

## Next

### 1. The planner's output of the deterministic settle

Done, except:

- `taros()` in `robot/robots.hpp`, which waits for the measured numbers of the robot.
- The belly of `helhest()` ends 0.20 m ahead of the front axle, as on the 3D model; a ruler
  measurement of the chassis says 0.11 m. To be checked on the robot.
- `pyros()` waits for numbers from the robot. The wheelbase (1.537 m), the track (1.27 m) and
  the hub height are inferred from the 3D model, whose description reads them from a file that
  was not available. The pitch limits (30 degrees) are a choice: no source gives a climbing
  limit or the center of mass. The roll limits are the catalogue's transverse slope.

### 2. The `Settler` object

Done, except what the timing has not asked for yet: a CUDA graph around `settle_launch`, pinned
host memory for the transfers, and a public `include/som/`.

### 3. Decisions before the probabilistic settle

- **Which rest is the real one.** For the deterministic output this is settled: the planner gets
  the worst case over all rests. Open for the probabilistic settle: carry every rest, or fold
  over the choice between them.
- **Correlation between cells.** Are the cell heights independent, or does the map carry
  correlations between neighbors?

### 4. Probabilistic settle

1. Heightmap with a variance per cell; `sample_height` returns mean and variance.
2. Wheel contact as the maximum of uncertain candidates: the Clark fold over the fixed rim
   samples gives the mean and variance of the hub height.
3. Body rest: the pose is a linear solve from three hub heights, so their variances carry
   through to height, roll and pitch.
4. The choice between rests is itself uncertain when the gaps are small. Open: how to extend
   the fold to that switch.
5. The probability of exceeding the user's roll and pitch limits, from those distributions.

Checks:

- **Monte Carlo.** Draw many terrains from the map's distribution, run the deterministic settle
  on each, and compare mean and variance with the probabilistic result.
- **Zero variance.** On a map without uncertainty, the probabilistic settle must return the
  deterministic result. Fold formulas divide by a standard deviation, so this case needs care.

### 5. Simulation

- A motion model: how a placement changes in one time step, given wheel speeds and steering
  angles. Open: wheel slip, and whether the terrain tilt affects the motion.
- Rollouts: one thread per command sequence, stepping the placement and settling at each step.
- How the pose distribution at one step feeds into the next.

### 6. Python binding

The planner code that will use this is Python, so a binding matters, but it waits until the C++
interface has settled.

## Known limits and later optimizations

- The belly is flat rectangles. Where a rectangle is larger than the part it stands for, or
  lower, it claims room that is not there: inside the wheel arches of Pyros and at the rear
  corners of the Helhest box. The error is on the safe side. The corners of the Pyros footprint
  ahead of the front wheels and behind the rear wheels are left out; the body has nothing there.
- The wheel stays upright in the model when the body rolls. The hub is then too high by
  `r * (1 - cos(roll))`, about 2 cm at 20 degrees for a 0.35 m wheel.
- `settle_on_three_wheels` stops as invalid when a round finds no pose. The first round places
  the hubs as if the body were level, so a rest that exists only for the tilted body can be
  reported as invalid: every plane steeper than 45 degrees is. The error is on the safe side.
- **The refinement does not always settle.** A tilted body pulls its hubs inward. Beside a wall
  or a curb edge a wheel can then lose, and regain, its hold on the edge from one round to the
  next, and the pose swings between two values forever; the true rest lies between them. With
  16 rim samples and 6 rounds, about 1% of random placements beside a 3 m wall swing by 0.1 to
  1.3 (meters or radians), and about 1% of Helhest placements among 15 cm curbs are still
  moving by more than 1 mm. On smooth and on rough ground without edges it always settles.
  `last_step` reports it; a threshold of 0.001 separates the cases. Damping the rounds does not
  cure the swinging and slows ordinary convergence. A proper solve for these cases is open.
- **Rim sampling limits the accuracy** more than the number of rounds does. Against 512 samples
  per side, 16 samples are off by about 0.2 mm on smooth ground and by 2 to 3 mm (up to 18 mm)
  on ground with 3 cm of noise per cell; 64 samples are about five times closer.
- The order of two rests with equal gaps is not defined: the CPU and the GPU can return them
  either way. The GPU test sees this for Taros and for the six-wheel robot, in up to 2 of 4000
  placements.
- With more than four wheels, `settle` can return the same pose several times (a body resting
  on a whole row of wheels), and it settles every triple: 4 for four wheels, 18 for six in two
  rows. Six wheels cost about 15 times as much as three. One cheap level round could find the
  rests first, so that only those are refined.
- Speed ideas not yet needed: a precomputed map of wheel-center heights, the sines and cosines
  of the body pose computed once per round instead of once per wheel, the usable wheel triples
  listed once per robot on the host.
