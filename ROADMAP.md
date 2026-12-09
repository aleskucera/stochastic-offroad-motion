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
  placement on the GPU. The CPU build must work without the CUDA toolkit.

## Model

- The robot is a rigid body with 3 to 6 wheels of one radius. All hubs lie in the body's
  `z = 0` plane. There is no suspension.
- A wheel is a thin upright disc. It does not lean when the body rolls.
- Body frame: x forward, y left, z up. Rotation order yaw, pitch, roll. A nose-up body has
  negative pitch.
- A rigid body stands on three wheels. A robot with `n` wheels has `n - 2` rests on uneven
  ground and can rock between them.

## Done

Deterministic settle, running on the CPU, with tests against closed forms:

- `heightmap.cuh`: bilinear `sample_height`.
- `wheel.cuh`: `wheel_contact`, the hub height of a wheel resting on the terrain.
- `pose.cuh`: `body_to_map`.
- `settle.cuh`: `body_rest_from_hub_heights`, `settle_on_three_wheels`, `wheel_gap`, and `settle`,
  which returns every rest of the robot.

## Next

### 1. Finish the deterministic settle

- A header that defines `__host__` and `__device__` away when the compiler is not `nvcc`, and
  kernels moved out of the shared headers (`sample_height_kernel` is still in `heightmap.cuh`).
  The tests then build with a plain C++ compiler.
- The first kernel: settle over a batch of placements, with its CPU loop. A test that GPU and
  CPU agree within a small tolerance (`sinf` and `cosf` can differ in the last bit), and a
  timing run of both.
- One host-side check that rejects a bad robot or bad settings before anything reaches a
  kernel: wheel count, radius, `n_rounds >= 1`, at least one usable wheel triple.
- Functions that build the Helhest and Taros robot descriptions.
- A test file for `body_to_map` alone.

### 2. Decisions before the probabilistic settle

- **Which rest is the real one.** The center of mass picks it. Should the probabilistic settle
  carry all rests, or one?
- **What the planner needs besides the pose.** Candidates: tilt against a limit, the wheel gaps,
  and the clearance between the terrain and the underside of the body. The last is not modeled:
  the robot can now rest with a rock through its belly.
- **Correlation between cells.** Are the cell heights independent, or does the map carry
  correlations between neighbors?

### 3. Probabilistic settle

1. Heightmap with a variance per cell; `sample_height` returns mean and variance.
2. Wheel contact as the maximum of uncertain candidates: the Clark fold over the fixed rim
   samples gives the mean and variance of the hub height.
3. Body rest: the pose is a linear solve from three hub heights, so their variances carry
   through to height, roll and pitch.
4. The choice between rests is itself uncertain when the gaps are small. Open: how to extend
   the fold to that switch.

Checks:

- **Monte Carlo.** Draw many terrains from the map's distribution, run the deterministic settle
  on each, and compare mean and variance with the probabilistic result.
- **Zero variance.** On a map without uncertainty, the probabilistic settle must return the
  deterministic result. Fold formulas divide by a standard deviation, so this case needs care.

### 4. Simulation

- A motion model: how a placement changes in one time step, given wheel speeds and steering
  angles. Open: wheel slip, and whether the terrain tilt affects the motion.
- Rollouts: one thread per command sequence, stepping the placement and settling at each step.
- How the pose distribution at one step feeds into the next.

### 5. Interface

How the planner calls the library: C++, Python bindings, or both. This decides how memory for
maps and results is owned and passed.

## Known limits and later optimizations

- The wheel stays upright in the model when the body rolls. The hub is then too high by
  `r * (1 - cos(roll))`, about 2 cm at 20 degrees for a 0.35 m wheel.
- `settle_on_three_wheels` stops as invalid when a round finds no pose. The first round places
  the hubs as if the body were level, so a rest that exists only for the tilted body can be
  reported as invalid. The error is on the safe side.
- With more than four wheels, `settle` can return the same pose several times (a body resting
  on a whole row of wheels), and it settles every triple: 4 for four wheels, 18 for six in two
  rows. One cheap level round could find the rests first, so that only those are refined.
- Speed ideas not yet needed: a precomputed map of wheel-center heights, the sines and cosines
  of the body pose computed once per round instead of once per wheel, the usable wheel triples
  listed once per robot on the host.
