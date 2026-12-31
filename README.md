# robot-intent

A small character-level GPT that picks a simulated robot's next action from its sensor readings and recent history. Runs on the C++ engine from [gpt-from-scratch-cpp](https://github.com/ldvke/gpt-from-scratch-cpp), with no ML libraries.

```
[past] blk=1 [did] go6,hit,blk,wait3 [was] p 0.7 r30 [goal] sofa 20.6 r20 [see] p 0.7 r30,p 4.4 r10 [lid] f0.5 l6.6 r0.6 b3.6 [imu] ok [mot] ok [odo] 0.0 [bat] 87 > [nav] do=reroute spd=slow goal=sofa [say] ok, i will find another way. [end]
```

The model gets everything up to `>` and writes the rest.

## Architecture

- **Model:** 4 transformer blocks, size 128, 256-letter context, 767,744 weights
- **Input:** goal, camera, lidar, IMU, motors, odometry and battery, plus the robot's recent actions and events
- **Output:** an action (`go`, `avoid`, `wait`, `back`, `reroute` or `stop`), speed, goal and an optional phrase
- **Training:** from random weights, on lines written by a rule-based teacher in the simulator. Only the answer counts toward the loss.
- **Inference:** a KV cache, and constrained decoding that only allows valid answers
- **Control:** A* plans the route, PID drives the wheels, and a safety layer caps the speed and rejects goals nobody asked for

## Results

Simulation only, 20 runs in each of 14 scenarios. `robot.bin` is training 1.

| | Training 1 | Training 2 |
|---|---|---|
| Goal reached, 10 trained scenarios | 94% | 96% |
| Goal reached, 4 unseen scenarios | 88% | 89% |

One decision takes 34 ms on average on one Snapdragon X Elite thread.

## Files

| File | Contents |
|---|---|
| `core.hpp` | Tensors, gradients, GPT and Adam |
| `fast.hpp` | KV cache and constrained decoder |
| `sim.hpp`, `sim.cpp` | Simulator, teacher and training-line generator |
| `finetune.cpp`, `train.sh` | Training |
| `drive.cpp`, `compare.sh` | Runs trained models in the simulator |
| `speed.cpp`, `measure_speed.sh` | Time and memory per decision |
| `test.cpp` | Tests for the cache, gradients and decoder |
| `robot.txt` | 20,000 training lines |
| `robot.bin` | Trained model |

## Build and run

Needs Linux, `make` and g++ with C++20. On x86, change `-mcpu=native` to `-march=native` in the `Makefile`.

```bash
make
./test
./drive --runs 5
```

Get a single answer:

```bash
./drive --ask "[did] go20 [goal] lab 0.0 r60 [see] none [lid] f0.3 l0.6 r4.2 b1.5 [imu] ok [mot] ok [odo] 0.0 [bat] 48 >"
```

Train from scratch (about 2 hours on a Snapdragon X Elite):

```bash
./train.sh
```

`./compare.sh` then trains the same model without history and drives both. Other options are listed at the top of each `.cpp` file.
