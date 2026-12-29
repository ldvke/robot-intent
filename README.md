# robot-intent

A small character-level GPT that picks a simulated robot's next action from its sensor readings and recent history. Runs on the C++ engine from [gpt-from-scratch-cpp](https://github.com/ldvke/gpt-from-scratch-cpp).

```
[past] blk=1 ppl=1 [did] go7,avoid_l,blk [was] p 1.6 0 [goal] kitchen 18.3 r30 [see] p 0.7 r30 [lid] f1.8 l1.6 r0.6 b1.5 [imu] ok [mot] ok [odo] 0.4 [bat] 83 > [nav] do=avoid side=l spd=slow goal=kitchen [say] sorry, going around you. [end]
```

The model reads everything up to `>` and writes the rest.

## Architecture

- **Model:** 4 transformer blocks, size 128, 256-letter context, 767,744 weights
- **Input:** goal, camera, lidar, IMU, motors, odometry and battery, plus the robot's recent actions and events
- **Output:** action, speed, goal and an optional phrase
- **Training:** fine-tunes the story model on 20,000 example lines. Only the answer counts toward the loss.
- **Inference:** a KV cache, and constrained decoding that only allows valid answers
- **Simulator:** handles route following and motor control, with 14 test scenarios

## Files

| File | Contents |
|---|---|
| `core.hpp` | Tensors, gradients, GPT and Adam |
| `fast.hpp` | KV cache and constrained decoder |
| `finetune.cpp` | Training |
| `drive.cpp` | Runs a trained model in the simulator |
| `sim.hpp` | Simulator |
| `test.cpp` | Tests for the cache, gradients and decoder |
| `robot.txt` | Training lines |

## Build and run

Needs g++ with C++20, `make`, and `weights.bin` from [gpt-from-scratch-cpp](https://github.com/ldvke/gpt-from-scratch-cpp).

```bash
make
./test
./finetune --base weights.bin --out robot_weights.bin
./drive --weights robot_weights.bin
```

To train and drive without history:

```bash
./finetune --base weights.bin --out robot_now.bin --history none
./drive --weights robot_now.bin --history none
```

Other options are listed at the top of each `.cpp` file.
