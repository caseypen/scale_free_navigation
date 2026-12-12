# Official BARN & DynaBARN External Dataset Setup

To keep this repository lightweight and clean, the **Official BARN (300 static worlds)** and **DynaBARN (60 dynamic worlds + 600 compiled Gazebo motion plugins, ~271 MB)** datasets are **not** bundled here.

All IR-SIM cases, Zhou `MagRobotNavGym` cases, and Synthetic 5-Submode Hard-DR cases run immediately out-of-the-box **without** downloading BARN.

If you want to run the Official Jackal **BARN-10 / DynaBARN-60** benchmark (`examples/run_case_barn.py`) or pretrain on Official BARN + DynaBARN (`examples/train_meta_foundation.py`), place or symlink the official datasets under a directory (e.g., `data/barn_official/`) with the following standard layout:

```text
<BARN_ROOT>/
├── worlds/
│   └── BARN/
│       ├── world_0.world ... world_299.world
│       └── path_files/
│           └── path_0.npy ... path_299.npy
└── jackal_helper/
    ├── worlds/
    │   └── DynaBARN/
    │       └── world_0.world ... world_59.world
    └── plugins/
        └── easylibobs_*.so, mediumlibobs_*.so, hardlibobs_*.so
```

## Quick Setup Commands (Linux)

```bash
mkdir -p data/barn_official/worlds data/barn_official/jackal_helper/worlds

# 1. Official BARN Challenge (UT Austin / GMU)
git clone --depth 1 https://github.com/Daffan/the-barn-challenge.git data/the-barn-challenge
ln -s "$(pwd)/data/the-barn-challenge/jackal_helper/worlds/BARN" data/barn_official/worlds/BARN

# 2. Official DynaBARN (UT Austin)
git clone --depth 1 https://github.com/dperille/DynaBARN.git data/DynaBARN
ln -s "$(pwd)/data/DynaBARN/worlds" data/barn_official/jackal_helper/worlds/DynaBARN
ln -s "$(pwd)/data/DynaBARN/plugins" data/barn_official/jackal_helper/plugins

# 3. Export BARN_ROOT (or pass --barn-root data/barn_official)
export BARN_ROOT="$(pwd)/data/barn_official"
python examples/run_case_barn.py --barn-root "$BARN_ROOT"
```

> Note: Decoding waypoint constants from DynaBARN `.so` motion plugins requires standard GNU `binutils` (`nm`, `readelf`, `objdump`).
