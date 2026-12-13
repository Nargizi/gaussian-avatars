# Third-party code

[HY-World-2.0](https://github.com/Tencent-Hunyuan/HY-World-2.0) is pinned as a Git
submodule. We use its standalone Recast Python binding, not the full
world-generation pipeline.

From the repository root, initialize the sources:

```sh
git submodule update --init --recursive third_party/HY-World-2.0
```

The binding is in `HY-World-2.0/hyworld2/worldgen/third_party/navmesh` and is
imported as `recast`. To build it in the project's environment (requires a C++11
compiler):

```sh
uv pip install setuptools pybind11
RECAST_PATH="$PWD/third_party/HY-World-2.0/hyworld2/worldgen/third_party/recastnavigation" \
  uv pip install --no-build-isolation ./third_party/HY-World-2.0/hyworld2/worldgen/third_party/navmesh
uv run --no-sync python -c "import recast; print(recast.__file__)"
```
