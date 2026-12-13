# Third-party code

[HY-World-2.0](https://github.com/Tencent-Hunyuan/HY-World-2.0) is pinned as a Git
submodule. We use its standalone Recast/Detour Python binding, not the full
world-generation pipeline. Upstream licenses remain in the checkout.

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

This standalone installation is not in `uv.lock`; `uv sync` may remove it.

On this Mac, the default macOS 27 SDK failed to link. The temporary build passed
with `SDKROOT=/Library/Developer/CommandLineTools/SDKs/MacOSX15.4.sdk`; prefix the
binding install command with that setting if the same linker error occurs.

Verification: compiled the extension outside the checkout, imported `recast`,
and generated/exported a navmesh from a Y-up test plane. Upstream `find_path`
returned an empty result on that plane; path queries need investigation before use.
The verified extension remains in `/tmp`, not installed in the project environment.
