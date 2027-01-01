---
title: Build and test
tags:
  - tern
  - guide
---

# Build and test

## Toolchain

| Tool | Version | Where it is set |
| --- | --- | --- |
| Zig | 0.17.1 | [mise.toml](../mise.toml) |
| mise | 2026.11.14 or newer | `min_version` in [mise.toml](../mise.toml) |
| macOS with Metal | | `objc`, `Foundation` and `Metal` are linked in [build.zig](../build.zig) |

There are no Zig package dependencies and no `build.zig.zon`. The Python scripts under
[tools/](../tools) and [bench/](../bench) are not part of the build; their environment is
described in [[Usage#Convert a model]].

## Build

```bash
zig build --release=fast
```

The executable is installed as `zig-out/bin/tern`. `build.zig` prefers `ReleaseFast` as the
release mode. The Metal kernels in [src/kernels.metal](../src/kernels.metal) are embedded in the
binary as source and compiled by Metal when the engine starts, so a shader error shows up at run
time, not at build time.

`zig build run -- <arguments>` builds, installs and runs the executable.

## Test

```bash
zig build test
```

The test step compiles [src/draft.zig](../src/draft.zig) alone: the prompt lookup, the depth
policy and the gate of speculative decoding. It compiles [src/model.zig](../src/model.zig) alone
too: the two versions of the weight file. These tests need neither a model nor a GPU. The
rest of the engine is checked by generating tokens and comparing them with the MLX-LM reference
([[Usage#Benchmarks]]).

The converter, the writer of the weight file and the comparison driver have their own tests, which
need Python with NumPy but no model:

```bash
python -m unittest discover tools
python -m unittest discover bench
```

CI runs them under `coverage` 7.10.6 ([.coveragerc](../.coveragerc)) in
[sonar.yml](../.github/workflows/sonar.yml) and passes the report to the SonarQube Cloud scan.

## Format

```bash
zig fmt --check build.zig src
```

## Shader check without a model

```bash
xcrun -sdk macosx metal -c src/kernels.metal -o /dev/null
```

This compiles the kernel source with the Metal compiler of Xcode and discards the output. It
catches shader errors on a machine that has no model file.

## Continuous integration

[.github/workflows/ci.yml](../.github/workflows/ci.yml) runs one job on `macos-15` for pushes to
`main`, pull requests and manual dispatch. It installs the pinned Zig with mise and then runs,
in order, the four commands above: the format check, the release build with `--summary all`, the
unit tests with `--summary all`, and the Metal kernel compile. CI does not load a model and does
not run the benchmarks.

Dependency updates are proposed by Renovate ([renovate.json](../renovate.json)).
