# aurora-ort-ane-ep

`libonnxruntime_providers_ane.so`: an out-of-tree ONNX Runtime plugin
execution provider ("AppleANE") for the Apple Neural Engine on Linux, through
the ANE accel node (`/dev/accel/accelN`, uapi ABI version 3).

It needs no ONNX Runtime fork. It is built against the public C headers of
ONNX Runtime 1.32 (in `third_party/onnxruntime`) and loaded at run time with
`register_execution_provider_library`.

## What runs on the ANE

- `Conv` with static shapes, batch 1, square kernel and stride, dilation 1,
  dense or depthwise, padded the TensorFlow SAME way (`SAME_UPPER`, or the
  equivalent explicit `pads`; a 3x3 stride-2 layer on an even input is
  `[0,0,1,1]`).
- A `BatchNormalization` (inference mode, constant parameters) after a Conv is
  folded into the Conv weights and bias.
- A `Relu` after a Conv (or Conv+BN) becomes the layer's epilogue.
- Conv layers whose result feeds only the next Conv are fused into one linked
  program.

Each candidate chain is compiled once by `mil-hwxc` while ONNX Runtime asks
for capabilities. Layers the compiler refuses stay with the next execution
provider (normally CPU), and so do all other nodes. The compiler's own
refusal (exit code 65 with target-rule diagnostics such as
`h17.outside-parity-envelope`) is cached as well, so later sessions do not ask
again; a crash, a signal, an I/O failure or a model loading error (such as
`ane.model.missing-blob`) is not cached and is retried next time.

## Build

```sh
cmake -S . -B build -G Ninja
ninja -C build
```

It needs a C++20 compiler, OpenSSL (libcrypto, for SHA-256) and the DRM uapi
headers (`/usr/include/drm/drm.h`).

## Use

```python
import onnxruntime as ort
ort.register_execution_provider_library("AppleANE", "build/libonnxruntime_providers_ane.so")
devices = [d for d in ort.get_ep_devices() if d.ep_name == "AppleANE"]
so = ort.SessionOptions()
so.add_session_config_entry("ep.appleane.compiler", "/path/to/mil-hwxc")
so.add_provider_for_devices(devices, {})
session = ort.InferenceSession("model.onnx", sess_options=so)
```

ONNX Runtime's own device discovery prints a warning about
`/sys/class/accel/accel0/device/vendor`: the ANE is not a PCI device. The EP
probes the accel node itself (DRM driver name `ane`, `GET_CAPS` ABI 3) and
reports it as an NPU.

| Setting | Session option | Environment |
| --- | --- | --- |
| `mil-hwxc` binary | `ep.appleane.compiler` | `AURORA_ANE_MILHWXC`, then `PATH` |
| Package cache | `ep.appleane.cache_dir` | `AURORA_ANE_EP_CACHE`, else `$XDG_CACHE_HOME/aurora-ane-ep` or `~/.cache/aurora-ane-ep` |
| Log to stderr | | `AURORA_ANE_EP_VERBOSE=1` |

## How a fused node runs

1. The EP writes a MIL `program(1.3)` and a weight blob for the chain, and
   runs `mil-hwxc --target H17 --schedule linked` (`per-op` for one layer).
2. The package lands in `<cache>/<sha256>/`. The key covers the compiler
   binary, target, schedule, MIL text and weights.
3. A cached package is used only when its HWX parses, has the size the
   manifest gives, and its tensor descriptors match the manifest dimensions
   and strides; anything else is rebuilt.
4. On the first run the EP builds the load sections from the HWX and calls
   `DRM_IOCTL_ANE_H16_LOAD` on its own open file of the accel node.
5. Each run packs the input to fp16 in the surface layout of the package
   manifest, calls `DRM_IOCTL_ANE_H16_EXEC` (in place on mmapped surfaces when
   the driver offers them), and unpacks the fp16 output to the ONNX tensor.

## Limits

- H17 only. H16 firmware accepts one program load per boot, and every fused
  node and session needs its own load, so the EP offers no H16 device.
- Weights stay inputs of the fused node. When a session replaces one with
  `AddInitializer`, the first run sees the different tensor and rebuilds the
  program from it. When the replacement does not fit fp16 (or a folded
  BatchNormalization coefficient would overflow or round to zero), or the
  compiler refuses it, that fused node runs Conv, BatchNormalization and Relu
  unfused in float32 on the CPU instead.
- EPContext generation (`ep.context_enable=1`) is not supported: such a
  session leaves every node to the next execution provider.
- fp16 on the engine: expect a relative L2 error near 1e-3 against fp32.
- One accel node, one loaded program per open file; each fused node keeps its
  own file.
- Only the conv rows that `mil-hwxc` accepts for the target compile; the
  rest fall back.

## License

MIT. `third_party/onnxruntime` holds the ONNX Runtime headers (MIT).
`third_party/linux-uapi/drm/ane_accel.h` is the kernel uapi header
(GPL-2.0 WITH Linux-syscall-note OR MIT).
