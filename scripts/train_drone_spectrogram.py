"""Ante's spectrogram classifier (CNN/CNN.py, SpectrumCNN) for the MAX78002, on the board's own spectrogram.

The board computes the spectrogram from the frames it already has (classifier_input.h): 128 bands of 31.25 Hz
(187.5 Hz to 4.19 kHz) x 128 frames of 32 ms (4.1 s), in dB, the loudest pixel 127 and 80 dB below it -128.
Ante's front end (CNN/spectrum_audio.py) has the same 64 ms Hann window, 32 ms hop and 15.6 Hz bins; the
image is 128 x 128 instead of 352 x 352 (the accelerator's input memory), so the first pooling is 4 x 4, not
8 x 8. The layers are his: 8, 16, 32, 32 channels, 3 x 3 convolutions, batch norm, one output per class.

Run it with the ai8x environment, in acoustic-sim (MAX78002/docs/CLASSIFIER.md section 3):

    C:\\Users\\rwahyudi\\ai8x\\.venv\\Scripts\\python.exe scripts\\train_drone_spectrogram.py all

Stages: data (band powers of every source), train (float, then batch norm folded and quantization-aware),
quantize (8-bit, checked in simulation), synth (C code, the input loader and the known answer the board checks
at boot into MAX78002/model_spectrogram/), selftest (that known answer again from the synth output in --work).
Build that model with `make ... HEIMDALL_MODEL_DIR=model_spectrogram` (VS Code task `flash & run
(spectrogram model)`). The sources, splits and options are those of train_drone_cnn.py.
"""
import argparse
import json
import re
import shutil
import subprocess
import sys
import time
import zlib
from datetime import date
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_drone_cnn as base  # noqa: E402
from heimdall_ml import dataset, model_input, tonal  # noqa: E402

PROJECT, CLASSES, DRONE, OTHER = base.PROJECT, base.CLASSES, base.DRONE, base.OTHER
FRAMES, BANDS = model_input.SPEC_FRAMES, model_input.SPEC_BANDS
ARCH = "heimdallspectrumcnn"
MODEL_DIR = PROJECT / "MAX78002" / "model_spectrogram"
FIRST_POOL = 4

# Ping-pong between offset 0 and 0x4000 of each 20 KB data memory; the input image takes 0-0x3fff.
NETWORK_YAML = f"""---
# Ante's SpectrumCNN on the 128 x 128 board spectrogram (train_drone_spectrogram.py)
arch: {ARCH}
dataset: heimdall_spectrogram
layers:
  - processors: 0x0000000000000001
    data_format: CHW
    operation: Conv2d
    kernel_size: 3x3
    pad: 1
    max_pool: {FIRST_POOL}
    pool_stride: {FIRST_POOL}
    activate: ReLU
    out_offset: 0x4000
  - processors: 0x00000000000000ff
    operation: Conv2d
    kernel_size: 3x3
    pad: 1
    max_pool: 2
    pool_stride: 2
    activate: ReLU
    out_offset: 0x0000
  - processors: 0x000000000000ffff
    operation: Conv2d
    kernel_size: 3x3
    pad: 1
    max_pool: 2
    pool_stride: 2
    activate: ReLU
    out_offset: 0x4000
  - processors: 0x00000000ffffffff
    operation: Conv2d
    kernel_size: 3x3
    pad: 1
    max_pool: 2
    pool_stride: 2
    activate: ReLU
    out_offset: 0x0000
  - processors: 0x00000000ffffffff
    flatten: true
    operation: MLP
    output_width: 32
    activate: None
    out_offset: 0x4000
"""


def make_model(ai8x, nn, batchnorm="NoAffine"):
    """CNN/CNN.py SpectrumCNN with the first pooling for a 128 x 128 image; batchnorm=None after folding."""

    class HeimdallSpectrumCNN(nn.Module):
        def __init__(self):
            super().__init__()
            kw = {"stride": 1, "padding": 1, "bias": True, "batchnorm": batchnorm}
            block = ai8x.FusedMaxPoolConv2dBNReLU if batchnorm else ai8x.FusedMaxPoolConv2dReLU
            if not batchnorm:
                kw.pop("batchnorm")
            self.conv1 = block(1, 8, 3, pool_size=FIRST_POOL, pool_stride=FIRST_POOL, **kw)
            self.conv2 = block(8, 16, 3, pool_size=2, pool_stride=2, **kw)
            self.conv3 = block(16, 32, 3, pool_size=2, pool_stride=2, **kw)
            self.conv4 = block(32, 32, 3, pool_size=2, pool_stride=2, **kw)
            side = BANDS // (FIRST_POOL * 8)
            self.fc = ai8x.Linear(32 * side * side, len(CLASSES), bias=True, wide=True)

        def forward(self, x):
            x = self.conv4(self.conv3(self.conv2(self.conv1(x))))
            return self.fc(x.view(x.size(0), -1))

    return HeimdallSpectrumCNN()


def load_ai8x(root: Path, simulate: bool):
    sys.path.insert(0, str(root / "ai8x-training"))
    import ai8x  # noqa: E402
    ai8x.set_device(87, simulate, False, verbose=False)
    return ai8x


# ---------------------------------------------------------------- data: band powers per stream

class Streams:
    """Band powers (frames x BANDS) of continuous streams; a window is any FRAMES frames of one stream."""

    def __init__(self):
        self.parts, self.meta, self.groups, self.files = [], [], [], {}

    def add(self, stream_16k, label, val, group, clean):
        bands = model_input.band_powers(model_input.frame_powers(stream_16k))
        if len(bands) < FRAMES:
            return
        if group not in self.groups:
            self.groups.append(group)
        self.parts.append(bands)
        self.meta.append((label, val, self.groups.index(group), clean))

    def save(self, path: Path):
        lengths = np.array([len(p) for p in self.parts])
        meta = np.array(self.meta, dtype=np.int64).reshape(-1, 4)
        np.savez(path, bands=np.concatenate(self.parts), lengths=lengths, label=meta[:, 0], val=meta[:, 1] > 0,
                 group=meta[:, 2], clean=meta[:, 3] > 0, groups=np.array(self.groups), files=json.dumps(self.files))


def board_streams(streams, specs, label):
    for spec in specs:
        files = base.resolve(spec)
        name = f"board {CLASSES[label]} {base.source_name(spec)}"
        streams.files[name] = [str(f) for f in files]
        for index, path in enumerate(files):
            val = len(files) >= 2 and index == len(files) - 1
            data, rate = dataset.read_wav(path)
            kept = []
            for channel in range(data.shape[1]):
                if any(np.array_equal(data[:, channel], data[:, other]) for other in kept):
                    continue
                kept.append(channel)
                if np.max(np.abs(data[:, channel])) > 0:
                    streams.add(tonal.to_16k(data[:, channel], rate), label, val,
                                name + (" (held out)" if val else ""), clean=False)
            print(f"  {name}: {path.name} ch {kept} {'validation' if val else 'train'}")


def joined(clips, rng):
    """Short clips one after the other in a random order: a continuous stream, as a long recording."""
    order = rng.permutation(len(clips))
    return np.concatenate([clips[i] for i in order]) if len(clips) else np.zeros(0)


def clip_streams(streams, specs, label, rng):
    for spec in specs:
        files = base.resolve(spec)
        name = f"clip {CLASSES[label]} {base.source_name(spec)}"
        short = {False: [], True: []}
        for index, path in enumerate(files):
            data, rate = dataset.read_wav(path)
            stream = tonal.to_16k(data.mean(axis=1), rate)
            if len(stream) >= 2 * model_input.SPEC_SAMPLES:
                cut = int(0.75 * len(stream))
                streams.add(stream[:cut], label, False, name, clean=True)
                streams.add(stream[cut:], label, True, name + " (held out)", clean=True)
            else:
                short[len(files) >= 5 and index % 5 == 4].append(stream)
        for val, clips in short.items():
            streams.add(joined(clips, rng), label, val, name + (" (held out)" if val else ""), clean=True)
        print(f"  {name}: {len(files)} file(s)")


def speech_streams(streams, root: Path, rng):
    if not root.exists():
        print(f"  (no speech: {root})")
        return
    for folder in sorted(p for p in root.iterdir() if p.is_dir()):
        group = "clip not_drone noise" if folder.name == "_silence_" else "clip not_drone speech"
        clips = {False: [], True: []}
        for path in sorted(folder.glob("*.wav")):
            data, rate = dataset.read_wav(path)
            held = zlib.crc32(path.name.split("_")[0].encode()) % 5 == 0
            clips[held].append(tonal.to_16k(data[:, 0], rate))
        for val, items in clips.items():
            streams.add(joined(items, rng), OTHER, val, group + (" (held out)" if val else ""), clean=True)
    print(f"  speech and noise clips from {root}")


def command_data(args):
    rng = np.random.default_rng(args.seed)
    streams = Streams()
    print("drone:")
    board_streams(streams, args.drone, DRONE)
    clip_streams(streams, args.drone_clips, DRONE, rng)
    print("not drone:")
    board_streams(streams, args.other, OTHER)
    clip_streams(streams, args.other_clips, OTHER, rng)
    speech_streams(streams, args.speech, rng)
    args.work.mkdir(parents=True, exist_ok=True)
    streams.save(args.work / "bands.npz")
    for index, name in enumerate(streams.groups):
        frames = sum(len(p) for p, m in zip(streams.parts, streams.meta) if m[2] == index)
        print(f"  {frames * 0.032:7.0f} s  {name}")


# ---------------------------------------------------------------- training

class Data:
    def __init__(self, path: Path, hop: int):
        data = np.load(path)
        self.bands = data["bands"]
        starts = np.concatenate(([0], np.cumsum(data["lengths"])[:-1]))
        self.label, self.val, self.group, self.clean = data["label"], data["val"], data["group"], data["clean"]
        self.groups = data["groups"]
        # Windows: (first frame, stream) every `hop` frames.
        self.windows = [(int(s + f), i) for i, (s, n) in enumerate(zip(starts, data["lengths"]))
                        for f in range(0, int(n) - FRAMES + 1, hop)]
        self.first = np.array([w[0] for w in self.windows])
        self.stream = np.array([w[1] for w in self.windows])

    def window(self, index):
        start = self.first[index]
        return self.bands[start:start + FRAMES]

    def select(self, val, label=None, group=None):
        mask = self.val[self.stream] == val
        if label is not None:
            mask &= self.label[self.stream] == label
        if group is not None:
            mask &= self.group[self.stream] == group
        return np.flatnonzero(mask)


def image(bands):
    return model_input.spectrogram_int8(model_input.band_db(bands))


def mix_bands(rng, bands, other, snr_db):
    power, other_power = bands.sum(), other.sum()
    if power <= 0 or other_power <= 0:
        return bands
    return bands + other * np.float32(power / other_power / 10 ** (snr_db / 10))


class Batches:
    """Half drone, half not drone, sources equally likely; mixing and tilt in the power domain."""

    def __init__(self, data: Data, seed: int):
        self.data, self.rng = data, np.random.default_rng(seed)
        self.pools = {label: [p for p in (data.select(False, label, g) for g in range(len(data.groups))) if len(p)]
                      for label in (DRONE, OTHER)}
        room = [g for g, name in enumerate(data.groups) if str(name).startswith("board not_drone")]
        self.room = np.concatenate([data.select(False, OTHER, g) for g in room]) if room else np.zeros(0, int)
        self.others = data.select(False, OTHER)
        self.tilt = np.linspace(-0.5, 0.5, BANDS, dtype=np.float32)

    def one(self, label):
        rng, data = self.rng, self.data
        pools = self.pools[label]
        pool = pools[rng.integers(len(pools))]
        index = pool[rng.integers(len(pool))]
        bands = data.window(index).astype(np.float32)
        if data.clean[data.stream[index]]:
            bands = bands * np.float32(10.0) ** (np.float32(rng.uniform(-6.0, 6.0) / 10.0) * self.tilt)
            if len(self.room):
                bands = mix_bands(rng, bands, data.window(rng.choice(self.room)), rng.uniform(15.0, 40.0))
        if label == DRONE and rng.random() < 0.5:
            bands = mix_bands(rng, bands, data.window(rng.choice(self.others)), rng.uniform(0.0, 20.0))
        elif label == OTHER and rng.random() < 0.25:
            bands = mix_bands(rng, bands, data.window(rng.choice(self.others)), rng.uniform(-5.0, 10.0))
        return image(bands)

    def __call__(self, size):
        labels = np.array([DRONE, OTHER] * (size // 2), dtype=np.int64)
        return np.stack([self.one(label) for label in labels])[:, None], labels


def validation(data: Data, hop: int):
    """Fixed held-out windows: (N, 1, BANDS, FRAMES) int8 images, labels, groups."""
    index = data.select(True)[::hop]
    images = np.stack([image(data.window(i)) for i in index])[:, None]
    return images, data.label[data.stream[index]].astype(np.int64), data.group[data.stream[index]]


def command_train(args):
    import torch
    torch.manual_seed(args.seed)
    ai8x = load_ai8x(args.ai8x, simulate=False)
    data = Data(args.work / "bands.npz", hop=4)
    val_images, val_labels, val_groups = validation(data, hop=4)
    print(f"{len(data.windows)} windows, {len(val_labels)} for validation")
    model = make_model(ai8x, torch.nn)
    batches = Batches(data, args.seed)
    loss_fn = torch.nn.CrossEntropyLoss()
    best = (-1.0, None, 0, None)
    epoch = 0
    for stage, epochs, lr in (("float", args.float_epochs, args.lr), ("qat", args.qat_epochs, args.qat_lr)):
        if stage == "qat":
            ai8x.fuse_bn_layers(model)
            ai8x.initiate_qat(model, {"weight_bits": 8, "shift_quantile": 1.0})
        weights = [p for name, p in model.named_parameters() if name.endswith((".op.weight", ".op.bias"))]
        optimizer = torch.optim.Adam(weights, lr=lr)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, max(1, epochs * args.steps), lr / 30)
        for _ in range(epochs):
            epoch += 1
            started = time.time()
            model.train()
            total = 0.0
            for _ in range(args.steps):
                inputs, labels = batches(args.batch)
                loss = loss_fn(model(torch.from_numpy(inputs.astype(np.float32) / 128.0)), torch.from_numpy(labels))
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                scheduler.step()
                total += float(loss)
            score, rows, _ = base.evaluate(torch, model, val_images, val_labels, val_groups, data.groups, 128.0)
            worst = min(r["correct"] for r in rows.values())
            print(f"epoch {epoch:2d} ({stage}) loss {total / args.steps:.3f}  validation {100 * score:.1f}% "
                  f"(worst source {100 * worst:.1f}%)  {time.time() - started:.0f} s", flush=True)
            # Only a folded, quantization-aware network can be quantized for the accelerator.
            if stage == "qat" and score > best[0]:
                best = (score, {k: v.detach().clone() for k, v in model.state_dict().items()}, epoch, rows)
    score, state, best_epoch, rows = best
    base.report(f"best epoch {best_epoch}", score, rows)
    torch.save({"epoch": best_epoch, "arch": ARCH, "state_dict": {f"module.{k}": v for k, v in state.items()},
                "extras": {"best_top1": 100 * score, "classes": list(CLASSES), "input": "board spectrogram"}},
               args.work / "spectrum-qat8.pth.tar")
    (args.work / "train_report.json").write_text(json.dumps({"epoch": best_epoch, "score": score, "rows": rows},
                                                            indent=2))


def quantized_model(args):
    import torch
    ai8x = load_ai8x(args.ai8x, simulate=True)
    model = make_model(ai8x, torch.nn, batchnorm=None)
    state = torch.load(args.work / "spectrum-qat8-q.pth.tar", map_location="cpu")["state_dict"]
    model.load_state_dict({k.removeprefix("module."): v for k, v in state.items()})
    ai8x.update_model(model)
    return model


def command_quantize(args):
    import torch
    synthesis = args.ai8x / "ai8x-synthesis"
    subprocess.run([sys.executable, "quantize.py", str(args.work / "spectrum-qat8.pth.tar"),
                    str(args.work / "spectrum-qat8-q.pth.tar"), "--device", "MAX78002"], cwd=synthesis, check=True)
    model = quantized_model(args)
    data = Data(args.work / "bands.npz", hop=4)
    val_images, val_labels, val_groups = validation(data, hop=4)
    score, rows, _ = base.evaluate(torch, model, val_images, val_labels, val_groups, data.groups, 1.0)
    base.report("8-bit network (as on the MAX78002)", score, rows)
    (args.work / "quantized_report.json").write_text(json.dumps({"score": score, "rows": rows}, indent=2))
    return model, data, val_images, val_labels


def model_input_c(address: int, words: int) -> str:
    return f"""/* Written by acoustic-sim/scripts/train_drone_spectrogram.py from load_input() of the synthesized
 * main.c: the 128 x 128 spectrogram, CHW, one channel, four pixels per 32-bit word. */
#include <stdint.h>

void model_load_input(const int8_t *pixels, uint32_t count);

void model_load_input(const int8_t *pixels, uint32_t count)
{{
    volatile uint32_t *target = (volatile uint32_t *)0x{address:08x}UL;
    for (uint32_t i = 0U; i + 3U < count && i / 4U < {words}U; i += 4U) {{
        target[i / 4U] = (uint32_t)(uint8_t)pixels[i] | ((uint32_t)(uint8_t)pixels[i + 1U] << 8) |
                         ((uint32_t)(uint8_t)pixels[i + 2U] << 16) | ((uint32_t)(uint8_t)pixels[i + 3U] << 24);
    }}
}}
"""


def model_config_h(name: str) -> str:
    return f"""/* Written by acoustic-sim/scripts/train_drone_spectrogram.py (MAX78002/docs/CLASSIFIER.md). */
#ifndef MODEL_CONFIG_H
#define MODEL_CONFIG_H
#define MODEL_NAME "{name}"
#define MODEL_SAMPLE_RATE_HZ 16000
#define MODEL_INPUT_CHANNEL 0
#define MODEL_INPUT_KIND MODEL_INPUT_SPECTROGRAM
#define MODEL_INPUT_SAMPLES 16384
#define MODEL_INPUT_LAYOUT MODEL_LAYOUT_CUSTOM
#define MODEL_INPUT_SCALE CLASSIFIER_SCALE_PEAK
#define MODEL_INPUT_GAIN 1.0f
#define MODEL_NUM_CLASSES 2
#define MODEL_CLASS_LABELS {{ "{CLASSES[0]}", "{CLASSES[1]}" }}
#define MODEL_DRONE_CLASS {DRONE}
#define MODEL_OUTPUT_FRACTION_BITS 14
#define MODEL_CNN_CLOCK_SOURCE MXC_S_GCR_PCLKDIV_CNNCLKSEL_ISO
#define MODEL_CNN_CLOCK_DIVIDER MXC_S_GCR_PCLKDIV_CNNCLKDIV_DIV1
#endif
"""


def packed_words(sample: np.ndarray) -> np.ndarray:
    """The words model_load_input writes: four pixels per word, the first in the low byte."""
    packed = np.asarray(sample).reshape(-1).astype(np.int8).view(np.uint8).reshape(-1, 4).astype(np.uint32)
    return packed[:, 0] | packed[:, 1] << 8 | packed[:, 2] << 16 | packed[:, 3] << 24


def selftest(args, sample: np.ndarray):
    base.write_selftest(MODEL_DIR, args.work / "synth" / "heimdall_spectrum", np.asarray(sample).reshape(-1),
                        packed_words(sample), Path(__file__).name)


def command_synth(args):
    import torch
    model, data, val_images, val_labels = command_quantize(args)
    sample = val_images[np.flatnonzero(val_labels == DRONE)[0]]
    np.save(args.work / "sample_spectrogram.npy", sample.astype(np.int64))
    network = args.work / "heimdall-spectrumcnn.yaml"
    network.write_text(NETWORK_YAML, encoding="utf-8")
    out = args.work / "synth"
    subprocess.run([sys.executable, "ai8xize.py", "--test-dir", str(out), "--prefix", "heimdall_spectrum",
                    "--checkpoint-file", str(args.work / "spectrum-qat8-q.pth.tar"), "--config-file", str(network),
                    "--sample-input", str(args.work / "sample_spectrogram.npy"), "--device", "MAX78002",
                    "--softmax", "--overwrite", "--no-version-check"], cwd=args.ai8x / "ai8x-synthesis", check=True)
    generated = out / "heimdall_spectrum"
    if re.search(r"#define\s+CNN_INFERENCE_TIMER", (generated / "cnn.h").read_text()):
        raise SystemExit("cnn.h defines CNN_INFERENCE_TIMER: synthesize without --timer")
    # The input loader: one block at one address, packed as sampledata.h packs the sample.
    copies = re.findall(r"memcpy32\(\(uint32_t \*\) 0x([0-9a-fA-F]+), input_\d+, (\d+)\);", (generated / "main.c").read_text())
    if len(copies) != 1 or int(copies[0][1]) * 4 != BANDS * FRAMES:
        raise SystemExit(f"unexpected load_input in main.c: {copies}")
    address, words = int(copies[0][0], 16), int(copies[0][1])
    packed = packed_words(sample)
    listed = [int(w, 16) for w in re.findall(r"0x([0-9a-fA-F]{8})", (generated / "sampledata.h").read_text())]
    if listed[:words] != [int(w) for w in packed]:
        raise SystemExit("sampledata.h does not hold the sample packed four pixels per word: check the loader")
    expected = re.findall(r"0x([0-9a-fA-F]{8})", (generated / "sampleoutput.h").read_text())
    with torch.no_grad():
        model.eval()
        simulated = model(torch.from_numpy(sample[None].astype(np.float32))).numpy()[0]
    print(f"sample: 8-bit simulation {simulated}, sampleoutput.h words {expected[:6]}")
    MODEL_DIR.mkdir(exist_ok=True)
    for name in ("cnn.c", "cnn.h", "weights.h"):
        shutil.copy2(generated / name, MODEL_DIR / name)
    (MODEL_DIR / "model_input.c").write_text(model_input_c(address, words), encoding="utf-8")
    (MODEL_DIR / "model_config.h").write_text(model_config_h(f"spectrum-{date.today().isoformat()}"),
                                              encoding="utf-8")
    selftest(args, sample)
    print(f"model in {MODEL_DIR}. Build with HEIMDALL_MODEL_DIR=model_spectrogram.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("data", "train", "quantize", "synth", "selftest", "all"))
    parser.add_argument("--work", type=Path, default=Path.home() / "ai8x" / "work" / "spectrogram")
    parser.add_argument("--ai8x", type=Path, default=Path.home() / "ai8x")
    parser.add_argument("--drone", nargs="*", default=base.DRONE_BOARD)
    parser.add_argument("--other", nargs="*", default=base.OTHER_BOARD)
    parser.add_argument("--drone-clips", nargs="*", default=base.DRONE_CLIPS)
    parser.add_argument("--other-clips", nargs="*", default=base.OTHER_CLIPS)
    parser.add_argument("--speech", type=Path, default=Path.home() / "ai8x" / "data" / "speech_commands")
    parser.add_argument("--float-epochs", type=int, default=12)
    parser.add_argument("--qat-epochs", type=int, default=8)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--qat-lr", type=float, default=2e-4)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args(argv)
    if args.command in ("data", "all"):
        command_data(args)
    if args.command in ("train", "all"):
        command_train(args)
    if args.command == "quantize":
        command_quantize(args)
    if args.command in ("synth", "all"):
        command_synth(args)
    if args.command == "selftest":
        selftest(args, np.load(args.work / "sample_spectrogram.npy"))


if __name__ == "__main__":
    main()
