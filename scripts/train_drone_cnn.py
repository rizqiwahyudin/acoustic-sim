"""Train the drone classifier for the MAX78002 CNN accelerator and put it into the firmware.

Run it with the ai8x environment (Python 3.11, PyTorch 2.3.1; MAX78002/docs/CLASSIFIER.md), in acoustic-sim:

    C:\\Users\\rwahyudi\\ai8x\\.venv\\Scripts\\python.exe scripts\\train_drone_cnn.py all

Stages, each from the files of the stage before in --work:
    data      every source as 1.024 s windows of 16 kHz int16, as the board holds them (windows.npz)
    train     the SDK keyword-spotting network (ai87kws20netv3) fine-tuned to drone / not_drone with
              quantization-aware training (drone-qat8.pth.tar)
    quantize  8-bit weights for the MAX78002 (ai8x-synthesis quantize.py), checked in 8-bit simulation
    synth     the C code (ai8x-synthesis ai8xize.py), copied into MAX78002/model/ with model_config.h and
              model_selftest.h (the known answer the board checks at boot)
    selftest  model_selftest.h again from the synth output in --work, without training
    all       data, train, quantize and synth in order

The input is the board's: the firmware decimator, the last 16,384 samples, int8 with peak scaling and the
kws20 layout (heimdall_ml.model_input). The network sees q / 128 in training and q in 8-bit simulation.
Board recordings: of each source with two or more recordings, the last one is held out for validation.
"""
import argparse
import importlib.util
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

ACOUSTIC = Path(__file__).resolve().parents[1]
PROJECT = ACOUSTIC.parent
sys.path.insert(0, str(ACOUSTIC))

from heimdall_ml import dataset, model_input, tonal  # noqa: E402

RATE = tonal.RATE_HZ
SAMPLES = model_input.KWS20_SAMPLES
CLASSES = ("drone", "not_drone")
DRONE, OTHER = 0, 1
ARCH = "ai87kws20netv3"
PRETRAINED = "trained/ai87-kws20_v3-qat8.pth.tar"
NETWORK = "networks/ai87-kws20-v3-hwc.yaml"
MODEL_DIR = PROJECT / "MAX78002" / "model"

DRONE_BOARD = [
    "datasets/Machine learning datasets/minus10deg",
    "datasets/Machine learning datasets/minus20deg",
    "datasets/heimdall_recordings/2026-10-30/heimdall-2026-10-30T14-3*.wav",  # DJI Avata at 1 m and 2 m
]
OTHER_BOARD = ["MAX78002/docs/data/bench_2026-10-23/*silent*/silent.wav"]
DRONE_CLIPS = [
    "datasets/drone_audio/DroneAudioDataset-master/DroneAudioDataset-master/Binary_Drone_Audio/yes_drone",
    "acoustic-sim/audio/drone.wav",
]
OTHER_CLIPS = ["acoustic-sim/audio/crowd.wav"]


def resolve(spec: str) -> list[Path]:
    """A folder (its WAVs), a WAV file or a glob pattern; relative to the project folder."""
    path = Path(spec) if Path(spec).is_absolute() else PROJECT / spec
    if any(ch in spec for ch in "*?["):
        anchor = Path(path.anchor) if Path(spec).is_absolute() else PROJECT
        files = sorted(anchor.glob(str(path.relative_to(anchor)).replace("\\", "/")))
    elif path.is_dir():
        files = sorted(path.rglob("*.wav"))
    else:
        files = [path] if path.exists() else []
    # Not the listening copies that Save WAV writes next to a recording.
    return [f for f in files if f.suffix.lower() == ".wav" and "kHz" not in f.stem]


def source_name(spec: str) -> str:
    path = Path(spec)
    return path.parent.name if any(ch in path.name for ch in "*?[") else path.stem


def to_windows(stream: np.ndarray, hop_s: float) -> np.ndarray:
    """int16 windows of SAMPLES every hop_s, as the firmware window stores the 16 kHz stream."""
    if len(stream) < SAMPLES:
        return np.zeros((0, SAMPLES), np.int16)
    hop = max(1, int(round(hop_s * RATE)))
    view = np.lib.stride_tricks.sliding_window_view(np.asarray(stream, np.float64), SAMPLES)[::hop]
    return model_input.to_int16(view)


def padded_window(clip: np.ndarray) -> np.ndarray:
    """A clip shorter than a window, in the middle of a silent window."""
    out = np.zeros(SAMPLES)
    clip = np.asarray(clip, np.float64)[:SAMPLES]
    start = (SAMPLES - len(clip)) // 2
    out[start:start + len(clip)] = clip
    return model_input.to_int16(out)


class Collector:
    def __init__(self):
        self.x, self.y, self.val, self.group, self.clean, self.padded = [], [], [], [], [], []
        self.groups: list[str] = []
        self.files: dict[str, list[str]] = {}

    def add(self, windows, label, val, group, clean=False, padded=False):
        windows = np.asarray(windows, np.int16).reshape(-1, SAMPLES)
        if len(windows) == 0:
            return
        if group not in self.groups:
            self.groups.append(group)
        n = len(windows)
        self.x.append(windows)
        self.y += [label] * n
        self.val += [val] * n
        self.group += [self.groups.index(group)] * n
        self.clean += [clean] * n
        self.padded += [padded] * n

    def save(self, path: Path):
        np.savez(path, x=np.concatenate(self.x), y=np.array(self.y, np.int8), val=np.array(self.val),
                 group=np.array(self.group, np.int16), clean=np.array(self.clean),
                 padded=np.array(self.padded), groups=np.array(self.groups), files=json.dumps(self.files))


def add_board(collector, specs, label, hop_s):
    """Board recordings, every channel that is not a copy of another, through the firmware decimator."""
    for spec in specs:
        files = resolve(spec)
        if not files:
            print(f"  (no recordings: {spec})")
            continue
        name = f"board {CLASSES[label]} {source_name(spec)}"
        collector.files[name] = [str(f.relative_to(PROJECT)) if f.is_relative_to(PROJECT) else str(f)
                                 for f in files]
        for index, path in enumerate(files):
            val = len(files) >= 2 and index == len(files) - 1
            data, rate = dataset.read_wav(path)
            kept = []
            for channel in range(data.shape[1]):
                if any(np.array_equal(data[:, channel], data[:, other]) for other in kept):
                    continue
                kept.append(channel)
                stream = tonal.to_16k(data[:, channel], rate)
                windows = to_windows(stream, hop_s)
                windows = windows[np.max(np.abs(windows.astype(np.int32)), axis=1) > 0] if len(windows) else windows
                collector.add(windows, label, val, name + (" (held out)" if val else ""))
            print(f"  {name}: {path.name} ch {kept} {'validation' if val else 'train'}")


def add_clips(collector, specs, label, hop_s):
    """Clean 16 kHz clips: long ones by time (the last quarter for validation), short ones by file."""
    for spec in specs:
        files = resolve(spec)
        if not files:
            print(f"  (no clips: {spec})")
            continue
        name = f"clip {CLASSES[label]} {source_name(spec)}"
        for index, path in enumerate(files):
            data, rate = dataset.read_wav(path)
            stream = tonal.to_16k(data.mean(axis=1), rate)
            if len(stream) >= 2 * SAMPLES:
                cut = int(0.75 * len(stream))
                collector.add(to_windows(stream[:cut], hop_s), label, False, name, clean=True)
                collector.add(to_windows(stream[cut:], hop_s), label, True, name + " (held out)", clean=True)
            else:
                val = len(files) >= 5 and index % 5 == 4
                window = padded_window(stream) if len(stream) < SAMPLES else to_windows(stream, hop_s)[:1]
                collector.add(window, label, val, name + (" (held out)" if val else ""), clean=True,
                              padded=len(stream) < SAMPLES)
        print(f"  {name}: {len(files)} file(s)")


def add_speech(collector, root: Path):
    """Google Speech Commands: the words and _unknown_ as speech, _silence_ as noise; speakers split 4:1."""
    if not root.exists():
        print(f"  (no speech: {root})")
        return
    for folder in sorted(p for p in root.iterdir() if p.is_dir()):
        group = "clip not_drone noise" if folder.name == "_silence_" else "clip not_drone speech"
        train, held = [], []
        for path in sorted(folder.glob("*.wav")):
            data, rate = dataset.read_wav(path)
            window = padded_window(tonal.to_16k(data[:, 0], rate))
            (held if zlib.crc32(path.name.split("_")[0].encode()) % 5 == 0 else train).append(window)
        collector.add(np.array(train), OTHER, False, group, clean=True, padded=True)
        collector.add(np.array(held), OTHER, True, group + " (held out)", clean=True, padded=True)
    print(f"  speech and noise clips from {root}")


def command_data(args):
    collector = Collector()
    print("drone:")
    add_board(collector, args.drone, DRONE, args.hop)
    add_clips(collector, args.drone_clips, DRONE, args.hop)
    print("not drone:")
    add_board(collector, args.other, OTHER, args.hop)
    add_clips(collector, args.other_clips, OTHER, args.hop)
    add_speech(collector, args.speech)
    args.work.mkdir(parents=True, exist_ok=True)
    collector.save(args.work / "windows.npz")
    y, val, group = np.array(collector.y), np.array(collector.val), np.array(collector.group)
    for index, name in enumerate(collector.groups):
        print(f"  {np.sum(group == index):6d} windows  {name}")
    print(f"train: {np.sum((y == DRONE) & ~val)} drone, {np.sum((y == OTHER) & ~val)} not drone; "
          f"validation: {np.sum((y == DRONE) & val)} drone, {np.sum((y == OTHER) & val)} not drone")


# ---------------------------------------------------------------- the network

def load_ai8x(root: Path, simulate: bool):
    sys.path.insert(0, str(root / "ai8x-training"))
    import ai8x  # noqa: E402
    ai8x.set_device(87, simulate, False, verbose=False)
    spec = importlib.util.spec_from_file_location("kws20v3", root / "ai8x-training" / "models" / "ai87net-kws20-v3.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return ai8x, module


def make_model(module):
    return module.AI87KWS20Netv3(num_classes=len(CLASSES), num_channels=128, dimensions=(128, 1), bias=False)


def to_tensor(windows_int16: np.ndarray) -> np.ndarray:
    """int16 windows -> (N, 128, 128) int8 network input, exactly as the firmware builds it."""
    return np.stack([model_input.kws20_tensor(model_input.to_int8(w, "peak")) for w in windows_int16])


def mix(rng, signal, other, snr_db):
    power = np.mean(signal ** 2)
    other_power = np.mean(other ** 2)
    if power <= 0 or other_power <= 0:
        return signal
    return signal + other * np.sqrt(power / other_power / 10 ** (snr_db / 10))


class Batches:
    """Training batches: half drone, half not drone, sources equally likely, augmented."""

    def __init__(self, data, seed):
        self.rng = np.random.default_rng(seed)
        self.x, self.y, self.clean, self.padded = data["x"], data["y"], data["clean"], data["padded"]
        train = ~data["val"]
        self.pools = {label: [np.flatnonzero(train & (data["y"] == label) & (data["group"] == g))
                              for g in np.unique(data["group"][train & (data["y"] == label)])]
                      for label in (DRONE, OTHER)}
        groups = data["groups"]
        self.room_noise = np.flatnonzero(train & (data["y"] == OTHER) & np.array(
            [groups[g].startswith("board") for g in data["group"]]))
        self.interferers = np.flatnonzero(train & (data["y"] == OTHER))

    def pick(self, label):
        pools = self.pools[label]
        pool = pools[self.rng.integers(len(pools))]
        return pool[self.rng.integers(len(pool))]

    def window(self, label):
        rng = self.rng
        index = self.pick(label)
        s = self.x[index].astype(np.float64) / 32768.0
        if self.padded[index]:
            s = np.roll(s, rng.integers(-4000, 4001))
        if self.clean[index]:
            # A clean clip as if through the board: a slight tilt and the board's room noise.
            s = s + rng.uniform(-0.5, 0.3) * np.concatenate(([0.0], s[:-1]))
            if len(self.room_noise):
                s = mix(rng, s, self.x[rng.choice(self.room_noise)] / 32768.0, rng.uniform(15.0, 40.0))
        if label == DRONE and rng.random() < 0.5:
            s = mix(rng, s, self.x[rng.choice(self.interferers)] / 32768.0, rng.uniform(0.0, 20.0))
        elif label == OTHER and rng.random() < 0.25:
            s = mix(rng, s, self.x[rng.choice(self.interferers)] / 32768.0, rng.uniform(-5.0, 10.0))
        peak = np.max(np.abs(s))
        if peak >= 0.99:
            s = s * (0.99 / peak)
        return model_input.kws20_tensor(model_input.to_int8(model_input.to_int16(s), "peak"))

    def __call__(self, size):
        labels = np.array([DRONE, OTHER] * (size // 2), dtype=np.int64)
        return np.stack([self.window(label) for label in labels]), labels


def evaluate(torch, model, tensors, labels, groups, group_names, scale, batch=256):
    model.eval()
    predictions = []
    with torch.no_grad():
        for start in range(0, len(tensors), batch):
            inputs = torch.from_numpy(tensors[start:start + batch].astype(np.float32) / scale)
            predictions.append(model(inputs).argmax(dim=1).numpy())
    predictions = np.concatenate(predictions)
    rows = {}
    for g in np.unique(groups):
        mask = groups == g
        rows[str(group_names[g])] = {"windows": int(mask.sum()),
                                     "correct": float(np.mean(predictions[mask] == labels[mask]))}
    recall = [np.mean([r["correct"] for name, r in rows.items() if name.split()[1] == CLASSES[c]])
              for c in (DRONE, OTHER)]
    return float(np.mean(recall)), rows, predictions


def report(title, score, rows):
    print(f"{title}: balanced accuracy {100 * score:.1f}%")
    for name, row in rows.items():
        print(f"    {100 * row['correct']:5.1f}% of {row['windows']:5d}  {name}")


def validation_set(data):
    val = data["val"]
    return to_tensor(data["x"][val]), data["y"][val].astype(np.int64), data["group"][val], data["groups"]


def command_train(args):
    import torch
    torch.manual_seed(args.seed)
    ai8x, module = load_ai8x(args.ai8x, simulate=False)
    data = dict(np.load(args.work / "windows.npz"))
    model = make_model(module)
    state = torch.load(args.ai8x / "ai8x-synthesis" / PRETRAINED, map_location="cpu")["state_dict"]
    state = {k.removeprefix("module."): v for k, v in state.items() if not k.startswith("module.fc.")}
    missing, unexpected = model.load_state_dict(state, strict=False)
    # Newer ai8x layers add buffers that the 2023 checkpoint predates; at 0 they keep its behaviour.
    newer = ("activation_threshold", "final_scale", "clamp_activation")
    assert not unexpected and all(k.startswith("fc.") or k.endswith(newer) for k in missing), (missing, unexpected)
    ai8x.initiate_qat(model, {"weight_bits": 8, "shift_quantile": 1.0})

    val_tensors, val_labels, val_groups, group_names = validation_set(data)
    batches = Batches(data, args.seed)
    loss_fn = torch.nn.CrossEntropyLoss()
    best = (-1.0, None, 0, None)
    plan = [("head", args.head_epochs, args.head_lr), ("all", args.epochs, args.lr)]
    epoch = 0
    for stage, epochs, lr in plan:
        weights = [(name, p) for name, p in model.named_parameters() if name.endswith((".op.weight", ".op.bias"))]
        for name, parameter in weights:
            parameter.requires_grad = stage == "all" or name.startswith("fc.")
        optimizer = torch.optim.Adam([p for _, p in weights if p.requires_grad], lr=lr)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, max(1, epochs * args.steps), lr / 30)
        for _ in range(epochs):
            epoch += 1
            started = time.time()
            model.train()
            total = 0.0
            for _ in range(args.steps):
                inputs, labels = batches(args.batch)
                inputs = torch.from_numpy(inputs.astype(np.float32) / 128.0)
                loss = loss_fn(model(inputs), torch.from_numpy(labels))
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                scheduler.step()
                total += float(loss)
            score, rows, _ = evaluate(torch, model, val_tensors, val_labels, val_groups, group_names, 128.0)
            worst = min(r["correct"] for r in rows.values())
            print(f"epoch {epoch:2d} ({stage}) loss {total / args.steps:.3f}  validation {100 * score:.1f}% "
                  f"(worst source {100 * worst:.1f}%)  {time.time() - started:.0f} s", flush=True)
            if score > best[0]:
                best = (score, {k: v.detach().clone() for k, v in model.state_dict().items()}, epoch, rows)
    score, state, best_epoch, rows = best
    report(f"best epoch {best_epoch}", score, rows)
    torch.save({"epoch": best_epoch, "arch": ARCH, "state_dict": {f"module.{k}": v for k, v in state.items()},
                "extras": {"best_top1": 100 * score, "classes": list(CLASSES), "input": "peak int8, kws20"}},
               args.work / "drone-qat8.pth.tar")
    (args.work / "train_report.json").write_text(json.dumps({"epoch": best_epoch, "score": score, "rows": rows},
                                                            indent=2))


def command_quantize(args):
    import torch
    synthesis = args.ai8x / "ai8x-synthesis"
    subprocess.run([sys.executable, "quantize.py", str(args.work / "drone-qat8.pth.tar"),
                    str(args.work / "drone-qat8-q.pth.tar"), "--device", "MAX78002"], cwd=synthesis, check=True)
    _, module = load_ai8x(args.ai8x, simulate=True)
    import ai8x
    model = make_model(module)
    state = torch.load(args.work / "drone-qat8-q.pth.tar", map_location="cpu")["state_dict"]
    model.load_state_dict({k.removeprefix("module."): v for k, v in state.items()})
    ai8x.update_model(model)
    data = dict(np.load(args.work / "windows.npz"))
    val_tensors, val_labels, val_groups, group_names = validation_set(data)
    score, rows, _ = evaluate(torch, model, val_tensors, val_labels, val_groups, group_names, 1.0)
    report("8-bit network (as on the MAX78002)", score, rows)
    (args.work / "quantized_report.json").write_text(json.dumps({"score": score, "rows": rows}, indent=2))
    return model, data


def write_model_config(path: Path, name: str):
    path.write_text(f"""/* Written by acoustic-sim/scripts/train_drone_cnn.py (MAX78002/docs/CLASSIFIER.md). */
#ifndef MODEL_CONFIG_H
#define MODEL_CONFIG_H
#define MODEL_NAME "{name}"
#define MODEL_SAMPLE_RATE_HZ 16000
#define MODEL_INPUT_CHANNEL 0
#define MODEL_INPUT_SAMPLES 16384
#define MODEL_INPUT_LAYOUT MODEL_LAYOUT_KWS20
#define MODEL_INPUT_SCALE CLASSIFIER_SCALE_PEAK
#define MODEL_INPUT_GAIN 1.0f
#define MODEL_NUM_CLASSES 2
#define MODEL_CLASS_LABELS {{ "{CLASSES[0]}", "{CLASSES[1]}" }}
#define MODEL_DRONE_CLASS {DRONE}
#define MODEL_OUTPUT_FRACTION_BITS 14
#define MODEL_CNN_CLOCK_SOURCE MXC_S_GCR_PCLKDIV_CNNCLKSEL_ISO
#define MODEL_CNN_CLOCK_DIVIDER MXC_S_GCR_PCLKDIV_CNNCLKDIV_DIV1
#endif
""", encoding="utf-8")


def hex_words(path: Path) -> list[int]:
    return [int(w, 16) for w in re.findall(r"0x([0-9a-fA-F]{8})", path.read_text())]


def write_selftest(model_dir: Path, generated: Path, samples: np.ndarray, loaded: np.ndarray, script: str):
    """model_selftest.h for classifier.c's known-answer test at boot.

    samples: the synthesis sample as the firmware holds its input (int8, before its loader);
    loaded: the 32-bit words the firmware's loader writes for it, in the order of sampledata.h."""
    # A failed check below must not leave the known answer of the previous network.
    (model_dir / "model_selftest.h").unlink(missing_ok=True)
    for name in ("cnn.c", "cnn.h", "weights.h"):
        if (generated / name).read_bytes() != (model_dir / name).read_bytes():
            raise SystemExit(f"{model_dir / name} is not the network in {generated}: run synth again")
    if hex_words(generated / "sampledata.h") != [int(w) for w in loaded]:
        raise SystemExit("the firmware's input loader does not give the words of sampledata.h: check the layout")
    # sampleoutput.h: address, mask, count, the outputs, then 0.
    words = hex_words(generated / "sampleoutput.h")
    address, mask, count = words[:3]
    if mask != 0xFFFFFFFF or count != len(CLASSES) or words[3 + count:] != [0]:
        raise SystemExit(f"sampleoutput.h is not one block of {len(CLASSES)} outputs: {words}")
    unload = re.search(r"int cnn_unload\(.*?\) 0x([0-9a-fA-F]{8});(.*?)return", (model_dir / "cnn.c").read_text(), re.S)
    if unload is None or int(unload.group(1), 16) != address or unload.group(2).count("*out_buf++") != count:
        raise SystemExit("cnn_unload does not read the outputs that sampleoutput.h checks")
    outputs = [w - (1 << 32) if w >= 1 << 31 else w for w in words[3:3 + count]]
    name = re.search(r'#define MODEL_NAME "([^"]+)"', (model_dir / "model_config.h").read_text()).group(1)
    values = np.asarray(samples, dtype=np.int8).reshape(-1)
    rows = [", ".join(str(int(v)) for v in values[i:i + 32]) for i in range(0, len(values), 32)]
    body = ", \\\n    ".join(rows)
    (model_dir / "model_selftest.h").write_text(f"""/* Written by acoustic-sim/scripts/{script} (MAX78002/docs/CLASSIFIER.md): the synthesis sample
 * as the firmware holds it before its loader, and the outputs of the 8-bit simulation for it
 * (sampleoutput.h). classifier.c runs it at boot; it belongs to this cnn.c and weights.h only. */
#ifndef MODEL_SELFTEST_H
#define MODEL_SELFTEST_H
#define MODEL_SELFTEST_NAME "{name}"
#define MODEL_SELFTEST_OUTPUT {{ {", ".join(str(v) for v in outputs)} }}
#define MODEL_SELFTEST_INPUT {{ \\
    {body} \\
}}
#endif
""", encoding="utf-8")
    print(f"known answer in {model_dir / 'model_selftest.h'}: outputs {outputs}")


def selftest(args, sample: np.ndarray):
    """The (128 channels, 128 steps) sample back in window order, through the kws20 layout."""
    window = np.asarray(sample, dtype=np.int8).T.reshape(-1)
    loaded = model_input.kws20_layout(window).view("<u4")
    write_selftest(MODEL_DIR, args.work / "synth" / "heimdall_drone", window, loaded, Path(__file__).name)


def command_synth(args, model=None, data=None):
    import torch
    if model is None:
        model, data = command_quantize(args)
    val = data["val"] & (data["y"] == DRONE)
    sample = to_tensor(data["x"][val][:1])[0]
    np.save(args.work / "sample_drone.npy", sample.astype(np.int64))
    synthesis = args.ai8x / "ai8x-synthesis"
    out = args.work / "synth"
    subprocess.run([sys.executable, "ai8xize.py", "--test-dir", str(out), "--prefix", "heimdall_drone",
                    "--checkpoint-file", str(args.work / "drone-qat8-q.pth.tar"), "--config-file", NETWORK,
                    "--sample-input", str(args.work / "sample_drone.npy"), "--device", "MAX78002",
                    "--softmax", "--overwrite", "--no-version-check"], cwd=synthesis, check=True)
    generated = out / "heimdall_drone"
    header = (generated / "cnn.h").read_text()
    if re.search(r"#define\s+CNN_INFERENCE_TIMER", header):
        raise SystemExit("cnn.h defines CNN_INFERENCE_TIMER: synthesize without --timer")
    # The generator's own expected output for the sample, against the 8-bit simulation in this script.
    expected = re.findall(r"0x([0-9a-fA-F]{8})", (generated / "sampleoutput.h").read_text())
    with torch.no_grad():
        model.eval()
        simulated = model(torch.from_numpy(sample[None].astype(np.float32))).numpy()[0]
    print(f"sample: 8-bit simulation {simulated}, sampleoutput.h words {expected[:6]}")
    MODEL_DIR.mkdir(exist_ok=True)
    for name in ("cnn.c", "cnn.h", "weights.h"):
        shutil.copy2(generated / name, MODEL_DIR / name)
    write_model_config(MODEL_DIR / "model_config.h", f"drone-{date.today().isoformat()}")
    selftest(args, sample)
    print(f"model in {MODEL_DIR}: cnn.c, cnn.h, weights.h, model_config.h, model_selftest.h. Build and flash.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("data", "train", "quantize", "synth", "selftest", "all"))
    parser.add_argument("--work", type=Path, default=Path.home() / "ai8x" / "work" / "drone",
                        help="folder for the windows, checkpoints and reports")
    parser.add_argument("--ai8x", type=Path, default=Path.home() / "ai8x",
                        help="folder with ai8x-training and ai8x-synthesis")
    parser.add_argument("--drone", nargs="*", default=DRONE_BOARD, help="board recordings with the drone")
    parser.add_argument("--other", nargs="*", default=OTHER_BOARD, help="board recordings without a drone")
    parser.add_argument("--drone-clips", nargs="*", default=DRONE_CLIPS, help="clean drone clips")
    parser.add_argument("--other-clips", nargs="*", default=OTHER_CLIPS, help="clean clips of other sounds")
    parser.add_argument("--speech", type=Path, default=Path.home() / "ai8x" / "data" / "speech_commands",
                        help="Google Speech Commands test set (not drone)")
    parser.add_argument("--hop", type=float, default=0.25, help="window step in s for long recordings")
    parser.add_argument("--epochs", type=int, default=10, help="epochs of the whole network")
    parser.add_argument("--head-epochs", type=int, default=3, help="epochs of the output layer alone first")
    parser.add_argument("--steps", type=int, default=100, help="batches per epoch")
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--head-lr", type=float, default=2e-3)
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
        selftest(args, np.load(args.work / "sample_drone.npy"))


if __name__ == "__main__":
    main()
