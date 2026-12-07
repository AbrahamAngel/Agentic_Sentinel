"""
collect_csi.py -- real-time ESP32 CSI + webcam recorder with key-press labels.

What it does (one laptop clock stamps everything):
  * CSI thread   : reads CSI_DATA lines from the receiver ESP32 over USB serial,
                   adds laptop time and the current label state, saves to csi.csv
  * Camera thread: grabs webcam frames (default 10 per second), saves JPEGs and
                   frames.csv with laptop time and label state   (optional)
  * Labels       : key presses (in the live plot window) change the label state;
                   every press is also saved to events.csv
  * Live plot    : amplitude heatmap (time x subcarrier) and mean amplitude, so
                   you can show the panel the CSI changing in real time

Run examples
  python collect_csi.py --port COM5 --out data/s01 --cam 0 --plot
  python collect_csi.py --port /dev/ttyUSB0 --out data/s01 --no-cam --plot
  python collect_csi.py --replay sample_lines.txt --out test_run --no-cam --no-plot   (test, no hardware)

Keys (click the plot window first)
  0 / 1 / 2   number of people in the room
  w           person walking           s   person still
  m           machine on/off toggle
  f           flame on/off toggle      k   smoke on/off toggle
  q           stop and save

Close the idf.py monitor and csi_data_read_parse.py before running: only one
program can use the serial port.
"""
import argparse, csv, json, os, re, threading, time, queue
from collections import deque

import numpy as np

STATE = {"people": 0, "moving": 0, "machine": 0, "flame": 0, "smoke": 0}
STATE_LOCK = threading.Lock()
STOP = threading.Event()
PLOT_BUF = deque(maxlen=300)          # latest amplitude vectors for the live plot
PLOT_LOCK = threading.Lock()
STATS = {"last_t": 0.0, "rows": 0, "frames": 0, "bad": 0, "len_seen": set(), "last_rows": 0}

ARRAY_RE = re.compile(r"\[([-0-9,\s]+)\]")


def parse_csi_line(line, header=None):
    """Return dict(seq, rssi, channel, local_ts, length, values) or None.
    Works with the esp-csi csi_recv output: CSI_DATA,<fields...>,"[...]"."""
    if "CSI_DATA" not in line:
        return None
    m = ARRAY_RE.search(line)
    if not m:
        return None
    try:
        values = [int(v) for v in m.group(1).split(",") if v.strip() != ""]
    except ValueError:
        return None
    head = line[: m.start()]
    try:
        fields = next(csv.reader([head], skipinitialspace=True))
    except Exception:
        return None
    rec = {"values": values, "length": len(values), "seq": "", "rssi": "", "channel": "", "local_ts": ""}
    if header:
        idx = {name: i for i, name in enumerate(header)}
        def get(name):
            i = idx.get(name)
            return fields[i] if i is not None and i < len(fields) else ""
        rec["seq"], rec["rssi"] = get("id"), get("rssi")
        rec["channel"], rec["local_ts"] = get("channel"), get("local_timestamp")
    else:  # fallback to the usual esp-csi layout
        def get(i):
            return fields[i] if i < len(fields) else ""
        rec["seq"], rec["rssi"], rec["channel"], rec["local_ts"] = get(1), get(3), get(16), get(18)
    return rec


def amplitude(values):
    """values = imag, real, imag, real ... ; returns amplitude per subcarrier.
    The first two pairs of an ESP32 line are invalid, so they are dropped here (plot only)."""
    a = np.asarray(values, dtype=float)[4:]
    if len(a) % 2:
        a = a[:-1]
    imag, real = a[0::2], a[1::2]
    return np.sqrt(imag ** 2 + real ** 2)


def line_source(args):
    """Yields text lines from the serial port, or from a replay file."""
    if args.replay:
        with open(args.replay) as f:
            for ln in f:
                yield ln
                time.sleep(1.0 / args.replay_rate)
        STOP.set()
        return
    import serial
    ser = serial.Serial(args.port, args.baud, timeout=1)
    ser.reset_input_buffer()
    try:
        while not STOP.is_set():
            raw = ser.readline()
            if raw:
                yield raw.decode("utf-8", errors="ignore")
    finally:
        ser.close()


def csi_thread(args, out_dir):
    path = os.path.join(out_dir, "csi.csv")
    header = None
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t_laptop", "seq", "rssi", "channel", "local_ts", "len",
                    "people", "moving", "machine", "flame", "smoke", "data"])
        for line in line_source(args):
            if STOP.is_set():
                break
            t = time.time()
            if line.startswith("type,") or line.startswith("CSI_DATA,id") or ",local_timestamp," in line:
                header = [h.strip() for h in line.strip().split(",")]
                if header[0] != "type":
                    header = ["type"] + header[1:] if header[0] == "CSI_DATA" else header
                continue
            rec = parse_csi_line(line, header)
            if rec is None:
                continue
            if rec["length"] not in (128, 256, 384):   # truncated / corrupted serial line
                STATS["bad"] += 1
                continue
            STATS["len_seen"].add(rec["length"])
            STATS["last_t"] = time.time()
            if args.keep and rec["length"] >= args.keep:
                rec["values"] = rec["values"][: args.keep]
            with STATE_LOCK:
                s = dict(STATE)
            w.writerow([f"{t:.6f}", rec["seq"], rec["rssi"], rec["channel"], rec["local_ts"], rec["length"],
                        s["people"], s["moving"], s["machine"], s["flame"], s["smoke"],
                        json.dumps(rec["values"], separators=(",", ":"))])
            STATS["rows"] += 1
            if STATS["rows"] % 200 == 0:
                f.flush()
            with PLOT_LOCK:
                PLOT_BUF.append(amplitude(rec["values"]))


def camera_thread(args, out_dir):
    import cv2
    cap = cv2.VideoCapture(args.cam)
    if not cap.isOpened():
        print("WARNING: webcam could not be opened; recording CSI only.")
        return
    fdir = os.path.join(out_dir, "frames")
    os.makedirs(fdir, exist_ok=True)
    period = 1.0 / args.fps
    nxt = time.time()
    with open(os.path.join(out_dir, "frames.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t_laptop", "file", "people", "moving", "machine", "flame", "smoke"])
        while not STOP.is_set():
            ok, img = cap.read()
            t = time.time()
            if not ok:
                time.sleep(0.05)
                continue
            if t < nxt:
                continue
            nxt = t + period
            name = f"f_{t:.3f}.jpg"
            cv2.imwrite(os.path.join(fdir, name), img)
            with STATE_LOCK:
                s = dict(STATE)
            w.writerow([f"{t:.6f}", name, s["people"], s["moving"], s["machine"], s["flame"], s["smoke"]])
            STATS["frames"] += 1
    cap.release()


def set_label(key, events_writer, events_file):
    changed = False
    with STATE_LOCK:
        if key in ("0", "1", "2"):
            STATE["people"] = int(key)
            if key == "0":
                STATE["moving"] = 0
            changed = True
        elif key == "w":
            STATE["moving"] = 1
            if STATE["people"] == 0:
                STATE["people"] = 1
            changed = True
        elif key == "s":
            STATE["moving"] = 0
            if STATE["people"] == 0:
                STATE["people"] = 1
            changed = True
        elif key in ("m", "f", "k"):
            name = {"m": "machine", "f": "flame", "k": "smoke"}[key]
            STATE[name] = 1 - STATE[name]
            changed = True
        snap = dict(STATE)
    if changed:
        events_writer.writerow([f"{time.time():.6f}", key] + [snap[k] for k in ("people", "moving", "machine", "flame", "smoke")])
        events_file.flush()
        print("label ->", snap)
    return changed


def terminal_label_loop(events_writer, events_file):
    print("Type a key then Enter (0/1/2 w s m f k, q to quit):")
    while not STOP.is_set():
        try:
            k = input().strip().lower()
        except EOFError:
            break
        if k == "q":
            STOP.set()
            break
        if k:
            set_label(k[0], events_writer, events_file)


def run_plot(events_writer, events_file):
    import matplotlib.pyplot as plt
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), gridspec_kw={"height_ratios": [3, 1.2]})
    fig.subplots_adjust(left=0.09, right=0.92, top=0.94, bottom=0.12, hspace=0.45)
    img = ax1.imshow(np.zeros((10, 64)), aspect="auto", origin="lower", cmap="viridis")
    ax1.set_title("Heatmap: CSI amplitude  |H| = sqrt(imag^2 + real^2)")
    ax1.set_xlabel("subcarrier index (frequency)")
    ax1.set_ylabel("packet number (newest at top)")
    cb = fig.colorbar(img, ax=ax1, pad=0.01); cb.set_label("amplitude")
    line, = ax2.plot([], [])
    ax2.set_title("Graph: average amplitude of all subcarriers, per packet")
    ax2.set_xlabel("packet number (latest 300 packets)"); ax2.set_ylabel("mean amplitude")
    ax2.grid(alpha=0.3)
    txt = fig.text(0.01, 0.01, "", fontsize=9)

    def on_key(ev):
        if ev.key == "q":
            STOP.set()
        elif ev.key:
            set_label(ev.key.lower(), events_writer, events_file)
    fig.canvas.mpl_connect("key_press_event", on_key)
    fig.canvas.mpl_connect("close_event", lambda e: STOP.set())
    last = time.time(); last_rows = 0
    while not STOP.is_set():
        with PLOT_LOCK:
            buf = list(PLOT_BUF)
        if len(buf) > 5:
            width = min(len(a) for a in buf)
            m = np.array([a[:width] for a in buf])
            img.set_data(m); img.set_extent([0, width, 0, len(m)])
            img.set_clim(float(np.percentile(m[m > 0], 2)) if (m > 0).any() else 0, float(np.percentile(m, 99)) + 1e-6)
            mean = m.mean(axis=1)
            line.set_data(range(len(mean)), mean)
            ax2.set_xlim(0, len(mean)); ax2.set_ylim(float(mean.min()) * 0.9, float(mean.max()) * 1.1 + 1e-6)
        now = time.time()
        rate = (STATS["rows"] - last_rows) / max(now - last, 1e-6)
        last, last_rows = now, STATS["rows"]
        with STATE_LOCK:
            s = dict(STATE)
        idle = (now - STATS["last_t"]) if STATS["last_t"] else 0.0
        if idle > 2:
            txt.set_color("red")
            print(f"WARNING: no CSI packets for {idle:.0f} s -- check the sender's power / the receiver cable")
            txt.set_text(f"NO DATA for {idle:.0f} s -- check sender power and receiver cable.   rows {STATS['rows']}")
            plt.pause(0.6)
            continue
        txt.set_color("black")
        txt.set_text(f"rows {STATS['rows']}  rate {rate:.0f}/s  bad {STATS['bad']}  len {sorted(STATS['len_seen'])}  frames {STATS['frames']}  label {s}")
        plt.pause(0.6)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", help="serial port of the receiver ESP32 (COM5, /dev/ttyUSB0)")
    ap.add_argument("--baud", type=int, default=921600)
    ap.add_argument("--out", required=True, help="output folder for this session")
    ap.add_argument("--cam", type=int, default=0, help="webcam index")
    ap.add_argument("--fps", type=float, default=10)
    ap.add_argument("--no-cam", action="store_true")
    ap.add_argument("--plot", dest="plot", action="store_true", default=True)
    ap.add_argument("--no-plot", dest="plot", action="store_false")
    ap.add_argument("--keep", type=int, default=128,
                    help="values kept per reading. 128 = the first part (LLTF, 64 subcarriers) of a 256/384-value line")
    ap.add_argument("--replay", help="text file of CSI_DATA lines, for testing without hardware")
    ap.add_argument("--replay-rate", type=float, default=200)
    args = ap.parse_args()
    if not args.port and not args.replay:
        ap.error("give --port, or --replay for a test")
    os.makedirs(args.out, exist_ok=True)
    ef = open(os.path.join(args.out, "events.csv"), "w", newline="")
    ew = csv.writer(ef)
    ew.writerow(["t_laptop", "key", "people", "moving", "machine", "flame", "smoke"])
    ew.writerow([f"{time.time():.6f}", "start"] + [STATE[k] for k in ("people", "moving", "machine", "flame", "smoke")])

    threads = [threading.Thread(target=csi_thread, args=(args, args.out), daemon=True)]
    if not args.no_cam:
        threads.append(threading.Thread(target=camera_thread, args=(args, args.out), daemon=True))
    for t in threads:
        t.start()
    print("Recording to", args.out, "-- press q to stop.")
    try:
        if args.plot:
            run_plot(ew, ef)
        else:
            if args.replay:
                while not STOP.is_set():
                    time.sleep(0.2)
            else:
                terminal_label_loop(ew, ef)
    except KeyboardInterrupt:
        pass
    STOP.set()
    for t in threads:
        t.join(timeout=3)      # lets csi.csv flush and close, so the last rows are saved
    ew.writerow([f"{time.time():.6f}", "stop"] + [STATE[k] for k in ("people", "moving", "machine", "flame", "smoke")])
    ef.close()
    print(f"Done. CSI rows: {STATS['rows']}, frames: {STATS['frames']}, bad lines: {STATS['bad']}, len values seen: {sorted(STATS['len_seen'])}")
    if STATS["len_seen"] and not STATS["len_seen"] <= {128, 256}:
        print("NOTE: len is not 128 or 256. 384 means the link is running at 40 MHz; set both boards to HT20.")


if __name__ == "__main__":
    main()