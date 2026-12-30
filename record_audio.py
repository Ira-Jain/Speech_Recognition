import serial
import numpy as np
from scipy.io.wavfile import write
import time
import os

PORT = "COM7"
BAUD_RATE = 921600          # must match Serial.begin() on the ESP32
SAMPLE_RATE = 16000
NUM_SAMPLES = 32000
EXPECTED_BYTES = NUM_SAMPLES * 2

CROP_SAMPLES = 16000        # 1 s output clips
NO_CROP_LABELS = {"noise"}  # these stay 2 s; Edge Impulse windows them itself


def auto_crop(audio, length=CROP_SAMPLES):
    """Return the 1 s stretch of the clip with the most energy (i.e. where the word is)."""
    energy = audio.astype(np.float64) ** 2
    csum = np.concatenate(([0.0], np.cumsum(energy)))
    window_energy = csum[length:] - csum[:-length]   # energy of every 1 s window
    start = int(np.argmax(window_energy))

    # Centre the word in the window (using the energy "centre of mass")
    seg = energy[start:start + length]
    centre = start + int(np.sum(np.arange(length) * seg) / max(np.sum(seg), 1e-9))
    start = min(max(centre - length // 2, 0), len(audio) - length)
    return audio[start:start + length], start


def wait_for_ready(ser, timeout=20):
    """Wait for the ESP32 to report READY (or an error)."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        line = ser.readline().decode("utf-8", errors="ignore").strip()
        if line:
            print("ESP32:", line)
        if line == "READY":
            return True
        if line == "I2S_ERROR":
            print("ERROR: Microphone initialization failed.")
            return False
        if line == "MEM_ERROR":
            print("ERROR: ESP32 could not allocate the audio buffer.")
            return False
    print("ESP32 did not send READY.")
    return False


def record_clip(ser):
    """Ask the ESP32 for one clip and return it as int16 samples (or None)."""
    ser.reset_input_buffer()      # drop all queued READY lines
    ser.write(b"R")

    # Wait for the REC and DATA markers, skipping any text lines
    deadline = time.time() + 10
    while True:
        if time.time() > deadline:
            print("ERROR: no DATA marker received.")
            return None
        line = ser.readline().strip()
        if line == b"REC":
            print(">>> SPEAK NOW (2 s) <<<")
        elif line == b"DATA":
            break

    audio_bytes = bytearray()
    while len(audio_bytes) < EXPECTED_BYTES:
        chunk = ser.read(EXPECTED_BYTES - len(audio_bytes))
        if not chunk:
            break
        audio_bytes.extend(chunk)

    if len(audio_bytes) != EXPECTED_BYTES:
        print(f"ERROR: got {len(audio_bytes)} bytes, expected {EXPECTED_BYTES}.")
        return None

    return np.frombuffer(audio_bytes, dtype=np.int16)


def main():
    label = input("Label for these recordings (e.g. on, off, temperature, humidity, noise): ").strip().lower()
    if not label:
        label = "audio"

    crop = label not in NO_CROP_LABELS
    out_dir = os.path.join("recordings", label)
    raw_dir = os.path.join("recordings_raw", label)   # untouched 2 s originals, as a backup
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(raw_dir, exist_ok=True)
    print(f"Clips will be saved as {'1 s (auto-cropped)' if crop else '2 s (no crop)'}.")

    print("Connecting to ESP32...")
    ser = serial.Serial(PORT, BAUD_RATE, timeout=2)

    # Allow the ESP32 to reset and initialize
    time.sleep(3)

    print("Waiting for ESP32...")
    if not wait_for_ready(ser):
        ser.close()
        raise SystemExit

    print("\nESP32 is ready!")

    count = 0
    try:
        while True:
            cmd = input(f"\n[{label}] Press ENTER to record, or type q to quit: ").strip().lower()
            if cmd == "q":
                break

            audio = record_clip(ser)
            if audio is None:
                continue

            peak = int(np.max(np.abs(audio)))
            print(f"Peak level: {peak} ({100 * peak / 32767:.1f}% of full scale)")
            if peak >= 32000:
                print("  Warning: clipping - raise SHIFT on the ESP32 or speak further away.")
            elif peak < 3000:
                print("  Warning: very quiet - lower SHIFT on the ESP32 or speak closer.")

            name = f"{label}_{int(time.time() * 1000)}.wav"
            write(os.path.join(raw_dir, name), SAMPLE_RATE, audio)

            if crop:
                clip, start = auto_crop(audio)
                if start == 0 or start == NUM_SAMPLES - CROP_SAMPLES:
                    print("  Note: word was at the very edge of the recording - may be cut off. Re-record if unsure.")
            else:
                clip = audio

            filename = os.path.join(out_dir, name)
            write(filename, SAMPLE_RATE, clip)
            count += 1
            print(f"Saved: {filename}  (duration {len(clip) / SAMPLE_RATE:.1f} s, clip #{count})")
    finally:
        ser.close()
        print(f"\nDone. {count} clip(s) saved in {out_dir}")


if __name__ == "__main__":
    main()
    