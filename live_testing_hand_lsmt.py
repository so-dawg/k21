import cv2
import numpy as np
import mediapipe as mp
from pathlib import Path
from datetime import datetime
import json
import os
import time
from collections import deque

# ============================================================
# CONFIGURATION
# ============================================================
BASE = Path("/home/so-dawg/Projects/k21/")
SAVE_DIR = BASE / "Data/captured_landmarks"
BASE_RAW_DIR = BASE / "Data/raw_videos"
BASE_SPLIT_DIR = BASE / "Data/split_videos"

# Camera settings
CAMERA_WIDTH = 1280
CAMERA_HEIGHT = 720
CAMERA_FPS = 30
CAMERA_FOURCC = "MJPG"  # camera format: compressed, fits USB 2.0 at 720p
CAMERA_INDEX_PREFERENCE = [2, 0, 1]  # Brio first, then built-in

# Display settings
DISPLAY_WIDTH = 1600
DISPLAY_HEIGHT = 900

# Recording settings
# The video fps is taken from the real capture rate when recording starts.
# A fixed 30 fps here would make slow captures play back too fast.
RECORDING_FPS = 30  # fallback when the capture rate cannot be measured
RECORDING_FOURCC = cv2.VideoWriter_fourcc(*"mp4v")
RECORDING_DURATION = 5  # Auto-stop after this many seconds

# Countdown settings
COUNTDOWN_SECONDS = 2

# Auto-next settings
AUTO_NEXT_DELAY = 0  # Wait 5 seconds after recording, then auto-start next sample

# Color settings for landmarks
COLORS = {
    "pose": (0, 255, 0),  # Green
    "face": (255, 255, 0),  # Cyan
    "left_hand": (255, 0, 0),  # Blue
    "right_hand": (0, 0, 255),  # Red
}

# Toggles
SHOW_POSE = True
SHOW_FACE = True
SHOW_LEFT_HAND = True
SHOW_RIGHT_HAND = True

# Recording states
is_recording = False
is_countdown = False
countdown_start_time = 0
countdown_current = COUNTDOWN_SECONDS
recording_start_time = 0
video_writer = None
current_filename = None

# Rolling capture-rate estimate (last N frame timestamps)
frame_times = deque(maxlen=30)

# Auto-next states
auto_next_timer = 0
auto_next_active = False

# Recording session variables
current_class_name = ""
current_sample_number = 1
total_samples_to_record = 0
samples_completed = 0
RAW_VIDEO_DIR = None
SPLIT_VIDEO_DIR = None

# UI state
show_continue_prompt = False
waiting_for_response = False
session_active = True

# ============================================================
# INITIALIZE MEDIAPIPE
# ============================================================
mp_holistic = mp.solutions.holistic
mp_drawing = mp.solutions.drawing_utils

holistic = mp_holistic.Holistic(
    static_image_mode=False,
    model_complexity=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5,
    enable_segmentation=False,
)


# ============================================================
# HELPER FUNCTIONS
# ============================================================
def configure_camera(cam):
    """Request the streaming format. FOURCC must come before the size."""
    cam.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*CAMERA_FOURCC))
    cam.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
    cam.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
    cam.set(cv2.CAP_PROP_FPS, CAMERA_FPS)
    try:
        cam.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    except cv2.error:
        pass


def capture_fps():
    """Estimate the real capture rate from recent frame timestamps."""
    if len(frame_times) >= 2:
        elapsed = frame_times[-1] - frame_times[0]
        if elapsed > 0:
            return (len(frame_times) - 1) / elapsed
    return float(RECORDING_FPS)


def writer_fps():
    """FPS to stamp on the video so playback matches real time."""
    return max(1.0, min(capture_fps(), 60.0))


def get_next_sample_number(class_name, class_dir):
    """Get the next available sample number for a class"""
    if not class_dir.exists():
        return 1

    existing_raw = list(class_dir.glob(f"{class_name}_*.mp4"))

    numbers = []
    for f in existing_raw:
        name = f.stem
        parts = name.split("_")
        if len(parts) >= 2:
            try:
                num = int(parts[-1])
                numbers.append(num)
            except:
                pass

    if numbers:
        return max(numbers) + 1
    return 1


def setup_recording_session():
    global current_class_name, total_samples_to_record, current_sample_number
    global samples_completed
    global RAW_VIDEO_DIR, SPLIT_VIDEO_DIR

    print("\n" + "=" * 50)
    print("SETUP RECORDING SESSION")
    print("=" * 50)

    current_class_name = input("Enter class name (e.g., 'pen', 'book'): ").strip()
    if not current_class_name:
        current_class_name = "unknown"

    # Create class-specific folders
    RAW_VIDEO_DIR = BASE_RAW_DIR / current_class_name
    SPLIT_VIDEO_DIR = BASE_SPLIT_DIR / current_class_name

    RAW_VIDEO_DIR.mkdir(parents=True, exist_ok=True)
    SPLIT_VIDEO_DIR.mkdir(parents=True, exist_ok=True)

    print(f"📁 Videos will be saved to: {RAW_VIDEO_DIR}")

    current_sample_number = get_next_sample_number(current_class_name, RAW_VIDEO_DIR)
    samples_completed = 0
    print(f"Next available number: {current_sample_number}")

    while True:
        try:
            total_samples_to_record = int(
                input("How many samples to record? (e.g., 5, 10): ").strip()
            )
            if total_samples_to_record > 0:
                break
        except ValueError:
            print("Please enter a valid number")

    print(
        f"\n✅ Ready! Recording {total_samples_to_record} samples for '{current_class_name}'"
    )
    print(f"   Recording duration: {RECORDING_DURATION} seconds")
    print(f"   Auto-next delay: {AUTO_NEXT_DELAY} seconds (press N to stop)")
    print(f"   Starting from number: {current_sample_number}")


def start_countdown():
    global is_countdown, countdown_start_time, countdown_current, auto_next_active
    global phase_paused_duration, pause_started_time

    is_countdown = True
    auto_next_active = False
    countdown_start_time = time.time()
    countdown_current = COUNTDOWN_SECONDS

    # Each countdown gets its own pause accounting.
    phase_paused_duration = 0
    pause_started_time = 0

    print(
        f"\n⏰ Countdown started! Recording will start "
        f"in {COUNTDOWN_SECONDS} seconds..."
    )


def start_recording():
    global is_recording, video_writer, current_filename
    global is_countdown, recording_start_time
    global phase_paused_duration, pause_started_time

    filename = f"{current_class_name}_{current_sample_number:03d}.mp4"
    current_filename = RAW_VIDEO_DIR / filename

    fps = writer_fps()
    video_writer = cv2.VideoWriter(
        str(current_filename),
        RECORDING_FOURCC,
        fps,
        (CAMERA_WIDTH, CAMERA_HEIGHT),
    )

    if not video_writer.isOpened():
        print(f"❌ Failed to open video writer for: {current_filename}")
        video_writer = None
        current_filename = None
        is_recording = False
        return False

    is_recording = True
    is_countdown = False
    recording_start_time = time.time()

    # Recording gets a fresh active-time clock.
    phase_paused_duration = 0
    pause_started_time = 0

    print(f"\n🔴 RECORDING: {filename}")
    print(f"   Duration: {RECORDING_DURATION} seconds (will auto-stop)")
    print(f"   Writing at {fps:.1f} fps (real capture rate)")
    print(f"   Progress: {samples_completed + 1}/{total_samples_to_record}")
    return True


def get_active_elapsed(start_time):
    """Return elapsed time excluding time spent paused."""
    elapsed = time.time() - start_time - phase_paused_duration

    # While paused, the current pause has not yet been added to
    # phase_paused_duration, so subtract it temporarily.
    if paused and pause_started_time > 0:
        elapsed -= time.time() - pause_started_time

    return max(0, elapsed)


def check_auto_stop():
    global is_recording, video_writer, current_filename
    global auto_next_active, auto_next_timer
    global samples_completed, phase_paused_duration, pause_started_time

    if is_recording and video_writer is not None:
        elapsed = get_active_elapsed(recording_start_time)

        if elapsed >= RECORDING_DURATION:
            # Auto-stop recording
            video_writer.release()
            video_writer = None

            samples_completed += 1

            print(f"✅ Auto-saved: {current_filename.name} ({elapsed:.1f} seconds)")
            print(f"   Progress: {samples_completed}/{total_samples_to_record}")

            current_filename = None
            is_recording = False
            pause_started_time = 0
            phase_paused_duration = 0

            # Start auto-next timer
            if samples_completed < total_samples_to_record:
                auto_next_active = True
                auto_next_timer = time.time()

                print(
                    f"\n⏳ Next sample will start automatically "
                    f"in {AUTO_NEXT_DELAY} seconds..."
                )
                print("   Press 'P' to pause while you set up the next position.")
                print("   Press 'N' to cancel and end session")
            else:
                print(
                    f"\n🎉 COMPLETED! Recorded "
                    f"{total_samples_to_record} samples for "
                    f"'{current_class_name}'"
                )
                return False

            return True

    return False


def auto_next_sample():
    global current_sample_number, auto_next_active

    auto_next_active = False
    current_sample_number += 1
    print(f"\n🔄 Auto-starting sample {current_sample_number}")
    start_countdown()
    return True


def cancel_session():
    global session_active, auto_next_active, show_continue_prompt, waiting_for_response
    session_active = False
    auto_next_active = False
    show_continue_prompt = False
    waiting_for_response = False
    print("\n❌ Session ended by user")
    return False


def draw_keypoints(frame, results):
    if SHOW_POSE and results.pose_landmarks:
        mp_drawing.draw_landmarks(
            frame,
            results.pose_landmarks,
            mp_holistic.POSE_CONNECTIONS,
            landmark_drawing_spec=mp_drawing.DrawingSpec(
                color=COLORS["pose"], thickness=1, circle_radius=1
            ),
            connection_drawing_spec=mp_drawing.DrawingSpec(
                color=COLORS["pose"], thickness=1
            ),
        )

    if SHOW_FACE and results.face_landmarks:
        mp_drawing.draw_landmarks(
            frame,
            results.face_landmarks,
            mp_holistic.FACEMESH_CONTOURS,
            landmark_drawing_spec=None,
            connection_drawing_spec=mp_drawing.DrawingSpec(
                color=COLORS["face"], thickness=1
            ),
        )

    if SHOW_LEFT_HAND and results.left_hand_landmarks:
        mp_drawing.draw_landmarks(
            frame,
            results.left_hand_landmarks,
            mp_holistic.HAND_CONNECTIONS,
            landmark_drawing_spec=mp_drawing.DrawingSpec(
                color=COLORS["left_hand"], thickness=1, circle_radius=1
            ),
            connection_drawing_spec=mp_drawing.DrawingSpec(
                color=COLORS["left_hand"], thickness=1
            ),
        )

    if SHOW_RIGHT_HAND and results.right_hand_landmarks:
        mp_drawing.draw_landmarks(
            frame,
            results.right_hand_landmarks,
            mp_holistic.HAND_CONNECTIONS,
            landmark_drawing_spec=mp_drawing.DrawingSpec(
                color=COLORS["right_hand"], thickness=1, circle_radius=1
            ),
            connection_drawing_spec=mp_drawing.DrawingSpec(
                color=COLORS["right_hand"], thickness=1
            ),
        )

    return frame


def create_split_view(normal_frame, dark_frame):
    h = max(normal_frame.shape[0], dark_frame.shape[0])

    if normal_frame.shape[0] != h:
        normal_frame = cv2.resize(
            normal_frame, (int(normal_frame.shape[1] * h / normal_frame.shape[0]), h)
        )
    if dark_frame.shape[0] != h:
        dark_frame = cv2.resize(
            dark_frame, (int(dark_frame.shape[1] * h / dark_frame.shape[0]), h)
        )

    return np.hstack([normal_frame, dark_frame])


def resize_display(frame, target_width, target_height):
    return cv2.resize(
        frame, (target_width, target_height), interpolation=cv2.INTER_LINEAR
    )


# ============================================================
# CAMERA SETUP
# ============================================================
print("=" * 60)
print("AUTOMATED SIGN LANGUAGE DATA COLLECTION")
print("=" * 60)

# Open camera
print("\n🔍 Opening camera...")
cap = None
for cam_idx in CAMERA_INDEX_PREFERENCE:
    print(f"Trying camera index {cam_idx}...")
    test_cap = cv2.VideoCapture(cam_idx, cv2.CAP_V4L2)
    if test_cap.isOpened():
        configure_camera(test_cap)
        for attempt in range(5):
            ret, test_frame = test_cap.read()
            if ret and test_frame is not None:
                cap = test_cap
                print(f"✅ Camera {cam_idx} is working!")
                break
        if cap:
            break
        else:
            test_cap.release()
    else:
        print(f"   Camera {cam_idx} not available")

if cap is None:
    print("\n❌ Cannot open any camera!")
    exit()

# Warm up camera
print("Warming up camera...")
for i in range(10):
    ret, frame = cap.read()
    if ret:
        print(f"   Frame {i + 1}: OK")
    time.sleep(0.05)

# Measure the real capture rate. The writer uses this so playback is real-time.
print("Measuring capture rate...")
frame_times.clear()
measure_start = time.perf_counter()
while time.perf_counter() - measure_start < 1.5:
    ret, _ = cap.read()
    if ret:
        frame_times.append(time.perf_counter())

actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
actual_fps = cap.get(cv2.CAP_PROP_FPS)
print(
    f"\n✅ Camera ready! Requested {CAMERA_WIDTH}x{CAMERA_HEIGHT} "
    f"@ {CAMERA_FPS} fps ({CAMERA_FOURCC})"
)
print(f"   Negotiated: {actual_w}x{actual_h} @ {actual_fps:.0f} fps")
print(f"   Real capture rate: {capture_fps():.1f} fps")
if capture_fps() < 20:
    print(
        "   ⚠️ Low capture rate. Brighten the scene or the camera will "
        "drop frames (video will still play at real speed)."
    )

# Setup recording session
setup_recording_session()

print("\n🎮 WORKFLOW:")
print("   1. Press 'R' to start recording")
print(
    f"   2. {COUNTDOWN_SECONDS}-second countdown → "
    f"{RECORDING_DURATION}-second recording"
)
print(f"   3. Auto-saves and auto-starts next sample after {AUTO_NEXT_DELAY} seconds")
print("   4. Press 'N' anytime to stop the auto-next cycle")
print("   5. Press 'C' to open camera settings (disable auto-exposure)")
print("   6. Press 'P' to pause/resume (camera stays live, nothing is recorded)")
print("   7. Press 'Q' to quit")
print("=" * 60)

# State variables
paused = False
pause_started_time = 0
phase_paused_duration = 0
frame_counter = 0
last_frame = None
last_results = None
preview_shown = False

while cap.isOpened() and session_active:
    # --------------------------------------------------------
    # ALWAYS read the camera.
    # Even while paused, the preview stays LIVE so you can
    # move yourself/camera and choose the next position.
    # --------------------------------------------------------
    ret, frame = cap.read()

    if not ret:
        print("Failed to read frame, retrying...")
        time.sleep(0.1)
        continue

    frame_counter += 1
    frame_times.append(time.perf_counter())
    frame = cv2.flip(frame, 1)

    # --------------------------------------------------------
    # Timers/state changes ONLY run while not paused.
    # Camera preview + MediaPipe processing continue during pause.
    # --------------------------------------------------------
    if not paused:
        if is_recording:
            check_auto_stop()

        if auto_next_active and not is_recording and not is_countdown:
            elapsed = get_active_elapsed(auto_next_timer)

            if elapsed >= AUTO_NEXT_DELAY:
                auto_next_sample()

        if is_countdown:
            elapsed = get_active_elapsed(countdown_start_time)
            remaining = COUNTDOWN_SECONDS - int(elapsed)

            if remaining <= 0:
                start_recording()
            else:
                countdown_current = remaining

    # RAW FRAME
    raw_frame = frame.copy()

    # Process for landmark display -- ALWAYS runs, including pause
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    last_results = holistic.process(rgb)
    last_frame = frame.copy()

    # Write video ONLY when actively recording and NOT paused.
    if not paused and is_recording and video_writer is not None:
        video_writer.write(raw_frame)

    if last_frame is not None and last_results is not None:
        normal_view = last_frame.copy()
        normal_view = draw_keypoints(normal_view, last_results)

        dark_view = np.zeros(
            (last_frame.shape[0], last_frame.shape[1], 3), dtype=np.uint8
        )
        dark_view = draw_keypoints(dark_view, last_results)

        split_view = create_split_view(normal_view, dark_view)

        h_split, w_split = split_view.shape[:2]

        # COUNTDOWN DISPLAY
        if is_countdown:
            overlay = split_view.copy()
            cv2.rectangle(overlay, (0, 0), (w_split, h_split), (0, 0, 0), -1)
            split_view = cv2.addWeighted(overlay, 0.7, split_view, 0.3, 0)

            font_scale = 8
            text_size = cv2.getTextSize(
                str(countdown_current), cv2.FONT_HERSHEY_SIMPLEX, font_scale, 5
            )[0]

            text_x = (w_split - text_size[0]) // 2
            text_y = (h_split + text_size[1]) // 2

            if countdown_current == 3:
                color = (0, 255, 0)
            elif countdown_current == 2:
                color = (0, 255, 255)
            else:
                color = (0, 0, 255)

            cv2.putText(
                split_view,
                str(countdown_current),
                (text_x, text_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                color,
                8,
            )
            cv2.putText(
                split_view,
                "GET READY!",
                (w_split // 2 - 100, text_y - 80),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (255, 255, 255),
                2,
            )

        # RECORDING indicator with active timer
        if is_recording:
            elapsed = get_active_elapsed(recording_start_time)
            remaining = max(0, RECORDING_DURATION - elapsed)

            cv2.circle(split_view, (30, 30), 10, (0, 0, 255), -1)
            cv2.putText(
                split_view,
                f"REC {remaining:.1f}s",
                (50, 37),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 0, 255),
                2,
            )

        # AUTO-NEXT countdown display
        if auto_next_active and not is_recording and not is_countdown:
            elapsed = get_active_elapsed(auto_next_timer)
            remaining = max(0, AUTO_NEXT_DELAY - elapsed)

            overlay = split_view.copy()
            cv2.rectangle(
                overlay,
                (w_split // 2 - 200, h_split // 2 - 50),
                (w_split // 2 + 200, h_split // 2 + 50),
                (0, 0, 0),
                -1,
            )
            split_view = cv2.addWeighted(overlay, 0.7, split_view, 0.3, 0)

            cv2.putText(
                split_view,
                "NEXT SAMPLE IN",
                (w_split // 2 - 100, h_split // 2 - 15),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2,
            )
            cv2.putText(
                split_view,
                f"{int(remaining)}",
                (w_split // 2 - 15, h_split // 2 + 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.5,
                (0, 255, 0),
                3,
            )
            cv2.putText(
                split_view,
                "Press P to pause setup",
                (w_split // 2 - 100, h_split // 2 + 55),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 0, 255),
                1,
            )

        # Progress info
        # Show the sample currently being prepared/recorded.
        # After a sample is saved, it shows the number completed.
        current_display_sample = samples_completed

        if is_countdown or is_recording:
            current_display_sample = min(samples_completed + 1, total_samples_to_record)

        progress_text = f"Sample: {current_display_sample}/{total_samples_to_record}"

        cv2.putText(
            split_view,
            progress_text,
            (w_split - 200, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 0),
            1,
        )

        cv2.putText(
            split_view,
            f"{capture_fps():.1f} fps",
            (w_split - 200, 55),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 255),
            1,
        )

        # Progress bar
        progress = (
            samples_completed / total_samples_to_record
            if total_samples_to_record > 0
            else 0
        )
        bar_w = int(w_split * progress)

        cv2.rectangle(split_view, (0, h_split - 5), (bar_w, h_split), (0, 255, 0), -1)

        # Recording timer bar
        if is_recording:
            elapsed = get_active_elapsed(recording_start_time)
            record_progress = min(1.0, elapsed / RECORDING_DURATION)
            record_bar_w = int(w_split * record_progress)

            cv2.rectangle(
                split_view,
                (0, h_split - 10),
                (record_bar_w, h_split - 5),
                (0, 0, 255),
                -1,
            )

        # PAUSED DISPLAY
        # The camera is still LIVE underneath this overlay.
        if paused:
            overlay = split_view.copy()

            cv2.rectangle(overlay, (0, 0), (w_split, h_split), (0, 0, 0), -1)
            split_view = cv2.addWeighted(overlay, 0.45, split_view, 0.55, 0)

            cv2.putText(
                split_view,
                "PAUSED",
                (w_split // 2 - 130, h_split // 2 - 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                2.0,
                (0, 255, 255),
                4,
            )
            cv2.putText(
                split_view,
                "CAMERA LIVE - NOTHING IS BEING RECORDED",
                (w_split // 2 - 260, h_split // 2 + 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
            )
            cv2.putText(
                split_view,
                "Press P to resume",
                (w_split // 2 - 110, h_split // 2 + 80),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2,
            )

        # Bottom bar
        cv2.rectangle(split_view, (0, h_split - 25), (w_split, h_split), (0, 0, 0), -1)
        cv2.putText(
            split_view,
            "R:RECORD | P:PAUSE/RESUME | C:CAMERA | N:CANCEL | Q:QUIT",
            (10, h_split - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 255, 0),
            1,
        )

        display_frame = resize_display(split_view, DISPLAY_WIDTH, DISPLAY_HEIGHT)
        cv2.imshow("Automated Data Collection", display_frame)

        if not preview_shown:
            print(f"✅ Ready! Recording to: {RAW_VIDEO_DIR}")
            print(
                f"   Recording: {RECORDING_DURATION}s | Auto-next: {AUTO_NEXT_DELAY}s"
            )
            print("   Press 'P' to pause/resume. Camera stays live while paused.")
            preview_shown = True

    key = cv2.waitKey(1) & 0xFF

    # Cancel auto-next on N
    if key in (ord("n"), ord("N")) and auto_next_active:
        cancel_session()
        break

    # Quit
    if key in (ord("q"), ord("Q")):
        if is_recording and video_writer is not None:
            video_writer.release()
            video_writer = None
        break

    # Camera settings
    elif key in (ord("c"), ord("C")):
        cap.set(cv2.CAP_PROP_SETTINGS, 1)
        print("\n📷 Camera settings opened!")
        print("   Manually disable: Auto Exposure, Auto White Balance")
        print("   Set fixed Brightness and Contrast values")
        print("   Close the dialog to continue\n")

    # Start recording
    elif key in (ord("r"), ord("R")):
        if (
            not paused
            and not is_recording
            and not is_countdown
            and not auto_next_active
            and samples_completed < total_samples_to_record
        ):
            start_countdown()

    # Pause / Resume
    elif key in (ord("p"), ord("P")):
        if not paused:
            paused = True
            pause_started_time = time.time()

            if is_recording:
                print(
                    "\n⏸️ PAUSED DURING RECORDING"
                    "\n   Camera is still LIVE."
                    "\n   No frames are being recorded."
                    "\n   Recording timer is frozen."
                )
            elif is_countdown:
                print(
                    "\n⏸️ PAUSED DURING COUNTDOWN"
                    "\n   Camera is still LIVE."
                    "\n   Countdown timer is frozen."
                )
            elif auto_next_active:
                print(
                    "\n⏸️ PAUSED FOR SETUP"
                    "\n   Camera is still LIVE."
                    "\n   Auto-next timer is frozen."
                )
            else:
                print("\n⏸️ PAUSED\n   Camera is still LIVE.")

        else:
            pause_duration = time.time() - pause_started_time

            if pause_duration > 0:
                phase_paused_duration += pause_duration

            paused = False
            pause_started_time = 0

            print(
                f"\n▶️ RESUMED"
                f"\n   Camera is LIVE."
                f"\n   Paused for {pause_duration:.1f} seconds."
            )

if is_recording:
    video_writer.release()
cap.release()
holistic.close()
cv2.destroyAllWindows()
print("\n✅ Data collection complete!")
