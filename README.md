# MediaPipe Fitness Tracker

A Python + OpenCV fitness tracker that uses MediaPipe pose landmarks to count exercise reps, provide live form feedback, and save workout analytics.

The app currently supports:

- Bicep Curl
- Squat
- Push-up
- Shoulder Press

## Demo



## Features

- In-app exercise selection menu with keyboard and mouse selection
- Real-time webcam pose tracking
- Exercise-specific rep counting thresholds
- Live joint angle display
- Form coaching messages
- Pause, resume, and stop controls
- End-of-workout analytics summary
- CSV workout log
- JSON lifetime workout history

## Installation

Clone the repository and create a virtual environment:

```bash
git clone <your-repo-url>
cd "Gym tracker"
python3 -m venv .venv
source .venv/bin/activate
```

On Windows:

```bash
python -m venv .venv
.venv\\Scripts\\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## MediaPipe Model Setup

This project expects the MediaPipe pose landmarker model file at:

```text
pose_landmarker_lite.task
```

Download the Pose Landmarker Lite task model from the official MediaPipe model page and place it in the project root next to `fitness_tracker.py`.

The file is intentionally ignored by Git because it is a binary model artifact.

## Running the Application

Run from the terminal:

```bash
python fitness_tracker.py
```

Or open `Gym_Tracker.ipynb` and run the launcher cell.

When the app starts:

1. Choose an exercise from the OpenCV menu by clicking a card or pressing `1`-`4`.
2. The webcam opens and shows the selected exercise.
3. Use on-screen controls or keyboard shortcuts:
   - `p`: pause/resume
   - `s`: stop workout
   - `Esc`: stop workout
4. After stopping, the analytics summary appears.
5. Click `Close` or press any key to exit cleanly.

## How Pose Detection Works

MediaPipe Pose Landmarker estimates normalized body landmarks from each webcam frame. The tracker uses key landmarks such as shoulders, elbows, wrists, hips, knees, and ankles to calculate joint angles.

Examples:

- Bicep curl: shoulder-elbow-wrist elbow angle
- Squat: hip-knee-ankle knee angle
- Push-up: shoulder-elbow-wrist elbow angle and shoulder-hip-ankle body line
- Shoulder press: shoulder-elbow-wrist elbow angle

The app ignores low-confidence landmarks before using them for angle calculations.

## Rep Counting Logic

Each exercise has its own profile in `EXERCISE_PROFILES`.

Each profile defines:

- ready stage
- counted stage
- ready threshold
- count threshold
- comparison direction
- minimum range of motion
- required frame count
- tracked joint angles

The bicep curl behavior is preserved from the original tracker:

- `angle > 160` enters the down/ready stage
- `angle < 30` from the down stage counts one rep

Other exercises follow the same simple state-machine pattern with their own thresholds.

## Analytics

Each workout records:

- total workout time
- rep timestamps
- duration of each rep
- average rep duration
- fastest rep
- slowest rep
- maximum tracked angle
- minimum tracked angle
- average range of motion

Workout data is appended to:

```text
workout_data.csv
```

Lifetime history is stored in:

```text
workout_history.json
```

Missing or corrupt history files are handled automatically.

## Project Structure

```text
.
├── fitness_tracker.py          # Main application
├── Gym_Tracker.ipynb           # Notebook launcher
├── requirements.txt            # Runtime dependencies
├── pyproject.toml              # Project metadata and style settings
├── README.md
├── LICENSE
├── .gitignore
└── pose_landmarker_lite.task   # MediaPipe model file, not committed
```

## Technology Stack

- Python
- OpenCV
- MediaPipe
- NumPy
- CSV and JSON for local analytics storage

## Limitations

- Webcam quality and lighting affect landmark accuracy.
- Some exercises work best from a side-on camera angle.
- The tracker assumes one visible person.
- Rep thresholds are simple rule-based heuristics, not a trained exercise classifier.
- The MediaPipe model file must be downloaded separately.

## Future Improvements

- Add calibration per user/camera angle
- Add more exercises
- Add charts for workout history
- Add exported screenshots or videos

## License

This project is released under the MIT License. See `LICENSE` for details.
