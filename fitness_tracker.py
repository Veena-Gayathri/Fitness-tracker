"""MediaPipe fitness tracker with exercise selection, coaching, and analytics."""

from __future__ import annotations

import csv
import json
import platform
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, TypeAlias

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import (
    PoseLandmarker,
    PoseLandmarkerOptions,
    RunningMode,
)

Point: TypeAlias = list[float]
Rect: TypeAlias = tuple[int, int, int, int]
Feedback: TypeAlias = tuple[str, tuple[int, int, int], int]

PROJECT_DIR = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_DIR / "pose_landmarker_lite.task"
ANALYTICS_CSV_PATH = PROJECT_DIR / "workout_data.csv"
HISTORY_JSON_PATH = PROJECT_DIR / "workout_history.json"

TRACKER_WINDOW = "Exercise Tracker"
MENU_WINDOW = "Choose Exercise"
SUMMARY_WINDOW = "Workout Summary"

STRAVA_ORANGE = (235, 95, 33)
LIGHT_ORANGE = (255, 180, 92)
SUCCESS_GREEN = (46, 204, 113)
INFO_BLUE = (51, 151, 206)
WARNING_YELLOW = (0, 180, 255)
DANGER_RED = (40, 40, 220)
TEXT_DARK = (30, 34, 39)
TEXT_MUTED = (125, 135, 145)
PAGE_BG = (245, 247, 250)
CARD_BG = (255, 255, 255)
CARD_BORDER = (224, 229, 235)

MIN_LANDMARK_VISIBILITY = 0.55
FEEDBACK_HOLD_FRAMES = 14
SPEED_JITTER_THRESHOLD_DEGREES = 8
DEFAULT_CAMERA_INDEX = 0

MENU_SIZE = (1120, 760)
SUMMARY_SIZE = (1500, 1000)


@dataclass(frozen=True)
class ExerciseProfile:
    """Configuration for one tracked exercise."""

    name: str
    stage_label: str
    ready_stage: str
    count_stage: str
    ready_threshold: float
    ready_comparison: str
    count_threshold: float
    count_comparison: str
    min_rep_range: float
    required_frames: int
    primary_angle_labels: list[str]
    angle_specs: dict[str, tuple[int, int, int]]


@dataclass
class WorkoutState:
    """Mutable state for one workout session."""

    selected_key: str
    profile: ExerciseProfile
    counter: int = 0
    stage: str | None = None
    stop_requested: bool = False
    paused: bool = False
    pause_started_at: float | None = None
    total_paused_time: float = 0.0
    start_time: float = field(default_factory=time.time)
    started_at: str = field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))
    workout_id: str = field(default_factory=lambda: datetime.now().strftime("%Y%m%d_%H%M%S"))
    rep_records: list[dict[str, Any]] = field(default_factory=list)
    angle_samples: list[float] = field(default_factory=list)
    current_rep_angles: list[float] = field(default_factory=list)
    current_rep_start_time: float = field(default_factory=time.time)
    rep_count_enabled: bool = False
    ready_frame_count: int = 0
    count_frame_count: int = 0
    feedback_message: str = "Great Form"
    feedback_color: tuple[int, int, int] = SUCCESS_GREEN
    feedback_priority: int = 0
    feedback_frames_remaining: int = 0
    previous_angle: float | None = None
    previous_timestamp: int | None = None

    def active_workout_time(self, now: float | None = None) -> float:
        """Return elapsed workout time, excluding paused time."""
        current_time = time.time() if now is None else now
        active_time = current_time - self.start_time - self.total_paused_time

        if self.paused and self.pause_started_at is not None:
            active_time -= current_time - self.pause_started_at

        return max(active_time, 0.0)

    def toggle_pause(self) -> None:
        """Pause or resume the workout and keep timers consistent."""
        now = time.time()

        if self.paused:
            pause_duration = now - self.pause_started_at if self.pause_started_at else 0.0
            self.total_paused_time += pause_duration
            self.current_rep_start_time += pause_duration
            self.pause_started_at = None
            self.previous_angle = None
            self.previous_timestamp = None
            self.paused = False
        else:
            self.pause_started_at = now
            self.paused = True


EXERCISE_PROFILES: dict[str, ExerciseProfile] = {
    "bicep_curl": ExerciseProfile(
        name="Bicep Curl",
        stage_label="ARM",
        ready_stage="down",
        count_stage="up",
        ready_threshold=160,
        ready_comparison=">",
        count_threshold=30,
        count_comparison="<",
        min_rep_range=100,
        required_frames=2,
        primary_angle_labels=["left elbow"],
        angle_specs={
            "left elbow": (11, 13, 15),
            "left shoulder": (23, 11, 13),
        },
    ),
    "squat": ExerciseProfile(
        name="Squat",
        stage_label="BODY",
        ready_stage="up",
        count_stage="down",
        ready_threshold=160,
        ready_comparison=">",
        count_threshold=95,
        count_comparison="<",
        min_rep_range=55,
        required_frames=2,
        primary_angle_labels=["left knee", "right knee"],
        angle_specs={
            "left knee": (23, 25, 27),
            "right knee": (24, 26, 28),
            "left hip": (11, 23, 25),
        },
    ),
    "push_up": ExerciseProfile(
        name="Push-up",
        stage_label="BODY",
        ready_stage="up",
        count_stage="down",
        ready_threshold=155,
        ready_comparison=">",
        count_threshold=90,
        count_comparison="<",
        min_rep_range=55,
        required_frames=2,
        primary_angle_labels=["left elbow", "right elbow"],
        angle_specs={
            "left elbow": (11, 13, 15),
            "right elbow": (12, 14, 16),
            "body line": (11, 23, 27),
        },
    ),
    "shoulder_press": ExerciseProfile(
        name="Shoulder Press",
        stage_label="ARMS",
        ready_stage="down",
        count_stage="up",
        ready_threshold=95,
        ready_comparison="<",
        count_threshold=160,
        count_comparison=">",
        min_rep_range=55,
        required_frames=2,
        primary_angle_labels=["left elbow", "right elbow"],
        angle_specs={
            "left elbow": (11, 13, 15),
            "right elbow": (12, 14, 16),
            "left shoulder": (23, 11, 13),
        },
    ),
}


def calculate_angle(a: Point, b: Point, c: Point) -> float:
    """Calculate the angle in degrees at point b for points a-b-c."""
    a_array = np.array(a)
    b_array = np.array(b)
    c_array = np.array(c)

    radians = np.arctan2(c_array[1] - b_array[1], c_array[0] - b_array[0]) - np.arctan2(
        a_array[1] - b_array[1],
        a_array[0] - b_array[0],
    )
    angle = abs(radians * 180.0 / np.pi)
    return float(360 - angle if angle > 180 else angle)


def calculate_distance(a: Point, b: Point) -> float:
    """Calculate normalized 2D distance between two landmarks."""
    return float(np.linalg.norm(np.array(a) - np.array(b)))


def point_to_line_distance(point: Point, line_start: Point, line_end: Point) -> float:
    """Return the perpendicular distance from a point to a 2D line."""
    point_array = np.array(point)
    start_array = np.array(line_start)
    end_array = np.array(line_end)
    line = end_array - start_array
    line_length = np.linalg.norm(line)

    if line_length == 0:
        return 0.0

    return float(
        abs(
            line[0] * (start_array[1] - point_array[1])
            - (start_array[0] - point_array[0]) * line[1]
        )
        / line_length
    )


def get_landmark_xy(landmarks: list[Any], index: int) -> Point:
    """Return normalized x/y coordinates for a MediaPipe landmark."""
    landmark = landmarks[index]
    return [float(landmark.x), float(landmark.y)]


def landmarks_are_reliable(
    landmarks: list[Any],
    indexes: list[int] | tuple[int, ...],
    min_visibility: float = MIN_LANDMARK_VISIBILITY,
) -> bool:
    """Return True when required landmarks are visible enough for tracking."""
    for index in indexes:
        visibility = getattr(landmarks[index], "visibility", 1.0)
        presence = getattr(landmarks[index], "presence", 1.0)
        if visibility < min_visibility or presence < min_visibility:
            return False
    return True


def format_seconds(seconds: float | int | None) -> str:
    """Format seconds as MM:SS for display."""
    safe_seconds = max(float(seconds or 0), 0.0)
    minutes = int(safe_seconds // 60)
    remaining_seconds = int(safe_seconds % 60)
    return f"{minutes:02d}:{remaining_seconds:02d}"


def safe_round(value: float | int | None, digits: int = 2) -> float | str:
    """Round numeric values while preserving blank analytics values."""
    if value is None:
        return ""
    return round(float(value), digits)


def average_values(values: list[float | None]) -> float | None:
    """Average non-empty values."""
    clean_values = [value for value in values if value is not None]
    if not clean_values:
        return None
    return float(np.mean(clean_values))


def get_angle_from_spec(landmarks: list[Any], spec: tuple[int, int, int]) -> float | None:
    """Calculate an angle from a landmark index triplet."""
    if not landmarks_are_reliable(landmarks, spec):
        return None
    return calculate_angle(
        get_landmark_xy(landmarks, spec[0]),
        get_landmark_xy(landmarks, spec[1]),
        get_landmark_xy(landmarks, spec[2]),
    )


def get_exercise_measurements(landmarks: list[Any], profile: ExerciseProfile) -> dict[str, Any]:
    """Collect live angles for the selected exercise."""
    measurements: dict[str, Any] = {
        "primary_angle": None,
        "angles": {},
        "angle_points": {},
        "available": False,
        "primary_point": [0.5, 0.5],
    }
    primary_angles: list[float] = []
    primary_points: list[Point] = []

    for label, spec in profile.angle_specs.items():
        angle = get_angle_from_spec(landmarks, spec)
        measurements["angles"][label] = angle

        if angle is not None:
            point = get_landmark_xy(landmarks, spec[1])
            measurements["angle_points"][label] = point

            if label in profile.primary_angle_labels:
                primary_angles.append(angle)
                primary_points.append(point)

    measurements["primary_angle"] = average_values(primary_angles)
    measurements["available"] = measurements["primary_angle"] is not None

    if primary_points:
        measurements["primary_point"] = list(np.mean(np.array(primary_points), axis=0))

    return measurements


def get_torso_lean_angle(landmarks: list[Any], shoulder_index: int, hip_index: int) -> float:
    """Calculate torso lean from a shoulder and hip landmark."""
    if not landmarks_are_reliable(landmarks, [shoulder_index, hip_index]):
        return 0.0

    shoulder = get_landmark_xy(landmarks, shoulder_index)
    hip = get_landmark_xy(landmarks, hip_index)
    return float(abs(np.degrees(np.arctan2(shoulder[0] - hip[0], hip[1] - shoulder[1]))))


def get_body_line_angle(
    landmarks: list[Any],
    shoulder_index: int,
    hip_index: int,
    ankle_index: int,
) -> float:
    """Calculate the shoulder-hip-ankle body line angle."""
    if not landmarks_are_reliable(landmarks, [shoulder_index, hip_index, ankle_index]):
        return 180.0
    return calculate_angle(
        get_landmark_xy(landmarks, shoulder_index),
        get_landmark_xy(landmarks, hip_index),
        get_landmark_xy(landmarks, ankle_index),
    )


def compare_angle(angle: float | None, comparison: str, threshold: float) -> bool:
    """Compare an angle against one configured threshold."""
    if angle is None:
        return False
    return angle > threshold if comparison == ">" else angle < threshold


def rep_ready(profile: ExerciseProfile, angle: float | None) -> bool:
    """Return True when the exercise is in the ready position."""
    return compare_angle(angle, profile.ready_comparison, profile.ready_threshold)


def rep_counted(profile: ExerciseProfile, angle: float | None) -> bool:
    """Return True when the exercise reaches the count position."""
    return compare_angle(angle, profile.count_comparison, profile.count_threshold)


def get_exercise_feedback(
    exercise_key: str,
    landmarks: list[Any],
    measurements: dict[str, Any],
    stage: str | None,
    angular_speed: float,
) -> Feedback:
    """Return the highest-priority feedback message for the selected exercise."""
    angle = measurements["primary_angle"]
    feedback_candidates: list[Feedback] = []

    if angle is None:
        return ("Step into frame", WARNING_YELLOW, 5)

    if exercise_key == "bicep_curl":
        shoulder = get_landmark_xy(landmarks, 11)
        elbow = get_landmark_xy(landmarks, 13)
        hip = get_landmark_xy(landmarks, 23)
        torso_length = calculate_distance(shoulder, hip)
        elbow_to_torso_ratio = (
            point_to_line_distance(elbow, shoulder, hip) / torso_length if torso_length > 0 else 0.0
        )
        shoulder_swing_angle = calculate_angle(hip, shoulder, elbow)
        torso_lean_angle = get_torso_lean_angle(landmarks, 11, 23)

        if torso_lean_angle > 12:
            feedback_candidates.append(("Stand tall", WARNING_YELLOW, 60))
        if shoulder_swing_angle > 35:
            feedback_candidates.append(("Keep shoulder still", WARNING_YELLOW, 50))
        if elbow_to_torso_ratio > 0.28:
            feedback_candidates.append(("Keep elbow tucked", WARNING_YELLOW, 40))
        if angular_speed > 240:
            feedback_candidates.append(("Slow down", WARNING_YELLOW, 30))
        if stage == "up" and angle < 150:
            feedback_candidates.append(("Straighten your arm", WARNING_YELLOW, 20))
        if stage == "down" and 45 < angle < 110:
            feedback_candidates.append(("Curl higher", WARNING_YELLOW, 10))

    elif exercise_key == "squat":
        torso_lean_angle = get_torso_lean_angle(landmarks, 11, 23)
        left_knee = get_landmark_xy(landmarks, 25)
        left_ankle = get_landmark_xy(landmarks, 27)
        hip = get_landmark_xy(landmarks, 23)
        stance_width = max(calculate_distance(get_landmark_xy(landmarks, 27), get_landmark_xy(landmarks, 28)), 0.01)
        knee_ankle_offset = abs(left_knee[0] - left_ankle[0]) / stance_width

        if 95 < angle < 145:
            feedback_candidates.append(("Squat lower", WARNING_YELLOW, 30))
        if torso_lean_angle > 35:
            feedback_candidates.append(("Chest up", WARNING_YELLOW, 40))
        if knee_ankle_offset > 0.55 and hip[1] > left_knee[1] - 0.05:
            feedback_candidates.append(("Keep knees aligned", WARNING_YELLOW, 35))
        if angular_speed > 260:
            feedback_candidates.append(("Control the rep", WARNING_YELLOW, 25))

    elif exercise_key == "push_up":
        body_line_angle = get_body_line_angle(landmarks, 11, 23, 27)

        if 90 < angle < 145:
            feedback_candidates.append(("Lower your chest", WARNING_YELLOW, 30))
        if body_line_angle < 155:
            feedback_candidates.append(("Keep body straight", WARNING_YELLOW, 45))
        if stage == "down" and angle < 145:
            feedback_candidates.append(("Press to the top", WARNING_YELLOW, 20))
        if angular_speed > 260:
            feedback_candidates.append(("Slow down", WARNING_YELLOW, 25))

    elif exercise_key == "shoulder_press":
        wrist_left = get_landmark_xy(landmarks, 15)
        shoulder_left = get_landmark_xy(landmarks, 11)
        elbow_left = get_landmark_xy(landmarks, 13)
        torso_lean_angle = get_torso_lean_angle(landmarks, 11, 23)
        elbow_forward = abs(elbow_left[0] - shoulder_left[0])

        if stage == "down" and angle < 150:
            feedback_candidates.append(("Press overhead", WARNING_YELLOW, 20))
        if stage == "up" and angle > 105:
            feedback_candidates.append(("Lower under control", WARNING_YELLOW, 15))
        if wrist_left[1] > shoulder_left[1] - 0.04 and angle > 135:
            feedback_candidates.append(("Finish overhead", WARNING_YELLOW, 35))
        if torso_lean_angle > 15:
            feedback_candidates.append(("Brace your core", WARNING_YELLOW, 45))
        if elbow_forward > 0.22:
            feedback_candidates.append(("Keep elbows under wrists", WARNING_YELLOW, 30))
        if angular_speed > 250:
            feedback_candidates.append(("Control the press", WARNING_YELLOW, 25))

    if feedback_candidates:
        return max(feedback_candidates, key=lambda item: item[2])
    return ("Great Form", SUCCESS_GREEN, 0)


def point_inside_rect(x: int, y: int, rect: Rect) -> bool:
    """Return True if x/y is inside a rectangle."""
    left, top, right, bottom = rect
    return left <= x <= right and top <= y <= bottom


def draw_button(frame: np.ndarray, rect: Rect, label: str, color: tuple[int, int, int]) -> None:
    """Draw a centered text button."""
    left, top, right, bottom = rect
    cv2.rectangle(frame, (left, top), (right, bottom), color, -1)
    cv2.rectangle(frame, (left, top), (right, bottom), (255, 255, 255), 2)

    text_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
    text_x = left + max((right - left - text_size[0]) // 2, 0)
    text_y = top + max((bottom - top + text_size[1]) // 2, text_size[1])
    cv2.putText(frame, label, (text_x, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)


def draw_workout_controls(
    frame: np.ndarray,
    is_paused: bool,
    control_buttons: dict[str, Rect],
) -> None:
    """Draw pause/resume and stop buttons on the tracker window."""
    _, width, _ = frame.shape
    top = 12
    height = 45
    gap = 10
    margin = 15
    pause_width = 125
    stop_width = 100
    stop_rect = (max(width - stop_width - margin, margin), top, max(width - margin, margin + stop_width), top + height)
    pause_rect = (max(stop_rect[0] - gap - pause_width, margin), top, max(stop_rect[0] - gap, margin + pause_width), top + height)

    control_buttons["pause"] = pause_rect
    control_buttons["stop"] = stop_rect
    draw_button(frame, pause_rect, "Resume" if is_paused else "Pause", SUCCESS_GREEN if is_paused else WARNING_YELLOW)
    draw_button(frame, stop_rect, "Stop", DANGER_RED)


def draw_pause_overlay(frame: np.ndarray) -> None:
    """Dim the frame and draw paused text."""
    height, width, _ = frame.shape
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (width, height), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.35, frame, 0.65, 0, frame)
    cv2.putText(frame, "PAUSED", (max(width // 2 - 120, 20), max(height // 2, 80)), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (255, 255, 255), 4, cv2.LINE_AA)


def draw_live_angles(frame: np.ndarray, measurements: dict[str, Any], width: int, height: int) -> None:
    """Draw live angle values on landmarks and in a compact list."""
    y = 198
    for label, angle in measurements["angles"].items():
        if angle is None:
            continue
        point = measurements["angle_points"].get(label, [0.5, 0.5])
        point_px = tuple(np.multiply(point, [width, height]).astype(int))
        cv2.putText(frame, str(int(angle)), point_px, cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(frame, f"{label.upper()} {int(angle)}", (15, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
        y += 25


def metric_value(value: Any, suffix: str = "", empty: str = "N/A") -> str:
    """Format an analytics metric for display."""
    if value == "" or value is None:
        return empty
    return f"{value}{suffix}"


def draw_section_title(frame: np.ndarray, title: str, x: int, y: int, color: tuple[int, int, int] = (55, 62, 70)) -> None:
    """Draw a dashboard section title."""
    cv2.putText(frame, title, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.58, color, 2, cv2.LINE_AA)


def draw_metric_card(
    frame: np.ndarray,
    x: int,
    y: int,
    width: int,
    height: int,
    title: str,
    value: Any,
    accent_color: tuple[int, int, int],
) -> None:
    """Draw one Strava-inspired metric card."""
    cv2.rectangle(frame, (x, y), (x + width, y + height), CARD_BG, -1)
    cv2.rectangle(frame, (x, y), (x + width, y + height), CARD_BORDER, 1)
    cv2.rectangle(frame, (x, y), (x + width, y + 6), accent_color, -1)
    cv2.putText(frame, title.upper(), (x + 22, y + 38), cv2.FONT_HERSHEY_SIMPLEX, 0.55, TEXT_MUTED, 1, cv2.LINE_AA)

    value_text = str(value)
    text_size, _ = cv2.getTextSize(value_text, cv2.FONT_HERSHEY_SIMPLEX, 1.05, 2)
    value_scale = 1.05 if text_size[0] <= width - 36 else 0.78
    cv2.putText(frame, value_text, (x + 22, y + 88), cv2.FONT_HERSHEY_SIMPLEX, value_scale, TEXT_DARK, 2, cv2.LINE_AA)


def draw_close_button(frame: np.ndarray, rect: Rect) -> None:
    """Draw the close button on the analytics summary."""
    left, top, right, bottom = rect
    cv2.rectangle(frame, (left, top), (right, bottom), CARD_BG, -1)
    cv2.rectangle(frame, (left, top), (right, bottom), STRAVA_ORANGE, 2)
    cv2.putText(frame, "Close", (left + 30, top + 38), cv2.FONT_HERSHEY_SIMPLEX, 0.72, STRAVA_ORANGE, 2, cv2.LINE_AA)


def get_summary_close_rect(frame: np.ndarray) -> Rect:
    """Return the summary close-button hit area."""
    _, width, _ = frame.shape
    return (width - 180, 34, width - 42, 88)


def draw_progress_bar(
    frame: np.ndarray,
    x: int,
    y: int,
    width: int,
    label: str,
    value: float,
    max_value: float,
    color: tuple[int, int, int],
) -> None:
    """Draw a horizontal metric bar."""
    cv2.putText(frame, label, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (70, 78, 88), 1, cv2.LINE_AA)
    cv2.rectangle(frame, (x, y), (x + width, y + 16), (226, 231, 236), -1)
    if max_value > 0:
        fill_width = int(width * min(max(value / max_value, 0.0), 1.0))
        cv2.rectangle(frame, (x, y), (x + fill_width, y + 16), color, -1)
    cv2.rectangle(frame, (x, y), (x + width, y + 16), (210, 216, 222), 1)


def render_analytics_summary_frame(summary: dict[str, Any], history: dict[str, Any]) -> np.ndarray:
    """Render the final workout analytics dashboard."""
    width, height = SUMMARY_SIZE
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    frame[:] = PAGE_BG

    cv2.rectangle(frame, (0, 0), (width, 140), STRAVA_ORANGE, -1)
    cv2.rectangle(frame, (0, 140), (width, 148), LIGHT_ORANGE, -1)
    cv2.putText(frame, summary["exercise_name"], (44, 66), cv2.FONT_HERSHEY_SIMPLEX, 1.45, (255, 255, 255), 3, cv2.LINE_AA)
    cv2.putText(frame, f"Workout activity  |  {summary['ended_at']}", (48, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 244, 235), 2, cv2.LINE_AA)

    close_rect = get_summary_close_rect(frame)
    draw_close_button(frame, close_rect)

    exercise_history = history.get("exercises", {}).get(summary["exercise_name"], {})
    total_time = format_seconds(summary["total_workout_time_sec"])
    avg_rep = metric_value(summary["average_rep_duration_sec"], " sec")
    fastest = metric_value(summary["fastest_rep_sec"], " sec")
    slowest = metric_value(summary["slowest_rep_sec"], " sec")
    max_angle = metric_value(summary["maximum_elbow_angle"], " deg")
    min_angle = metric_value(summary["minimum_elbow_angle"], " deg")
    avg_rom = metric_value(summary["average_range_of_motion"], " deg")

    draw_section_title(frame, "ACTIVITY SUMMARY", 44, 200)
    draw_metric_card(frame, 44, 225, 310, 135, "Elapsed Time", total_time, STRAVA_ORANGE)
    draw_metric_card(frame, 380, 225, 210, 135, "Reps", summary["total_reps"], STRAVA_ORANGE)
    draw_metric_card(frame, 616, 225, 310, 135, "Avg Rep", avg_rep, INFO_BLUE)
    draw_metric_card(frame, 952, 225, 500, 135, "Avg Range", avg_rom, SUCCESS_GREEN)

    draw_section_title(frame, "PERFORMANCE", 44, 420)
    draw_metric_card(frame, 44, 445, 310, 122, "Fastest Rep", fastest, SUCCESS_GREEN)
    draw_metric_card(frame, 380, 445, 310, 122, "Slowest Rep", slowest, (81, 91, 105))
    draw_metric_card(frame, 716, 445, 310, 122, "Max Angle", max_angle, INFO_BLUE)
    draw_metric_card(frame, 1052, 445, 400, 122, "Min Angle", min_angle, STRAVA_ORANGE)

    cv2.rectangle(frame, (44, 635), (720, 910), CARD_BG, -1)
    cv2.rectangle(frame, (44, 635), (720, 910), CARD_BORDER, 1)
    draw_section_title(frame, "RECENT REP PACE", 78, 688)
    rep_durations = summary.get("rep_durations_sec", [])[-6:]
    if rep_durations:
        max_duration = max(rep_durations)
        y = 742
        first_rep_number = max(summary["total_reps"] - len(rep_durations) + 1, 1)
        for index, duration in enumerate(rep_durations, start=first_rep_number):
            draw_progress_bar(frame, 78, y, 560, f"Rep {index}   {duration} sec", float(duration), float(max_duration), STRAVA_ORANGE)
            y += 38
    else:
        cv2.putText(frame, "No completed reps recorded for this workout.", (78, 760), cv2.FONT_HERSHEY_SIMPLEX, 0.68, TEXT_MUTED, 1, cv2.LINE_AA)

    cv2.rectangle(frame, (770, 635), (1452, 910), CARD_BG, -1)
    cv2.rectangle(frame, (770, 635), (1452, 910), CARD_BORDER, 1)
    draw_section_title(frame, "PERSONAL HISTORY", 804, 688)
    history_items = [
        ("Exercise Reps", exercise_history.get("lifetime_reps", 0)),
        ("Exercise Best", exercise_history.get("personal_best_rep_count", 0)),
        ("All Workouts", history.get("total_workouts", 0)),
        ("Lifetime Reps", history.get("lifetime_reps", 0)),
    ]
    x_values = [804, 1120, 804, 1120]
    y_values = [738, 738, 830, 830]
    for (title, value), x, y in zip(history_items, x_values, y_values):
        cv2.putText(frame, title.upper(), (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.52, TEXT_MUTED, 1, cv2.LINE_AA)
        cv2.putText(frame, str(value), (x, y + 48), cv2.FONT_HERSHEY_SIMPLEX, 1.15, TEXT_DARK, 2, cv2.LINE_AA)

    cv2.putText(frame, "Click Close or press any key", (44, 960), cv2.FONT_HERSHEY_SIMPLEX, 0.66, TEXT_MUTED, 1, cv2.LINE_AA)
    return frame


def draw_summary_screen(summary: dict[str, Any], history: dict[str, Any]) -> None:
    """Show the analytics summary until Close or any key is pressed."""
    summary_frame = render_analytics_summary_frame(summary, history)
    close_rect = get_summary_close_rect(summary_frame)
    close_state = {"closed": False}

    def handle_summary_mouse(event: int, x: int, y: int, flags: int, param: Any) -> None:
        del flags, param
        if event == cv2.EVENT_LBUTTONDOWN and point_inside_rect(x, y, close_rect):
            close_state["closed"] = True

    cv2.namedWindow(SUMMARY_WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(SUMMARY_WINDOW, SUMMARY_SIZE[0], SUMMARY_SIZE[1])
    cv2.setMouseCallback(SUMMARY_WINDOW, handle_summary_mouse)

    while not close_state["closed"] and window_is_open(SUMMARY_WINDOW):
        cv2.imshow(SUMMARY_WINDOW, summary_frame)
        key = cv2.waitKey(30) & 0xFF
        if key != 255:
            break

    safe_destroy_window(SUMMARY_WINDOW)


def get_menu_item_rects(exercise_count: int) -> list[Rect]:
    """Return clickable exercise-card rectangles for the menu."""
    rects: list[Rect] = []
    y = 235
    for _ in range(exercise_count):
        rects.append((96, y, 1024, y + 86))
        y += 112
    return rects


def render_exercise_menu(
    exercise_items: list[tuple[str, ExerciseProfile]],
    selected_index: int = 0,
) -> np.ndarray:
    """Render the startup exercise selection screen."""
    width, height = MENU_SIZE
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    frame[:] = PAGE_BG

    cv2.rectangle(frame, (0, 0), (width, 132), STRAVA_ORANGE, -1)
    cv2.rectangle(frame, (0, 132), (width, 140), LIGHT_ORANGE, -1)
    cv2.putText(frame, "Choose an exercise", (56, 78), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 255, 255), 3, cv2.LINE_AA)
    cv2.putText(frame, "Click a card or press 1-4. Press Esc to quit.", (60, 176), cv2.FONT_HERSHEY_SIMPLEX, 0.72, TEXT_MUTED, 2, cv2.LINE_AA)

    for index, (_, profile) in enumerate(exercise_items):
        left, top, right, bottom = get_menu_item_rects(len(exercise_items))[index]
        is_selected = index == selected_index
        card_color = (255, 255, 255) if not is_selected else (255, 242, 232)
        border_color = CARD_BORDER if not is_selected else STRAVA_ORANGE
        cv2.rectangle(frame, (left, top), (right, bottom), card_color, -1)
        cv2.rectangle(frame, (left, top), (right, bottom), border_color, 2)
        cv2.rectangle(frame, (left, top), (left + 8, bottom), STRAVA_ORANGE, -1)
        cv2.putText(frame, str(index + 1), (left + 42, top + 55), cv2.FONT_HERSHEY_SIMPLEX, 1.08, STRAVA_ORANGE, 3, cv2.LINE_AA)
        cv2.putText(frame, profile.name, (left + 120, top + 55), cv2.FONT_HERSHEY_SIMPLEX, 1.0, TEXT_DARK, 2, cv2.LINE_AA)

    return frame


def choose_exercise() -> str:
    """Show a clickable startup menu and return the selected exercise key."""
    exercise_items = list(EXERCISE_PROFILES.items())
    selection = {"index": 0, "done": False}

    def handle_menu_mouse(event: int, x: int, y: int, flags: int, param: Any) -> None:
        del flags, param
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        for index, rect in enumerate(get_menu_item_rects(len(exercise_items))):
            if point_inside_rect(x, y, rect):
                selection["index"] = index
                selection["done"] = True
                break

    cv2.namedWindow(MENU_WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(MENU_WINDOW, MENU_SIZE[0], MENU_SIZE[1])
    cv2.setMouseCallback(MENU_WINDOW, handle_menu_mouse)

    try:
        while not selection["done"] and window_is_open(MENU_WINDOW):
            cv2.imshow(MENU_WINDOW, render_exercise_menu(exercise_items, int(selection["index"])))
            key = cv2.waitKey(30) & 0xFF

            if key in (27, ord("q")):
                raise KeyboardInterrupt("Exercise selection cancelled")
            if ord("1") <= key <= ord(str(len(exercise_items))):
                selection["index"] = key - ord("1")
                break
            if key in (13, 10):
                break
            if key in (82, ord("w")):
                selection["index"] = (int(selection["index"]) - 1) % len(exercise_items)
            if key in (84, ord("s")):
                selection["index"] = (int(selection["index"]) + 1) % len(exercise_items)
    finally:
        safe_destroy_window(MENU_WINDOW)

    exercise_key, profile = exercise_items[int(selection["index"])]
    print(f"Tracking: {profile.name}")
    return exercise_key


def window_is_open(window_name: str) -> bool:
    """Return False when an OpenCV window has been closed by the OS."""
    try:
        return cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) >= 1
    except cv2.error:
        return False


def safe_destroy_window(window_name: str) -> None:
    """Destroy one OpenCV window without surfacing backend errors."""
    try:
        cv2.destroyWindow(window_name)
        cv2.waitKey(1)
    except cv2.error:
        pass


def safe_destroy_all_windows() -> None:
    """Destroy all OpenCV windows without surfacing backend errors."""
    try:
        cv2.destroyAllWindows()
        cv2.waitKey(1)
    except cv2.error:
        pass


def open_camera(index: int = DEFAULT_CAMERA_INDEX) -> cv2.VideoCapture:
    """Open the webcam with a backend appropriate for the current platform."""
    system_name = platform.system()
    backends: list[int] = []

    if system_name == "Darwin":
        backends.append(cv2.CAP_AVFOUNDATION)
    elif system_name == "Windows":
        backends.append(cv2.CAP_DSHOW)
    elif system_name == "Linux":
        backends.append(cv2.CAP_V4L2)

    backends.append(cv2.CAP_ANY)

    for backend in backends:
        capture = cv2.VideoCapture(index, backend)
        if capture.isOpened():
            return capture
        capture.release()

    raise RuntimeError("Could not open webcam. Check camera permissions and connection.")


def create_pose_landmarker_options(model_path: Path = MODEL_PATH) -> PoseLandmarkerOptions:
    """Create MediaPipe pose landmarker options."""
    if not model_path.exists():
        raise FileNotFoundError(f"MediaPipe model file not found: {model_path}")

    return PoseLandmarkerOptions(
        base_options=BaseOptions(
            model_asset_path=str(model_path),
            delegate=BaseOptions.Delegate.CPU,
        ),
        running_mode=RunningMode.VIDEO,
        num_poses=1,
    )


def load_workout_history(path: Path = HISTORY_JSON_PATH) -> dict[str, Any]:
    """Load lifetime workout history, creating defaults for missing/corrupt files."""
    default_history: dict[str, Any] = {
        "total_workouts": 0,
        "lifetime_reps": 0,
        "longest_workout": 0.0,
        "longest_workout_sec": 0.0,
        "personal_best_rep_count": 0,
        "exercises": {},
    }

    if not path.exists():
        return default_history

    try:
        with path.open("r", encoding="utf-8") as history_file:
            loaded_history = json.load(history_file)
    except (json.JSONDecodeError, OSError):
        return default_history

    for key, value in default_history.items():
        loaded_history.setdefault(key, value)
    return loaded_history


def build_workout_summary(
    workout_id: str,
    exercise_name: str,
    started_at: str,
    ended_at: str,
    total_time: float,
    total_reps: int,
    rep_records: list[dict[str, Any]],
    angle_samples: list[float],
) -> dict[str, Any]:
    """Build the analytics summary for one workout."""
    rep_durations = [rep["duration_sec"] for rep in rep_records]
    rep_ranges = [rep["range_of_motion"] for rep in rep_records]
    return {
        "workout_id": workout_id,
        "exercise_name": exercise_name,
        "started_at": started_at,
        "ended_at": ended_at,
        "total_workout_time_sec": round(total_time, 2),
        "total_reps": total_reps,
        "rep_timestamps": [rep["timestamp"] for rep in rep_records],
        "rep_durations_sec": [round(duration, 2) for duration in rep_durations],
        "average_rep_duration_sec": safe_round(np.mean(rep_durations)) if rep_durations else "",
        "fastest_rep_sec": safe_round(min(rep_durations)) if rep_durations else "",
        "slowest_rep_sec": safe_round(max(rep_durations)) if rep_durations else "",
        "maximum_elbow_angle": safe_round(max(angle_samples)) if angle_samples else "",
        "minimum_elbow_angle": safe_round(min(angle_samples)) if angle_samples else "",
        "average_range_of_motion": safe_round(np.mean(rep_ranges)) if rep_ranges else "",
    }


def save_workout_analytics(
    summary: dict[str, Any],
    rep_records: list[dict[str, Any]],
    csv_path: Path = ANALYTICS_CSV_PATH,
    history_path: Path = HISTORY_JSON_PATH,
) -> dict[str, Any]:
    """Append workout analytics to CSV and update JSON history."""
    fieldnames = [
        "workout_id",
        "exercise_name",
        "started_at",
        "ended_at",
        "total_workout_time_sec",
        "total_reps",
        "average_rep_duration_sec",
        "fastest_rep_sec",
        "slowest_rep_sec",
        "maximum_elbow_angle",
        "minimum_elbow_angle",
        "average_range_of_motion",
        "rep_number",
        "rep_timestamp",
        "rep_time_from_start_sec",
        "rep_duration_sec",
        "rep_max_angle",
        "rep_min_angle",
        "rep_range_of_motion",
    ]
    file_is_new = not csv_path.exists() or csv_path.stat().st_size == 0

    with csv_path.open("a", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        if file_is_new:
            writer.writeheader()

        if rep_records:
            for rep in rep_records:
                row = {field: summary[field] for field in fieldnames[:12]}
                row.update(
                    {
                        "rep_number": rep["rep_number"],
                        "rep_timestamp": rep["timestamp"],
                        "rep_time_from_start_sec": round(rep["time_from_start_sec"], 2),
                        "rep_duration_sec": round(rep["duration_sec"], 2),
                        "rep_max_angle": round(rep["max_angle"], 2),
                        "rep_min_angle": round(rep["min_angle"], 2),
                        "rep_range_of_motion": round(rep["range_of_motion"], 2),
                    }
                )
                writer.writerow(row)
        else:
            row = {fieldname: "" for fieldname in fieldnames}
            for fieldname in fieldnames[:12]:
                row[fieldname] = summary[fieldname]
            writer.writerow(row)

    history = load_workout_history(history_path)
    history["total_workouts"] += 1
    history["lifetime_reps"] += int(summary["total_reps"])
    longest_workout = max(float(history.get("longest_workout", history.get("longest_workout_sec", 0.0))), float(summary["total_workout_time_sec"]))
    history["longest_workout"] = longest_workout
    history["longest_workout_sec"] = longest_workout
    history["personal_best_rep_count"] = max(int(history.get("personal_best_rep_count", 0)), int(summary["total_reps"]))

    exercise_name = summary["exercise_name"]
    exercise_history = history["exercises"].setdefault(
        exercise_name,
        {"total_workouts": 0, "lifetime_reps": 0, "personal_best_rep_count": 0},
    )
    exercise_history["total_workouts"] += 1
    exercise_history["lifetime_reps"] += int(summary["total_reps"])
    exercise_history["personal_best_rep_count"] = max(int(exercise_history.get("personal_best_rep_count", 0)), int(summary["total_reps"]))
    exercise_history["updated_at"] = datetime.now().isoformat(timespec="seconds")
    history["updated_at"] = datetime.now().isoformat(timespec="seconds")

    with history_path.open("w", encoding="utf-8") as history_file:
        json.dump(history, history_file, indent=2)

    return history


def update_rep_counter(state: WorkoutState, angle: float, frame_time: float) -> None:
    """Update rep state for the selected exercise without changing thresholds."""
    profile = state.profile

    if rep_ready(profile, angle):
        state.ready_frame_count += 1
    else:
        state.ready_frame_count = 0

    if state.ready_frame_count >= profile.required_frames:
        if state.stage != profile.ready_stage:
            state.current_rep_start_time = frame_time
            state.current_rep_angles = [angle]
        state.stage = profile.ready_stage
        state.rep_count_enabled = True
        state.count_frame_count = 0

    if state.rep_count_enabled and state.stage == profile.ready_stage and rep_counted(profile, angle):
        state.count_frame_count += 1
    else:
        state.count_frame_count = 0

    if state.count_frame_count < profile.required_frames:
        return

    rep_angles = state.current_rep_angles if state.current_rep_angles else [angle]
    rep_min_angle = min(rep_angles)
    rep_max_angle = max(rep_angles)
    rep_range = rep_max_angle - rep_min_angle

    if rep_range >= profile.min_rep_range:
        state.stage = profile.count_stage
        state.counter += 1
        state.rep_records.append(
            {
                "rep_number": state.counter,
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "time_from_start_sec": state.active_workout_time(frame_time),
                "duration_sec": max(frame_time - state.current_rep_start_time, 0.0),
                "max_angle": rep_max_angle,
                "min_angle": rep_min_angle,
                "range_of_motion": rep_range,
            }
        )
        print(f"{profile.name} reps: {state.counter}")

    state.count_frame_count = 0


def update_feedback(state: WorkoutState, feedback: Feedback) -> None:
    """Update visible feedback while preventing flicker."""
    if state.feedback_frames_remaining <= 0 or feedback[2] > state.feedback_priority or state.feedback_message == "Great Form":
        state.feedback_message = feedback[0]
        state.feedback_color = feedback[1]
        state.feedback_priority = feedback[2]
        state.feedback_frames_remaining = FEEDBACK_HOLD_FRAMES
    else:
        state.feedback_frames_remaining -= 1


def draw_tracker_ui(
    frame: np.ndarray,
    state: WorkoutState,
    frame_time: float,
    control_buttons: dict[str, Rect],
) -> None:
    """Draw tracker status panels and controls."""
    cv2.rectangle(frame, (0, 0), (330, 73), (245, 117, 16), -1)
    cv2.putText(frame, "REPS", (15, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.putText(frame, str(state.counter), (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(frame, state.profile.stage_label, (80, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.putText(frame, str(state.stage or "ready"), (78, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.35, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(frame, "TRACKING", (185, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.putText(frame, f"Tracking: {state.profile.name}"[:24], (183, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (255, 255, 255), 2, cv2.LINE_AA)

    cv2.rectangle(frame, (0, 78), (390, 138), state.feedback_color, -1)
    cv2.putText(frame, state.feedback_message, (15, 118), cv2.FONT_HERSHEY_SIMPLEX, 0.82, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(frame, f"TIME {format_seconds(state.active_workout_time(frame_time))}", (15, 168), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    draw_workout_controls(frame, state.paused, control_buttons)

    if state.paused:
        draw_pause_overlay(frame)
        draw_workout_controls(frame, state.paused, control_buttons)


def process_pose_frame(
    frame: np.ndarray,
    state: WorkoutState,
    landmarker: PoseLandmarker,
    frame_time: float,
) -> None:
    """Run pose detection and update tracking state for one frame."""
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
    timestamp = int(time.time() * 1000)
    result = landmarker.detect_for_video(mp_image, timestamp)
    height, width, _ = frame.shape

    if not result.pose_landmarks:
        update_feedback(state, ("Step into frame", WARNING_YELLOW, 5))
        return

    landmarks = result.pose_landmarks[0]
    measurements = get_exercise_measurements(landmarks, state.profile)
    angle = measurements["primary_angle"]

    if measurements["available"] and angle is not None:
        state.angle_samples.append(angle)
        state.current_rep_angles.append(angle)
        draw_live_angles(frame, measurements, width, height)
        update_rep_counter(state, angle, frame_time)

        angular_speed = 0.0
        if state.previous_angle is not None and state.previous_timestamp is not None:
            elapsed_seconds = max((timestamp - state.previous_timestamp) / 1000, 0.001)
            angle_delta = abs(angle - state.previous_angle)
            if angle_delta > SPEED_JITTER_THRESHOLD_DEGREES:
                angular_speed = angle_delta / elapsed_seconds

        feedback = get_exercise_feedback(state.selected_key, landmarks, measurements, state.stage, angular_speed)
        update_feedback(state, feedback)
        state.previous_angle = angle
        state.previous_timestamp = timestamp
    else:
        update_feedback(state, ("Step into frame", WARNING_YELLOW, 5))

    for landmark in landmarks:
        cv2.circle(frame, (int(landmark.x * width), int(landmark.y * height)), 5, (0, 255, 0), -1)


def build_summary_from_state(state: WorkoutState) -> dict[str, Any]:
    """Create analytics summary from current workout state."""
    return build_workout_summary(
        state.workout_id,
        state.profile.name,
        state.started_at,
        datetime.now().isoformat(timespec="seconds"),
        state.active_workout_time(),
        state.counter,
        state.rep_records,
        state.angle_samples,
    )


def run_tracker(selected_key: str) -> None:
    """Run webcam tracking for the selected exercise."""
    profile = EXERCISE_PROFILES[selected_key]
    state = WorkoutState(
        selected_key=selected_key,
        profile=profile,
    )
    state.current_rep_start_time = state.start_time
    control_buttons: dict[str, Rect] = {"pause": (0, 0, 0, 0), "stop": (0, 0, 0, 0)}
    capture: cv2.VideoCapture | None = None

    def handle_tracker_mouse(event: int, x: int, y: int, flags: int, param: Any) -> None:
        del flags, param
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        if point_inside_rect(x, y, control_buttons["stop"]):
            state.stop_requested = True
        elif point_inside_rect(x, y, control_buttons["pause"]):
            state.toggle_pause()

    try:
        capture = open_camera()
        options = create_pose_landmarker_options()
        cv2.namedWindow(TRACKER_WINDOW, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(TRACKER_WINDOW, handle_tracker_mouse)

        with PoseLandmarker.create_from_options(options) as landmarker:
            while capture.isOpened() and not state.stop_requested and window_is_open(TRACKER_WINDOW):
                ok, frame = capture.read()
                if not ok:
                    break

                frame = cv2.flip(frame, 1)
                frame_time = time.time()

                if not state.paused:
                    try:
                        process_pose_frame(frame, state, landmarker, frame_time)
                    except Exception as exc:
                        print(f"Pose processing error: {exc}")

                draw_tracker_ui(frame, state, frame_time, control_buttons)
                cv2.imshow(TRACKER_WINDOW, frame)
                key = cv2.waitKey(1) & 0xFF

                if key in (27, ord("s")):
                    state.stop_requested = True
                elif key == ord("p"):
                    state.toggle_pause()

    finally:
        if capture is not None:
            capture.release()
        safe_destroy_window(TRACKER_WINDOW)

    summary = build_summary_from_state(state)
    history = save_workout_analytics(summary, state.rep_records)
    print("Workout summary saved to", ANALYTICS_CSV_PATH)
    print("Workout history saved to", HISTORY_JSON_PATH)
    draw_summary_screen(summary, history)
    safe_destroy_all_windows()


def main() -> int:
    """Application entry point."""
    try:
        selected_key = choose_exercise()
        run_tracker(selected_key)
        return 0
    except KeyboardInterrupt:
        print("Workout cancelled.")
        return 130
    except Exception as exc:
        print(f"Error: {exc}")
        return 1
    finally:
        safe_destroy_all_windows()


if __name__ == "__main__":
    sys.exit(main())
