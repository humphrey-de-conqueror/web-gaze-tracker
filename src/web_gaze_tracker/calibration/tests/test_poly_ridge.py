from web_gaze_tracker.calibration.api.contracts import (
    CalibrationSampleDTO,
    calibrate_v1,
    map_to_screen_v1,
)
from web_gaze_tracker.calibration.infrastructure.poly_ridge import PolyRidgeCalibrator


def test_poly_ridge_calibrates_and_predicts_accurately():
    # Synthetic nonlinear relationship: x depends on yaw + yaw^2
    samples = []
    for i in range(9):
        gy = -10.0 + (i % 3) * 10.0
        gp = -8.0 + (i // 3) * 8.0
        tx = 960.0 + 40.0 * gy + 0.5 * (gy ** 2)
        ty = 540.0 + 35.0 * gp - 0.3 * (gp ** 2)
        samples.append(
            CalibrationSampleDTO(
                gaze_yaw_deg=gy,
                gaze_pitch_deg=gp,
                head_yaw_deg=0.0,
                head_pitch_deg=0.0,
                head_roll_deg=0.0,
                face_distance_cm=60.0,
                target_x_px=tx,
                target_y_px=ty,
            )
        )

    calibrator = PolyRidgeCalibrator(alpha=0.1)
    calibrate_v1(calibrator, samples)

    pred = map_to_screen_v1(calibrator, 5.0, 4.0, 0.0, 0.0, 0.0, 60.0, 1000.0)
    expected_x = 960.0 + 40.0 * 5.0 + 0.5 * (5.0 ** 2)
    expected_y = 540.0 + 35.0 * 4.0 - 0.3 * (4.0 ** 2)

    assert abs(pred.x_px - expected_x) < 15.0
    assert abs(pred.y_px - expected_y) < 15.0
