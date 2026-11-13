"""IMU noise models for synthesis, with the origin of every number.

Synthetic IMU data only shows how the algorithms behave UNDER THESE ASSUMPTIONS. It says nothing about a
particular real device until that device has been measured (Allan variance at rest, then a moving check).

Sources (read 2026-11-13):
 [DS-RS]   RealSense D400 Series Datasheet Rev 021 (Oct 2025), doc 337029-017, tables 4-24/4-25:
           D435i / D455 carry a Bosch BMI055 (older builds) or BMI085 (builds after Intel PCN 118035-00, Feb 2021);
           D405 has no IMU.  Rates: BMI055 accel 62.5 / 250 Hz, gyro 200 / 400 Hz; BMI085 accel 100 / 200 Hz, gyro 200 / 400 Hz.
           https://dev.realsenseai.com/docs/realsense-stereo-series-product-family-datasheet/
 [DS-055]  Bosch BST-BMI055-DS000-08 rev 1.2 (typical values): accel noise density 150 ug/sqrt(Hz), zero-g offset +-70 mg;
           gyro noise 0.014 deg/s/sqrt(Hz), zero-rate offset +-1 deg/s, +-0.015 deg/s per K.
 [DS-085]  Bosch BST-BMI085-DS000-16 rev 1.6 (typical): accel noise density 135 (Z) / 105 (X, Y) ug/sqrt(Hz), zero-g offset 20 mg;
           gyro figures as BMI055.   https://www.bosch-sensortec.com/media/boschsensortec/downloads/datasheets/bst-bmi085-ds001.pdf
 [AV]      Third-party Allan-variance log of one D435i, 3 h at rest (ori-drs/allan_variance_ros README):
           gyro angle random walk 0.0079-0.0099 deg/sqrt(s), gyro bias instability 0.0005-0.0014 deg/s, rate random walk
           0.00007-0.00028 deg/s/sqrt(s); accel velocity random walk 0.0033-0.0108 m/s/sqrt(s), accel bias instability 0.0005-0.0015 m/s^2.
           https://github.com/ori-drs/allan_variance_ros
 Neither Bosch datasheet states bias random walk; where a model needs one it is taken from [AV] or marked ASSUMED.
 The turn-on gyro offset is removed by the algorithm from the rest period before each shot, so the datasheet +-1 deg/s
 matters only if the camera is not at rest then.
"""
import numpy as np
from imu import ImuNoise, G

_d = np.radians
MODELS = {
    'ideal': ImuNoise('ideal', 1e-9, 1e-12, 0., 1e-9, 1e-12, 0., 400., 400., {'all': 'noise-free reference; shows the discretisation floor of the code only'}),
    # Datasheet typicals, uncalibrated accelerometer offset: the pessimistic end.
    'bmi055_datasheet': ImuNoise('bmi055_datasheet', _d(0.014), _d(0.00028), _d(1.0), 150e-6 * G, 3e-4, 0.070 * G, 200., 62.5, {
        'gyro_noise_density': '[DS-055] 0.014 deg/s/sqrt(Hz)', 'gyro_turn_on_bias': '[DS-055] zero-rate offset +-1 deg/s, used as 1 sigma',
        'gyro_bias_walk': '[AV] worst-axis rate random walk 0.00028 deg/s/sqrt(s) (third party, one unit)',
        'accel_noise_density': '[DS-055] 150 ug/sqrt(Hz)', 'accel_turn_on_bias': '[DS-055] zero-g offset +-70 mg, used as 1 sigma (no user calibration)',
        'accel_bias_walk': 'ASSUMED 3e-4 m/s^3/sqrt(Hz); not in the datasheet', 'rates': '[DS-RS] gyro 200 Hz, accel 62.5 Hz'}),
    'bmi085_datasheet': ImuNoise('bmi085_datasheet', _d(0.014), _d(0.00028), _d(1.0), 135e-6 * G, 3e-4, 0.020 * G, 200., 100., {
        'gyro_noise_density': '[DS-085] 0.014 deg/s/sqrt(Hz)', 'gyro_turn_on_bias': '[DS-085] +-1 deg/s, used as 1 sigma',
        'gyro_bias_walk': '[AV] 0.00028 deg/s/sqrt(s) (measured on a BMI055-era D435i; ASSUMED similar)',
        'accel_noise_density': '[DS-085] 135 ug/sqrt(Hz) (Z axis, the larger value)', 'accel_turn_on_bias': '[DS-085] zero-g offset 20 mg, used as 1 sigma',
        'accel_bias_walk': 'ASSUMED 3e-4 m/s^3/sqrt(Hz); not in the datasheet', 'rates': '[DS-RS] gyro 200 Hz, accel 100 Hz'}),
    # One measured D435i at rest + an accelerometer offset left after a user calibration (assumed).
    'd435i_allan_calibrated': ImuNoise('d435i_allan_calibrated', _d(0.0099), _d(0.00028), _d(0.05), 0.0108, 3e-4, 0.05, 200., 62.5, {
        'gyro_noise_density': '[AV] worst-axis angle random walk 0.0099 deg/sqrt(s)', 'gyro_bias_walk': '[AV] 0.00028 deg/s/sqrt(s)',
        'gyro_turn_on_bias': 'ASSUMED 0.05 deg/s residual after subtracting a rest-period mean',
        'accel_noise_density': '[AV] worst-axis velocity random walk 0.0108 m/s/sqrt(s) (larger than the datasheet typical)',
        'accel_turn_on_bias': 'ASSUMED 0.05 m/s^2 (about 5 mg) left after a six-position calibration; not a published figure',
        'accel_bias_walk': 'ASSUMED 3e-4 m/s^3/sqrt(Hz)', 'rates': '[DS-RS] gyro 200 Hz, accel 62.5 Hz'}),
}

# Stereo depth noise used when degrading simulated depth: RMS = z^2 * subpixel / (focal_px * baseline).
# Formula and subpixel ~0.08 from the RealSense self-calibration / tuning white papers
# (https://dev.realsenseai.com/download/9277/, https://dev.realsenseai.com/docs/tuning-depth-cameras-for-best-performance).
# Baselines from [DS-RS]: D435(i) 50 mm, D455 95 mm, D405 18 mm.
DEPTH_NOISE = {
    'none': None,
    'd435_like': {'subpixel': 0.08, 'baseline_m': 0.050, 'source': 'RMS formula with subpixel 0.08, baseline 50 mm; applied at this camera\'s focal length'},
    'd455_like': {'subpixel': 0.08, 'baseline_m': 0.095, 'source': 'RMS formula with subpixel 0.08, baseline 95 mm'},
    'd405_like': {'subpixel': 0.08, 'baseline_m': 0.018, 'source': 'RMS formula with subpixel 0.08, baseline 18 mm'},
}


def degrade_depth(frame, model, rng):
    """Return a copy of the frame with range-dependent Gaussian depth noise (no holes, no edge artefacts: a mild model)."""
    import copy
    if model is None: return frame
    f = copy.copy(frame); z = frame.depth.astype(float)
    sig = z * z * model['subpixel'] / (frame.K[0, 0] * model['baseline_m'])
    f.depth = (z + rng.normal(0, 1, z.shape) * sig).astype(np.float32)
    return f
