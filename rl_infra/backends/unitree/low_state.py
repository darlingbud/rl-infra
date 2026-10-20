"""Stable, copy-only representation of every readable Go2 ``LowState`` field."""
from __future__ import annotations

import numpy as np


LOW_STATE_ARRAY_SPECS = {
    "head": ((2,), np.uint8),
    "sn": ((2,), np.uint32),
    "version": ((2,), np.uint32),
    "imu_quaternion": ((4,), np.float32),
    "imu_gyroscope": ((3,), np.float32),
    "imu_accelerometer": ((3,), np.float32),
    "imu_rpy": ((3,), np.float32),
    "motor_mode": ((20,), np.uint8),
    "motor_q": ((20,), np.float32),
    "motor_dq": ((20,), np.float32),
    "motor_ddq": ((20,), np.float32),
    "motor_tau_est": ((20,), np.float32),
    "motor_q_raw": ((20,), np.float32),
    "motor_dq_raw": ((20,), np.float32),
    "motor_ddq_raw": ((20,), np.float32),
    "motor_temperature": ((20,), np.uint8),
    "motor_lost": ((20,), np.uint32),
    "motor_reserve": ((20, 2), np.uint32),
    "bms_version": ((2,), np.uint8),
    "bms_bq_ntc": ((2,), np.uint8),
    "bms_mcu_ntc": ((2,), np.uint8),
    "bms_cell_voltage": ((15,), np.uint16),
    "foot_force": ((4,), np.int16),
    "foot_force_est": ((4,), np.int16),
    "wireless_remote": ((40,), np.uint8),
    "temperature_ntc": ((2,), np.uint8),
    "fan_frequency": ((4,), np.uint16),
}

LOW_STATE_SCALAR_NAMES = (
    "level_flag", "frame_reserve", "bandwidth", "imu_temperature",
    "bms_status", "bms_soc", "bms_current", "bms_cycle", "tick",
    "bit_flag", "adc_reel", "power_voltage", "power_current", "reserve", "crc",
)


def _copied_array(value, dtype) -> np.ndarray:
    """Normalize both IDL defaults (lists) and CycloneDDS byte arrays."""
    if isinstance(value, (bytes, bytearray, memoryview)):
        return np.frombuffer(value, dtype=dtype).copy()
    return np.asarray(value, dtype=dtype).copy()


def extract_low_state_fields(message) -> dict:
    """Copy one DDS sample into numpy/scalar values without retaining it.

    Arrays stay in native SDK/DDS order.  The raw IMU quaternion is preserved;
    normalization, joint remapping and filtering belong to the ``robot`` view.
    """
    motors = message.motor_state
    bms = message.bms_state
    return {
        "head": _copied_array(message.head, np.uint8),
        "level_flag": int(message.level_flag),
        "frame_reserve": int(message.frame_reserve),
        "sn": _copied_array(message.sn, np.uint32),
        "version": _copied_array(message.version, np.uint32),
        "bandwidth": int(message.bandwidth),
        "imu_quaternion": _copied_array(
            message.imu_state.quaternion, np.float32),
        "imu_gyroscope": _copied_array(
            message.imu_state.gyroscope, np.float32),
        "imu_accelerometer": _copied_array(
            message.imu_state.accelerometer, np.float32),
        "imu_rpy": _copied_array(message.imu_state.rpy, np.float32),
        "imu_temperature": int(message.imu_state.temperature),
        "motor_mode": np.asarray([item.mode for item in motors], dtype=np.uint8),
        "motor_q": np.asarray([item.q for item in motors], dtype=np.float32),
        "motor_dq": np.asarray([item.dq for item in motors], dtype=np.float32),
        "motor_ddq": np.asarray([item.ddq for item in motors], dtype=np.float32),
        "motor_tau_est": np.asarray(
            [item.tau_est for item in motors], dtype=np.float32),
        "motor_q_raw": np.asarray([item.q_raw for item in motors], dtype=np.float32),
        "motor_dq_raw": np.asarray(
            [item.dq_raw for item in motors], dtype=np.float32),
        "motor_ddq_raw": np.asarray(
            [item.ddq_raw for item in motors], dtype=np.float32),
        "motor_temperature": np.asarray(
            [item.temperature for item in motors], dtype=np.uint8),
        "motor_lost": np.asarray([item.lost for item in motors], dtype=np.uint32),
        "motor_reserve": np.asarray(
            [item.reserve for item in motors], dtype=np.uint32),
        "bms_version": np.asarray(
            [bms.version_high, bms.version_low], dtype=np.uint8),
        "bms_status": int(bms.status),
        "bms_soc": int(bms.soc),
        "bms_current": int(bms.current),
        "bms_cycle": int(bms.cycle),
        "bms_bq_ntc": _copied_array(bms.bq_ntc, np.uint8),
        "bms_mcu_ntc": _copied_array(bms.mcu_ntc, np.uint8),
        "bms_cell_voltage": _copied_array(bms.cell_vol, np.uint16),
        "foot_force": _copied_array(message.foot_force, np.int16),
        "foot_force_est": _copied_array(message.foot_force_est, np.int16),
        "tick": int(message.tick),
        "wireless_remote": _copied_array(message.wireless_remote, np.uint8),
        "bit_flag": int(message.bit_flag),
        "adc_reel": float(message.adc_reel),
        "temperature_ntc": np.asarray(
            [message.temperature_ntc1, message.temperature_ntc2], dtype=np.uint8),
        "power_voltage": float(message.power_v),
        "power_current": float(message.power_a),
        "fan_frequency": _copied_array(message.fan_frequency, np.uint16),
        "reserve": int(message.reserve),
        "crc": int(message.crc),
    }
