"""웹 UI 폼 값(문자열) → DiffMotor 변환."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def test_build_motor_converts_every_numeric_field_from_strings():
    """폼은 모든 값을 문자열로 보낸다. 새로 생긴 모델 필드(rate_scale · web_sigma ·
    web_cohorts · ignition_time)도 숫자로 바뀌어야 한다 — 전엔 rate_scale 이 문자열로
    들어가 실행이 TypeError 로 멈췄다."""
    import gre_web
    m = gre_web.build_motor({"d_outer": "60", "motor": {
        "rate_scale": "0.7", "web_sigma": "0.5", "web_cohorts": "3",
        "ignition_time": "0.1", "density": "1.69", "propellant": "KNSB",
        "ends_burn": True}})
    assert m.rate_scale == 0.7 and m.web_sigma == 0.5 and m.ignition_time == 0.1
    assert isinstance(m.web_cohorts, int) and m.web_cohorts == 3
    assert m.propellant == "KNSB"


def test_build_motor_maps_null_to_none_or_default():
    """비워 둔 선택 항목('null')은 None, 일반 항목은 기본값."""
    import gre_web
    m = gre_web.build_motor({"d_outer": "60", "motor": {
        "expansion_ratio": "null", "rate_scale": "", "propellant": "KNSB"}})
    assert m.expansion_ratio is None and m.rate_scale == 1.0
