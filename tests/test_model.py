"""Session serialization fidelity — the guarantee behind save/load."""

from __future__ import annotations

from bacounter.model import (
    CountResult,
    GridSpec,
    Plate,
    Scan,
    Session,
    Spot,
    SpotStatus,
)


def _sample_session() -> Session:
    spot = Spot(
        row=0,
        col=0,
        label="A1",
        roi=(10.0, 20.0, 40.0, 50.0),
        status=SpotStatus.TNTC,
        reviewed=True,
        notes="looks confluent",
        result=CountResult(
            points=[(12.0, 22.0), (30.0, 40.0)],
            count=250,
            method="area_estimate",
            params={"mean_area": 55.0},
            flags=["tntc"],
            area_stats={"coverage": 0.8},
        ),
    )
    plate = Plate(
        id=1,
        label="plate-1",
        quad=[(0.0, 0.0), (100.0, 0.0), (100.0, 80.0), (0.0, 80.0)],
        grid=GridSpec(corners=[(5, 5), (95, 5), (95, 75), (5, 75)]),
        spots=[spot],
        low_signal=False,
    )
    return Session(
        scan=Scan(path="/tmp/img.tif", sha256="abc123", width=100, height=80, dpi=600),
        plates=[plate],
        method="watershed",
        params={"min_distance": 7},
    )


def test_session_json_roundtrip_is_lossless():
    original = _sample_session()
    restored = Session.model_validate_json(original.model_dump_json())

    assert restored == original
    # Spot-check the deeply nested, editable bits that save/load must preserve.
    spot = restored.plates[0].spots[0]
    assert spot.status is SpotStatus.TNTC
    assert spot.reviewed is True
    assert spot.result is not None
    assert spot.result.count == 250
    assert spot.result.points == [(12.0, 22.0), (30.0, 40.0)]
    assert spot.result.n_points == 2


def test_count_reported_number_can_exceed_marked_points():
    # Estimation methods report more than they mark; the model must allow it.
    r = CountResult(points=[(1.0, 1.0)], count=200)
    assert r.count == 200
    assert r.n_points == 1


def test_touch_updates_modified():
    s = _sample_session()
    before = s.modified
    s.modified = 0.0
    s.touch()
    assert s.modified > 0.0 and s.modified != before
