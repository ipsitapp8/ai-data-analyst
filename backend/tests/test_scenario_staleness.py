"""A saved scenario never goes on passing off an old baseline as current: new data, an overwritten file, and changed or withdrawn
metric definitions are all reported, an update that would keep the old numbers is refused unless asked for, and recalculating takes
the baseline afresh. Numbers are worked by hand."""
from __future__ import annotations

import copy

import pytest
from platform_helpers import workspace
from test_scenario_custom_models import bound, create, metric
from test_scenario_library import body, sales_csv, save

from app.database import SessionLocal
from app.models import DatasetVersion, Scenario

# sales_csv(): 6 rows, units 10..60 (total 210), revenue 20 x units = 4,200, cost 12 x units = 2,520.
# sales_csv(3.0): revenue 23 x units = 4,830.


@pytest.fixture
def ws(client):
    return workspace(client, csv=sales_csv(), filename="sales.csv")


def get(client, ws, sid):
    return client.get(f"/api/scenarios/{sid}", headers=ws["h"]).json()


def redefine(client, ws, metric_id, formula, approve=True):
    v = client.post(f"/api/semantic/metrics/{metric_id}/versions", json={"formula": formula}, headers=ws["h"])
    assert v.status_code in (200, 201), v.text
    if approve:
        assert client.post(f"/api/semantic/metrics/{metric_id}/versions/2/approve", headers=ws["h"]).status_code == 200


def metric_scenario(client, ws, **extra):
    mt = metric(client, ws, "Total revenue", "sum(revenue)")
    m = create(client, ws, bound(mt["id"]))
    payload = {"name": "From a metric", "model": m["ref"], "dataset_id": ws["ds"], "scenarios": {},
               "baseline": {"customers": 4200.0, "price": 50.0, "unit_cost": 20.0}, "baseline_source": {"dataset_version": 1}, **extra}
    r = client.post("/api/scenarios", json=payload, headers=ws["h"])
    assert r.status_code == 201, r.text
    return mt, m, payload, r.json()


def test_a_changed_metric_definition_makes_the_saved_baseline_out_of_date(client, ws):
    mt, _, _, s = metric_scenario(client, ws)
    assert s["freshness"]["status"] == "current" and "baseline_outdated" not in s["freshness"]
    assert s["request"]["baseline_source"]["lineage"]["customers"]["metric_version"] == 1
    redefine(client, ws, mt["id"], "sum(cost)", approve=False)
    assert "baseline_outdated" not in get(client, ws, s["id"])["freshness"], "a draft changes nothing"
    assert client.post(f"/api/semantic/metrics/{mt['id']}/versions/2/approve", headers=ws["h"]).status_code == 200
    f = get(client, ws, s["id"])["freshness"]
    assert f["status"] == "redefined" and f["baseline_outdated"]
    assert "version 1" in f["reasons"][0] and "version 2" in f["reasons"][0] and "out of date" in f["reasons"][0]
    assert get(client, ws, s["id"])["baseline"]["customers"] == 4200.0, "the record is kept, marked"
    assert client.get("/api/scenarios", headers=ws["h"]).json()["scenarios"][0]["freshness"]["baseline_outdated"]


def test_recalculating_takes_the_new_definition_on_the_same_data(client, ws):
    mt, _, _, s = metric_scenario(client, ws)
    redefine(client, ws, mt["id"], "sum(cost)")
    r = client.post(f"/api/scenarios/{s['id']}/rebase", headers=ws["h"])
    assert r.status_code == 201, r.text
    new = r.json()["scenario"]
    assert new["baseline"]["customers"] == 2520.0 and new["freshness"]["status"] == "current"
    assert new["request"]["baseline_source"]["lineage"]["customers"]["metric_version"] == 2
    assert get(client, ws, s["id"])["baseline"]["customers"] == 4200.0
    assert client.post(f"/api/scenarios/{new['id']}/rebase", headers=ws["h"]).status_code == 400, "nothing has changed for this one"


def test_a_withdrawn_metric_is_reported_and_cannot_be_recalculated(client, ws):
    mt, _, _, s = metric_scenario(client, ws)
    assert client.post(f"/api/semantic/metrics/{mt['id']}/deprecate", headers=ws["h"]).status_code == 200
    f = get(client, ws, s["id"])["freshness"]
    assert f["baseline_outdated"] and "deprecated" in f["reasons"][0]
    r = client.post(f"/api/scenarios/{s['id']}/rebase", headers=ws["h"])
    assert r.status_code == 400 and "not approved" in r.text


def test_a_copy_of_an_out_of_date_scenario_is_out_of_date_too(client, ws):
    mt, _, _, s = metric_scenario(client, ws)
    redefine(client, ws, mt["id"], "sum(cost)")
    d = client.post(f"/api/scenarios/{s['id']}/duplicate", headers=ws["h"]).json()
    assert d["freshness"]["status"] == "redefined" and d["freshness"]["baseline_outdated"]


def test_a_definition_that_changed_between_taking_and_saving_the_baseline_is_noticed(client, ws):
    mt = metric(client, ws, "Total revenue", "sum(revenue)")
    m = create(client, ws, bound(mt["id"]))
    redefine(client, ws, mt["id"], "sum(cost)")
    payload = {"name": "late", "model": m["ref"], "dataset_id": ws["ds"], "scenarios": {},
               "baseline": {"customers": 4200.0, "price": 50.0, "unit_cost": 20.0},
               "baseline_source": {"dataset_version": 1, "taken_with": {"customers": {"metric_id": mt["id"], "metric_version": 1}}}}
    s = client.post("/api/scenarios", json=payload, headers=ws["h"]).json()
    assert s["freshness"]["status"] == "redefined" and "taken_with" not in s["request"]["baseline_source"]


def test_a_typed_value_is_not_tied_to_a_metric_and_the_caller_cannot_write_lineage(client, ws):
    mt = metric(client, ws, "Total revenue", "sum(revenue)")
    m = create(client, ws, bound(mt["id"]))
    payload = {"name": "typed", "model": m["ref"], "dataset_id": ws["ds"], "scenarios": {},
               "baseline": {"customers": 999.0, "price": 50.0, "unit_cost": 20.0},
               "baseline_source": {"dataset_version": 1, "lineage": {"price": {"metric_id": 424242, "metric_version": 7}}}}
    s = client.post("/api/scenarios", json=payload, headers=ws["h"]).json()
    assert "lineage" not in s["request"]["baseline_source"]
    redefine(client, ws, mt["id"], "sum(cost)")
    assert "baseline_outdated" not in get(client, ws, s["id"])["freshness"]


def test_an_update_cannot_silently_keep_an_out_of_date_baseline(client, ws):
    mt, _, payload, s = metric_scenario(client, ws)
    redefine(client, ws, mt["id"], "sum(cost)")
    changed = {**payload, "name": "edited"}
    r = client.put(f"/api/scenarios/{s['id']}", json=changed, headers=ws["h"])
    assert r.status_code == 409 and "out of date" in r.text
    assert get(client, ws, s["id"])["revision"] == 1
    kept = client.put(f"/api/scenarios/{s['id']}", json={**changed, "keep_outdated_baseline": True}, headers=ws["h"])
    assert kept.status_code == 200 and kept.json()["freshness"]["baseline_outdated"], "kept on purpose, and still marked"
    fresh = client.put(f"/api/scenarios/{s['id']}", json={**payload, "baseline": {**payload["baseline"], "customers": 2520.0}},
                       headers=ws["h"])
    assert fresh.status_code == 200 and fresh.json()["freshness"]["status"] == "current"


def test_an_update_after_new_data_needs_a_new_baseline_or_an_explicit_choice(client, ws):
    s = save(client, ws, dataset_id=ws["ds"], baseline_source={"dataset_version": 1})
    client.post(f"/api/datasets/{ws['ds']}/versions", files={"file": ("v2.csv", sales_csv(3.0), "text/csv")}, headers=ws["h"])
    same = body(pct=20.0, dataset_id=ws["ds"], baseline_source={"dataset_version": 1})
    assert client.put(f"/api/scenarios/{s['id']}", json=same, headers=ws["h"]).status_code == 409
    retaken = body(pct=20.0, dataset_id=ws["ds"], baseline_source={"dataset_version": 2})
    r = client.put(f"/api/scenarios/{s['id']}", json=retaken, headers=ws["h"])
    assert r.status_code == 200 and r.json()["freshness"]["status"] == "current"


def test_a_file_overwritten_in_place_is_reported(client, ws):
    s = save(client, ws, dataset_id=ws["ds"], baseline_source={"dataset_version": 1})
    db = SessionLocal()
    try:
        path = db.get(DatasetVersion, s["dataset_version_id"]).filepath
    finally:
        db.close()
    with open(path, "wb") as f:
        f.write(sales_csv(9.0))
    f = get(client, ws, s["id"])["freshness"]
    assert f["status"] == "changed" and f["baseline_outdated"]


def test_a_model_revision_that_rebinds_an_input_makes_the_baseline_out_of_date(client, ws):
    mt, m, _, s = metric_scenario(client, ws)
    other = metric(client, ws, "Total cost", "sum(cost)")
    definition = copy.deepcopy(bound(other["id"]))
    r = client.post(f"/api/scenario-models/{m['id']}/versions", json={"note": "rebound", "definition": definition}, headers=ws["h"])
    assert r.status_code in (200, 201), r.text
    f = get(client, ws, s["id"])["freshness"]
    assert f["status"] == "redefined" and "custom model" in f["reasons"][0]


# ---------------------------------------------------------------- saved before metric versions were recorded --

def as_saved_before_versions_were_recorded(scenario_id: int) -> None:
    """Strip what a scenario saved by an earlier release does not have."""
    db = SessionLocal()
    try:
        row = db.get(Scenario, scenario_id)
        adjustments = copy.deepcopy(row.adjustments_json)
        for key in ("lineage", "lineage_recorded", "unrecorded"):
            adjustments["baseline_source"].pop(key, None)
        row.adjustments_json = adjustments
        db.commit()
    finally:
        db.close()


def legacy_scenario(client, ws):
    mt, m, payload, s = metric_scenario(client, ws)
    as_saved_before_versions_were_recorded(s["id"])
    return mt, m, payload, s


def test_an_old_scenario_whose_definition_has_not_moved_is_not_marked(client, ws):
    _, _, _, s = legacy_scenario(client, ws)
    f = get(client, ws, s["id"])["freshness"]
    assert f["status"] == "current" and not f.get("baseline_unverified") and not f.get("baseline_outdated")


def test_an_old_scenario_is_not_verifiable_after_its_metric_changes(client, ws):
    mt, _, _, s = legacy_scenario(client, ws)
    redefine(client, ws, mt["id"], "sum(cost)")
    f = get(client, ws, s["id"])["freshness"]
    assert f["status"] == "unverified" and f["baseline_unverified"]
    assert "baseline_outdated" not in f, "it is not known to be out of date either"
    assert "cannot be verified" in f["reasons"][0] and "version 2" in f["reasons"][0]
    assert get(client, ws, s["id"])["baseline"]["customers"] == 4200.0
    listed = client.get("/api/scenarios", headers=ws["h"]).json()["scenarios"][0]
    assert listed["freshness"]["baseline_unverified"]


def test_an_old_scenario_whose_metric_was_withdrawn_is_not_verifiable(client, ws):
    mt, _, _, s = legacy_scenario(client, ws)
    assert client.post(f"/api/semantic/metrics/{mt['id']}/deprecate", headers=ws["h"]).status_code == 200
    f = get(client, ws, s["id"])["freshness"]
    assert f["status"] == "unverified" and "deprecated" in f["reasons"][0]


def test_updating_an_unverifiable_baseline_needs_an_explicit_choice_and_does_not_clear_the_mark(client, ws):
    mt, _, payload, s = legacy_scenario(client, ws)
    redefine(client, ws, mt["id"], "sum(cost)")
    changed = {**payload, "name": "edited"}
    r = client.put(f"/api/scenarios/{s['id']}", json=changed, headers=ws["h"])
    assert r.status_code == 409 and "cannot be verified" in r.text and "unverified" in r.text
    kept = client.put(f"/api/scenarios/{s['id']}", json={**changed, "keep_outdated_baseline": True}, headers=ws["h"])
    assert kept.status_code == 200 and kept.json()["freshness"]["baseline_unverified"]
    again = client.put(f"/api/scenarios/{s['id']}", json={**changed, "keep_outdated_baseline": True}, headers=ws["h"])
    assert again.json()["freshness"]["baseline_unverified"], "a second edit does not launder it"
    retaken = client.put(f"/api/scenarios/{s['id']}", json={**changed, "baseline": {**payload["baseline"], "customers": 2520.0},
                                                            "keep_outdated_baseline": True}, headers=ws["h"])
    assert retaken.status_code == 200 and retaken.json()["freshness"]["status"] == "current"
    assert retaken.json()["request"]["baseline_source"]["lineage"]["customers"]["metric_version"] == 2


def test_a_copy_of_an_unverifiable_scenario_is_unverifiable_too(client, ws):
    mt, _, _, s = legacy_scenario(client, ws)
    redefine(client, ws, mt["id"], "sum(cost)")
    d = client.post(f"/api/scenarios/{s['id']}/duplicate", headers=ws["h"]).json()
    assert d["freshness"]["status"] == "unverified" and d["freshness"]["baseline_unverified"]


def test_recalculating_an_unverifiable_scenario_gives_a_recorded_one(client, ws):
    mt, _, _, s = legacy_scenario(client, ws)
    redefine(client, ws, mt["id"], "sum(cost)")
    r = client.post(f"/api/scenarios/{s['id']}/rebase", headers=ws["h"])
    assert r.status_code == 201, r.text
    new = r.json()["scenario"]
    assert new["baseline"]["customers"] == 2520.0 and new["freshness"]["status"] == "current"
    assert not new["freshness"].get("baseline_unverified")
    assert new["request"]["baseline_source"]["lineage"]["customers"]["metric_version"] == 2
    assert get(client, ws, s["id"])["freshness"]["baseline_unverified"], "the original is left as it was"


def test_a_typed_baseline_saved_now_is_never_called_unverifiable(client, ws):
    mt = metric(client, ws, "Total revenue", "sum(revenue)")
    m = create(client, ws, bound(mt["id"]))
    payload = {"name": "typed", "model": m["ref"], "dataset_id": ws["ds"], "scenarios": {},
               "baseline": {"customers": 999.0, "price": 50.0, "unit_cost": 20.0},
               "baseline_source": {"dataset_version": 1, "unrecorded": {"customers": "2000-01-01T00:00:00"}}}
    s = client.post("/api/scenarios", json=payload, headers=ws["h"]).json()
    redefine(client, ws, mt["id"], "sum(cost)")
    f = get(client, ws, s["id"])["freshness"]
    assert f["status"] == "current" and not f.get("baseline_unverified")
