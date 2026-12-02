"""Recalculating a saved scenario says when the change is not only new data.

A saved scenario holds numbers. If today's calculation no longer gives those numbers from the very data they were taken
from (an earlier definition, or a typed value), a recalculation must say so rather than present the whole move as new data.
"""
from platform_helpers import workspace
from test_scenario_e2e import MAP, baseline_from_data, csv_bytes


def save(client, ws, baseline):
    r = client.post("/api/scenarios", json={"name": "S", "model": "unit_economics", "baseline": baseline, "scenarios": {},
                                            "dataset_id": ws["ds"], "baseline_source": {"dataset_version": 1, "mapping": MAP}},
                    headers=ws["h"])
    assert r.status_code == 201, r.text
    return r.json()


def newer_data(client, ws):
    up = client.post(f"/api/datasets/{ws['ds']}/versions", files={"file": ("v2.csv", csv_bytes(24.0), "text/csv")}, headers=ws["h"])
    assert up.status_code == 200, up.text


def test_a_saved_value_that_the_same_data_no_longer_gives_is_disclosed_and_kept(client):
    ws = workspace(client, csv=csv_bytes(20.0), filename="sales.csv")
    base = baseline_from_data(client, ws)["inputs"]
    old = save(client, ws, {**base, "price": 21.0})              # as an earlier calculation would have saved it
    newer_data(client, ws)
    r = client.post(f"/api/scenarios/{old['id']}/rebase", headers=ws["h"])
    assert r.status_code == 201, r.text
    r = r.json()
    assert r["same_data_differences"] == {"price": {"saved": 21.0, "recalculated": 20.0}}
    assert "version 1" in r["definition_note"] and "earlier definition" in r["definition_note"]
    assert client.get(f"/api/scenarios/{old['id']}", headers=ws["h"]).json()["baseline"]["price"] == 21.0


def test_a_change_that_comes_only_from_new_data_carries_no_definition_warning(client):
    ws = workspace(client, csv=csv_bytes(20.0), filename="sales.csv")
    same = save(client, ws, baseline_from_data(client, ws)["inputs"])
    newer_data(client, ws)
    r = client.post(f"/api/scenarios/{same['id']}/rebase", headers=ws["h"]).json()
    assert r["same_data_differences"] == {} and r["definition_note"] is None
    assert r["inputs"]["price"] == {"was": 20.0, "now": 24.0}
