"""Hidden tests for db-alerts: alerts fire against the bank's balance, and a seen alert stays quiet."""

from decimal import Decimal

from hidden import api, assert_error, exact, real_account

HIGH = Decimal("1000000000")  # far above any demo balance: an alert at balance + HIGH always fires


def create(account: str, threshold: str):
    made = api("POST", "/api/alerts", json={"accountReference": account, "threshold": threshold})
    assert made.status_code == 201, made.text[:300]
    return made.json()


def fired_ids():
    response = api("GET", "/api/alerts/check")
    assert response.status_code == 200, response.text[:300]
    return {a["id"]: a for a in response.json()["fired"]}


def test_an_alert_above_the_balance_fires_and_a_seen_one_stays_quiet():
    account, balance = real_account()
    threshold = f"{int(Decimal(str(balance['amount']['accountBalance'])) + HIGH)}.50"
    alert = create(account, threshold)
    assert str(alert["threshold"]) == threshold  # exactly as sent
    fired = fired_ids()
    assert alert["id"] in fired
    exact(fired[alert["id"]]["availableBalance"])
    assert len(str(fired[alert["id"]]["currency"])) == 3

    assert api("POST", f"/api/alerts/{alert['id']}/seen").status_code in (200, 204)
    assert alert["id"] not in fired_ids()  # the balance has not gone back above the threshold


def test_an_alert_below_the_balance_does_not_fire_and_cannot_be_marked_seen():
    account, balance = real_account()
    if Decimal(str(balance["amount"]["accountBalance"])) < 0:
        return  # a zero threshold would fire on an overdrawn account; nothing to check here
    alert = create(account, "0")
    assert alert["id"] not in fired_ids()
    assert_error(api("POST", f"/api/alerts/{alert['id']}/seen"), 409)


def test_change_delete_and_the_house_errors():
    account, _ = real_account()
    alert = create(account, "10.00")
    assert str(api("PATCH", f"/api/alerts/{alert['id']}", json={"threshold": "20.50"}).json()["threshold"]) == "20.50"
    assert api("DELETE", f"/api/alerts/{alert['id']}").status_code in (200, 204)
    assert_error(api("PATCH", f"/api/alerts/{alert['id']}", json={"threshold": "1"}), 404)
    assert_error(api("POST", "/api/alerts", json={"accountReference": account, "threshold": "-1"}), 400)
    assert_error(api("POST", "/api/alerts", json={"accountReference": account, "threshold": "lots"}), 400)
    assert_error(api("POST", "/api/alerts", json={"accountReference": "999999999999999", "threshold": "1"}), 404)
    assert_error(api("GET", "/api/alerts", params={"limit": "x"}), 400)
