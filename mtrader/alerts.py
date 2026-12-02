"""Failure / risk alerts. GitHub already e-mails you when a workflow run fails; this adds an optional
push notification. Set ALERT_WEBHOOK_URL to an ntfy.sh topic URL, a Discord webhook or a Slack webhook."""
from __future__ import annotations

import logging
import os

import requests

log = logging.getLogger("mtrader.alerts")


def alert(title: str, message: str, level: str = "warning") -> None:
    log.warning("ALERT [%s] %s: %s", level, title, message)
    from . import storage
    storage.append_jsonl("alerts.jsonl", {"time": storage.now_iso(), "level": level, "title": title,
                                          "message": message})
    url = os.environ.get("ALERT_WEBHOOK_URL", "").strip()
    if not url:
        return
    text = f"[momentum-paper] {title}: {message}"
    try:
        if "discord.com" in url:
            requests.post(url, json={"content": text[:1900]}, timeout=15)
        elif "hooks.slack.com" in url:
            requests.post(url, json={"text": text}, timeout=15)
        else:  # ntfy.sh or any endpoint that accepts a plain-text body
            requests.post(url, data=text.encode(), headers={"Title": title[:200],
                          "Priority": "high" if level == "error" else "default"}, timeout=15)
    except requests.RequestException as e:
        log.error("could not deliver alert: %s", e)
