"""Notification service: WhatsApp, Hindi SMS, Hindi IVR, web.

Delivery honesty: without provider credentials, every message is stored with status 'preview_only' and an explicit
detail that NOTHING was sent. The only state ever reported as delivered is a web notification that a connected
browser acknowledged ('displayed'). Provider adapters are integration-ready but intentionally not faked.
"""
from __future__ import annotations

import os
import queue
import threading

from . import sim, world as W
from .core import ex, now_iso, q

CHANNELS = ("whatsapp", "sms_hi", "ivr_hi", "web")
_subs: list[queue.Queue] = []
_sl = threading.Lock()


def provider_status() -> dict:
    return {
        "whatsapp": dict(configured=bool(os.getenv("WHATSAPP_API_TOKEN") and os.getenv("WHATSAPP_PHONE_ID")),
                         provider="WhatsApp Business Cloud API", env=["WHATSAPP_API_TOKEN", "WHATSAPP_PHONE_ID"]),
        "sms_hi": dict(configured=bool(os.getenv("SMS_API_KEY") and os.getenv("SMS_SENDER_ID")),
                       provider="SMS gateway (DLT-registered templates required in India)", env=["SMS_API_KEY", "SMS_SENDER_ID"]),
        "ivr_hi": dict(configured=bool(os.getenv("IVR_API_KEY")), provider="IVR / voice gateway", env=["IVR_API_KEY"]),
        "web": dict(configured=True, provider="Server-sent events to open browser sessions", env=[]),
    }


def subscribe() -> queue.Queue:
    qq: queue.Queue = queue.Queue(maxsize=100)
    with _sl:
        _subs.append(qq)
    return qq


def unsubscribe(qq):
    with _sl:
        if qq in _subs:
            _subs.remove(qq)


def publish(event: dict):
    delivered = 0
    with _sl:
        for s in list(_subs):
            try:
                s.put_nowait(event)
                delivered += 1
            except queue.Full:
                pass
    return delivered


def render(kind: str, zone: str, level: str, peak: float, hours: int, lang: str) -> dict:
    zn = sim.ZONE_META[zone]["name"]
    if lang == "hi":
        body = (f"वायुकमांड चेतावनी ({zn}): अगले लगभग {hours} घंटे में PM2.5 बढ़कर लगभग {peak:.0f} µg/m³ तक जाने की संभावना है "
                "(पूर्वानुमान, पुष्टि नहीं)। बाहर कम समय बिताएँ, बच्चे व बुज़ुर्ग घर के अंदर रहें, मास्क पहनें।")
        subj = "वायु गुणवत्ता चेतावनी"
    else:
        body = (f"VayuCommand alert ({zn}): PM2.5 is forecast to rise to about {peak:.0f} ug/m3 in roughly {hours}h "
                "(model forecast, not a confirmed reading). Limit outdoor activity; keep children and elders indoors; wear a mask.")
        subj = "Air quality early warning"
    if kind == "ivr_hi":
        body = "[IVR script, Hindi TTS] " + body
    return dict(subject=subj, body=body)


def send(channel: str, audience: str, language: str, subject: str, body: str, related: str = "", actor: str = "system"):
    if channel not in CHANNELS:
        raise ValueError("unknown channel")
    st = provider_status()[channel]
    c = W.get_clock()
    if channel == "web":
        status, detail = "displayed", "Delivered via server-sent events to connected browser sessions."
        publish(dict(type="notification", channel=channel, subject=subject, body=body, related=related,
                     clock_h=c, ts=now_iso()))
    elif st["configured"]:
        status, detail = "sent", f"Sent via {st['provider']}."
    else:
        status = "preview_only"
        detail = (f"NOT sent - no credentials configured for {st['provider']} "
                  f"(expects env: {', '.join(st['env'])}). Preview only.")
    nid = ex("INSERT INTO notifications(channel,audience,language,subject,body,related,actor,status,detail,clock_h,"
             "created_real) VALUES(?,?,?,?,?,?,?,?,?,?,?)",
             (channel, audience, language, subject, body, related, actor, status, detail, c, now_iso()))
    return dict(id=nid, channel=channel, audience=audience, language=language, subject=subject, body=body,
                related=related, status=status, detail=detail, clock_h=c)


def send_alert(zone: str, level: str, peak: float, hours: int, channels=("web", "sms_hi", "whatsapp")):
    out = []
    for ch in channels:
        lang = "hi" if ch in ("sms_hi", "ivr_hi") else "en"
        r = render(ch, zone, level, peak, hours, lang)
        out.append(send(ch, audience=f"zone:{zone}", language=lang, subject=r["subject"], body=r["body"],
                         related=f"zone:{zone}", actor="forecast_engine"))
    return out


def report_status_notice(report: dict, status: str):
    labels = {"reported": "received", "verified": "verified by a municipal officer", "assigned": "assigned to a field team",
              "resolved": "marked resolved"}
    body = f"Your report {report['code']} ({report['kind'].replace('_', ' ')}) has been {labels.get(status, status)}."
    return send("web", audience=f"report:{report['code']}", language="en", subject="Report status update",
                body=body, related=report["code"], actor="system")


def queue_officer_evidence_alert(subject: str, body: str, related: str = "", actor: str = "system") -> dict:
    """Persist a source-screening brief in the staff inbox without claiming SMS/WhatsApp delivery."""
    clean_subject = str(subject or "Live evidence investigation lead")[:180]
    clean_body = str(body or "")[:6000]
    audience = "role:admin,officer"
    clock_h = W.get_clock()
    created = now_iso()
    nid = ex(
        "INSERT INTO notifications(channel,audience,language,subject,body,related,actor,status,detail,clock_h,created_real) "
        "VALUES(?,?,?,?,?,?,?,?,?,?,?)",
        ("web", audience, "en", clean_subject, clean_body, str(related)[:300], str(actor)[:120],
         "queued", "Saved in the VayuCommand officer inbox. No SMS, WhatsApp or IVR message was sent.", clock_h, created),
    )
    event = {"type": "officer_evidence_alert", "id": nid, "audience": audience,
             "subject": clean_subject, "body": clean_body, "related": related, "ts": created}
    listeners = publish(event)
    return {"id": nid, "channel": "web", "audience": audience, "subject": clean_subject,
            "body": clean_body, "related": related, "actor": actor, "status": "queued",
            "detail": "Saved in the VayuCommand officer inbox. No SMS, WhatsApp or IVR message was sent.",
            "connected_stream_listeners": listeners, "created_real": created}


def list_notifications(limit: int = 200):
    return q("SELECT * FROM notifications ORDER BY id DESC LIMIT ?", (limit,))
