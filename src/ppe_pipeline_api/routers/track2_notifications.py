"""Track2 reviewer-notification email subscribers -- backs
`/track2/notifications`.

Each subscriber also chooses WHICH kinds of email they get. The choice
is stored on their SNS subscription as a filter policy -- see
`ppe_pipeline_api.notify` -- so SNS does the filtering for every
publisher, and there is no second copy in the app's config to drift.
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel

import hashlib
from .. import record_store, pull_control
from .. import notify
from .. import track2_shared as t2
from ..auth import require_session

router = APIRouter()


def _pending_key(email):
    identity = t2.reviewer_notifications_topic_arn() + ':' + email.strip().lower()
    return {'kind': 'dismissed_notification_invitation', 'sort': hashlib.sha256(identity.encode()).hexdigest()}


def _pending_hidden(email):
    if not record_store.enabled(): return False
    return bool(record_store.Table(pull_control.TABLE_NAME).get_item(Key=_pending_key(email)).get('Item'))


def _show_pending(email):
    if record_store.enabled():
        record_store.Table(pull_control.TABLE_NAME).delete_item(Key=_pending_key(email))


def _events_of(subscription_arn: str) -> list | None:
    """What a confirmed subscriber receives. None when it cannot be read.

    An unconfirmed subscriber has no ARN yet, and SNS will not show its
    attributes until it does.
    """
    if not subscription_arn.startswith("arn:"):
        return None
    try:
        attrs = t2.sns.get_subscription_attributes(
            SubscriptionArn=subscription_arn).get("Attributes") or {}
    except Exception as exc:                                     # noqa: BLE001
        print(f"Could not read subscription attributes: {exc}")
        return None
    return notify.events_from_policy(attrs.get("FilterPolicy"))


def _list_subscriptions() -> list[dict]:
    subscriptions = []
    kwargs: dict = {}
    while True:
        response = t2.sns.list_subscriptions_by_topic(TopicArn=t2.reviewer_notifications_topic_arn(), **kwargs)
        subscriptions.extend(response.get("Subscriptions", []))
        token = response.get("NextToken")
        if not token:
            break
        kwargs["NextToken"] = token
    return [
        {
            "subscription_arn": s["SubscriptionArn"],
            "email": s["Endpoint"],
            "confirmed": s["SubscriptionArn"].startswith("arn:"),
            "events": _events_of(s["SubscriptionArn"]),
        }
        for s in subscriptions
        if s["Protocol"] == "email" and s["SubscriptionArn"] != "Deleted"
        and not (s["SubscriptionArn"] == "PendingConfirmation" and _pending_hidden(s["Endpoint"]))
    ]


@router.get("")
def get_notifications(session=Depends(require_session)) -> dict:
    return {
        "subscriptions": _list_subscriptions(),
        # The choices, from the one place that defines them, so the page
        # never offers a kind nothing knows how to filter on.
        "events": [{"key": k, "label": v, "kiv": k in notify.KIV}
                   for k, v in notify.EVENTS.items()],
    }


def _clean(events: list | None) -> list:
    if events is None:
        return list(notify.DEFAULT_EVENTS)
    unknown = [e for e in events if e not in notify.EVENTS]
    if unknown:
        raise HTTPException(status_code=422, detail=f"Unknown notification kind: {', '.join(unknown)}.")
    return list(events)


class AddSubscriptionRequest(BaseModel):
    email: str
    # Which kinds to send. Omitted: everything that is sent today.
    events: list[str] | None = None


@router.post("/add")
def add_subscription(payload: AddSubscriptionRequest, session=Depends(require_session)) -> dict:
    email = payload.email.strip()
    if not email:
        raise HTTPException(status_code=422, detail="No email address given.")
    events = _clean(payload.events)
    # Set at subscribe time: an unconfirmed subscription has no ARN to
    # set it on afterwards, and the choice must already hold for the
    # first email after they confirm.
    t2.sns.subscribe(TopicArn=t2.reviewer_notifications_topic_arn(), Protocol="email",
                     Endpoint=email,
                     Attributes={"FilterPolicy": notify.filter_policy(events)})
    _show_pending(email)
    return {"email": email, "message": f"Confirmation email sent to {email} -- they must click the link before notifications start."}


class EventsRequest(BaseModel):
    subscription_arn: str
    events: list[str]


@router.post("/events")
def set_events(payload: EventsRequest, session=Depends(require_session)) -> dict:
    """Change which kinds of email one subscriber receives."""
    if not payload.subscription_arn.startswith("arn:"):
        raise HTTPException(
            status_code=422,
            detail="That subscriber has not confirmed their email yet, so AWS has no "
                   "subscription to change. Their choices were set when they were added.",
        )
    events = _clean(payload.events)
    try:
        t2.sns.set_subscription_attributes(
            SubscriptionArn=payload.subscription_arn,
            AttributeName="FilterPolicy",
            AttributeValue=notify.filter_policy(events),
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not save: {exc}")
    return {"subscription_arn": payload.subscription_arn, "events": notify.events_from_policy(
        notify.filter_policy(events))}


class RemoveSubscriptionRequest(BaseModel):
    subscription_arn: str
    email: str = ""


@router.post("/remove")
def remove_subscription(payload: RemoveSubscriptionRequest, session=Depends(require_session)) -> dict:
    if payload.subscription_arn == "Deleted":
        return {"removed": True}
    if not payload.subscription_arn:
        raise HTTPException(status_code=422, detail="No subscription specified.")
    if payload.subscription_arn == 'PendingConfirmation':
        if not payload.email.strip():
            raise HTTPException(status_code=422, detail='Select the pending subscriber email.')
        rows = _list_subscriptions()
        row = next((r for r in rows if r['email'].lower() == payload.email.strip().lower()), None)
        if row and row['confirmed']:
            t2.sns.unsubscribe(SubscriptionArn=row['subscription_arn'])
            return {'removed': True, 'message': 'Subscriber removed.'}
        if not record_store.enabled():
            raise HTTPException(status_code=400, detail='Removing pending entries requires SQL settings storage.')
        record_store.Table(pull_control.TABLE_NAME).put_item(Item=_pending_key(payload.email))
        return {'removed': True, 'message': 'Pending entry removed from this list. AWS cannot cancel an unconfirmed invitation. The email link remains valid until it expires; if confirmed, the subscriber will appear again so you can unsubscribe them.'}
    if not payload.subscription_arn.startswith('arn:'):
        raise HTTPException(status_code=422, detail='Invalid subscription identifier.')
    t2.sns.unsubscribe(SubscriptionArn=payload.subscription_arn)
    return {"removed": True}
