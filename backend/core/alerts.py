"""
Minimal alert delivery for operational failures.

Alerts are sent to a configured webhook endpoint with cooldown-based dedupe so
health probes and repeated upstream failures do not cause alert storms.
"""
from __future__ import annotations

import asyncio
import logging
import time
import uuid
from datetime import datetime, timezone
from importlib import import_module
from typing import Any

import aiohttp

from core.config import get_settings
from core.db import AsyncSessionFactory
from core.orm_models import AlertDeliveryRow
from core.repositories.alert_delivery_repository import AlertDeliveryRepository

logger = logging.getLogger(__name__)
settings = get_settings()

_last_sent_at: dict[str, float] = {}
_last_health_status: dict[str, str] = {}


def _format_alert_message(
    *,
    title: str,
    message: str,
    severity: str,
    service: str,
) -> str:
    severity_label = severity.upper()
    return (
        f"[{severity_label}] {service}\n"
        f"{title}\n"
        f"{message}"
    )


async def _dispatch_webhook_alert(
    *,
    payload: dict[str, Any],
) -> dict[str, Any]:
    webhook_url = settings.alert_webhook_url.get_secret_value()
    if not webhook_url:
        return {"status": "disabled", "channel": "webhook"}

    timeout = aiohttp.ClientTimeout(total=settings.alert_request_timeout_seconds)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        async with session.post(webhook_url, json=payload) as resp:
            resp.raise_for_status()

    logger.warning("Webhook alert sent for %s: %s", payload["service"], payload["title"])
    return {
        "status": "sent",
        "channel": "webhook",
        "delivery_status": "accepted",
    }


def _send_azure_sms_sync(
    *,
    connection_string: str,
    from_number: str,
    to_number: str,
    body: str,
) -> dict[str, Any]:
    sms_module = import_module("azure.communication.sms")
    sms_client_cls = getattr(sms_module, "SmsClient")
    sms_client = sms_client_cls.from_connection_string(connection_string)
    responses = sms_client.send(
        from_=from_number,
        to=[to_number],
        message=body,
        enable_delivery_report=True,
        tag="vectoralpha-alert",
    )
    result = responses[0] if isinstance(responses, list) and responses else responses
    successful = bool(getattr(result, "successful", False)) if result is not None else False
    return {
        "successful": successful,
        "message_id": getattr(result, "message_id", None),
        "http_status_code": getattr(result, "http_status_code", None),
        "to": getattr(result, "to", to_number),
        "error_message": getattr(result, "error_message", None),
    }


async def _dispatch_azure_sms_alert(
    *,
    title: str,
    message: str,
    severity: str,
    service: str,
    details: dict[str, Any],
) -> dict[str, Any]:
    if not settings.alert_sms_enabled:
        return {"status": "disabled", "channel": "sms"}
    if settings.alert_sms_provider != "azure_communication_services":
        logger.warning(
            "SMS alert provider %s is not supported",
            settings.alert_sms_provider,
        )
        return {"status": "disabled", "channel": "sms"}

    connection_string = (
        settings.acs_connection_string.get_secret_value().strip()
        or settings.azure_communication_services_connection_string.get_secret_value().strip()
    )
    to_number = settings.alert_sms_to.strip()
    from_number = settings.alert_sms_from.strip()
    if not all([connection_string, to_number, from_number]):
        logger.info("SMS alert suppressed: Azure Communication Services settings not fully configured")
        return {"status": "disabled", "channel": "sms"}

    body = _format_alert_message(
        title=title,
        message=message,
        severity=severity,
        service=service,
    )
    try:
        send_result = await asyncio.wait_for(
            asyncio.to_thread(
                _send_azure_sms_sync,
                connection_string=connection_string,
                from_number=from_number,
                to_number=to_number,
                body=body,
            ),
            timeout=settings.alert_request_timeout_seconds,
        )
    except Exception as exc:
        logger.warning(
            "Azure Communication Services SMS alert failed for %s: %s",
            service,
            exc,
            extra={"alert_details": details},
        )
        return {"status": "failed", "channel": "sms", "reason": str(exc)}

    if not send_result["successful"]:
        reason = str(send_result.get("error_message") or "ACS SMS send returned unsuccessful")
        logger.warning(
            "Azure Communication Services SMS alert unsuccessful for %s: %s",
            service,
            reason,
            extra={"alert_details": details},
        )
        return {
            "status": "failed",
            "channel": "sms",
            "reason": reason,
            "message_id": send_result.get("message_id"),
            "provider_status": "rejected",
            "http_status_code": send_result.get("http_status_code"),
        }

    logger.warning(
        "SMS alert sent for %s: %s",
        service,
        title,
        extra={"alert_details": details},
    )
    return {
        "status": "sent",
        "channel": "sms",
        "delivery_status": "accepted",
        "message_id": send_result.get("message_id"),
        "provider_status": "accepted",
        "http_status_code": send_result.get("http_status_code"),
    }


def _parse_optional_uuid(value: Any) -> uuid.UUID | None:
    if value is None:
        return None
    try:
        return uuid.UUID(str(value))
    except (ValueError, TypeError, AttributeError):
        return None


async def _persist_alert_delivery_results(
    *,
    payload: dict[str, Any],
    dedupe_key: str | None,
    channel_results: list[dict[str, Any]],
) -> None:
    if not channel_results:
        return

    details = dict(payload.get("details") or {})
    user_id = _parse_optional_uuid(details.get("user_id"))
    strategy_id = _parse_optional_uuid(details.get("strategy_id"))
    session_id = _parse_optional_uuid(details.get("session_id"))
    occurred_at = datetime.fromtimestamp(float(payload.get("timestamp") or time.time()), tz=timezone.utc)

    async with AsyncSessionFactory() as db:
        repo = AlertDeliveryRepository(db)
        for channel_result in channel_results:
            await repo.add(
                AlertDeliveryRow(
                    id=uuid.uuid4(),
                    user_id=user_id,
                    strategy_id=strategy_id,
                    session_id=session_id,
                    dedupe_key=dedupe_key,
                    service=str(payload.get("service") or ""),
                    title=str(payload.get("title") or ""),
                    message=str(payload.get("message") or ""),
                    severity=str(payload.get("severity") or "info"),
                    channel=str(channel_result.get("channel") or "unknown"),
                    status=str(channel_result.get("status") or "unknown"),
                    delivery_status=(
                        str(channel_result.get("delivery_status"))
                        if channel_result.get("delivery_status") is not None
                        else None
                    ),
                    reason=(
                        str(channel_result.get("reason"))
                        if channel_result.get("reason") is not None
                        else None
                    ),
                    message_id=(
                        str(channel_result.get("message_id"))
                        if channel_result.get("message_id") is not None
                        else None
                    ),
                    provider_status=(
                        str(channel_result.get("provider_status"))
                        if channel_result.get("provider_status") is not None
                        else None
                    ),
                    http_status_code=(
                        int(channel_result.get("http_status_code"))
                        if channel_result.get("http_status_code") is not None
                        else None
                    ),
                    details=details,
                    occurred_at=occurred_at,
                )
            )
        await db.commit()


async def dispatch_alert(
    *,
    title: str,
    message: str,
    severity: str,
    service: str,
    details: dict[str, Any] | None = None,
    dedupe_key: str | None = None,
) -> dict[str, Any]:
    webhook_url = settings.alert_webhook_url.get_secret_value()
    sms_enabled = settings.alert_sms_enabled
    if not settings.alerting_enabled or (not webhook_url and not sms_enabled):
        logger.info("Alert suppressed for %s (%s): alerting not configured", service, title)
        return {"status": "disabled"}

    key = dedupe_key or f"{service}:{severity}:{title}"
    now = time.monotonic()
    last_sent = _last_sent_at.get(key)
    if last_sent is not None and now - last_sent < settings.alert_cooldown_seconds:
        return {"status": "suppressed", "dedupe_key": key}

    payload = {
        "title": title,
        "message": message,
        "severity": severity,
        "service": service,
        "timestamp": time.time(),
        "details": details or {},
    }

    channel_results = []
    webhook_result = await _dispatch_webhook_alert(payload=payload)
    channel_results.append(webhook_result)
    sms_result = await _dispatch_azure_sms_alert(
        title=title,
        message=message,
        severity=severity,
        service=service,
        details=details or {},
    )
    channel_results.append(sms_result)

    try:
        await _persist_alert_delivery_results(
            payload=payload,
            dedupe_key=key,
            channel_results=channel_results,
        )
    except Exception as exc:  # pragma: no cover - fail open on alert persistence
        logger.warning("Failed to persist alert delivery results: %s", exc)

    sent_any = any(result.get("status") == "sent" for result in channel_results)
    if sent_any:
        _last_sent_at[key] = now
        return {"status": "sent", "dedupe_key": key, "channels": channel_results}

    failed_any = any(result.get("status") == "failed" for result in channel_results)
    if failed_any:
        return {"status": "failed", "dedupe_key": key, "channels": channel_results}

    return {"status": "disabled", "dedupe_key": key, "channels": channel_results}


async def maybe_emit_health_alert(health_payload: dict[str, Any]) -> dict[str, Any]:
    service = str(health_payload.get("service", "unknown"))
    status = str(health_payload.get("status", "unknown"))
    previous = _last_health_status.get(service)
    _last_health_status[service] = status

    if status == "degraded":
        failed_checks = [
            name for name, payload in (health_payload.get("checks") or {}).items()
            if payload.get("status") == "error"
        ]
        return await dispatch_alert(
            title=f"{service} health degraded",
            message=(
                f"{service} reported degraded health"
                + (f"; failing checks: {', '.join(failed_checks)}" if failed_checks else "")
            ),
            severity="critical",
            service=service,
            details=health_payload,
            dedupe_key=f"health:{service}:degraded",
        )

    if status == "ok" and previous == "degraded":
        return await dispatch_alert(
            title=f"{service} health recovered",
            message=f"{service} health endpoint recovered to ok",
            severity="info",
            service=service,
            details=health_payload,
            dedupe_key=f"health:{service}:recovered",
        )

    return {"status": "noop"}
