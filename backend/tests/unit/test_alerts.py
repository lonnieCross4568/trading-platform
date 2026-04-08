"""Tests for alert delivery and health alert transitions."""
from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from core.alerts import _last_health_status, _last_sent_at, dispatch_alert, maybe_emit_health_alert


class TestDispatchAlert:
    def setup_method(self):
        _last_sent_at.clear()
        _last_health_status.clear()

    def _mock_session(self):
        resp = MagicMock()
        resp.raise_for_status = MagicMock()
        cm = MagicMock()
        cm.__aenter__ = AsyncMock(return_value=resp)
        cm.__aexit__ = AsyncMock(return_value=False)
        session = MagicMock()
        session.post.return_value = cm
        session.__aenter__ = AsyncMock(return_value=session)
        session.__aexit__ = AsyncMock(return_value=False)
        return session

    @pytest.mark.asyncio
    async def test_posts_to_configured_webhook(self):
        session = self._mock_session()
        with patch("core.alerts.settings") as s, patch("aiohttp.ClientSession", return_value=session):
            s.alerting_enabled = True
            s.alert_webhook_url.get_secret_value.return_value = "https://alerts.example.test"
            s.alert_sms_enabled = False
            s.alert_request_timeout_seconds = 5.0
            s.alert_cooldown_seconds = 300
            result = await dispatch_alert(
                title="db down",
                message="database unreachable",
                severity="critical",
                service="gateway",
            )

        assert result["status"] == "sent"
        session.post.assert_called_once()
        assert result["channels"][0]["channel"] == "webhook"

    @pytest.mark.asyncio
    async def test_second_alert_with_same_key_is_suppressed(self):
        session = self._mock_session()
        with patch("core.alerts.settings") as s, patch("aiohttp.ClientSession", return_value=session):
            s.alerting_enabled = True
            s.alert_webhook_url.get_secret_value.return_value = "https://alerts.example.test"
            s.alert_sms_enabled = False
            s.alert_request_timeout_seconds = 5.0
            s.alert_cooldown_seconds = 300
            await dispatch_alert(
                title="db down",
                message="database unreachable",
                severity="critical",
                service="gateway",
                dedupe_key="gateway:db",
            )
            result = await dispatch_alert(
                title="db down",
                message="database unreachable",
                severity="critical",
                service="gateway",
                dedupe_key="gateway:db",
            )

        assert result["status"] == "suppressed"
        session.post.assert_called_once()

    @pytest.mark.asyncio
    async def test_posts_to_azure_sms_when_configured(self):
        session = self._mock_session()
        fake_result = MagicMock(
            successful=True,
            message_id="sms-123",
            http_status_code=202,
            to="+15551234567",
            error_message=None,
        )
        fake_client = MagicMock()
        fake_client.send.return_value = [fake_result]
        fake_sms_client_cls = MagicMock()
        fake_sms_client_cls.from_connection_string.return_value = fake_client
        fake_module = MagicMock(SmsClient=fake_sms_client_cls)
        with patch("core.alerts.settings") as s, \
             patch("aiohttp.ClientSession", return_value=session), \
             patch("core.alerts.import_module", return_value=fake_module):
            s.alerting_enabled = True
            s.alert_webhook_url.get_secret_value.return_value = ""
            s.alert_sms_enabled = True
            s.alert_sms_provider = "azure_communication_services"
            s.alert_sms_to = "+15551234567"
            s.alert_sms_from = "+18005550123"
            s.azure_communication_services_connection_string.get_secret_value.return_value = "endpoint=https://example/;accesskey=secret"
            s.alert_request_timeout_seconds = 5.0
            s.alert_cooldown_seconds = 300
            result = await dispatch_alert(
                title="rebalance staged",
                message="A paper rebalance plan is ready.",
                severity="info",
                service="gateway",
            )

        assert result["status"] == "sent"
        session.post.assert_not_called()
        fake_sms_client_cls.from_connection_string.assert_called_once()
        fake_client.send.assert_called_once()
        assert fake_client.send.call_args.kwargs["from_"] == "+18005550123"
        assert fake_client.send.call_args.kwargs["to"] == ["+15551234567"]
        assert "rebalance staged" in fake_client.send.call_args.kwargs["message"]
        assert result["channels"][1]["channel"] == "sms"


class TestHealthAlertTransitions:
    def setup_method(self):
        _last_sent_at.clear()
        _last_health_status.clear()

    @pytest.mark.asyncio
    async def test_degraded_health_dispatches_alert(self):
        with patch("core.alerts.dispatch_alert", new=AsyncMock(return_value={"status": "sent"})) as mock_dispatch:
            await maybe_emit_health_alert({
                "service": "market-data",
                "status": "degraded",
                "checks": {"redis": {"status": "error"}},
            })

        mock_dispatch.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_recovery_dispatches_after_degraded(self):
        with patch("core.alerts.dispatch_alert", new=AsyncMock(return_value={"status": "sent"})) as mock_dispatch:
            await maybe_emit_health_alert({
                "service": "market-data",
                "status": "degraded",
                "checks": {"redis": {"status": "error"}},
            })
            await maybe_emit_health_alert({
                "service": "market-data",
                "status": "ok",
                "checks": {"redis": {"status": "ok"}},
            })

        assert mock_dispatch.await_count == 2
