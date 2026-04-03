"""Unit tests for ORM model definitions."""
from __future__ import annotations

import uuid
from datetime import datetime, timezone

from core.orm_models import Base, StrategyRow, StrategyVersionRow, UserRow


class TestUserRow:
    def test_tablename(self):
        assert UserRow.__tablename__ == "users"

    def test_instantiation(self):
        uid = uuid.uuid4()
        row = UserRow(
            id=uid,
            email="test@example.com",
            name="Test User",
            password_hash="hashed",
        )
        assert row.id == uid
        assert row.email == "test@example.com"
        assert row.name == "Test User"
        assert row.password_hash == "hashed"

    def test_default_role(self):
        row = UserRow(
            id=uuid.uuid4(),
            email="a@b.com",
            name="A",
            password_hash="h",
        )
        assert row.role == "trader"

    def test_default_is_active(self):
        row = UserRow(
            id=uuid.uuid4(),
            email="a@b.com",
            name="A",
            password_hash="h",
        )
        assert row.is_active is True

    def test_last_login_nullable(self):
        row = UserRow(
            id=uuid.uuid4(),
            email="a@b.com",
            name="A",
            password_hash="h",
        )
        assert row.last_login is None


class TestStrategyRow:
    def test_tablename(self):
        assert StrategyRow.__tablename__ == "strategies"

    def test_instantiation(self):
        sid = uuid.uuid4()
        uid = uuid.uuid4()
        row = StrategyRow(
            id=sid,
            user_id=uid,
            name="My Strategy",
            type="mean_reversion",
        )
        assert row.id == sid
        assert row.user_id == uid
        assert row.name == "My Strategy"
        assert row.type == "mean_reversion"

    def test_default_status(self):
        row = StrategyRow(
            id=uuid.uuid4(),
            user_id=uuid.uuid4(),
            name="S",
            type="T",
        )
        assert row.status == "draft"

    def test_default_description_empty(self):
        row = StrategyRow(
            id=uuid.uuid4(),
            user_id=uuid.uuid4(),
            name="S",
            type="T",
        )
        assert row.description == ""

    def test_current_version_id_nullable(self):
        row = StrategyRow(
            id=uuid.uuid4(),
            user_id=uuid.uuid4(),
            name="S",
            type="T",
        )
        assert row.current_version_id is None


class TestStrategyVersionRow:
    def test_tablename(self):
        assert StrategyVersionRow.__tablename__ == "strategy_versions"

    def test_instantiation(self):
        vid = uuid.uuid4()
        sid = uuid.uuid4()
        uid = uuid.uuid4()
        row = StrategyVersionRow(
            id=vid,
            strategy_id=sid,
            version=1,
            config={"rsi_period": 14},
            created_by=uid,
        )
        assert row.id == vid
        assert row.strategy_id == sid
        assert row.version == 1
        assert row.config == {"rsi_period": 14}
        assert row.created_by == uid

    def test_default_change_summary(self):
        row = StrategyVersionRow(
            id=uuid.uuid4(),
            strategy_id=uuid.uuid4(),
            version=1,
            config={},
            created_by=uuid.uuid4(),
        )
        assert row.change_summary == ""

    def test_default_config_hash(self):
        row = StrategyVersionRow(
            id=uuid.uuid4(),
            strategy_id=uuid.uuid4(),
            version=1,
            config={},
            created_by=uuid.uuid4(),
        )
        assert row.config_hash == ""


class TestBaseDeclarative:
    def test_all_tables_inherit_base(self):
        tables = {t.__tablename__ for t in Base.__subclasses__()}
        assert "users" in tables
        assert "strategies" in tables
        assert "strategy_versions" in tables
