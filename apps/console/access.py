"""Console roles and branch scope.

| Role     | Branches        | Calls, requests | Settings, usage | Usage export |
| -------- | --------------- | --------------- | --------------- | ------------ |
| operator | assigned only   | yes             | no              | no           |
| manager  | all             | yes             | yes             | no           |
| owner    | all             | yes             | yes             | yes          |
"""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass
from enum import StrEnum
from uuid import UUID


class Permission(StrEnum):
    CALLS = "calls"
    REQUESTS = "requests"
    SETTINGS = "settings"
    USAGE = "usage"
    USAGE_EXPORT = "usage_export"


_WORK = frozenset({Permission.CALLS, Permission.REQUESTS})
_MANAGE = _WORK | {Permission.SETTINGS, Permission.USAGE}
ROLE_PERMISSIONS: dict[str, frozenset[Permission]] = {
    "operator": _WORK,
    "manager": _MANAGE,
    "owner": _MANAGE | {Permission.USAGE_EXPORT},
}
# Any other role, including one added later, is limited to its assigned branches.
ALL_BRANCH_ROLES = frozenset({"owner", "manager"})


class OutOfScope(Exception):
    """The requested branch is outside the user's scope."""


@dataclass(frozen=True)
class Principal:
    user_id: UUID
    tenant_id: UUID
    role: str
    # None means every branch of the tenant.
    location_ids: frozenset[UUID] | None

    def can(self, permission: Permission) -> bool:
        return permission in ROLE_PERMISSIONS.get(self.role, frozenset())

    def sees(self, location_id: UUID) -> bool:
        return self.location_ids is None or location_id in self.location_ids

    def narrow(self, requested: UUID | None) -> Collection[UUID] | None:
        """Branches a query may cover, refusing a branch outside the scope."""
        if requested is None:
            return self.location_ids
        if not self.sees(requested):
            raise OutOfScope
        return [requested]
