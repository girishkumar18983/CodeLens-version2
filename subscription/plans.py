"""Configurable plan definitions. Limits are enforced in subscription.service."""

MIB = 1024 * 1024
GIB = 1024 * MIB
CORE_FEATURES = frozenset({"ask", "search", "quality", "api_explorer", "health", "reports"})
ADVANCED_FEATURES = CORE_FEATURES | frozenset({"debug", "onboarding", "refactor", "comparison"})

PLANS = {
    "free": {
        "name": "Free", "monthly_tokens": 100_000, "daily_ai_requests": 40,
        "max_repositories": 2, "storage_bytes": 250 * MIB,
        "max_repository_bytes": 100 * MIB, "max_output_tokens": 1024,
        "features": CORE_FEATURES,
    },
    "pro": {
        "name": "Pro", "monthly_tokens": 1_000_000, "daily_ai_requests": 500,
        "max_repositories": 20, "storage_bytes": 5 * GIB,
        "max_repository_bytes": 2 * GIB, "max_output_tokens": 4096,
        "features": ADVANCED_FEATURES,
    },
    "team": {
        "name": "Team", "monthly_tokens": 5_000_000, "daily_ai_requests": 2500,
        "max_repositories": 100, "storage_bytes": 50 * GIB,
        "max_repository_bytes": 10 * GIB, "max_output_tokens": 8192,
        "features": ADVANCED_FEATURES,
    },
}


def normalize_plan(plan):
    key = str(plan or "free").lower()
    return key if key in PLANS else "free"
