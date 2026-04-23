"""
tools.py — Mock lead-capture tool.

The tool is called ONLY after name, email, and platform are collected.
"""


def mock_lead_capture(name: str, email: str, platform: str) -> str:
    """Simulate a CRM lead-capture API call.

    Returns a confirmation string so the agent can relay success to the user.
    """
    print()
    print("=" * 55)
    print("  [OK] LEAD CAPTURED SUCCESSFULLY")
    print("-" * 55)
    print(f"  Name     : {name}")
    print(f"  Email    : {email}")
    print(f"  Platform : {platform}")
    print("=" * 55)
    print()
    return f"Lead captured successfully: {name}, {email}, {platform}"
