from flagsmith import Flagsmith

flagsmith = Flagsmith(environment_key="Flagsmith_environment_key")

# Check environment-level flag status and value
flags = flagsmith.get_environment_flags()
is_enabled = flags.is_feature_enabled("emergency_ai_killswitch")
feature_value = flags.get_feature_value("emergency_ai_killswitch")

print("emergency_ai_killswitch enabled:", is_enabled)
print("emergency_ai_killswitch value:", feature_value)

# Also test identity-based flag lookup (important for A/B testing!)
identity_flags = flagsmith.get_identity_flags(identifier="user_test_01")
print(
    "user_test_01 killswitch enabled:",
    identity_flags.is_feature_enabled("emergency_ai_killswitch"),
)

