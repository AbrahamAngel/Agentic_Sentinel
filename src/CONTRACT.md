# Team A and Team B interface

Both the simulation (Team B) and the real rover (Team A) provide these two functions with the same names and formats.

## get_readings(zone) -> dict
{
  "zone": "B",
  "presence": 0.91,
  "movement": 0.12,
  "machine": 0.05,
  "smoke": 0.80,
  "fire": 0.10,
  "gas_above_baseline": 140,
  "timestamp": 1796620000.0
}
- presence, movement, machine, smoke, fire: model confidence scores from 0 to 1
- gas_above_baseline: MQ-2 raw value minus the clean-air baseline of that session
- timestamp: laptop time in seconds

## do_action(action) -> dict
Input:  {"action": "MOVE_TO", "zone": "C"}
Actions: MOVE_TO (needs zone), SCAN, RETURN_TO_BASE, END_MISSION
Output: {"ok": true} or {"ok": false, "error": "reason"}

## Rules
- The rover stops before sensing; readings are taken only while stationary.
- Do not change these names or fields without agreeing at the Thursday sync.
