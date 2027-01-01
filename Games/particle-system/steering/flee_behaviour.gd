extends Node
## Flee: accelerate directly away from the target's current position.
## Uses the agent's global_position so it works for 2D and 3D agents.

@export var _target: Node = null
@export var _max_accel: float = 100.0
## Maximum XZ distance from the target at which flee still applies. 0 = unlimited.
@export var _max_flee_dist: float = 0.0


func apply_force(obj):
	if not is_instance_valid(_target) or not is_instance_valid(obj):
		return Vector3.ZERO if obj is Node3D else Vector2.ZERO

	var away = obj.global_position - _target.global_position
	if away is Vector3:
		away.y = 0.0
	var dist_sq: float = away.length_squared()
	if dist_sq < 0.0001:
		return away * 0.0
	if _max_flee_dist > 0.0 and dist_sq >= _max_flee_dist * _max_flee_dist:
		return away * 0.0

	var force = away.normalized() * _max_accel
	if obj.has_method("get_mass"):
		force *= obj.get_mass()
	return force
