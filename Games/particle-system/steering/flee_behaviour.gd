extends Node
## Flee: accelerate directly away from the target's current position.

@export var _target: Node2D = null
@export var _max_accel: float = 100.0


func apply_force(obj) -> Vector2:
	if not is_instance_valid(_target) or not is_instance_valid(obj):
		return Vector2.ZERO
	if not obj.has_method("get_mass"):
		return Vector2.ZERO

	var away: Vector2 = obj.global_position - _target.global_position
	if away.length_squared() < 0.0001:
		return Vector2.ZERO

	return away.normalized() * _max_accel * obj.get_mass()
