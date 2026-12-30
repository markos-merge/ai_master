extends Node

@export var _target: Node2D = null
@export var _max_accel: float = 1000.0

func apply_force(obj) -> Vector2:
	if not is_instance_valid(_target) or not is_instance_valid(obj):
		return Vector2.ZERO

	if not obj.has_method("get_mass"):
		return Vector2.ZERO

	var to_target: Vector2 = _target.global_position - obj.global_position
	if to_target.length_squared() < 0.0001:
		return Vector2.ZERO

	return to_target.normalized() * _max_accel * obj.get_mass()
