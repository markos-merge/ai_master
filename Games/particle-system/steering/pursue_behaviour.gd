extends Node
## Pursue: seek the target's predicted future position.
##
## Uses the acceleration form from the movement slides: the prediction time
## shrinks as the pursuer closes, and is capped by `_max_prediction` so a
## distant target is not chased at an absurd look-ahead.

@export var _target: Node2D = null
## Node that reports the target's velocity, normally the PathFollow2D.
@export var _velocity_source: Node = null
@export var _max_accel: float = 100.0
@export_range(0.0, 5.0, 0.05) var _max_prediction: float = 1.0


func apply_force(obj) -> Vector2:
	if not is_instance_valid(_target) or not is_instance_valid(obj):
		return Vector2.ZERO
	if not obj.has_method("get_mass"):
		return Vector2.ZERO

	var target_velocity := Vector2.ZERO
	if is_instance_valid(_velocity_source) and _velocity_source.has_method("get_velocity"):
		target_velocity = _velocity_source.call("get_velocity")

	var to_target: Vector2 = _target.global_position - obj.global_position
	var distance: float = to_target.length()
	var speed: float = obj.velocity.length()

	var prediction: float = _max_prediction
	if speed > 0.0:
		prediction = minf(_max_prediction, distance / speed)

	var future_position: Vector2 = _target.global_position + target_velocity * prediction
	var to_future: Vector2 = future_position - obj.global_position
	if to_future.length_squared() < 0.0001:
		return Vector2.ZERO

	return to_future.normalized() * _max_accel * obj.get_mass()
