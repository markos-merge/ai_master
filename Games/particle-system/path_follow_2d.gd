extends PathFollow2D

@export var speed = 0.1

## Linear velocity of this follower, in world units per second.
##
## `speed` is a progress ratio per second, so multiply by the baked curve
## length to convert it to px/s. PathFollow2D's local +X axis is the tangent.
func get_velocity() -> Vector2:
	var path := get_parent() as Path2D
	if path == null or path.curve == null:
		return Vector2.ZERO
	var linear_speed: float = path.curve.get_baked_length() * speed
	return global_transform.x.normalized() * linear_speed

func _loop_movement(delta):
	progress_ratio += delta*speed

func _ready():
	pass

func _process(delta: float) -> void:
	_loop_movement(delta)
