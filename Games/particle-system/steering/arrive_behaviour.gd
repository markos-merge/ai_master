extends Node2D
## Arrive steering: the agent slows down inside `slow_radius` and stops once
## its centre is inside `trg_radius`, instead of shooting past the target.
##
## Same contract as the other behaviours: `apply_force(agent)` returns a force
## (acceleration scaled by the agent's mass) for the current physics frame.

@export var trg_node: Node2D = null
@export var trg_radius: float = 46.0
@export var slow_radius: float = 220.0
@export var max_speed: float = 280.0
@export var max_accel: float = 700.0

@export var show_trg_circle = true
@export var show_slow_circle = true

@onready var dt: float = Engine.time_scale / Engine.physics_ticks_per_second

## Slow radius is always kept strictly bigger than the target radius, even when
## the values are set from the inspector and the scene UI is bypassed.
func _effective_slow_radius() -> float:
	return maxf(slow_radius, trg_radius + 0.001)


func _draw():
	if show_trg_circle and is_instance_valid( trg_node ):
		draw_circle( trg_node.global_position, trg_radius, Color.RED, false )
	if show_slow_circle and is_instance_valid( trg_node ):
		draw_circle( trg_node.global_position, _effective_slow_radius(), Color.BLUE, false )
func apply_force(obj) -> Vector2:
	if not is_instance_valid(trg_node) or not is_instance_valid(obj):
		return Vector2.ZERO

	if not obj.has_method("get_mass"):
		return Vector2.ZERO

	if dt <= 0.0:
		return Vector2.ZERO

	var to_target: Vector2 = trg_node.global_position - obj.global_position
	var d_len: float = to_target.length()
	if d_len <= 0.0001:
		return Vector2.ZERO

	var slow: float = _effective_slow_radius()
	var target_speed: float = max_speed
	if d_len <= trg_radius:
		# Inside the target circle: brake to a full stop.
		target_speed = 0.0
	elif d_len < slow:
		target_speed = max_speed * d_len / slow

	var target_vel: Vector2 = to_target / d_len * target_speed
	var accel: Vector2 = (target_vel - obj.velocity) / dt
	accel = accel.limit_length(max_accel)

	return accel * obj.get_mass()
	
func _process(delta):
	if show_slow_circle or show_trg_circle:
		queue_redraw()
