extends CharacterBody3D

const FleeBehaviourScript = preload("res://steering/flee_behaviour.gd")
const CollisionAvoidanceScript = preload("res://steering/collision_avoidance.gd")

@export var target_path: NodePath = ^"../Player"
@export var mass: float = 1.0
@export var speed_limiter: float = 5.0
@export var raise_speed_limiter_if_target_close: float = 10
@export var flee_accel: float = 12.0
## Maximum distance from the Player at which fleeing stops. 0 = unlimited.
@export var max_flee: float = 15.0
## Collision avoidance is intentionally much stronger than flee (5x).
@export var avoid_accel: float = 60.0
@export var gravity: float = -9.8
@export var rotation_speed: float = 12.0
@export var deaccelerate_when_far: float = 5.;
@export var deaccelerate_when_far_dist: float = 15.;
@onready var _skin: Node3D = $SophiaSkin

var behaviours: Array = []
## Objects (obstacles/wall meshes) whose Area3D sensors contain the AI.
var close_objects: Dictionary = {}
var _target: Node3D
var _animation: StringName = &""


func get_mass() -> float:
	return mass


func add_behaviour(behaviour: Node) -> void:
	if is_instance_valid(behaviour) and not behaviours.has(behaviour):
		behaviours.append(behaviour)


func get_steering_direction() -> Vector3:
	if not is_instance_valid(_target):
		return Vector3.ZERO
	var away: Vector3 = global_position - _target.global_position
	away.y = 0.0
	if away.length_squared() < 0.0001:
		return Vector3.ZERO
	return away.normalized()


func _ready() -> void:
	_target = get_node_or_null(target_path)

	var flee := FleeBehaviourScript.new()
	flee.name = "FleeBehaviour"
	flee._target = _target
	flee._max_accel = flee_accel
	flee._max_flee_dist = max_flee
	_wire(flee)

	var avoidance := CollisionAvoidanceScript.new()
	avoidance.name = "CollisionAvoidance"
	avoidance._max_accel = avoid_accel
	_wire(avoidance)

	_play(&"idle")


func _wire(behaviour: Node) -> void:
	add_child(behaviour)
	add_behaviour(behaviour)


func _physics_process(delta: float) -> void:
	var force := Vector3.ZERO
	for behaviour in behaviours:
		if is_instance_valid(behaviour) and behaviour.has_method("apply_force"):
			force += behaviour.apply_force(self)
	if mass > 0.0:
		var dist_from_trg: float = INF
		if is_instance_valid(_target):
			var to_target: Vector3 = _target.global_position - global_position
			to_target.y = 0.0
			dist_from_trg = to_target.length()
		var is_far: bool = dist_from_trg > deaccelerate_when_far_dist
		var horizontal_velocity := Vector3(velocity.x, 0.0, velocity.z)
		var horizontal_speed := horizontal_velocity.length()

		if is_far:
			if horizontal_speed > 0.0:
				force += -horizontal_velocity / horizontal_speed * deaccelerate_when_far
			if horizontal_speed > deaccelerate_when_far / mass * delta:
				velocity += force / mass * delta
			else:
				velocity.x = 0.0
				velocity.z = 0.0
		else:
			velocity += force / mass * delta

		if speed_limiter > 0.0:
			var horizontal := Vector2(velocity.x, velocity.z)
			var tmp_speed_limiter: float = raise_speed_limiter_if_target_close if is_instance_valid(_target) and dist_from_trg < 5.0 else speed_limiter
			if horizontal.length() > tmp_speed_limiter:
				horizontal = horizontal.normalized() * tmp_speed_limiter
				velocity.x = horizontal.x
				velocity.z = horizontal.y

	if not is_on_floor():
		velocity.y += gravity * delta

	var facing := Vector3(velocity.x, 0.0, velocity.z)
	if facing.length_squared() < 0.0001:
		facing = force
		facing.y = 0.0
	if facing.length_squared() > 0.0001:
		rotation.y = lerp_angle(rotation.y, atan2(facing.x, facing.z), rotation_speed * delta)

	move_and_slide()
	_update_animation()


func _update_animation() -> void:
	if not is_on_floor():
		_play(&"fall")
	elif Vector2(velocity.x, velocity.z).length() > 0.15:
		_play(&"move")
	else:
		_play(&"idle")


func _play(animation: StringName) -> void:
	if _animation == animation:
		return
	if _skin.has_method(animation):
		_skin.call(animation)
		_animation = animation
