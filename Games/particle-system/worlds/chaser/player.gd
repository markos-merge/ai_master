extends CharacterBody3D

@export var speed: float = 5.0
@export var acceleration: float = 25.0
@export var gravity: float = -9.8
@export var jump_impulse: float = 4.5
@export var rotation_speed: float = 12.0

@onready var _skin: Node3D = $GobotSkin

var _animation: StringName = &""


func _ready() -> void:
	_play(&"idle")


func _physics_process(delta: float) -> void:
	if not is_on_floor():
		velocity.y += gravity * delta
	if Input.is_action_just_pressed(&"ui_accept") and is_on_floor():
		velocity.y = jump_impulse

	var input_vector := Input.get_vector(&"move_left", &"move_right", &"move_up", &"move_down")
	if input_vector.length_squared() > 0.0001:
		var direction := _movement_direction(input_vector)
		rotation.y = lerp_angle(rotation.y, atan2(direction.x, direction.z), rotation_speed * delta)
		velocity.x = move_toward(velocity.x, direction.x * speed, acceleration * delta)
		velocity.z = move_toward(velocity.z, direction.z * speed, acceleration * delta)
	else:
		velocity.x = move_toward(velocity.x, 0.0, acceleration * delta)
		velocity.z = move_toward(velocity.z, 0.0, acceleration * delta)

	move_and_slide()

	if not is_on_floor():
		_play(&"jump" if velocity.y > 0.0 else &"fall")
	elif input_vector.length_squared() > 0.0001:
		_play(&"move")
	else:
		_play(&"idle")


func _movement_direction(input_vector: Vector2) -> Vector3:
	var camera := get_viewport().get_camera_3d()
	var direction: Vector3
	if camera != null:
		var camera_basis := camera.global_transform.basis
		# Project forward/right onto the ground and normalize each separately,
		# otherwise a steep top-down camera makes W/S nearly zero and kills
		# diagonal movement.
		var forward := -camera_basis.z
		forward.y = 0.0
		if forward.length_squared() < 0.0001:
			forward = camera_basis.y
			forward.y = 0.0
		forward = forward.normalized()
		var right := camera_basis.x
		right.y = 0.0
		right = right.normalized()
		direction = right * input_vector.x - forward * input_vector.y
	else:
		direction = Vector3(input_vector.x, 0.0, input_vector.y)
	direction.y = 0.0
	return direction.normalized()


func _play(animation: StringName) -> void:
	if _animation == animation:
		return
	if _skin.has_method(animation):
		_skin.call(animation)
		_animation = animation
