extends CharacterBody2D

@export var repulsion_strength: float = 100000.0
@export var min_distance: float = 1.0
@export var speed: float = 10.0

var cam: Camera2D = null
var center: Vector2 = Vector2.ZERO
var radius: float = 0.0


func _ready() -> void:
	process_physics_priority = -10 #important force emitting particles must run before the particles

	cam = get_viewport().get_camera_2d()
	if cam:
		center = cam.get_screen_center_position()
		radius = global_position.distance_to(center)


func _physics_process(delta: float) -> void:
	for body in get_tree().get_nodes_in_group("particles"):
		if body is Particle:
			_repel(body)

	var offset: Vector2 = global_position - center
	var phi: float = atan2(offset.y, offset.x)
	global_position = center + Vector2(
		radius * cos(phi + speed * delta),
		radius * sin(phi + speed * delta)
	)

func _repel(body: Particle) -> void:
	var away: Vector2 = body.global_position - global_position
	var distance := away.length()

	# Avoid division by zero when a particle is exactly on top of α.
	if distance <= 0.001:
		return

	distance = maxf(distance, min_distance)
	var direction := away / distance
	var force := direction * (repulsion_strength / distance)

	# Only add the force. Particle integrates it once with gravity and drag.
	body.add_force(force)
