extends Node3D

const PARTICLE = preload( "res://particle_3d.tscn" )

@export var spawn_pos := Vector3( -150, 200, 0 )

@onready var spawn_timer: Timer = $SpawnTimer

func _ready() -> void:
	spawn_timer.timeout.connect( spawn_particle )
	spawn_timer.start()

func spawn_particle() -> void:
	var new_particle: Particle3D = PARTICLE.instantiate()
	add_child( new_particle )
	# Node3D.global_position needs the node to be inside the tree, unlike Node2D.
	new_particle.global_position = spawn_pos
	new_particle.velocity = Vector3(
		randf_range( -1, 1 ),
		randf_range( -1, 1 ),
		randf_range( -1, 1 )
	).normalized() * 800

func _physics_process( _delta: float ) -> void:
	for object in get_children():
		if object is Particle3D:
			if not object.isPlayer() and object.velocity.length() < 1:
				object.queue_free()
