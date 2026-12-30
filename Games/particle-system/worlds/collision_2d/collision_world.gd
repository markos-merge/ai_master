extends Node2D

const PARTICLE = preload( "res://entities/particle_2d/particle.tscn" )

@export var spawn_pos := Vector2( 300, 300 )

@onready var spawn_timer: Timer = $SpawnTimer

func _ready() -> void:
	spawn_timer.timeout.connect( spawn_particle )
	spawn_timer.start()

func spawn_particle() -> void:
	var new_particle = PARTICLE.instantiate()
	new_particle.global_position = spawn_pos
	new_particle.global_rotation = 1.
	new_particle.velocity = Vector2( randf_range( -1, 1 ), randf_range( -1, 1 ) ).normalized() * 800
	add_child( new_particle )

func _physics_process( _delta: float ) -> void:
	for object in get_children():
		if object is Particle:
			if not object.isPlayer() and object.velocity.length() < 1:
				object.queue_free()
