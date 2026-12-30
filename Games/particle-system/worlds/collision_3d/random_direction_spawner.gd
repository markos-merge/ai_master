extends Node3D

const PARTICLE = preload( "res://entities/particle_3d/particle_3d.tscn" )
@export var object_scene: PackedScene
@export var spawn_pos := Vector3( -150, 200, 0 )
@export var timeout: int = 200
@export_range( 0.01, 10.0, 0.01 ) var spawn_interval: float = 0.3
@export var spawn_speed = 800
var spawn_timer: Timer = null

func _ready() -> void:
	spawn_timer = Timer.new()
	spawn_timer.wait_time = spawn_interval
	add_child( spawn_timer )
	spawn_timer.timeout.connect( spawn_object )
	spawn_timer.start()


func spawn_object( scene: PackedScene = null ) -> Node:
	var packed: PackedScene = scene if scene != null else object_scene
	if packed == null:
		packed = PARTICLE
	if packed == null:
		push_warning( "Spawner has no object_scene assigned." )
		return null

	var new_object := packed.instantiate()
	get_parent().add_child( new_object )   # the CollisionWorld3D this spawner lives in

	if new_object is Node3D:
		new_object.global_position = spawn_pos
		var direction := Vector3(
				randf_range( -1, 1 ),
				randf_range( -1, 1 ),
				randf_range( -1, 1 )
		).normalized()

		if new_object is CharacterBody3D:
			new_object.velocity = direction * spawn_speed
		elif new_object is RigidBody3D:
			new_object.linear_velocity = direction * spawn_speed
		elif "velocity" in new_object:   # any custom script exposing `velocity`
			new_object.set( "velocity", direction * spawn_speed )

	return new_object
	
# Called every frame. 'delta' is the elapsed time since the previous frame.
func _process(delta: float) -> void:
	pass
