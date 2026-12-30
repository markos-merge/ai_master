extends Node3D

const PARTICLE = preload( "res://entities/particle_3d/particle_3d.tscn" )

@export var random_direction_spawner: Node3D

var env_collision_resolver: EnvCollisionResolver:
	set( value ):
		env_collision_resolver = value
		for child in get_children():
			if child is Particle3D:
				child.env_collision_resolver = value

func _ready() -> void:
	child_entered_tree.connect( _on_child_entered_tree )

func _on_child_entered_tree( node: Node ) -> void:
	if node is Particle3D and env_collision_resolver != null:
		node.env_collision_resolver = env_collision_resolver

func _physics_process( _delta: float ) -> void:
	for object in get_children():
		if object is Particle3D:
			if not object.isPlayer() and object.velocity.length() < 1:
				object.queue_free()
