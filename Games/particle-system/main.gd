extends Node2D

@export var env_collision_resolver: EnvCollisionResolver = RectangleEnvCollisionResolver.new()

var _cur_world: Node = null

var cur_world: Node:
	get:
		return _cur_world
	set( value ):
		if is_instance_valid( _cur_world ):
			remove_child( _cur_world )
			_cur_world.queue_free()
		_cur_world = value
		if is_instance_valid( value ):
			add_child( value )
			if "env_collision_resolver" in value:
				value.set( "env_collision_resolver", env_collision_resolver )
