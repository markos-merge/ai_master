class_name Particle3D
extends CharacterBody3D

const PARTICLE_COLLISION_LAYER := 1

var is_player = false
var mass: float = 1
@onready var forces: Node = get_node_or_null( "Forces" )
var external_force: Vector3 = Vector3.ZERO

var env_collision_resolver: EnvCollisionResolver

@onready var collision_shape: CollisionShape3D = $CollisionShape3D
@onready var radius: float = 1.*self.scale.x

func _ready() -> void:
	add_to_group( "particles" )

func get_radius() -> float:
	if collision_shape != null and collision_shape.shape is SphereShape3D:
		return (collision_shape.shape as SphereShape3D).radius * scale.x
	return radius

func get_radius_sq() -> float:
	var r := get_radius()
	return r * r

func set_mass( m: float ):
	mass = m

func get_mass():
	return mass

func isPlayer():
	return is_player

func setIsPlayer( player: bool ):
	is_player = player

func add_force(force: Vector3) -> void:
	external_force += force

func set_collision_with_others( enabled: bool ) -> void:
	set_collision_mask_value( PARTICLE_COLLISION_LAYER, enabled )
	set_collision_layer_value( PARTICLE_COLLISION_LAYER, enabled )

func _net_force() -> Vector3:
	var total := external_force
	external_force = Vector3.ZERO

	if not is_instance_valid(forces):
		return total
	for f in forces.get_children():
		if f.has_method("apply_force"):
			total += f.apply_force(self)
	return total

func _physics_process(delta: float) -> void:
	if isPlayer():
		if Input.is_action_pressed("move_left") or Input.is_action_pressed("move_right") or Input.is_action_pressed("move_up") or Input.is_action_pressed("move_down"):
			var direction = Input.get_vector("move_left", "move_right", "move_up", "move_down")
			add_force( direction*8000 )
	else:
		pass

	var old_pos: Vector3 = self.global_position
	var coll_info = move_and_collide(velocity * delta)
	if coll_info:
		var collider = coll_info.get_collider()
		if collider is Particle3D:
			var other: Particle3D = collider
			var m1 = get_mass()
			var m2 = other.get_mass()
			var x1 = global_position
			var x2 = other.global_position
			var v1 = velocity
			var v2 = other.velocity

			var d: Vector3 = x1 - x2
			var rel: float = ( v1 - v2 ).dot( d )
			var k: float = 2.0 * rel / d.length_squared()
			velocity = v1 - k * ( m2 / ( m1 + m2 ) ) * d
			other.velocity = v2 + k * ( m1 / ( m1 + m2 ) ) * d
			global_position = old_pos
		else:
			var normal = coll_info.get_normal()
			var v_n: Vector3 = velocity.dot( normal ) * normal
			var v_v: Vector3 = velocity - v_n
			velocity = -v_n*World.collision_wall_epsilon + v_v

	# The resolver integrates movement from the pre-move position and handles
	# environment-wall bounces, so undo move_and_collide's displacement first.
	global_position = old_pos
	if env_collision_resolver != null:
		env_collision_resolver.collide( self, delta )
	else:
		global_position = old_pos + velocity * delta
	velocity += _net_force()/get_mass()*delta
