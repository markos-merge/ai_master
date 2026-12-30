extends CharacterBody3D

# 3D counterpart of force_emitting_particle.gd.
# α travels on a circle around orbit_center and repels every Particle3D in the
# "particles" group with a force that falls off as 1 / distance. It only adds
# the force; the particle integrates it once with gravity and drag.

@export var repulsion_strength: float = 100000.0
@export var min_distance: float = 1.0
@export var angular_speed: float = 1.0 # rad / s
@export var orbit_center: Vector3 = Vector3.ZERO
# Axis the circle is rotated around. The default Z axis keeps α on the vertical
# XY circle (z constant), matching the 2D emitter seen on screen.
@export var orbit_axis: Vector3 = Vector3( 0, 0, 1 )
# 0 = keep the radius given by the emitter's initial offset from orbit_center.
@export var orbit_radius: float = 0.0
@export var orbit_paused: bool = false

var angle: float = 0.0
var _orbit_offset: Vector3 = Vector3.ZERO

func _ready() -> void:
	process_physics_priority = -10 # force emitters must run before the particles

	var offset: Vector3 = global_position - orbit_center
	if offset.length_squared() < 0.000001:
		offset = Vector3( 220.0, 0.0, 0.0 )
	if orbit_radius > 0.0:
		offset = offset.normalized() * orbit_radius
	_orbit_offset = offset
	_update_position()

func _physics_process( delta: float ) -> void:
	for body in get_tree().get_nodes_in_group( "particles" ):
		if body is Particle3D:
			_repel( body )

	if not orbit_paused:
		angle += angular_speed * delta
		_update_position()

func _update_position() -> void:
	var axis: Vector3 = orbit_axis.normalized()
	if axis.length_squared() > 0.5: # a zero axis means: stay where placed
		global_position = orbit_center + Basis( axis, angle ) * _orbit_offset

func _repel( body: Particle3D ) -> void:
	var away: Vector3 = body.global_position - global_position
	var distance := away.length()

	# Avoid division by zero when a particle is exactly on top of α.
	if distance <= 0.001:
		return

	distance = maxf( distance, min_distance )
	# Kept identical to the 2D emitter: the clamped distance is used for the
	# direction too, so inside min_distance the force falls linearly to zero
	# instead of exploding at the centre.
	var direction := away / distance
	var force := direction * ( repulsion_strength / distance )

	body.add_force( force )
