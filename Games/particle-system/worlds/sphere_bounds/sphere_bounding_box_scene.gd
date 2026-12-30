extends Node3D

@export var repulsion_k: float = 10.0
@export var repulsion_power: float = 2.0
@export var attraction_k: float = 1.0
@export var attraction_power: float = 1.0
@export var min_distance: float = 0.1
@export var particle_scale: float = 0.1
@export var wall_friction: float = 0.5

@onready var _mesh_instance: MeshInstance3D = $SphereMesh 
@onready var _ball_size_slider: HSlider = $CanvasLayer/Panel/VBoxContainer/BallSizeSlider
@onready var _ball_size_value: Label = $CanvasLayer/Panel/VBoxContainer/Header/BallSizeValue
@onready var _k_slider: HSlider = $CanvasLayer/Panel/VBoxContainer/KSlider
@onready var _k_value: Label = $CanvasLayer/Panel/VBoxContainer/KHeader/KValue
@onready var _power_slider: HSlider = $CanvasLayer/Panel/VBoxContainer/PowerSlider
@onready var _power_value: Label = $CanvasLayer/Panel/VBoxContainer/PowerHeader/PowerValue
@onready var _attraction_k_slider: HSlider = $CanvasLayer/Panel/VBoxContainer/AttractionKSlider
@onready var _attraction_k_value: Label = $CanvasLayer/Panel/VBoxContainer/AttractionKHeader/AttractionKValue
@onready var _attraction_power_slider: HSlider = $CanvasLayer/Panel/VBoxContainer/AttractionPowerSlider
@onready var _attraction_power_value: Label = $CanvasLayer/Panel/VBoxContainer/AttractionPowerHeader/AttractionPowerValue
@onready var _friction_slider: HSlider = $CanvasLayer/Panel/VBoxContainer/FrictionSlider
@onready var _friction_value: Label = $CanvasLayer/Panel/VBoxContainer/FrictionHeader/FrictionValue
const PARTICLE = preload( "res://entities/particle_3d/particle_3d.tscn")
const SPHERE_RESOLVER = preload( "res://physics/collision/sphere_env_collision_resolver.gd")
var _sphere_mesh: SphereMesh
var _resolver = SPHERE_RESOLVER.new()
var bounding_box: AABB


func _spawn_particles( n: int )->void:
	var _eps = 0.005
	var spawn_center: Vector3 = _mesh_instance.global_position
	for i in n:
		var new_obj = PARTICLE.instantiate()
		new_obj.scale = Vector3.ONE * particle_scale
		add_child( new_obj )
		new_obj.env_collision_resolver = _resolver
		#we need to give them a small initial push in order to have other forces
		var direction := Vector3(
			randf_range( -1, 1 ),
			randf_range( -1, 1 ),
			randf_range( -1, 1 )
			).normalized()
		if direction.length_squared() < 0.000001:
			direction = Vector3.RIGHT
		var spawn_radius: float = maxf( _sphere_mesh.radius - new_obj.get_radius(), 0.0 )
		new_obj.global_position = spawn_center + direction * spawn_radius * pow( randf(), 1.0/3.0 )
		new_obj.velocity = _eps*direction
		

func _ready() -> void:
	process_physics_priority = -10 # pairwise forces must run before particles
	_sphere_mesh = _mesh_instance.mesh as SphereMesh
	_mesh_instance.mesh = _sphere_mesh
	_resolver.center = _mesh_instance.global_position
	_resolver.radius = _sphere_mesh.radius
	_resolver.friction = wall_friction
	# Use the sphere's real radius as the source of truth.
	_ball_size_slider.set_value_no_signal(_sphere_mesh.radius)
	_on_ball_size_changed(_sphere_mesh.radius)
	_k_slider.set_value_no_signal(repulsion_k)
	_on_k_changed(repulsion_k)
	_power_slider.set_value_no_signal(repulsion_power)
	_on_power_changed(repulsion_power)
	_attraction_k_slider.set_value_no_signal(attraction_k)
	_on_attraction_k_changed(attraction_k)
	_attraction_power_slider.set_value_no_signal(attraction_power)
	_on_attraction_power_changed(attraction_power)
	_friction_slider.set_value_no_signal(wall_friction)
	_on_friction_changed(wall_friction)
	_spawn_particles( 100 )

func _physics_process(_delta: float) -> void:
	_apply_pair_forces()

func _apply_pair_forces() -> void:
	var eps: float = 0.05
	var particles: Array[Particle3D] = []
	for child in get_children():
		if child is Particle3D:
			particles.append(child)

	for i in particles.size():
		var a: Particle3D = particles[i]
		for j in range( i + 1, particles.size() ):
			var b: Particle3D = particles[j]
			var delta: Vector3 = a.global_position - b.global_position
			var dist_sq: float = delta.length_squared()
			if dist_sq < 0.00000001:
				continue
			var dist: float = sqrt( dist_sq + eps )
			# var clamped_dist: float = maxf( dist, min_distance )
			var direction: Vector3 = delta / dist
			# F = k_rep / d^p - k_att / d^q, along the line joining the pair.
			var repulsion: float = repulsion_k / pow( dist, repulsion_power )
			var attraction: float = attraction_k / pow( dist, attraction_power )
			var force: Vector3 = direction * ( repulsion - attraction )
			a.add_force( force )
			b.add_force( -force )

func _on_ball_size_changed(value: float) -> void:
	_sphere_mesh.radius = value
	_sphere_mesh.height = value * 2.0
	_resolver.radius = value
	_ball_size_value.text = "%.1f" % _sphere_mesh.radius

func _on_k_changed(value: float) -> void:
	repulsion_k = value
	_k_value.text = "%.1f" % value

func _on_power_changed(value: float) -> void:
	repulsion_power = value
	_power_value.text = "%.1f" % value

func _on_attraction_k_changed(value: float) -> void:
	attraction_k = value
	_attraction_k_value.text = "%.1f" % value

func _on_attraction_power_changed(value: float) -> void:
	attraction_power = value
	_attraction_power_value.text = "%.1f" % value

func _on_friction_changed(value: float) -> void:
	wall_friction = value
	_resolver.friction = value
	_friction_value.text = "%.2f" % value
