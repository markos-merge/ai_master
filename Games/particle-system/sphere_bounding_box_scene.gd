extends Node3D

@export var resolution: int = 10

@onready var _mesh_instance: MeshInstance3D = $SphereMesh 
@onready var _ball_size_slider: HSlider = $CanvasLayer/Panel/VBoxContainer/BallSizeSlider
@onready var _ball_size_value: Label = $CanvasLayer/Panel/VBoxContainer/Header/BallSizeValue
@onready var _resolution_slider: HSlider = $CanvasLayer/Panel/VBoxContainer/ResolutionSlider
@onready var _resolution_value: Label = $CanvasLayer/Panel/VBoxContainer/ResolutionHeader/ResolutionValue
@onready var _bounding_box_mesh: MeshInstance3D = $BoundingBox

var _sphere_mesh: SphereMesh
var bounding_box: AABB



func _ready() -> void:
	_sphere_mesh = _mesh_instance.mesh as SphereMesh
	_mesh_instance.mesh = _sphere_mesh
	# Use the sphere's real radius as the source of truth.
	_ball_size_slider.set_value_no_signal(_sphere_mesh.radius)
	_on_ball_size_changed(_sphere_mesh.radius)
	_resolution_slider.set_value_no_signal(resolution)
	_on_resolution_changed(resolution)
	_update_bounding_box()

func _process(_delta: float) -> void:
	_update_bounding_box()


func _on_ball_size_changed(value: float) -> void:
	_sphere_mesh.radius = value
	_sphere_mesh.height = value * 2.0
	_ball_size_value.text = "%.1f" % _sphere_mesh.radius
	_update_bounding_box()

func _update_bounding_box() -> void:
	if _sphere_mesh == null or _mesh_instance == null:
		return
	# The sphere's AABB is driven by its radius/transform, not the tessellated mesh,
	# so it stays exact and is only used for visualization/calculation.
	var r: float = _sphere_mesh.radius
	var basis: Basis = _mesh_instance.global_transform.basis
	var half: Vector3 = Vector3(
		r * Vector3( basis.x.x, basis.y.x, basis.z.x ).length(),
		r * Vector3( basis.x.y, basis.y.y, basis.z.y ).length(),
		r * Vector3( basis.x.z, basis.y.z, basis.z.z ).length()
	)
	var center: Vector3 = _mesh_instance.global_position
	bounding_box = AABB( center - half, half * 2.0 )
	if _bounding_box_mesh == null:
		return
	var box_mesh := _bounding_box_mesh.mesh as BoxMesh
	if box_mesh != null:
		box_mesh.size = bounding_box.size
	_bounding_box_mesh.global_position = bounding_box.get_center()
	
func _on_resolution_changed(value: float) -> void:
	resolution = int(round(value))
	_resolution_value.text = str(resolution)
