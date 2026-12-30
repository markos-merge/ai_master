extends Node2D

const SeekBehaviourScript := preload("res://steering/seek_behaviour.gd")

const GRID_PATH := "CanvasLayer2/Panel/GridContainer"
const ACCEL_LABEL := "Max acceleration"
const SPEED_LABEL := "Speed limiter"

@export var target: Node2D
@export var max_accel: float = 40.0

var seek = null

func _wire(agent: Node2D, behaviour: Node) -> void:
	if not is_instance_valid(agent):
		return

	agent.add_child(behaviour)
	if agent.has_method("add_behaviour"):
		agent.call("add_behaviour", behaviour)
	else:
		var behaviours = agent.get("behaviours")
		if behaviours is Array:
			behaviours.append(behaviour)
			
func _ready():
	var seeker: Node2D = $triangle_object
	var target_node: Node2D = target
	if not is_instance_valid(target_node):
		target_node = get_node_or_null("CirclePathModifier/point") as Node2D
	if target_node == null:
		push_error("WonderSteering: target point not found")
		return

	seek = SeekBehaviourScript.new()
	seek.name = "SeekBehaviour"
	seek._target = target_node
	seek._max_accel = max_accel
	_wire(seeker, seek)

	_refresh_tuning_labels()
	
	
	

func _on_seeker_max_accel_changed(value: float) -> void:
	if seek:
		seek._max_accel = value
	_update_row_label("SeekerMaxAcceleration", ACCEL_LABEL, "%.0f px/s²" % value)

func _on_speed_limiter_changed(value: float) -> void:
	var seeker := get_node_or_null("triangle_object") as Node2D
	if is_instance_valid(seeker) and "speed_limiter" in seeker:
		seeker.set("speed_limiter", value if value > 0.0 else -1.0)
	_update_row_label("SpeedLimiter", SPEED_LABEL, "no limit" if value <= 0.0 else "%.0f px/s" % value)

func _update_row_label(node_name: String, prefix: String, value_text: String) -> void:
	var label := get_node_or_null("%s/%s" % [GRID_PATH, node_name]) as Label
	if label != null:
		label.text = "%s: %s" % [prefix, value_text]

## Show the slider values on their labels once the scene is built.
func _refresh_tuning_labels() -> void:
	var accel_slider := get_node_or_null("%s/SeekerMaxAccelerationSlider" % GRID_PATH) as HSlider
	if accel_slider != null:
		_on_seeker_max_accel_changed(accel_slider.value)

	var speed_slider := get_node_or_null("%s/SpeedLimiterSlider" % GRID_PATH) as HSlider
	if speed_slider != null:
		_on_speed_limiter_changed(speed_slider.value)

func _on_angle_change_slider(value: float) -> void:
	$CirclePathModifier.angle_change = value

func _on_ang_velocity_slider(value: float) -> void:
	$CirclePathModifier.ang_velocity = value

func _on_radius_slider(value: float) -> void:
	$CirclePathModifier.rad = value
