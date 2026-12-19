extends Node2D
## Demo scene for the Arrive behaviour: the red triangle starts on the left and
## slows down until it stops inside the green target circle on the right.
##
## The behaviour node lives in the scene, so its exported values can be tuned in
## the inspector or with the sliders in the bottom-left panel. This script wires
## it to the agent, keeps `slow_radius > trg_radius`, and draws the target radii
## (white ring = slow radius, brighter ring = target radius).

const GRID_PATH := "UI/Panel/GridContainer"
## Slow radius must stay strictly bigger than target radius. Slider steps are
## 5 px, so a 10 px gap still leaves at least 5 px after snapping.
const MIN_RADIUS_GAP := 10.0

@export var agent: Node2D
@export var target: Node2D
@export var behaviour: Node

var _last_target_position := Vector2.INF


func _ready() -> void:
	if agent == null:
		agent = get_node_or_null("triangle_object")
	if target == null:
		target = get_node_or_null("Target")
	if behaviour == null:
		behaviour = get_node_or_null("ArriveBehaviour")

	if not is_instance_valid(agent):
		push_error("ArriveScene: triangle_object not found")
		return
	if not is_instance_valid(behaviour):
		push_error("ArriveScene: ArriveBehaviour node not found")
		return

	if is_instance_valid(target) and "trg_node" in behaviour:
		behaviour.set("trg_node", target)

	_wire(agent, behaviour)
	_sync_tuning_ui()
	queue_redraw()


func _process(_delta: float) -> void:
	# Follow the target when it is dragged with ctrl + mouse.
	if not is_instance_valid(target):
		return
	if target.global_position != _last_target_position:
		_last_target_position = target.global_position
		queue_redraw()


func _wire(agent_node: Node2D, behaviour_node: Node) -> void:
	if agent_node.has_method("add_behaviour"):
		agent_node.call("add_behaviour", behaviour_node)
		return

	var behaviours = agent_node.get("behaviours")
	if behaviours is Array:
		behaviours.append(behaviour_node)


## Match the sliders to whatever values the behaviour node has in the inspector.
func _sync_tuning_ui() -> void:
	_sync_slider("TargetRadiusSlider", "TargetRadiusLabel", "trg_radius", "Target radius", "%.0f px")
	_sync_slider("SlowRadiusSlider", "SlowRadiusLabel", "slow_radius", "Slow radius", "%.0f px")
	_sync_slider("MaxSpeedSlider", "MaxSpeedLabel", "max_speed", "Max speed", "%.0f px/s")
	_sync_slider("MaxAccelSlider", "MaxAccelLabel", "max_accel", "Max acceleration", "%.0f px/s²")
	_enforce_radius_order()


func _sync_slider(slider_name: String, label_name: String, property: String, title: String, format: String) -> void:
	if not is_instance_valid(behaviour) or not (property in behaviour):
		return

	var slider := get_node_or_null("%s/%s" % [GRID_PATH, slider_name]) as HSlider
	if slider == null:
		return

	var value: float = float(behaviour.get(property))
	slider.set_value_no_signal(value)
	_set_row_label(label_name, "%s: %s" % [title, format % value])


## Raise slow_radius when the behaviour was configured with an invalid order.
func _enforce_radius_order() -> void:
	if not is_instance_valid(behaviour):
		return
	if not ("trg_radius" in behaviour) or not ("slow_radius" in behaviour):
		return

	if float(behaviour.get("slow_radius")) <= float(behaviour.get("trg_radius")):
		_set_slow_radius(float(behaviour.get("trg_radius")) + MIN_RADIUS_GAP)


## Set slow_radius, clamped to trg_radius + MIN_RADIUS_GAP and snapped to the
## slider step. Returns nothing: keeps slider value and behaviour in sync.
func _set_slow_radius(value: float) -> void:
	if not is_instance_valid(behaviour) or not ("slow_radius" in behaviour):
		return

	var trg: float = 0.0
	if "trg_radius" in behaviour:
		trg = float(behaviour.get("trg_radius"))

	var slow: float = maxf(value, trg + MIN_RADIUS_GAP)
	var slider := get_node_or_null("%s/SlowRadiusSlider" % GRID_PATH) as HSlider
	if slider != null:
		slider.set_value_no_signal(slow)
		slow = slider.value

	_apply("slow_radius", slow)
	_set_row_label("SlowRadiusLabel", "Slow radius: %.0f px" % slow)
	queue_redraw()


func _set_row_label(label_name: String, text: String) -> void:
	var label := get_node_or_null("%s/%s" % [GRID_PATH, label_name]) as Label
	if label != null:
		label.text = text


func _apply(property: String, value: float) -> void:
	if is_instance_valid(behaviour) and property in behaviour:
		behaviour.set(property, value)


func _on_trg_radius_changed(value: float) -> void:
	_apply("trg_radius", value)
	_set_row_label("TargetRadiusLabel", "Target radius: %.0f px" % value)

	if is_instance_valid(behaviour) and "slow_radius" in behaviour:
		if float(behaviour.get("slow_radius")) <= value:
			_set_slow_radius(value + MIN_RADIUS_GAP)

	queue_redraw()


func _on_slow_radius_changed(value: float) -> void:
	_set_slow_radius(value)


func _on_max_speed_changed(value: float) -> void:
	_apply("max_speed", value)
	_set_row_label("MaxSpeedLabel", "Max speed: %.0f px/s" % value)


func _on_max_accel_changed(value: float) -> void:
	_apply("max_accel", value)
	_set_row_label("MaxAccelLabel", "Max acceleration: %.0f px/s²" % value)


func _draw() -> void:
	if not is_instance_valid(target) or not is_instance_valid(behaviour):
		return
	if not ("slow_radius" in behaviour) or not ("trg_radius" in behaviour):
		return

	var centre := to_local(target.global_position)
	var slow: float = float(behaviour.get("slow_radius"))
	var stop: float = float(behaviour.get("trg_radius"))

	draw_arc(centre, slow, 0.0, TAU, 128, Color(1.0, 1.0, 1.0, 0.10), 2.0, true)
	draw_arc(centre, stop, 0.0, TAU, 96, Color(1.0, 1.0, 1.0, 0.45), 2.0, true)
